#include "machine.h"
#include "window.h"

#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread/qos.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "mmu.h"
#include "sysreg.h"
#include "translate.h"
#include "aot.h"

extern void hv_exit(void);
extern void hv_helper_entry(void);
extern void hv_helper_thunk(void);
extern void hv_chain_thunk(void);
extern void hv_ijc_thunk(void);
extern void hv_xjump_thunk(void);
extern void hv_slow_thunk(void);
extern void hv_exit_thunk(void);
extern void hv_chain_slot_thunk(void);
extern void hv_xjump_slot_thunk(void);
extern void hv_ijc_miss_thunk(void);
extern void hv_ret_miss_thunk(void);
extern void hv_pic_miss_thunk(void);
extern void hv_refill_thunk(void);

static int init_rest(HvMachine *m);

int hv_knob[HV_K_COUNT];
static const char *const hv_knob_names[HV_K_COUNT] = {"HV_NO_RAS", "HV_SUPERBLOCKS", "HV_GROUPS", "HV_WFI_SPIN", "HV_FLUSH", "HV_K1", "HV_K2", "HV_K3", "HV_TLBT", "HV_JIT_CAP", "HV_RECHECK", "HV_SYNC_WAIT", "HV_SWITCH_FLUSH", "HV_RANGE_DROP", "HV_MOVIMM", "HV_PREDSTAT", "HV_WALK_LOG", "HV_HOIST_CHECK", "HV_IJC_PAGES", "HV_DNS_PROXY", "HV_JIT_SEGMENTS", "HV_SHARED_KEEP", "HV_EL0_WINDOW", "HV_WIN2", "HV_EL1_WINDOW", "HV_WALK_CACHE", "HV_REGCACHE", "HV_COMPACT", "HV_NO_STASH", "HV_NO_PIC", "HV_SP_TLB", "HV_PA_TPL", "HV_SHARED_IJC", "HV_WIN2_FIRST", "HV_PAD_BLOCKS", "HV_MEM_RANGE_STATS"};

static void knobs_init(void) {
    for (int i = 0; i < HV_K_COUNT; i++)
        hv_knob[i] = getenv(hv_knob_names[i]) ? atoi(getenv(hv_knob_names[i])) : 0;
    if (getenv("HV_NO_RAS") && !*getenv("HV_NO_RAS")) hv_knob[HV_K_NO_RAS] = 1;
    /* HV_SWITCH_FLUSH=5: flush 100% of user TLB, stashes, EL0 windows, and user IJC/RAS on the local
       TLBI VMALLE1 XNU issues right after a TTBR0 switch, while preserving kernel (TTBR1) TLB/WalkCache/IJC
       and self-checking kernel TLB entries 1-in-64 via hv_tlb_check_kernel(). */
    if (!getenv("HV_SWITCH_FLUSH")) hv_knob[HV_K_SWITCHFLUSH] = 5;
    if (!getenv("HV_SYNC_WAIT")) hv_knob[HV_K_SYNCWAIT] = 1;
    if (!getenv("HV_IJC_PAGES")) hv_knob[HV_K_IJCPAGES] = 1;
    if (!getenv("HV_DNS_PROXY")) hv_knob[HV_K_DNSPROXY] = 1;
    if (!getenv("HV_WALK_CACHE")) hv_knob[HV_K_WALKCACHE] = 1;
    if (!getenv("HV_REGCACHE")) hv_knob[HV_K_REGCACHE] = 1;
    if (!getenv("HV_COMPACT")) hv_knob[HV_K_COMPACT] = 1;
    if (!getenv("HV_GROUPS")) hv_knob[HV_K_GROUPS] = 1;
    if (!getenv("HV_RANGE_DROP")) hv_knob[HV_K_RANGEDROP] = 4096;
    if (!getenv("HV_PA_TPL")) hv_knob[HV_K_PATPL] = 1;
    if (!getenv("HV_SHARED_IJC")) hv_knob[HV_K_SHAREDIJC] = 1;
    if (!getenv("HV_WIN2")) hv_knob[HV_K_WIN2] = 0;
    if (hv_knob[HV_K_PADPCT] > 0 || hv_knob[HV_K_MEMRANGE]) hv_knob[HV_K_PATPL] = 0;
}

int hv_knob_set(HvMachine *m, const char *name, int value) {
    for (int i = 0; i < HV_K_COUNT; i++)
        if (!strcmp(name, hv_knob_names[i])) {
            hv_knob[i] = value;
            __atomic_store_n(&m->flush_pending, 1, __ATOMIC_SEQ_CST);
            hv_machine_kick_all(m);
            return 1;
        }
    return 0;
}

int hv_machine_init(HvMachine *m, size_t jit_bytes) {
    knobs_init();
    memset(m, 0, sizeof *m);
    m->iphone_rules = getenv("HV_IPHONE_RULES") != NULL;
    m->no_jit = m->iphone_rules || getenv("HV_NO_JIT") != NULL || jit_bytes == 0;
    if (!m->no_jit) {
        if (hv_jit_region_open(&m->jit, jit_bytes) != 0) return -1;
    }
    return init_rest(m);
}

int hv_machine_init_jit(HvMachine *m, void *rx, void *rw, size_t jit_bytes) {
    knobs_init();
    memset(m, 0, sizeof *m);
    if (hv_jit_region_attach(&m->jit, rx, rw, jit_bytes) != 0) return -1;
    return init_rest(m);
}

static int init_rest(HvMachine *m) {
    pthread_mutex_init(&m->big_mu, NULL);
    pthread_cond_init(&m->big_cv, NULL);
    pthread_mutexattr_t ra;
    pthread_mutexattr_init(&ra);
    pthread_mutexattr_settype(&ra, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&m->dev_mu, &ra);
    pthread_mutexattr_destroy(&ra);
    pthread_mutex_init(&m->tr_mu, NULL);
    pthread_mutex_init(&m->stw_mu, NULL);
    pthread_cond_init(&m->stw_cv, NULL);
    for (int i = 0; i < HV_MAX_CPUS; i++) {
        pthread_mutex_init(&m->percpu[i].wake_mu, NULL);
        pthread_cond_init(&m->percpu[i].wake_cv, NULL);
        pthread_mutex_init(&m->percpu[i].req_mu, NULL);
    }
    m->locks_initialized = 1;
    /* The TLB layout (cpu.h): HV_TLBT from the environment here too, so the Mac tool and the tests can pick it. */
    hv_knob[HV_K_TLBT] = getenv("HV_TLBT") ? atoi(getenv("HV_TLBT")) : 1; /* table-major unless asked: 9-20% faster in 5 of 6 paired rounds of the mix */
    hv_tlb_tmajor = hv_knob[HV_K_TLBT] != 0;
    /* HV_MOVIMM=1: constants built in registers instead of loaded from the pool (translate.c put_lit). Off: no
       measured gain (Mac mix 24.1 s either way, 2026-11-08); the tests pass with it on (HV_MOVIMM=1 make test). */
    hv_knob[HV_K_MOVIMM] = getenv("HV_MOVIMM") ? atoi(getenv("HV_MOVIMM")) : 0;
    /* On unless asked: the Mac bench (2026-11-08) posted 130-400 raced remote drops/s with it against 710-1370
       without (most walks a drop met were of other pages), and the phone's login storm waits up to 24% of a CPU. */
    hv_knob[HV_K_WALKLOG] = getenv("HV_WALK_LOG") ? atoi(getenv("HV_WALK_LOG")) : 1;
    /* On unless asked: a loop's conditional branch back tests exit_req in the hot part instead of its exit
       doing so, which lets chaining take the guest's branch straight to the target block (one taken branch an
       iteration instead of two). Mac bench 2026-12-11, 25 rounds, median JIT/native: a two-instruction chained
       loop 2.02x -> 1.12x, a jump-table loop 1.09x -> 0.96x; nothing else moved (see the PR). HV_HOIST_CHECK=0
       turns it off, and HV_EXIT_CHECKS still overrides it either way. */
    hv_knob[HV_K_HOIST] = getenv("HV_HOIST_CHECK") ? atoi(getenv("HV_HOIST_CHECK")) : 1;
    /* On unless asked: a code change used to drop every CPU's whole branch cache (~100/s with JavaScriptCore's JIT
       on the Mac bench, 300-390K refills/s after); now only the page's targets (Mac 2026-11-09: resets 195 -> 2/s,
       a JIT check of 200 recompiled functions correct; bench times the same within noise). */
    hv_knob[HV_K_IJCPAGES] = getenv("HV_IJC_PAGES") ? atoi(getenv("HV_IJC_PAGES")) : 1;
    hv_knob[HV_K_DNSPROXY] = getenv("HV_DNS_PROXY") ? atoi(getenv("HV_DNS_PROXY")) : 1;
    hv_knob[HV_K_WALKCACHE] = getenv("HV_WALK_CACHE") ? atoi(getenv("HV_WALK_CACHE")) : 1;
    hv_knob[HV_K_REGCACHE] = getenv("HV_REGCACHE") ? atoi(getenv("HV_REGCACHE")) : 1;
    /* So the tests can run the translator these ways too (the iOS and --phone paths read them in knobs_init). */
    if (getenv("HV_SUPERBLOCKS")) hv_knob[HV_K_SUPERBLOCKS] = atoi(getenv("HV_SUPERBLOCKS"));
    if (getenv("HV_JIT_SEGMENTS")) hv_knob[HV_K_JITSEGS] = atoi(getenv("HV_JIT_SEGMENTS"));
    /* Keep dyld shared-region [6 GB, 14 GB) TLB entries live across process switches (deduped by shared_fill_seen). */
    hv_knob[HV_K_SHAREDKEEP] = getenv("HV_SHARED_KEEP") ? atoi(getenv("HV_SHARED_KEEP")) : 1;
    if (getenv("HV_EL0_WINDOW")) hv_knob[HV_K_EL0WINDOW] = atoi(getenv("HV_EL0_WINDOW"));
    hv_knob[HV_K_WIN2] = getenv("HV_WIN2") ? atoi(getenv("HV_WIN2")) : 0;
    if (getenv("HV_EL1_WINDOW")) hv_knob[HV_K_EL1WINDOW] = atoi(getenv("HV_EL1_WINDOW"));
    if (getenv("HV_SP_TLB")) hv_knob[HV_K_SPTLB] = atoi(getenv("HV_SP_TLB"));
    /* Sleep on TLBI ack waits via __ulock_wait instead of spinning: on a thermal-throttled iPhone,
       iOS deschedules vCPUs and spinning burned 18-27% of a CPU waiting for an off-core vCPU.
       HV_SYNC_WAIT=0 restores spinning for A/B tests. */
    hv_knob[HV_K_SYNCWAIT] = getenv("HV_SYNC_WAIT") ? atoi(getenv("HV_SYNC_WAIT")) : 1;
    /* The exact check for an access in a page's last 15 bytes, in the access's out-of-line path (code size only):
       on the phone, Golden Gate's boot and login send 80-240K such accesses a second to the helper without it. It
       costs ~13% of the code (Mac 2026-11-09: 296-300 against 259-261 bytes a block), and the phone's code cache
       fills every 40-60 s: worth a phone A/B (HV_RECHECK 0 vs 1 over a login), not a Mac one (~7K such accesses/s). */
    hv_knob[HV_K_RECHECK] = getenv("HV_RECHECK") ? atoi(getenv("HV_RECHECK")) : 1;
    /* Shared out-of-line thunks via per-chunk islands (upstream #260): shrinks blocks from ~308 to ~188 bytes. */
    hv_knob[HV_K_COMPACT] = getenv("HV_COMPACT") ? atoi(getenv("HV_COMPACT")) : 1;
    /* Pinned host-base memory grouping with cold-only fallback copies (upstream #262). */
    hv_knob[HV_K_GROUPS] = getenv("HV_GROUPS") ? atoi(getenv("HV_GROUPS")) : 1;
    /* Single-pass remote range TLBI drops up to 4096 pages (64 MB), chunk-filtered to skip data ranges in O(1). */
    hv_knob[HV_K_RANGEDROP] = getenv("HV_RANGE_DROP") ? atoi(getenv("HV_RANGE_DROP")) : 4096;
    /* PA-keyed relocatable block template cache: clones pre-decoded blocks across ASLR VAs and JIT evictions. */
    hv_knob[HV_K_PATPL] = getenv("HV_PA_TPL") ? atoi(getenv("HV_PA_TPL")) : 1;
    /* Shared-region EL0 IJC salt: shares dyld shared-cache indirect targets across processes with verified L2 identity. */
    hv_knob[HV_K_SHAREDIJC] = getenv("HV_SHARED_IJC") ? atoi(getenv("HV_SHARED_IJC")) : 1;
    hv_knob[HV_K_NOSTASH] = getenv("HV_NO_STASH") != NULL;
    m->stop_pc = ~0ull;
    m->stop_pc2 = ~0ull;
    m->no_fast_resume = getenv("HV_NO_FAST_RESUME") != NULL;
    if (m->no_jit) {
        m->chain = 0;
        fprintf(stderr, "hengevm: zero-JIT mode active%s (0 bytes RWX/MAP_JIT allocated)\n",
                m->iphone_rules ? " [iPhone rules]" : "");
        return 0;
    }
    /* As many blocks as the region holds, so the region filling, not this table, is what flushes; two
       chainable exits each at most. Untouched entries cost nothing. */
    size_t bytes = m->jit.capacity * sizeof(uint32_t);
    m->max_blocks = (uint32_t)(bytes / 128 < 4096 ? 4096 : bytes / 128);
    m->max_slots = m->max_blocks * 2;
    m->block_chunk = m->max_blocks >= (1u << 16) ? 4096u : 32u;
    m->nblock_chunks = m->max_blocks / m->block_chunk;
    m->blocks = calloc(m->max_blocks, sizeof(HvBlock));
    if (!m->blocks) return -1;
    m->chunk_len = calloc(m->nblock_chunks ? m->nblock_chunks : 1, sizeof *m->chunk_len);
    m->chunk_seg = calloc(m->nblock_chunks ? m->nblock_chunks : 1, sizeof *m->chunk_seg);
    m->chunk_next = calloc(m->nblock_chunks ? m->nblock_chunks : 1, sizeof *m->chunk_next);
    m->hash_seen = calloc(HV_BLOCK_HASH / 32, sizeof *m->hash_seen);
    if (!m->chunk_len || !m->chunk_seg || !m->chunk_next || !m->hash_seen) return -1;
    hv_reset_block_chunks(m);
    m->chain = 1;
    m->slots = calloc(m->max_slots, sizeof *m->slots);
    m->slot_site = calloc(m->max_slots, sizeof *m->slot_site);
    m->slot_stub = calloc(m->max_slots, sizeof *m->slot_stub);
    m->slot_cond = calloc(m->max_slots, sizeof *m->slot_cond);
    m->slot_xa = calloc(m->max_slots, sizeof *m->slot_xa);
    m->slot_xpa = calloc(m->max_slots, sizeof *m->slot_xpa);
    m->slot_info = calloc(m->max_slots, sizeof *m->slot_info);
    m->slot_free = calloc(m->max_slots, sizeof *m->slot_free);
    if (!m->slot_info || !m->slot_free) return -1;
    /* HV_JIT_SEGMENTS: the code cache is a ring of this many segments (default 8; 1: no ring, a full region drops
       everything). The boot of macOS 27 on a phone fills 1.5 GB in about three minutes and kept doing so: dropping
       it all meant translating the whole working set again each time. */
    m->jit.limit = hv_knob[HV_K_JITCAP] > 0 ? ((size_t)hv_knob[HV_K_JITCAP] << 20) / sizeof(uint32_t) : 0;
    hv_jit_ring(&m->jit, hv_knob[HV_K_JITSEGS] ? (uint32_t)hv_knob[HV_K_JITSEGS] : 8);
    if (!m->slots || !m->slot_site || !m->slot_stub || !m->slot_cond || !m->slot_xa || !m->slot_xpa) return -1;
    /* Per-CPU IJC, ucode, cid_chunks, and TLB stashes are allocated lazily in hv_cpu_reset_index so unused
       slots out of HV_MAX_CPUS=8 consume zero memory (~140-210 MiB saved on 2-4 vCPU iPhone Duo configs). */
    m->wft_nchunks = (uint32_t)(m->jit.capacity >> HV_WFT_CHUNK_SHIFT);
    if (m->wft_nchunks > 0 && (!m->jit.seg_words || (m->jit.seg_words & (HV_WFT_CHUNK_WORDS - 1)) == 0)) {
        size_t wft_bytes = (size_t)m->wft_nchunks * HV_WFT_CHUNK_CAP * sizeof *m->wft_base;
        void *wb = mmap(NULL, wft_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
        uint32_t *wl = wb != MAP_FAILED ? calloc(m->wft_nchunks, sizeof *m->wft_len) : NULL;
        if (wb != MAP_FAILED && wl) {
            m->wft_base = wb;
            m->wft_len = wl;
            m->wft_enabled = 1;
        } else {
            if (wb != MAP_FAILED) munmap(wb, wft_bytes);
            free(wl);
        }
    }
    hv_tpl_init(m, bytes);
    return 0;
}

__thread HvCpu *hv_self;

void hv_dev_lock(HvMachine *m) {
    if (pthread_mutex_trylock(&m->dev_mu) == 0) return;
    uint64_t t0 = m->stats_interval ? mach_absolute_time() : 0;
    pthread_mutex_lock(&m->dev_mu);
    if (m->stats_interval) {
        m->stats.dev_waits++;
        m->stats.dev_wait_ticks += mach_absolute_time() - t0;
    }
}

void hv_dev_unlock(HvMachine *m) {
    pthread_mutex_unlock(&m->dev_mu);
}

static uint64_t post_locked_done(HvCpu *target, HvPerCpu *p) {
    uint64_t seq = __atomic_add_fetch(&p->req_seq, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&p->req_mu);
    if (!__atomic_load_n(&target->exit_req, __ATOMIC_SEQ_CST))
        __atomic_store_n(&target->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory"); /* a WFE waiting in place (wfe() in dispatch.c) sees it now */
    if (target->m->stats_interval) target->m->stats.kick_src[0]++;
    return seq;
}

uint64_t hv_cpu_post_tlbi(HvCpu *target, uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2, uint64_t xt) {
    HvPerCpu *p = target->pc_state;
    pthread_mutex_lock(&p->req_mu);
    if (p->nreq < sizeof p->req / sizeof p->req[0]) {
        p->req[p->nreq].op1 = op1, p->req[p->nreq].crn = crn, p->req[p->nreq].crm = crm, p->req[p->nreq].op2 = op2;
        p->req[p->nreq].xt = xt;
        p->nreq++;
    } else {
        p->req_flags |= HV_REQ_TLB_ALL; /* too many queued: drop everything instead */
    }
    return post_locked_done(target, p);
}

/* Code changed in a page whose blocks were cached as branch targets at VA page v (| 2), or v = 1: only the return
   predictions. Too many queued: the whole branch cache instead. */
uint64_t hv_cpu_post_ijc_page(HvCpu *target, uint64_t v) {
    HvPerCpu *p = target->pc_state;
    pthread_mutex_lock(&p->req_mu);
    if (p->nijc_page < sizeof p->ijc_page / sizeof p->ijc_page[0]) p->ijc_page[p->nijc_page++] = v;
    else p->req_flags |= HV_REQ_IJC_RESET;
    return post_locked_done(target, p);
}

uint64_t hv_cpu_post(HvCpu *target, uint32_t flags) {
    HvPerCpu *p = target->pc_state;
    pthread_mutex_lock(&p->req_mu);
    p->req_flags |= flags;
    return post_locked_done(target, p);
}

/* HV_SYNC_WAIT: a CPU waiting for another's acknowledgement sleeps (after a short spin) instead of
   spinning and yielding, so a host core is free for the CPU it waits on: the phone has two fast cores
   for three guest CPUs, the display and the app. The kernel's compare-and-wait on a 32-bit word. */
extern int __ulock_wait(uint32_t operation, void *addr, uint64_t value, uint32_t timeout_us);
extern int __ulock_wake(uint32_t operation, void *addr, uint64_t wake_value);
#define HV_UL_COMPARE_AND_WAIT 1u
#define HV_ULF_WAKE_ALL 0x100u
#define HV_ULF_NO_ERRNO 0x1000000u

/* Wake whoever sleeps on p's ack_seq (it moved, or p stopped using its TLB). */
static void ack_wake(HvPerCpu *p) {
    if (__atomic_load_n(&p->ack_waiters, __ATOMIC_SEQ_CST))
        __ulock_wake(HV_UL_COMPARE_AND_WAIT | HV_ULF_WAKE_ALL | HV_ULF_NO_ERRNO, &p->ack_seq, 0);
}

void hv_cpu_ack_wake(HvCpu *cpu) {
    if (cpu->pc_state) ack_wake(cpu->pc_state);
}

void hv_kicker_wake(HvMachine *m) {
    if (!m) return;
    __atomic_add_fetch(&m->kicker_wake_seq, 1u, __ATOMIC_SEQ_CST);
    __ulock_wake(HV_UL_COMPARE_AND_WAIT | HV_ULF_WAKE_ALL | HV_ULF_NO_ERRNO, &m->kicker_wake_seq, 0);
}

void hv_kicker_wait(HvMachine *m, uint32_t seq, uint32_t timeout_us) {
    if (!m || !timeout_us) return;
    __ulock_wait(HV_UL_COMPARE_AND_WAIT | HV_ULF_NO_ERRNO, &m->kicker_wake_seq, seq, timeout_us);
}

void hv_ulock_wait_u32(uint32_t *addr, uint32_t expected, uint32_t timeout_us) {
    __ulock_wait(HV_UL_COMPARE_AND_WAIT | HV_ULF_NO_ERRNO, addr, expected, timeout_us);
}

void hv_ulock_wake_u32(uint32_t *addr) {
    __ulock_wake(HV_UL_COMPARE_AND_WAIT | HV_ULF_WAKE_ALL | HV_ULF_NO_ERRNO, addr, 0);
}

void hv_cpu_process_requests(HvCpu *cpu) {
    HvPerCpu *p = cpu->pc_state;
    uint64_t seq = __atomic_load_n(&p->req_seq, __ATOMIC_ACQUIRE);
    if (seq == __atomic_load_n(&p->ack_seq, __ATOMIC_RELAXED)) return;
    static __thread struct { uint32_t op1, crn, crm, op2; uint64_t xt; } q[64];
    static __thread uint64_t pages[16];
    pthread_mutex_lock(&p->req_mu);
    seq = p->req_seq;
    uint32_t flags = p->req_flags, n = p->nreq, npages = p->nijc_page;
    memcpy(q, p->req, n * sizeof q[0]);
    memcpy(pages, p->ijc_page, npages * sizeof pages[0]);
    p->req_flags = 0;
    p->nreq = 0;
    p->nijc_page = 0;
    pthread_mutex_unlock(&p->req_mu);
    if (flags & HV_REQ_TLB_ALL) {
        cpu->m->stats.flush_why[7]++;
        hv_tlb_flush(cpu);
    } else {
        for (uint32_t i = 0; i < n; i++) hv_tlbi_apply(cpu, q[i].op1, q[i].crn, q[i].crm, q[i].op2, q[i].xt);
    }
    if (flags & HV_REQ_IJC_RESET) {
        hv_ijc_reset(cpu, 0);
        hv_ijc_reset(cpu, 1);
    } else {
        for (uint32_t i = 0; i < npages; i++) hv_ijc_drop_code_page(cpu, pages[i]);
    }
    __atomic_store_n(&p->ack_seq, seq, __ATOMIC_RELEASE);
    ack_wake(p);
}

void hv_cpu_sync(HvCpu *self, HvCpu *target, uint64_t seq) {
    HvPerCpu *t = target->pc_state, *s = self ? self->pc_state : NULL;
    HvMachine *mm = target->m;
    uint64_t t0 = mm->stats_interval ? mach_absolute_time() : 0;
    if (s) {
        __atomic_store_n(&s->tlb_live, 0, __ATOMIC_SEQ_CST); /* others need not wait for this one meanwhile */
        ack_wake(s);
    }
    int sleep = hv_knob[HV_K_SYNCWAIT], probed = !t0, probed_long = !t0;
    pthread_override_t ov = NULL;
    int ov_tried = 0;
    if (s) __atomic_store_n(&s->phase, HV_PHASE_SYNC, __ATOMIC_RELAXED);
    for (uint32_t spins = 0;; spins++) {
        uint64_t ack = __atomic_load_n(&t->ack_seq, __ATOMIC_ACQUIRE);
        if (ack >= seq) break;
        if (!probed && !(spins & 63) && mach_absolute_time() - t0 >= 2400) { /* 100 us: what is it doing? */
            probed = 1;
            thread_basic_info_data_t ti;
            mach_msg_type_number_t cnt = THREAD_BASIC_INFO_COUNT;
            int on = !t->thread || (thread_info(t->thread, THREAD_BASIC_INFO, (thread_info_t)&ti, &cnt) == KERN_SUCCESS && ti.run_state == TH_STATE_RUNNING);
            mm->stats.sync_probe[on ? 1 : 0]++;
            if (__atomic_load_n(&t->walk_seq, __ATOMIC_RELAXED) & 1) mm->stats.sync_probe[2]++;
            if (__atomic_load_n(&t->ijc_seq, __ATOMIC_RELAXED) & 1) mm->stats.sync_probe[3]++;
        }
        if (probed && !probed_long && !(spins & 63) && mach_absolute_time() - t0 >= 24000) { /* 1 ms */
            probed_long = 1;
            thread_basic_info_data_t ti;
            mach_msg_type_number_t cnt = THREAD_BASIC_INFO_COUNT;
            int on = !t->thread || (thread_info(t->thread, THREAD_BASIC_INFO, (thread_info_t)&ti, &cnt) == KERN_SUCCESS && ti.run_state == TH_STATE_RUNNING);
            mm->stats.sync_phase[on ? __atomic_load_n(&t->phase, __ATOMIC_RELAXED) % 5 : 5]++;
        }
        if (!__atomic_load_n(&t->tlb_live, __ATOMIC_SEQ_CST)) break; /* parked: it does the work before it runs again */
        if (self) hv_cpu_process_requests(self);
        if (sleep && spins >= 8 && !ov_tried) {
            ov_tried = 1;
            pthread_t tp = __atomic_load_n(&t->pthread, __ATOMIC_ACQUIRE);
            if (tp) ov = pthread_override_qos_class_start_np(tp, QOS_CLASS_USER_INTERACTIVE, 0);
        }
        if (sleep && spins >= 64) {
            __atomic_add_fetch(&t->ack_waiters, 1, __ATOMIC_SEQ_CST);
            /* Asleep until ack_seq's low word moves or 2000 us pass (ack_wake wakes immediately). */
            if (__atomic_load_n(&t->ack_seq, __ATOMIC_SEQ_CST) == ack && __atomic_load_n(&t->tlb_live, __ATOMIC_SEQ_CST))
                __ulock_wait(HV_UL_COMPARE_AND_WAIT | HV_ULF_NO_ERRNO, &t->ack_seq, (uint32_t)ack, 2000);
            __atomic_sub_fetch(&t->ack_waiters, 1, __ATOMIC_SEQ_CST);
        } else if (spins > 200) {
            sched_yield();
        }
    }
    if (ov) pthread_override_qos_class_end_np(ov);
    if (s) {
        __atomic_store_n(&s->tlb_live, 1, __ATOMIC_SEQ_CST);
        hv_cpu_process_requests(self); /* anything that came in while we were not live */
        __atomic_store_n(&s->phase, HV_PHASE_HELPER, __ATOMIC_RELAXED); /* TLBIs are waited for from a helper */
    }
    if (mm->stats_interval) {
        uint64_t dt = mach_absolute_time() - t0;
        int b = dt < 240 ? 0 : dt < 2400 ? 1 : dt < 24000 ? 2 : 3; /* 24 MHz ticks */
        mm->stats.syncs++;
        mm->stats.sync_ticks += dt;
        mm->stats.sync_len[b]++;
        mm->stats.sync_len_ticks[b] += dt;
    }
}

void hv_big_lock(HvMachine *m) {
    if (!m->big_lock_on) return;
    pthread_mutex_lock(&m->big_mu);
    uint64_t me = m->big_next++;
    while (m->big_serving != me) pthread_cond_wait(&m->big_cv, &m->big_mu);
    pthread_mutex_unlock(&m->big_mu);
}

void hv_big_unlock(HvMachine *m) {
    if (!m->big_lock_on) return;
    pthread_mutex_lock(&m->big_mu);
    m->big_serving++;
    pthread_cond_broadcast(&m->big_cv);
    pthread_mutex_unlock(&m->big_mu);
}

void hv_big_yield(HvMachine *m) {
    if (!m->big_lock_on) return;
    pthread_mutex_lock(&m->big_mu);
    int waiting = m->big_next - m->big_serving > 1;
    pthread_mutex_unlock(&m->big_mu);
    if (!waiting) return;
    hv_big_unlock(m);
    hv_big_lock(m);
}

/* Make cpu leave its block at its next checked exit (and end an in-place WFE wait). */
void hv_cpu_kick(HvCpu *cpu) {
    if (!__atomic_load_n(&cpu->exit_req, __ATOMIC_SEQ_CST))
        __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory");
}

/* Return tables: nothing to return to. A guest return address equal to the salt has tag 0 and looks in entry 0, so that
   one's empty tag is 4, which looks in entry 1. */
void hv_ret_clear(HvCpu *cpu) {
    /* Odd empty tag (1) can never match VA ^ ret_salt (bit 0 == 0), removing hot CBZ_X in PIC lookups. */
    for (size_t s = 0; s < HV_PIC_TOTAL_ENTRIES; s++) {
        cpu->pic_tab[s][0] = 1;
        cpu->pic_tab[s][1] = 0;
    }
    memset(cpu->ret_tab, 0, sizeof cpu->ret_tab);
    memset(cpu->asid_ret_cid, 0, sizeof cpu->asid_ret_cid);
    for (int t = 0; t < HV_IJC_TABLES; t++) memcpy(cpu->ret_tab[t], &(uint64_t){4}, 8);
    cpu->ret_salt[0].v = cpu->ret_salt[1].v = 1ull << 48;
    __atomic_store_n(&cpu->next_ret_cid, 2, __ATOMIC_RELEASE);
}

void hv_cpu_wake(HvCpu *cpu) {
    /* Avoid dirtying the isolated exit_req cache line when a prior wake already set it;
       p->wake_pending SEQ_CST below preserves full Dekker ordering with p->sleeping. */
    if (!__atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED))
        __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory");
    if (cpu->m->stats_interval) cpu->m->stats.kick_src[1]++;
    HvPerCpu *p = cpu->pc_state;
    /* Dekker-paired with p->sleeping in wait_for_interrupt (lock-free ulock) and wait_while_off (wake_cv). */
    __atomic_store_n(&p->wake_pending, 1u, __ATOMIC_SEQ_CST);
    if (__builtin_expect(__atomic_load_n(&p->sleeping, __ATOMIC_SEQ_CST), 0)) {
        hv_ulock_wake_u32(&p->wake_pending);
        if (__builtin_expect(__atomic_load_n(&cpu->off, __ATOMIC_ACQUIRE) ||
                             atomic_load_explicit(&cpu->halted, memory_order_relaxed) != HV_HALT_NONE, 0)) {
            pthread_mutex_lock(&p->wake_mu);
            pthread_cond_signal(&p->wake_cv);
            pthread_mutex_unlock(&p->wake_mu);
        }
    }
}

void hv_machine_kick_all(HvMachine *m) {
    if (m->stats_interval) m->stats.kick_src[2]++;
    for (int i = 0; i < m->ncpus; i++)
        if (m->cpus[i] && !__atomic_load_n(&m->cpus[i]->exit_req, __ATOMIC_SEQ_CST))
            __atomic_store_n(&m->cpus[i]->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory");
}

void hv_machine_halt(HvMachine *m, enum HvHaltReason reason) {
    for (int i = 0; i < m->ncpus; i++) if (m->cpus[i]) {
        /* CPU_ON resets a parked CPU under this lock. It must not erase a
           terminal halt while another CPU is shutting the machine down. */
        HvPerCpu *p = m->cpus[i]->pc_state;
        pthread_mutex_lock(&p->wake_mu);
        int running = HV_HALT_NONE;
        atomic_compare_exchange_strong(&m->cpus[i]->halted, &running, reason);
        pthread_mutex_unlock(&p->wake_mu);
    }
    /* CPU_OFF sleeps on wake_cv without a timeout. exit_req/SEV alone only
       interrupts translated code and cannot release that condition wait. */
    for (int i = 0; i < m->ncpus; i++)
        if (m->cpus[i]) hv_cpu_wake(m->cpus[i]);
}

/* Device work is for CPU 0, which polls the devices. */
void hv_machine_wake(HvMachine *m) {
    if (m->stats_interval) m->stats.kick_src[3]++;
    if (m->cpu) hv_cpu_wake(m->cpu);
}

void hv_machine_free(HvMachine *m) {
    if (m->aot) {
        hv_aot_free(m->aot);
        free(m->aot);
        m->aot = NULL;
    }
    hv_jit_region_close(&m->jit);
    for (int i = 0; i < m->nram; i++) {
        free(m->ram[i].code_pages);
        free(m->ram[i].page_gen);
        free(m->ram[i].sub_gen);
        free(m->ram[i].straddle_sub);
        free(m->ram[i].code_sub);
        free(m->ram[i].code_blocks);
        free(m->ram[i].write_seq);
        free(m->ram[i].wr_slot);
        free(m->ram[i].win_rw_mask);
        free(m->ram[i].ijc_va);
        for (int s = 0; s < HV_JIT_MAX_SEGS; s++) free(m->ram[i].xhead[s]);
#ifdef __APPLE__
        if (m->ram[i].ro_entry) mach_port_deallocate(mach_task_self(), (mach_port_t)m->ram[i].ro_entry);
#endif
    }
    free(m->blocks);
    free(m->chunk_len);
    free(m->chunk_seg);
    free(m->chunk_next);
    free(m->hash_seen);
    for (int i = 0; i < HV_JIT_MAX_SEGS; i++) {
        free(m->seg_slots[i]);
        free(m->tseg_edges[i]);
        free(m->seg_xnodes[i]);
        free(m->seg_xpages[i]);
    }
    hv_tpl_free(m);
    if (m->wft_base) munmap(m->wft_base, (size_t)m->wft_nchunks * HV_WFT_CHUNK_CAP * sizeof *m->wft_base);
    free(m->wft_len);
    hv_window_pool_free(m);
    for (int i = 0; i < HV_MAX_CPUS; i++) {
        hv_window_free_percpu(&m->percpu[i]);
        /* hv_run keeps a thread send right for statistics; CPU workers have ended. */
        if (m->percpu[i].thread) mach_port_deallocate(mach_task_self(), m->percpu[i].thread);
        free(m->percpu[i].ijc);
        free(m->percpu[i].ucode);
        free(m->percpu[i].cid_chunks);
        free(m->percpu[i].mem_va2g[0]);
        free(m->percpu[i].mem_va2g[1]);
        for (int k = 0; k < HV_STASHES; k++) {
            free(m->percpu[i].stash[k].slot);
            free(m->percpu[i].stash[k].ent);
        }
        if (m->locks_initialized) {
            pthread_mutex_destroy(&m->percpu[i].wake_mu);
            pthread_cond_destroy(&m->percpu[i].wake_cv);
            pthread_mutex_destroy(&m->percpu[i].req_mu);
        }
    }
    free(m->slots);
    free(m->slot_site);
    free(m->slot_stub);
    free(m->slot_cond);
    free(m->slot_xa);
    free(m->slot_xpa);
    free(m->slot_info);
    free(m->slot_free);
    if (m->locks_initialized) {
        pthread_mutex_destroy(&m->big_mu);
        pthread_cond_destroy(&m->big_cv);
        pthread_mutex_destroy(&m->dev_mu);
        pthread_mutex_destroy(&m->tr_mu);
        pthread_mutex_destroy(&m->stw_mu);
        pthread_cond_destroy(&m->stw_cv);
    }
    memset(m, 0, sizeof *m);
}

int hv_machine_add_ram(HvMachine *m, uint64_t pa, uint64_t size, void *host, int readonly) {
    if (m->nram == HV_MAX_RAM) return -1;
    HvRam *r = &m->ram[m->nram++];
    r->pa = pa;
    r->size = size;
    r->host = host;
    r->readonly = readonly;
    size_t pages = (size + (1u << HV_TLB_PAGE_BITS) - 1) >> HV_TLB_PAGE_BITS;
    r->pages_log2 = 0;
    while ((1ull << r->pages_log2) < pages) r->pages_log2++;
    /* A power of two, so translated code bounds-checks a page index with one shift (IC IVAU). */
    r->code_pages = calloc((size_t)1 << r->pages_log2, 1);
    if (!m->main_ram || size > m->main_ram->size) m->main_ram = r;
    r->page_gen = calloc(pages, sizeof *r->page_gen);
    r->sub_gen = calloc(pages * 8u, sizeof *r->sub_gen);
    r->straddle_sub = calloc(pages, sizeof *r->straddle_sub);
    r->code_sub = calloc(pages, sizeof *r->code_sub);
    r->code_blocks = calloc(pages, sizeof *r->code_blocks);
    r->write_seq = calloc(pages, sizeof *r->write_seq);
    r->wr_slot = calloc(pages, sizeof *r->wr_slot);
    r->win_rw_mask = calloc(pages, sizeof *r->win_rw_mask);
    r->npages = pages;
    r->ijc_va = calloc(pages, sizeof *r->ijc_va);
    memset(r->xhead, 0, sizeof r->xhead);
    r->ro_entry = 0;
#ifdef __APPLE__
    if (size >= (1u << HV_TLB_PAGE_BITS) && ((uintptr_t)host & ((1u << HV_TLB_PAGE_BITS) - 1)) == 0) {
        memory_object_size_t esz = (memory_object_size_t)size;
        mach_port_t port = MACH_PORT_NULL;
        if (mach_make_memory_entry_64(mach_task_self(), &esz, (memory_object_offset_t)(uintptr_t)host,
                                      VM_PROT_READ, &port, MACH_PORT_NULL) == KERN_SUCCESS && esz >= size)
            r->ro_entry = (uint32_t)port;
        else if (port != MACH_PORT_NULL)
            mach_port_deallocate(mach_task_self(), port);
    }
#endif
    return r->code_pages && r->page_gen && r->sub_gen && r->straddle_sub && r->code_sub && r->code_blocks && r->write_seq && r->wr_slot && r->win_rw_mask && r->ijc_va ? 0 : -1;
}

void hv_slot_tlist_insert(HvMachine *m, uint32_t sseg, uint32_t tseg, uint32_t idx) {
    if (sseg >= HV_JIT_MAX_SEGS || tseg >= HV_JIT_MAX_SEGS) return;
    if (m->tseg_edges_len[tseg] == m->tseg_edges_cap[tseg]) {
        uint32_t cap = m->tseg_edges_cap[tseg] ? m->tseg_edges_cap[tseg] * 2u : 4096u;
        HvEdge *arr = realloc(m->tseg_edges[tseg], (size_t)cap * sizeof *arr);
        if (!arr) return;
        m->tseg_edges[tseg] = arr;
        m->tseg_edges_cap[tseg] = cap;
    }
    uint32_t tag = (sseg << 26) | (m->jit.seg_epoch[sseg] & 0x03ffffffu);
    m->tseg_edges[tseg][m->tseg_edges_len[tseg]++] = (HvEdge){.idx = idx, .src_tag = tag};
    m->seg_tchains[tseg]++;
}

void hv_slot_xlist_insert(HvMachine *m, uint32_t sseg, HvRam *ram, uint64_t pg, uint32_t idx) {
    if (sseg >= HV_JIT_MAX_SEGS || !ram || pg >= ram->npages) return;
    if (!ram->xhead[sseg]) {
        ram->xhead[sseg] = calloc(ram->npages, sizeof *ram->xhead[sseg]);
        if (!ram->xhead[sseg]) return;
    }
    if (m->seg_xnodes_len[sseg] == m->seg_xnodes_cap[sseg]) {
        uint32_t cap = m->seg_xnodes_cap[sseg] ? m->seg_xnodes_cap[sseg] * 2u : 4096u;
        HvXNode *arr = realloc(m->seg_xnodes[sseg], (size_t)cap * sizeof *arr);
        if (!arr) return;
        m->seg_xnodes[sseg] = arr;
        m->seg_xnodes_cap[sseg] = cap;
    }
    uint32_t old_head = ram->xhead[sseg][pg];
    if (!old_head) {
        if (m->seg_xpages_len[sseg] == m->seg_xpages_cap[sseg]) {
            uint32_t cap = m->seg_xpages_cap[sseg] ? m->seg_xpages_cap[sseg] * 2u : 1024u;
            uint32_t *arr = realloc(m->seg_xpages[sseg], (size_t)cap * sizeof *arr);
            if (!arr) return;
            m->seg_xpages[sseg] = arr;
            m->seg_xpages_cap[sseg] = cap;
        }
        uint32_t ridx = (uint32_t)(ram - m->ram);
        m->seg_xpages[sseg][m->seg_xpages_len[sseg]++] = (ridx << 28) | ((uint32_t)pg & 0x0fffffffu);
    }
    uint32_t ni = m->seg_xnodes_len[sseg]++;
    m->seg_xnodes[sseg][ni] = (HvXNode){.idx = idx, .next = old_head};
    ram->xhead[sseg][pg] = ni + 1u;
    m->seg_xchains[sseg]++;
    m->nxchained++;
}

int hv_machine_add_mmio(HvMachine *m, uint64_t pa, uint64_t size, void *opaque,
                        uint64_t (*read)(void *, uint64_t, unsigned),
                        void (*write)(void *, uint64_t, uint64_t, unsigned), const char *name) {
    if (m->nmmio == HV_MAX_MMIO) return -1;
    m->mmio[m->nmmio++] = (HvMmio){pa, size, opaque, read, write, name, 0};
    return 0;
}

HvRam *hv_ram_lookup(HvMachine *m, uint64_t pa) {
    HvRam *mr = m->main_ram;
    if (mr && pa - mr->pa < mr->size) return mr;
    for (int i = 0; i < m->nram; i++) {
        HvRam *r = &m->ram[i];
        if (pa - r->pa < r->size) return r;
    }
    return NULL;
}

void hv_reset_block_chunks(HvMachine *m) {
    for (uint32_t c = 0; c < m->nblock_chunks; c++) {
        m->chunk_len[c] = 0;
        m->chunk_seg[c] = 0;
        m->chunk_next[c] = c + 1u < m->nblock_chunks ? c + 1u : ~0u;
    }
    m->free_chunk_head = m->nblock_chunks ? 0u : ~0u;
    for (int i = 0; i < HV_JIT_MAX_SEGS; i++) m->seg_chunk_head[i] = m->seg_chunk_tail[i] = ~0u;
}

HvBlock *hv_block_at(HvMachine *m, const uint32_t *pc) {
    /* Blocks are placed into fixed chunks per JIT segment: scan only the segment containing pc. */
    if (!m->nblocks || !pc || pc < m->jit.base) return NULL;
    uint32_t seg = hv_jit_seg_of(m, pc);
    HvBlock *best = NULL;
    for (uint32_t c = m->seg_chunk_head[seg]; c != ~0u && c < m->nblock_chunks; c = m->chunk_next[c]) {
        uint32_t len = m->chunk_len[c];
        if (!len) continue;
        if (len > m->block_chunk) len = m->block_chunk;
        HvBlock *arr = &m->blocks[(size_t)c * m->block_chunk];
        if (arr[0].code && arr[0].code > pc && (size_t)(arr[0].code - pc) > (1u << 18)) continue;
        uint32_t lo = 0, hi = len - 1u;
        while (lo < hi) {
            uint32_t mid = (lo + hi + 1u) / 2u;
            if (arr[mid].code && arr[mid].code <= pc) lo = mid;
            else hi = mid - 1u;
        }
        if (arr[lo].code && arr[lo].code <= pc && (!best || arr[lo].code > best->code)) best = &arr[lo];
    }
    return best;
}

uint32_t *hv_smc_counts;
uint64_t *hv_smc_last;
uint64_t hv_smc_pages, hv_smc_cpu, hv_smc_dma;

static inline uint64_t code_sub_mask(uint64_t off, uint64_t len) {
    uint32_t lo = (uint32_t)((off & ((1u << HV_TLB_PAGE_BITS) - 1)) >> 8);
    uint32_t hi = (uint32_t)(((off + len - 1) & ((1u << HV_TLB_PAGE_BITS) - 1)) >> 8);
    uint64_t mask = ~0ull << lo;
    if (hi < 63) mask &= (1ull << (hi + 1)) - 1;
    return mask;
}

static int invalidate_code_impl(HvMachine *m, uint64_t pa, int slice, int try_only) {
    HvRam *r = hv_ram_lookup(m, pa);
    if (!r) return 0;
    uint64_t pg = (pa - r->pa) >> HV_TLB_PAGE_BITS;
    if (!__atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE)) return 1;
    /* Blocks remember the generation they were made under; a stale one is
       retranslated the next time it is looked up. Under tr_mu so code_sub
       resets serialize cleanly with lookup() publishing new blocks. */
    if (try_only) {
        if (__atomic_load_n(&m->stw_active, __ATOMIC_ACQUIRE)) return 0;
        if (pthread_mutex_trylock(&m->tr_mu) != 0) return 0;
        if (__atomic_load_n(&m->stw_active, __ATOMIC_ACQUIRE)) {
            pthread_mutex_unlock(&m->tr_mu);
            return 0;
        }
    } else {
        pthread_mutex_lock(&m->tr_mu);
    }
    if (!r->code_pages[pg]) {
        pthread_mutex_unlock(&m->tr_mu);
        return 1;
    }
    int partial = (slice >= 0 && slice < 8 && !(r->straddle_sub[pg] & (1u << slice)));
    if (partial) {
        uint64_t keep_mask = ~(0xffull << (slice * 8));
        uint64_t rem = __atomic_fetch_and(&r->code_sub[pg], keep_mask, __ATOMIC_SEQ_CST) & keep_mask;
        if (!rem) __atomic_store_n(&r->code_pages[pg], 0, __ATOMIC_SEQ_CST);
        __atomic_add_fetch(&r->write_seq[pg], 1, __ATOMIC_SEQ_CST);
        __atomic_add_fetch(&r->sub_gen[(pg << 3) | (uint64_t)slice], 1, __ATOMIC_SEQ_CST);
    } else {
        __atomic_store_n(&r->code_pages[pg], 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(&r->code_sub[pg], 0, __ATOMIC_SEQ_CST);
        r->straddle_sub[pg] = 0;
        r->code_blocks[pg] = 0;
        __atomic_add_fetch(&r->write_seq[pg], 1, __ATOMIC_SEQ_CST);
        __atomic_add_fetch(&r->page_gen[pg], 1, __ATOMIC_SEQ_CST);
        for (uint64_t s = 0; s < 8; s++)
            __atomic_add_fetch(&r->sub_gen[(pg << 3) | s], 1, __ATOMIC_SEQ_CST);
    }
    m->stats.flush_smc++;
    if (hv_smc_counts && pg < hv_smc_pages) {
        hv_smc_counts[pg]++;
        uint64_t caller = hv_self ? hv_self->pc : 0;
        hv_smc_last[pg] = caller;
        if (hv_self) hv_smc_cpu++;
        else hv_smc_dma++;
    }
    /* Exits chained into the stale blocks go back to their stub (whose next chain finds the
       new translation). On a single-slice SMC, leave chains targeting the other 7 slices intact. */
    uint32_t *sites_stack[64];
    uint32_t **sites = sites_stack;
    size_t nsites = 0, sites_cap = 64;
    uint32_t ridx = (uint32_t)(r - m->ram);
    uint32_t nseg = m->jit.nseg ? m->jit.nseg : 1u;
    for (uint32_t s = 0; s < nseg; s++) {
        if (!r->xhead[s] || !r->xhead[s][pg]) continue;
        uint32_t *pp = &r->xhead[s][pg];
        HvXNode *nodes = m->seg_xnodes[s];
        while (*pp) {
            HvXNode *nd = &nodes[*pp - 1u];
            uint32_t idx = nd->idx;
            uint32_t enc = m->slot_xpa[idx];
            if (!m->slots[idx] || !enc || ((enc >> 28) - 1u) != ridx || ((enc >> 3) & 0x01ffffffu) != pg) {
                *pp = nd->next;
                continue;
            }
            if (partial && (int)(enc & 7u) != slice) {
                pp = &nd->next;
                continue;
            }
            *pp = nd->next;
            m->slot_xpa[idx] = 0;
            if (m->seg_xchains[s]) m->seg_xchains[s]--;
            if (m->nxchained) m->nxchained--;
            __atomic_store_n(&m->slots[idx], 0, __ATOMIC_RELEASE);
            uint32_t *site = hv_slot_dec(m, m->slot_site[idx]);
            if (site) {
                uint32_t insn = 0x14000000u | (uint32_t)((hv_slot_dec(m, m->slot_stub[idx]) - site) & 0x3ffffff); /* back to its stub */
                hv_jit_write(&m->jit, site, &insn, 4);
                if (nsites == sites_cap) {
                    if (try_only) {
                        hv_jit_finish_words(&m->jit, sites, nsites);
                        nsites = 0;
                    } else {
                        size_t ncap = sites_cap * 2;
                        uint32_t **nw = sites == sites_stack ? malloc(ncap * sizeof *nw) : realloc(sites, ncap * sizeof *nw);
                        if (nw) {
                            if (sites == sites_stack) memcpy(nw, sites_stack, nsites * sizeof *nw);
                            sites = nw, sites_cap = ncap;
                        } else {
                            hv_jit_finish_words(&m->jit, sites, nsites);
                            nsites = 0;
                        }
                    }
                }
                sites[nsites++] = site;
            }
        }
        if (!partial) r->xhead[s][pg] = 0;
    }
    if (nsites) hv_jit_finish_words(&m->jit, sites, nsites);
    if (sites != sites_stack) free(sites);
    pthread_mutex_unlock(&m->tr_mu);
    /* The indirect-branch cache may lead into the stale blocks: drop those entries (or, without HV_IJC_PAGES, the
       whole cache), here at once and on the other CPUs before they next leave a block (their cache lookups and
       chained exits check exit_req first). Which entries: the page's blocks were cached under one VA page (ijc_va,
       read after the generation went up; a fill notes its page before checking the generation, see
       hv_ijc_fill_checked), so only that page's; under none, only the return predictions go; under several, all. */
    uint64_t v = __atomic_exchange_n(&r->ijc_va[pg], 0, __ATOMIC_SEQ_CST);
    if (!hv_knob[HV_K_IJCPAGES]) v = ~0ull;
    if (m->stats_interval) m->stats.code_ijc[!v ? 0 : v == ~0ull ? 2 : 1]++;
    if (!v) v = 1;
    for (int i = 0; i < m->ncpus; i++) {
        HvCpu *c = m->cpus[i];
        if (!c) continue;
        /* Only a CPU may reset its own cache; from any other thread (a device,
           or no CPU running yet) it is a request, or a running CPU could read a
           half-written entry and jump into the wrong code. */
        if (c == hv_self) {
            if (v == ~0ull) {
                hv_ijc_reset(c, 0);
                hv_ijc_reset(c, 1);
            } else {
                hv_ijc_drop_code_page(c, v);
            }
        } else if (v == ~0ull) {
            hv_cpu_post(c, HV_REQ_IJC_RESET);
        } else {
            hv_cpu_post_ijc_page(c, v);
        }
    }
    m->stats.reset_why[4]++;
    /* Skip self-kick when hv_self is not executing in the modified page (e.g. JSC C++ patching a JIT page);
       other CPUs were already kicked by hv_cpu_post / hv_cpu_post_ijc_page above. */
    if (!hv_self || v == ~0ull || v == 1 ||
        ((hv_self->pc & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == (v & ~((1ull << HV_TLB_PAGE_BITS) - 1)))) {
        if (hv_self) hv_cpu_kick(hv_self);
        else hv_machine_kick_all(m);
    }
    return 1;
}

void hv_invalidate_code(HvMachine *m, uint64_t pa) {
    (void)invalidate_code_impl(m, pa, -1, 0);
}

int hv_invalidate_code_trylock(HvMachine *m, uint64_t pa) {
    return invalidate_code_impl(m, pa, -1, 1);
}

void hv_invalidate_code_range(HvMachine *m, uint64_t pa, uint64_t len) {
    if (!len) {
        (void)invalidate_code_impl(m, pa, -1, 0);
        return;
    }
    uint32_t s0 = (uint32_t)((pa & ((1u << HV_TLB_PAGE_BITS) - 1u)) >> 11);
    uint32_t s1 = (uint32_t)(((pa + len - 1u) & ((1u << HV_TLB_PAGE_BITS) - 1u)) >> 11);
    (void)invalidate_code_impl(m, pa, s0 == s1 ? (int)s0 : -1, 0);
}

void hv_dma_written(HvMachine *m, uint64_t pa, uint64_t len) {
    HvRam *r = hv_ram_lookup(m, pa);
    if (!r || !len || len > r->size - (pa - r->pa)) return;
    uint64_t first = (pa - r->pa) >> HV_TLB_PAGE_BITS, last = (pa + len - 1 - r->pa) >> HV_TLB_PAGE_BITS;
    for (uint64_t pg = first; pg <= last; pg++)
        if (__atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE)) hv_invalidate_code(m, r->pa + (pg << HV_TLB_PAGE_BITS));
}

HvMmio *hv_mmio_lookup(HvMachine *m, uint64_t pa) {
    HvCpu *c = hv_self;
    HvPerCpu *p = (c && c->m == m) ? c->pc_state : NULL;
    if (p) {
        uint32_t idx = p->last_mmio;
        if (idx < (uint32_t)m->nmmio) {
            HvMmio *d = &m->mmio[idx];
            if (pa - d->pa < d->size) return d;
        }
    }
    for (int i = 0; i < m->nmmio; i++) {
        HvMmio *d = &m->mmio[i];
        if (pa - d->pa < d->size) {
            if (p) p->last_mmio = (uint32_t)i;
            return d;
        }
    }
    return NULL;
}

void *hv_phys_ptr(HvMachine *m, uint64_t pa, uint64_t len) {
    HvRam *r = hv_ram_lookup(m, pa);
    if (!r || len > r->size - (pa - r->pa)) return NULL; /* pa is in r (hv_ram_lookup) */
    return r->host + (pa - r->pa);
}

/* MMIO is accessed in naturally sized pieces of at most 8 bytes. */
int hv_phys_read(HvMachine *m, uint64_t pa, void *buf, unsigned len) {
    if (!len) return 0;
    void *p = hv_phys_ptr(m, pa, len);
    if (p) {
        memcpy(buf, p, len);
        return 0;
    }
    HvMmio *d = hv_mmio_lookup(m, pa);
    if (!d || len > 8) return -1;
    if (!d->self_locked) hv_dev_lock(m);
    uint64_t v = d->read ? d->read(d->opaque, pa - d->pa, len) : 0;
    if (!d->self_locked) hv_dev_unlock(m);
    memcpy(buf, &v, len);
    if (m->log >= 3)
        fprintf(stderr, "mmio read  %s+%llx size %u = %llx pc %llx\n", d->name, (unsigned long long)(pa - d->pa), len,
                (unsigned long long)v, (unsigned long long)m->access_pc);
    return 0;
}

int hv_phys_write(HvMachine *m, uint64_t pa, const void *buf, unsigned len) {
    if (!len) return 0; /* the pages it touches are counted from its last byte */
    HvRam *r = hv_ram_lookup(m, pa);
    if (r && len <= r->size - (pa - r->pa)) {
        if (r->readonly) return 0; /* ROM: writes are ignored */
        uint64_t off = pa - r->pa;
        if (m->watch_pa && m->watch_pa - pa < len) {
            uint64_t v = 0;
            memcpy(&v, (const uint8_t *)buf + (m->watch_pa - pa), len - (m->watch_pa - pa) < 8 ? len - (m->watch_pa - pa) : 8);
            fprintf(stderr, "hengevm: watch: write to pa %llx = %llx (%u bytes at pa %llx) by pc %llx\n",
                    (unsigned long long)m->watch_pa, (unsigned long long)v, len, (unsigned long long)pa,
                    (unsigned long long)m->access_pc);
        }
        uint64_t first = off >> HV_TLB_PAGE_BITS, last = (off + len - 1) >> HV_TLB_PAGE_BITS;
        if (first == last && !__atomic_load_n(&r->code_pages[first], __ATOMIC_ACQUIRE)) {
            memcpy(r->host + off, buf, len);
            return 0;
        }
        const uint8_t *src = buf;
        for (uint64_t pg = first; pg <= last; pg++) {
            uint64_t pg_lo = pg << HV_TLB_PAGE_BITS, pg_hi = pg_lo + (1ull << HV_TLB_PAGE_BITS);
            uint64_t seg_lo = off > pg_lo ? off : pg_lo;
            uint64_t seg_hi = off + len < pg_hi ? off + len : pg_hi;
            size_t seg_len = (size_t)(seg_hi - seg_lo);
            const uint8_t *seg_src = src + (seg_lo - off);
            if (!__atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE)) {
                memcpy(r->host + seg_lo, seg_src, seg_len);
                continue;
            }
            /* Skip code invalidation when the written bytes are identical to existing guest RAM. */
            if (memcmp(r->host + seg_lo, seg_src, seg_len) == 0) continue;
            memcpy(r->host + seg_lo, seg_src, seg_len);
            uint64_t smask = code_sub_mask(seg_lo, seg_len);
            __atomic_add_fetch(&r->write_seq[pg], 1, __ATOMIC_SEQ_CST);
            if (__atomic_load_n(&r->code_sub[pg], __ATOMIC_SEQ_CST) & smask)
                hv_invalidate_code_range(m, r->pa + seg_lo, seg_len); /* overlaps a 256-byte chunk holding translated code */
        }
        return 0;
    }
    HvMmio *d = hv_mmio_lookup(m, pa);
    if (!d || len > 8) return -1;
    uint64_t v = 0;
    memcpy(&v, buf, len);
    if (m->log >= 3)
        fprintf(stderr, "mmio write %s+%llx size %u = %llx pc %llx\n", d->name, (unsigned long long)(pa - d->pa), len,
                (unsigned long long)v, (unsigned long long)m->access_pc);
    if (!d->self_locked) hv_dev_lock(m);
    if (d->write) d->write(d->opaque, pa - d->pa, v, len);
    if (!d->self_locked) hv_dev_unlock(m);
    return 0;
}

void hv_cpu_reset(HvCpu *cpu, HvMachine *m) {
    hv_cpu_reset_index(cpu, m, 0);
}

static void hv_percpu_ensure(HvPerCpu *p) {
    if (p->ijc) return;
    p->ijc = calloc(HV_IJC_TABLES * HV_IJC_TABLE_BYTES / 8, 8);
    p->ucode = calloc(1u << HV_UCODE_BITS, 8);
    p->cid_chunks = calloc(65536, sizeof *p->cid_chunks);
    for (int k = 0; k < HV_STASHES; k++) {
        p->stash[k].slot = calloc(HV_STASH_CAP, sizeof *p->stash[k].slot);
        p->stash[k].ent = calloc(HV_STASH_CAP, sizeof *p->stash[k].ent);
    }
}

void hv_cpu_reset_index(HvCpu *cpu, HvMachine *m, uint32_t index) {
    /* Everything but m and pc_state: other CPUs' TLBIs read those of a CPU
       being started (PSCI CPU_ON) at any time. */
    _Static_assert(offsetof(HvCpu, m) < offsetof(HvCpu, pc_state), "HvCpu layout");
    size_t a = offsetof(HvCpu, m), b = offsetof(HvCpu, pc_state);
    memset(cpu, 0, a);
    memset((char *)cpu + a + sizeof cpu->m, 0, b - a - sizeof cpu->m);
    memset((char *)cpu + b + sizeof cpu->pc_state, 0, sizeof *cpu - b - sizeof cpu->pc_state);
    cpu->m = m;
    cpu->index = index;
    cpu->cntvoff = m->cntvoff;
    cpu->pc_state = &m->percpu[index];
    m->cpus[index] = cpu;
    if (m->ncpus <= (int)index) m->ncpus = (int)index + 1;
    if (index == 0) m->cpu = cpu;
    HvPerCpu *p = cpu->pc_state;
    hv_percpu_ensure(p);
    /* Ids start over, so entries tagged with the old ones must go. */
    hv_ijc_empty(p, 0xffff);
    memset(p->ijc_keyed, 0, sizeof p->ijc_keyed);
    p->ijc_keyed_count = 0;
    memset(p->ijc_pages, 0, sizeof p->ijc_pages);
    memset(p->ijc_hint, 0, sizeof p->ijc_hint);
    memset(p->jc, 0, sizeof p->jc);
    memset(p->wc_ent, 0, sizeof p->wc_ent);
    p->wc_tcr = 0;
    p->wc_gen[0] = p->wc_gen[1] = 0;
    p->wc_seen_gen[0] = p->wc_seen_gen[1] = 0;
    p->shared_ttbr0 = 0;
    p->shared_ijc_cid = 0;
    p->shared_ijc_attrs = 0;
    p->shared_ijc_seed_ttbr0 = 0;
    memset(p->shared_ijc_avail, 0, sizeof p->shared_ijc_avail);
    memset(p->shared_ijc_cached, 0, sizeof p->shared_ijc_cached);
    memset(p->shared_ijc_l2, 0, sizeof p->shared_ijc_l2);
    cpu->ijc_shared_salt = 0;
    if (hv_knob[HV_K_MEMRANGE]) {
        if (!p->mem_va2g[0]) p->mem_va2g[0] = calloc(257, sizeof(uint64_t));
        if (!p->mem_va2g[1]) p->mem_va2g[1] = calloc(257, sizeof(uint64_t));
        if (p->mem_va2g[0]) memset(p->mem_va2g[0], 0, 257 * sizeof(uint64_t));
        if (p->mem_va2g[1]) memset(p->mem_va2g[1], 0, 257 * sizeof(uint64_t));
    }
    cpu->mem_va2g[0] = (uint64_t)(uintptr_t)p->mem_va2g[0];
    cpu->mem_va2g[1] = (uint64_t)(uintptr_t)p->mem_va2g[1];
    cpu->ijc = (uint64_t)(uintptr_t)p->ijc;
    cpu->lines_ptr = (uint64_t)(uintptr_t)&p->irq_line;
    for (int t = 0; t < HV_IJC_TABLES; t++) cpu->ijc_tab[t] = (uint64_t)(uintptr_t)(p->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8));
    hv_ret_clear(cpu);
    cpu->next_cid = 1;
    cpu->kernel_gen = 1;
    cpu->ijc_salt[1] = 1ull << 48;
    hv_ijc_switch(cpu);
    cpu->exit_routine = (uint64_t)hv_exit;
    cpu->helper_routine = (uint64_t)hv_helper_entry;
    cpu->helper_thunk = (uint64_t)hv_helper_thunk;
    cpu->chain_thunk = (uint64_t)hv_chain_thunk;
    cpu->ijc_thunk = (uint64_t)hv_ijc_thunk;
    cpu->xjump_thunk = (uint64_t)hv_xjump_thunk;
    cpu->slow_thunk = (uint64_t)hv_slow_thunk;
    cpu->exit_thunk = (uint64_t)hv_exit_thunk;
    cpu->chain_slot_thunk = (uint64_t)hv_chain_slot_thunk;
    cpu->xjump_slot_thunk = (uint64_t)hv_xjump_slot_thunk;
    cpu->ijc_miss_thunk = (uint64_t)hv_ijc_miss_thunk;
    cpu->ret_miss_thunk = (uint64_t)hv_ret_miss_thunk;
    cpu->pic_miss_thunk = (uint64_t)hv_pic_miss_thunk;
    cpu->refill_thunk = (uint64_t)hv_refill_thunk;
    cpu->commpage_tb = 0xfffffc088ull;
    cpu->slot_info = (uint64_t)(uintptr_t)m->slot_info;
    cpu->slots = (uint64_t)(uintptr_t)m->slots;
    cpu->el = 1;
    cpu->spsel = 1;
    cpu->daif = HV_PSTATE_DAIF;
    cpu->excl_addr = ~0ull;
    cpu->win2_tag = ~0ull;
    cpu->win2_base = 0;
    cpu->win2b_tag = ~0ull;
    cpu->win2b_base = 0;
    cpu->kwin_tag = ~0ull;
    cpu->kwin_base = 0;
    cpu->swin_base = 0;
    /* Architectural reset value has the MMU and caches off; RES1 bits set. */
    cpu->sctlr_el1 = 0x30d00980; /* RES1 bits, and ITD and SED, which read as 1 without AArch32 at EL0 */
    cpu->nkernel_fills = HV_KERNEL_FILLS + 1; /* nothing is logged yet: make every entry invalid */
    if (hv_window_attach(cpu) != 0) abort(); /* translated code already counts on it: hv_window_reserve first */
    hv_tlb_flush(cpu);
}
