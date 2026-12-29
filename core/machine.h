#ifndef HENGEVM_MACHINE_H
#define HENGEVM_MACHINE_H

#include <pthread.h>
#include <stdint.h>

#include "cpu.h"
#include "jit_region.h"

/* Guest physical memory: RAM regions backed by host memory, and MMIO regions
   handled by device callbacks. The fast path only ever sees RAM. */
typedef struct HvRam {
    uint64_t pa, size;
    uint8_t *host;
    int readonly;
    uint8_t *code_pages; /* one byte per 16 KB page: a translated block came from here (2^pages_log2 of them) */
    uint32_t pages_log2;
    uint32_t *page_gen;  /* per page: bumped to invalidate straddling or full-page blocks */
    uint32_t *sub_gen;   /* per 2 KB slice (8 per 16 KB page): bumped for single-slice SMC without invalidating the other 7 slices */
    uint8_t *straddle_sub; /* per 16 KB page: 8-bit mask of slices overlapped by a multi-slice block (sub_idx == 8) */
    uint64_t *code_sub;  /* per 16 KB page: 64-bit bitmap of 256-byte chunks holding translated blocks */
    uint32_t *code_blocks; /* per 16 KB page: live translated blocks in cache; dropping to 0 unprotects recycled pages */
    uint32_t *write_seq; /* per 16 KB page: bumped by writes to code pages to synchronize with code_sub */
    uint64_t *wr_slot;   /* per 16 KB page: up to 4 writable TLB slots (16-bit slot+1 each; top 0xffffu = overflow) */
    /* Per page: the VA page (| 2) its blocks have been cached as branch targets under since its code last changed;
       0 none, ~0 more than one. So a code change drops just those cached targets (hv_invalidate_code). */
    uint64_t *ijc_va;
    /* Per page: the exits from other pages chained into it (a slot + 1, 0 none), listed through HvMachine.slot_xnext,
       so its code changing unchains just those (it scanned every such exit, under the translation lock: 2.3% of the
       phone's busy time at a login, and the other CPUs waited for the lock). */
    uint32_t *xhead;
    size_t npages;
    uint32_t ro_entry;   /* mach_port_t (VM_PROT_READ memory entry) for 1-syscall vm_map RO aliases */
} HvRam;

typedef struct HvMmio {
    uint64_t pa, size;
    void *opaque;
    uint64_t (*read)(void *opaque, uint64_t off, unsigned size);
    void (*write)(void *opaque, uint64_t off, uint64_t val, unsigned size);
    const char *name;
    int self_locked;     /* the device takes its own lock (the GIC): no device lock around it */
} HvMmio;

typedef struct HvBlock {
    uint64_t va, pa;
    uint16_t flags;      /* HV_BLOCK_* state the translation depends on */
    uint8_t maker;       /* the CPU that translated it (index + 1; 0: not a CPU, as in tests) */
    uint8_t sub_idx;     /* 2 KB slice index (0..7) for sub_gen, or 8 for multi-slice (checks page_gen) */
    uint32_t gen;        /* sub_gen[(pg<<3)|sub_idx] if sub_idx<8, else page_gen[pg] when translated */
    uint32_t ninsns;
    uint32_t jit_gen;    /* full flushes when it was made */
    struct HvRam *ram;   /* where its page lives, for a quick staleness check */
    uint64_t pg;
    uint32_t *code;
    struct HvBlock *next;
} HvBlock;

#define HV_BLOCK_EL1     1u      /* translated for EL1 (selects tlb[1]) */
#define HV_BLOCK_FPOFF   2u      /* CPACR_EL1.FPEN traps FP/SIMD at this EL */
#define HV_BLOCK_SPX     4u      /* EL1 with SPSel = 1 (SP_EL1 in use, SP_EL0 banked) */
#define HV_BLOCK_PAN     8u      /* EL1 with PSTATE.PAN set (selects TLB table 2) */
#define HV_BLOCK_NOGROUP 16u     /* translated without memory groups (rare page-crossing/fault fallback) */

_Static_assert((HV_BLOCK_EL1 | HV_BLOCK_FPOFF | HV_BLOCK_SPX | HV_BLOCK_PAN | HV_BLOCK_NOGROUP) <= UINT16_MAX, "HvBlock.flags width");

#define HV_MAX_RAM 8
#define HV_MAX_MMIO 48
#define HV_BLOCK_HASH (1 << 22) /* one bucket per block: chains are walked on every front-cache miss */
#define HV_JC_BITS 16
#define HV_MAX_BLOCKS (3 << 20) /* a macOS boot runs well over a million distinct blocks; a full flush retranslates them all */
#define HV_PROF_RING (1 << 16)
#define HV_MAX_SLOTS (6 << 20)  /* chainable exits: about two per block */
#define HV_FLUSH_EVICT 2        /* flush_pending: the code cache is full; taking back its oldest segment will do */

/* Counters for --stats: where the time goes. */
typedef struct HvStats {
    uint64_t blocks, translations, block_flushes;
    uint64_t evictions, evict_ticks, evict_blocks, evict_unchained; /* code-cache segments taken back, host ticks it took, blocks dropped, chained exits undone */
    uint64_t evict_phase[3];  /* of those ticks: caches, blocks and hash; the slots; the instruction-cache lines */
    uint64_t flush_smc, flush_ic, flush_full;  /* why translations were dropped */
    uint64_t chained, ijc_fills, ijc_resets;
    uint64_t xchained;
    uint64_t kick_src[5];     /* exit_req set by: a request (TLBI), hv_cpu_wake, kick_all, hv_machine_wake, the CPU itself */        /* of them, exits to another page (TLB-checked) */
    uint64_t syncs, sync_ticks;        /* TLBI acks waited for, and host ticks spent waiting */
    uint64_t sync_len[4], sync_len_ticks[4]; /* those waits by length: under 10 us, 100 us, 1 ms, longer */
    uint64_t sync_probe[4];            /* a wait 100 us long looks at the other CPU: thread off a core, on one, mid walk, mid cache fill */
    uint64_t sync_phase[6];            /* a wait 1 ms long: the other CPU running (guest code or dispatcher), translating, in a helper,
                                          waiting for acks itself, at the flush barrier; or its thread off a core */
    uint64_t dev_waits, dev_wait_ticks; /* device lock taken while another CPU held it */
    uint64_t tr_waits, tr_wait_ticks;   /* translation lock likewise */
    uint64_t words_inline, words_ool, words_pool; /* translated code size by part */
    uint64_t refills;
    uint64_t refill_el0_va[4]; /* EL0 light refills by guest VA: the shared region (6-14 GB), elsewhere below 64 GB, below 512 GB, above (how much a direct-mapped window could cover) */
    uint64_t refill_el0_va32[16]; /* 32 GB VA buckets [0, 512 GB) for sizing a secondary heap window */
    uint64_t refill_map[2][3]; /* light refills by EL (0, 1) and the guest mapping they found: a 16 KB page, a block up to 32 MB, a bigger block */
    uint64_t wc_hits, wc_misses; /* L2 page-walk cache (HV_WALK_CACHE) hits and misses */
    uint64_t ijc_light;       /* branch-cache misses resolved without the dispatcher (hv_ijc_resolve) */         /* TLB misses filled by the light path (hv_tlb_refill) */
    uint64_t stash_saves, stash_hits, stash_entries; /* user TLB entries kept across process switches */
    uint64_t code_protects;   /* pages that became code (every CPU's TLB scanned for writable entries) */
    uint64_t tlb_miss_kind[4]; /* TLB misses: EL0 empty, EL0 other page there, EL1 empty, EL1 other page there */
    uint64_t win_maps, win_misses, win_miss_why[6]; /* HV_EL0_WINDOW faults: mapped, fallback, by cause (0=dummy,1=algn,2=w1_notlb/ro,3=w1_code/prot,4=w2_unlatched,5=w2_fail) */
    uint64_t win_pages, win_switches, win_pool_hits, win_pool_misses, win_evicts; /* HV_EL0_WINDOW pool & batch stats */
    uint64_t win2_maps, win2_pages, win2_latches; /* HV_WIN2 secondary sliding heap window stats */
    uint64_t swin_maps, swin_pages, swin_misses;  /* HV_EL0_WINDOW=2 global RO shared-dyld [6,14GB) window stats */
    uint64_t kwin_maps, kwin_pages, kwin_misses, kwin_latches; /* HV_EL1_WINDOW global kernel direct RAM window stats */
    uint64_t shared_keeps, shared_kept, shared_bad; /* HV_SHARED_KEEP: switches that kept shared-table entries live, entries kept, checks that found one stale */
    uint64_t shared_ijc_fills; /* HV_SHARED_IJC: dyld shared-region EL0 IJC fills placed under shared_ijc_salt */
    uint64_t stash_stale;     /* process switches that found the stash dropped by a TLBI meanwhile */
    uint64_t slow_why[6];
    uint64_t small_pages;     /* of the TLB misses above: the guest maps the page with a granule under 16 KB (4 KB), which the TLB cannot hold */
    struct { uint64_t mb, n; } small_at[8]; /* where (VA >> 20, bit 0 = EL1) the first 8 such regions were */     /* slow accesses by cause: MMIO, code-page write, page end, TLB miss, other, TLB entry there but mismatched */
    uint64_t slow_kind[12];   /* hv_mem_emulate calls by HV_MEM_* kind */
    uint64_t light_kind[4];
    uint64_t light_fail[4];
    uint64_t light_walks;
    uint64_t fast_resumes;
    uint64_t fr_fail[5];    /* SVCs and ERETs that went to their block without the dispatcher */
    uint64_t protect_kind[3]; /* a page becoming code, per CPU: not mapped writable, one entry, scan */
    uint64_t light_region[2]; /* user light fills: in the shared region (0x18..0x28 << 28), elsewhere */
    uint64_t chained_early;   /* exits chained as their block was placed */
    uint64_t wfe_waits;       /* WFEs that waited on the monitored word in place */
    uint64_t kind_insns[16], kind_words[16]; /* --stats: inline words by instruction kind (HvInsnKind), as translated */
    uint64_t posted_kind[4];
    uint64_t race_kind[3];    /* remote drops that raced: walk under way, cache fill under way, either during the drop */
    uint64_t race_other_page; /* HV_WALK_LOG: drops not counted as raced, the walks meanwhile being of other pages */  /* TLBIs other CPUs had to do themselves: a page or small range that raced, a big range, the rest (ASID, all) */
    uint64_t range_spared;    /* big user-range TLBIs that needed no cached targets dropped */
    uint64_t code_ijc[3];     /* code changes: no cached target into the page, its VA page's targets dropped, all dropped (HV_IJC_PAGES) */
    uint64_t ijc_reset_kind[4]; /* whole branch-cache drops: user half, kernel half, one process's by TLBI ASID, one process's by a range of 64 MB or more */
    uint64_t kernel_ranges;   /* big kernel-range TLBIs, dropped by range rather than with everything */
    uint64_t tlb_range_flushes; /* and that dropped only the TLB entries in the range */     /* of hv_ijc_resolve's lookups, ones that walked for the target page */   /* hv_ijc_resolve could not: chaining off/odd target, filters full, no TLB entry, block not made yet */   /* the same for hv_ijc_resolve's fills */
    uint64_t fill_kind[4];    /* ijc fills into an empty slot, over another live salt, over the same salt, over a dead salt */
    uint64_t flush_why[8];
    uint64_t flush_after_switch[4];
    uint64_t flush_checked, flush_check_entries, flush_check_bad, flush_check_af; /* HV_SWITCH_FLUSH=2: flushes checked, entries walked, out of date (the flush was done), only the access flag */
    uint64_t flush_skipped;   /* TLBI all here right after a process switch, left out (HV_SWITCH_FLUSH=1) */
    uint64_t flush_skipped_late; /* of them, 20-200 us after the switch at a PC seen within 20 us of one (HV_SWITCH_FLUSH=3) */ /* TLBI all here, by time since this CPU's last TTBR0 change: <2 us, <20 us, <200 us, later */
    struct { uint64_t pc, n; } flush_pc[8]; /* where TLBI all here comes from (first 8 PCs seen) */    /* whole-TLB flushes: TLBI all (local), TLBI all (shared), SCTLR, TTBR1, TCR, MAIR, range of everything, requests overflowed */
    uint64_t reset_why[8];    /* cache drops: full flush, TLBI by ASID, TLBI user VA, TLBI kernel VA, code change, user VA in every ASID (whole user half), keyed filter full, big user range */
    uint64_t why[6];          /* dispatcher entries by cause: chain fill, kick, exception/sysreg, interrupt, cached target, cache miss */
    uint64_t miss_kind[7];    /* cache misses by the branch that missed: RET, BR/BLR, B/BL, conditional, MSR, other, unknown */
    uint64_t recent[16];      /* debugging: the last blocks the dispatcher entered (pc | el) */
    struct { uint64_t from, to, spsr; uint32_t kind, el; } elchg[16]; /* debugging: last exception entries (kind = type) and ERETs (kind 9) */
    uint32_t nelchg;
    uint64_t nrecent;
    uint64_t translate_ticks, translated_insns, translated_words; /* time spent translating, guest and host code size */
    uint64_t retrans_va, retrans_pa, retrans_vapa; /* translations of a VA, PA, and VA+PA translated before: diagnostics */
    uint64_t tpl_hits, tpl_batch; /* PA-keyed relocatable template cache hits and batch-cloned same-page blocks */
    uint64_t helper[12];      /* by HV_OP_* */
    uint64_t tlb_flushes, fetch_walks, exceptions, interrupts;
    uint64_t wfi, wfi_ticks;  /* WFI exits, host ticks spent asleep */
} HvStats;

#define HV_MAX_CPUS 8
_Static_assert(HV_MAX_CPUS <= UINT8_MAX, "HvBlock.maker width");
_Static_assert(sizeof(HvBlock) == 64, "HvBlock must stay 64 bytes (1 cache line)");
#define HV_WRITE_BLOOM_BITS 32768u /* 4 KB per-CPU L1d-hot bloom filter of RAM pages mapped writable */
#define HV_WRITE_BLOOM_WORDS (HV_WRITE_BLOOM_BITS / 64u)

/* What each CPU has to itself and keeps across hv_cpu_reset (tests copy HvCpu
   structs around, so it lives here, by CPU index): its indirect-branch cache and
   the filters for dropping entries from it, the front cache of blocks, its
   interrupt lines and its wakeup. */
/* A process's user TLB entries, put aside when it is switched out (TTBR0 now
   names another address space) and put back when it comes back, as a TLB
   tagged by ASID keeps them. Any TLBI that could touch the address space
   (here or from another CPU) bumps gen; a stash whose gen moved is dropped. */
#define HV_STASHES 16
#define HV_STASH_CAP 4096
typedef struct HvTlbStash {
    uint64_t ttbr0;      /* the address space (0: empty); read by other CPUs */
    uint32_t gen;        /* bumped by TLBIs (atomic) */
    uint32_t saved_gen;  /* gen when the entries were saved */
    uint32_t n;
    uint64_t used;       /* for replacing the least recently saved */
    uint16_t *slot;      /* slot << 2 | table, as user_fills */
    HvTlbEntry *ent;
} HvTlbStash;

#define HV_WALK_CACHE_SETS 128
#define HV_WALK_CACHE_WAYS 2
#define HV_WALK_CACHE_SIZE (HV_WALK_CACHE_SETS * HV_WALK_CACHE_WAYS)
typedef struct HvWalkCacheEntry {
    uint64_t tag;       /* valid when bit 0 is set: region << 4 | hi << 3 | granule << 1 | 1 */
    uint64_t ttbr_base; /* TTBR0/TTBR1 base PA this entry belongs to (survives TTBR switches) */
    uint64_t l3_val;    /* (uintptr_t)l3_host | ap_table[1:0] | pxn_table[2] | uxn_table[3] */
    uint64_t pad;       /* 32 B/entry so both ways of a 2-way set share one 64 B half-line */
} HvWalkCacheEntry;
_Static_assert(sizeof(HvWalkCacheEntry) == 32, "HvWalkCacheEntry 2-way set alignment");

typedef struct HvPerCpu {
    /* Interrupt lines into this CPU, driven by the GIC. First and together:
       translated code reads both with one load (HvCpu.lines_ptr). Isolated on
       its own 128 B Apple Silicon cache line from local-only IJC fields. */
    _Alignas(128) int irq_line;
    int fiq_line;
    _Alignas(128) uint64_t *ijc; /* indirect-branch cache tables (cpu->ijc points here) */
    uint64_t ijc_pages[2][1024]; /* hashed bitmap of the user pages any process cached targets in (for all-ASID TLBIs) */
    /* Hashed bitmap of (page, salt) pairs with cached targets: a TLBI for one
       address space drops its entries only if that address space cached
       something in the page. A new salt makes old bits meaningless, so this is
       only cleared (with the whole cache) when it gets an eighth full. */
    uint64_t ijc_keyed[1 << 14];
    uint32_t ijc_keyed_count;
    uint32_t ijc_tables_used; /* bit per flags value whose table was ever filled */
    /* Exactly which (user id, user page) pairs have cached targets: a hash set,
       so unmapping a big range of one address space drops only its code pages'
       entries instead of the whole address space's. Emptied with the user half. */
    uint64_t *ucode;
    uint32_t ucode_count;
    /* Per user id: which 32 MB chunks of its VA (hashed into 256) have cached
       targets, so a TLBI for a big range elsewhere (data, nearly always) drops nothing. */
    uint64_t (*cid_chunks)[4];
    uint64_t last_fill[2][64];
    /* Per half, hashed by (page ^ salt): which 256-byte pieces of the page have
       cached targets, so dropping a page clears 64 entries per piece instead of
       all 4096. A slot two keys wanted is spoiled (key ~0: scan it all); only
       this CPU empties one again, after clearing its page. */
    struct { uint64_t key, bits; } ijc_hint[2][4096];   /* page ^ salt of the last fill in each half: its filter bits are set already */
    /* Direct-mapped cache in front of the hash, with the VA beside the block so
       a slot holding another block is passed over without reading it. */
    struct { uint64_t va; struct HvBlock *b; } jc[1 << HV_JC_BITS];
    /* WFI sleeps on this; device threads, the GIC and other CPUs signal it. */
    pthread_mutex_t wake_mu;
    pthread_cond_t wake_cv;
    uint32_t wake_pending;
    int sleeping; /* 1 while inside wait_for_interrupt / wait_while_off (Dekker paired with wake_pending) */
    uint64_t blocks;
    uint64_t recent[16];
    uint32_t nrecent;
    uint32_t last_mmio;          /* per-CPU last-hit m->mmio[] index for O(1) MMIO bursts */
    const uint8_t *vtimer_level; /* &gic->cpu[i].level[HV_PPI_VTIMER], for lock-free fast MSR CNTV_TVAL/CVAL */
    /* Work other CPUs ask of this one (only the owner may touch its TLB and
       branch cache while it runs). Posting bumps req_seq; the owner does the
       work at its next dispatcher entry and publishes ack_seq. */
    pthread_mutex_t req_mu;
    uint32_t req_flags;          /* HV_REQ_* */
    uint32_t nreq;
    struct { uint32_t op1, crn, crm, op2; uint64_t xt; } req[64]; /* TLBIs to apply */
    uint32_t nijc_page;
    uint64_t ijc_page[16];       /* code changed: cached targets to forget (hv_ijc_drop_code_page), queued as req */
    _Alignas(128) uint64_t req_seq;
    _Alignas(128) uint64_t ack_seq;
    /* active: inside the dispatcher loop (0 while parked: WFI, powered off, at a
       flush barrier). tlb_live: active and not itself waiting for acks, i.e. it
       may be using TLB entries right now. */
    int active, tlb_live;
    uint32_t ack_waiters;        /* CPUs asleep in hv_cpu_sync waiting for ack_seq to move (HV_SYNC_WAIT) */
    _Alignas(128) uint32_t walk_seq; /* odd while it walks page tables and fills its TLB (see hv_tlbi_drop_remote_va) */
    uint64_t walk_page[8];       /* the page walk k (walk_seq 2k -> 2k+1) fills, at [k % 8]; HV_WALK_ANY: a process switch */
    _Alignas(128) uint32_t ijc_seq;  /* odd while it checks a block's mapping in its TLB and caches it (hv_ijc_fill_checked) */
    uint64_t ijc_va[8];          /* the block VA ijc fill k (ijc_seq 2k -> 2k+1) checks, at [k % 8] */
    uint32_t thread;             /* its host thread (mach_port_t), for --stats: is a CPU waited for running at all */
    pthread_t pthread;           /* its host pthread, for QoS priority inheritance during hv_cpu_sync */
    uint8_t phase;               /* for --stats, what a CPU others wait on is doing: HV_PHASE_* */
    HvTlbStash stash[HV_STASHES];
    struct HvWindow *win;    /* HV_EL0_WINDOW (window.c): kept when the CPU is reset */
    uint64_t stash_clock;
    uint64_t shared_ttbr0;      /* HV_SHARED_KEEP: last user TTBR0 whose shared-region entries stayed live across dummy TTBR0 */
    uint64_t shared_kept_ttbr0; /* HV_SHARED_KEEP: current ttbr0_el1 whose shared_fills[] were verified/kept by last switch */
    uint16_t shared_ijc_cid; /* HV_SHARED_IJC: shared dyld-region EL0 IJC cid (0 = none yet) */
    uint64_t shared_ijc_attrs;      /* L0/L1 hierarchical table attrs for shared_ijc_l2 */
    uint64_t shared_ijc_seed_ttbr0; /* last real user TTBR0 held across dummy TTBR0 before discovery */
    uint64_t shared_ijc_avail[4];   /* 256-bit mask of 32 MB shared chunks verified across 2 distinct L2 tables */
    uint64_t shared_ijc_cached[4];  /* subset of shared_ijc_avail with >=1 block cached under shared_ijc_cid */
    uint64_t shared_ijc_l2[256];    /* expected L2 descriptors for shared_ijc_avail chunks */
    _Alignas(64) HvWalkCacheEntry wc_ent[HV_WALK_CACHE_SIZE];
    uint64_t wc_tcr;
    uint32_t wc_gen[2], wc_seen_gen[2]; /* [0] user (TTBR0), [1] kernel (TTBR1) */
    uint64_t seen_pub_seq;   /* last m->jit_pub_seq this CPU synchronized with ISB */
    _Alignas(128) uint64_t seg_hits[HV_JIT_MAX_SEGS]; /* per-CPU block resolution hits per JIT segment (no cross-CPU atomic ping-pong) */
    uint64_t write_bloom[HV_WRITE_BLOOM_WORDS]; /* RAM pages mapped writable since last full TLB flush */
} HvPerCpu;
_Static_assert(offsetof(HvPerCpu, fiq_line) == offsetof(HvPerCpu, irq_line) + 4, "irq_line and fiq_line must be adjacent for 8-byte load");

enum { HV_PHASE_RUN, HV_PHASE_TRANSLATE, HV_PHASE_HELPER, HV_PHASE_SYNC, HV_PHASE_FLUSH };
#define HV_REQ_TLB_ALL 1u   /* drop the whole TLB and branch cache */
#define HV_REQ_IJC_RESET 2u /* drop the branch cache (code changed) */

typedef struct HvMachine {
    int locks_initialized;
    HvRam ram[HV_MAX_RAM];
    int nram;
    HvRam *main_ram;     /* the largest region: guest RAM */
    HvMmio mmio[HV_MAX_MMIO];
    int nmmio;

    HvJitRegion jit;
    _Alignas(128) uint64_t jit_pub_seq; /* bumped on every block publish so readers only ISB when another CPU published */
    _Alignas(128) HvBlock *hash[HV_BLOCK_HASH];
    HvBlock *blocks;
    int nblocks;
    uint32_t max_blocks, max_slots; /* sized from the JIT region (machine.c) */
    _Alignas(128) int flush_pending; /* set by helpers; the dispatcher flushes once the block has left. HV_FLUSH_EVICT: only room is needed */

    void *gic;
    /* Devices: called between blocks every so often and while the CPU waits.
       Returns the host time (mach_absolute_time units) of the next timer event, or 0. */
    uint64_t (*tick)(struct HvMachine *m, HvCpu *cpu);
    /* Timer-only tick (no device lock or device polling): called immediately on timer MSR writes. */
    uint64_t (*timer_tick)(struct HvMachine *m, HvCpu *cpu);
    void *tick_opaque;
    /* GIC CPU interface system registers (ICC_*_EL1), reg = op0:op1:CRn:CRm:op2. */
    uint64_t (*icc_read)(struct HvMachine *m, HvCpu *cpu, uint32_t reg);
    void (*icc_write)(struct HvMachine *m, HvCpu *cpu, uint32_t reg, uint64_t v);

    /* Account compatibility (host/legacy_vmm.c): the one instruction in XNU's
       vmm-present sysctl handler whose answer account/activation/cloud processes
       receive. Set before CPUs start and never changed while they run. */
    int (*compat_match)(HvCpu *cpu, uint64_t pc);
    void (*compat_apply)(HvCpu *cpu);
    uint64_t compat_pc;          /* verified handler site, 0 until seen */
    uint32_t compat_proc_comm;   /* kernel profile's proc command offset */

    uint64_t stop_pc;    /* tests: leave the dispatcher when pc reaches this */
    void (*stop_hook)(HvCpu *cpu); /* debugging: call this there instead of leaving */
    uint64_t stop_pc2;   /* debugging: a second such place */
    uint32_t jit_gen;    /* full flushes so far, as blocks see them (HV_JIT_POISON checks) */
    int gen_checks;
    int trace;           /* print every block entered */
    int log;             /* 1: unknown sysregs, undefined instructions, unmapped accesses; 2: also every exception */
    int slow_mem;        /* tests: send every load and store through hv_mem_emulate */
    int no_fast_resume;  /* HV_NO_FAST_RESUME: disable fast SVC/ERET resume without dispatcher */
    uint64_t switch_flush_pc[16]; /* HV_SWITCH_FLUSH>=3: kernel PCs of TLBI VMALLE1 seen within 20 us of a TTBR0 change */
    uint64_t stat_slow_mem; /* hv_mem_emulate calls */
    uint64_t access_pc;  /* guest PC of the load/store being emulated, for logs */
    uint64_t watch_va;   /* debugging: log every write that touches this guest VA (0: off) */
    uint64_t watch_pa;   /* debugging: the same by physical address */
    HvStats stats;
    int chain;               /* block chaining and the indirect-branch cache are enabled */
    uint64_t *slots;         /* chainable exits' targets (0: not chained) */
    uint32_t *slot_site;     /* JIT word offset + 1 (0: NULL) of the B chaining rewrites */
    uint32_t *slot_stub;     /* JIT word offset + 1 (0: NULL) of that B's stub while unchained */
    uint32_t *slot_cond;     /* JIT word offset + 1 (0: NULL) of conditional branch retargeted by chaining */
    /* Exits to another page (see put_branch_exit): the host addend the target
       page's TLB entry must hold for the exit to go straight to the chained
       block (0: a same-page exit), and once chained, the target's physical page
       (| 1) so that invalidating its code can unchain it. Doubly linked on HvRam.xhead
       through slot_xnext/slot_xprev (slot + 1, 0 at the ends) for O(1) removal on eviction. */
    uint64_t *slot_xa;
    uint32_t *slot_xpa; /* compact ((ram_idx + 1) << 28) | ((pg & 0x1ffffff) << 3) | slice (4 B/slot, O(1) unlink) */
    uint32_t *slot_xnext, *slot_xprev, nxchained;
    HvExitInfo *slot_info;   /* where each exit goes, for its stub's thunk */
    /* Incoming chain list per target JIT segment (slot_tseg = seg + 1 when chained, 0 otherwise)
       and per-source-segment owned slot lists, so evicting one segment is O(segment). */
    uint8_t *slot_tseg;
    uint32_t *slot_tprev, *slot_tnext;
    uint32_t tseg_head[HV_JIT_MAX_SEGS];
    uint32_t seg_tchains[HV_JIT_MAX_SEGS]; /* live incoming chained exits per target JIT segment */
    uint32_t seg_age[HV_JIT_MAX_SEGS], evict_seq;
    uint32_t *seg_slots[HV_JIT_MAX_SEGS];
    uint32_t seg_slots_len[HV_JIT_MAX_SEGS], seg_slots_cap[HV_JIT_MAX_SEGS];
    uint32_t slot_trash_head; /* lock-free singly linked list through slot_xnext for aborted/discarded translations */
    uint64_t kicker_next_wake; /* mach_absolute_time when kicker_thread plans to wake next */
    uint32_t kicker_wake_seq;  /* ulock word bumped when a vCPU arms an earlier timer */
    uint32_t nslots;         /* slots ever handed out since the last full flush (may run past max_slots) */
    /* Slots freed when a code-cache segment was taken back (their exits went with it), handed out again before new
       ones: slot_free[slot_take++] while slot_take < nslot_free. Only changed with every CPU stopped. */
    uint32_t *slot_free, nslot_free, slot_take;
    /* Fixed-size chunks inside m->blocks assigned per JIT segment so eviction only drops one segment's chunks. */
    uint32_t block_chunk, nblock_chunks, free_chunk_head;
    uint16_t *chunk_len, *chunk_seg;
    uint32_t *chunk_next;
    uint32_t seg_chunk_head[HV_JIT_MAX_SEGS], seg_chunk_tail[HV_JIT_MAX_SEGS];
    uint32_t *hash_seen;     /* HV_BLOCK_HASH / 32 bitmap used during eviction to unlink each bucket once */
    HvCpu *cpu;              /* CPU 0: the one that polls devices */
    HvCpu *cpus[HV_MAX_CPUS]; /* every CPU, so device and invalidation code can ask them to leave */
    int ncpus;
    HvPerCpu percpu[HV_MAX_CPUS];
    struct HvWindowPool *win_pool;   /* HV_EL0_WINDOW: machine-wide ASID-pinned persistent window pool */
    struct HvSharedWindow *swin;     /* HV_EL0_WINDOW=2: global 8 GB RO shared-dyld [6,14GB) window */
    struct HvKernelWindow *kwin;     /* HV_EL1_WINDOW: single machine-wide TTBR1 kernel direct RAM window */
    struct HvTplCache *tpl;        /* HV_PA_TPL: PA-keyed relocatable block template cache */
    /* Per-1MB-chunk sorted fault table replacing hot inline `adr xzr, cold_full` markers (-12..16% hot L1i).
       Each 1 MB JIT chunk is filled monotonically by one CPU thread; entries are written before publishing
       wft_len[cid] (RELEASE) and binary-searched async-signal-safely in hv_window_signal (ACQUIRE). */
#define HV_WFT_CHUNK_SHIFT 18u
#define HV_WFT_CHUNK_WORDS (1u << HV_WFT_CHUNK_SHIFT)
#define HV_WFT_CHUNK_CAP   32768u
    struct HvWinFaultEnt { uint32_t fault_off, tlb_off; } *wft_base;
    uint32_t *wft_len;
    uint32_t wft_nchunks;
    int wft_enabled;
    /* With more than one CPU, only the holder of this runs guest code (a fair
       ticket lock, handed over at every kick and while a CPU sleeps). */
    int big_lock_on;
    /* Devices, the GIC and the ICC registers: one CPU at a time (recursive). */
    pthread_mutex_t dev_mu;
    /* Translating and inserting blocks, the JIT region and the slots. */
    pthread_mutex_t tr_mu;
    /* Stopping every CPU to flush all translations. */
    pthread_mutex_t stw_mu;
    pthread_cond_t stw_cv;
    int stw_active;
    pthread_mutex_t big_mu;
    pthread_cond_t big_cv;
    uint64_t big_next, big_serving;
    int stats_interval;  /* seconds between --stats lines, 0 = off */
    /* --profile: host PCs of the CPU thread sampled every millisecond, drained by the stats line. */
    uint64_t *prof;
    uint32_t prof_head, prof_tail;
    /* The host counter when the machine started: every CPU's CNTVOFF, so the guest's virtual counter (its
       mach_absolute_time) starts near 0 as on a Mac or under Virtualization.framework. With the host's own
       count (days of uptime) macOS 12 took the user as idle for that long and put itself to sleep while
       still starting up: its window server never drew. */
    uint64_t cntvoff;
    /* Two-level bloom filter of user code pages translated since last full flush:
       32 MB coarse bloom (4096 bits, ~1.7% occupancy on macOS) skips 98%+ of data-page TLBIs
       before touching the 256K-bit page bloom (32 KB, mixed VA hash), avoiding ret_salt thrashing. */
    uint64_t uexec_32m_bloom[64];
    uint64_t uexec_bloom[4096];
} HvMachine;

static inline uint32_t hv_uexec_chunk_bit(uint64_t va) {
    return (uint32_t)(((va >> 25) * 0x9e3779b97f4a7c15ull) >> 52) & 4095u;
}

static inline uint32_t hv_uexec_page_bit(uint64_t va) {
    return (uint32_t)(((va >> HV_TLB_PAGE_BITS) ^ (va >> 29)) & 262143u);
}

static inline void hv_uexec_mark(HvMachine *m, uint64_t va) {
    uint32_t cb = hv_uexec_chunk_bit(va);
    uint32_t pb = hv_uexec_page_bit(va);
    __atomic_fetch_or(&m->uexec_32m_bloom[cb >> 6], 1ull << (cb & 63u), __ATOMIC_RELAXED);
    __atomic_fetch_or(&m->uexec_bloom[pb >> 6], 1ull << (pb & 63u), __ATOMIC_RELAXED);
}

static inline int hv_uexec_may_have_page(const HvMachine *m, uint64_t page) {
    if (!m) return 1;
    uint32_t cb = hv_uexec_chunk_bit(page);
    if (!((__atomic_load_n(&m->uexec_32m_bloom[cb >> 6], __ATOMIC_RELAXED) >> (cb & 63u)) & 1u)) return 0;
    uint32_t pb = hv_uexec_page_bit(page);
    return ((__atomic_load_n(&m->uexec_bloom[pb >> 6], __ATOMIC_RELAXED) >> (pb & 63u)) & 1u) != 0;
}

static inline uint32_t hv_block_hash(uint64_t va, uint64_t pa, uint32_t flags) {
    uint64_t h = (va >> 2) ^ (pa >> 2) * 0x9e3779b97f4a7c15ull ^ flags;
    return (uint32_t)(h ^ (h >> 29)) & (HV_BLOCK_HASH - 1);
}

static inline uint32_t hv_ram_block_gen(const HvRam *r, uint64_t pg, uint8_t sub_idx) {
    return sub_idx < 8u ? __atomic_load_n(&r->sub_gen[(pg << 3) | sub_idx], __ATOMIC_ACQUIRE)
                        : __atomic_load_n(&r->page_gen[pg], __ATOMIC_ACQUIRE);
}

static inline uint32_t hv_ram_tpl_gen(const HvRam *r, uint64_t pg, uint64_t pa) {
    uint32_t s = (uint32_t)((pa & ((1u << HV_TLB_PAGE_BITS) - 1u)) >> 11);
    return __atomic_load_n(&r->sub_gen[(pg << 3) | s], __ATOMIC_ACQUIRE) ^
           (__atomic_load_n(&r->page_gen[pg], __ATOMIC_ACQUIRE) * 2654435761u);
}

static inline int hv_block_is_live(const HvBlock *b) {
    return !b->ram || hv_ram_block_gen(b->ram, b->pg, b->sub_idx) == b->gen;
}

/* Lock-free: blocks are added (release store) and stale entries may be bypassed (release store, without
   mutating the bypassed block's next pointer); HvBlock storage is only reclaimed during STW eviction/flush. */
static inline HvBlock *hv_block_find_live(HvMachine *m, uint32_t h, uint64_t va, uint64_t pa, uint32_t flags) {
    for (HvBlock *b = __atomic_load_n(&m->hash[h], __ATOMIC_ACQUIRE); b; b = __atomic_load_n(&b->next, __ATOMIC_ACQUIRE))
        if (b->va == va && b->pa == pa && b->flags == flags && hv_block_is_live(b)) return b;
    return NULL;
}

static inline HvBlock *hv_block_find(HvMachine *m, uint32_t h, uint64_t va, uint64_t pa, uint32_t flags, uint32_t gen) {
    (void)gen;
    return hv_block_find_live(m, h, va, pa, flags);
}

int hv_machine_init(HvMachine *m, size_t jit_bytes);
/* The same with JIT memory the host provides (iOS: the region a debugger granted and its writable alias). */
int hv_machine_init_jit(HvMachine *m, void *rx, void *rw, size_t jit_bytes);
void hv_machine_free(HvMachine *m);
int hv_machine_add_ram(HvMachine *m, uint64_t pa, uint64_t size, void *host, int readonly);
int hv_machine_add_mmio(HvMachine *m, uint64_t pa, uint64_t size, void *opaque,
                        uint64_t (*read)(void *, uint64_t, unsigned),
                        void (*write)(void *, uint64_t, uint64_t, unsigned), const char *name);

HvRam *hv_ram_lookup(HvMachine *m, uint64_t pa);
/* Diagnostics: the block whose code starts at or before host address pc (nearest), or NULL. */
HvBlock *hv_block_at(HvMachine *m, const uint32_t *pc);
void hv_reset_block_chunks(HvMachine *m);

static inline uint32_t hv_jit_seg_of(const HvMachine *m, const uint32_t *p) {
    if (!m->jit.seg_words || !p || p < m->jit.base) return 0u;
    size_t seg = (size_t)(p - m->jit.base) / m->jit.seg_words;
    return seg < HV_JIT_MAX_SEGS ? (uint32_t)seg : 0u;
}

static inline uint32_t hv_slot_enc(const HvMachine *m, const uint32_t *p) {
    return p ? (uint32_t)(p - m->jit.base) + 1u : 0u;
}

static inline uint32_t *hv_slot_dec(const HvMachine *m, uint32_t enc) {
    return enc ? m->jit.base + (enc - 1u) : NULL;
}

static inline void hv_slot_tlist_insert(HvMachine *m, uint32_t tseg, uint32_t idx) {
    uint32_t old_head = m->tseg_head[tseg];
    m->slot_tnext[idx] = old_head;
    m->slot_tprev[idx] = 0;
    if (old_head) m->slot_tprev[old_head - 1] = idx + 1u;
    m->tseg_head[tseg] = idx + 1u;
    m->slot_tseg[idx] = (uint8_t)(tseg + 1u);
    m->seg_tchains[tseg]++;
}

static inline void hv_slot_tlist_unlink(HvMachine *m, uint32_t idx) {
    uint8_t ts = m->slot_tseg[idx];
    if (!ts) return;
    uint32_t tseg = (uint32_t)(ts - 1u);
    uint32_t prev = m->slot_tprev[idx], next = m->slot_tnext[idx];
    if (prev) m->slot_tnext[prev - 1] = next;
    else if (m->tseg_head[tseg] == idx + 1u) m->tseg_head[tseg] = next;
    if (next) m->slot_tprev[next - 1] = prev;
    if (m->seg_tchains[tseg]) m->seg_tchains[tseg]--;
    m->slot_tseg[idx] = 0;
    m->slot_tprev[idx] = 0;
    m->slot_tnext[idx] = 0;
}

static inline void hv_slot_xlist_insert(HvMachine *m, HvRam *ram, uint64_t pg, uint32_t idx) {
    uint32_t old_head = ram->xhead[pg];
    m->slot_xnext[idx] = old_head;
    m->slot_xprev[idx] = 0;
    if (old_head) m->slot_xprev[old_head - 1] = idx + 1u;
    ram->xhead[pg] = idx + 1u;
    m->nxchained++;
}

_Static_assert(HV_MAX_RAM <= 15, "HvRam index fits in 4 bits of slot_xpa");

static inline uint32_t hv_xpa_enc(const HvMachine *m, const HvRam *ram, uint64_t pg, uint64_t pa) {
    uint32_t ridx = (uint32_t)(ram - m->ram);
    uint32_t slice = (uint32_t)((pa >> 11) & 7u);
    return ((ridx + 1u) << 28) | (((uint32_t)pg & 0x01ffffffu) << 3) | slice;
}

static inline void hv_slot_xlist_unlink(HvMachine *m, uint32_t idx) {
    uint32_t enc = m->slot_xpa[idx];
    if (!enc) return;
    uint32_t ridx = (enc >> 28) - 1u;
    if (ridx < (uint32_t)m->nram) {
        HvRam *ram = &m->ram[ridx];
        uint64_t pg = (uint64_t)((enc >> 3) & 0x01ffffffu);
        uint32_t prev = m->slot_xprev[idx], next = m->slot_xnext[idx];
        if (prev) m->slot_xnext[prev - 1] = next;
        else if (pg < ram->npages && ram->xhead[pg] == idx + 1u) ram->xhead[pg] = next;
        if (next) m->slot_xprev[next - 1] = prev;
        m->nxchained--;
    }
    m->slot_xpa[idx] = 0;
    m->slot_xnext[idx] = 0;
    m->slot_xprev[idx] = 0;
}

static inline void hv_slot_trash_push(HvMachine *m, uint32_t idx) {
    uint32_t h = __atomic_load_n(&m->slot_trash_head, __ATOMIC_RELAXED);
    do {
        m->slot_xnext[idx] = h;
    } while (!__atomic_compare_exchange_n(&m->slot_trash_head, &h, idx + 1u, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED));
}

/* Drop the translations made from the RAM page holding pa (it was written, or the guest invalidated it). */
void hv_invalidate_code(HvMachine *m, uint64_t pa);
/* Drop only the 2 KB slice(s) overlapping [pa, pa + len) when no straddling block covers them. */
void hv_invalidate_code_range(HvMachine *m, uint64_t pa, uint64_t len);
void hv_ret_clear(HvCpu *cpu);
int hv_ic_ivau_drops(void);
/* Settings that say how to translate or wait, to compare ways of doing it in one running guest
   ("knob NAME VALUE" in HV_INPUT_FILE; a new way starts from an empty code cache). Each starts
   from the environment variable named in hv_knob_names. */
enum { HV_K_NO_RAS, HV_K_SUPERBLOCKS, HV_K_GROUPS, HV_K_WFI_SPIN, HV_K_FLUSH, HV_K_TEST1, HV_K_TEST2, HV_K_TEST3, HV_K_TLBT, HV_K_JITCAP, HV_K_RECHECK, HV_K_SYNCWAIT, HV_K_SWITCHFLUSH, HV_K_RANGEDROP, HV_K_MOVIMM, HV_K_PREDSTAT, HV_K_WALKLOG, HV_K_HOIST, HV_K_IJCPAGES, HV_K_DNSPROXY, HV_K_JITSEGS, HV_K_SHAREDKEEP, HV_K_EL0WINDOW, HV_K_WIN2, HV_K_EL1WINDOW, HV_K_WALKCACHE, HV_K_REGCACHE, HV_K_COMPACT, HV_K_NOSTASH, HV_K_NOPIC, HV_K_SPTLB, HV_K_PATPL, HV_K_SHAREDIJC, HV_K_WIN2FIRST, HV_K_COUNT };
extern int hv_knob[HV_K_COUNT];
int hv_knob_set(HvMachine *m, const char *name, int value);
/* Debugging (HV_WATCH): which pages keep losing their translations. */
extern uint32_t *hv_smc_counts;
extern uint64_t *hv_smc_last;
extern uint64_t hv_smc_pages, hv_smc_cpu, hv_smc_dma;
/* A device wrote guest memory directly: translations made from it are out of date. Any thread. */
void hv_dma_written(HvMachine *m, uint64_t pa, uint64_t len);
HvMmio *hv_mmio_lookup(HvMachine *m, uint64_t pa);
/* Host pointer for `len` bytes of guest RAM at pa, or NULL. */
void *hv_phys_ptr(HvMachine *m, uint64_t pa, uint64_t len);

/* Physical accesses from C (page-table walks, devices doing DMA, slow paths). */
int hv_phys_read(HvMachine *m, uint64_t pa, void *buf, unsigned len);
int hv_phys_write(HvMachine *m, uint64_t pa, const void *buf, unsigned len);

void hv_cpu_reset(HvCpu *cpu, HvMachine *m); /* CPU 0 */
void hv_cpu_reset_index(HvCpu *cpu, HvMachine *m, uint32_t index);
/* The CPU this thread runs (NULL outside the dispatcher: tests, devices). */
extern __thread HvCpu *hv_self;
void hv_dev_lock(HvMachine *m);
void hv_dev_unlock(HvMachine *m);
/* Ask another CPU to apply a TLBI (or HV_REQ_* work); returns the sequence to wait for. */
uint64_t hv_cpu_post_tlbi(HvCpu *target, uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2, uint64_t xt);
uint64_t hv_cpu_post(HvCpu *target, uint32_t flags);
uint64_t hv_cpu_post_ijc_page(HvCpu *target, uint64_t v);
/* On cpu's own thread: code changed in a page cached as branch targets at VA page v (| 2), or v = 1 (none):
   forget the return predictions and those targets (mmu.c). */
void hv_ijc_drop_code_page(HvCpu *cpu, uint64_t v);
/* Wait until target has done everything up to seq (or is parked, and will before it runs). */
void hv_cpu_sync(HvCpu *self, HvCpu *target, uint64_t seq);
/* The owner: do what other CPUs asked. */
void hv_cpu_process_requests(HvCpu *cpu);
void hv_cpu_ack_wake(HvCpu *cpu);
void hv_kicker_wake(HvMachine *m);
void hv_kicker_wait(HvMachine *m, uint32_t seq, uint32_t timeout_us);
void hv_ulock_wait_u32(uint32_t *addr, uint32_t expected, uint32_t timeout_us);
void hv_ulock_wake_u32(uint32_t *addr);
void hv_big_lock(HvMachine *m);
void hv_big_unlock(HvMachine *m);
/* Let a waiting CPU run (the lock is held again on return). */
void hv_big_yield(HvMachine *m);
/* Park an active vCPU while performing slow host device work (e.g. Metal shader compile) so peer vCPUs'
   TLBIs and JIT evictions never stall waiting for it. Safe no-op if already parked or not a vCPU thread. */
int hv_cpu_park_if_active(HvCpu *cpu);
void hv_cpu_unpark(HvCpu *cpu);
/* Make every CPU leave its block at the next exit. */
void hv_machine_kick_all(HvMachine *m);
/* Publish a terminal reason, then wake all CPUs, including CPU_OFF waits.
   A later host stop must not overwrite the guest's shutdown/panic reason. */
void hv_machine_halt(HvMachine *m, enum HvHaltReason reason);
/* Wake one CPU out of WFI (and make it leave its block). */
void hv_cpu_wake(HvCpu *cpu);
/* Make it leave its block at the next checked exit, without waking it from WFI. */
void hv_cpu_kick(HvCpu *cpu);

/* From any thread: device work is waiting for the CPU thread's tick. Makes a
   running block leave and ends a WFI sleep. */
void hv_machine_wake(HvMachine *m);

/* Total blocks executed across all vCPUs (kept per-CPU to avoid cross-core cache-line bouncing). */
static inline uint64_t hv_machine_blocks(const HvMachine *m) {
    uint64_t total = 0;
    int n = m->ncpus > 0 ? m->ncpus : 1;
    if (n > HV_MAX_CPUS) n = HV_MAX_CPUS;
    for (int i = 0; i < n; i++) total += __atomic_load_n(&m->percpu[i].blocks, __ATOMIC_RELAXED);
    return total;
}

#endif
