#include "aot.h"

#include <dlfcn.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ucontext.h>

#include "dispatch.h"
#include "exception.h"
#include "memop.h"
#include "mmu.h"
#include "translate.h"
#include "window.h"

#define HV_AOT_WGUARD          (2ull * HV_AOT_PAGE_SIZE) /* 32 KB symmetric guard */
#define HV_AOT_DUMMY_WIN_BASE  0x0080000000000000ull     /* non-canonical bit 55: always faults in host EL0 */
#define HV_AOT_CPU_BASE_PAGES  ((1u << HV_TLB_BITS) * 4u * 16u / 4096u)

_Static_assert(HV_CPU_BASE == HV_AOT_CPU_BASE_PAGES * 4096u, "HV_CPU_BASE page multiple");

extern void hv_exit(void);
extern void hv_helper_entry(void);
extern void hv_helper_thunk(void);
extern void hv_exit_thunk(void);
extern uint32_t hv_helper(HvCpu *cpu, const HvHelperInfo *info);

/* Assembly thunks defined below in this translation unit. */
extern void hv_aot_slow_mem_thunk(void);
extern void hv_aot_helper_thunk(void);
extern void hv_aot_dispatch_thunk(void);

/* C handlers called by the assembly thunks above. */
uint64_t hv_aot_slow_mem_c(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr, uint64_t va);
uint64_t hv_aot_helper_c(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr);
uint64_t hv_aot_dispatch_c(HvCpu *cpu, const HvAotImports *imp, uint64_t target_va);

#if defined(__aarch64__) && defined(__APPLE__)
#define STR1(x) #x
#define STR(x)  STR1(x)

__asm__(
    ".text\n"
    ".p2align 2\n"
    ".globl _hv_aot_slow_mem_thunk\n"
    ".globl _hv_aot_helper_thunk\n"
    ".globl _hv_aot_dispatch_thunk\n"

    ".macro AOT_SAVE_GUEST\n"
    "    stp x0, x1, [x14, #0]\n"
    "    stp x2, x3, [x14, #16]\n"
    "    stp x4, x5, [x14, #32]\n"
    "    stp x6, x7, [x14, #48]\n"
    "    stp x8, x9, [x14, #64]\n"
    "    stp x10, x11, [x14, #80]\n"
    "    stp x16, x17, [x14, #128]\n"
    "    stp x19, x20, [x14, #152]\n"
    "    stp x21, x22, [x14, #168]\n"
    "    stp x23, x24, [x14, #184]\n"
    "    stp x25, x26, [x14, #200]\n"
    "    stp x27, x28, [x14, #216]\n"
    "    str x29, [x14, #232]\n"
    "    mrs x0, nzcv\n"
    "    str x0, [x14, #0x108]\n"
    "    mov x0, sp\n"
    "    str x0, [x14, #0xf8]\n"
    "    ldr x0, [x14, #0x4a0]\n"
    "    mov sp, x0\n"
    "    stp q0, q1, [x14, #512]\n"
    "    stp q2, q3, [x14, #544]\n"
    "    stp q4, q5, [x14, #576]\n"
    "    stp q6, q7, [x14, #608]\n"
    "    stp q8, q9, [x14, #640]\n"
    "    stp q10, q11, [x14, #672]\n"
    "    stp q12, q13, [x14, #704]\n"
    "    stp q14, q15, [x14, #736]\n"
    "    stp q16, q17, [x14, #768]\n"
    "    stp q18, q19, [x14, #800]\n"
    "    stp q20, q21, [x14, #832]\n"
    "    stp q22, q23, [x14, #864]\n"
    "    stp q24, q25, [x14, #896]\n"
    "    stp q26, q27, [x14, #928]\n"
    "    stp q28, q29, [x14, #960]\n"
    "    stp q30, q31, [x14, #992]\n"
    ".endm\n"

    ".macro AOT_LOAD_GUEST_NO_X0\n"
    "    ldp q0, q1, [x14, #512]\n"
    "    ldp q2, q3, [x14, #544]\n"
    "    ldp q4, q5, [x14, #576]\n"
    "    ldp q6, q7, [x14, #608]\n"
    "    ldp q8, q9, [x14, #640]\n"
    "    ldp q10, q11, [x14, #672]\n"
    "    ldp q12, q13, [x14, #704]\n"
    "    ldp q14, q15, [x14, #736]\n"
    "    ldp q16, q17, [x14, #768]\n"
    "    ldp q18, q19, [x14, #800]\n"
    "    ldp q20, q21, [x14, #832]\n"
    "    ldp q22, q23, [x14, #864]\n"
    "    ldp q24, q25, [x14, #896]\n"
    "    ldp q26, q27, [x14, #928]\n"
    "    ldp q28, q29, [x14, #960]\n"
    "    ldp q30, q31, [x14, #992]\n"
    "    ldr x0, [x14, #0x108]\n"
    "    msr nzcv, x0\n"
    "    ldr x0, [x14, #0xf8]\n"
    "    mov sp, x0\n"
    "    ldr x1, [x14, #8]\n"
    "    ldp x2, x3, [x14, #16]\n"
    "    ldp x4, x5, [x14, #32]\n"
    "    ldp x6, x7, [x14, #48]\n"
    "    ldp x8, x9, [x14, #64]\n"
    "    ldp x10, x11, [x14, #80]\n"
    "    ldp x16, x17, [x14, #128]\n"
    "    ldp x19, x20, [x14, #152]\n"
    "    ldp x21, x22, [x14, #168]\n"
    "    ldp x23, x24, [x14, #184]\n"
    "    ldp x25, x26, [x14, #200]\n"
    "    ldp x27, x28, [x14, #216]\n"
    "    ldp x29, x30, [x14, #232]\n"
    ".endm\n"

    "_hv_aot_slow_mem_thunk:\n"
    "    AOT_SAVE_GUEST\n"
    "    mov x19, x14\n"
    "    sub x0, x14, #" STR(HV_AOT_CPU_BASE_PAGES) ", lsl #12\n"
    "    mov x1, x13\n"
    "    mov x2, x15\n"
    "    mov x3, x12\n"
    "    bl _hv_aot_slow_mem_c\n"
    "    b Laot_resume_or_exit\n"

    "_hv_aot_helper_thunk:\n"
    "    AOT_SAVE_GUEST\n"
    "    mov x19, x14\n"
    "    sub x0, x14, #" STR(HV_AOT_CPU_BASE_PAGES) ", lsl #12\n"
    "    mov x1, x13\n"
    "    mov x2, x15\n"
    "    bl _hv_aot_helper_c\n"
    "    b Laot_resume_or_exit\n"

    "_hv_aot_dispatch_thunk:\n"
    "    str x30, [x14, #240]\n"
    "    AOT_SAVE_GUEST\n"
    "    mov x19, x14\n"
    "    sub x0, x14, #" STR(HV_AOT_CPU_BASE_PAGES) ", lsl #12\n"
    "    mov x1, x13\n"
    "    mov x2, x15\n"
    "    bl _hv_aot_dispatch_c\n"

    "Laot_resume_or_exit:\n"
    "    mov x14, x19\n"
    "    mov x15, x0\n"
    "    AOT_LOAD_GUEST_NO_X0\n"
    "    cbz x15, Laot_do_exit\n"
    "    tbz x15, #0, 1f\n"
    "    ldr x13, [x14, #0x190]\n"
    "1:  tbz x15, #1, 2f\n"
    "    ldr x13, [x14, #0x158]\n"
    "2:  bic x15, x15, #3\n"
    "    ldr x0, [x14, #0]\n"
    "    br x15\n"

    "Laot_do_exit:\n"
    "    b _hv_exit\n"
);
#endif

static uint32_t aot_block_flags(const HvCpu *cpu) {
    uint32_t flags = cpu->el ? HV_BLOCK_EL1 : 0;
    if (cpu->el && cpu->spsel) flags |= HV_BLOCK_SPX;
    if (cpu->el && (cpu->pstate_extra & HV_PSTATE_PAN)) flags |= HV_BLOCK_PAN;
    uint32_t fpen = (cpu->cpacr_el1 >> 20) & 3;
    if (fpen == 0 || fpen == 2 || (fpen == 1 && cpu->el == 0)) flags |= HV_BLOCK_FPOFF;
    return flags;
}

static inline uint32_t aot_page_hash(uint64_t page_va, uint32_t flags) {
    uint64_t h = (page_va >> HV_AOT_PAGE_SHIFT) * 0x9e3779b97f4a7c15ull ^ ((uint64_t)flags * 0xc2b2ae3d27d4eb4full);
    return (uint32_t)(h ^ (h >> 32));
}

static int aot_ht_grow(HvAotRuntime *rt, uint32_t need) {
    uint32_t cap = rt->ht_cap ? rt->ht_cap : 256u;
    while (cap < need * 2u) cap <<= 1;
    if (cap == rt->ht_cap && rt->ht) return 0;
    HvAotHashSlot *nh = calloc(cap, sizeof *nh);
    if (!nh) return -1;
    uint32_t mask = cap - 1u;
    for (uint32_t i = 0; i < rt->ht_cap; i++) {
        if (!rt->ht[i].mod_idx) continue;
        uint32_t slot = aot_page_hash(rt->ht[i].page_va, rt->ht[i].flags) & mask;
        while (nh[slot].mod_idx) slot = (slot + 1u) & mask;
        nh[slot] = rt->ht[i];
    }
    free(rt->ht);
    rt->ht = nh;
    rt->ht_cap = cap;
    return 0;
}

void hv_aot_init(HvAotRuntime *rt) {
    memset(rt, 0, sizeof *rt);
}

void hv_aot_free(HvAotRuntime *rt) {
    if (!rt) return;
    hv_aot_window_close(rt);
    for (uint32_t i = 0; i < HV_MAX_RAM; i++) {
        free(rt->ram_cache[i]);
        rt->ram_cache[i] = NULL;
        rt->ram_cache_npages[i] = 0;
    }
    free(rt->ht);
    rt->ht = NULL;
    rt->ht_cap = rt->ht_count = 0;
    for (uint32_t i = 0; i < rt->nmodules; i++) {
        if (rt->dl_handles[i]) {
            dlclose(rt->dl_handles[i]);
            rt->dl_handles[i] = NULL;
        }
        rt->modules[i] = NULL;
    }
    rt->nmodules = 0;
}

int hv_aot_machine_init_no_jit(HvMachine *m) {
    if (!m) return -1;
    memset(m, 0, sizeof *m);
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
    hv_tlb_tmajor = 1;
    m->stop_pc = ~0ull;
    m->stop_pc2 = ~0ull;
    m->chain = 0;
    /* Explicitly zero JIT region: no MAP_JIT, no RWX allocation. */
    memset(&m->jit, 0, sizeof m->jit);
    return 0;
}

void hv_aot_machine_free_no_jit(HvMachine *m) {
    if (!m) return;
    hv_machine_free(m);
}

int hv_aot_register_module(HvAotRuntime *rt, const HvAotModule *mod) {
    if (!rt || !mod) return -1;
    if (mod->magic != HV_AOT_MAGIC || mod->version != HV_AOT_VERSION) return -1;
    if (!mod->text_base || !mod->imports) return -1;
    if (rt->nmodules >= HV_AOT_MAX_MODULES) return -1;

    /* Bind the per-module writable __DATA import table once (zero code patching!). */
    HvAotImports *imp = mod->imports;
    imp->helper_entry   = (void *)(uintptr_t)hv_helper_entry;
    imp->exit_routine   = (void *)(uintptr_t)hv_exit;
    imp->tlb_refill     = (void *)(uintptr_t)hv_tlb_refill;
    imp->aot_dispatch   = (void *)(uintptr_t)hv_aot_dispatch_thunk;
    imp->slow_mem       = (void *)(uintptr_t)hv_aot_slow_mem_thunk;
    imp->helper_thunk   = (void *)(uintptr_t)hv_aot_helper_thunk;
    imp->exit_thunk     = (void *)(uintptr_t)hv_exit_thunk;
    imp->ret_miss_thunk = (void *)(uintptr_t)hv_aot_dispatch_thunk;
    imp->ijc_miss_thunk = (void *)(uintptr_t)hv_aot_dispatch_thunk;
    imp->aot_ctx        = rt;
    imp->module         = mod;

    if (aot_ht_grow(rt, rt->ht_count + mod->npages + 1u) != 0) return -1;

    uint32_t midx = rt->nmodules++;
    rt->modules[midx] = mod;

    uint32_t mask = rt->ht_cap - 1u;
    for (uint32_t p = 0; p < mod->npages; p++) {
        uint64_t pva = mod->pages[p].guest_va & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
        uint32_t fl = mod->pages[p].flags;
        uint32_t slot = aot_page_hash(pva, fl) & mask;
        while (rt->ht[slot].mod_idx) {
            if (rt->ht[slot].page_va == pva && rt->ht[slot].flags == fl) break;
            slot = (slot + 1u) & mask;
        }
        if (!rt->ht[slot].mod_idx) rt->ht_count++;
        rt->ht[slot].page_va = pva;
        rt->ht[slot].flags = fl;
        rt->ht[slot].mod_idx = midx + 1u;
        rt->ht[slot].page_idx = p;
    }
    return (int)midx;
}

int hv_aot_load_dylib(HvAotRuntime *rt, const char *path) {
    if (!rt || !path) return -1;
    if (rt->nmodules >= HV_AOT_MAX_MODULES) return -1;
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "hv_aot_load_dylib: dlopen(%s) failed: %s\n", path, dlerror());
        return -1;
    }
    const HvAotModule *mod = (const HvAotModule *)dlsym(h, "hv_aot_module");
    if (!mod) {
        fprintf(stderr, "hv_aot_load_dylib: dlsym(hv_aot_module) in %s failed: %s\n", path, dlerror());
        dlclose(h);
        return -1;
    }
    int midx = hv_aot_register_module(rt, mod);
    if (midx < 0) {
        dlclose(h);
        return -1;
    }
    rt->dl_handles[midx] = h;
    return midx;
}

static HvAotPageVerify *aot_ram_verify_slot(HvAotRuntime *rt, HvMachine *m, HvRam *ram, uint64_t pg) {
    uint32_t ridx = (uint32_t)(ram - m->ram);
    if (ridx >= HV_MAX_RAM || pg >= ram->npages) return NULL;
    if (rt->ram_cache_npages[ridx] < ram->npages) {
        HvAotPageVerify *nc = calloc(ram->npages, sizeof *nc);
        if (!nc) return NULL;
        if (rt->ram_cache[ridx]) {
            memcpy(nc, rt->ram_cache[ridx], rt->ram_cache_npages[ridx] * sizeof *nc);
            free(rt->ram_cache[ridx]);
        }
        rt->ram_cache[ridx] = nc;
        rt->ram_cache_npages[ridx] = ram->npages;
    }
    return &rt->ram_cache[ridx][pg];
}

void hv_aot_invalidate_page(HvAotRuntime *rt, HvMachine *m, uint64_t pa) {
    if (!rt || !m) return;
    HvRam *ram = hv_ram_lookup(m, pa);
    if (!ram) return;
    uint32_t ridx = (uint32_t)(ram - m->ram);
    uint64_t pg = (pa - ram->pa) >> HV_AOT_PAGE_SHIFT;
    if (ridx < HV_MAX_RAM && rt->ram_cache[ridx] && pg < rt->ram_cache_npages[ridx]) {
        __atomic_store_n(&rt->ram_cache[ridx][pg].valid, 0u, __ATOMIC_RELEASE);
    }
}

int hv_aot_has_page(const HvAotRuntime *rt, uint64_t va, uint32_t flags) {
    if (!rt || !rt->ht_cap || (va & 3u)) return 0;
    uint64_t pva = va & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
    uint32_t mask = rt->ht_cap - 1u;
    uint32_t slot = aot_page_hash(pva, flags) & mask;
    for (;;) {
        const HvAotHashSlot *s = &rt->ht[slot];
        if (!s->mod_idx) return 0;
        if (s->page_va == pva && s->flags == flags) return 1;
        slot = (slot + 1u) & mask;
    }
}

static void *aot_lookup_impl(HvAotRuntime *rt, HvMachine *m, HvCpu *cpu, uint64_t va, uint64_t pa, uint32_t flags) {
    if (!rt || !m || !rt->ht_cap || (va & 3u)) return NULL;
    rt->stats.lookups++;

    uint64_t pva = va & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
    uint32_t mask = rt->ht_cap - 1u;
    uint32_t slot = aot_page_hash(pva, flags) & mask;
    const HvAotHashSlot *found = NULL;
    for (;;) {
        const HvAotHashSlot *s = &rt->ht[slot];
        if (!s->mod_idx) break;
        if (s->page_va == pva && s->flags == flags) {
            found = s;
            break;
        }
        slot = (slot + 1u) & mask;
    }
    if (!found) {
        rt->stats.misses++;
        return NULL;
    }

    const HvAotModule *mod = rt->modules[found->mod_idx - 1u];
    const HvAotPageDesc *pd = &mod->pages[found->page_idx];
    uint32_t insn_idx = (uint32_t)((va & (HV_AOT_PAGE_SIZE - 1u)) >> 2);
    if (insn_idx >= pd->ninsns) {
        rt->stats.misses++;
        return NULL;
    }
    uint32_t rel_off = mod->pc_map[pd->map_off + insn_idx];
    if (rel_off == HV_AOT_NO_ENTRY) {
        rt->stats.misses++;
        return NULL;
    }

    HvRam *ram = hv_ram_lookup(m, pa);
    if (!ram) {
        rt->stats.misses++;
        return NULL;
    }
    uint64_t pg = (pa - ram->pa) >> HV_AOT_PAGE_SHIFT;
    if (pg >= ram->npages) {
        rt->stats.misses++;
        return NULL;
    }

    /* Protect this guest RAM page as a code page so any guest store traps through
       hv_mem_emulate -> hv_invalidate_code_range (bumping write_seq/page_gen). */
    if (!__atomic_load_n(&ram->code_pages[pg], __ATOMIC_RELAXED)) {
        __atomic_store_n(&ram->code_pages[pg], 1u, __ATOMIC_SEQ_CST);
        __atomic_store_n(&ram->code_sub[pg], ~0ull, __ATOMIC_SEQ_CST);
        if (cpu) {
            for (int i = 0; i < m->ncpus; i++) {
                HvCpu *c = m->cpus[i];
                if (!c) continue;
                HvPerCpu *p = c->pc_state;
                if (p && c != cpu) {
                    uint32_t s = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
                    while (s & 1) {
                        __asm__ volatile("yield" ::: "memory");
                        uint32_t s2 = __atomic_load_n(&p->walk_seq, __ATOMIC_ACQUIRE);
                        if (s2 != s) break;
                    }
                }
                hv_tlb_protect_code_page(c, ram, pg);
            }
            hv_window_protect(cpu, ram->host + (pg << HV_TLB_PAGE_BITS));
        }
        /* If mapped writable in the AOT Swing 1 window, downgrade to PROT_READ so stores trap. */
        if (rt->win.enabled && pva >= rt->win.va_lo && pva + HV_AOT_PAGE_SIZE <= rt->win.va_lo + rt->win.size) {
            mprotect(rt->win.base + (pva - rt->win.va_lo), HV_AOT_PAGE_SIZE, PROT_READ);
        }
    }

    HvAotPageVerify *vc = aot_ram_verify_slot(rt, m, ram, pg);
    uint32_t pgen = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
    uint32_t wseq = __atomic_load_n(&ram->write_seq[pg], __ATOMIC_ACQUIRE);
    uint64_t actual_hash;
    if (vc && vc->valid && vc->page_gen == pgen && vc->write_seq == wseq) {
        rt->stats.hash_cache_hits++;
        actual_hash = vc->hash64;
    } else {
        rt->stats.hash_checks++;
        const uint8_t *page_host = ram->host + (pg << HV_AOT_PAGE_SHIFT);
        actual_hash = hv_aot_hash_page(page_host, HV_AOT_PAGE_SIZE);
        /* Re-read gen/seq after hashing to avoid racing with concurrent SMC. */
        uint32_t pgen2 = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
        uint32_t wseq2 = __atomic_load_n(&ram->write_seq[pg], __ATOMIC_ACQUIRE);
        if (vc && pgen2 == pgen && wseq2 == wseq) {
            vc->page_gen = pgen;
            vc->write_seq = wseq;
            vc->hash64 = actual_hash;
            __atomic_store_n(&vc->valid, 1u, __ATOMIC_RELEASE);
        }
    }

    if (actual_hash != pd->content_hash64) {
        rt->stats.hash_mismatches++;
        rt->stats.misses++;
        return NULL;
    }

    rt->stats.hits++;
    return (void *)((const uint8_t *)mod->text_base + pd->entry_off_base + rel_off);
}

void *hv_aot_lookup(HvAotRuntime *rt, HvMachine *m, uint64_t va, uint64_t pa, uint32_t flags) {
    return aot_lookup_impl(rt, m, NULL, va, pa, flags);
}

void *hv_aot_lookup_for_cpu(HvAotRuntime *rt, HvCpu *cpu, uint64_t va, uint64_t pa, uint32_t flags) {
    return aot_lookup_impl(rt, cpu ? cpu->m : NULL, cpu, va, pa, flags);
}

void hv_aot_enter(HvCpu *cpu, void *aot_entry) {
    if (!cpu || !aot_entry) return;
    cpu->exit_routine = (uint64_t)(uintptr_t)hv_exit;
    hv_enter(cpu, aot_entry);
}

static const HvAotSlowMemDesc *find_slow_mem_by_ret(const HvAotModule *mod, uint32_t ret_off) {
    uint32_t lo = 0, hi = mod->nslow_mem_descs;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t v = mod->slow_mem_descs[mid].stub_ret_off;
        if (v == ret_off) return &mod->slow_mem_descs[mid];
        if (v < ret_off) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

static const HvAotSlowMemDesc *find_slow_mem_by_fault(const HvAotModule *mod, uint32_t fault_off) {
    uint32_t lo = 0, hi = mod->nslow_mem_descs;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t v = mod->slow_mem_descs[mid].fault_off;
        if (v == fault_off) return &mod->slow_mem_descs[mid];
        if (v < fault_off) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

static const HvAotHelperDesc *find_helper_by_ret(const HvAotModule *mod, uint32_t ret_off) {
    uint32_t lo = 0, hi = mod->nhelper_descs;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t v = mod->helper_descs[mid].stub_ret_off;
        if (v == ret_off) return &mod->helper_descs[mid];
        if (v < ret_off) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

uint64_t hv_aot_slow_mem_c(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr, uint64_t va) {
    HvAotRuntime *rt = (HvAotRuntime *)imp->aot_ctx;
    const HvAotModule *mod = (const HvAotModule *)imp->module;
    if (!rt || !mod) {
        cpu->exit_reason = HV_EXIT_UNSUPPORTED;
        return 0;
    }
    uint32_t ret_off = (uint32_t)(stub_ret_addr - (uintptr_t)mod->text_base);
    const HvAotSlowMemDesc *d = find_slow_mem_by_ret(mod, ret_off);
    if (!d) {
        cpu->exit_reason = HV_EXIT_UNSUPPORTED;
        return 0;
    }
    rt->stats.slow_mem_calls++;

    if (d->rflags & HV_AOT_SLOW_CAN_REFILL) {
        int rr = hv_tlb_refill(cpu, va, d->rflags & HV_AOT_SLOW_REFILL_MASK);
        if (rr == 0) {
            rt->stats.slow_mem_refills++;
            return (uint64_t)((uintptr_t)mod->text_base + d->hot_retry_off);
        }
    }

    rt->stats.slow_mem_emulates++;
    int aborted = hv_mem_emulate(cpu, d->guest_insn, d->guest_pc);
    if (aborted) return 0;

    const HvAotSlowMemDesc *d0 = d;
    const HvAotSlowMemDesc *end = mod->slow_mem_descs + mod->nslow_mem_descs;
    if (d0->rflags & HV_AOT_SLOW_HAS_ADJ_PROVED) {
        while (d + 1 < end &&
               d[1].guest_pc == d->guest_pc + 4u &&
               (d[1].rflags & HV_AOT_SLOW_PROVED)) {
            d++;
            rt->stats.slow_mem_emulates++;
            if (hv_mem_emulate(cpu, d->guest_insn, d->guest_pc)) return 0;
        }
    }

    if (d0->rflags & HV_AOT_SLOW_EXIT_AFTER) {
        /* Only exit if the proving base register was genuinely out-of-window (unguarded by WGUARD).
           If it was in-window (e.g. detached DUMMY_WIN_BASE, code-page store, or unmapped page),
           rejoining is 100% safe because subsequent proved accesses stay inside window/WGUARD/DUMMY_WIN_BASE. */
        uint32_t rn = (d0->guest_insn >> 5) & 31u;
        uint64_t base_va = (rn == 31u) ? cpu->sp : cpu->x[rn];
        int in_win = (cpu->el == 0)
            ? (mod->win_bits >= 64u || (base_va >> mod->win_bits) == 0ull)
            : (mod->kwin_shift > 0u && mod->kwin_shift < 64u && (base_va >> mod->kwin_shift) == cpu->kwin_tag);
        if (!in_win) {
            cpu->pc = d->guest_pc + 4u;
            cpu->exit_reason = HV_EXIT_BRANCH;
            return 0;
        }
    }

    uint64_t res = (uint64_t)((uintptr_t)mod->text_base + d->hot_join_off);
    if (d->rflags & HV_AOT_SLOW_RELOAD_WIN) res |= HV_AOT_RES_RELOAD_WIN;
    if (d->rflags & HV_AOT_SLOW_RELOAD_KWIN) res |= HV_AOT_RES_RELOAD_KWIN;
    return res;
}

uint64_t hv_aot_helper_c(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr) {
    HvAotRuntime *rt = (HvAotRuntime *)imp->aot_ctx;
    const HvAotModule *mod = (const HvAotModule *)imp->module;
    if (!rt || !mod) {
        cpu->exit_reason = HV_EXIT_UNSUPPORTED;
        return 0;
    }
    uint32_t ret_off = (uint32_t)(stub_ret_addr - (uintptr_t)mod->text_base);
    const HvAotHelperDesc *d = find_helper_by_ret(mod, ret_off);
    if (!d) {
        cpu->exit_reason = HV_EXIT_UNSUPPORTED;
        return 0;
    }
    rt->stats.helper_calls++;

    HvHelperInfo info = { .pc = d->guest_pc, .insn = d->guest_insn, .op = d->op };
    cpu->helper_ret = 0;
    uint32_t leave = hv_helper(cpu, &info);
    if (leave) return 0;
    if (cpu->helper_ret) return cpu->helper_ret & ~1ull;

    if (d->flags & HV_AOT_HLP_EXIT_AFTER) {
        cpu->pc = d->guest_pc + 4u;
        cpu->exit_reason = HV_EXIT_BRANCH;
        return 0;
    }

    uint64_t res = (uint64_t)((uintptr_t)mod->text_base + d->hot_join_off);
    if (d->flags & HV_AOT_HLP_RELOAD_WIN) res |= HV_AOT_RES_RELOAD_WIN;
    if (d->flags & HV_AOT_HLP_RELOAD_KWIN) res |= HV_AOT_RES_RELOAD_KWIN;
    return res;
}

uint64_t hv_aot_dispatch_c(HvCpu *cpu, const HvAotImports *imp, uint64_t target_va) {
    HvAotRuntime *rt = (HvAotRuntime *)imp->aot_ctx;
    HvMachine *m = cpu->m;
    if (!rt || !m) {
        cpu->pc = target_va;
        cpu->exit_reason = HV_EXIT_BRANCH;
        return 0;
    }
    rt->stats.dispatch_calls++;

    if (target_va == m->stop_pc || target_va == m->stop_pc2 ||
        __atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED) ||
        cpu->halted) {
        cpu->pc = target_va;
        cpu->exit_reason = HV_EXIT_BRANCH;
        return 0;
    }

    uint64_t pa = 0;
    uint32_t avail = 0;
    const uint32_t *code = hv_mmu_fetch(cpu, target_va, &pa, &avail);
    if (!code) return 0; /* instruction abort raised */

    uint32_t flags = aot_block_flags(cpu);
    void *entry = hv_aot_lookup_for_cpu(rt, cpu, target_va, pa, flags);
    if (!entry) {
        cpu->pc = target_va;
        cpu->exit_reason = HV_EXIT_BRANCH;
        return 0;
    }

    /* Populate HvCpu's 2-way IJC data table with full TLBI filter coherence (zero code patching!). */
    if (cpu->pc_state && cpu->pc_state->ijc) {
        HvRam *ram = hv_ram_lookup(m, pa);
        if (ram) {
            uint64_t pg = (pa - ram->pa) >> HV_AOT_PAGE_SHIFT;
            HvBlock tb = {
                .va = target_va,
                .pa = pa,
                .flags = (uint16_t)flags,
                .sub_idx = 8u,
                .gen = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE),
                .ram = ram,
                .pg = pg,
                .code = (uint32_t *)entry,
            };
            hv_ijc_fill_checked(cpu, &tb);
        }
    }

    rt->stats.dispatch_hits++;
    return (uint64_t)(uintptr_t)entry;
}

int hv_aot_run(HvAotRuntime *rt, HvCpu *cpu) {
    if (!rt || !cpu || !cpu->m) return HV_EXIT_UNSUPPORTED;
    HvMachine *m = cpu->m;
    hv_self = cpu;
    cpu->fpcr &= HV_FPCR_BITS;
    hv_fp_enter(cpu);

    int ret = HV_EXIT_HALT;
    for (;;) {
        if (cpu->halted) {
            ret = HV_EXIT_HALT;
            break;
        }
        if (__atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED)) {
            __atomic_store_n(&cpu->exit_req, 0, __ATOMIC_RELAXED);
        }
        hv_check_interrupts(cpu);
        if (cpu->pc == m->stop_pc || cpu->pc == m->stop_pc2) {
            if (!m->stop_hook) {
                ret = HV_EXIT_HALT;
                break;
            }
            m->stop_hook(cpu);
        }

        uint64_t pa = 0;
        uint32_t avail = 0;
        const uint32_t *code = hv_mmu_fetch(cpu, cpu->pc, &pa, &avail);
        if (!code) {
            ret = HV_EXIT_EXCEPTION;
            break;
        }
        uint32_t flags = aot_block_flags(cpu);
        void *entry = hv_aot_lookup_for_cpu(rt, cpu, cpu->pc, pa, flags);
        if (!entry) {
            /* Seamlessly returns so caller falls back to interpreter. */
            ret = HV_EXIT_UNSUPPORTED;
            break;
        }

        cpu->exit_reason = HV_EXIT_BRANCH;
        cpu->icount++;
        hv_aot_enter(cpu, entry);

        if (cpu->exit_reason != HV_EXIT_BRANCH &&
            cpu->exit_reason != HV_EXIT_EXCEPTION &&
            cpu->exit_reason != HV_EXIT_SYSREG &&
            cpu->exit_reason != HV_EXIT_FLUSH) {
            ret = (int)cpu->exit_reason;
            break;
        }
    }

    hv_fp_leave(cpu);
    hv_self = NULL;
    return ret;
}

/* ---- Swing 1 Hardware Window Support for --mem=win1 ---- */

int hv_aot_window_open(HvAotRuntime *rt, uint64_t va_lo, uint64_t size) {
    if (!rt || !size || (va_lo & (HV_AOT_PAGE_SIZE - 1u)) || (size & (HV_AOT_PAGE_SIZE - 1u))) return -1;
    hv_aot_window_close(rt);
    size_t total = (size_t)(size + 2ull * HV_AOT_WGUARD);
    void *p = mmap(NULL, total, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) return -1;
    rt->win.base = (uint8_t *)p + HV_AOT_WGUARD;
    rt->win.va_lo = va_lo;
    rt->win.size = size;
    rt->win.guard = HV_AOT_WGUARD;
    rt->win.enabled = 1;
    return 0;
}

void hv_aot_window_close(HvAotRuntime *rt) {
    if (!rt || !rt->win.enabled || !rt->win.base) return;
    munmap(rt->win.base - rt->win.guard, (size_t)(rt->win.size + 2ull * rt->win.guard));
    memset(&rt->win, 0, sizeof rt->win);
}

void hv_aot_window_attach_cpu(HvAotRuntime *rt, HvCpu *cpu) {
    if (!cpu) return;
    if (rt && rt->win.enabled && rt->win.base) {
        cpu->win_base = (uint64_t)(uintptr_t)rt->win.base - rt->win.va_lo;
    } else {
        cpu->win_base = HV_AOT_DUMMY_WIN_BASE;
    }
}

int hv_aot_window_map_ram(HvAotRuntime *rt, uint64_t guest_va, const void *host_src, uint64_t len, int rw) {
    if (!rt || !rt->win.enabled || !host_src || !len) return -1;
    if ((guest_va & (HV_AOT_PAGE_SIZE - 1u)) || (len & (HV_AOT_PAGE_SIZE - 1u))) return -1;
    if (guest_va < rt->win.va_lo || guest_va + len > rt->win.va_lo + rt->win.size) return -1;
    vm_address_t dst = (vm_address_t)(uintptr_t)(rt->win.base + (guest_va - rt->win.va_lo));
    vm_prot_t cur = 0, max = 0;
    kern_return_t kr = vm_remap(mach_task_self(), &dst, (vm_size_t)len, 0,
                                VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                                mach_task_self(), (vm_address_t)(uintptr_t)host_src,
                                FALSE, &cur, &max, VM_INHERIT_NONE);
    if (kr != KERN_SUCCESS) return -1;
    if (mprotect((void *)dst, (size_t)len, rw ? (PROT_READ | PROT_WRITE) : PROT_READ) != 0) return -1;
    return 0;
}

int hv_aot_fault_fallback(const HvAotRuntime *rt, uint64_t host_pc, uint64_t *out_stub) {
    if (!rt || !out_stub) return 0;
    for (uint32_t i = 0; i < rt->nmodules; i++) {
        const HvAotModule *cand = rt->modules[i];
        if (!cand || !cand->text_base) continue;
        uint64_t base = (uint64_t)(uintptr_t)cand->text_base;
        if (host_pc >= base && host_pc - base < cand->text_size) {
            uint32_t fault_off = (uint32_t)(host_pc - base);
            const HvAotSlowMemDesc *d = find_slow_mem_by_fault(cand, fault_off);
            if (!d) return 0;
            *out_stub = base + (uint64_t)(d->stub_ret_off - 8u);
            return 1;
        }
    }
    return 0;
}

int hv_aot_window_signal(HvAotRuntime *rt, HvMachine *m, siginfo_t *info, void *ctx) {
#if defined(__aarch64__) && defined(__APPLE__)
    if (!rt || !ctx) return 0;
    ucontext_t *uc = (ucontext_t *)ctx;
    uint64_t pc = uc->uc_mcontext->__ss.__pc;

    const HvAotModule *mod = NULL;
    for (uint32_t i = 0; i < rt->nmodules; i++) {
        const HvAotModule *cand = rt->modules[i];
        if (!cand || !cand->text_base) continue;
        uint64_t base = (uint64_t)(uintptr_t)cand->text_base;
        if (pc >= base && pc - base < cand->text_size) {
            mod = cand;
            break;
        }
    }
    if (!mod) return 0;

    uint32_t fault_off = (uint32_t)(pc - (uint64_t)(uintptr_t)mod->text_base);
    const HvAotSlowMemDesc *d = find_slow_mem_by_fault(mod, fault_off);
    if (!d) return 0;

    rt->stats.win_faults++;

    /* Check if we can demand-map this 16 KB guest RAM page into rt->win and retry directly. */
    uint64_t esr = uc->uc_mcontext->__es.__esr;
    int is_align = (esr & 0x3fu) == 0x21u;
    int is_write = (int)((esr >> 6) & 1u);
    uint64_t fault_addr = (uint64_t)(uintptr_t)info->si_addr;

    if (!is_align && m && rt->win.enabled && rt->win.base &&
        fault_addr >= (uint64_t)(uintptr_t)rt->win.base &&
        fault_addr - (uint64_t)(uintptr_t)rt->win.base < rt->win.size) {
        uint64_t cpu_reg = uc->uc_mcontext->__ss.__x[14];
        if (cpu_reg >= HV_CPU_BASE && ((cpu_reg - HV_CPU_BASE) & 127u) == 0) {
            HvCpu *cpu = (HvCpu *)(uintptr_t)(cpu_reg - HV_CPU_BASE);
            uint64_t page_va = rt->win.va_lo + ((fault_addr - (uint64_t)(uintptr_t)rt->win.base) & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull));
            HvWalk w;
            hv_mmu_walk(cpu, page_va, is_write ? HV_ACC_WRITE : HV_ACC_READ, cpu->el, &w);
            if (!w.fsc && w.block_size >= HV_AOT_PAGE_SIZE && (is_write ? w.w : w.r)) {
                uint64_t page_pa = w.pa & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
                HvRam *ram = hv_ram_lookup(m, page_pa);
                if (ram && page_pa + HV_AOT_PAGE_SIZE <= ram->pa + ram->size) {
                    uint64_t pg = (page_pa - ram->pa) >> HV_AOT_PAGE_SHIFT;
                    int is_code = __atomic_load_n(&ram->code_pages[pg], __ATOMIC_ACQUIRE) != 0;
                    int rw = w.w && !ram->readonly && !is_code;
                    if (!is_write || rw) {
                        const uint8_t *host_pg = ram->host + (pg << HV_AOT_PAGE_SHIFT);
                        if (hv_aot_window_map_ram(rt, page_va, host_pg, HV_AOT_PAGE_SIZE, rw) == 0) {
                            rt->stats.win_maps++;
                            return 1; /* retry hot instruction directly */
                        }
                    }
                }
            }
        }
    }

    /* Fall back to the 2-word cold stub: str x30, [x14, #240]; bl __aot_slow_mem. */
    rt->stats.win_fallbacks++;
    uc->uc_mcontext->__ss.__pc = (uint64_t)(uintptr_t)mod->text_base + (uint64_t)(d->stub_ret_off - 8u);
    return 1;
#else
    (void)rt; (void)m; (void)info; (void)ctx;
    return 0;
#endif
}

static HvAotRuntime *g_sig_rt;
static HvMachine *g_sig_m;
static struct sigaction g_prev_sigbus;
static struct sigaction g_prev_sigsegv;
static void *g_alt_stack;
static int g_sig_installed;

static void aot_sig_handler(int sig, siginfo_t *info, void *ctx) {
    if (g_sig_rt && hv_aot_window_signal(g_sig_rt, g_sig_m, info, ctx)) return;
    struct sigaction *prev = (sig == SIGBUS) ? &g_prev_sigbus : &g_prev_sigsegv;
    if ((prev->sa_flags & SA_SIGINFO) && prev->sa_sigaction) {
        prev->sa_sigaction(sig, info, ctx);
        return;
    }
    if (prev->sa_handler && prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN) {
        prev->sa_handler(sig);
        return;
    }
    signal(sig, SIG_DFL);
    raise(sig);
}

int hv_aot_install_signal_handler(HvAotRuntime *rt, HvMachine *m) {
    g_sig_rt = rt;
    g_sig_m = m;
    if (g_sig_installed) return 0;
    /* Guest code runs with sp = guest_sp (unmapped in host): MUST deliver SIGBUS/SIGSEGV on sigaltstack! */
    if (!g_alt_stack) {
        size_t ssz = 65536u;
        g_alt_stack = mmap(NULL, ssz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (g_alt_stack == MAP_FAILED) {
            g_alt_stack = NULL;
            return -1;
        }
        stack_t ss = { .ss_sp = g_alt_stack, .ss_size = ssz, .ss_flags = 0 };
        if (sigaltstack(&ss, NULL) != 0) return -1;
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = aot_sig_handler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    if (sigaction(SIGBUS, &sa, &g_prev_sigbus) != 0) return -1;
    if (sigaction(SIGSEGV, &sa, &g_prev_sigsegv) != 0) {
        sigaction(SIGBUS, &g_prev_sigbus, NULL);
        return -1;
    }
    g_sig_installed = 1;
    return 0;
}

void hv_aot_uninstall_signal_handler(void) {
    if (!g_sig_installed) return;
    sigaction(SIGBUS, &g_prev_sigbus, NULL);
    sigaction(SIGSEGV, &g_prev_sigsegv, NULL);
    g_sig_installed = 0;
    g_sig_rt = NULL;
    g_sig_m = NULL;
}
