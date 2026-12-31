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
#include "hle.h"
#include "memop.h"
#include "mmu.h"
#include "translate.h"
#include "window.h"

#define HV_AOT_WGUARD          (2ull * HV_AOT_PAGE_SIZE) /* 32 KB symmetric guard */
#define HV_AOT_DUMMY_WIN_BASE  0x0080000000000000ull     /* non-canonical bit 55: always faults in host EL0 */
#define HV_AOT_CPU_BASE_PAGES  ((1u << HV_TLB_BITS) * 4u * 16u / 4096u)

_Static_assert(HV_CPU_BASE == HV_AOT_CPU_BASE_PAGES * 4096u, "HV_CPU_BASE page multiple");

extern void hv_exit(void);
extern void hv_exit_saved(void);
extern void hv_helper_entry(void);
extern void hv_helper_thunk(void);
extern void hv_exit_thunk(void);
extern uint32_t hv_helper(HvCpu *cpu, const HvHelperInfo *info);
extern int hv_fast_slow_mem(HvCpu *cpu);
extern HV_PRESERVE_MOST uint64_t hv_fast_el_helper(HvCpu *cpu, const void *info_ptr, uint64_t xt);

/* Assembly thunks defined below in this translation unit. */
extern void hv_aot_slow_mem_thunk(void);
extern void hv_aot_helper_thunk(void);
extern void hv_aot_dispatch_thunk(void);

/* C handlers called by the assembly thunks above. */
HV_PRESERVE_MOST uint64_t hv_aot_slow_mem_fast(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr, uint64_t va);
uint64_t hv_aot_fast_mem_group(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr);
uint64_t hv_aot_helper_fast(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr);
HV_PRESERVE_MOST uint64_t hv_aot_dispatch_fast(HvCpu *cpu, const HvAotImports *imp, uint64_t target_va);
uint64_t hv_aot_slow_mem_c(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr, uint64_t va);
uint64_t hv_aot_helper_c(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr);
uint64_t hv_aot_dispatch_c(HvCpu *cpu, const HvAotImports *imp, uint64_t target_va);

#define HV_AOT_FAST_ESCALATE_FULL 1ull
#define HV_AOT_FAST_DO_FAST_MEM   2ull
#define HV_AOT_FAST_EXIT_NEED_FP  2ull

#if defined(__aarch64__) && defined(__APPLE__)
#define STR1(x) #x
#define STR(x)  STR1(x)

__asm__(
    ".arch_extension fp\n"
    ".text\n"
    ".p2align 2\n"
    ".globl _hv_aot_slow_mem_thunk\n"
    ".globl _hv_aot_helper_thunk\n"
    ".globl _hv_aot_dispatch_thunk\n"

    /* Zero-NEON fast save/restore matching Apple Clang arm64 preserve_most (preserves x9..x15, x19..x29, q0..q31). */
    ".macro AOT_SAVE_FAST\n"
    "    stp x0, x1, [x14, #0]\n"
    "    stp x2, x3, [x14, #16]\n"
    "    stp x4, x5, [x14, #32]\n"
    "    stp x6, x7, [x14, #48]\n"
    "    str x8, [x14, #64]\n"
    "    stp x16, x17, [x14, #128]\n"
    "    mrs x0, nzcv\n"
    "    str x0, [x14, #0x108]\n"
    "    mov x0, sp\n"
    "    str x0, [x14, #0xf8]\n"
    "    ldr x0, [x14, #0x4a0]\n"
    "    mov sp, x0\n"
    ".endm\n"

    ".macro AOT_LOAD_FAST_NO_X0\n"
    "    ldr x0, [x14, #0x108]\n"
    "    msr nzcv, x0\n"
    "    ldr x0, [x14, #0xf8]\n"
    "    mov sp, x0\n"
    "    ldr x1, [x14, #8]\n"
    "    ldp x2, x3, [x14, #16]\n"
    "    ldp x4, x5, [x14, #32]\n"
    "    ldp x6, x7, [x14, #48]\n"
    "    ldr x8, [x14, #64]\n"
    "    ldp x16, x17, [x14, #128]\n"
    "    ldr x30, [x14, #240]\n"
    ".endm\n"

    ".macro AOT_SAVE_REST_GPRS\n"
    "    str x9, [x14, #72]\n"
    "    stp x10, x11, [x14, #80]\n"
    "    str x13, [x14, #104]\n"
    "    stp x19, x20, [x14, #152]\n"
    "    stp x21, x22, [x14, #168]\n"
    "    stp x23, x24, [x14, #184]\n"
    "    str x26, [x14, #208]\n"
    "    stp x27, x28, [x14, #216]\n"
    "    str x29, [x14, #232]\n"
    ".endm\n"

    ".macro AOT_LOAD_REST_GPRS\n"
    "    ldr x9, [x14, #72]\n"
    "    ldp x10, x11, [x14, #80]\n"
    "    ldr x13, [x14, #104]\n"
    "    ldp x19, x20, [x14, #152]\n"
    "    ldp x21, x22, [x14, #168]\n"
    "    ldp x23, x24, [x14, #184]\n"
    "    ldr x26, [x14, #208]\n"
    "    ldp x27, x28, [x14, #216]\n"
    "    ldr x29, [x14, #232]\n"
    ".endm\n"

    ".macro AOT_SAVE_FP_ONLY\n"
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

    ".macro AOT_SAVE_GUEST\n"
    "    AOT_SAVE_FAST\n"
    "    AOT_SAVE_REST_GPRS\n"
    "    AOT_SAVE_FP_ONLY\n"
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
    "    AOT_LOAD_REST_GPRS\n"
    "    AOT_LOAD_FAST_NO_X0\n"
    ".endm\n"

    "_hv_aot_slow_mem_thunk:\n"
    "    AOT_SAVE_FAST\n"
    "    sub x0, x14, #" STR(HV_AOT_CPU_BASE_PAGES) ", lsl #12\n"
    "    mov x1, x25\n"
    "    mov x2, x15\n"
    "    mov x3, x12\n"
    "    bl _hv_aot_slow_mem_fast\n"
    "    cmp x0, #2\n"
    "    b.eq Laot_sm_fast_mem\n"
    "    cmp x0, #1\n"
    "    b.eq Laot_sm_full\n"
    "    mov x15, x0\n"
    "    AOT_LOAD_FAST_NO_X0\n"
    "    cbz x15, Laot_do_exit\n"
    "    tbz x15, #0, 1f\n"
    "    ldr x25, [x14, #0x190]\n"
    "1:  tbz x15, #1, 2f\n"
    "    ldr x25, [x14, #0x158]\n"
    "2:  bic x15, x15, #3\n"
    "    ldr x0, [x14, #0]\n"
    "    br x15\n"

    "Laot_sm_fast_mem:\n"
    "    AOT_SAVE_REST_GPRS\n"
    "    mov x19, x14\n"
    "    mov x20, x25\n"
    "    mov x21, x15\n"
    "    mov x22, x12\n"
    "    sub x0, x19, #" STR(HV_AOT_CPU_BASE_PAGES) ", lsl #12\n"
    "    mov x1, x20\n"
    "    mov x2, x21\n"
    "    bl _hv_aot_fast_mem_group\n"
    "    mov x14, x19\n"
    "    cbz x0, Laot_sm_fast_mem_fail\n"
    "    mov x15, x0\n"
    "    AOT_LOAD_REST_GPRS\n"
    "    AOT_LOAD_FAST_NO_X0\n"
    "    tbz x15, #0, 1f\n"
    "    ldr x25, [x14, #0x190]\n"
    "1:  tbz x15, #1, 2f\n"
    "    ldr x25, [x14, #0x158]\n"
    "2:  bic x15, x15, #3\n"
    "    ldr x0, [x14, #0]\n"
    "    br x15\n"

    "Laot_sm_fast_mem_fail:\n"
    "    AOT_SAVE_FP_ONLY\n"
    "    sub x0, x19, #" STR(HV_AOT_CPU_BASE_PAGES) ", lsl #12\n"
    "    mov x1, x20\n"
    "    ldr x2, [x19, #0x5b8]\n"
    "    mov x3, x22\n"
    "    bl _hv_aot_slow_mem_c\n"
    "    b Laot_resume_or_exit\n"

    "Laot_sm_full:\n"
    "    AOT_SAVE_REST_GPRS\n"
    "    AOT_SAVE_FP_ONLY\n"
    "    mov x19, x14\n"
    "    sub x0, x14, #" STR(HV_AOT_CPU_BASE_PAGES) ", lsl #12\n"
    "    mov x1, x25\n"
    "    mov x2, x15\n"
    "    mov x3, x12\n"
    "    bl _hv_aot_slow_mem_c\n"
    "    b Laot_resume_or_exit\n"

    "_hv_aot_helper_thunk:\n"
    "    AOT_SAVE_FAST\n"
    "    AOT_SAVE_REST_GPRS\n"
    "    mov x19, x14\n"
    "    mov x20, x25\n"
    "    mov x21, x15\n"
    "    sub x0, x19, #" STR(HV_AOT_CPU_BASE_PAGES) ", lsl #12\n"
    "    mov x1, x20\n"
    "    mov x2, x21\n"
    "    bl _hv_aot_helper_fast\n"
    "    mov x14, x19\n"
    "    cmp x0, #1\n"
    "    b.eq Laot_hlp_full\n"
    "    cmp x0, #2\n"
    "    b.eq Laot_hlp_exit_fp\n"
    "    mov x15, x0\n"
    "    AOT_LOAD_REST_GPRS\n"
    "    AOT_LOAD_FAST_NO_X0\n"
    "    tbz x15, #0, 1f\n"
    "    ldr x25, [x14, #0x190]\n"
    "1:  tbz x15, #1, 2f\n"
    "    ldr x25, [x14, #0x158]\n"
    "2:  bic x15, x15, #3\n"
    "    ldr x0, [x14, #0]\n"
    "    br x15\n"

    "Laot_hlp_exit_fp:\n"
    "    AOT_SAVE_FP_ONLY\n"
    "    b _hv_exit_saved\n"

    "Laot_hlp_full:\n"
    "    AOT_SAVE_FP_ONLY\n"
    "    sub x0, x19, #" STR(HV_AOT_CPU_BASE_PAGES) ", lsl #12\n"
    "    mov x1, x20\n"
    "    mov x2, x21\n"
    "    bl _hv_aot_helper_c\n"
    "    b Laot_resume_or_exit\n"

    "_hv_aot_dispatch_thunk:\n"
    "    str x30, [x14, #240]\n"
    "    AOT_SAVE_FAST\n"
    "    sub x0, x14, #" STR(HV_AOT_CPU_BASE_PAGES) ", lsl #12\n"
    "    mov x1, x25\n"
    "    mov x2, x15\n"
    "    bl _hv_aot_dispatch_fast\n"
    "    cmp x0, #1\n"
    "    b.eq Laot_disp_full\n"
    "    mov x15, x0\n"
    "    AOT_LOAD_FAST_NO_X0\n"
    "    cbz x15, Laot_do_exit\n"
    "    ldr x25, [x14, #0x190]\n"
    "    ldr x0, [x14, #0]\n"
    "    br x15\n"

    "Laot_disp_full:\n"
    "    AOT_SAVE_REST_GPRS\n"
    "    AOT_SAVE_FP_ONLY\n"
    "    mov x19, x14\n"
    "    sub x0, x14, #" STR(HV_AOT_CPU_BASE_PAGES) ", lsl #12\n"
    "    mov x1, x25\n"
    "    mov x2, x15\n"
    "    bl _hv_aot_dispatch_c\n"

    "Laot_resume_or_exit:\n"
    "    cbz x0, Laot_exit_saved\n"
    "    mov x14, x19\n"
    "    mov x15, x0\n"
    "    AOT_LOAD_GUEST_NO_X0\n"
    "    tbz x15, #0, 1f\n"
    "    ldr x25, [x14, #0x190]\n"
    "1:  tbz x15, #1, 2f\n"
    "    ldr x25, [x14, #0x158]\n"
    "2:  bic x15, x15, #3\n"
    "    ldr x0, [x14, #0]\n"
    "    br x15\n"

    "Laot_exit_saved:\n"
    "    b _hv_exit_saved\n"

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

static inline uint32_t aot_pic_hash(uint64_t chash, uint32_t flags) {
    uint64_t h = chash ^ ((uint64_t)flags * 0xc2b2ae3d27d4eb4full);
    return (uint32_t)(h ^ (h >> 32));
}

static int aot_pic_ht_grow(HvAotRuntime *rt, uint32_t need) {
    uint32_t cap = rt->pic_ht_cap ? rt->pic_ht_cap : 256u;
    while (cap < need * 2u) cap <<= 1;
    if (cap == rt->pic_ht_cap && rt->pic_ht) return 0;
    HvAotPicSlot *nh = calloc(cap, sizeof *nh);
    if (!nh) return -1;
    uint32_t mask = cap - 1u;
    for (uint32_t i = 0; i < rt->pic_ht_cap; i++) {
        if (!rt->pic_ht[i].mod_idx) continue;
        uint32_t slot = aot_pic_hash(rt->pic_ht[i].content_hash64, rt->pic_ht[i].flags) & mask;
        while (nh[slot].mod_idx) slot = (slot + 1u) & mask;
        nh[slot] = rt->pic_ht[i];
    }
    free(rt->pic_ht);
    rt->pic_ht = nh;
    rt->pic_ht_cap = cap;
    return 0;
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
    free(rt->pic_ht);
    rt->pic_ht = NULL;
    rt->pic_ht_cap = rt->pic_ht_count = 0;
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

    int is_pic = (mod->mem_mode & HV_AOT_MOD_PIC) != 0u;
    if (is_pic) {
        if (aot_pic_ht_grow(rt, rt->pic_ht_count + mod->npages + 1u) != 0) return -1;
    } else {
        if (aot_ht_grow(rt, rt->ht_count + mod->npages + 1u) != 0) return -1;
    }

    uint32_t midx = rt->nmodules++;
    rt->modules[midx] = mod;

    if (is_pic) {
        uint32_t mask = rt->pic_ht_cap - 1u;
        for (uint32_t p = 0; p < mod->npages; p++) {
            uint64_t chash = mod->pages[p].content_hash64;
            uint32_t fl = mod->pages[p].flags;
            uint32_t slot = aot_pic_hash(chash, fl) & mask;
            while (rt->pic_ht[slot].mod_idx) {
                if (rt->pic_ht[slot].content_hash64 == chash && rt->pic_ht[slot].flags == fl) break;
                slot = (slot + 1u) & mask;
            }
            if (!rt->pic_ht[slot].mod_idx) rt->pic_ht_count++;
            rt->pic_ht[slot].content_hash64 = chash;
            rt->pic_ht[slot].flags = fl;
            rt->pic_ht[slot].mod_idx = midx + 1u;
            rt->pic_ht[slot].page_idx = p;
        }
        return (int)midx;
    }

    uint32_t mask = rt->ht_cap - 1u;
    for (uint32_t p = 0; p < mod->npages; p++) {
        uint64_t pva = mod->pages[p].guest_va & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
        uint32_t fl = mod->pages[p].flags;
        uint64_t chash = mod->pages[p].content_hash64;
        uint32_t slot = aot_page_hash(pva, fl) & mask;
        while (rt->ht[slot].mod_idx) {
            if (rt->ht[slot].page_va == pva && rt->ht[slot].flags == fl) {
                const HvAotModule *em = rt->modules[rt->ht[slot].mod_idx - 1u];
                if (em->pages[rt->ht[slot].page_idx].content_hash64 == chash) break;
            }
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
    HvAotPageVerify *arr = __atomic_load_n(&rt->ram_cache[ridx], __ATOMIC_ACQUIRE);
    if (!arr || __atomic_load_n(&rt->ram_cache_npages[ridx], __ATOMIC_ACQUIRE) < ram->npages) {
        pthread_mutex_lock(&m->tr_mu);
        arr = rt->ram_cache[ridx];
        if (!arr || rt->ram_cache_npages[ridx] < ram->npages) {
            HvAotPageVerify *nc = calloc(ram->npages, sizeof *nc);
            if (nc) {
                if (arr) {
                    memcpy(nc, arr, rt->ram_cache_npages[ridx] * sizeof *nc);
                }
                __atomic_store_n(&rt->ram_cache[ridx], nc, __ATOMIC_RELEASE);
                __atomic_store_n(&rt->ram_cache_npages[ridx], ram->npages, __ATOMIC_RELEASE);
                arr = nc;
            }
        }
        pthread_mutex_unlock(&m->tr_mu);
    }
    return arr ? &arr[pg] : NULL;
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

static void *aot_lookup_impl(HvAotRuntime *rt, HvMachine *m, HvCpu *cpu, uint64_t va, uint64_t pa,
                             uint32_t flags, int *out_is_pic) {
    if (out_is_pic) *out_is_pic = 0;
    if (!rt || !m || (!rt->ht_cap && !rt->pic_ht_cap) || (va & 3u)) return NULL;
    rt->stats.lookups++;

    uint64_t pva = va & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
    const HvAotHashSlot *first_match = NULL;
    uint32_t probe = 0;
    uint32_t mask = rt->ht_cap ? (rt->ht_cap - 1u) : 0u;
    if (rt->ht_cap) {
        probe = aot_page_hash(pva, flags) & mask;
        for (;;) {
            const HvAotHashSlot *s = &rt->ht[probe];
            if (!s->mod_idx) break;
            if (s->page_va == pva && s->flags == flags) {
                first_match = s;
                break;
            }
            probe = (probe + 1u) & mask;
        }
    }
    if (!first_match && !rt->pic_ht_cap) {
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

    /* 1. Try fixed-VA table by (page_va, flags, actual_hash). */
    const HvAotModule *mod = NULL;
    const HvAotPageDesc *pd = NULL;
    int is_pic = 0;
    if (first_match) {
        for (;;) {
            const HvAotHashSlot *s = &rt->ht[probe];
            if (!s->mod_idx) break;
            if (s->page_va == pva && s->flags == flags) {
                const HvAotModule *cm = rt->modules[s->mod_idx - 1u];
                const HvAotPageDesc *cp = &cm->pages[s->page_idx];
                if (cp->content_hash64 == actual_hash) {
                    mod = cm;
                    pd = cp;
                    break;
                }
            }
            probe = (probe + 1u) & mask;
        }
    }
    /* 2. Fall back to ASLR-independent PIC table keyed by (actual_hash, flags). */
    if ((!mod || !pd) && rt->pic_ht_cap) {
        uint32_t pmask = rt->pic_ht_cap - 1u;
        uint32_t ps = aot_pic_hash(actual_hash, flags) & pmask;
        for (;;) {
            const HvAotPicSlot *s = &rt->pic_ht[ps];
            if (!s->mod_idx) break;
            if (s->content_hash64 == actual_hash && s->flags == flags) {
                mod = rt->modules[s->mod_idx - 1u];
                pd = &mod->pages[s->page_idx];
                is_pic = 1;
                break;
            }
            ps = (ps + 1u) & pmask;
        }
    }
    if (!mod || !pd) {
        if (first_match) rt->stats.hash_mismatches++;
        rt->stats.misses++;
        static int dbg = -1;
        if (dbg < 0) dbg = getenv("HV_AOT_DEBUG") != NULL;
        if (dbg && first_match) {
            static uint64_t seen[16];
            static int nseen;
            int found_s = 0;
            for (int i = 0; i < nseen; i++) if (seen[i] == pva) { found_s = 1; break; }
            if (!found_s && nseen < 16) {
                seen[nseen++] = pva;
                const HvAotModule *fm = rt->modules[first_match->mod_idx - 1u];
                fprintf(stderr, "HV_AOT_DEBUG mismatch #%d: va=%#llx pa=%#llx fl=%#x actual=%#llx expected=%#llx\n",
                        nseen, (unsigned long long)pva, (unsigned long long)pa, flags,
                        (unsigned long long)actual_hash,
                        (unsigned long long)fm->pages[first_match->page_idx].content_hash64);
            }
        }
        return NULL;
    }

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

    if (cpu) cpu->aot_slide = is_pic ? (pva - pd->guest_va) : 0ull;
    if (out_is_pic) *out_is_pic = is_pic;
    rt->stats.hits++;
    return (void *)((const uint8_t *)mod->text_base + pd->entry_off_base + rel_off);
}

void *hv_aot_lookup(HvAotRuntime *rt, HvMachine *m, uint64_t va, uint64_t pa, uint32_t flags) {
    return aot_lookup_impl(rt, m, NULL, va, pa, flags, NULL);
}

void *hv_aot_lookup_for_cpu(HvAotRuntime *rt, HvCpu *cpu, uint64_t va, uint64_t pa, uint32_t flags) {
    return aot_lookup_impl(rt, cpu ? cpu->m : NULL, cpu, va, pa, flags, NULL);
}

void *hv_aot_lookup_for_cpu_ex(HvAotRuntime *rt, HvCpu *cpu, uint64_t va, uint64_t pa, uint32_t flags, int *out_is_pic) {
    return aot_lookup_impl(rt, cpu ? cpu->m : NULL, cpu, va, pa, flags, out_is_pic);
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

static inline int aot_va_outside_el0_win(uint32_t win_bits, uint64_t va) {
    if (win_bits == 8u) return va < (4ull << 30) || va >= (12ull << 30);
    if (win_bits == 12u) return va >= (12ull << 30);
    if (win_bits >= 30u && win_bits < 64u) return (va >> win_bits) != 0ull;
    return 1;
}

HV_PRESERVE_MOST uint64_t hv_aot_slow_mem_fast(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr, uint64_t va) {
    HvAotRuntime *rt = (HvAotRuntime *)imp->aot_ctx;
    const HvAotModule *mod = (const HvAotModule *)imp->module;
    if (!rt || !mod) return HV_AOT_FAST_ESCALATE_FULL;
    uint32_t ret_off = (uint32_t)(stub_ret_addr - (uintptr_t)mod->text_base);
    const HvAotSlowMemDesc *d = find_slow_mem_by_ret(mod, ret_off);
    if (!d) return HV_AOT_FAST_ESCALATE_FULL;
    if ((d->rflags & HV_AOT_SLOW_WIN_CHECK) &&
        !((cpu->el == 0) && aot_va_outside_el0_win(mod->win_bits, va))) {
        if (!(d->rflags & HV_AOT_SLOW_EXIT_AFTER)) return HV_AOT_FAST_DO_FAST_MEM;
        return HV_AOT_FAST_ESCALATE_FULL;
    }
    if (!(d->rflags & HV_AOT_SLOW_CAN_REFILL)) {
        if (!(d->rflags & HV_AOT_SLOW_EXIT_AFTER)) return HV_AOT_FAST_DO_FAST_MEM;
        return HV_AOT_FAST_ESCALATE_FULL;
    }
    int rr = hv_tlb_refill(cpu, va, d->rflags & HV_AOT_SLOW_REFILL_MASK);
    if (rr == 0) {
        __atomic_fetch_add(&rt->stats.slow_mem_calls, 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&rt->stats.slow_mem_refills, 1u, __ATOMIC_RELAXED);
        uint64_t rres = (uint64_t)((uintptr_t)mod->text_base + d->hot_retry_off);
        if (!cpu->el || (d->rflags & HV_AOT_SLOW_RELOAD_WIN)) rres |= HV_AOT_RES_RELOAD_WIN;
        if (d->rflags & HV_AOT_SLOW_RELOAD_KWIN) rres |= HV_AOT_RES_RELOAD_KWIN;
        return rres;
    }
    if (rr == 2 && !(d->rflags & HV_AOT_SLOW_EXIT_AFTER)) {
        return HV_AOT_FAST_DO_FAST_MEM;
    }
    return HV_AOT_FAST_ESCALATE_FULL;
}

uint64_t hv_aot_fast_mem_group(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr) {
    HvAotRuntime *rt = (HvAotRuntime *)imp->aot_ctx;
    const HvAotModule *mod = (const HvAotModule *)imp->module;
    if (!rt || !mod) { cpu->helper_join = stub_ret_addr; return 0; }
    uint32_t ret_off = (uint32_t)(stub_ret_addr - (uintptr_t)mod->text_base);
    const HvAotSlowMemDesc *d = find_slow_mem_by_ret(mod, ret_off);
    if (!d) { cpu->helper_join = stub_ret_addr; return 0; }
    uint64_t slide = (mod->mem_mode & HV_AOT_MOD_PIC) ? cpu->aot_slide : 0ull;
    const HvAotSlowMemDesc *d0 = d;
    const HvAotSlowMemDesc *end = mod->slow_mem_descs + mod->nslow_mem_descs;
    uint32_t count = 0;
    for (;;) {
        cpu->helper_info[0] = d->guest_pc + slide;
        cpu->helper_info[1] = d->guest_insn;
        if (hv_fast_slow_mem(cpu) != 0) {
            if (count) {
                __atomic_fetch_add(&rt->stats.slow_mem_calls, 1u, __ATOMIC_RELAXED);
                __atomic_fetch_add(&rt->stats.slow_mem_emulates, count, __ATOMIC_RELAXED);
            }
            cpu->helper_join = (uint64_t)((uintptr_t)mod->text_base + d->stub_ret_off);
            return 0;
        }
        count++;
        if (!(d0->rflags & HV_AOT_SLOW_HAS_ADJ_PROVED)) break;
        if (d + 1 >= end || d[1].guest_pc != d->guest_pc + 4u || !(d[1].rflags & HV_AOT_SLOW_PROVED)) break;
        d++;
    }
    __atomic_fetch_add(&rt->stats.slow_mem_calls, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&rt->stats.slow_mem_emulates, count, __ATOMIC_RELAXED);
    uint64_t jres = (uint64_t)((uintptr_t)mod->text_base + d->hot_join_off);
    if (!cpu->el || (d->rflags & HV_AOT_SLOW_RELOAD_WIN)) jres |= HV_AOT_RES_RELOAD_WIN;
    if (d->rflags & HV_AOT_SLOW_RELOAD_KWIN) jres |= HV_AOT_RES_RELOAD_KWIN;
    return jres;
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
        int allow_refill = 1;
        if (d->rflags & HV_AOT_SLOW_WIN_CHECK) {
            /* Only refill+retry for out-of-window accesses handled by cold_swtlb;
               in-window SIGBUSes (detached window, code-page writes) must emulate directly. */
            allow_refill = (cpu->el == 0) && aot_va_outside_el0_win(mod->win_bits, va);
        }
        if (allow_refill) {
            int rr = hv_tlb_refill(cpu, va, d->rflags & HV_AOT_SLOW_REFILL_MASK);
            if (rr == 0) {
                rt->stats.slow_mem_refills++;
                uint64_t rres = (uint64_t)((uintptr_t)mod->text_base + d->hot_retry_off);
                if (!cpu->el || (d->rflags & HV_AOT_SLOW_RELOAD_WIN)) rres |= HV_AOT_RES_RELOAD_WIN;
                if (d->rflags & HV_AOT_SLOW_RELOAD_KWIN) rres |= HV_AOT_RES_RELOAD_KWIN;
                return rres;
            }
        }
    }

    uint64_t slide = (mod->mem_mode & HV_AOT_MOD_PIC) ? cpu->aot_slide : 0ull;
    rt->stats.slow_mem_emulates++;
    {
        static int smdbg = -1;
        if (smdbg < 0) smdbg = getenv("HV_AOT_DEBUG") != NULL;
        if (smdbg) {
            static struct { uint32_t insn; uint32_t rfl; uint64_t cnt; } stab[64];
            static uint64_t stot;
            uint32_t k = (d->guest_insn ^ (d->guest_insn >> 16)) & 63u;
            if (stab[k].insn == d->guest_insn && stab[k].rfl == d->rflags) stab[k].cnt++;
            else if (stab[k].cnt < 4u) { stab[k].insn = d->guest_insn; stab[k].rfl = d->rflags; stab[k].cnt = 1u; }
            else stab[k].cnt--;
            if ((__atomic_add_fetch(&stot, 1, __ATOMIC_RELAXED) & 0x7ffffu) == 0) {
                fprintf(stderr, "HV_AOT_DEBUG top slow_mem_emul (tot=%llu):", (unsigned long long)stot);
                for (int j = 0; j < 6; j++) {
                    int bi = -1; uint64_t bc = 0;
                    for (int i = 0; i < 64; i++) if (stab[i].cnt > bc) { bc = stab[i].cnt; bi = i; }
                    if (bi < 0 || bc == 0) break;
                    fprintf(stderr, " insn=%#010x(rfl=%#x:%llu)", stab[bi].insn, stab[bi].rfl, (unsigned long long)bc);
                    stab[bi].cnt = 0;
                }
                fprintf(stderr, "\n");
            }
        }
    }
    int aborted = hv_mem_emulate(cpu, d->guest_insn, d->guest_pc + slide);
    if (aborted) return 0;

    const HvAotSlowMemDesc *d0 = d;
    const HvAotSlowMemDesc *end = mod->slow_mem_descs + mod->nslow_mem_descs;
    if (d0->rflags & HV_AOT_SLOW_HAS_ADJ_PROVED) {
        while (d + 1 < end &&
               d[1].guest_pc == d->guest_pc + 4u &&
               (d[1].rflags & HV_AOT_SLOW_PROVED)) {
            d++;
            rt->stats.slow_mem_emulates++;
            if (hv_mem_emulate(cpu, d->guest_insn, d->guest_pc + slide)) return 0;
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
            cpu->pc = d->guest_pc + slide + 4u;
            cpu->exit_reason = HV_EXIT_BRANCH;
            return 0;
        }
    }

    uint64_t res = (uint64_t)((uintptr_t)mod->text_base + d->hot_join_off);
    if (!cpu->el || (d->rflags & HV_AOT_SLOW_RELOAD_WIN)) res |= HV_AOT_RES_RELOAD_WIN;
    if (d->rflags & HV_AOT_SLOW_RELOAD_KWIN) res |= HV_AOT_RES_RELOAD_KWIN;
    return res;
}

/* Zero-NEON GPR-only HLE fast paths (compiled with -mgeneral-regs-only, zero libc calls). */
static inline uint8_t *aot_hle_resolve_page(HvCpu *cpu, uint64_t va, int write) {
    HvMachine *m = cpu->m;
    if (!m || m->watch_va || m->watch_pa) return NULL;
    int el = (int)cpu->el;
    int tbl = hv_tlb_table(cpu, el);
    uint64_t page = va & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
    HvTlbEntry *e = hv_tlb_ent(cpu, (uint32_t)((va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1)), tbl);
    uint64_t tag = e->tag;
    int ok = write ? (hv_tlb_is_rw(tag) && hv_tlb_tag_va(tag) == page)
                   : (hv_tlb_is_r(tag) && hv_tlb_tag_va(tag) == page);
    if (!ok) {
        if (hv_tlb_refill(cpu, va, (uint32_t)(write ? 1 : 0) | ((uint32_t)tbl << 1)) != 0) return NULL;
        tag = e->tag;
        ok = write ? (hv_tlb_is_rw(tag) && hv_tlb_tag_va(tag) == page)
                   : (hv_tlb_is_r(tag) && hv_tlb_tag_va(tag) == page);
        if (!ok) return NULL;
    }
    uint8_t *host = (uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
    HvRam *r = m->main_ram;
    if (!r || host < r->host || host >= r->host + r->size) {
        r = NULL;
        for (int i = 0; i < m->nram; i++) {
            if (host >= m->ram[i].host && host < m->ram[i].host + m->ram[i].size) {
                r = &m->ram[i];
                break;
            }
        }
    }
    if (!r) return NULL;
    if (write) {
        if (r->readonly) return NULL;
        uint64_t pg = (uint64_t)(host - r->host) >> HV_TLB_PAGE_BITS;
        if (__atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE)) return NULL;
    }
    return host;
}

static inline void aot_gpr_zero(uint8_t *p, uint32_t len) {
    while (len > 0 && ((uintptr_t)p & 7u)) {
        *(volatile uint8_t *)p = 0;
        p++; len--;
    }
#if defined(__aarch64__)
    if (len >= 128u) {
        while (((uintptr_t)p & 63u) && len >= 8u) {
            *(volatile uint64_t *)p = 0;
            p += 8; len -= 8u;
        }
        while (len >= 64u) {
            __asm__ volatile("dc zva, %0" : : "r"(p) : "memory");
            p += 64; len -= 64u;
        }
    }
    while (len >= 32u) {
        __asm__ volatile("stp xzr, xzr, [%0]\n\tstp xzr, xzr, [%0, #16]" : : "r"(p) : "memory");
        p += 32; len -= 32u;
    }
#endif
    while (len >= 8u) {
        *(volatile uint64_t *)p = 0;
        p += 8; len -= 8u;
    }
    while (len > 0) {
        *(volatile uint8_t *)p = 0;
        p++; len--;
    }
}

static inline void aot_gpr_fill(uint8_t *p, uint8_t byte, uint32_t len) {
    if (byte == 0) { aot_gpr_zero(p, len); return; }
    uint64_t pat = (uint64_t)byte * 0x0101010101010101ull;
#if defined(__aarch64__)
    while (len >= 32u) {
        __asm__ volatile("stp %1, %1, [%0]\n\tstp %1, %1, [%0, #16]" : : "r"(p), "r"(pat) : "memory");
        p += 32; len -= 32u;
    }
#endif
    while (len >= 8u) {
        *(volatile uint64_t *)p = pat;
        p += 8; len -= 8u;
    }
    while (len > 0) {
        *(volatile uint8_t *)p = byte;
        p++; len--;
    }
}

static inline void aot_gpr_copy_fwd(uint8_t *dst, const uint8_t *src, uint32_t len) {
#if defined(__aarch64__)
    while (len >= 32u) {
        uint64_t a, b, c, d;
        __asm__ volatile(
            "ldp %0, %1, [%4]\n\t"
            "ldp %2, %3, [%4, #16]\n\t"
            "stp %0, %1, [%5]\n\t"
            "stp %2, %3, [%5, #16]"
            : "=&r"(a), "=&r"(b), "=&r"(c), "=&r"(d)
            : "r"(src), "r"(dst)
            : "memory");
        src += 32; dst += 32; len -= 32u;
    }
#endif
    while (len >= 8u) {
        uint64_t w;
        __asm__ volatile("ldr %0, [%1]\n\tstr %0, [%2]" : "=&r"(w) : "r"(src), "r"(dst) : "memory");
        src += 8; dst += 8; len -= 8u;
    }
    while (len > 0) {
        *(volatile uint8_t *)dst = *(const volatile uint8_t *)src;
        src++; dst++; len--;
    }
}

static inline int aot_gpr_scan_nz(const uint8_t *p, uint32_t len) {
#if defined(__aarch64__)
    while (len >= 32u) {
        uint64_t a, b, c, d;
        __asm__ volatile("ldp %0, %1, [%4]\n\tldp %2, %3, [%4, #16]"
                         : "=&r"(a), "=&r"(b), "=&r"(c), "=&r"(d)
                         : "r"(p) : "memory");
        if ((a | b | c | d) != 0) return 1;
        p += 32; len -= 32u;
    }
#endif
    while (len >= 8u) {
        uint64_t w = *(const volatile uint64_t *)p;
        if (w != 0) return 1;
        p += 8; len -= 8u;
    }
    while (len > 0) {
        if (*(const volatile uint8_t *)p != 0) return 1;
        p++; len--;
    }
    return 0;
}

static inline int aot_gpr_memcmp(const uint8_t *a, const uint8_t *b, uint32_t len) {
    while (len >= 8u) {
        uint64_t wa = *(const volatile uint64_t *)a;
        uint64_t wb = *(const volatile uint64_t *)b;
        if (wa != wb) {
            for (uint32_t i = 0; i < 8u; i++) {
                if (a[i] != b[i]) return (int)a[i] - (int)b[i];
            }
        }
        a += 8; b += 8; len -= 8u;
    }
    while (len > 0) {
        if (*a != *b) return (int)*a - (int)*b;
        a++; b++; len--;
    }
    return 0;
}

static int aot_hle_exec_fast(HvCpu *cpu, HvHleKind kind) {
    if (!cpu || !cpu->m || cpu->m->watch_va || cpu->m->watch_pa) return 0;
    const uint64_t pmask = HV_AOT_PAGE_SIZE - 1ull;
    if (kind == HV_HLE_BZERO || kind == HV_HLE_MEMSET) {
        int is_memset = (kind == HV_HLE_MEMSET);
        uint64_t dst = cpu->x[0];
        uint8_t byte = is_memset ? (uint8_t)(cpu->x[1] & 0xffu) : 0u;
        uint64_t n = is_memset ? cpu->x[2] : cpu->x[1];
        if (n == 0) {
            if (is_memset) cpu->x[0] = dst;
            hv_hle_g_stats.hits[kind]++;
            cpu->pc = cpu->x[30];
            return 1;
        }
        uint64_t cap = is_memset ? 4096ull : 32768ull;
        if (n > cap) return 0;
        uint8_t *ptrs[3];
        uint32_t lens[3];
        uint32_t nc = 0;
        uint64_t cur = dst, rem = n;
        while (rem > 0) {
            if (nc >= 3u) return 0;
            uint64_t step = HV_AOT_PAGE_SIZE - (cur & pmask);
            if (step > rem) step = rem;
            uint8_t *h = aot_hle_resolve_page(cpu, cur, 1);
            if (!h) return 0;
            ptrs[nc] = h;
            lens[nc] = (uint32_t)step;
            nc++;
            cur += step;
            rem -= step;
        }
        for (uint32_t i = 0; i < nc; i++) aot_gpr_fill(ptrs[i], byte, lens[i]);
        if (is_memset) cpu->x[0] = dst;
        hv_hle_g_stats.hits[kind]++;
        hv_hle_g_stats.bytes_moved += n;
        cpu->pc = cpu->x[30];
        return 1;
    }
    if (kind == HV_HLE_MEMCMP_ZERO) {
        uint64_t ptr = cpu->x[0], n = cpu->x[1];
        if (n == 0) {
            cpu->x[0] = 0;
            hv_hle_g_stats.hits[kind]++;
            cpu->pc = cpu->x[30];
            return 1;
        }
        if ((n < 64u && (n & 7ull) != 0) || n > 65536ull) return 0;
        uint8_t *ptrs[5];
        uint32_t lens[5];
        uint32_t nc = 0;
        uint64_t cur = ptr, rem = n;
        while (rem > 0) {
            if (nc >= 5u) return 0;
            uint64_t step = HV_AOT_PAGE_SIZE - (cur & pmask);
            if (step > rem) step = rem;
            uint8_t *h = aot_hle_resolve_page(cpu, cur, 0);
            if (!h) return 0;
            ptrs[nc] = h;
            lens[nc] = (uint32_t)step;
            nc++;
            cur += step;
            rem -= step;
        }
        int nz = 0;
        for (uint32_t i = 0; i < nc; i++) {
            if (aot_gpr_scan_nz(ptrs[i], lens[i])) { nz = 1; break; }
        }
        cpu->x[0] = (uint64_t)nz;
        hv_hle_g_stats.hits[kind]++;
        hv_hle_g_stats.bytes_moved += n;
        cpu->pc = cpu->x[30];
        return 1;
    }
    if (kind == HV_HLE_MEMMOVE || kind == HV_HLE_MEMCPY) {
        uint64_t dst = cpu->x[0], src = cpu->x[1], n = cpu->x[2];
        if (n == 0 || dst == src) {
            cpu->x[0] = dst;
            hv_hle_g_stats.hits[kind]++;
            cpu->pc = cpu->x[30];
            return 1;
        }
        if (n > 4096ull || (dst > src && dst - src < n)) return 0;
        uint8_t *sp[3], *dp[3];
        uint32_t ln[3];
        uint32_t nc = 0;
        for (uint64_t off = 0; off < n; ) {
            if (nc >= 3u) return 0;
            uint64_t srem = HV_AOT_PAGE_SIZE - ((src + off) & pmask);
            uint64_t drem = HV_AOT_PAGE_SIZE - ((dst + off) & pmask);
            uint64_t step = srem < drem ? srem : drem;
            if (step > n - off) step = n - off;
            uint8_t *hs = aot_hle_resolve_page(cpu, src + off, 0);
            uint8_t *hd = aot_hle_resolve_page(cpu, dst + off, 1);
            if (!hs || !hd) return 0;
            sp[nc] = hs; dp[nc] = hd; ln[nc] = (uint32_t)step;
            nc++;
            off += step;
        }
        for (uint32_t i = 0; i < nc; i++) aot_gpr_copy_fwd(dp[i], sp[i], ln[i]);
        cpu->x[0] = dst;
        hv_hle_g_stats.hits[kind]++;
        hv_hle_g_stats.bytes_moved += n;
        cpu->pc = cpu->x[30];
        return 1;
    }
    if (kind == HV_HLE_MEMCMP) {
        uint64_t a = cpu->x[0], b = cpu->x[1], n = cpu->x[2];
        if (n == 0) {
            cpu->x[0] = 0;
            hv_hle_g_stats.hits[kind]++;
            cpu->pc = cpu->x[30];
            return 1;
        }
        if (n > 4096ull) return 0;
        uint64_t off = 0;
        while (off < n) {
            uint64_t arem = HV_AOT_PAGE_SIZE - ((a + off) & pmask);
            uint64_t brem = HV_AOT_PAGE_SIZE - ((b + off) & pmask);
            uint64_t step = arem < brem ? arem : brem;
            if (step > n - off) step = n - off;
            uint8_t *ha = aot_hle_resolve_page(cpu, a + off, 0);
            uint8_t *hb = aot_hle_resolve_page(cpu, b + off, 0);
            if (!ha || !hb) return 0;
            int cmp = aot_gpr_memcmp(ha, hb, (uint32_t)step);
            if (cmp != 0) {
                cpu->x[0] = (uint64_t)(int64_t)cmp;
                hv_hle_g_stats.hits[kind]++;
                hv_hle_g_stats.bytes_moved += off + step;
                cpu->pc = cpu->x[30];
                return 1;
            }
            off += step;
        }
        cpu->x[0] = 0;
        hv_hle_g_stats.hits[kind]++;
        hv_hle_g_stats.bytes_moved += n;
        cpu->pc = cpu->x[30];
        return 1;
    }
    return 0;
}

uint64_t hv_aot_helper_fast(HvCpu *cpu, const HvAotImports *imp, uintptr_t stub_ret_addr) {
    HvAotRuntime *rt = (HvAotRuntime *)imp->aot_ctx;
    const HvAotModule *mod = (const HvAotModule *)imp->module;
    if (!rt || !mod) return HV_AOT_FAST_ESCALATE_FULL;
    uint32_t ret_off = (uint32_t)(stub_ret_addr - (uintptr_t)mod->text_base);
    const HvAotHelperDesc *d = find_helper_by_ret(mod, ret_off);
    if (!d) return HV_AOT_FAST_ESCALATE_FULL;

    if (d->op == HV_AOT_OP_HLE) {
        if (!aot_hle_exec_fast(cpu, (HvHleKind)d->flags)) return HV_AOT_FAST_ESCALATE_FULL;
        __atomic_fetch_add(&rt->stats.helper_calls, 1u, __ATOMIC_RELAXED);
        uint64_t rva = cpu->pc;
        HvMachine *m = cpu->m;
        if (m && (rva & 3u) == 0 && rva != m->stop_pc && rva != m->stop_pc2 &&
            !__atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED) && !cpu->halted) {
            uint32_t fl = aot_block_flags(cpu);
            uint64_t rsalt = cpu->ret_salt[(fl & HV_BLOCK_EL1) != 0].v;
            uint32_t ridx = (uint32_t)((rva >> 2) & ((1u << HV_RET_BITS) - 1u));
            const uint64_t *re = (const uint64_t *)(const void *)(cpu->ret_tab[fl & (HV_IJC_TABLES - 1u)] + ridx * 16u);
            if (re[0] == (rva ^ rsalt) && re[1]) {
                uint64_t r = re[1];
                if (!cpu->el) r |= HV_AOT_RES_RELOAD_WIN;
                return r;
            }
            /* Fallback: fast zero-NEON IJC/AOT lookup for return target before exiting. */
            void *ac = hv_aot_ijc_resolve_fast(cpu, rva, fl);
            if (ac) {
                uint64_t v = (uint64_t)(uintptr_t)ac;
                cpu->aot_slide = (uint64_t)(((int64_t)v >> 44) << HV_TLB_PAGE_BITS);
                uint64_t r = v & 0x00000fffffffffffull;
                if (!cpu->el) r |= HV_AOT_RES_RELOAD_WIN;
                return r;
            }
        }
        cpu->exit_reason = HV_EXIT_BRANCH;
        return HV_AOT_FAST_EXIT_NEED_FP;
    }

    if (d->flags & HV_AOT_HLP_EXIT_AFTER) return HV_AOT_FAST_ESCALATE_FULL;
    uint64_t gpc = d->guest_pc + ((mod->mem_mode & HV_AOT_MOD_PIC) ? cpu->aot_slide : 0ull);
    HvHelperInfo info = { .pc = gpc, .insn = d->guest_insn, .op = d->op };
    cpu->helper_ret = (uint64_t)((uintptr_t)mod->text_base + d->hot_join_off);
    uint32_t rt_reg = d->guest_insn & 31u;
    uint64_t xt = (rt_reg == 31u) ? 0ull : cpu->x[rt_reg];
    uint64_t f = hv_fast_el_helper(cpu, &info, xt);
    if (f == 0) return HV_AOT_FAST_ESCALATE_FULL;
    __atomic_fetch_add(&rt->stats.helper_calls, 1u, __ATOMIC_RELAXED);
    if (f == 2) return HV_AOT_FAST_EXIT_NEED_FP;
    if (f & 1u) {
#if defined(__aarch64__)
        __asm__ volatile("isb" ::: "memory");
#endif
    }
    uint64_t r = f & ~1ull;
    if (!cpu->el) r |= HV_AOT_RES_RELOAD_WIN;
    return r;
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
    {
        static int hdbg = -1;
        if (hdbg < 0) hdbg = getenv("HV_AOT_DEBUG") != NULL;
        if (hdbg) {
            static struct { uint64_t pc; uint32_t insn; uint32_t op; uint64_t cnt; } htab[64];
            static uint64_t htot;
            uint32_t k = (uint32_t)((d->guest_pc >> 2) ^ (d->op * 2654435761u)) & 63u;
            if (htab[k].pc == d->guest_pc && htab[k].op == d->op) htab[k].cnt++;
            else if (htab[k].cnt < 4u) { htab[k].pc = d->guest_pc; htab[k].insn = d->guest_insn; htab[k].op = d->op; htab[k].cnt = 1u; }
            else htab[k].cnt--;
            if ((__atomic_add_fetch(&htot, 1, __ATOMIC_RELAXED) & 0x7ffffu) == 0) {
                fprintf(stderr, "HV_AOT_DEBUG top helper (tot=%llu):", (unsigned long long)htot);
                for (int j = 0; j < 6; j++) {
                    int bi = -1; uint64_t bc = 0;
                    for (int i = 0; i < 64; i++) if (htab[i].cnt > bc) { bc = htab[i].cnt; bi = i; }
                    if (bi < 0 || bc == 0) break;
                    fprintf(stderr, " pc=%#llx(op=%u,insn=%#010x:%llu)", (unsigned long long)htab[bi].pc, htab[bi].op, htab[bi].insn, (unsigned long long)bc);
                    htab[bi].cnt = 0;
                }
                fprintf(stderr, "\n");
            }
        }
    }

    if (d->op == HV_AOT_OP_HLE) {
        if (hv_hle_exec(cpu, (HvHleKind)d->flags)) {
            uint64_t rva = cpu->pc;
            HvMachine *m = cpu->m;
            if (m && (rva & 3u) == 0 && rva != m->stop_pc && rva != m->stop_pc2 &&
                !__atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED) && !cpu->halted) {
                uint32_t fl = aot_block_flags(cpu);
                uint64_t rsalt = cpu->ret_salt[(fl & HV_BLOCK_EL1) != 0].v;
                uint32_t ridx = (uint32_t)((rva >> 2) & ((1u << HV_RET_BITS) - 1u));
                const uint64_t *re = (const uint64_t *)(const void *)(cpu->ret_tab[fl & (HV_IJC_TABLES - 1u)] + ridx * 16u);
                if (re[0] == (rva ^ rsalt) && re[1]) {
                    uint64_t r = re[1];
                    if (!cpu->el) r |= HV_AOT_RES_RELOAD_WIN;
                    return r;
                }
            }
            return hv_aot_dispatch_c(cpu, imp, rva);
        }
        uint64_t hres = (uint64_t)((uintptr_t)mod->text_base + d->hot_join_off);
        if (!cpu->el) hres |= HV_AOT_RES_RELOAD_WIN;
        return hres;
    }

    uint64_t gpc = d->guest_pc + ((mod->mem_mode & HV_AOT_MOD_PIC) ? cpu->aot_slide : 0ull);
    HvHelperInfo info = { .pc = gpc, .insn = d->guest_insn, .op = d->op };
    cpu->helper_ret = 0;
    uint32_t leave = hv_helper(cpu, &info);
    if (leave) return 0;
    if (cpu->helper_ret) {
        uint64_t r = cpu->helper_ret & ~1ull;
        if (!cpu->el) r |= HV_AOT_RES_RELOAD_WIN;
        return r;
    }

    if (d->flags & HV_AOT_HLP_EXIT_AFTER) {
        cpu->pc = gpc + 4u;
        cpu->exit_reason = HV_EXIT_BRANCH;
        return 0;
    }

    uint64_t res = (uint64_t)((uintptr_t)mod->text_base + d->hot_join_off);
    if (!cpu->el || (d->flags & HV_AOT_HLP_RELOAD_WIN)) res |= HV_AOT_RES_RELOAD_WIN;
    if (d->flags & HV_AOT_HLP_RELOAD_KWIN) res |= HV_AOT_RES_RELOAD_KWIN;
    return res;
}

HV_PRESERVE_MOST uint64_t hv_aot_dispatch_fast(HvCpu *cpu, const HvAotImports *imp, uint64_t target_va) {
    HvAotRuntime *rt = (HvAotRuntime *)imp->aot_ctx;
    HvMachine *m = cpu->m;
    if (!rt || !m || (target_va & 3u)) return HV_AOT_FAST_ESCALATE_FULL;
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

    HvRam *ram = hv_ram_lookup(m, pa);
    if (!ram) return HV_AOT_FAST_ESCALATE_FULL;
    uint64_t pg = (pa - ram->pa) >> HV_AOT_PAGE_SHIFT;
    if (pg >= ram->npages) return HV_AOT_FAST_ESCALATE_FULL;
    if (!__atomic_load_n(&ram->code_pages[pg], __ATOMIC_RELAXED)) return HV_AOT_FAST_ESCALATE_FULL;
    uint32_t ridx = (uint32_t)(ram - m->ram);
    if (ridx >= HV_MAX_RAM) return HV_AOT_FAST_ESCALATE_FULL;
    HvAotPageVerify *arr = __atomic_load_n(&rt->ram_cache[ridx], __ATOMIC_ACQUIRE);
    if (!arr || pg >= rt->ram_cache_npages[ridx]) return HV_AOT_FAST_ESCALATE_FULL;
    HvAotPageVerify *vc = &arr[pg];
    uint32_t pgen = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
    uint32_t wseq = __atomic_load_n(&ram->write_seq[pg], __ATOMIC_ACQUIRE);
    if (!__atomic_load_n(&vc->valid, __ATOMIC_ACQUIRE) || vc->page_gen != pgen || vc->write_seq != wseq)
        return HV_AOT_FAST_ESCALATE_FULL;

    uint64_t actual_hash = vc->hash64;
    uint32_t flags = aot_block_flags(cpu);
    uint64_t pva = target_va & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
    const HvAotModule *mod = NULL;
    const HvAotPageDesc *pd = NULL;
    int is_pic = 0;

    if (rt->ht_cap) {
        uint32_t mask = rt->ht_cap - 1u;
        uint32_t probe = aot_page_hash(pva, flags) & mask;
        for (;;) {
            const HvAotHashSlot *s = &rt->ht[probe];
            if (!s->mod_idx) break;
            if (s->page_va == pva && s->flags == flags) {
                const HvAotModule *cm = rt->modules[s->mod_idx - 1u];
                const HvAotPageDesc *cp = &cm->pages[s->page_idx];
                if (cp->content_hash64 == actual_hash) {
                    mod = cm;
                    pd = cp;
                    break;
                }
            }
            probe = (probe + 1u) & mask;
        }
    }
    if ((!mod || !pd) && rt->pic_ht_cap) {
        uint32_t pmask = rt->pic_ht_cap - 1u;
        uint32_t ps = aot_pic_hash(actual_hash, flags) & pmask;
        for (;;) {
            const HvAotPicSlot *s = &rt->pic_ht[ps];
            if (!s->mod_idx) break;
            if (s->content_hash64 == actual_hash && s->flags == flags) {
                mod = rt->modules[s->mod_idx - 1u];
                pd = &mod->pages[s->page_idx];
                is_pic = 1;
                break;
            }
            ps = (ps + 1u) & pmask;
        }
    }
    if (!mod || !pd) {
        __atomic_fetch_add(&rt->stats.lookups, 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&rt->stats.hash_cache_hits, 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&rt->stats.dispatch_calls, 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&rt->stats.misses, 1u, __ATOMIC_RELAXED);
        cpu->pc = target_va;
        cpu->exit_reason = HV_EXIT_BRANCH;
        return 0;
    }
    uint32_t insn_idx = (uint32_t)((target_va & (HV_AOT_PAGE_SIZE - 1u)) >> 2);
    if (insn_idx >= pd->ninsns) return HV_AOT_FAST_ESCALATE_FULL;
    uint32_t rel_off = mod->pc_map[pd->map_off + insn_idx];
    if (rel_off == HV_AOT_NO_ENTRY) return HV_AOT_FAST_ESCALATE_FULL;

    void *entry = (void *)((const uint8_t *)mod->text_base + pd->entry_off_base + rel_off);
    cpu->aot_slide = is_pic ? (pva - pd->guest_va) : 0ull;
    __atomic_fetch_add(&rt->stats.lookups, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&rt->stats.hash_cache_hits, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&rt->stats.hits, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&rt->stats.dispatch_calls, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&rt->stats.dispatch_hits, 1u, __ATOMIC_RELAXED);
    if (flags & HV_BLOCK_EL1) __atomic_fetch_add(&rt->stats.dispatch_el1, 1u, __ATOMIC_RELAXED);
    else if (is_pic) __atomic_fetch_add(&rt->stats.dispatch_pic, 1u, __ATOMIC_RELAXED);
    else __atomic_fetch_add(&rt->stats.dispatch_sc, 1u, __ATOMIC_RELAXED);

    uint32_t *ijc_code = NULL;
    int pack_ok = hv_aot_pack_ijc_code(entry, cpu->aot_slide, is_pic, &ijc_code);
    int fill_ok = 0;
    if (cpu->pc_state && cpu->pc_state->ijc && pack_ok) {
        HvBlock tb = {
            .va = target_va,
            .pa = pa,
            .flags = (uint16_t)flags,
            .sub_idx = 8u,
            .gen = pgen,
            .ram = ram,
            .pg = pg,
            .code = ijc_code,
        };
        fill_ok = hv_ijc_fill_checked(cpu, &tb);
        if (!fill_ok)
            __atomic_fetch_add(&rt->stats.dispatch_fill_fail, 1u, __ATOMIC_RELAXED);
    }
    {
        static int dfdbg = -1;
        if (dfdbg < 0) dfdbg = getenv("HV_AOT_DEBUG") != NULL;
        if (dfdbg) {
            static struct { uint64_t va; uint64_t slide; uint32_t meta; uint64_t cnt; } dftab[128];
            static uint64_t dftot;
            uint32_t meta = ((uint32_t)is_pic) | ((uint32_t)pack_ok << 1) | ((uint32_t)fill_ok << 2) | ((flags & 1u) << 3);
            uint32_t k = (uint32_t)((target_va >> 2) ^ (target_va >> 14) ^ (meta * 2654435761u)) & 127u;
            if (dftab[k].va == target_va && dftab[k].meta == meta) dftab[k].cnt++;
            else if (dftab[k].cnt < 4u) { dftab[k].va = target_va; dftab[k].slide = cpu->aot_slide; dftab[k].meta = meta; dftab[k].cnt = 1u; }
            else dftab[k].cnt--;
            if ((__atomic_add_fetch(&dftot, 1, __ATOMIC_RELAXED) & 0x7ffffu) == 0) {
                fprintf(stderr, "HV_AOT_DEBUG top dispatch_fast (tot=%llu):", (unsigned long long)dftot);
                for (int j = 0; j < 8; j++) {
                    int bi = -1; uint64_t bc = 0;
                    for (int i = 0; i < 128; i++) if (dftab[i].cnt > bc) { bc = dftab[i].cnt; bi = i; }
                    if (bi < 0 || bc == 0) break;
                    fprintf(stderr, " va=%#llx(pic=%u,pk=%u,fl=%u,sl=%#llx:%llu)",
                            (unsigned long long)dftab[bi].va, dftab[bi].meta & 1u,
                            (dftab[bi].meta >> 1) & 1u, (dftab[bi].meta >> 2) & 1u,
                            (unsigned long long)dftab[bi].slide, (unsigned long long)bc);
                    dftab[bi].cnt = 0;
                }
                fprintf(stderr, "\n");
            }
        }
    }
    return (uint64_t)(uintptr_t)entry;
}

HV_PRESERVE_MOST void *hv_aot_ijc_resolve_fast(HvCpu *cpu, uint64_t target_va, uint32_t flags) {
    HvMachine *m = cpu->m;
    HvAotRuntime *rt = m ? m->aot : NULL;
    if (!rt || (target_va & 3u) || target_va == m->stop_pc || target_va == m->stop_pc2) return NULL;
    /* Side-effect-free walk only (NEVER raise a guest instruction abort inside hv_ijc_resolve_asm!). */
    HvWalk w;
    hv_mmu_walk(cpu, target_va, HV_ACC_EXEC, (flags & HV_BLOCK_EL1) ? 1 : 0, &w);
    if (w.fsc) return NULL;
    uint64_t pa = w.pa;
    HvRam *ram = hv_ram_lookup(m, pa);
    if (!ram) return NULL;
    uint64_t pg = (pa - ram->pa) >> HV_AOT_PAGE_SHIFT;
    if (pg >= ram->npages || !__atomic_load_n(&ram->code_pages[pg], __ATOMIC_RELAXED)) return NULL;
    uint32_t ridx = (uint32_t)(ram - m->ram);
    if (ridx >= HV_MAX_RAM) return NULL;
    HvAotPageVerify *arr = __atomic_load_n(&rt->ram_cache[ridx], __ATOMIC_ACQUIRE);
    if (!arr || pg >= rt->ram_cache_npages[ridx]) return NULL;
    HvAotPageVerify *vc = &arr[pg];
    uint32_t pgen = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
    uint32_t wseq = __atomic_load_n(&ram->write_seq[pg], __ATOMIC_ACQUIRE);
    if (!__atomic_load_n(&vc->valid, __ATOMIC_ACQUIRE) || vc->page_gen != pgen || vc->write_seq != wseq)
        return NULL;

    uint64_t actual_hash = vc->hash64;
    uint64_t pva = target_va & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
    const HvAotModule *mod = NULL;
    const HvAotPageDesc *pd = NULL;
    int is_pic = 0;

    if (rt->ht_cap) {
        uint32_t mask = rt->ht_cap - 1u;
        uint32_t probe = aot_page_hash(pva, flags) & mask;
        for (;;) {
            const HvAotHashSlot *s = &rt->ht[probe];
            if (!s->mod_idx) break;
            if (s->page_va == pva && s->flags == flags) {
                const HvAotModule *cm = rt->modules[s->mod_idx - 1u];
                const HvAotPageDesc *cp = &cm->pages[s->page_idx];
                if (cp->content_hash64 == actual_hash) { mod = cm; pd = cp; break; }
            }
            probe = (probe + 1u) & mask;
        }
    }
    if ((!mod || !pd) && rt->pic_ht_cap) {
        uint32_t pmask = rt->pic_ht_cap - 1u;
        uint32_t ps = aot_pic_hash(actual_hash, flags) & pmask;
        for (;;) {
            const HvAotPicSlot *s = &rt->pic_ht[ps];
            if (!s->mod_idx) break;
            if (s->content_hash64 == actual_hash && s->flags == flags) {
                mod = rt->modules[s->mod_idx - 1u];
                pd = &mod->pages[s->page_idx];
                is_pic = 1;
                break;
            }
            ps = (ps + 1u) & pmask;
        }
    }
    if (!mod || !pd) return NULL;
    uint32_t insn_idx = (uint32_t)((target_va & (HV_AOT_PAGE_SIZE - 1u)) >> 2);
    if (insn_idx >= pd->ninsns) return NULL;
    uint32_t rel_off = mod->pc_map[pd->map_off + insn_idx];
    if (rel_off == HV_AOT_NO_ENTRY) return NULL;
    void *entry = (void *)((const uint8_t *)mod->text_base + pd->entry_off_base + rel_off);
    uint64_t slide = is_pic ? (pva - pd->guest_va) : 0ull;
    uint32_t *ijc_code = NULL;
    if (!hv_aot_pack_ijc_code(entry, slide, is_pic, &ijc_code)) return NULL;
    cpu->aot_slide = slide;
    if (cpu->pc_state && cpu->pc_state->ijc) {
        HvBlock tb = {
            .va = target_va, .pa = pa, .flags = (uint16_t)flags, .sub_idx = 8u,
            .gen = pgen, .ram = ram, .pg = pg, .code = ijc_code,
        };
        hv_ijc_fill_checked(cpu, &tb);
    }
    return (void *)ijc_code;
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
    int is_pic = 0;
    void *entry = hv_aot_lookup_for_cpu_ex(rt, cpu, target_va, pa, flags, &is_pic);
    if (!entry) {
        /* Boost mode: if a live JIT block exists for runtime-generated/unknown code, fill IJC and jump straight in. */
        if (m->jit.base && !m->no_jit) {
            void *jcode = hv_ijc_resolve(cpu, target_va, flags);
            if (jcode) {
                if (cpu->pc_state) {
                    uint64_t pub = __atomic_load_n(&m->jit_pub_seq, __ATOMIC_ACQUIRE);
                    if (cpu->pc_state->seen_pub_seq != pub) {
                        cpu->pc_state->seen_pub_seq = pub;
#if defined(__aarch64__)
                        __asm__ volatile("isb" ::: "memory");
#endif
                    }
                }
                cpu->aot_slide = 0;
                return (uint64_t)(uintptr_t)jcode;
            }
        }
        static int ddbg = -1;
        if (ddbg < 0) ddbg = getenv("HV_AOT_DEBUG") != NULL;
        if (ddbg) {
            static struct { uint64_t pva; uint32_t fl; uint64_t cnt; } mtab[256];
            static uint64_t mtot;
            uint64_t mp = target_va & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
            uint32_t s = (uint32_t)((mp >> 14) ^ (flags * 2654435761u)) & 255u;
            if (mtab[s].pva == mp && mtab[s].fl == flags) mtab[s].cnt++;
            else if (mtab[s].cnt < 4u) { mtab[s].pva = mp; mtab[s].fl = flags; mtab[s].cnt = 1u; }
            else mtab[s].cnt--;
            if ((__atomic_add_fetch(&mtot, 1, __ATOMIC_RELAXED) & 0x7ffffu) == 0) {
                fprintf(stderr, "HV_AOT_DEBUG top dispatch misses (tot=%llu):", (unsigned long long)mtot);
                for (int k = 0; k < 8; k++) {
                    int bi = -1; uint64_t bc = 0;
                    for (int i = 0; i < 256; i++) if (mtab[i].cnt > bc) { bc = mtab[i].cnt; bi = i; }
                    if (bi < 0 || bc == 0) break;
                    fprintf(stderr, " %#llx(f%u:%llu)", (unsigned long long)mtab[bi].pva, mtab[bi].fl, (unsigned long long)bc);
                    mtab[bi].cnt = 0;
                }
                fprintf(stderr, "\n");
            }
        }
        cpu->pc = target_va;
        cpu->exit_reason = HV_EXIT_BRANCH;
        return 0;
    }

    /* Populate HvCpu's 2-way IJC data table (fixed-VA and packed-slide --pic modules). */
    uint32_t *ijc_code = NULL;
    if (cpu->pc_state && cpu->pc_state->ijc &&
        hv_aot_pack_ijc_code(entry, cpu->aot_slide, is_pic, &ijc_code)) {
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
                .code = ijc_code,
            };
            hv_ijc_fill_checked(cpu, &tb);
        }
    }

    rt->stats.dispatch_hits++;
    uint64_t res = (uint64_t)(uintptr_t)entry;
    if (!cpu->el) res |= HV_AOT_RES_RELOAD_WIN;
    return res;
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
            if (!d && cand->nslow_mem_descs > 0) {
                /* Check cold win2 load/store right after stub_ret_off (stub_ret_off is strictly ascending). */
                uint32_t lo = 0, hi = cand->nslow_mem_descs;
                while (lo < hi) {
                    uint32_t mid = lo + ((hi - lo) >> 1);
                    if (cand->slow_mem_descs[mid].stub_ret_off <= fault_off) lo = mid + 1u;
                    else hi = mid;
                }
                if (lo > 0) {
                    const HvAotSlowMemDesc *cd = &cand->slow_mem_descs[lo - 1u];
                    if ((cd->rflags & HV_AOT_SLOW_WIN_CHECK) && fault_off - cd->stub_ret_off <= 40u) {
                        d = cd;
                    }
                }
            }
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
    if (!d && mod->nslow_mem_descs > 0) {
        uint32_t lo = 0, hi = mod->nslow_mem_descs;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (mod->slow_mem_descs[mid].stub_ret_off <= fault_off) lo = mid + 1u;
            else hi = mid;
        }
        if (lo > 0) {
            const HvAotSlowMemDesc *cd = &mod->slow_mem_descs[lo - 1u];
            if ((cd->rflags & HV_AOT_SLOW_WIN_CHECK) && fault_off - cd->stub_ret_off <= 40u) d = cd;
        }
    }
    if (!d) return 0;

    rt->stats.win_faults++;
    {
        static int wdbg = -1;
        static int wcnt;
        if (wdbg < 0) wdbg = getenv("HV_AOT_DEBUG") != NULL;
        if (wdbg && wcnt < 10) {
            wcnt++;
            uint64_t c_reg = uc->uc_mcontext->__ss.__x[14];
            HvCpu *cc = (c_reg >= HV_CPU_BASE && ((c_reg - HV_CPU_BASE) & 127u) == 0)
                        ? (HvCpu *)(uintptr_t)(c_reg - HV_CPU_BASE) : NULL;
            fprintf(stderr, "HV_AOT_DEBUG win_fault #%d: gpc=%#llx insn=%#010x rfl=%#x faddr=%#llx x13=%#llx win_base=%#llx sp=%#llx\n",
                    wcnt, (unsigned long long)d->guest_pc, d->guest_insn, d->rflags,
                    (unsigned long long)(uintptr_t)info->si_addr,
                    (unsigned long long)uc->uc_mcontext->__ss.__x[25],
                    cc ? (unsigned long long)cc->win_base : 0ull,
                    (unsigned long long)uc->uc_mcontext->__ss.__sp);
        }
    }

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

    /* Fall back to the 2-word cold stub: str x30, [x14, #240]; bl __aot_slow_mem.
       Zero x12 so hv_aot_slow_mem_c knows this came from an in-window SIGBUS (never refill+retry). */
    rt->stats.win_fallbacks++;
    uc->uc_mcontext->__ss.__x[12] = 0;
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

/* ---- Hypervisor-level executed-page capture (HV_AOT_CAPTURE=<dir>) ---- */

typedef struct {
    uint64_t pva;
    uint64_t hash64;
    uint64_t hits;
    uint64_t bin_off;
    uint32_t flags;
    uint32_t used;
} AotCapSlot;

static pthread_mutex_t g_cap_mu = PTHREAD_MUTEX_INITIALIZER;
static FILE *g_cap_bin;
static FILE *g_cap_mf;
static char g_cap_dir[512];
static char g_cap_bin_path[512];
static uint64_t g_cap_off;
static uint32_t g_cap_count;
static AotCapSlot *g_cap_ht;
static uint32_t g_cap_ht_cap;
static int g_cap_active;

int hv_aot_capture_open(const char *dir) {
    if (!dir || !*dir) return -1;
    pthread_mutex_lock(&g_cap_mu);
    if (g_cap_active) { pthread_mutex_unlock(&g_cap_mu); return 0; }
    char mf_path[512];
    snprintf(g_cap_dir, sizeof g_cap_dir, "%s", dir);
    snprintf(g_cap_bin_path, sizeof g_cap_bin_path, "%s/capture.bin", dir);
    snprintf(mf_path, sizeof mf_path, "%s/capture.manifest", dir);
    g_cap_bin = fopen(g_cap_bin_path, "wb");
    g_cap_mf = fopen(mf_path, "w");
    if (!g_cap_bin || !g_cap_mf) {
        if (g_cap_bin) fclose(g_cap_bin);
        if (g_cap_mf) fclose(g_cap_mf);
        g_cap_bin = g_cap_mf = NULL;
        pthread_mutex_unlock(&g_cap_mu);
        return -1;
    }
    g_cap_ht_cap = 65536u;
    g_cap_ht = calloc(g_cap_ht_cap, sizeof *g_cap_ht);
    g_cap_off = 0;
    g_cap_count = 0;
    __atomic_store_n(&g_cap_active, 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_cap_mu);
    fprintf(stderr, "hengevm: HV_AOT_CAPTURE active -> %s\n", dir);
    return 0;
}

static const char *cap_flags_str(uint32_t fl, char buf[64]) {
    if (!(fl & HV_BLOCK_EL1)) {
        snprintf(buf, 64, "el0%s%s",
                 (fl & HV_BLOCK_ENIA) ? "+enia" : "",
                 (fl & HV_BLOCK_FPOFF) ? "+fpoff" : "");
        return buf;
    }
    snprintf(buf, 64, "el1%s%s%s",
             (fl & HV_BLOCK_SPX) ? "+spx" : "",
             (fl & HV_BLOCK_PAN) ? "+pan" : "",
             (fl & HV_BLOCK_FPOFF) ? "+fpoff" : "");
    return buf;
}

void hv_aot_capture_record(HvMachine *m, uint64_t va, uint64_t pa, uint32_t flags) {
    if (!__atomic_load_n(&g_cap_active, __ATOMIC_ACQUIRE)) return;
    if (!m || (flags & HV_BLOCK_NOGROUP)) return;
    uint64_t pva = va & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
    uint32_t cfl = flags & (HV_BLOCK_EL1 | HV_BLOCK_SPX | HV_BLOCK_PAN | HV_BLOCK_FPOFF);
    HvRam *ram = hv_ram_lookup(m, pa);
    if (!ram) return;
    uint64_t pg = (pa - ram->pa) >> HV_AOT_PAGE_SHIFT;
    if (pg >= ram->npages) return;
    /* Skip pages actively written (JSC JIT / SMC), except immutable EL1 kernel and
       [6-14 GB) dyld shared-cache pages whose physical RAM pages may be recycled by XNU. */
    int is_ro_region = ((cfl & HV_BLOCK_EL1) != 0) || (pva >= 0x180000000ull && pva < 0x380000000ull);
    if (!is_ro_region && __atomic_load_n(&ram->write_seq[pg], __ATOMIC_RELAXED) > 0) return;

    const uint8_t *raw = ram->host + (pg << HV_AOT_PAGE_SHIFT);
    uint64_t h = hv_aot_hash_page(raw, HV_AOT_PAGE_SIZE);

    /* Fast lock-free pre-check under mutex (capture is only called on cold block lookup!). */
    pthread_mutex_lock(&g_cap_mu);
    if (!g_cap_active || !g_cap_ht) { pthread_mutex_unlock(&g_cap_mu); return; }
    if ((g_cap_count + 1u) * 2u >= g_cap_ht_cap) {
        uint32_t ncap = g_cap_ht_cap * 2u;
        AotCapSlot *nh = calloc(ncap, sizeof *nh);
        if (nh) {
            uint32_t nm = ncap - 1u;
            for (uint32_t i = 0; i < g_cap_ht_cap; i++) {
                if (!g_cap_ht[i].used) continue;
                uint32_t s = (uint32_t)((g_cap_ht[i].pva >> 14) ^ g_cap_ht[i].hash64 ^ (g_cap_ht[i].flags * 2654435761u)) & nm;
                while (nh[s].used) s = (s + 1u) & nm;
                nh[s] = g_cap_ht[i];
            }
            free(g_cap_ht);
            g_cap_ht = nh;
            g_cap_ht_cap = ncap;
        }
    }
    uint32_t mask = g_cap_ht_cap - 1u;
    uint32_t s = (uint32_t)((pva >> 14) ^ h ^ (cfl * 2654435761u)) & mask;
    while (g_cap_ht[s].used) {
        if (g_cap_ht[s].pva == pva && g_cap_ht[s].flags == cfl && g_cap_ht[s].hash64 == h) {
            g_cap_ht[s].hits++;
            pthread_mutex_unlock(&g_cap_mu);
            return;
        }
        s = (s + 1u) & mask;
    }
    g_cap_ht[s] = (AotCapSlot){ .pva = pva, .hash64 = h, .hits = 1u, .bin_off = g_cap_off, .flags = cfl, .used = 1u };
    g_cap_count++;
    fwrite(raw, HV_AOT_PAGE_SIZE, 1, g_cap_bin);
    char flbuf[64];
    fprintf(g_cap_mf, "0x%llx %s %s 0x%llx 0x4000\n",
            (unsigned long long)pva, cap_flags_str(cfl, flbuf), g_cap_bin_path, (unsigned long long)g_cap_off);
    g_cap_off += HV_AOT_PAGE_SIZE;
    if ((g_cap_count & 31u) == 0) { fflush(g_cap_bin); fflush(g_cap_mf); }
    pthread_mutex_unlock(&g_cap_mu);
}

void hv_aot_capture_close(void) {
    pthread_mutex_lock(&g_cap_mu);
    if (!g_cap_active) { pthread_mutex_unlock(&g_cap_mu); return; }
    __atomic_store_n(&g_cap_active, 0, __ATOMIC_RELEASE);
    if (g_cap_bin) { fflush(g_cap_bin); fclose(g_cap_bin); g_cap_bin = NULL; }
    if (g_cap_mf) { fflush(g_cap_mf); fclose(g_cap_mf); g_cap_mf = NULL; }
    if (g_cap_ht && g_cap_dir[0]) {
        char hp[512];
        snprintf(hp, sizeof hp, "%s/capture.hits", g_cap_dir);
        FILE *hf = fopen(hp, "w");
        if (hf) {
            char flbuf[64];
            for (uint32_t i = 0; i < g_cap_ht_cap; i++) {
                if (!g_cap_ht[i].used) continue;
                fprintf(hf, "%llu 0x%llx %s %s 0x%llx 0x4000\n",
                        (unsigned long long)g_cap_ht[i].hits,
                        (unsigned long long)g_cap_ht[i].pva,
                        cap_flags_str(g_cap_ht[i].flags, flbuf),
                        g_cap_bin_path,
                        (unsigned long long)g_cap_ht[i].bin_off);
            }
            fclose(hf);
        }
    }
    free(g_cap_ht);
    g_cap_ht = NULL;
    g_cap_ht_cap = 0;
    fprintf(stderr, "hengevm: HV_AOT_CAPTURE closed (%u unique pages captured, %u.%u MB)\n",
            g_cap_count, g_cap_count / 64u, ((g_cap_count & 63u) * 10u) / 64u);
    pthread_mutex_unlock(&g_cap_mu);
}
