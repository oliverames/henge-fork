#ifndef HENGEVM_AOT_H
#define HENGEVM_AOT_H

#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "cpu.h"
#include "machine.h"
#include "mmu.h"

/* Immutable, zero-patching, macOS-version-agnostic AOT module ABI.
   AOT code lives in __TEXT,__text (PROT_READ | PROT_EXEC only, zero text relocations,
   zero runtime code patching). Metadata tables live in __DATA_CONST,__const.
   Only one small per-module HvAotImports struct lives in __DATA,__data and is bound
   once at load time by hv_aot_register_module(). */

#define HV_AOT_MAGIC       0x544f415648474e48ull /* "HNGVHAOT" */
#define HV_AOT_VERSION     1u
#define HV_AOT_PAGE_SHIFT  14u
#define HV_AOT_PAGE_SIZE   (1u << HV_AOT_PAGE_SHIFT) /* 16 KB */
#define HV_AOT_PAGE_INSNS  (HV_AOT_PAGE_SIZE / 4u)    /* 4096 */
#define HV_AOT_NO_ENTRY    0xffffffffu
#define HV_AOT_MAX_MODULES 64u

/* Memory lowering modes emitted by tools/henge_aot. */
enum HvAotMemMode {
    HV_AOT_MEM_SWTLB = 0, /* Inline software-TLB fast path + 2-word shared cold stub */
    HV_AOT_MEM_WIN1  = 1, /* Swing 1 direct hardware-window 1-2 word hot path + 2-word cold stub */
};
#define HV_AOT_MOD_PIC 0x100u /* bit in HvAotModule.mem_mode: ASLR-independent PIC module keyed by (hash64, flags) */

/* Extra flags carried in HvAotSlowMemDesc.rflags above bit 15. */
#define HV_AOT_SLOW_REFILL_MASK 0x07ffu /* bits 10..0: passed to hv_tlb_refill */
#define HV_AOT_SLOW_CAN_REFILL  (1u << 16)
#define HV_AOT_SLOW_RELOAD_WIN  (1u << 17) /* reload x13 = cpu->win_base on rejoin */
#define HV_AOT_SLOW_RELOAD_KWIN (1u << 18) /* reload x13 = cpu->kwin_base on rejoin */
#define HV_AOT_SLOW_EXIT_AFTER     (1u << 19) /* non-adjacent proved consumer exists: exit at pc+4 */
#define HV_AOT_SLOW_WIN_CHECK      (1u << 20) /* win1 access */
#define HV_AOT_SLOW_PROVED         (1u << 21) /* range check elided via earlier proof */
#define HV_AOT_SLOW_HAS_ADJ_PROVED (1u << 22) /* immediately followed by proved mem access(es) */

/* Extra flags in HvAotHelperDesc.flags. */
#define HV_AOT_HLP_EXIT_AFTER   (1u << 0)  /* always exit with pc = guest_pc + 4 after helper returns 0 */
#define HV_AOT_HLP_RELOAD_WIN   (1u << 1)
#define HV_AOT_HLP_RELOAD_KWIN  (1u << 2)
#define HV_AOT_OP_HLE           0x100u     /* Swing 3: verified leaf bulk-memory HLE (d->flags = HvHleKind) */

/* Resume target bit flags returned by internal C thunks to assembly trampolines. */
#define HV_AOT_RES_RELOAD_WIN   1ull
#define HV_AOT_RES_RELOAD_KWIN  2ull

/* Per-module writable import table in __DATA,__data (bound once at register time).
   Fixed field offsets are read by __TEXT trampoline islands via ADRP + ADD + LDR. */
typedef struct HvAotImports {
    void *helper_entry;    /* 0x00: hv_helper_entry */
    void *exit_routine;    /* 0x08: hv_exit */
    void *tlb_refill;      /* 0x10: hv_tlb_refill */
    void *aot_dispatch;    /* 0x18: hv_aot_dispatch_thunk */
    void *slow_mem;        /* 0x20: hv_aot_slow_mem_thunk */
    void *helper_thunk;    /* 0x28: hv_aot_helper_thunk */
    void *exit_thunk;      /* 0x30: hv_exit_thunk */
    void *ret_miss_thunk;  /* 0x38: hv_aot_dispatch_thunk */
    void *ijc_miss_thunk;  /* 0x40: hv_aot_dispatch_thunk */
    void *aot_ctx;         /* 0x48: HvAotRuntime * */
    const void *module;    /* 0x50: const HvAotModule * */
    uint64_t reserved;     /* 0x58 */
} HvAotImports;

_Static_assert(offsetof(HvAotImports, helper_entry)   == 0x00, "HvAotImports ABI");
_Static_assert(offsetof(HvAotImports, exit_routine)   == 0x08, "HvAotImports ABI");
_Static_assert(offsetof(HvAotImports, tlb_refill)     == 0x10, "HvAotImports ABI");
_Static_assert(offsetof(HvAotImports, aot_dispatch)   == 0x18, "HvAotImports ABI");
_Static_assert(offsetof(HvAotImports, slow_mem)       == 0x20, "HvAotImports ABI");
_Static_assert(offsetof(HvAotImports, helper_thunk)   == 0x28, "HvAotImports ABI");
_Static_assert(offsetof(HvAotImports, exit_thunk)     == 0x30, "HvAotImports ABI");
_Static_assert(offsetof(HvAotImports, ret_miss_thunk) == 0x38, "HvAotImports ABI");
_Static_assert(offsetof(HvAotImports, ijc_miss_thunk) == 0x40, "HvAotImports ABI");
_Static_assert(offsetof(HvAotImports, aot_ctx)        == 0x48, "HvAotImports ABI");
_Static_assert(offsetof(HvAotImports, module)         == 0x50, "HvAotImports ABI");

/* Per-16-KB-page descriptor in __DATA_CONST,__const. */
typedef struct HvAotPageDesc {
    uint64_t guest_va;       /* 16 KB-aligned guest virtual address */
    uint64_t content_hash64; /* 64-bit hash of the full 16 KB guest page bytes */
    uint32_t flags;          /* HV_BLOCK_* flags */
    uint32_t ninsns;         /* guest instructions translated in this page (1..4096) */
    uint32_t entry_off_base; /* byte offset from module->text_base to page hot code */
    uint32_t map_off;        /* starting index into module->pc_map[] */
    uint32_t hot_words;      /* emitted hot 32-bit instruction words */
    uint32_t cold_words;     /* emitted cold 32-bit instruction words */
} HvAotPageDesc;

/* Out-of-band cold slow-memory descriptor in __DATA_CONST,__const.
   Sorted monotonically ascending by BOTH stub_ret_off AND fault_off (when present). */
typedef struct HvAotSlowMemDesc {
    uint32_t stub_ret_off;   /* byte offset from text_base to (bl __aot_slow_mem) + 4 */
    uint32_t hot_retry_off;  /* byte offset from text_base to hot retry point */
    uint32_t hot_join_off;   /* byte offset from text_base to hot join point */
    uint32_t fault_off;      /* byte offset from text_base to hot memory instruction (win1 SIGBUS) */
    uint64_t guest_pc;       /* guest virtual address of the instruction */
    uint32_t guest_insn;     /* raw 32-bit guest instruction encoding */
    uint32_t rflags;         /* HV_AOT_SLOW_* + hv_tlb_refill flags */
} HvAotSlowMemDesc;

/* Out-of-band helper call descriptor in __DATA_CONST,__const.
   Sorted monotonically ascending by stub_ret_off. */
typedef struct HvAotHelperDesc {
    uint32_t stub_ret_off;   /* byte offset from text_base to (bl __aot_helper) + 4 */
    uint32_t hot_join_off;   /* byte offset from text_base to resume point after helper */
    uint64_t guest_pc;       /* guest virtual address */
    uint32_t guest_insn;     /* raw 32-bit guest instruction */
    uint32_t op;             /* HV_OP_* */
    uint32_t flags;          /* HV_AOT_HLP_* */
    uint32_t pad;
} HvAotHelperDesc;

/* Root exported descriptor symbol ("hv_aot_module") in __DATA_CONST,__const. */
typedef struct HvAotModule {
    uint64_t magic;          /* HV_AOT_MAGIC */
    uint32_t version;        /* HV_AOT_VERSION */
    uint32_t mem_mode;       /* enum HvAotMemMode */
    uint32_t win_bits;       /* win1 EL0 window bit width (0..40) */
    uint32_t kwin_shift;     /* win1 EL1 window bit width (0..36) */
    const void *text_base;   /* start of immutable __TEXT,__text */
    uint64_t text_size;      /* total bytes in __TEXT,__text */
    const HvAotPageDesc *pages;
    uint32_t npages;
    uint32_t total_insns;
    const uint32_t *pc_map;  /* flat array of relative byte offsets (or HV_AOT_NO_ENTRY) */
    uint32_t pc_map_len;
    uint32_t total_hot_words;
    const HvAotSlowMemDesc *slow_mem_descs;
    uint32_t nslow_mem_descs;
    uint32_t total_cold_words;
    const HvAotHelperDesc *helper_descs;
    uint32_t nhelper_descs;
    uint32_t pad0;
    HvAotImports *imports;   /* writable __DATA,__data import table */
} HvAotModule;

/* Per-HvRam cached 16 KB page content hash verification state. */
typedef struct HvAotPageVerify {
    uint32_t valid;          /* 1 once hash64 has been computed for (page_gen, write_seq) */
    uint32_t page_gen;       /* ram->page_gen[pg] snapshot */
    uint32_t write_seq;      /* ram->write_seq[pg] snapshot */
    uint32_t pad;
    uint64_t hash64;         /* computed 64-bit hash of the 16 KB guest RAM page */
} HvAotPageVerify;

/* Pack a 16-bit signed page slide ([-512 MB, +512 MB)) into bits [63:48] of an IJC code pointer
   so ASLR --pic targets hit the inline 2-way IJC data table with zero C dispatch calls. */
/* Pack a 20-bit signed 16 KB page slide (±8 GB) into bits [63:44] of a 44-bit host code pointer. */
static inline int hv_aot_pack_ijc_code(void *entry, uint64_t slide, int is_pic, uint32_t **out_code) {
    uintptr_t p = (uintptr_t)entry;
    if ((p >> 44) != 0) return 0;
    if (!is_pic) {
        *out_code = (uint32_t *)entry;
        return 1;
    }
    if ((slide & (HV_AOT_PAGE_SIZE - 1u)) != 0) return 0;
    int64_t sp = (int64_t)slide >> HV_AOT_PAGE_SHIFT;
    if (sp < -524288 || sp > 524287) return 0;
    uint64_t packed = (((uint64_t)sp & 0xfffffull) << 44) | (uint64_t)p;
    *out_code = (uint32_t *)(uintptr_t)packed;
    return 1;
}

static inline void *hv_aot_unpack_ijc_code(HvCpu *cpu, void *raw) {
    uint64_t v = (uint64_t)(uintptr_t)raw;
    if (cpu) cpu->aot_slide = (uint64_t)(((int64_t)v >> 44) << HV_AOT_PAGE_SHIFT);
    return (void *)(uintptr_t)(v & 0x00000fffffffffffull);
}

/* Open-addressed O(1) lookup bucket for (page_va, flags) -> (mod_idx, page_idx). */
typedef struct HvAotHashSlot {
    uint64_t page_va;
    uint32_t flags;
    uint32_t mod_idx;        /* 1-based into runtime->modules[], 0 = empty */
    uint32_t page_idx;
    uint32_t pad;
} HvAotHashSlot;

/* Lightweight Swing 1 direct hardware-window backing for AOT (optional).
   When attached, hv_aot_window_signal() can demand-map 16 KB guest RAM pages via vm_remap
   or redirect faults to the 2-word cold stub cleanly. */
typedef struct HvAotWindow {
    uint8_t *base;           /* host reservation [base - WGUARD, base + size + WGUARD) */
    uint64_t va_lo;          /* guest VA mapped to base */
    uint64_t size;           /* window size in bytes */
    uint64_t guard;          /* guard size on each side (32 KB) */
    int enabled;
} HvAotWindow;

typedef struct HvAotStats {
    uint64_t lookups;
    uint64_t hits;
    uint64_t misses;
    uint64_t hash_checks;
    uint64_t hash_cache_hits;
    uint64_t hash_mismatches;
    uint64_t dispatch_calls;
    uint64_t dispatch_hits;
    uint64_t dispatch_el1;
    uint64_t dispatch_pic;
    uint64_t dispatch_sc;
    uint64_t dispatch_fill_fail;
    uint64_t slow_mem_calls;
    uint64_t slow_mem_refills;
    uint64_t slow_mem_emulates;
    uint64_t helper_calls;
    uint64_t win_faults;
    uint64_t win_maps;
    uint64_t win_fallbacks;
} HvAotStats;

typedef struct HvAotPicSlot {
    uint64_t content_hash64;
    uint32_t flags;
    uint32_t mod_idx;        /* 1-based into runtime->modules[], 0 = empty */
    uint32_t page_idx;
    uint32_t pad;
} HvAotPicSlot;

typedef struct HvAotRuntime {
    const HvAotModule *modules[HV_AOT_MAX_MODULES];
    void *dl_handles[HV_AOT_MAX_MODULES];
    uint32_t nmodules;

    HvAotHashSlot *ht;
    uint32_t ht_cap;         /* power of 2 */
    uint32_t ht_count;

    HvAotPicSlot *pic_ht;    /* content-hash-indexed lookup for --pic ASLR-independent modules */
    uint32_t pic_ht_cap;
    uint32_t pic_ht_count;

    /* Per-HvRam page verification caches (indexed by ram - m->ram). */
    HvAotPageVerify *ram_cache[HV_MAX_RAM];
    size_t ram_cache_npages[HV_MAX_RAM];

    HvAotWindow win;
    HvAotStats stats;
} HvAotRuntime;

/* Fast deterministic 64-bit page content hash (XXH64-grade 4-lane unrolled mixer).
   Shared inline so offline compiler and runtime verifier compute identical hashes. */
static inline uint64_t hv_aot_rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static inline uint64_t hv_aot_hash_page(const void *data, size_t len) {
    const uint64_t P1 = 0x9e3779b185ebca87ull;
    const uint64_t P2 = 0xc2b2ae3d27d4eb4full;
    const uint64_t P3 = 0x165667b19e3779f9ull;
    const uint64_t P4 = 0x85ebca77c2b2ae63ull;
    const uint64_t P5 = 0x27d4eb2f165667c5ull;
    const uint8_t *p = (const uint8_t *)data;
    const uint8_t *end = p + len;
    uint64_t h;
    if (len >= 32) {
        uint64_t v1 = P1 + P2;
        uint64_t v2 = P2;
        uint64_t v3 = 0;
        uint64_t v4 = 0 - P1;
        while (p + 32 <= end) {
            uint64_t k1, k2, k3, k4;
            memcpy(&k1, p, 8);
            memcpy(&k2, p + 8, 8);
            memcpy(&k3, p + 16, 8);
            memcpy(&k4, p + 24, 8);
            v1 = hv_aot_rotl64(v1 + k1 * P2, 31) * P1;
            v2 = hv_aot_rotl64(v2 + k2 * P2, 31) * P1;
            v3 = hv_aot_rotl64(v3 + k3 * P2, 31) * P1;
            v4 = hv_aot_rotl64(v4 + k4 * P2, 31) * P1;
            p += 32;
        }
        h = hv_aot_rotl64(v1, 1) + hv_aot_rotl64(v2, 7) +
            hv_aot_rotl64(v3, 12) + hv_aot_rotl64(v4, 18);
        v1 = hv_aot_rotl64(v1 * P2, 31) * P1; h = (h ^ v1) * P1 + P4;
        v2 = hv_aot_rotl64(v2 * P2, 31) * P1; h = (h ^ v2) * P1 + P4;
        v3 = hv_aot_rotl64(v3 * P2, 31) * P1; h = (h ^ v3) * P1 + P4;
        v4 = hv_aot_rotl64(v4 * P2, 31) * P1; h = (h ^ v4) * P1 + P4;
    } else {
        h = P5;
    }
    h += (uint64_t)len;
    while (p + 8 <= end) {
        uint64_t k;
        memcpy(&k, p, 8);
        k = hv_aot_rotl64(k * P2, 31) * P1;
        h = hv_aot_rotl64(h ^ k, 27) * P1 + P4;
        p += 8;
    }
    while (p < end) {
        h = hv_aot_rotl64(h ^ ((uint64_t)(*p++) * P5), 11) * P1;
    }
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h ? h : 1ull;
}

/* Lifecycle */
void hv_aot_init(HvAotRuntime *rt);
void hv_aot_free(HvAotRuntime *rt);

/* Initialize an HvMachine with ZERO JIT region allocated (no MAP_JIT, no RWX). */
int hv_aot_machine_init_no_jit(HvMachine *m);
void hv_aot_machine_free_no_jit(HvMachine *m);

/* Load a signed AOT .dylib/.framework via dlopen() and register its hv_aot_module. */
int hv_aot_load_dylib(HvAotRuntime *rt, const char *path);

/* Register an already-loaded/linked HvAotModule and bind its writable HvAotImports once. */
int hv_aot_register_module(HvAotRuntime *rt, const HvAotModule *mod);

/* O(1) presence check for (page_va, flags) in the AOT page table (no RAM hash check). */
int hv_aot_has_page(const HvAotRuntime *rt, uint64_t va, uint32_t flags);

/* O(1) lookup of guest (va, pa, flags). Verifies the 16 KB guest RAM page's 64-bit
   content hash ONCE per (ram_page, page_gen, write_seq). Returns host entry address,
   or NULL on miss / hash mismatch / non-clean mid-block offset. */
void *hv_aot_lookup(HvAotRuntime *rt, HvMachine *m, uint64_t va, uint64_t pa, uint32_t flags);

/* Same as hv_aot_lookup, also protecting the verified page in guest TLBs so future writes trap. */
void *hv_aot_lookup_for_cpu(HvAotRuntime *rt, HvCpu *cpu, uint64_t va, uint64_t pa, uint32_t flags);
void *hv_aot_lookup_for_cpu_ex(HvAotRuntime *rt, HvCpu *cpu, uint64_t va, uint64_t pa, uint32_t flags, int *out_is_pic);

/* Zero-NEON fast AOT lookup for JIT->AOT IJC/RET/PIC miss thunks in Boost mode.
   Returns packed-slide code pointer (bits [63:48] = slide>>14 for --pic) or NULL. */
HV_PRESERVE_MOST void *hv_aot_ijc_resolve_fast(HvCpu *cpu, uint64_t va, uint32_t flags);

/* Force re-verification of a guest RAM page on next lookup (e.g., after external RAM edit). */
void hv_aot_invalidate_page(HvAotRuntime *rt, HvMachine *m, uint64_t pa);

/* Enter verified AOT code reusing host/enter.S (hv_enter) with ZERO JIT region allocated. */
void hv_aot_enter(HvCpu *cpu, void *aot_entry);

/* Run guest CPU using ONLY registered AOT modules (zero JIT). Returns HV_EXIT_HALT when
   stop_pc is reached, HV_EXIT_UNSUPPORTED when no valid AOT entry matches (caller falls
   back to interpreter), or another HV_EXIT_* reason. */
int hv_aot_run(HvAotRuntime *rt, HvCpu *cpu);

/* Optional Swing 1 hardware-window support for --mem=win1 AOT modules. */
int hv_aot_window_open(HvAotRuntime *rt, uint64_t va_lo, uint64_t size);
void hv_aot_window_close(HvAotRuntime *rt);
void hv_aot_window_attach_cpu(HvAotRuntime *rt, HvCpu *cpu);
int hv_aot_window_map_ram(HvAotRuntime *rt, uint64_t guest_va, const void *host_src, uint64_t len, int rw);
int hv_aot_window_signal(HvAotRuntime *rt, HvMachine *m, siginfo_t *info, void *ctx);
/* Async-signal-safe lookup: if host PC is a registered AOT win1 faulting instruction,
   writes its 2-word cold stub address into *out_stub and returns 1. */
int hv_aot_fault_fallback(const HvAotRuntime *rt, uint64_t host_pc, uint64_t *out_stub);

/* Install a process-wide SIGBUS/SIGSEGV handler forwarding AOT window faults to hv_aot_window_signal. */
int hv_aot_install_signal_handler(HvAotRuntime *rt, HvMachine *m);
void hv_aot_uninstall_signal_handler(void);

/* Hypervisor-level page capture (HV_AOT_CAPTURE=<dir>): captures every executed 16 KB
   guest page (va, flags, exact RAM bytes) deduplicated by (va, flags, content_hash64). */
int hv_aot_capture_open(const char *dir);
void hv_aot_capture_record(HvMachine *m, uint64_t va, uint64_t pa, uint32_t flags);
void hv_aot_capture_close(void);

#endif
