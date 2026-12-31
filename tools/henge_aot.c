/* Offline macOS-version-agnostic, zero-patching ARM64 AOT compiler for Henge.
   Translates arbitrary 16 KB guest code pages once, in guest order, into immutable
   PROT_READ | PROT_EXEC Mach-O ARM64 code + __DATA_CONST metadata + one per-module
   writable __DATA HvAotImports table. Supports --mem=swtlb and --mem=win1. */

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "aot.h"
#include "classify.h"
#include "cpu.h"
#include "hle.h"
#include "memop.h"
#include "operands.h"
#include "sysreg.h"
#include "translate.h"

/* ---- ARM64 instruction encodings (matching core/translate.c ABI) ---- */

#define HV_HOST_CPU 14u
#define HV_SCR0     12u
#define HV_SCR1     25u
#define HV_SCR2     15u

#define NOP_INSN                 0xd503201fu
#define B_OP                     0x14000000u
#define BL_OP                    0x94000000u
#define BR_X(n)                  (0xd61f0000u | ((uint32_t)(n) << 5))
#define RET_X(n)                 (0xd65f0000u | ((uint32_t)(n) << 5))
#define STR_X(t, n, off)         (0xf9000000u | (((uint32_t)(off) / 8u) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(t))
#define LDR_X(t, n, off)         (0xf9400000u | (((uint32_t)(off) / 8u) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(t))
#define LDR_W(t, n, off)         (0xb9400000u | (((uint32_t)(off) / 4u) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(t))
#define STP_X(t1, t2, n, off)    (0xa9000000u | ((((uint32_t)(off) / 8u) & 0x7fu) << 15) | ((uint32_t)(t2) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(t1))
#define STP_X_S(t1, t2, n, off)  (0xa9000000u | (((uint32_t)((int32_t)(off) / 8) & 0x7fu) << 15) | ((uint32_t)(t2) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(t1))
#define LDP_X(t1, t2, n, off)    (0xa9400000u | ((((uint32_t)(off) / 8u) & 0x7fu) << 15) | ((uint32_t)(t2) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(t1))
#define LDP_X_S(t1, t2, n, off)  (0xa9400000u | (((uint32_t)((int32_t)(off) / 8) & 0x7fu) << 15) | ((uint32_t)(t2) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(t1))
#define MOV_X(d, m)              (0xaa0003e0u | ((uint32_t)(m) << 16) | (uint32_t)(d))
#define ADD_SP_TO(d)             (0x910003e0u | (uint32_t)(d))
#define ADD_LSL(d, n, m, sh)     (0x8b000000u | ((uint32_t)(m) << 16) | ((uint32_t)(sh) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(d))
#define SUB_LSL(d, n, m, sh)     (0xcb000000u | ((uint32_t)(m) << 16) | ((uint32_t)(sh) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(d))
#define SUB_X(d, n, m)           (0xcb000000u | ((uint32_t)(m) << 16) | ((uint32_t)(n) << 5) | (uint32_t)(d))
#define ADD_EXT(d, n, m, o, sh)  (0x8b200000u | ((uint32_t)(m) << 16) | ((uint32_t)(o) << 13) | ((uint32_t)(sh) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(d))
#define EOR_X(d, n, m)           (0xca000000u | ((uint32_t)(m) << 16) | ((uint32_t)(n) << 5) | (uint32_t)(d))
#define EOR_LSR(d, n, m, sh)     (0xca400000u | ((uint32_t)(m) << 16) | ((uint32_t)(sh) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(d))
#define SBFM_X(d, n, r, s)       (0x93400000u | ((uint32_t)(r) << 16) | ((uint32_t)(s) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(d))
#define UBFM_X(d, n, r, s)       (0xd3400000u | ((uint32_t)(r) << 16) | ((uint32_t)(s) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(d))
#define BFM_X(d, n, r, s)        (0xb3400000u | ((uint32_t)(r) << 16) | ((uint32_t)(s) << 10) | ((uint32_t)(n) << 5) | (uint32_t)(d))
#define CBZ_X(t)                 (0xb4000000u | (uint32_t)(t))
#define CBNZ_X(t)                (0xb5000000u | (uint32_t)(t))
#define CBNZ_W(t)                (0x35000000u | (uint32_t)(t))
#define TBZ_X(t, b)              (0x36000000u | (((uint32_t)(b) >> 5) << 31) | (((uint32_t)(b) & 31u) << 19) | (uint32_t)(t))
#define TBNZ_X(t, b)             (0x37000000u | (((uint32_t)(b) >> 5) << 31) | (((uint32_t)(b) & 31u) << 19) | (uint32_t)(t))
#define ORR_X_IMM1(d, n)         (0xb2400000u | ((uint32_t)(n) << 5) | (uint32_t)(d))

/* Trampoline island layout (20 words = 80 bytes). */
#define ISLAND_OFF_SLOW_MEM 0u
#define ISLAND_OFF_HELPER   5u
#define ISLAND_OFF_DISPATCH 10u
#define ISLAND_OFF_EXIT     14u
#define ISLAND_WORDS        20u
#define LLINT_STUB_WORDS    21u

static inline int64_t sext(uint64_t v, int bits) {
    return (int64_t)(v << (64 - bits)) >> (64 - bits);
}

static inline int is_free_reg(int r) {
    return r == (int)HV_SCR0 || r == (int)HV_SCR1 || r == (int)HV_SCR2;
}

static inline int is_stolen(int r) {
    return r == 18 || r == (int)HV_HOST_CPU || is_free_reg(r);
}

static inline uint32_t slot_of(int r) {
    return r == 31 ? HV_CPU_SP : HV_CPU_X(r);
}

static const uint8_t scr_candidates[] = {
    HV_SCR0, HV_SCR1, HV_SCR2, 9, 10, 11, 13, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    16, 17, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30
};

static int pick_reg(uint32_t *used) {
    for (size_t i = 0; i < sizeof scr_candidates; i++) {
        int r = scr_candidates[i];
        if (!(*used & (1u << r))) {
            *used |= 1u << r;
            return r;
        }
    }
    return -1;
}

/* ---- Dynamic buffers ---- */

typedef struct WordBuf {
    uint32_t *data;
    uint32_t len, cap;
} WordBuf;

static void wb_push(WordBuf *b, uint32_t w) {
    if (b->len == b->cap) {
        uint32_t nc = b->cap ? b->cap * 2u : 256u;
        uint32_t *nd = realloc(b->data, (size_t)nc * sizeof *nd);
        if (!nd) { perror("realloc"); exit(1); }
        b->data = nd;
        b->cap = nc;
    }
    b->data[b->len++] = w;
}

/* ---- Symbolic fixups & descriptors ---- */

enum FixKind {
    FIX_GUEST_TARGET = 0, /* branch to (target_page, target_insn) */
    FIX_LOCAL_HOT    = 1, /* branch to hot word offset in same page */
    FIX_LOCAL_COLD   = 2, /* branch to cold word offset in same page */
    FIX_ISLAND       = 3, /* B/BL to nearest trampoline island + island_sub */
    FIX_LLINT_STUB   = 4, /* B to shared JSC LLInt direct jump-table stub */
};

typedef struct Fixup {
    uint32_t src_word;    /* word index in page's hot or cold buf */
    uint8_t src_cold;     /* 0 = hot, 1 = cold */
    uint8_t kind;         /* enum FixKind */
    uint16_t island_sub;  /* ISLAND_OFF_* for FIX_ISLAND */
    uint32_t target_page; /* page index for FIX_GUEST_TARGET */
    uint32_t target_idx;  /* insn index or local word index */
} Fixup;

typedef struct SlowMemRec {
    uint32_t cold_ret_word;  /* cold word index right after `bl __aot_slow_mem` */
    uint32_t hot_retry_word; /* hot word index to retry */
    uint32_t hot_join_word;  /* hot word index to rejoin */
    uint32_t fault_hot_word; /* hot word index of actual mem insn (win1 SIGBUS) */
    uint64_t guest_pc;
    uint32_t guest_insn;
    uint32_t rflags;
} SlowMemRec;

typedef struct HelperRec {
    uint32_t cold_ret_word;
    uint32_t hot_join_word;
    uint64_t guest_pc;
    uint32_t guest_insn;
    uint32_t op;
    uint32_t flags;
} HelperRec;

typedef struct AotPage {
    uint64_t guest_va;       /* 16 KB-aligned */
    uint64_t content_hash64;
    uint32_t flags;          /* HV_BLOCK_* */
    uint32_t ninsns;         /* 1..4096 */
    uint32_t guest[HV_AOT_PAGE_INSNS];
    uint8_t is_target[HV_AOT_PAGE_INSNS];
    uint32_t hot_off[HV_AOT_PAGE_INSNS]; /* word offset in hot[] */
    uint8_t insn_clean[HV_AOT_PAGE_INSNS];

    WordBuf hot, cold;
    Fixup *fix;
    uint32_t nfix, cap_fix;
    SlowMemRec *sm;
    uint32_t nsm, cap_sm;
    HelperRec *hlp;
    uint32_t nhlp, cap_hlp;

    /* Final layout offsets in global text (words from text_base). */
    uint32_t global_hot_word;
    uint32_t global_cold_word;
    uint32_t island_idx;
    uint32_t ijc_stub_at;
    uint32_t ijc_stub_nocheck_at;
    uint8_t has_ijc_stub;
    uint8_t is_multi_hash;
} AotPage;

typedef struct PageHashSlot {
    uint64_t page_va;
    uint32_t flags;
    uint32_t page_idx; /* 1-based, 0 = empty */
    uint8_t multi_hash;
} PageHashSlot;

typedef struct Compiler {
    AotPage *pages;
    uint32_t npages, cap_pages;

    PageHashSlot *pht;
    uint32_t pht_cap;

    int mem_mode;     /* HV_AOT_MEM_SWTLB or HV_AOT_MEM_WIN1 */
    uint32_t win_bits;
    uint32_t win2_shift; /* 0 = off, 30..36 = cold win2 hardware window shift */
    uint32_t kwin_shift;
    int el0_has_multi_hash;
    int no_el0_cross_page;
    int win1_safe_stores; /* --win1-safe-stores: route EL0 non-stack stores to SW-TLB (avoids code_pages/COW SIGBUS) */
    int force_enia;       /* --force-enia: tag non-EL1 pages with HV_BLOCK_ENIA (arm64e-only safe cross-page) */
    int pic_mode;     /* --pic: ASLR-independent code keyed by (content_hash64, flags) */
    int64_t va_shift; /* --va-shift: signed byte shift applied to every manifest/input guest VA */
    uint64_t llint_lo, llint_hi; /* --llint-range: JSC LLInt direct BR x17 jump table [lo, hi) */
    uint32_t llint_shift;        /* power-of-two byte span >= (llint_hi - llint_lo) */
    uint32_t llint_stub_word;    /* global word offset of L_aot_llint_stub */
    uint32_t llint_br_hooks;     /* count of BR x17 sites lowered to 1-word direct jump table */
    int has_llint_table;         /* 1 when at least 1 unique EL0 page lies in [llint_lo, llint_hi) */
    uint64_t *multi_vas;
    uint32_t nmulti_vas, cap_multi_vas;
    uint32_t hle_hooks;
    struct {
        uint64_t va_hint; /* 0 = scan all insns, else check only at va_hint */
        uint64_t hash64;
        uint32_t sig_bytes;
        HvHleKind kind;
    } hle_rules[32];
    uint32_t nhle_rules;

    /* Per-page active emission state (valid during Pass 2). */
    AotPage *cur;
    int in_cold;
    uint32_t cur_i;
    uint64_t cur_pc;

    /* Swing 1 win1 intra-BB register tracking. */
    int pin_win;              /* 0 = none, 1 = win_base in x13, 2 = kwin_base in x13 */
    uint32_t win_ok_mask;     /* bit r: rn proven within [win_ok_lo[r], win_ok_hi[r]] */
    int16_t win_ok_lo[32];
    int16_t win_ok_hi[32];
    int32_t win_ok_sm[32];    /* slow_mem index of proving instruction for reg r, or -1 */
    int32_t last_pin_sm;      /* last slow_mem idx that needs RELOAD_WIN if pin stays live */
} Compiler;

static uint32_t page_key_hash(uint64_t page_va, uint32_t flags) {
    uint64_t h = (page_va >> HV_AOT_PAGE_SHIFT) * 0x9e3779b97f4a7c15ull ^ ((uint64_t)flags * 0xc2b2ae3d27d4eb4full);
    return (uint32_t)(h ^ (h >> 32));
}

static int is_external_multi_va(const Compiler *c, uint64_t pva) {
    if (!c->nmulti_vas) return 0;
    uint32_t lo = 0, hi = c->nmulti_vas;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (c->multi_vas[mid] < pva) lo = mid + 1u;
        else hi = mid;
    }
    return lo < c->nmulti_vas && c->multi_vas[lo] == pva;
}

static void build_page_index(Compiler *c) {
    uint32_t cap = 64u;
    while (cap < c->npages * 2u) cap <<= 1;
    c->pht = calloc(cap, sizeof *c->pht);
    if (!c->pht) { perror("calloc"); exit(1); }
    c->pht_cap = cap;
    uint32_t mask = cap - 1u;
    for (uint32_t i = 0; i < c->npages; i++) {
        int ext_multi = !(c->pages[i].flags & HV_BLOCK_EL1) && is_external_multi_va(c, c->pages[i].guest_va);
        if (ext_multi) c->pages[i].is_multi_hash = 1;
        uint32_t slot = page_key_hash(c->pages[i].guest_va, c->pages[i].flags) & mask;
        while (c->pht[slot].page_idx) {
            if (c->pht[slot].page_va == c->pages[i].guest_va &&
                c->pht[slot].flags == c->pages[i].flags &&
                !(c->pages[i].flags & HV_BLOCK_EL1)) {
                c->el0_has_multi_hash = 1;
                c->pht[slot].multi_hash = 1;
                c->pages[c->pht[slot].page_idx - 1u].is_multi_hash = 1;
                c->pages[i].is_multi_hash = 1;
            }
            slot = (slot + 1u) & mask;
        }
        c->pht[slot].page_va = c->pages[i].guest_va;
        c->pht[slot].flags = c->pages[i].flags;
        c->pht[slot].page_idx = i + 1u;
        c->pht[slot].multi_hash = c->pages[i].is_multi_hash;
    }
}

static int find_target_in_module(const Compiler *c, uint64_t target_va, uint32_t flags,
                                 uint32_t *out_page, uint32_t *out_idx) {
    if (!c->pht_cap || (target_va & 3u)) return 0;
    uint64_t pva = target_va & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
    uint32_t idx = (uint32_t)((target_va & (HV_AOT_PAGE_SIZE - 1u)) >> 2);
    /* Always resolve same-page branches to the CURRENT page variant (never a sibling multi-hash page!). */
    if (c->cur && pva == c->cur->guest_va && flags == c->cur->flags) {
        if (idx >= c->cur->ninsns) return 0;
        if (out_page) *out_page = (uint32_t)(c->cur - c->pages);
        if (out_idx) *out_idx = idx;
        return 1;
    }
    /* In ASLR --pic shards or explicit --no-el0-cross-page mode, never hard-wire cross-page branches.
       Otherwise, allow safe direct cross-page branches between unique-hash EL0 shared-cache pages
       (if either source or target is multi-hash arm64/arm64e, route through IJC instead!). */
    if (c->pic_mode || (!(flags & HV_BLOCK_EL1) && c->no_el0_cross_page))
        return 0;
    if (!(flags & HV_BLOCK_EL1) && c->cur && c->cur->is_multi_hash)
        return 0;
    uint32_t mask = c->pht_cap - 1u;
    uint32_t slot = page_key_hash(pva, flags) & mask;
    for (;;) {
        const PageHashSlot *s = &c->pht[slot];
        if (!s->page_idx) return 0;
        if (s->page_va == pva && s->flags == flags) {
            if (!(flags & HV_BLOCK_EL1) && s->multi_hash) return 0;
            uint32_t pi = s->page_idx - 1u;
            if (!(flags & HV_BLOCK_EL1) && c->pages[pi].is_multi_hash) return 0;
            if (idx >= c->pages[pi].ninsns) return 0;
            if (out_page) *out_page = pi;
            if (out_idx) *out_idx = idx;
            return 1;
        }
        slot = (slot + 1u) & mask;
    }
}

/* ---- Emission helpers ---- */

static inline WordBuf *cur_buf(Compiler *c) {
    return c->in_cold ? &c->cur->cold : &c->cur->hot;
}

static inline uint32_t cur_pos(Compiler *c) {
    return cur_buf(c)->len;
}

static inline void emit(Compiler *c, uint32_t w) {
    wb_push(cur_buf(c), w);
}

static void add_fixup(Compiler *c, uint32_t src_word, int src_cold, uint8_t kind,
                      uint32_t target_page, uint32_t target_idx, uint16_t island_sub) {
    AotPage *p = c->cur;
    if (p->nfix == p->cap_fix) {
        uint32_t nc = p->cap_fix ? p->cap_fix * 2u : 128u;
        Fixup *nf = realloc(p->fix, (size_t)nc * sizeof *nf);
        if (!nf) { perror("realloc"); exit(1); }
        p->fix = nf;
        p->cap_fix = nc;
    }
    p->fix[p->nfix++] = (Fixup){
        .src_word = src_word,
        .src_cold = (uint8_t)src_cold,
        .kind = kind,
        .island_sub = island_sub,
        .target_page = target_page,
        .target_idx = target_idx,
    };
}

static uint32_t add_slow_mem(Compiler *c, uint32_t cold_ret_word, uint32_t hot_retry_word,
                             uint32_t hot_join_word, uint32_t fault_hot_word,
                             uint64_t guest_pc, uint32_t guest_insn, uint32_t rflags) {
    AotPage *p = c->cur;
    if (p->nsm == p->cap_sm) {
        uint32_t nc = p->cap_sm ? p->cap_sm * 2u : 64u;
        SlowMemRec *ns = realloc(p->sm, (size_t)nc * sizeof *ns);
        if (!ns) { perror("realloc"); exit(1); }
        p->sm = ns;
        p->cap_sm = nc;
    }
    uint32_t idx = p->nsm++;
    p->sm[idx] = (SlowMemRec){
        .cold_ret_word = cold_ret_word,
        .hot_retry_word = hot_retry_word,
        .hot_join_word = hot_join_word,
        .fault_hot_word = fault_hot_word,
        .guest_pc = guest_pc,
        .guest_insn = guest_insn,
        .rflags = rflags,
    };
    return idx;
}

static uint32_t add_helper(Compiler *c, uint32_t cold_ret_word, uint32_t hot_join_word,
                           uint64_t guest_pc, uint32_t guest_insn, uint32_t op, uint32_t flags) {
    AotPage *p = c->cur;
    if (p->nhlp == p->cap_hlp) {
        uint32_t nc = p->cap_hlp ? p->cap_hlp * 2u : 32u;
        HelperRec *nh = realloc(p->hlp, (size_t)nc * sizeof *nh);
        if (!nh) { perror("realloc"); exit(1); }
        p->hlp = nh;
        p->cap_hlp = nc;
    }
    uint32_t idx = p->nhlp++;
    p->hlp[idx] = (HelperRec){
        .cold_ret_word = cold_ret_word,
        .hot_join_word = hot_join_word,
        .guest_pc = guest_pc,
        .guest_insn = guest_insn,
        .op = op,
        .flags = flags,
    };
    return idx;
}

static int patch_branch_word(uint32_t *w, int64_t off) {
    uint32_t op = *w;
    if ((op & 0x7c000000u) == B_OP) {
        if (off < -(1ll << 25) || off >= (1ll << 25)) return 0;
        *w = (op & 0xfc000000u) | ((uint32_t)off & 0x3ffffffu);
        return 1;
    }
    if ((op & 0x7e000000u) == 0x36000000u) {
        if (off < -(1ll << 13) || off >= (1ll << 13)) return 0;
        *w = (op & ~(0x3fffu << 5)) | (((uint32_t)off & 0x3fffu) << 5);
        return 1;
    }
    if (off < -(1ll << 18) || off >= (1ll << 18)) return 0;
    *w = (op & ~(0x7ffffu << 5)) | (((uint32_t)off & 0x7ffffu) << 5);
    return 1;
}

static uint32_t invert_cond_branch(uint32_t bare) {
    if ((bare & 0xff000000u) == 0x54000000u) return bare ^ 1u;          /* B.cond */
    return bare ^ (1u << 24);                                           /* CBZ/CBNZ/TBZ/TBNZ */
}

/* Materialize any 64-bit constant into reg using MOVZ/MOVN + MOVK (1..4 words, zero pool load). */
static void emit_mov_imm64(Compiler *c, int reg, uint64_t val) {
    int zeros = 0, ones = 0;
    for (int i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(val >> (16 * i));
        zeros += (h == 0);
        ones += (h == 0xffffu);
    }
    int inv = ones > zeros;
    uint16_t skip = inv ? 0xffffu : 0u;
    int first = 1;
    for (uint32_t i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(val >> (16 * i));
        if (h == skip) continue;
        if (first) {
            emit(c, (inv ? 0x92800000u : 0xd2800000u) | (i << 21) |
                    ((uint32_t)(inv ? (uint16_t)~h : h) << 5) | (uint32_t)reg);
            first = 0;
        } else {
            emit(c, 0xf2800000u | (i << 21) | ((uint32_t)h << 5) | (uint32_t)reg);
        }
    }
    if (first) emit(c, (inv ? 0x92800000u : 0xd2800000u) | (uint32_t)reg);
}

static void emit_add_imm(Compiler *c, int d, int n, int64_t imm) {
    if (imm == 0) {
        if (d != n) {
            if (n == 31) emit(c, ADD_SP_TO(d));
            else if (d == 31) emit(c, 0x9100001fu | ((uint32_t)n << 5));
            else emit(c, MOV_X(d, n));
        }
        return;
    }
    uint32_t op = imm < 0 ? 0xd1000000u : 0x91000000u;
    uint64_t a = imm < 0 ? (uint64_t)(-imm) : (uint64_t)imm;
    if (a < 4096u) {
        emit(c, op | ((uint32_t)a << 10) | ((uint32_t)n << 5) | (uint32_t)d);
        return;
    }
    emit(c, op | (1u << 22) | ((uint32_t)(a >> 12) << 10) | ((uint32_t)n << 5) | (uint32_t)d);
    if (a & 0xfffu) emit(c, op | ((uint32_t)(a & 0xfffu) << 10) | ((uint32_t)d << 5) | (uint32_t)d);
}

static void emit_const_to(Compiler *c, int rd, uint64_t val) {
    if (rd == 31) return;
    if (!is_stolen(rd)) {
        emit_mov_imm64(c, rd, val);
        return;
    }
    emit_mov_imm64(c, HV_SCR0, val);
    emit(c, STR_X(HV_SCR0, HV_HOST_CPU, slot_of(rd)));
}

static inline int is_el0_win1(const Compiler *c) {
    return c->mem_mode == HV_AOT_MEM_WIN1 && c->cur && !(c->cur->flags & HV_BLOCK_EL1);
}

static void reset_win_state(Compiler *c) {
    /* In EL0 win1 mode, x13 is permanently pinned to cpu->win_base across every external entry
       and intra-page branch target, eliminating 100% of per-basic-block win_base reloads! */
    c->pin_win = is_el0_win1(c) ? 1 : 0;
    c->win_ok_mask = 0;
    c->last_pin_sm = -1;
}

static void emit_va_imm64(Compiler *c, int dst, uint64_t val) {
    emit_mov_imm64(c, dst, val);
    if (c->pic_mode) {
        int tmp = (dst == (int)HV_SCR0) ? (int)HV_SCR2 : (int)HV_SCR0;
        emit(c, LDR_X(tmp, HV_HOST_CPU, HV_CPU_AOT_SLIDE));
        emit(c, ADD_LSL(dst, dst, tmp, 0));
    }
}

static void emit_pic_restore_slide(Compiler *c, uint64_t ret_pc) {
    if (!c->pic_mode) return;
    emit_mov_imm64(c, HV_SCR0, ret_pc);
    emit(c, SUB_X(HV_SCR0, 30, HV_SCR0));
    emit(c, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_AOT_SLIDE));
}

/* Emit a cold exit stub: load target into x15 and branch to __aot_exit. Returns cold word offset. */
static uint32_t emit_cold_exit_stub(Compiler *c, uint64_t target) {
    int prev = c->in_cold;
    c->in_cold = 1;
    uint32_t at = cur_pos(c);
    emit_va_imm64(c, HV_SCR2, target);
    uint32_t b_at = cur_pos(c);
    emit(c, B_OP);
    add_fixup(c, b_at, 1, FIX_ISLAND, 0, 0, ISLAND_OFF_EXIT);
    c->in_cold = prev;
    return at;
}

static void emit_ijc_dispatch(Compiler *c, int check_exit_req);

/* Emit a branch (from cold buffer) to this page's single shared IJC dispatch stub.
   When check_exit_req == 0 (forward cross-page B/BL), enters just past the 3-word exit_req check. */
static void emit_cold_branch_to_page_ijc_ex(Compiler *c, int check_exit_req) {
    AotPage *p = c->cur;
    if (!p->has_ijc_stub) {
        p->has_ijc_stub = 1;
        if (!check_exit_req) {
            uint32_t b_skip = cur_pos(c);
            emit(c, B_OP);
            p->ijc_stub_at = cur_pos(c);
            emit_ijc_dispatch(c, 1);
            patch_branch_word(&cur_buf(c)->data[b_skip], (int64_t)p->ijc_stub_nocheck_at - (int64_t)b_skip);
            return;
        }
        p->ijc_stub_at = cur_pos(c);
        emit_ijc_dispatch(c, 1);
        return;
    }
    uint32_t b_at = cur_pos(c);
    emit(c, B_OP);
    add_fixup(c, b_at, 1, FIX_LOCAL_COLD, 0, check_exit_req ? p->ijc_stub_at : p->ijc_stub_nocheck_at, 0);
}

/* Emit a cold external dispatch stub: load target into x15 and jump to this page's shared IJC stub. */
static uint32_t emit_cold_dispatch_stub_ex(Compiler *c, uint64_t target, int check_exit_req) {
    int prev = c->in_cold;
    c->in_cold = 1;
    uint32_t at = cur_pos(c);
    emit_va_imm64(c, HV_SCR2, target);
    emit_cold_branch_to_page_ijc_ex(c, check_exit_req);
    c->in_cold = prev;
    return at;
}

/* Emit a 2-word cold slow_mem stub: str x30, [x14, #240]; bl __aot_slow_mem.
   Returns cold word offset of the stub start, and writes stub_ret word index to *ret_word. */
static uint32_t emit_cold_slow_mem_stub(Compiler *c, uint32_t *ret_word) {
    int prev = c->in_cold;
    c->in_cold = 1;
    uint32_t at = cur_pos(c);
    emit(c, STR_X(30, HV_HOST_CPU, HV_CPU_X(30)));
    uint32_t bl_at = cur_pos(c);
    emit(c, BL_OP);
    add_fixup(c, bl_at, 1, FIX_ISLAND, 0, 0, ISLAND_OFF_SLOW_MEM);
    *ret_word = cur_pos(c);
    c->in_cold = prev;
    return at;
}

/* Emit a cold helper call stub: str x30, [x14, #240]; bl __aot_helper. */
static uint32_t emit_cold_helper_stub(Compiler *c, uint32_t hot_join_word, uint64_t pc,
                                      uint32_t insn, uint32_t op, uint32_t hflags) {
    int prev = c->in_cold;
    c->in_cold = 1;
    uint32_t at = cur_pos(c);
    emit(c, STR_X(30, HV_HOST_CPU, HV_CPU_X(30)));
    uint32_t bl_at = cur_pos(c);
    emit(c, BL_OP);
    add_fixup(c, bl_at, 1, FIX_ISLAND, 0, 0, ISLAND_OFF_HELPER);
    uint32_t ret_w = cur_pos(c);
    add_helper(c, ret_w, hot_join_word, pc, insn, op, hflags);
    c->in_cold = prev;
    return at;
}

/* Emit jump to IJC hit target in HV_SCR0 (x12): unpacks 16-bit signed page slide for per-ASID
   EL0 targets (so --pic hits inline!), reloads win_base for EL0 win1, and branches to x12. */
static void emit_ijc_hit_jump(Compiler *c, int kernel, int unpack_slide) {
    if (!kernel && unpack_slide) {
        emit(c, SBFM_X(HV_SCR2, HV_SCR0, 44, 63));              /* asr x15, x12, #44 */
        emit(c, UBFM_X(HV_SCR2, HV_SCR2, 50, 49));              /* lsl x15, x15, #14 */
        emit(c, STR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_AOT_SLIDE)); /* cpu->aot_slide = slide */
        emit(c, UBFM_X(HV_SCR0, HV_SCR0, 0, 43));               /* x12 &= 0xfffffffffff */
    }
    if (c->mem_mode == HV_AOT_MEM_WIN1 && !kernel) emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
    emit(c, BR_X(HV_SCR0));
}

/* Emit inline 2-way IJC lookup for target guest VA in HV_SCR2 (x15).
   EL0 shared-cache pages probe ijc_shared_salt first (survives process switches and TLBI ASIDE1),
   then fall back in cold code to per-ASID ijc_salt[0] (with packed --pic slide); EL0 --pic pages
   probe per-ASID ijc_salt[0] first (so JSC LLInt BR hits inline!), then cold ijc_shared_salt. */
static void emit_ijc_dispatch(Compiler *c, int check_exit_req) {
    uint32_t flags = c->cur->flags;
    int kernel = (flags & HV_BLOCK_EL1) != 0;
    int use_shared = !kernel && !c->pic_mode &&
                     (((c->cur->guest_va & 0x00ffffffffffffffull) - 0x180000000ull) < (256ull << 25));
    uint32_t salt_off = use_shared ? HV_CPU_IJC_SHARED_SALT : (HV_CPU_IJC_SALT + 8u * (uint32_t)kernel);
    uint32_t tab_off = HV_CPU_IJC_TAB + 8u * (flags & (HV_IJC_TABLES - 1u));

    if (check_exit_req) {
        emit(c, LDR_W(HV_SCR0, HV_HOST_CPU, HV_CPU_EXIT_REQ));
        if (c->in_cold) {
            emit(c, 0x34000040u | HV_SCR0); /* cbz w12, .+8 (skip exit branch) */
            uint32_t b_ex = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_ex, 1, FIX_ISLAND, 0, 0, ISLAND_OFF_EXIT);
        } else {
            uint32_t cbnz_exit = cur_pos(c);
            emit(c, CBNZ_W(HV_SCR0));
            c->in_cold = 1;
            uint32_t ex_at = cur_pos(c);
            uint32_t b_ex = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_ex, 1, FIX_ISLAND, 0, 0, ISLAND_OFF_EXIT);
            c->in_cold = 0;
            add_fixup(c, cbnz_exit, 0, FIX_LOCAL_COLD, 0, ex_at, 0);
        }
    }
    if (c->in_cold && c->cur && c->cur->has_ijc_stub && c->cur->ijc_stub_nocheck_at == 0)
        c->cur->ijc_stub_nocheck_at = cur_pos(c);

    /* Primary 2-way IJC probe in HvCpu using x15 = target VA. */
    emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, salt_off));
    uint32_t to_alt_zero = ~0u;
    if (use_shared) {
        to_alt_zero = cur_pos(c);
        emit(c, CBZ_X(HV_SCR0));
    }
    emit(c, EOR_LSR(HV_SCR1, HV_SCR2, HV_SCR2, 16));
    emit(c, EOR_X(HV_SCR2, HV_SCR2, HV_SCR0));                   /* x15 = tag = va ^ salt */
    emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, tab_off));               /* x12 = tab */
    emit(c, EOR_LSR(HV_SCR1, HV_SCR1, HV_SCR2, 46));
    emit(c, UBFM_X(HV_SCR1, HV_SCR1, 2, 2 + HV_IJC_BITS - 2));   /* x13 = set */
    emit(c, ADD_LSL(HV_SCR0, HV_SCR0, HV_SCR1, 5));              /* x12 = &set[0] */
    emit(c, LDP_X(HV_SCR1, HV_SCR0, HV_SCR0, 0));                /* way 0: x13=tag, x12=target */
    emit(c, EOR_X(HV_SCR1, HV_SCR1, HV_SCR2));
    uint32_t to_way1 = cur_pos(c);
    emit(c, CBNZ_X(HV_SCR1));
    emit_ijc_hit_jump(c, kernel, !use_shared);

    int prev = c->in_cold;
    c->in_cold = 1;
    uint32_t way1_at = cur_pos(c);
    emit(c, EOR_LSR(HV_SCR1, HV_SCR2, HV_SCR2, 16));
    emit(c, EOR_LSR(HV_SCR1, HV_SCR1, HV_SCR2, 46));
    emit(c, UBFM_X(HV_SCR1, HV_SCR1, 2, 2 + HV_IJC_BITS - 2));
    emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, tab_off));
    emit(c, ADD_LSL(HV_SCR0, HV_SCR0, HV_SCR1, 5));
    emit(c, LDP_X(HV_SCR1, HV_SCR0, HV_SCR0, 16));               /* way 1 */
    emit(c, EOR_X(HV_SCR1, HV_SCR1, HV_SCR2));
    uint32_t to_miss = cur_pos(c);
    emit(c, CBNZ_X(HV_SCR1));
    emit_ijc_hit_jump(c, kernel, !use_shared);
    patch_branch_word(&cur_buf(c)->data[to_miss], (int64_t)cur_pos(c) - (int64_t)to_miss);
    /* Recover raw target VA into x15. */
    emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, salt_off));
    emit(c, EOR_X(HV_SCR2, HV_SCR2, HV_SCR0));

    uint32_t alt_at = cur_pos(c);
    if (!kernel) {
        /* Secondary cold 2-way probe under the complementary EL0 salt (shared <-> per-ASID). */
        uint32_t alt_salt = use_shared ? HV_CPU_IJC_SALT : HV_CPU_IJC_SHARED_SALT;
        emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, alt_salt));
        uint32_t to_disp_zero = cur_pos(c);
        emit(c, CBZ_X(HV_SCR0));
        emit(c, EOR_LSR(HV_SCR1, HV_SCR2, HV_SCR2, 16));
        emit(c, EOR_X(HV_SCR2, HV_SCR2, HV_SCR0));
        emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, tab_off));
        emit(c, EOR_LSR(HV_SCR1, HV_SCR1, HV_SCR2, 46));
        emit(c, UBFM_X(HV_SCR1, HV_SCR1, 2, 2 + HV_IJC_BITS - 2));
        emit(c, ADD_LSL(HV_SCR0, HV_SCR0, HV_SCR1, 5));
        emit(c, LDP_X(HV_SCR1, HV_SCR0, HV_SCR0, 0));            /* alt way 0 */
        emit(c, EOR_X(HV_SCR1, HV_SCR1, HV_SCR2));
        uint32_t to_alt_w1 = cur_pos(c);
        emit(c, CBNZ_X(HV_SCR1));
        emit_ijc_hit_jump(c, 0, use_shared);
        patch_branch_word(&cur_buf(c)->data[to_alt_w1], (int64_t)cur_pos(c) - (int64_t)to_alt_w1);
        emit(c, EOR_LSR(HV_SCR1, HV_SCR2, HV_SCR2, 16));
        emit(c, EOR_LSR(HV_SCR1, HV_SCR1, HV_SCR2, 46));
        emit(c, UBFM_X(HV_SCR1, HV_SCR1, 2, 2 + HV_IJC_BITS - 2));
        emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, tab_off));
        emit(c, ADD_LSL(HV_SCR0, HV_SCR0, HV_SCR1, 5));
        emit(c, LDP_X(HV_SCR1, HV_SCR0, HV_SCR0, 16));           /* alt way 1 */
        emit(c, EOR_X(HV_SCR1, HV_SCR1, HV_SCR2));
        uint32_t to_alt_miss = cur_pos(c);
        emit(c, CBNZ_X(HV_SCR1));
        emit_ijc_hit_jump(c, 0, use_shared);
        patch_branch_word(&cur_buf(c)->data[to_alt_miss], (int64_t)cur_pos(c) - (int64_t)to_alt_miss);
        emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, alt_salt));
        emit(c, EOR_X(HV_SCR2, HV_SCR2, HV_SCR0));
        patch_branch_word(&cur_buf(c)->data[to_disp_zero], (int64_t)cur_pos(c) - (int64_t)to_disp_zero);
    }

    uint32_t b_disp = cur_pos(c);
    emit(c, B_OP);
    add_fixup(c, b_disp, 1, FIX_ISLAND, 0, 0, ISLAND_OFF_DISPATCH);
    c->in_cold = prev;
    add_fixup(c, to_way1, c->in_cold, FIX_LOCAL_COLD, 0, way1_at, 0);
    if (to_alt_zero != ~0u) add_fixup(c, to_alt_zero, c->in_cold, FIX_LOCAL_COLD, 0, alt_at, 0);
}

/* ---- Instruction translators ---- */

static void aot_translate_copy(Compiler *c, uint32_t insn) {
    if (insn == NOP_INSN || (insn & 0xffffff3fu) == 0xd503241fu) return; /* elide NOP and BTI */
    uint32_t fields = hv_gpr_fields(insn);
    if (!fields) {
        if ((insn & 0x1c000000u) == 0x10000000u || (insn & 0x0e000000u) == 0x0a000000u) {
            reset_win_state(c);
            uint32_t join_w = cur_pos(c) + 1u;
            uint32_t h_at = emit_cold_helper_stub(c, join_w, c->cur_pc, insn, HV_OP_UNDEF, HV_AOT_HLP_EXIT_AFTER);
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
            return;
        }
        emit(c, insn);
        return;
    }

    int stolen[4] = {-1, -1, -1, -1};
    uint32_t used = 0;
    int any = 0;
    for (int f = 0; f < 4; f++) {
        if (!(fields & (1u << f))) continue;
        int r = (int)hv_field_reg(insn, f);
        used |= 1u << r;
        if (is_stolen(r)) {
            stolen[f] = r;
            any = 1;
        }
    }

    if (!any) {
        emit(c, insn);
    } else {
        int guest_of[4] = {-1, -1, -1, -1}, scratch_of[4];
        int n = 0;
        for (int f = 0; f < 4; f++) {
            if (stolen[f] < 0) continue;
            int k = 0;
            while (k < n && guest_of[k] != stolen[f]) k++;
            if (k == n) guest_of[n++] = stolen[f];
        }
        /* Keep x13 free when pin_win is live and <=2 stolen regs are needed. */
        uint32_t avail_used = used & ~((1u << HV_SCR0) | (1u << HV_SCR1) | (1u << HV_SCR2));
        if (c->pin_win && n <= 2) avail_used |= (1u << HV_SCR1);
        uint8_t spill_regs[4];
        int nspill = 0;
        int clobbered_x13 = 0;
        for (int k = 0; k < n; k++) {
            int s = pick_reg(&avail_used);
            scratch_of[k] = s;
            if (s == (int)HV_SCR1) {
                clobbered_x13 = 1;
                if (!is_el0_win1(c)) c->pin_win = 0;
            }
            if (!is_free_reg(s)) spill_regs[nspill++] = (uint8_t)s;
        }
        for (int i = 0; i < nspill; i++) emit(c, STR_X(spill_regs[i], HV_HOST_CPU, HV_CPU_SPILL(i)));
        int rd_read = ((insn & 0x7f800000u) == 0x72800000u) || ((insn & 0x7f800000u) == 0x33000000u);
        for (int k = 0; k < n; k++) {
            int read = 0;
            for (int f = 0; f < 4; f++)
                if (stolen[f] == guest_of[k] && (f || rd_read)) read = 1;
            if (read) emit(c, LDR_X(scratch_of[k], HV_HOST_CPU, slot_of(guest_of[k])));
        }
        uint32_t out = insn;
        for (int f = 0; f < 4; f++) {
            if (stolen[f] < 0) continue;
            int k = 0;
            while (guest_of[k] != stolen[f]) k++;
            out = hv_field_set(out, f, (uint32_t)scratch_of[k]);
        }
        emit(c, out);
        if (stolen[0] >= 0) {
            int k = 0;
            while (guest_of[k] != stolen[0]) k++;
            emit(c, STR_X(scratch_of[k], HV_HOST_CPU, slot_of(stolen[0])));
        }
        for (int i = 0; i < nspill; i++) emit(c, LDR_X(spill_regs[i], HV_HOST_CPU, HV_CPU_SPILL(i)));
        if (clobbered_x13 && is_el0_win1(c)) emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
    }

    /* Update win1 intra-BB base-proof tracking when Rd is modified. */
    if (c->mem_mode == HV_AOT_MEM_WIN1 && (fields & HV_FIELD_RD)) {
        int rd = (int)(insn & 31u);
        if ((insn & 0xbf800000u) == 0x91000000u) { /* ADD/SUB Xd|SP, Xn|SP, #imm */
            int rn = (int)((insn >> 5) & 31u);
            int64_t imm = (int64_t)((insn >> 10) & 0xfffu) << (((insn >> 22) & 1u) ? 12 : 0);
            if ((insn >> 30) & 1u) imm = -imm;
            if ((c->win_ok_mask >> rn) & 1u) {
                int64_t nlo = (int64_t)c->win_ok_lo[rn] + imm;
                int64_t nhi = (int64_t)c->win_ok_hi[rn] + imm;
                if (nlo >= -16000 && nhi <= 16000) {
                    c->win_ok_lo[rd] = (int16_t)nlo;
                    c->win_ok_hi[rd] = (int16_t)nhi;
                    c->win_ok_sm[rd] = c->win_ok_sm[rn];
                    c->win_ok_mask |= 1u << rd;
                } else {
                    c->win_ok_mask &= ~(1u << rd);
                }
            } else {
                c->win_ok_mask &= ~(1u << rd);
            }
        } else if (rd < 31 && (insn & 0xffe0ffe0u) == 0xaa0003e0u) { /* MOV Xd, Xm */
            int rm = (int)((insn >> 16) & 31u);
            if (rm < 31 && ((c->win_ok_mask >> rm) & 1u)) {
                c->win_ok_lo[rd] = c->win_ok_lo[rm];
                c->win_ok_hi[rd] = c->win_ok_hi[rm];
                c->win_ok_sm[rd] = c->win_ok_sm[rm];
                c->win_ok_mask |= 1u << rd;
            } else {
                c->win_ok_mask &= ~(1u << rd);
            }
        } else if (rd < 31) {
            c->win_ok_mask &= ~(1u << rd);
        } else {
            int rd_is_sp = ((insn & 0x3f800000u) == 0x11000000u) ||
                           ((insn & 0x3fe00000u) == 0x0b200000u) ||
                           ((insn & 0x1f800000u) == 0x12000000u && ((insn >> 29) & 3u) != 3u);
            if (rd_is_sp) c->win_ok_mask &= ~(1u << 31);
        }
    }
}

static void aot_translate_pcrel(Compiler *c, uint32_t insn, uint64_t pc) {
    int64_t imm = sext((((insn >> 5) & 0x7ffffu) << 2) | ((insn >> 29) & 3u), 21);
    uint64_t val = (insn >> 31) ? (pc & ~0xfffull) + ((uint64_t)imm << 12) : pc + (uint64_t)imm;
    int rd = (int)(insn & 0x1fu);
    if (rd != 31) {
        if (!is_stolen(rd)) {
            emit_va_imm64(c, rd, val);
        } else {
            emit_va_imm64(c, HV_SCR0, val);
            emit(c, STR_X(HV_SCR0, HV_HOST_CPU, slot_of(rd)));
        }
    }
    if (rd < 31) c->win_ok_mask &= ~(1u << rd);
}

static void emit_strip_pac(Compiler *c, int r) {
    if (r == 31) return;
    if (!is_stolen(r)) {
        emit(c, SBFM_X(HV_SCR0, r, 55, 55));
        emit(c, BFM_X(r, HV_SCR0, 16, 6));
        return;
    }
    emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(r)));
    emit(c, SBFM_X(HV_SCR2, HV_SCR0, 55, 55));
    emit(c, BFM_X(HV_SCR0, HV_SCR2, 16, 6));
    emit(c, STR_X(HV_SCR0, HV_HOST_CPU, slot_of(r)));
}

static void aot_translate_pac(Compiler *c, uint32_t insn) {
    if ((insn & 0xfffff01fu) == 0xd503201fu) {
        uint32_t imm = (((insn >> 8) & 0xfu) << 3) | ((insn >> 5) & 7u);
        if (imm == 7u) {
            emit_strip_pac(c, 30);
            c->win_ok_mask &= ~(1u << 30);
        }
        return;
    }
    if ((insn & 0xffe0fc00u) == 0x9ac03000u) { /* PACGA */
        int rd = (int)(insn & 0x1fu);
        emit_const_to(c, rd, 0);
        if (rd < 31) c->win_ok_mask &= ~(1u << rd);
        return;
    }
    uint32_t opcode = (insn >> 10) & 0x3fu;
    if (opcode >= 16u) {
        int rd = (int)(insn & 0x1fu);
        emit_strip_pac(c, rd);
        if (rd < 31) c->win_ok_mask &= ~(1u << rd);
    }
}

/* Emit SW-TLB table-major slot lookup into T (x13), using U (x15) as temp. Returns -16. */
static int32_t emit_tlb_slot(Compiler *c, int T, int U, int addr, int el_idx) {
    if (el_idx && U != addr && U != T) {
        emit(c, 0xd1400000u | ((uint32_t)el_idx * (HV_TLB_SIZE * 16u / 4096u) << 10) |
                (HV_HOST_CPU << 5) | (uint32_t)T);
        emit(c, UBFM_X(U, addr, HV_TLB_PAGE_BITS, HV_TLB_PAGE_BITS + HV_TLB_BITS - 1u));
        emit(c, SUB_LSL(T, T, U, 4));
        return -16;
    }
    emit(c, UBFM_X(T, addr, HV_TLB_PAGE_BITS, HV_TLB_PAGE_BITS + HV_TLB_BITS - 1u));
    emit(c, SUB_LSL(T, HV_HOST_CPU, T, 4));
    if (el_idx) {
        emit(c, 0xd1400000u | ((uint32_t)el_idx * (HV_TLB_SIZE * 16u / 4096u) << 10) |
                ((uint32_t)T << 5) | (uint32_t)T);
    }
    return -16;
}

static void emit_load_cpu_field(Compiler *c, int rt, uint32_t off);
static void emit_store_cpu_field(Compiler *c, int rt, uint32_t off);
static void aot_translate_mem(Compiler *c, uint32_t insn, uint64_t pc);

/* Inline single-register LDXR/LDAXR/STXR/STLXR (identical to core/translate.c:translate_excl).
   Returns 1 if inlined, 0 to fall back to cold slow_mem -> hv_mem_emulate. */
static int aot_translate_excl(Compiler *c, uint32_t insn, uint64_t pc) {
    uint32_t size = insn >> 30;
    int rn = (int)((insn >> 5) & 0x1fu);
    int rt = (int)(insn & 0x1fu);
    int rs = (int)((insn >> 16) & 0x1fu);
    int load = (int)((insn >> 22) & 1u);
    if (!load && (rs == 31 || rs == rt || rs == rn)) return 0;

    reset_win_state(c);
    int a = rn;
    if (rn == 31) {
        emit(c, ADD_SP_TO(HV_SCR2));
        a = HV_SCR2;
    } else if (is_stolen(rn)) {
        emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(rn)));
        a = HV_SCR2;
    }
    if (load) {
        emit(c, STR_X(a, HV_HOST_CPU, HV_CPU_EXCL_ADDR));
        emit(c, 0x52800000u | ((1u << size) << 5) | HV_SCR0); /* movz w12, #bytes */
        emit(c, 0xb9000000u | ((HV_CPU_EXCL_SIZE / 4u) << 10) | (HV_HOST_CPU << 5) | HV_SCR0);
        if ((insn >> 15) & 1u)
            aot_translate_mem(c, (size << 30) | 0x08dffc00u | ((uint32_t)rn << 5) | (uint32_t)rt, pc); /* ldar */
        else
            aot_translate_mem(c, (size << 30) | 0x39400000u | ((uint32_t)rn << 5) | (uint32_t)rt, pc); /* ldr */
        emit_store_cpu_field(c, rt, HV_CPU_EXCL_VAL);
        reset_win_state(c);
        return 1;
    }

    emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_EXCL_ADDR));
    emit(c, EOR_X(HV_SCR0, HV_SCR0, a));
    uint32_t to_fail = cur_pos(c);
    emit(c, CBNZ_X(HV_SCR0));
    emit(c, 0x92800000u | HV_SCR0); /* movn x12, #0 */
    emit(c, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_EXCL_ADDR));
    emit_load_cpu_field(c, rs, HV_CPU_EXCL_VAL);
    aot_translate_mem(c, (size << 30) | 0x08e0fc00u | ((uint32_t)rs << 16) | ((uint32_t)rn << 5) | (uint32_t)rt, pc); /* casal */
    if (is_stolen(rs)) emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(rs)));
    else emit(c, MOV_X(HV_SCR2, rs));
    emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_EXCL_VAL));
    emit(c, EOR_X(HV_SCR0, HV_SCR0, HV_SCR2));
    uint32_t to_lost = cur_pos(c);
    emit(c, CBNZ_X(HV_SCR0));
    emit_const_to(c, rs, 0);
    uint32_t to_done = cur_pos(c);
    emit(c, B_OP);
    patch_branch_word(&cur_buf(c)->data[to_fail], (int64_t)cur_pos(c) - (int64_t)to_fail);
    emit(c, 0x92800000u | HV_SCR0);
    emit(c, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_EXCL_ADDR));
    patch_branch_word(&cur_buf(c)->data[to_lost], (int64_t)cur_pos(c) - (int64_t)to_lost);
    emit_const_to(c, rs, 1);
    patch_branch_word(&cur_buf(c)->data[to_done], (int64_t)cur_pos(c) - (int64_t)to_done);
    reset_win_state(c);
    return 1;
}

static void aot_translate_mem(Compiler *c, uint32_t insn, uint64_t pc) {
    HvMemOp op;
    if (hv_mem_decode(insn, &op) != 0) {
        reset_win_state(c);
        uint32_t join_w = cur_pos(c) + 1u;
        uint32_t h_at = emit_cold_helper_stub(c, join_w, pc, insn, HV_OP_UNDEF, HV_AOT_HLP_EXIT_AFTER);
        uint32_t b_at = cur_pos(c);
        emit(c, B_OP);
        add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
        return;
    }

    /* Inline single-register LDXR/LDAXR/STXR/STLXR; delegate pair exclusives and CASP to slow_mem. */
    if (op.kind == HV_MEM_EXCL && op.bytes == (1u << op.size)) {
        if (aot_translate_excl(c, insn, pc)) return;
    }
    if (op.kind == HV_MEM_EXCL || op.kind == HV_MEM_CASP) {
        uint32_t retry_w = cur_pos(c);
        uint32_t ret_w = 0;
        uint32_t cold_at = emit_cold_slow_mem_stub(c, &ret_w);
        uint32_t b_at = cur_pos(c);
        emit(c, B_OP);
        add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, cold_at, 0);
        uint32_t join_w = cur_pos(c);
        uint32_t rfl = 0;
        if (c->pin_win == 1) rfl |= HV_AOT_SLOW_RELOAD_WIN;
        else if (c->pin_win == 2) rfl |= HV_AOT_SLOW_RELOAD_KWIN;
        add_slow_mem(c, ret_w, retry_w, join_w, b_at, pc, insn, rfl);
        if (op.rn < 31) c->win_ok_mask &= ~(1u << op.rn);
        if (op.rt < 31 && !op.vec) c->win_ok_mask &= ~(1u << op.rt);
        if (op.rs < 31) c->win_ok_mask &= ~(1u << op.rs);
        return;
    }

    int literal = op.mode == HV_ADDR_LITERAL;
    int vec_kind = op.kind == HV_MEM_VEC_MULTI || op.kind == HV_MEM_VEC_SINGLE;
    int pair = op.kind == HV_MEM_PAIR;
    int rmw = op.kind == HV_MEM_CAS || op.kind == HV_MEM_ATOMIC;
    int reg_offset = op.kind == HV_MEM_SINGLE || op.kind == HV_MEM_LITERAL || op.kind == HV_MEM_LDRA;
    int block_el1 = (c->cur->flags & HV_BLOCK_EL1) != 0;
    int el_idx = op.unpriv || !block_el1 ? 0 : (c->cur->flags & HV_BLOCK_PAN) ? 2 : 1;

    int sp_base = !literal && op.rn == 31;
    int base_stolen = !literal && (sp_base || is_stolen(op.rn));
    int direct = !literal && !base_stolen &&
                 (op.mode == HV_ADDR_BASE || op.mode == HV_ADDR_POST ||
                  ((op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE) && op.imm == 0));

    /* ---- Mode 1: Swing 1 Direct Hardware-Window Fast Path (--mem=win1) ---- */
    int win_use_el0 = (c->mem_mode == HV_AOT_MEM_WIN1) && !block_el1 && el_idx == 0 &&
                      !(c->win1_safe_stores && op.store && (literal || (op.rn != 31 && op.rn != 29)));
    int win_use_el1 = (c->mem_mode == HV_AOT_MEM_WIN1) && block_el1 && el_idx >= 1;
    int win_ok_mode = (win_use_el0 || win_use_el1) &&
                      !rmw && !vec_kind &&
                      !(pair && !op.vec && is_stolen(op.rt) && is_stolen(op.rt2) && op.rt != op.rt2);

    if (win_ok_mode) {
        int want_pin = win_use_el1 ? 2 : 1;
        uint32_t retry_w = cur_pos(c);
        uint32_t ret_w = 0;
        uint32_t cold_at = emit_cold_slow_mem_stub(c, &ret_w);

        /* Check if base op.rn is already proven inside the window within +-16 KB (guarded by 32 KB WGUARD). */
        int proved = 0;
        int32_t proved_by_sm = -1;
        if (!literal && !vec_kind &&
            (op.mode == HV_ADDR_BASE || op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) &&
            ((c->win_ok_mask >> op.rn) & 1u)) {
            int64_t eff_imm = (op.mode == HV_ADDR_POST ? 0 : op.imm);
            int64_t a_lo = (int64_t)c->win_ok_lo[op.rn] + eff_imm;
            int64_t a_hi = (int64_t)c->win_ok_hi[op.rn] + eff_imm + (int64_t)op.bytes - 1;
            if (a_lo >= -16000 && a_hi <= 16000) {
                proved = 1;
                proved_by_sm = c->win_ok_sm[op.rn];
            }
        }

        /* Fast 1-2 word direct addressing when proved and base is a GPR with scaled/unscaled imm:
           - Single imm=0, non-stolen rn: `ldr rt, [rn, x13]` -> 1 WORD!
           - Single/Pair imm!=0, non-stolen rn: `add x12, rn, x13; ldr/ldp rt, [x12, #imm]` -> 2 WORDS! */
        int can_imm_on_host = 0;
        int64_t host_imm = (op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE) ? op.imm : 0;
        int64_t scale = 1ll << op.size;
        if (proved && !literal && !vec_kind && !rmw && op.kind != HV_MEM_ORDERED &&
            (op.mode == HV_ADDR_BASE || op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST)) {
            if (pair) {
                can_imm_on_host = (host_imm % scale == 0) && (host_imm / scale >= -64) && (host_imm / scale < 64);
            } else if (reg_offset && host_imm != 0) {
                can_imm_on_host = ((host_imm >= 0 && host_imm % scale == 0 && (host_imm >> op.size) < 4096) ||
                                   (host_imm >= -256 && host_imm < 256));
            }
        }

        /* Stand-ins for stolen Rt/Rt2 using HV_SCR2 (x15) so x13 (win_base) stays pinned! */
        int rt = op.rt, rt2 = op.rt2;
        int rt_stolen = !op.vec && is_stolen(op.rt);
        int rt2_stolen = pair && !op.vec && is_stolen(op.rt2);
        if (rt_stolen) rt = HV_SCR2;
        if (rt2_stolen) rt2 = HV_SCR2;
        int plain_load = op.load && !rmw;
        /* Enable cold inline SW-TLB on all EL0 win1 accesses including SP (macOS pthread/worker stacks
           can live >= 16 GB, and cold stubs live out-of-line so SP < 16 GB pays zero hot I-cache cost). */
        int can_cold_swtlb = !proved && win_use_el0 && !can_imm_on_host && !vec_kind && !rmw &&
                             (op.kind == HV_MEM_SINGLE || op.kind == HV_MEM_PAIR ||
                              op.kind == HV_MEM_LITERAL || op.kind == HV_MEM_LDRA ||
                              op.kind == HV_MEM_ORDERED);
        uint32_t br_win_miss_at = ~0u;

        /* Compute guest addr into `addr` unless using the direct [rn + x13, #host_imm] 2-word shortcut. */
        int addr = direct ? (int)op.rn : (int)HV_SCR0;
        int host_reg = HV_SCR0;
        if (can_imm_on_host) {
            if (c->pin_win != want_pin) {
                emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, win_use_el1 ? HV_CPU_KWIN_BASE : HV_CPU_WIN_BASE));
                c->pin_win = want_pin;
            }
            if (sp_base) {
                emit(c, ADD_EXT(HV_SCR0, 31, HV_SCR1, 3, 0)); /* add x12, sp, x13, uxtx */
            } else if (is_stolen(op.rn)) {
                emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(op.rn)));
                emit(c, ADD_LSL(HV_SCR0, HV_SCR0, HV_SCR1, 0));
            } else {
                emit(c, ADD_LSL(HV_SCR0, op.rn, HV_SCR1, 0));
            }
            host_reg = HV_SCR0;
        } else {
            if (literal) {
                emit_va_imm64(c, HV_SCR0, pc + (uint64_t)op.imm);
            } else if (sp_base && (op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE) && op.imm != 0) {
                emit_add_imm(c, HV_SCR0, 31, op.imm);
            } else if (sp_base && op.mode == HV_ADDR_REG) {
                int rm = op.rm;
                if (is_stolen(rm)) {
                    emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(rm)));
                    rm = HV_SCR2;
                }
                emit(c, ADD_EXT(HV_SCR0, 31, rm, op.ext, op.shift));
            } else if (!direct) {
                int base = op.rn;
                if (base_stolen) {
                    emit(c, sp_base ? ADD_SP_TO(HV_SCR0) : LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(op.rn)));
                    base = HV_SCR0;
                }
                if (op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE) {
                    emit_add_imm(c, HV_SCR0, base, op.imm);
                } else if (op.mode == HV_ADDR_REG) {
                    int rm = op.rm;
                    if (is_stolen(rm)) {
                        emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(rm)));
                        rm = HV_SCR2;
                    }
                    emit(c, ADD_EXT(HV_SCR0, base, rm, op.ext, op.shift));
                } else if (base != (int)HV_SCR0) {
                    emit(c, MOV_X(HV_SCR0, base));
                }
            }

            /* Window range/tag check (elided when proved!). */
            if (!proved) {
                if (win_use_el1) {
                    if (c->pin_win == 2) {
                        emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_KWIN_TAG));
                    } else {
                        emit(c, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_KWIN_TAG));
                        c->pin_win = 2;
                    }
                    emit(c, EOR_LSR(HV_SCR2, HV_SCR2, addr, c->kwin_shift));
                    uint32_t br_miss = cur_pos(c);
                    emit(c, CBNZ_X(HV_SCR2));
                    add_fixup(c, br_miss, 0, FIX_LOCAL_COLD, 0, cold_at, 0);
                } else {
                    if (c->win_bits == 8u) {
                        /* Flagless [4 GB, 12 GB) range check: ((addr >> 32) - 1) >> 1 == 0.
                           Fits 6 x 8 GB = 48 GB on Chickadee (6 windows for 4 vCPUs -> 0 dum SIGBUSes!). */
                        emit(c, UBFM_X(HV_SCR2, addr, 32, 63));
                        emit(c, 0xd1000400u | (HV_SCR2 << 5) | HV_SCR2); /* sub x15, x15, #1 */
                        emit(c, UBFM_X(HV_SCR2, HV_SCR2, 1, 63));        /* lsr x15, x15, #1 */
                    } else {
                        emit(c, UBFM_X(HV_SCR2, addr, c->win_bits, 63));
                    }
                    uint32_t br_miss = cur_pos(c);
                    emit(c, CBNZ_X(HV_SCR2));
                    if (can_cold_swtlb) br_win_miss_at = br_miss;
                    else add_fixup(c, br_miss, 0, FIX_LOCAL_COLD, 0, cold_at, 0);
                    if (c->pin_win != 1) {
                        emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
                        c->pin_win = 1;
                    }
                }
            } else if (c->pin_win != want_pin) {
                emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, win_use_el1 ? HV_CPU_KWIN_BASE : HV_CPU_WIN_BASE));
                c->pin_win = want_pin;
            }

            if (!reg_offset) {
                emit(c, ADD_LSL(HV_SCR0, addr, HV_SCR1, 0));
                host_reg = HV_SCR0;
            }
        }

        if (rt_stolen && !plain_load) emit(c, LDR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
        if (rt2_stolen && !plain_load && op.rt2 != op.rt) emit(c, LDR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));

        uint32_t out;
        switch (op.kind) {
        case HV_MEM_PAIR: {
            uint32_t opc = op.vec ? op.size - 2u : (op.sign ? 1u : op.size == 3 ? 2u : 0u);
            out = (opc << 30) | 0x29000000u | ((uint32_t)op.vec << 26) | ((uint32_t)op.load << 22) |
                  ((uint32_t)rt2 << 10) | ((uint32_t)host_reg << 5) | (uint32_t)rt;
            if (can_imm_on_host) out |= (((uint32_t)(host_imm / scale) & 0x7fu) << 15);
            break;
        }
        case HV_MEM_SINGLE:
        case HV_MEM_LITERAL:
        case HV_MEM_LDRA: {
            uint32_t size = op.vec ? (op.size == 4 ? 0u : (uint32_t)op.size) : (uint32_t)op.size;
            uint32_t opc = op.vec ? ((op.size == 4 ? 2u : 0u) | (uint32_t)op.load)
                                  : (op.store ? 0u : op.sign == 64 ? 2u : op.sign == 32 ? 3u : 1u);
            if (can_imm_on_host) {
                if (host_imm >= 0 && (host_imm % scale == 0) && (host_imm >> op.size) < 4096)
                    out = (size << 30) | 0x39000000u | ((uint32_t)op.vec << 26) | (opc << 22) |
                          ((uint32_t)(host_imm >> op.size) << 10) | ((uint32_t)host_reg << 5) | (uint32_t)rt;
                else
                    out = (size << 30) | 0x38000000u | ((uint32_t)op.vec << 26) | (opc << 22) |
                          (((uint32_t)host_imm & 0x1ffu) << 12) | ((uint32_t)host_reg << 5) | (uint32_t)rt;
            } else {
                /* 1-word register-offset load/store: [addr, x13] */
                out = (size << 30) | 0x38206800u | ((uint32_t)op.vec << 26) | (opc << 22) |
                      (HV_SCR1 << 16) | ((uint32_t)addr << 5) | (uint32_t)rt;
            }
            break;
        }
        case HV_MEM_VEC_MULTI:
        case HV_MEM_VEC_SINGLE:
            out = (insn & ~(1u << 23) & ~(0x1fu << 16) & ~(0x1fu << 5)) | ((uint32_t)host_reg << 5);
            break;
        default: /* ORDERED, CAS, ATOMIC */
            out = (insn & ~(0x1fu << 5) & ~0x1fu) | ((uint32_t)host_reg << 5) | (uint32_t)rt;
            if ((insn & 0x3f200c00u) == 0x19000000u) out &= ~(0x1ffu << 12); /* LDAPUR/STLUR imm=0 */
            if (rmw) out = (out & ~(0x1fu << 16)) | ((uint32_t)op.rs << 16);
            break;
        }
        uint32_t fault_w = cur_pos(c);
        emit(c, out);

        if (op.load && !rmw) {
            if (rt_stolen) emit(c, STR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
            if (rt2_stolen) emit(c, STR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
        }
        if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) {
            if (base_stolen && !sp_base) {
                emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(op.rn)));
                emit_add_imm(c, HV_SCR2, HV_SCR2, op.imm);
                emit(c, STR_X(HV_SCR2, HV_HOST_CPU, slot_of(op.rn)));
            } else {
                emit_add_imm(c, op.rn, op.rn, op.imm);
            }
        }
        uint32_t join_w = cur_pos(c);

        /* Cold win2 hardware window + inline SW-TLB fast path for out-of-window EL0 accesses
           (e.g. [448-512 GB) Gigacage/heap). Zero extra hot words! */
        if (can_cold_swtlb && br_win_miss_at != ~0u) {
            int prev_c = c->in_cold;
            c->in_cold = 1;
            uint32_t swtlb_at = cur_pos(c);
            add_fixup(c, br_win_miss_at, 0, FIX_LOCAL_COLD, 0, swtlb_at, 0);

            if (c->win2_shift) {
                emit(c, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2_TAG)); /* x15=tag, x13=win2_base */
                emit(c, EOR_LSR(HV_SCR2, HV_SCR2, addr, c->win2_shift));
                uint32_t to_w2_hit = ~0u;
                uint32_t to_w2_miss = ~0u;
                if (c->win2_shift <= 35u) {
                    to_w2_hit = cur_pos(c);
                    emit(c, CBZ_X(HV_SCR2));
                    emit(c, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2B_TAG));
                    emit(c, EOR_LSR(HV_SCR2, HV_SCR2, addr, c->win2_shift));
                    to_w2_miss = cur_pos(c);
                    emit(c, CBNZ_X(HV_SCR2));
                    patch_branch_word(&cur_buf(c)->data[to_w2_hit], (int64_t)cur_pos(c) - (int64_t)to_w2_hit);
                } else {
                    to_w2_miss = cur_pos(c);
                    emit(c, CBNZ_X(HV_SCR2));
                }
                if (!reg_offset) {
                    emit(c, ADD_LSL(HV_SCR0, addr, HV_SCR1, 0));
                }
                if (rt_stolen && !plain_load) emit(c, LDR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
                if (rt2_stolen && !plain_load && op.rt2 != op.rt) emit(c, LDR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
                emit(c, out);
                if (op.load && !rmw) {
                    if (rt_stolen) emit(c, STR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
                    if (rt2_stolen) emit(c, STR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
                }
                if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) {
                    if (base_stolen && !sp_base) {
                        emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(op.rn)));
                        emit_add_imm(c, HV_SCR2, HV_SCR2, op.imm);
                        emit(c, STR_X(HV_SCR2, HV_HOST_CPU, slot_of(op.rn)));
                    } else {
                        emit_add_imm(c, op.rn, op.rn, op.imm);
                    }
                }
                emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
                uint32_t b_w2_join = cur_pos(c);
                emit(c, B_OP);
                add_fixup(c, b_w2_join, 1, FIX_LOCAL_HOT, 0, join_w, 0);
                patch_branch_word(&cur_buf(c)->data[to_w2_miss], (int64_t)cur_pos(c) - (int64_t)to_w2_miss);
            }

            if (addr != (int)HV_SCR0) emit(c, MOV_X(HV_SCR0, addr));
            int32_t tlb = emit_tlb_slot(c, HV_SCR1, HV_SCR2, HV_SCR0, 0);
            emit(c, LDP_X_S(HV_SCR2, HV_SCR1, HV_SCR1, tlb)); /* x15 = tag, x13 = addend */
            if (op.store) {
                emit(c, 0x37000040u | HV_SCR2); /* tbnz w15, #0, .+8 (preserve NZCV) */
                uint32_t b_m0 = cur_pos(c);
                emit(c, B_OP);
                add_fixup(c, b_m0, 1, FIX_LOCAL_COLD, 0, cold_at, 0);
            } else {
                /* Normalize RO tag (page_va - 16) to (page_va - 15) so off=0x3ff0 matches hv_tlb_refill! */
                emit(c, ORR_X_IMM1(HV_SCR2, HV_SCR2));
            }
            emit(c, SUB_X(HV_SCR2, HV_SCR0, HV_SCR2));
            if (op.align && op.bytes > 1) {
                uint32_t k = (uint32_t)__builtin_ctz(op.bytes);
                emit(c, 0xd1000000u | (HV_TLB_ADJ << 10) | (HV_SCR2 << 5) | HV_SCR2);
                emit(c, 0x92400000u | (50u << 16) | ((49u + k) << 10) | (HV_SCR2 << 5) | HV_SCR2);
            } else {
                if (op.bytes > HV_TLB_ADJ + 1u)
                    emit_add_imm(c, HV_SCR2, HV_SCR2, (int64_t)op.bytes - 1 - HV_TLB_ADJ);
                emit(c, UBFM_X(HV_SCR2, HV_SCR2, HV_TLB_PAGE_BITS, 63));
            }
            uint32_t b_m1 = cur_pos(c);
            emit(c, CBNZ_X(HV_SCR2));
            add_fixup(c, b_m1, 1, FIX_LOCAL_COLD, 0, cold_at, 0);
            if (!reg_offset) {
                emit(c, ADD_LSL(HV_SCR0, HV_SCR0, HV_SCR1, 0));
            }
            /* Reload stolen Rt/Rt2 into HV_SCR2 (x15) for stores after TLB check finishes using x15! */
            if (rt_stolen && !plain_load) emit(c, LDR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
            if (rt2_stolen && !plain_load && op.rt2 != op.rt) emit(c, LDR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
            emit(c, out);
            if (op.load && !rmw) {
                if (rt_stolen) emit(c, STR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
                if (rt2_stolen) emit(c, STR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
            }
            if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) {
                if (base_stolen && !sp_base) {
                    emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(op.rn)));
                    emit_add_imm(c, HV_SCR2, HV_SCR2, op.imm);
                    emit(c, STR_X(HV_SCR2, HV_HOST_CPU, slot_of(op.rn)));
                } else {
                    emit_add_imm(c, op.rn, op.rn, op.imm);
                }
            }
            /* Restore pinned x13 = cpu->win_base before rejoining hot stream! */
            emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
            uint32_t b_join = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_join, 1, FIX_LOCAL_HOT, 0, join_w, 0);
            c->in_cold = prev_c;
        }

        uint32_t rfl = (want_pin == 2 ? HV_AOT_SLOW_RELOAD_KWIN : HV_AOT_SLOW_RELOAD_WIN) |
                       HV_AOT_SLOW_WIN_CHECK | (proved ? HV_AOT_SLOW_PROVED : 0u);
        if (can_cold_swtlb) {
            uint32_t align_bit = (op.align && op.bytes > 1) ? (1u << 10) : 0u;
            rfl |= HV_AOT_SLOW_CAN_REFILL | (1u << 9) | align_bit | (op.store ? 1u : 0u) | ((op.bytes - 1u) << 3);
        }
        uint32_t sm_idx = add_slow_mem(c, ret_w, retry_w, join_w, fault_w, pc, insn, rfl);

        /* If we consumed an earlier instruction's window proof:
           - Adjacent proved accesses are drained in-place by hv_aot_slow_mem_c (zero exits).
           - Non-adjacent proved accesses mark the proving instruction HV_AOT_SLOW_EXIT_AFTER. */
        if (proved && proved_by_sm >= 0) {
            uint64_t expected_adj_pc = c->cur->sm[proved_by_sm].guest_pc +
                                       4ull * (uint64_t)(sm_idx - (uint32_t)proved_by_sm);
            if (expected_adj_pc == pc)
                c->cur->sm[proved_by_sm].rflags |= HV_AOT_SLOW_HAS_ADJ_PROVED;
            else
                c->cur->sm[proved_by_sm].rflags |= HV_AOT_SLOW_EXIT_AFTER;
        }

        /* Establish or update window proof for op.rn.
           For EL0 win1, restrict proofs to SP (x31) ONLY so x0..x30 (including JSC's x29 cfr!)
           safely take the cold inline SW-TLB fast path with ZERO HV_AOT_SLOW_EXIT_AFTER exits! */
        int kills_rn = (op.load && !op.vec && (op.rt == op.rn || (pair && op.rt2 == op.rn))) ||
                       (rmw && (op.rs == op.rn || op.rt == op.rn));
        int allow_prove = win_use_el1;
        if (!proved && allow_prove && !literal && !vec_kind && !kills_rn &&
            (op.mode == HV_ADDR_BASE || op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST)) {
            int64_t poff = (op.mode == HV_ADDR_PRE) ? 0 : (op.mode == HV_ADDR_POST) ? op.imm : -op.imm;
            if (poff >= -16000 && poff <= 16000) {
                c->win_ok_mask |= 1u << op.rn;
                c->win_ok_lo[op.rn] = (int16_t)poff;
                c->win_ok_hi[op.rn] = (int16_t)poff;
                c->win_ok_sm[op.rn] = (int32_t)sm_idx;
            }
        } else if (proved && (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST)) {
            int64_t nlo = (int64_t)c->win_ok_lo[op.rn] + op.imm;
            int64_t nhi = (int64_t)c->win_ok_hi[op.rn] + op.imm;
            if (nlo >= -16000 && nhi <= 16000) {
                c->win_ok_lo[op.rn] = (int16_t)nlo;
                c->win_ok_hi[op.rn] = (int16_t)nhi;
            } else {
                c->win_ok_mask &= ~(1u << op.rn);
            }
        } else if (!proved && (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST)) {
            c->win_ok_mask &= ~(1u << op.rn);
        }
        if ((op.load || rmw) && !op.vec) {
            if (op.rt < 31) c->win_ok_mask &= ~(1u << op.rt);
            if (pair && op.rt2 < 31) c->win_ok_mask &= ~(1u << op.rt2);
            if (rmw && op.rs < 31) c->win_ok_mask &= ~(1u << op.rs);
        }
        if (vec_kind && op.rn < 31) c->win_ok_mask &= ~(1u << op.rn);
        return;
    }

    /* ---- Mode 0: Inline Software-TLB Fast Path (--mem=swtlb, or win1 fallback for stolen RMW/pair) ---- */
    reset_win_state(c);
    uint32_t retry_w = cur_pos(c);
    uint32_t ret_w = 0;
    uint32_t cold_at = emit_cold_slow_mem_stub(c, &ret_w);

    int addr = direct ? (int)op.rn : (int)HV_SCR0;
    if (literal) {
        emit_va_imm64(c, HV_SCR0, pc + (uint64_t)op.imm);
    } else if (sp_base && (op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE) && op.imm != 0) {
        emit_add_imm(c, HV_SCR0, 31, op.imm);
    } else if (sp_base && op.mode == HV_ADDR_REG) {
        int rm = op.rm;
        if (is_stolen(rm)) {
            emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, slot_of(rm)));
            rm = HV_SCR1;
        }
        emit(c, ADD_EXT(HV_SCR0, 31, rm, op.ext, op.shift));
    } else if (!direct) {
        int base = op.rn;
        if (base_stolen) {
            emit(c, sp_base ? ADD_SP_TO(HV_SCR0) : LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(op.rn)));
            base = HV_SCR0;
        }
        if (op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE) {
            emit_add_imm(c, HV_SCR0, base, op.imm);
        } else if (op.mode == HV_ADDR_REG) {
            int rm = op.rm;
            if (is_stolen(rm)) {
                emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, slot_of(rm)));
                rm = HV_SCR1;
            }
            emit(c, ADD_EXT(HV_SCR0, base, rm, op.ext, op.shift));
        } else if (base != (int)HV_SCR0) {
            emit(c, MOV_X(HV_SCR0, base));
        }
    }

    int32_t tlb_off = emit_tlb_slot(c, HV_SCR1, HV_SCR2, addr, el_idx);
    emit(c, LDP_X_S(HV_SCR2, HV_SCR1, HV_SCR1, tlb_off)); /* x15 = tag, x13 = addend */

    /* Ensure guest VA is in x12 if cold slow_mem runs via hv_tlb_refill(cpu, x12, rflags). */
    int need_addr_in_x12 = (addr != (int)HV_SCR0);
    if (need_addr_in_x12) {
        /* Emit a tiny 1-word cold preamble `mov x12, addr` before str x30; bl __aot_slow_mem
           ONLY when addr != x12, keeping the hot path 100% untouched! */
        int prev = c->in_cold;
        c->in_cold = 1;
        uint32_t pre_at = cur_pos(c);
        emit(c, MOV_X(HV_SCR0, addr));
        uint32_t b_stub = cur_pos(c);
        emit(c, B_OP);
        patch_branch_word(&cur_buf(c)->data[b_stub], (int64_t)cold_at - (int64_t)b_stub);
        cold_at = pre_at;
        c->in_cold = prev;
    }

    if (op.store) {
        /* Guard against TBZ ±32 KB range on huge pages (>1024 insns): use TBNZ +8; B cold if large. */
        if (c->cur->ninsns <= 768u) {
            uint32_t tbz_at = cur_pos(c);
            emit(c, TBZ_X(HV_SCR2, 0));
            add_fixup(c, tbz_at, 0, FIX_LOCAL_COLD, 0, cold_at, 0);
        } else {
            emit(c, TBNZ_X(HV_SCR2, 0) | (2u << 5));
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, cold_at, 0);
        }
    } else if (op.align && op.bytes > 1) {
        emit(c, ORR_X_IMM1(HV_SCR2, HV_SCR2));
    }

    emit(c, SUB_X(HV_SCR2, addr, HV_SCR2));
    if (op.align && op.bytes > 1) {
        uint32_t k = (uint32_t)__builtin_ctz(op.bytes);
        emit(c, 0xd1000000u | (HV_TLB_ADJ << 10) | (HV_SCR2 << 5) | HV_SCR2);
        emit(c, 0x92400000u | (50u << 16) | ((49u + k) << 10) | (HV_SCR2 << 5) | HV_SCR2);
    } else {
        if (op.bytes > HV_TLB_ADJ + 1u) emit_add_imm(c, HV_SCR2, HV_SCR2, (int64_t)op.bytes - 1 - HV_TLB_ADJ);
        emit(c, UBFM_X(HV_SCR2, HV_SCR2, HV_TLB_PAGE_BITS, 63));
    }
    uint32_t cbnz_at = cur_pos(c);
    emit(c, CBNZ_X(HV_SCR2));
    add_fixup(c, cbnz_at, 0, FIX_LOCAL_COLD, 0, cold_at, 0);

    int host_reg = HV_SCR0;
    if (!reg_offset) emit(c, ADD_LSL(HV_SCR0, addr, HV_SCR1, 0));

    int rt = op.rt, rt2 = op.rt2, rs = op.rs;
    int rt_stolen = !op.vec && is_stolen(op.rt);
    int rt2_stolen = pair && !op.vec && is_stolen(op.rt2);
    int rs_stolen = rmw && is_stolen(op.rs);
    if (reg_offset) {
        if (rt_stolen) rt = HV_SCR2;
    } else if (rmw) {
        if (rs_stolen) rs = HV_SCR1;
        if (rt_stolen) rt = (op.rt == op.rs) ? (int)HV_SCR1 : (int)HV_SCR2;
    } else {
        if (rt_stolen) rt = HV_SCR1;
        if (rt2_stolen) rt2 = (op.rt2 == op.rt) ? (int)HV_SCR1 : (int)HV_SCR2;
    }
    if (rs_stolen) emit(c, LDR_X(rs, HV_HOST_CPU, slot_of(op.rs)));
    int plain_load = op.load && !rmw;
    if (rt_stolen && !plain_load && !(rmw && rs_stolen && rt == rs)) emit(c, LDR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
    if (rt2_stolen && rt2 != rt && !plain_load) emit(c, LDR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));

    uint32_t out;
    switch (op.kind) {
    case HV_MEM_PAIR: {
        uint32_t opc = op.vec ? op.size - 2u : (op.sign ? 1u : op.size == 3 ? 2u : 0u);
        out = (opc << 30) | 0x29000000u | ((uint32_t)op.vec << 26) | ((uint32_t)op.load << 22) |
              ((uint32_t)rt2 << 10) | ((uint32_t)host_reg << 5) | (uint32_t)rt;
        break;
    }
    case HV_MEM_SINGLE:
    case HV_MEM_LITERAL:
    case HV_MEM_LDRA: {
        uint32_t size = op.vec ? (op.size == 4 ? 0u : (uint32_t)op.size) : (uint32_t)op.size;
        uint32_t opc = op.vec ? ((op.size == 4 ? 2u : 0u) | (uint32_t)op.load)
                              : (op.store ? 0u : op.sign == 64 ? 2u : op.sign == 32 ? 3u : 1u);
        out = (size << 30) | 0x38206800u | ((uint32_t)op.vec << 26) | (opc << 22) |
              (HV_SCR1 << 16) | ((uint32_t)addr << 5) | (uint32_t)rt;
        break;
    }
    case HV_MEM_VEC_MULTI:
    case HV_MEM_VEC_SINGLE:
        out = (insn & ~(1u << 23) & ~(0x1fu << 16) & ~(0x1fu << 5)) | ((uint32_t)host_reg << 5);
        break;
    default:
        out = (insn & ~(0x1fu << 5) & ~0x1fu) | ((uint32_t)host_reg << 5) | (uint32_t)rt;
        if ((insn & 0x3f200c00u) == 0x19000000u) out &= ~(0x1ffu << 12);
        if (rmw) out = (out & ~(0x1fu << 16)) | ((uint32_t)rs << 16);
        break;
    }
    uint32_t fault_w = cur_pos(c);
    emit(c, out);

    if (rmw) {
        if (rs_stolen && op.kind == HV_MEM_CAS) emit(c, STR_X(rs, HV_HOST_CPU, slot_of(op.rs)));
        if (rt_stolen && op.kind == HV_MEM_ATOMIC) emit(c, STR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
    } else if (op.load) {
        if (rt_stolen) emit(c, STR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
        if (rt2_stolen) emit(c, STR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
    }

    if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) {
        int b = op.rn;
        if (base_stolen && !sp_base) {
            emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, slot_of(op.rn)));
            b = HV_SCR1;
        }
        if (vec_kind && op.rm != 31) {
            int rm = op.rm;
            if (is_stolen(rm)) {
                emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(rm)));
                rm = HV_SCR2;
            }
            emit(c, sp_base ? ADD_EXT(31, 31, rm, 3, 0) : ADD_LSL(b, b, rm, 0));
        } else {
            emit_add_imm(c, b, b, op.imm);
        }
        if (base_stolen && !sp_base) emit(c, STR_X(HV_SCR1, HV_HOST_CPU, slot_of(op.rn)));
    }
    if (is_el0_win1(c)) emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));

    uint32_t join_w = cur_pos(c);
    int can_refill = (op.bytes <= 64u);
    uint32_t align_bit = (op.align && op.bytes > 1u) ? (1u << 10) : 0u;
    uint32_t rflags = (is_el0_win1(c) ? HV_AOT_SLOW_RELOAD_WIN : 0u) |
                      (can_refill ? (HV_AOT_SLOW_CAN_REFILL | (1u << 9) | align_bit) : 0u) |
                      (op.store ? 1u : 0u) | ((uint32_t)el_idx << 1) | ((op.bytes - 1u) << 3);
    add_slow_mem(c, ret_w, retry_w, join_w, fault_w, pc, insn, rflags);
}

/* Record { ret_va ^ ret_salt, x30(H) } into cpu->ret_tab[flags][hash(ret_va)] and set guest x30 = ret_va. */
static void emit_ret_tab_push(Compiler *c, uint64_t ret_va, int preserve_x15) {
    uint32_t flags = c->cur->flags;
    uint32_t salt_off = HV_CPU_RET_SALT(flags & HV_BLOCK_EL1);

    if (c->pic_mode) {
        uint32_t tab = HV_CPU_RET_TAB + (flags & (HV_IJC_TABLES - 1u)) * HV_RET_TAB_BYTES;
        emit(c, STR_X(30, HV_HOST_CPU, HV_CPU_SPILL(0)));
        emit_mov_imm64(c, 30, ret_va);
        emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_AOT_SLIDE));
        emit(c, ADD_LSL(30, 30, HV_SCR0, 0));
        emit(c, 0x91400000u | ((tab >> 12) << 10) | (HV_HOST_CPU << 5) | HV_SCR1);
        emit(c, UBFM_X(HV_SCR0, 30, 2, 2 + HV_RET_BITS - 1u));
        emit(c, ADD_LSL(HV_SCR1, HV_SCR1, HV_SCR0, 4));
        emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, salt_off));
        emit(c, EOR_X(HV_SCR0, HV_SCR0, 30));
        emit(c, STR_X(HV_SCR0, HV_SCR1, 0));
        emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_SPILL(0)));
        emit(c, STR_X(HV_SCR0, HV_SCR1, 8));
        return;
    }

    uint32_t off = HV_CPU_RET_TAB + (flags & (HV_IJC_TABLES - 1u)) * HV_RET_TAB_BYTES +
                   (((uint32_t)ret_va >> 2) & ((1u << HV_RET_BITS) - 1u)) * 16u;
    uint32_t hi = off >> 12, lo = off & 0xfffu;

    if (!preserve_x15) {
        int direct_stp = (lo <= 496u || lo >= 3584u);
        uint32_t plus1 = (direct_stp && lo >= 3584u) ? 1u : 0u;
        int32_t soff = direct_stp ? (lo <= 496u ? (int32_t)lo : (int32_t)lo - 4096) : 0;
        emit(c, 0x91400000u | ((hi + plus1) << 10) | (HV_HOST_CPU << 5) | HV_SCR1);
        if (!direct_stp && lo) emit(c, 0x91000000u | (lo << 10) | (HV_SCR1 << 5) | HV_SCR1);
        emit(c, MOV_X(HV_SCR2, 30));
        emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, salt_off));
        emit_mov_imm64(c, 30, ret_va);
        emit(c, EOR_X(HV_SCR0, HV_SCR0, 30));
        emit(c, STP_X_S(HV_SCR0, HV_SCR2, HV_SCR1, soff));
    } else {
        emit(c, 0x91400000u | (hi << 10) | (HV_HOST_CPU << 5) | HV_SCR1);
        emit(c, STR_X(30, HV_SCR1, lo + 8u));
        emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, salt_off));
        emit_mov_imm64(c, 30, ret_va);
        emit(c, EOR_X(HV_SCR0, HV_SCR0, 30));
        emit(c, STR_X(HV_SCR0, HV_SCR1, lo));
    }
}

static void aot_translate_branch(Compiler *c, uint32_t insn, uint64_t pc) {
    reset_win_state(c);
    uint32_t flags = c->cur->flags;

    if ((insn & 0x7c000000u) == 0x14000000u) { /* B, BL */
        int is_bl = (int)(insn >> 31);
        uint64_t target = pc + (uint64_t)(sext(insn & 0x3ffffffu, 26) << 2);
        int is_back = (target <= pc);
        uint32_t tp = 0, ti = 0;
        int in_mod = find_target_in_module(c, target, flags, &tp, &ti);

        if (!is_bl) {
            if (in_mod) {
                if (is_back) {
                    emit(c, LDR_W(HV_SCR2, HV_HOST_CPU, HV_CPU_EXIT_REQ));
                    uint32_t cbnz_at = cur_pos(c);
                    emit(c, CBNZ_W(HV_SCR2));
                    uint32_t ex_at = emit_cold_exit_stub(c, target);
                    add_fixup(c, cbnz_at, 0, FIX_LOCAL_COLD, 0, ex_at, 0);
                }
                uint32_t b_at = cur_pos(c);
                emit(c, B_OP);
                add_fixup(c, b_at, 0, FIX_GUEST_TARGET, tp, ti, 0);
            } else {
                uint32_t d_at = emit_cold_dispatch_stub_ex(c, target, is_back);
                uint32_t b_at = cur_pos(c);
                emit(c, B_OP);
                add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, d_at, 0);
            }
            return;
        }

        /* BL target: 1 hot word `bl .Lcall_tramp` pushes H = &.Lguest_va_<pc+4> onto host RSB! */
        int prev = c->in_cold;
        c->in_cold = 1;
        uint32_t tramp_at = cur_pos(c);
        emit_ret_tab_push(c, pc + 4u, 0);
        if (is_back) {
            emit(c, LDR_W(HV_SCR2, HV_HOST_CPU, HV_CPU_EXIT_REQ));
            uint32_t cbnz_at = cur_pos(c);
            emit(c, CBNZ_W(HV_SCR2));
            /* Backward BL interrupted by exit_req: exit with pc = target (x30 already = pc+4). */
            uint32_t b_go = cur_pos(c);
            emit(c, B_OP);
            patch_branch_word(&cur_buf(c)->data[cbnz_at], (int64_t)cur_pos(c) - (int64_t)cbnz_at);
            emit_va_imm64(c, HV_SCR2, target);
            uint32_t b_ex = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_ex, 1, FIX_ISLAND, 0, 0, ISLAND_OFF_EXIT);
            patch_branch_word(&cur_buf(c)->data[b_go], (int64_t)cur_pos(c) - (int64_t)b_go);
        }
        if (in_mod) {
            if (is_el0_win1(c)) emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 1, FIX_GUEST_TARGET, tp, ti, 0);
        } else {
            emit_va_imm64(c, HV_SCR2, target);
            emit_cold_branch_to_page_ijc_ex(c, is_back);
        }
        c->in_cold = prev;

        uint32_t bl_at = cur_pos(c);
        emit(c, BL_OP);
        add_fixup(c, bl_at, 0, FIX_LOCAL_COLD, 0, tramp_at, 0);
        emit_pic_restore_slide(c, pc + 4u);
        return;
    }

    /* Conditional branches: B.cond, CBZ/CBNZ, TBZ/TBNZ */
    int is_bcond = ((insn & 0xff000000u) == 0x54000000u);
    int is_tb = ((insn & 0x7e000000u) == 0x36000000u);
    uint64_t target;
    uint32_t bare;
    if (is_bcond) {
        target = pc + (uint64_t)(sext((insn >> 5) & 0x7ffffu, 19) << 2);
        uint32_t cond = insn & 0xfu;
        if (cond >= 14u) { /* AL / NV: unconditional */
            uint32_t tp = 0, ti = 0;
            int in_mod = find_target_in_module(c, target, flags, &tp, &ti);
            if (in_mod) {
                if (target <= pc) {
                    emit(c, LDR_W(HV_SCR2, HV_HOST_CPU, HV_CPU_EXIT_REQ));
                    uint32_t cbnz_at = cur_pos(c);
                    emit(c, CBNZ_W(HV_SCR2));
                    uint32_t ex_at = emit_cold_exit_stub(c, target);
                    add_fixup(c, cbnz_at, 0, FIX_LOCAL_COLD, 0, ex_at, 0);
                }
                uint32_t b_at = cur_pos(c);
                emit(c, B_OP);
                add_fixup(c, b_at, 0, FIX_GUEST_TARGET, tp, ti, 0);
            } else {
                uint32_t d_at = emit_cold_dispatch_stub_ex(c, target, target <= pc);
                uint32_t b_at = cur_pos(c);
                emit(c, B_OP);
                add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, d_at, 0);
            }
            return;
        }
        bare = 0x54000000u | cond;
    } else {
        target = pc + (uint64_t)(is_tb ? (sext((insn >> 5) & 0x3fffu, 14) << 2)
                                       : (sext((insn >> 5) & 0x7ffffu, 19) << 2));
        bare = is_tb ? (insn & ~(0x3fffu << 5)) : (insn & ~(0x7ffffu << 5));
        int rt = (int)(insn & 0x1fu);
        if (is_stolen(rt)) {
            emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt)));
            bare = (bare & ~0x1fu) | HV_SCR0;
        }
    }

    int is_back = (target <= pc);
    uint32_t tp = 0, ti = 0;
    int in_mod = find_target_in_module(c, target, flags, &tp, &ti);

    /* Emit hoisted exit_req check ONLY on backward branches (never on forward branches!). */
    if (is_back) {
        emit(c, LDR_W(HV_SCR2, HV_HOST_CPU, HV_CPU_EXIT_REQ));
        uint32_t cbnz_req = cur_pos(c);
        emit(c, CBNZ_W(HV_SCR2));

        int prev = c->in_cold;
        c->in_cold = 1;
        uint32_t hoist_at = cur_pos(c);
        uint32_t retest = cur_pos(c);
        emit(c, bare);
        /* Not taken: exit with pc = pc + 4 */
        emit_va_imm64(c, HV_SCR2, pc + 4u);
        uint32_t b_ex1 = cur_pos(c);
        emit(c, B_OP);
        add_fixup(c, b_ex1, 1, FIX_ISLAND, 0, 0, ISLAND_OFF_EXIT);
        /* Taken: exit with pc = target */
        patch_branch_word(&cur_buf(c)->data[retest], (int64_t)cur_pos(c) - (int64_t)retest);
        emit_va_imm64(c, HV_SCR2, target);
        uint32_t b_ex2 = cur_pos(c);
        emit(c, B_OP);
        add_fixup(c, b_ex2, 1, FIX_ISLAND, 0, 0, ISLAND_OFF_EXIT);
        c->in_cold = prev;
        add_fixup(c, cbnz_req, 0, FIX_LOCAL_COLD, 0, hoist_at, 0);
    }

    if (in_mod) {
        /* For TBZ/TBNZ to another page or far offset, invert to 2-word `TBNZ .+8; B target` so ±128 MB works. */
        int same_page = (tp == (uint32_t)(c->cur - c->pages));
        int64_t idiff = (int64_t)ti - (int64_t)c->cur_i;
        int tb_far = is_tb && (!same_page || idiff < -500 || idiff > 500);
        int cond_far = !is_tb && !same_page; /* route cross-page B.cond/CBZ via 1-word cold veneer if needed */
        if (tb_far) {
            uint32_t inv = invert_cond_branch(bare);
            patch_branch_word(&inv, 2);
            emit(c, inv);
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_GUEST_TARGET, tp, ti, 0);
        } else if (cond_far) {
            int prev = c->in_cold;
            c->in_cold = 1;
            uint32_t ven_at = cur_pos(c);
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 1, FIX_GUEST_TARGET, tp, ti, 0);
            c->in_cold = prev;
            uint32_t br_at = cur_pos(c);
            emit(c, bare);
            add_fixup(c, br_at, 0, FIX_LOCAL_COLD, 0, ven_at, 0);
        } else {
            uint32_t br_at = cur_pos(c);
            emit(c, bare);
            add_fixup(c, br_at, 0, FIX_GUEST_TARGET, tp, ti, 0);
        }
    } else {
        uint32_t d_at = emit_cold_dispatch_stub_ex(c, target, is_back);
        if (is_tb && c->cur->ninsns > 768u) {
            uint32_t inv = invert_cond_branch(bare);
            patch_branch_word(&inv, 2);
            emit(c, inv);
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, d_at, 0);
        } else {
            uint32_t br_at = cur_pos(c);
            emit(c, bare);
            add_fixup(c, br_at, 0, FIX_LOCAL_COLD, 0, d_at, 0);
        }
    }
}

static void aot_translate_branch_reg(Compiler *c, uint32_t insn, uint64_t pc) {
    reset_win_state(c);
    uint32_t opc = (insn >> 21) & 3u;
    int rn = (int)((insn >> 5) & 0x1fu);
    if (opc == 2u && ((insn >> 11) & 0x1fu) == 1u) rn = 30; /* RETAA / RETAB */

    /* RET x30: probe ret_tab -> hardware RSB `ret x15`, miss -> IJC/aot_dispatch.
       Backward branches and indirect calls already check exit_req, so omitting the
       exit_req load on RET saves 2 hot words + 1 cache-line load per return. */
    if (opc == 2u && rn == 30) {
        uint32_t flags = c->cur->flags;
        uint32_t tab = HV_CPU_RET_TAB + (flags & (HV_IJC_TABLES - 1u)) * HV_RET_TAB_BYTES;
        uint32_t salt_off = HV_CPU_RET_SALT(flags & HV_BLOCK_EL1);

        emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, salt_off));
        emit(c, 0x91400000u | ((tab >> 12) << 10) | (HV_HOST_CPU << 5) | HV_SCR1);
        emit(c, UBFM_X(HV_SCR0, 30, 2, 2 + HV_RET_BITS - 1u));
        emit(c, EOR_X(HV_SCR2, HV_SCR2, 30));
        emit(c, ADD_LSL(HV_SCR1, HV_SCR1, HV_SCR0, 4));
        emit(c, LDP_X(HV_SCR0, HV_SCR1, HV_SCR1, 0));
        emit(c, EOR_X(HV_SCR0, HV_SCR0, HV_SCR2));
        uint32_t to_miss = cur_pos(c);
        emit(c, CBNZ_X(HV_SCR0));
        if (c->mem_mode == HV_AOT_MEM_WIN1 && !(flags & HV_BLOCK_EL1)) {
            emit(c, MOV_X(HV_SCR2, HV_SCR1));
            emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
            emit(c, RET_X(HV_SCR2));
        } else {
            emit(c, RET_X(HV_SCR1));
        }

        int prev = c->in_cold;
        c->in_cold = 1;
        uint32_t miss_at = cur_pos(c);
        emit(c, MOV_X(HV_SCR2, 30));
        emit_ijc_dispatch(c, 0);
        c->in_cold = prev;

        add_fixup(c, to_miss, 0, FIX_LOCAL_COLD, 0, miss_at, 0);
        return;
    }

    /* JSC LLInt direct host jump table: 1 hot word `b L_aot_llint_stub` replaces 18-word IJC probe
       on every BR x17 bytecode dispatch inside [llint_lo, llint_hi), keeping x13=win_base pinned! */
    if (opc == 0u && rn == 17 && c->has_llint_table && !c->pic_mode &&
        !(c->cur->flags & HV_BLOCK_EL1) && !c->cur->is_multi_hash &&
        pc >= c->llint_lo && pc < c->llint_hi) {
        uint32_t b_at = cur_pos(c);
        emit(c, B_OP);
        add_fixup(c, b_at, 0, FIX_LLINT_STUB, 0, 0, 0);
        c->llint_br_hooks++;
        return;
    }

    /* BR / BLR / RET xN (N != 30): load target VA into x15. */
    if (rn == 31) emit(c, 0xd2800000u | HV_SCR2);
    else if (is_stolen(rn)) emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(rn)));
    else emit(c, MOV_X(HV_SCR2, rn));

    if (opc == 1u) {
        /* BLR: push H = &.Lguest_va_<pc+4> onto host RSB via cold trampoline while preserving x15! */
        int prev = c->in_cold;
        c->in_cold = 1;
        uint32_t tramp_at = cur_pos(c);
        emit_ret_tab_push(c, pc + 4u, 1);
        emit_ijc_dispatch(c, 1);
        c->in_cold = prev;

        uint32_t bl_at = cur_pos(c);
        emit(c, BL_OP);
        add_fixup(c, bl_at, 0, FIX_LOCAL_COLD, 0, tramp_at, 0);
        emit_pic_restore_slide(c, pc + 4u);
        return;
    }

    emit_ijc_dispatch(c, 1);
}

#define SR(op0, op1, crn, crm, op2) (((op0) << 14) | ((op1) << 11) | ((crn) << 7) | ((crm) << 3) | (op2))

static void emit_load_cpu_field(Compiler *c, int rt, uint32_t off) {
    if (rt == 31) return;
    if (!is_stolen(rt)) {
        emit(c, LDR_X(rt, HV_HOST_CPU, off));
    } else {
        emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, off));
        emit(c, STR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt)));
    }
    if (rt < 31) c->win_ok_mask &= ~(1u << rt);
}

static void emit_store_cpu_field(Compiler *c, int rt, uint32_t off) {
    if (!is_stolen(rt)) {
        emit(c, STR_X(rt, HV_HOST_CPU, off));
    } else {
        emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt)));
        emit(c, STR_X(HV_SCR0, HV_HOST_CPU, off));
    }
}

static int aot_translate_sysreg_inline(Compiler *c, uint32_t insn) {
    int el1 = (c->cur->flags & HV_BLOCK_EL1) != 0;
    int spx = el1 && (c->cur->flags & HV_BLOCK_SPX) != 0;
    int fp_ok = !(c->cur->flags & HV_BLOCK_FPOFF);
    int imm_form = (((insn >> 19) & 3u) == 0u);

    if (imm_form) {
        if (!el1) return 0;
        uint32_t field = (((insn >> 16) & 7u) << 3) | ((insn >> 5) & 7u);
        uint32_t imm = (insn >> 8) & 0xfu;
        if (field == 036u || field == 037u) { /* MSR DAIFSet / DAIFClr */
            reset_win_state(c);
            emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_DAIF));
            emit(c, 0xd2800000u | ((imm << 6) << 5) | HV_SCR1); /* movz x13, #(imm<<6) */
            emit(c, (field == 036u ? 0xaa000000u : 0x8a200000u) | (HV_SCR1 << 16) | (HV_SCR0 << 5) | HV_SCR0);
            emit(c, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_DAIF));
            if (field == 037u && (imm & 3u)) {
                emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_LINES_PTR));
                if ((imm & 3u) == 2u) {
                    emit(c, 0xb9400000u | (HV_SCR1 << 5) | HV_SCR1); /* ldr w13, [x13, #0] */
                    uint32_t br = cur_pos(c);
                    emit(c, CBNZ_W(HV_SCR1));
                    uint32_t ex = emit_cold_exit_stub(c, c->cur_pc + 4u);
                    add_fixup(c, br, 0, FIX_LOCAL_COLD, 0, ex, 0);
                } else {
                    emit(c, LDR_X(HV_SCR1, HV_SCR1, 0));
                    uint32_t br = cur_pos(c);
                    emit(c, CBNZ_X(HV_SCR1));
                    uint32_t ex = emit_cold_exit_stub(c, c->cur_pc + 4u);
                    add_fixup(c, br, 0, FIX_LOCAL_COLD, 0, ex, 0);
                }
            }
            return 1;
        }
        if (field == 003u) { /* MSR UAO, #imm */
            emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_PSTATE_EXTRA));
            emit(c, ((imm & 1u) ? 0xb2690000u : 0x9268f800u) | (HV_SCR2 << 5) | HV_SCR2);
            emit(c, STR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_PSTATE_EXTRA));
            return 1;
        }
        if (field == 005u || field == 004u) { /* MSR SPSel / MSR PAN */
            uint32_t flags = c->cur->flags;
            uint32_t bit = (field == 005u) ? HV_BLOCK_SPX : HV_BLOCK_PAN;
            uint32_t on = imm & 1u;
            if (!!(flags & bit) == on) return 1; /* already in this state: zero-cost no-op! */
            reset_win_state(c);
            if (field == 005u) {
                emit(c, ADD_SP_TO(HV_SCR0));
                emit(c, STR_X(HV_SCR0, HV_HOST_CPU, on ? HV_CPU_SP_EL0 : HV_CPU_SP_EL1));
                emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, on ? HV_CPU_SP_EL1 : HV_CPU_SP_EL0));
                emit(c, 0x9100001fu | (HV_SCR0 << 5)); /* mov sp, x12 */
                emit(c, (on ? 0x52800020u : 0x52800000u) | HV_SCR0);
                emit(c, 0xb9000000u | ((HV_CPU_SPSEL / 4u) << 10) | (HV_HOST_CPU << 5) | HV_SCR0);
            } else {
                emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_PSTATE_EXTRA));
                emit(c, 0xd2a00800u | HV_SCR1); /* movz x13, #0x40, lsl #16 (PAN) */
                emit(c, (on ? 0xaa000000u : 0x8a200000u) | (HV_SCR1 << 16) | (HV_SCR0 << 5) | HV_SCR0);
                emit(c, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_PSTATE_EXTRA));
            }
            uint32_t nflags = on ? (flags | bit) : (flags & ~bit);
            uint32_t tp = 0, ti = 0;
            if (find_target_in_module(c, c->cur_pc + 4u, nflags, &tp, &ti)) {
                uint32_t b_at = cur_pos(c);
                emit(c, B_OP);
                add_fixup(c, b_at, 0, FIX_GUEST_TARGET, tp, ti, 0);
            } else {
                uint32_t ex = emit_cold_exit_stub(c, c->cur_pc + 4u);
                uint32_t b_at = cur_pos(c);
                emit(c, B_OP);
                add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, ex, 0);
            }
            return 1;
        }
        return 0;
    }

    int read = (int)((insn >> 21) & 1u);
    int rt = (int)(insn & 0x1fu);
    uint32_t reg = (insn >> 5) & 0xffffu;

    switch (reg) {
    case SR(3, 3, 4, 2, 0): /* NZCV */
    case SR(3, 3, 4, 4, 1): /* FPSR */
        if (reg == SR(3, 3, 4, 4, 1) && !fp_ok) return 0;
        if (!is_stolen(rt)) {
            emit(c, insn);
        } else if (read) {
            emit(c, (insn & ~0x1fu) | HV_SCR0);
            emit(c, STR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt)));
        } else {
            emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt)));
            emit(c, (insn & ~0x1fu) | HV_SCR0);
        }
        if (read && rt < 31) c->win_ok_mask &= ~(1u << rt);
        return 1;
    case SR(3, 3, 4, 4, 0): /* FPCR */
        if (!fp_ok) return 0;
        if (read) {
            if (!is_stolen(rt)) emit(c, insn);
            else {
                emit(c, (insn & ~0x1fu) | HV_SCR0);
                emit(c, STR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt)));
            }
            if (rt < 31) c->win_ok_mask &= ~(1u << rt);
        } else {
            int from = is_stolen(rt) ? (int)HV_SCR2 : rt;
            if (from != rt) emit(c, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(rt)));
            emit(c, 0x92702800u | ((uint32_t)from << 5) | HV_SCR2);
            emit(c, (insn & ~0x1fu) | HV_SCR2);
        }
        return 1;
    case SR(3, 3, 13, 0, 2): /* TPIDR_EL0 */
        if (read) emit_load_cpu_field(c, rt, HV_CPU_TPIDR_EL0);
        else emit_store_cpu_field(c, rt, HV_CPU_TPIDR_EL0);
        return 1;
    case SR(3, 3, 13, 0, 3): /* TPIDRRO_EL0 */
        if (read) emit_load_cpu_field(c, rt, HV_CPU_TPIDRRO_EL0);
        else if (el1) emit_store_cpu_field(c, rt, HV_CPU_TPIDRRO_EL0);
        else return 0;
        return 1;
    case SR(3, 0, 13, 0, 4): if (!el1) return 0; if (read) emit_load_cpu_field(c, rt, HV_CPU_TPIDR_EL1); else emit_store_cpu_field(c, rt, HV_CPU_TPIDR_EL1); return 1;
    case SR(3, 0, 13, 0, 1): if (!el1) return 0; if (read) emit_load_cpu_field(c, rt, HV_CPU_CONTEXTIDR_EL1); else emit_store_cpu_field(c, rt, HV_CPU_CONTEXTIDR_EL1); return 1;
    case SR(3, 0, 4, 0, 1):  if (!el1) return 0; if (read) emit_load_cpu_field(c, rt, HV_CPU_ELR_EL1); else emit_store_cpu_field(c, rt, HV_CPU_ELR_EL1); return 1;
    case SR(3, 0, 4, 0, 0):  if (!el1) return 0; if (read) emit_load_cpu_field(c, rt, HV_CPU_SPSR_EL1); else emit_store_cpu_field(c, rt, HV_CPU_SPSR_EL1); return 1;
    case SR(3, 0, 5, 2, 0):  if (!el1) return 0; if (read) emit_load_cpu_field(c, rt, HV_CPU_ESR_EL1); else emit_store_cpu_field(c, rt, HV_CPU_ESR_EL1); return 1;
    case SR(3, 0, 6, 0, 0):  if (!el1) return 0; if (read) emit_load_cpu_field(c, rt, HV_CPU_FAR_EL1); else emit_store_cpu_field(c, rt, HV_CPU_FAR_EL1); return 1;
    case SR(3, 3, 4, 2, 1):  /* DAIF */
        if (!el1) return 0;
        if (read) { emit_load_cpu_field(c, rt, HV_CPU_DAIF); return 1; }
        reset_win_state(c);
        if (rt == 31) emit(c, 0xd2800000u | HV_SCR0);
        else if (is_stolen(rt)) emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt)));
        else emit(c, MOV_X(HV_SCR0, rt));
        emit(c, 0x92400000u | (58u << 16) | (3u << 10) | (HV_SCR0 << 5) | HV_SCR0); /* and x12, x12, #0x3c0 */
        emit(c, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_DAIF));
        emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_LINES_PTR));
        emit(c, LDR_X(HV_SCR1, HV_SCR1, 0));
        {
            uint32_t br = cur_pos(c);
            emit(c, CBNZ_X(HV_SCR1));
            uint32_t ex = emit_cold_exit_stub(c, c->cur_pc + 4u);
            add_fixup(c, br, 0, FIX_LOCAL_COLD, 0, ex, 0);
        }
        return 1;
    case SR(3, 0, 0, 0, 5):  if (!el1 || !read) return 0; emit_load_cpu_field(c, rt, HV_CPU_MPIDR); return 1;
    case SR(3, 3, 14, 3, 2): if (!el1 || !read) return 0; emit_load_cpu_field(c, rt, HV_CPU_CNTV_CVAL); return 1;
    case SR(3, 0, 4, 2, 0):  if (!el1 || !read) return 0; emit_const_to(c, rt, (uint64_t)spx); if (rt < 31) c->win_ok_mask &= ~(1u << rt); return 1;
    case SR(3, 0, 4, 2, 2):  if (!el1 || !read) return 0; emit_const_to(c, rt, 4u); if (rt < 31) c->win_ok_mask &= ~(1u << rt); return 1;
    case SR(3, 0, 4, 2, 3):  if (!el1 || !read) return 0; emit_const_to(c, rt, (c->cur->flags & HV_BLOCK_PAN) ? HV_PSTATE_PAN : 0u); if (rt < 31) c->win_ok_mask &= ~(1u << rt); return 1;
    case SR(3, 3, 0, 0, 7):  if (!read) return 0; emit_const_to(c, rt, 4u); if (rt < 31) c->win_ok_mask &= ~(1u << rt); return 1;
    case SR(3, 0, 0, 0, 0):  if (!el1 || !read) return 0; emit_const_to(c, rt, HV_MIDR); if (rt < 31) c->win_ok_mask &= ~(1u << rt); return 1;
    case SR(3, 0, 4, 1, 0):  /* SP_EL0 */
        if (!el1) return 0;
        if (spx) {
            if (read) emit_load_cpu_field(c, rt, HV_CPU_SP_EL0);
            else emit_store_cpu_field(c, rt, HV_CPU_SP_EL0);
        } else {
            if (read) {
                if (rt != 31) {
                    if (!is_stolen(rt)) emit(c, ADD_SP_TO(rt));
                    else { emit(c, ADD_SP_TO(HV_SCR0)); emit(c, STR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt))); }
                    c->win_ok_mask &= ~(1u << rt);
                }
            } else {
                if (rt == 31) { emit(c, 0xd2800000u | HV_SCR0); emit(c, 0x9100001fu | (HV_SCR0 << 5)); }
                else if (is_stolen(rt)) { emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt))); emit(c, 0x9100001fu | (HV_SCR0 << 5)); }
                else emit(c, 0x9100001fu | ((uint32_t)rt << 5));
                c->win_ok_mask &= ~(1u << 31);
            }
        }
        return 1;
    case SR(3, 0, 1, 0, 0):  /* SCTLR_EL1 (writes that only flip PAC bits stay inline) */
        if (!el1) return 0;
        if (read) { emit_load_cpu_field(c, rt, HV_CPU_SCTLR_EL1); return 1; }
        reset_win_state(c);
        {
            int r = rt;
            if (rt != 31 && is_stolen(rt)) { emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt))); r = HV_SCR0; }
            emit(c, 0xb2790400u | ((uint32_t)r << 5) | HV_SCR0); /* orr x12, r_or_xzr, #0x180 */
            emit(c, 0x927af800u | (HV_SCR0 << 5) | HV_SCR0);     /* and x12, x12, #~0x20 */
            emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_SCTLR_EL1));
            emit(c, EOR_X(HV_SCR1, HV_SCR1, HV_SCR0));
            emit(c, 0xd2800020u | HV_SCR2);                      /* movz x15, #1 */
            emit(c, 0xf2a06100u | HV_SCR2);                      /* movk x15, #0x0308, lsl #16 */
            emit(c, 0x8a000000u | (HV_SCR2 << 16) | (HV_SCR1 << 5) | HV_SCR1); /* and x13, x13, x15 */
            uint32_t br = cur_pos(c);
            emit(c, CBNZ_X(HV_SCR1));
            emit(c, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_SCTLR_EL1));
            uint32_t join_w = cur_pos(c);
            uint32_t h_at = emit_cold_helper_stub(c, join_w, c->cur_pc, insn, HV_OP_MSR, HV_AOT_HLP_EXIT_AFTER);
            add_fixup(c, br, 0, FIX_LOCAL_COLD, 0, h_at, 0);
        }
        return 1;
    case SR(3, 0, 2, 0, 0):  /* TTBR0_EL1 (unchanged writes stay inline; EL1 kernel writes resume in place) */
        if (!el1) return 0;
        if (read) { emit_load_cpu_field(c, rt, HV_CPU_TTBR0_EL1); return 1; }
        reset_win_state(c);
        {
            emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_TTBR0_EL1));
            if (rt != 31) {
                int r = rt;
                if (is_stolen(rt)) { emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, slot_of(rt))); r = HV_SCR1; }
                emit(c, EOR_X(HV_SCR0, HV_SCR0, r));
            }
            uint32_t br = cur_pos(c);
            emit(c, CBNZ_X(HV_SCR0));
            uint32_t join_w = cur_pos(c);
            uint32_t hfl = (((c->cur_pc >> 55) & 1u) != 0u) ? 0u : HV_AOT_HLP_EXIT_AFTER;
            uint32_t h_at = emit_cold_helper_stub(c, join_w, c->cur_pc, insn, HV_OP_MSR, hfl);
            add_fixup(c, br, 0, FIX_LOCAL_COLD, 0, h_at, 0);
        }
        return 1;
    case SR(3, 0, 2, 0, 1):  if (!el1 || !read) return 0; emit_load_cpu_field(c, rt, HV_CPU_TTBR1_EL1); return 1;
    case SR(3, 0, 2, 0, 2):  if (!el1 || !read) return 0; emit_load_cpu_field(c, rt, HV_CPU_TCR_EL1); return 1;
    case SR(3, 3, 14, 0, 2): /* CNTVCT_EL0 */
        if (!read) return 0;
        {
            /* Portable flagless Darwin commpage timebase read supporting all 4 Apple Silicon types:
               type 0 -> helper (mach_absolute_time), 1 -> ISB+CNTVCT_EL0, 2 -> CNTVCTSS_EL0, 3 -> S3_4_C15_C10_6. */
            uint32_t trap_b1 = ~0u;
            if (!el1) {
                emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_CNTKCTL_EL1));
                emit(c, 0x37080040u | HV_SCR0); /* tbnz w12, #1, .+8 (skip trap branch) */
                trap_b1 = cur_pos(c);
                emit(c, B_OP);
            }
            int r = (rt == 31 || is_stolen(rt)) ? (int)HV_SCR2 : rt;
            emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_COMMPAGE_TB));
            emit(c, 0x39402000u | (HV_SCR0 << 5) | HV_SCR2); /* ldrb w15, [x12, #8] (COMMPAGE_TIMEBASE_TYPE) */
            emit(c, 0x35000040u | HV_SCR2);                  /* cbnz w15, .+8 (skip type==0 trap) */
            uint32_t trap_b0 = cur_pos(c);
            emit(c, B_OP);
            /* Dispatch type 1 vs 2 vs 3 without touching NZCV flags. */
            emit(c, 0x37080080u | HV_SCR2);                  /* tbnz w15, #1, +16 (to type 2/3) */
            emit(c, 0xd5033fdfu);                            /* isb */
            emit(c, 0xd53be040u | (uint32_t)r);              /* mrs r, cntvct_el0 (type 1) */
            emit(c, B_OP | 5u);                              /* b +20 (to L_add) */
            emit(c, 0x36000060u | HV_SCR2);                  /* tbz w15, #0, +12 (to type 2) */
            emit(c, 0xd53cfac0u | (uint32_t)r);              /* mrs r, S3_4_C15_C10_6 (type 3, A15-A20) */
            emit(c, B_OP | 2u);                              /* b +8 (to L_add) */
            emit(c, 0xd53be0c0u | (uint32_t)r);              /* mrs r, cntvctss_el0 (type 2) */
            /* L_add: add commpage timebase offset and subtract guest cntvoff. */
            emit(c, LDR_X(HV_SCR0, HV_SCR0, 0));
            emit(c, ADD_LSL(r, r, HV_SCR0, 0));
            emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_CNTVOFF));
            emit(c, SUB_X(r, r, HV_SCR0));
            if (rt != 31 && is_stolen(rt)) emit(c, STR_X(r, HV_HOST_CPU, slot_of(rt)));
            if (rt < 31) c->win_ok_mask &= ~(1u << rt);
            if (!is_el0_win1(c)) c->pin_win = 0;
            uint32_t join_w = cur_pos(c);
            uint32_t h_at = emit_cold_helper_stub(c, join_w, c->cur_pc, insn, HV_OP_MRS, 0u);
            if (trap_b1 != ~0u) add_fixup(c, trap_b1, 0, FIX_LOCAL_COLD, 0, h_at, 0);
            add_fixup(c, trap_b0, 0, FIX_LOCAL_COLD, 0, h_at, 0);
        }
        return 1;
    default: return 0;
    }
}

static int is_fp_insn(uint32_t insn) {
    uint32_t op0 = (insn >> 25) & 0xfu;
    if ((op0 & 0x7u) == 0x7u) return 1;
    if ((op0 & 0x5u) == 0x4u && ((insn >> 26) & 1u)) return 1;
    return 0;
}

static void aot_translate_insn(Compiler *c, uint32_t insn, uint64_t pc) {
    HvInsnKind kind = hv_classify(insn);
    if ((c->cur->flags & HV_BLOCK_FPOFF) && kind != HV_INSN_UNDEFINED && is_fp_insn(insn)) {
        reset_win_state(c);
        uint32_t join_w = cur_pos(c) + 1u;
        uint32_t h_at = emit_cold_helper_stub(c, join_w, pc, insn, HV_OP_FPTRAP, HV_AOT_HLP_EXIT_AFTER);
        uint32_t b_at = cur_pos(c);
        emit(c, B_OP);
        add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
        return;
    }

    switch (kind) {
    case HV_INSN_COPY:
        aot_translate_copy(c, insn);
        return;
    case HV_INSN_PCREL:
        aot_translate_pcrel(c, insn, pc);
        return;
    case HV_INSN_BRANCH:
        aot_translate_branch(c, insn, pc);
        return;
    case HV_INSN_BRANCH_REG:
        aot_translate_branch_reg(c, insn, pc);
        return;
    case HV_INSN_PAC:
        aot_translate_pac(c, insn);
        return;
    case HV_INSN_PREFETCH:
        return;
    case HV_INSN_LOAD_LITERAL:
    case HV_INSN_MEMORY:
        aot_translate_mem(c, insn, pc);
        return;
    case HV_INSN_BARRIER: {
        uint32_t op2 = (insn >> 5) & 7u;
        if (op2 == 2u) { /* CLREX */
            emit(c, 0x9280000fu); /* movn x15, #0 */
            emit(c, STR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_EXCL_ADDR));
            return;
        }
        if (op2 == 6u) { /* ISB: check exit_req, continue */
            reset_win_state(c);
            emit(c, LDR_W(HV_SCR2, HV_HOST_CPU, HV_CPU_EXIT_REQ));
            uint32_t cbnz_at = cur_pos(c);
            emit(c, CBNZ_W(HV_SCR2));
            uint32_t ex_at = emit_cold_exit_stub(c, pc + 4u);
            add_fixup(c, cbnz_at, 0, FIX_LOCAL_COLD, 0, ex_at, 0);
            return;
        }
        emit(c, insn); /* DSB, DMB, SB */
        return;
    }
    case HV_INSN_SYSREG:
        if (aot_translate_sysreg_inline(c, insn)) return;
        reset_win_state(c);
        {
            int is_mrs = (((insn >> 21) & 1u) && ((insn >> 19) & 3u));
            uint32_t op = is_mrs ? HV_OP_MRS : HV_OP_MSR;
            uint32_t hflags = is_mrs ? 0u : HV_AOT_HLP_EXIT_AFTER;
            uint32_t join_w = cur_pos(c) + 1u;
            uint32_t h_at = emit_cold_helper_stub(c, join_w, pc, insn, op, hflags);
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
        }
        return;
    case HV_INSN_SYS:
        reset_win_state(c);
        if ((insn & 0xffffffe0u) == 0xd50b7420u) {
            /* Inline DC ZVA (64-byte zero via SW-TLB write check; miss/code-page/MMIO -> HV_OP_SYS). */
            int rt = (int)(insn & 0x1fu);
            if (rt == 31) emit(c, 0xd2800000u | HV_SCR0);
            else if (is_stolen(rt)) emit(c, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt)));
            else emit(c, MOV_X(HV_SCR0, rt));
            emit(c, 0x92400000u | (58u << 16) | (57u << 10) | (HV_SCR0 << 5) | HV_SCR0); /* and x12, x12, #~63 */
            int el_idx = !(c->cur->flags & HV_BLOCK_EL1) ? 0 : (c->cur->flags & HV_BLOCK_PAN) ? 2 : 1;
            int32_t tlb = emit_tlb_slot(c, HV_SCR1, HV_SCR2, HV_SCR0, el_idx);
            emit(c, LDP_X_S(HV_SCR2, HV_SCR1, HV_SCR1, tlb)); /* x15=tag, x13=addend */
            emit(c, 0x37000040u | HV_SCR2); /* tbnz w15, #0, .+8 (skip cold B, preserves NZCV) */
            uint32_t miss1 = cur_pos(c);
            emit(c, B_OP);
            emit(c, SUB_X(HV_SCR2, HV_SCR0, HV_SCR2));
            emit(c, UBFM_X(HV_SCR2, HV_SCR2, HV_TLB_PAGE_BITS, 63));
            uint32_t cbnz_at = cur_pos(c);
            emit(c, CBNZ_X(HV_SCR2));
            emit(c, ADD_LSL(HV_SCR0, HV_SCR0, HV_SCR1, 0));
            emit(c, 0xd50b7420u | HV_SCR0); /* dc zva, x12 */
            if (is_el0_win1(c)) emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
            uint32_t join_w = cur_pos(c);
            uint32_t h_at = emit_cold_helper_stub(c, join_w, pc, insn, HV_OP_SYS, 0u);
            add_fixup(c, miss1, 0, FIX_LOCAL_COLD, 0, h_at, 0);
            add_fixup(c, cbnz_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
            return;
        }
        {
            uint32_t join_w = cur_pos(c) + 1u;
            uint32_t h_at = emit_cold_helper_stub(c, join_w, pc, insn, HV_OP_SYS, 0u);
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
        }
        return;
    case HV_INSN_WAIT:
        reset_win_state(c);
        {
            uint32_t op = (((insn >> 5) & 7u) == 3u) ? HV_OP_WFI : HV_OP_WFE;
            uint32_t join_w = cur_pos(c) + 1u;
            uint32_t h_at = emit_cold_helper_stub(c, join_w, pc, insn, op, HV_AOT_HLP_EXIT_AFTER);
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
        }
        return;
    case HV_INSN_EXCEPTION:
        reset_win_state(c);
        {
            int is_hvc = ((insn & 0xffe0001fu) == 0xd4000002u) && ((c->cur->flags & HV_BLOCK_EL1) != 0);
            uint32_t join_w = cur_pos(c) + 1u;
            uint32_t h_at = emit_cold_helper_stub(c, join_w, pc, insn, HV_OP_EXCEPTION, is_hvc ? 0u : HV_AOT_HLP_EXIT_AFTER);
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
        }
        return;
    case HV_INSN_ERET:
        reset_win_state(c);
        {
            uint32_t join_w = cur_pos(c) + 1u;
            uint32_t h_at = emit_cold_helper_stub(c, join_w, pc, insn, HV_OP_ERET, HV_AOT_HLP_EXIT_AFTER);
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
        }
        return;
    case HV_INSN_UNDEFINED:
    default:
        reset_win_state(c);
        {
            uint32_t join_w = cur_pos(c) + 1u;
            uint32_t h_at = emit_cold_helper_stub(c, join_w, pc, insn, HV_OP_UNDEF, HV_AOT_HLP_EXIT_AFTER);
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
        }
        return;
    }
}

/* ---- Pass 1: Pre-scan branch targets & clean boundaries ---- */

static void pass1_scan_targets(Compiler *c) {
    for (uint32_t pi = 0; pi < c->npages; pi++) {
        AotPage *p = &c->pages[pi];
        c->cur = p;
        if (p->ninsns > 0) p->is_target[0] = 1;
        for (uint32_t i = 0; i < p->ninsns; i++) {
            uint32_t insn = p->guest[i];
            uint64_t pc = p->guest_va + 4ull * i;
            HvInsnKind kind = hv_classify(insn);
            if (insn == 0xd503237fu || insn == 0xd503233fu || (insn & 0xffffff3fu) == 0xd503241fu) {
                /* PACIBSP / PACIASP / BTI: function/jump-table entry point must always be clean! */
                p->is_target[i] = 1;
            }
            if (kind == HV_INSN_BRANCH) {
                uint64_t target;
                if ((insn & 0x7c000000u) == 0x14000000u)
                    target = pc + (uint64_t)(sext(insn & 0x3ffffffu, 26) << 2);
                else if ((insn & 0xff000000u) == 0x54000000u)
                    target = pc + (uint64_t)(sext((insn >> 5) & 0x7ffffu, 19) << 2);
                else if ((insn & 0x7e000000u) == 0x36000000u)
                    target = pc + (uint64_t)(sext((insn >> 5) & 0x3fffu, 14) << 2);
                else
                    target = pc + (uint64_t)(sext((insn >> 5) & 0x7ffffu, 19) << 2);
                uint32_t tp = 0, ti = 0;
                if (find_target_in_module(c, target, p->flags, &tp, &ti))
                    c->pages[tp].is_target[ti] = 1;
                if (i + 1u < p->ninsns) p->is_target[i + 1u] = 1;
            } else if (kind == HV_INSN_BRANCH_REG || kind == HV_INSN_EXCEPTION ||
                       kind == HV_INSN_ERET || kind == HV_INSN_WAIT ||
                       kind == HV_INSN_SYS || kind == HV_INSN_SYSREG ||
                       kind == HV_INSN_UNDEFINED) {
                if (kind == HV_INSN_SYSREG && (p->flags & HV_BLOCK_EL1) && (((insn >> 19) & 3u) == 0u)) {
                    uint32_t field = (((insn >> 16) & 7u) << 3) | ((insn >> 5) & 7u);
                    if (field == 005u || field == 004u) {
                        uint32_t bit = (field == 005u) ? HV_BLOCK_SPX : HV_BLOCK_PAN;
                        uint32_t on = (insn >> 8) & 1u;
                        uint32_t nfl = on ? (p->flags | bit) : (p->flags & ~bit);
                        uint32_t tp = 0, ti = 0;
                        if (find_target_in_module(c, pc + 4u, nfl, &tp, &ti))
                            c->pages[tp].is_target[ti] = 1;
                    }
                }
                if (i + 1u < p->ninsns) p->is_target[i + 1u] = 1;
            }
        }
    }
}

/* Swing A1: Coalesce consecutive EL0 win1 loads/stores off the same base register into 1 range check
   + 1 host base add + 1.00 hot word per access, with a single shared cold SW-TLB group fast path. */
static int aot_can_group_mem(const Compiler *c, uint32_t insn, HvMemOp *out_op, int64_t *out_lo, int64_t *out_hi) {
    if (c->mem_mode != HV_AOT_MEM_WIN1 || (c->cur->flags & (HV_BLOCK_EL1 | HV_BLOCK_FPOFF))) return 0;
    HvInsnKind kind = hv_classify(insn);
    if (kind != HV_INSN_MEMORY) return 0;
    HvMemOp op;
    if (hv_mem_decode(insn, &op) != 0) return 0;
    if (op.kind != HV_MEM_SINGLE && op.kind != HV_MEM_PAIR) return 0;
    if (op.mode != HV_ADDR_OFFSET && op.mode != HV_ADDR_BASE) return 0;
    if (op.align || op.unpriv) return 0;
    if (op.rn < 31 && is_stolen(op.rn)) return 0;
    if (!op.vec && is_stolen(op.rt)) return 0;
    if (op.kind == HV_MEM_PAIR && !op.vec && is_stolen(op.rt2)) return 0;
    if (c->win1_safe_stores && op.store && op.rn != 31 && op.rn != 29) return 0;
    int64_t imm = (op.mode == HV_ADDR_OFFSET) ? op.imm : 0;
    int64_t scale = 1ll << op.size;
    int fits = 0;
    if (op.kind == HV_MEM_PAIR) {
        fits = (imm % scale == 0) && (imm / scale >= -64) && (imm / scale < 64);
    } else {
        fits = ((imm >= 0 && (imm % scale == 0) && (imm >> op.size) < 4096) || (imm >= -256 && imm < 256));
    }
    if (!fits) return 0;
    *out_op = op;
    *out_lo = imm;
    *out_hi = imm + (int64_t)op.bytes;
    return 1;
}

static uint32_t aot_encode_group_mem(const HvMemOp *op, int host_reg) {
    int64_t imm = (op->mode == HV_ADDR_OFFSET) ? op->imm : 0;
    int64_t scale = 1ll << op->size;
    if (op->kind == HV_MEM_PAIR) {
        uint32_t opc = op->vec ? op->size - 2u : (op->sign ? 1u : op->size == 3 ? 2u : 0u);
        return (opc << 30) | 0x29000000u | ((uint32_t)op->vec << 26) | ((uint32_t)op->load << 22) |
               (((uint32_t)(imm / scale) & 0x7fu) << 15) |
               ((uint32_t)op->rt2 << 10) | ((uint32_t)host_reg << 5) | (uint32_t)op->rt;
    }
    uint32_t size = op->vec ? (op->size == 4 ? 0u : (uint32_t)op->size) : (uint32_t)op->size;
    uint32_t opc = op->vec ? ((op->size == 4 ? 2u : 0u) | (uint32_t)op->load)
                           : (op->store ? 0u : op->sign == 64 ? 2u : op->sign == 32 ? 3u : 1u);
    if (imm >= 0 && (imm % scale == 0) && (imm >> op->size) < 4096) {
        return (size << 30) | 0x39000000u | ((uint32_t)op->vec << 26) | (opc << 22) |
               ((uint32_t)(imm >> op->size) << 10) | ((uint32_t)host_reg << 5) | (uint32_t)op->rt;
    }
    return (size << 30) | 0x38000000u | ((uint32_t)op->vec << 26) | (opc << 22) |
           (((uint32_t)imm & 0x1ffu) << 12) | ((uint32_t)host_reg << 5) | (uint32_t)op->rt;
}

static void aot_emit_mem_group(Compiler *c, uint32_t start_i, uint32_t run,
                               const HvMemOp *ops, int64_t min_off, int64_t max_off_end, int any_store) {
    AotPage *p = c->cur;
    int base_rn = ops[0].rn;
    int sp_base = (base_rn == 31);
    uint32_t span = (uint32_t)(max_off_end - min_off);
    uint32_t retry_w = cur_pos(c);
    uint32_t cold_at[8], ret_w[8], fault_w[8], out_enc[8];
    for (uint32_t k = 0; k < run; k++) {
        cold_at[k] = emit_cold_slow_mem_stub(c, &ret_w[k]);
        out_enc[k] = aot_encode_group_mem(&ops[k], HV_SCR0);
    }

    int chk_reg = base_rn;
    if (sp_base) {
        emit(c, ADD_SP_TO(HV_SCR0));
        chk_reg = HV_SCR0;
    }
    if (c->win_bits == 8u) {
        emit(c, UBFM_X(HV_SCR2, chk_reg, 32, 63));
        emit(c, 0xd1000400u | (HV_SCR2 << 5) | HV_SCR2);
        emit(c, UBFM_X(HV_SCR2, HV_SCR2, 1, 63));
    } else {
        emit(c, UBFM_X(HV_SCR2, chk_reg, c->win_bits, 63));
    }
    uint32_t br_miss = cur_pos(c);
    emit(c, CBNZ_X(HV_SCR2));

    if (c->pin_win != 1) {
        emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
        c->pin_win = 1;
    }
    emit(c, ADD_LSL(HV_SCR0, chk_reg, HV_SCR1, 0));
    for (uint32_t k = 0; k < run; k++) {
        fault_w[k] = cur_pos(c);
        if (k > 0) {
            p->hot_off[start_i + k] = fault_w[k];
            p->insn_clean[start_i + k] = 0;
        }
        emit(c, out_enc[k]);
    }
    uint32_t join_w = cur_pos(c);

    /* Cold single-TLB-lookup group fast path for out-of-window bases (e.g. Gigacage / high SP). */
    int prev_c = c->in_cold;
    c->in_cold = 1;
    uint32_t swtlb_at = cur_pos(c);
    add_fixup(c, br_miss, 0, FIX_LOCAL_COLD, 0, swtlb_at, 0);

    emit_add_imm(c, HV_SCR0, base_rn, min_off);
    int32_t tlb = emit_tlb_slot(c, HV_SCR1, HV_SCR2, HV_SCR0, 0);
    emit(c, LDP_X_S(HV_SCR2, HV_SCR1, HV_SCR1, tlb)); /* x15=tag, x25=addend */
    if (any_store) {
        emit(c, 0x37000040u | HV_SCR2); /* tbnz w15, #0, .+8 */
        uint32_t b_m0 = cur_pos(c);
        emit(c, B_OP);
        add_fixup(c, b_m0, 1, FIX_LOCAL_COLD, 0, cold_at[0], 0);
    } else {
        emit(c, ORR_X_IMM1(HV_SCR2, HV_SCR2));
    }
    emit(c, SUB_X(HV_SCR2, HV_SCR0, HV_SCR2));
    if (span > HV_TLB_ADJ + 1u)
        emit_add_imm(c, HV_SCR2, HV_SCR2, (int64_t)span - 1 - HV_TLB_ADJ);
    emit(c, UBFM_X(HV_SCR2, HV_SCR2, HV_TLB_PAGE_BITS, 63));
    uint32_t b_m1 = cur_pos(c);
    emit(c, CBNZ_X(HV_SCR2));
    add_fixup(c, b_m1, 1, FIX_LOCAL_COLD, 0, cold_at[0], 0);

    if (sp_base) emit(c, ADD_EXT(HV_SCR0, 31, HV_SCR1, 3, 0));
    else emit(c, ADD_LSL(HV_SCR0, base_rn, HV_SCR1, 0));
    for (uint32_t k = 0; k < run; k++) emit(c, out_enc[k]);
    emit(c, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
    uint32_t b_join = cur_pos(c);
    emit(c, B_OP);
    add_fixup(c, b_join, 1, FIX_LOCAL_HOT, 0, join_w, 0);
    c->in_cold = prev_c;

    for (uint32_t k = 0; k < run; k++) {
        uint32_t rfl = HV_AOT_SLOW_RELOAD_WIN | HV_AOT_SLOW_WIN_CHECK;
        if (k == 0) {
            rfl |= HV_AOT_SLOW_HAS_ADJ_PROVED | HV_AOT_SLOW_CAN_REFILL | (1u << 9) |
                   (any_store ? 1u : 0u) | ((span - 1u) << 3);
        } else {
            rfl |= HV_AOT_SLOW_PROVED;
            if (k + 1u < run) rfl |= HV_AOT_SLOW_HAS_ADJ_PROVED;
        }
        add_slow_mem(c, ret_w[k], retry_w, join_w, fault_w[k], p->guest_va + 4ull * (start_i + k), p->guest[start_i + k], rfl);
        if (ops[k].load && !ops[k].vec) {
            if (ops[k].rt < 31) c->win_ok_mask &= ~(1u << ops[k].rt);
            if (ops[k].kind == HV_MEM_PAIR && ops[k].rt2 < 31) c->win_ok_mask &= ~(1u << ops[k].rt2);
        }
    }
}

/* ---- Pass 2: Translate every page once in guest order ---- */

static void pass2_translate_pages(Compiler *c) {
    for (uint32_t pi = 0; pi < c->npages; pi++) {
        AotPage *p = &c->pages[pi];
        c->cur = p;
        c->in_cold = 0;
        reset_win_state(c);

        for (uint32_t i = 0; i < p->ninsns; i++) {
            c->cur_i = i;
            c->cur_pc = p->guest_va + 4ull * i;
            if (p->is_target[i]) reset_win_state(c);
            p->hot_off[i] = cur_pos(c);
            int el0_win1 = (c->mem_mode == HV_AOT_MEM_WIN1) && !(p->flags & HV_BLOCK_EL1);
            p->insn_clean[i] = (uint8_t)(el0_win1 ? (c->win_ok_mask == 0) : (c->pin_win == 0 && c->win_ok_mask == 0));

            /* Swing 3: verified leaf bulk-memory HLE hook (only if exact content hash matches). */
            int hle_hit = 0;
            if (c->nhle_rules) {
                int is_el1 = (p->flags & HV_BLOCK_EL1) != 0;
                size_t avail_b = (size_t)(p->ninsns - i) * 4u;
                for (uint32_t r = 0; r < c->nhle_rules; r++) {
                    HvHleKind hk = c->hle_rules[r].kind;
                    int rule_el1 = (hk == HV_HLE_BZERO_PHYS || hk == HV_HLE_FILL_PAGE || hk == HV_HLE_MEMCMP_ZERO);
                    if (rule_el1 != is_el1) continue;
                    if (c->hle_rules[r].va_hint && c->hle_rules[r].va_hint != c->cur_pc) continue;
                    uint32_t sb = c->hle_rules[r].sig_bytes;
                    if (sb <= avail_b && hv_hle_hash64(&p->guest[i], sb) == c->hle_rules[r].hash64) {
                        reset_win_state(c);
                        p->insn_clean[i] = 1;
                        if (hk == HV_HLE_MEMSET || hk == HV_HLE_MEMMOVE || hk == HV_HLE_MEMCPY || hk == HV_HLE_MEMCMP) {
                            emit(c, 0xf102005fu); /* cmp x2, #128 */
                            uint32_t bhs_at = cur_pos(c);
                            emit(c, 0x54000002u); /* b.hs cold_hle_stub */
                            uint32_t join_w = cur_pos(c);
                            uint32_t h_at = emit_cold_helper_stub(c, join_w, c->cur_pc, p->guest[i], HV_AOT_OP_HLE, (uint32_t)hk);
                            add_fixup(c, bhs_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
                            c->hle_hooks++;
                            hle_hit = 1;
                        } else if (hk == HV_HLE_BZERO || hk == HV_HLE_BZERO_PHYS || hk == HV_HLE_FILL_PAGE || hk == HV_HLE_MEMCMP_ZERO) {
                            uint32_t cmp_imm = rule_el1 ? 0xf104003fu : 0xf102003fu; /* cmp x1, #256 (EL1) or #128 (EL0) */
                            emit(c, cmp_imm);
                            uint32_t bhs_at = cur_pos(c);
                            emit(c, 0x54000002u); /* b.hs cold_hle_stub */
                            uint32_t join_w = cur_pos(c);
                            uint32_t h_at = emit_cold_helper_stub(c, join_w, c->cur_pc, p->guest[i], HV_AOT_OP_HLE, (uint32_t)hk);
                            add_fixup(c, bhs_at, 0, FIX_LOCAL_COLD, 0, h_at, 0);
                            c->hle_hooks++;
                            hle_hit = 1;
                        }
                        break;
                    }
                }
            }

            if (!hle_hit && el0_win1) {
                HvMemOp gops[8];
                int64_t glo = 0, ghi = 0;
                if (aot_can_group_mem(c, p->guest[i], &gops[0], &glo, &ghi)) {
                    int base_rn = gops[0].rn;
                    int any_store = gops[0].store;
                    uint32_t run = 1u;
                    while (run < 8u && i + run < p->ninsns) {
                        if (p->is_target[i + run]) break;
                        const HvMemOp *prev_op = &gops[run - 1u];
                        if (prev_op->load && !prev_op->vec && base_rn < 31 &&
                            (prev_op->rt == base_rn || (prev_op->kind == HV_MEM_PAIR && prev_op->rt2 == base_rn)))
                            break;
                        int64_t klo = 0, khi = 0;
                        if (!aot_can_group_mem(c, p->guest[i + run], &gops[run], &klo, &khi)) break;
                        if (gops[run].rn != base_rn) break;
                        int64_t nmin = klo < glo ? klo : glo;
                        int64_t nmax = khi > ghi ? khi : ghi;
                        if (nmin < -4095 || nmin > 4095 || nmax > 16000 || (nmax - nmin) > 64) break;
                        glo = nmin;
                        ghi = nmax;
                        any_store |= gops[run].store;
                        run++;
                    }
                    if (run >= 2u) {
                        aot_emit_mem_group(c, i, run, gops, glo, ghi, any_store);
                        i += run - 1u;
                        continue;
                    }
                }
            }

            aot_translate_insn(c, p->guest[i], c->cur_pc);
        }

        /* Page fallthrough after last guest instruction in this page. */
        uint64_t next_va = p->guest_va + 4ull * p->ninsns;
        uint32_t tp = 0, ti = 0;
        if (find_target_in_module(c, next_va, p->flags, &tp, &ti)) {
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_GUEST_TARGET, tp, ti, 0);
        } else {
            uint32_t d_at = emit_cold_dispatch_stub_ex(c, next_va, 0);
            uint32_t b_at = cur_pos(c);
            emit(c, B_OP);
            add_fixup(c, b_at, 0, FIX_LOCAL_COLD, 0, d_at, 0);
        }
    }
}

/* ---- Pass 3: Global layout & static branch resolution ---- */

typedef struct IslandInfo {
    uint32_t global_word;
} IslandInfo;

static void pass3_layout_and_patch(Compiler *c, IslandInfo **out_islands, uint32_t *out_nislands,
                                   uint32_t *out_total_words) {
    uint32_t cap_isl = 16u, nisl = 0;
    IslandInfo *isl = calloc(cap_isl, sizeof *isl);
    if (!isl) { perror("calloc"); exit(1); }

    uint32_t cur_word = 0;
    isl[nisl++].global_word = cur_word;
    cur_word += ISLAND_WORDS;
    if (c->has_llint_table) {
        c->llint_stub_word = cur_word;
        cur_word += LLINT_STUB_WORDS;
    }

    for (uint32_t pi = 0; pi < c->npages; pi++) {
        AotPage *p = &c->pages[pi];
        /* Insert a fresh trampoline island every ~64 MB so BL never exceeds +-128 MB. */
        if (cur_word - isl[nisl - 1u].global_word > 16000000u) {
            if (nisl == cap_isl) {
                cap_isl *= 2u;
                isl = realloc(isl, (size_t)cap_isl * sizeof *isl);
                if (!isl) { perror("realloc"); exit(1); }
            }
            isl[nisl++].global_word = cur_word;
            cur_word += ISLAND_WORDS;
        }
        p->island_idx = nisl - 1u;
        p->global_hot_word = cur_word;
        cur_word += p->hot.len;
        p->global_cold_word = cur_word;
        cur_word += p->cold.len;
    }

    /* Patch all symbolic fixups! */
    for (uint32_t pi = 0; pi < c->npages; pi++) {
        AotPage *p = &c->pages[pi];
        for (uint32_t fi = 0; fi < p->nfix; fi++) {
            const Fixup *f = &p->fix[fi];
            uint32_t src_global = (f->src_cold ? p->global_cold_word : p->global_hot_word) + f->src_word;
            uint32_t dst_global = 0;
            switch (f->kind) {
            case FIX_GUEST_TARGET: {
                const AotPage *tp = &c->pages[f->target_page];
                dst_global = tp->global_hot_word + tp->hot_off[f->target_idx];
                break;
            }
            case FIX_LOCAL_HOT:
                dst_global = p->global_hot_word + f->target_idx;
                break;
            case FIX_LOCAL_COLD:
                dst_global = p->global_cold_word + f->target_idx;
                break;
            case FIX_ISLAND:
                dst_global = isl[p->island_idx].global_word + f->island_sub;
                break;
            case FIX_LLINT_STUB:
                dst_global = c->llint_stub_word;
                break;
            }
            int64_t delta = (int64_t)dst_global - (int64_t)src_global;
            uint32_t *slot = f->src_cold ? &p->cold.data[f->src_word] : &p->hot.data[f->src_word];
            if (!patch_branch_word(slot, delta)) {
                fprintf(stderr, "henge_aot: branch out of range on page %u (va %#" PRIx64 "), delta=%" PRId64 " words\n",
                        pi, p->guest_va, delta);
                exit(1);
            }
        }
    }

    *out_islands = isl;
    *out_nislands = nisl;
    *out_total_words = cur_word;
}

/* ---- Pass 4: Emit clean ARM64 Mach-O assembly (.S) ---- */

static void emit_island_asm(FILE *out, uint32_t idx) {
    fprintf(out, "L_aot_island_%u:\n", idx);
    /* +0: __aot_slow_mem (5 words) */
    fprintf(out,
        "    mov  x15, x30\n"
        "    adrp x25, L_aot_imports@PAGE\n"
        "    add  x25, x25, L_aot_imports@PAGEOFF\n"
        "    ldr  x30, [x25, #0x20]\n"
        "    br   x30\n");
    /* +5: __aot_helper (5 words) */
    fprintf(out,
        "    mov  x15, x30\n"
        "    adrp x25, L_aot_imports@PAGE\n"
        "    add  x25, x25, L_aot_imports@PAGEOFF\n"
        "    ldr  x30, [x25, #0x28]\n"
        "    br   x30\n");
    /* +10: __aot_dispatch (4 words) */
    fprintf(out,
        "    adrp x25, L_aot_imports@PAGE\n"
        "    add  x25, x25, L_aot_imports@PAGEOFF\n"
        "    ldr  x12, [x25, #0x18]\n"
        "    br   x12\n");
    /* +14: __aot_exit (6 words) */
    fprintf(out,
        "    stp  x0, x1, [x14, #0]\n"
        "    str  x15, [x14, #0x100]\n"
        "    adrp x1, L_aot_imports@PAGE\n"
        "    add  x1, x1, L_aot_imports@PAGEOFF\n"
        "    ldr  x1, [x1, #0x08]\n"
        "    br   x1\n"
        "    .if (. - L_aot_island_%u) != %u\n"
        "    .error \"AOT island size mismatch\"\n"
        "    .endif\n",
        idx, ISLAND_WORDS * 4u);
}

static void emit_words_asm(FILE *out, const uint32_t *w, uint32_t n) {
    for (uint32_t i = 0; i < n; ) {
        uint32_t chunk = n - i;
        if (chunk > 8u) chunk = 8u;
        fputs("    .long ", out);
        for (uint32_t k = 0; k < chunk; k++) {
            if (k) fputs(", ", out);
            fprintf(out, "0x%08x", w[i + k]);
        }
        fputc('\n', out);
        i += chunk;
    }
}

static void pass4_emit_asm(const Compiler *c, const IslandInfo *isl, uint32_t nisl,
                           uint32_t total_words, const char *path) {
    FILE *out = fopen(path, "w");
    if (!out) { perror(path); exit(1); }

    fprintf(out, "// Generated by henge_aot (immutable zero-patching ARM64 AOT module)\n");
    fprintf(out, "    .section __TEXT,__text,regular,pure_instructions\n");
    fprintf(out, "    .p2align 4\n");
    fprintf(out, "L_aot_text_base:\n");

    uint32_t next_isl = 0;
    for (uint32_t pi = 0; pi < c->npages; pi++) {
        const AotPage *p = &c->pages[pi];
        while (next_isl < nisl && isl[next_isl].global_word < p->global_hot_word) {
            uint32_t idx = next_isl++;
            emit_island_asm(out, idx);
            if (idx == 0u && c->has_llint_table) {
                uint64_t lo = c->llint_lo;
                fprintf(out,
                    "L_aot_llint_stub:\n"
                    "    ldr  w12, [x14, #0x600]\n"
                    "    cbnz w12, 1f\n"
                    "    movz x12, #0x%x\n"
                    "    movk x12, #0x%x, lsl #16\n"
                    "    movk x12, #0x%x, lsl #32\n"
                    "    sub  x12, x17, x12\n"
                    "    extr x15, x12, x12, #2\n"
                    "    lsr  x15, x15, #%u\n"
                    "    cbnz x15, 2f\n"
                    "    adrp x15, _henge_aot_llint_tab@PAGE\n"
                    "    add  x15, x15, _henge_aot_llint_tab@PAGEOFF\n"
                    "    ldr  w12, [x15, x12]\n"
                    "    cbz  w12, 2f\n"
                    "    adrp x15, L_aot_text_base@PAGE\n"
                    "    add  x15, x15, L_aot_text_base@PAGEOFF\n"
                    "    add  x12, x15, x12\n"
                    "    br   x12\n"
                    "1:  mov  x15, x17\n"
                    "    b    L_aot_island_0 + %u\n"
                    "2:  mov  x15, x17\n"
                    "    b    L_aot_island_0 + %u\n"
                    "    .if (. - L_aot_llint_stub) != %u\n"
                    "    .error \"AOT LLInt stub size mismatch\"\n"
                    "    .endif\n",
                    (unsigned)(lo & 0xffffu),
                    (unsigned)((lo >> 16) & 0xffffu),
                    (unsigned)((lo >> 32) & 0xffffu),
                    c->llint_shift - 2u,
                    ISLAND_OFF_EXIT * 4u,
                    ISLAND_OFF_DISPATCH * 4u,
                    LLINT_STUB_WORDS * 4u);
            }
        }
        fprintf(out, "// Page %u: va=0x%" PRIx64 " flags=0x%x ninsns=%u hot=%u cold=%u\n",
                pi, p->guest_va, p->flags, p->ninsns, p->hot.len, p->cold.len);
        emit_words_asm(out, p->hot.data, p->hot.len);
        emit_words_asm(out, p->cold.data, p->cold.len);
    }
    while (next_isl < nisl) emit_island_asm(out, next_isl++);
    fprintf(out, "L_aot_text_end:\n\n");

    /* __DATA_CONST,__const: immutable metadata tables */
    fprintf(out, "    .section __DATA_CONST,__const\n");
    if (c->has_llint_table) {
        uint32_t nent = 1u << (c->llint_shift - 2u);
        uint32_t *tab = calloc(nent, sizeof *tab);
        if (!tab) { perror("calloc"); exit(1); }
        for (uint32_t pi = 0; pi < c->npages; pi++) {
            const AotPage *p = &c->pages[pi];
            if ((p->flags & HV_BLOCK_EL1) || p->is_multi_hash) continue;
            if (p->guest_va < c->llint_lo || p->guest_va >= c->llint_hi) continue;
            uint32_t base_idx = (uint32_t)((p->guest_va - c->llint_lo) >> 2);
            for (uint32_t j = 0; j < p->ninsns && base_idx + j < nent; j++) {
                if (!p->insn_clean[j]) continue;
                tab[base_idx + j] = (p->global_hot_word + p->hot_off[j]) * 4u;
            }
        }
        fprintf(out, "    .p2align 4\n");
        fprintf(out, "    .private_extern _henge_aot_llint_tab\n");
        fprintf(out, "_henge_aot_llint_tab:\n");
        for (uint32_t i = 0; i < nent; ) {
            uint32_t chunk = nent - i;
            if (chunk > 8u) chunk = 8u;
            fputs("    .long ", out);
            for (uint32_t k = 0; k < chunk; k++) {
                if (k) fputs(", ", out);
                fprintf(out, "0x%x", tab[i + k]);
            }
            fputc('\n', out);
            i += chunk;
        }
        free(tab);
    }
    fprintf(out, "    .p2align 3\n");
    fprintf(out, "L_aot_pages:\n");
    uint32_t map_cursor = 0;
    uint32_t total_insns = 0, total_hot = 0, total_cold = 0;
    uint32_t total_sm = 0, total_hlp = 0;
    for (uint32_t pi = 0; pi < c->npages; pi++) {
        const AotPage *p = &c->pages[pi];
        fprintf(out, "    .quad 0x%016" PRIx64 ", 0x%016" PRIx64 "\n", p->guest_va, p->content_hash64);
        fprintf(out, "    .long 0x%x, %u, %u, %u, %u, %u\n",
                p->flags, p->ninsns, p->global_hot_word * 4u, map_cursor, p->hot.len, p->cold.len);
        map_cursor += p->ninsns;
        total_insns += p->ninsns;
        total_hot += p->hot.len;
        total_cold += p->cold.len;
        total_sm += p->nsm;
        total_hlp += p->nhlp;
    }

    fprintf(out, "\n    .p2align 2\n");
    fprintf(out, "L_aot_pc_map:\n");
    for (uint32_t pi = 0; pi < c->npages; pi++) {
        const AotPage *p = &c->pages[pi];
        for (uint32_t i = 0; i < p->ninsns; ) {
            uint32_t chunk = p->ninsns - i;
            if (chunk > 8u) chunk = 8u;
            fputs("    .long ", out);
            for (uint32_t k = 0; k < chunk; k++) {
                if (k) fputs(", ", out);
                uint32_t v = p->insn_clean[i + k] ? (p->hot_off[i + k] * 4u) : HV_AOT_NO_ENTRY;
                fprintf(out, "0x%x", v);
            }
            fputc('\n', out);
            i += chunk;
        }
    }

    fprintf(out, "\n    .p2align 3\n");
    fprintf(out, "L_aot_slow_mem:\n");
    for (uint32_t pi = 0; pi < c->npages; pi++) {
        const AotPage *p = &c->pages[pi];
        for (uint32_t k = 0; k < p->nsm; k++) {
            const SlowMemRec *s = &p->sm[k];
            uint32_t ret_off   = (p->global_cold_word + s->cold_ret_word) * 4u;
            uint32_t retry_off = (p->global_hot_word  + s->hot_retry_word) * 4u;
            uint32_t join_off  = (p->global_hot_word  + s->hot_join_word) * 4u;
            uint32_t fault_off = (p->global_hot_word  + s->fault_hot_word) * 4u;
            fprintf(out, "    .long %u, %u, %u, %u\n", ret_off, retry_off, join_off, fault_off);
            fprintf(out, "    .quad 0x%016" PRIx64 "\n", s->guest_pc);
            fprintf(out, "    .long 0x%08x, 0x%08x\n", s->guest_insn, s->rflags);
        }
    }
    if (total_sm == 0) fprintf(out, "    .quad 0\n");

    fprintf(out, "\n    .p2align 3\n");
    fprintf(out, "L_aot_helpers:\n");
    for (uint32_t pi = 0; pi < c->npages; pi++) {
        const AotPage *p = &c->pages[pi];
        for (uint32_t k = 0; k < p->nhlp; k++) {
            const HelperRec *h = &p->hlp[k];
            uint32_t ret_off  = (p->global_cold_word + h->cold_ret_word) * 4u;
            uint32_t join_off = (p->global_hot_word  + h->hot_join_word) * 4u;
            fprintf(out, "    .long %u, %u\n", ret_off, join_off);
            fprintf(out, "    .quad 0x%016" PRIx64 "\n", h->guest_pc);
            fprintf(out, "    .long 0x%08x, %u, 0x%x, 0\n", h->guest_insn, h->op, h->flags);
        }
    }
    if (total_hlp == 0) fprintf(out, "    .quad 0\n");

    /* Root exported HvAotModule descriptor */
    fprintf(out, "\n    .p2align 3\n");
    fprintf(out, "    .globl _hv_aot_module\n");
    fprintf(out, "_hv_aot_module:\n");
    fprintf(out, "    .quad 0x%016" PRIx64 "\n", HV_AOT_MAGIC);
    fprintf(out, "    .long %u, %u, %u, %u\n", HV_AOT_VERSION,
            (uint32_t)c->mem_mode | (c->pic_mode ? HV_AOT_MOD_PIC : 0u), c->win_bits, c->kwin_shift);
    fprintf(out, "    .quad L_aot_text_base\n");
    fprintf(out, "    .quad %llu\n", (unsigned long long)total_words * 4ull);
    fprintf(out, "    .quad L_aot_pages\n");
    fprintf(out, "    .long %u, %u\n", c->npages, total_insns);
    fprintf(out, "    .quad L_aot_pc_map\n");
    fprintf(out, "    .long %u, %u\n", map_cursor, total_hot);
    fprintf(out, "    .quad L_aot_slow_mem\n");
    fprintf(out, "    .long %u, %u\n", total_sm, total_cold);
    fprintf(out, "    .quad L_aot_helpers\n");
    fprintf(out, "    .long %u, 0\n", total_hlp);
    fprintf(out, "    .quad L_aot_imports\n\n");

    /* __DATA,__data: single per-module writable import pointer table */
    fprintf(out, "    .section __DATA,__data\n");
    fprintf(out, "    .p2align 3\n");
    fprintf(out, "L_aot_imports:\n");
    fprintf(out, "    .space %zu\n", sizeof(HvAotImports));

    fclose(out);
}

/* ---- Input loading & CLI ---- */

static uint32_t parse_flags(const char *s) {
    if (!s || !*s) return 0;
    if (s[0] >= '0' && s[0] <= '9') return (uint32_t)strtoul(s, NULL, 0);
    uint32_t f = 0;
    if (strstr(s, "el1") || strstr(s, "EL1")) f |= HV_BLOCK_EL1;
    if (strstr(s, "spx") || strstr(s, "SPX")) f |= HV_BLOCK_SPX;
    if (!(f & HV_BLOCK_EL1) && (strstr(s, "enia") || strstr(s, "ENIA"))) f |= HV_BLOCK_ENIA;
    if (strstr(s, "pan") || strstr(s, "PAN")) f |= HV_BLOCK_PAN;
    if (strstr(s, "fpoff") || strstr(s, "FPOFF")) f |= HV_BLOCK_FPOFF;
    return f;
}

static int page_selected(uint32_t pg_idx, const char *spec) {
    if (!spec || !*spec || strcmp(spec, "all") == 0) return 1;
    const char *p = spec;
    while (*p) {
        char *end = NULL;
        unsigned long a = strtoul(p, &end, 0);
        unsigned long b = a;
        if (end && *end == '-') b = strtoul(end + 1, &end, 0);
        if (pg_idx >= a && pg_idx <= b) return 1;
        if (!end || !*end) break;
        p = (*end == ',') ? end + 1 : end;
    }
    return 0;
}

static void add_segment_pages(Compiler *c, const char *bin_path, uint64_t base_va, uint32_t flags,
                              uint64_t file_off, uint64_t byte_len, const char *page_spec) {
    if (base_va & (HV_AOT_PAGE_SIZE - 1u)) {
        fprintf(stderr, "henge_aot: base VA 0x%" PRIx64 " must be 16 KB aligned\n", base_va);
        exit(1);
    }
    FILE *f = fopen(bin_path, "rb");
    if (!f) { perror(bin_path); exit(1); }
    struct stat st;
    if (fstat(fileno(f), &st) != 0) { perror(bin_path); exit(1); }
    uint64_t fsz = (uint64_t)st.st_size;
    if (file_off > fsz) {
        fprintf(stderr, "henge_aot: file_off exceeds size of %s\n", bin_path);
        exit(1);
    }
    uint64_t avail = fsz - file_off;
    uint64_t len = byte_len ? (byte_len < avail ? byte_len : avail) : avail;
    if (len == 0) { fclose(f); return; }
    if (fseeko(f, (off_t)file_off, SEEK_SET) != 0) { perror("fseeko"); exit(1); }

    uint64_t npg = (len + HV_AOT_PAGE_SIZE - 1ull) / HV_AOT_PAGE_SIZE;
    for (uint64_t pg = 0; pg < npg; pg++) {
        uint8_t buf[HV_AOT_PAGE_SIZE];
        memset(buf, 0, sizeof buf);
        uint64_t chunk = len - pg * HV_AOT_PAGE_SIZE;
        if (chunk > HV_AOT_PAGE_SIZE) chunk = HV_AOT_PAGE_SIZE;
        if (fread(buf, 1, (size_t)chunk, f) != (size_t)chunk) { perror("fread"); exit(1); }
        if (!page_selected((uint32_t)pg, page_spec)) continue;

        if (c->npages == c->cap_pages) {
            uint32_t nc = c->cap_pages ? c->cap_pages * 2u : 16u;
            AotPage *np = realloc(c->pages, (size_t)nc * sizeof *np);
            if (!np) { perror("realloc"); exit(1); }
            c->pages = np;
            c->cap_pages = nc;
        }
        AotPage *p = &c->pages[c->npages++];
        memset(p, 0, sizeof *p);
        p->guest_va = base_va + pg * HV_AOT_PAGE_SIZE;
        p->content_hash64 = hv_aot_hash_page(buf, HV_AOT_PAGE_SIZE);
        p->flags = flags;
        p->ninsns = (uint32_t)(chunk / 4u);
        if (p->ninsns == 0) p->ninsns = 1u;
        memcpy(p->guest, buf, (size_t)p->ninsns * 4u);
    }
    fclose(f);
}

static void load_hle_rules(Compiler *c, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    char line[512];
    while (fgets(line, sizeof line, f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\0') continue;
        char kind_s[32], hash_s[64], len_s[32], va_s[64] = "0";
        if (sscanf(p, "%31s %63s %31s %63s", kind_s, hash_s, len_s, va_s) < 3) continue;
        HvHleKind k = HV_HLE_NONE;
        if (!strcmp(kind_s, "memset")) k = HV_HLE_MEMSET;
        else if (!strcmp(kind_s, "bzero")) k = HV_HLE_BZERO;
        else if (!strcmp(kind_s, "memmove")) k = HV_HLE_MEMMOVE;
        else if (!strcmp(kind_s, "memcpy")) k = HV_HLE_MEMCPY;
        else if (!strcmp(kind_s, "memcmp")) k = HV_HLE_MEMCMP;
        else if (!strcmp(kind_s, "strlen")) k = HV_HLE_STRLEN;
        else if (!strcmp(kind_s, "bzero_phys")) k = HV_HLE_BZERO_PHYS;
        else if (!strcmp(kind_s, "fill_page")) k = HV_HLE_FILL_PAGE;
        else if (!strcmp(kind_s, "memcmp_zero")) k = HV_HLE_MEMCMP_ZERO;
        if (k == HV_HLE_NONE || c->nhle_rules >= 32) continue;
        c->hle_rules[c->nhle_rules].kind = k;
        c->hle_rules[c->nhle_rules].hash64 = strtoull(hash_s, NULL, 0);
        c->hle_rules[c->nhle_rules].sig_bytes = (uint32_t)strtoul(len_s, NULL, 0);
        c->hle_rules[c->nhle_rules].va_hint = strtoull(va_s, NULL, 0);
        c->nhle_rules++;
    }
    fclose(f);
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void load_multi_hash_file(Compiler *c, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    char line[128];
    while (fgets(line, sizeof line, f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\0') continue;
        uint64_t va = strtoull(p, NULL, 0) & ~((uint64_t)HV_AOT_PAGE_SIZE - 1ull);
        if (c->nmulti_vas == c->cap_multi_vas) {
            uint32_t nc = c->cap_multi_vas ? c->cap_multi_vas * 2u : 256u;
            c->multi_vas = realloc(c->multi_vas, (size_t)nc * sizeof *c->multi_vas);
            if (!c->multi_vas) { perror("realloc"); exit(1); }
            c->cap_multi_vas = nc;
        }
        c->multi_vas[c->nmulti_vas++] = va;
    }
    fclose(f);
    if (c->nmulti_vas > 1) qsort(c->multi_vas, c->nmulti_vas, sizeof *c->multi_vas, cmp_u64);
}

static void load_manifest(Compiler *c, const char *manifest_path) {
    FILE *f = fopen(manifest_path, "r");
    if (!f) { perror(manifest_path); exit(1); }
    char line[1024];
    while (fgets(line, sizeof line, f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\0') continue;
        char va_s[64], fl_s[64], bin_s[512], off_s[64] = "0", len_s[64] = "0";
        int n = sscanf(p, "%63s %63s %511s %63s %63s", va_s, fl_s, bin_s, off_s, len_s);
        if (n < 3) continue;
        uint64_t va = (uint64_t)((int64_t)strtoull(va_s, NULL, 0) + c->va_shift);
        uint32_t fl = parse_flags(fl_s);
        uint64_t off = strtoull(off_s, NULL, 0);
        uint64_t len = strtoull(len_s, NULL, 0);
        add_segment_pages(c, bin_s, va, fl, off, len, "all");
    }
    fclose(f);
}

static int run_cmd(char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        execvp(argv[0], argv);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}

static void usage(void) {
    fprintf(stderr,
        "Usage: henge_aot [options]\n"
        "  --input <path>        Flat ARM64 guest code binary (repeatable with --va)\n"
        "  --va <hex>            16 KB-aligned guest VA for --input (default 0x100000000)\n"
        "  --flags <hex|str>     Block flags: 0|el0|el1|el1+spx|el1+spx+pan|fpoff\n"
        "  --pages <spec>        Page filter: all (default) or e.g. 0,1,4-7\n"
        "  --manifest <path>     Multi-segment manifest (<va> <flags> <bin> [off] [len])\n"
        "  --mem <swtlb|win1>    Memory lowering mode (default: swtlb)\n"
        "  --win-bits <N>        EL0 window bit width for win1 (default: 36)\n"
        "  --win2-shift <N>      EL0 cold win2 heap window shift (0=off, 30..36; default: 0)\n"
        "  --kwin-shift <N>      EL1 window shift for win1 (default: 34)\n"
        "  --out-asm <path>      Write ARM64 assembly (.S)\n"
        "  --out-dylib <path>    Compile & ad-hoc codesign Mach-O .dylib\n"
        "  --sdk <macosx|iphoneos> SDK for --out-dylib (default: macosx)\n"
        "  --min-os <ver>        Minimum OS version (default: 14.0 macosx / 17.0 iphoneos)\n"
        "  --install-name <name> Mach-O install_name for --out-dylib\n"
        "  --stats               Print codegen & expansion statistics\n");
}

int main(int argc, char **argv) {
    Compiler c;
    memset(&c, 0, sizeof c);
    c.mem_mode = HV_AOT_MEM_SWTLB;
    c.win_bits = 36u;
    c.kwin_shift = 34u;

    const char *out_asm = NULL;
    const char *out_dylib = NULL;
    const char *sdk = "macosx";
    const char *min_os = NULL;
    const char *install_name = NULL;
    int print_stats = 0;

    uint64_t pending_va = 0x100000000ull;
    uint32_t pending_flags = 0;
    const char *pending_pages = "all";

    typedef struct SegArg {
        const char *path;
        uint64_t va;
        uint32_t flags;
        const char *pages;
    } SegArg;
    SegArg segs[64];
    int nsegs = 0;
    const char *manifest = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { usage(); return 0; }
        else if (!strcmp(argv[i], "--input") && i + 1 < argc) {
            if (nsegs < 64) segs[nsegs++] = (SegArg){ argv[++i], pending_va, pending_flags, pending_pages };
        } else if (!strcmp(argv[i], "--va") && i + 1 < argc) {
            pending_va = strtoull(argv[++i], NULL, 0);
            if (nsegs > 0 && segs[nsegs - 1].va == 0x100000000ull && pending_va != 0x100000000ull)
                segs[nsegs - 1].va = pending_va;
        } else if (!strcmp(argv[i], "--flags") && i + 1 < argc) {
            pending_flags = parse_flags(argv[++i]);
            if (nsegs > 0) segs[nsegs - 1].flags = pending_flags;
        } else if (!strcmp(argv[i], "--pages") && i + 1 < argc) {
            pending_pages = argv[++i];
            if (nsegs > 0) segs[nsegs - 1].pages = pending_pages;
        } else if (!strcmp(argv[i], "--manifest") && i + 1 < argc) {
            manifest = argv[++i];
        } else if (!strcmp(argv[i], "--hle") && i + 1 < argc) {
            load_hle_rules(&c, argv[++i]);
        } else if (!strcmp(argv[i], "--mem") && i + 1 < argc) {
            const char *m = argv[++i];
            if (!strcmp(m, "swtlb")) c.mem_mode = HV_AOT_MEM_SWTLB;
            else if (!strcmp(m, "win1")) c.mem_mode = HV_AOT_MEM_WIN1;
            else { fprintf(stderr, "henge_aot: unknown --mem %s\n", m); return 1; }
        } else if (!strncmp(argv[i], "--mem=", 6)) {
            const char *m = argv[i] + 6;
            if (!strcmp(m, "swtlb")) c.mem_mode = HV_AOT_MEM_SWTLB;
            else if (!strcmp(m, "win1")) c.mem_mode = HV_AOT_MEM_WIN1;
            else { fprintf(stderr, "henge_aot: unknown --mem=%s\n", m); return 1; }
        } else if (!strcmp(argv[i], "--win-bits") && i + 1 < argc) {
            c.win_bits = (uint32_t)atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--win2-shift") && i + 1 < argc) {
            c.win2_shift = (uint32_t)atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--kwin-shift") && i + 1 < argc) {
            c.kwin_shift = (uint32_t)atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--out-asm") && i + 1 < argc) {
            out_asm = argv[++i];
        } else if (!strcmp(argv[i], "--out-dylib") && i + 1 < argc) {
            out_dylib = argv[++i];
        } else if (!strcmp(argv[i], "--sdk") && i + 1 < argc) {
            sdk = argv[++i];
        } else if (!strcmp(argv[i], "--min-os") && i + 1 < argc) {
            min_os = argv[++i];
        } else if (!strcmp(argv[i], "--install-name") && i + 1 < argc) {
            install_name = argv[++i];
        } else if (!strcmp(argv[i], "--no-el0-cross-page")) {
            c.no_el0_cross_page = 1;
        } else if (!strcmp(argv[i], "--win1-safe-stores")) {
            c.win1_safe_stores = 1;
        } else if (!strcmp(argv[i], "--force-enia")) {
            c.force_enia = 1;
        } else if (!strcmp(argv[i], "--multi-hash-file") && i + 1 < argc) {
            load_multi_hash_file(&c, argv[++i]);
        } else if (!strcmp(argv[i], "--va-shift") && i + 1 < argc) {
            c.va_shift = strtoll(argv[++i], NULL, 0);
        } else if (!strcmp(argv[i], "--llint-range") && i + 1 < argc) {
            const char *arg = argv[++i];
            const char *colon = strchr(arg, ':');
            if (!colon) { fprintf(stderr, "henge_aot: --llint-range expects lo:hi\n"); return 1; }
            c.llint_lo = strtoull(arg, NULL, 0);
            c.llint_hi = strtoull(colon + 1, NULL, 0);
        } else if (!strcmp(argv[i], "--pic")) {
            c.pic_mode = 1;
            c.no_el0_cross_page = 1;
        } else if (!strcmp(argv[i], "--stats")) {
            print_stats = 1;
        } else {
            fprintf(stderr, "henge_aot: unknown option %s\n", argv[i]);
            usage();
            return 1;
        }
    }

    if (c.va_shift) {
        for (uint32_t i = 0; i < c.nhle_rules; i++)
            if (c.hle_rules[i].va_hint) c.hle_rules[i].va_hint = (uint64_t)((int64_t)c.hle_rules[i].va_hint + c.va_shift);
        if (c.llint_hi > c.llint_lo) {
            c.llint_lo = (uint64_t)((int64_t)c.llint_lo + c.va_shift);
            c.llint_hi = (uint64_t)((int64_t)c.llint_hi + c.va_shift);
        }
    }
    if (manifest) load_manifest(&c, manifest);
    for (int i = 0; i < nsegs; i++)
        add_segment_pages(&c, segs[i].path, segs[i].va, segs[i].flags, 0, 0, segs[i].pages);
    if (c.force_enia) {
        for (uint32_t i = 0; i < c.npages; i++)
            if (!(c.pages[i].flags & HV_BLOCK_EL1)) c.pages[i].flags |= HV_BLOCK_ENIA;
    }

    if (c.npages == 0) {
        fprintf(stderr, "henge_aot: no input pages specified\n");
        usage();
        return 1;
    }
    if (!out_asm && !out_dylib) {
        fprintf(stderr, "henge_aot: specify --out-asm and/or --out-dylib\n");
        return 1;
    }

    build_page_index(&c);
    if (!c.pic_mode && c.llint_hi > c.llint_lo) {
        uint64_t span = c.llint_hi - c.llint_lo;
        uint32_t sh = 14u;
        while ((1ull << sh) < span && sh < 22u) sh++;
        if ((1ull << sh) >= span) {
            for (uint32_t pi = 0; pi < c.npages; pi++) {
                const AotPage *p = &c.pages[pi];
                if (!(p->flags & HV_BLOCK_EL1) && !p->is_multi_hash &&
                    p->guest_va >= c.llint_lo && p->guest_va < c.llint_hi) {
                    c.has_llint_table = 1;
                    c.llint_shift = sh;
                    break;
                }
            }
        }
    }
    pass1_scan_targets(&c);
    pass2_translate_pages(&c);

    IslandInfo *isl = NULL;
    uint32_t nisl = 0, total_words = 0;
    pass3_layout_and_patch(&c, &isl, &nisl, &total_words);

    char tmp_asm[512];
    const char *asm_path = out_asm;
    int unlink_tmp = 0;
    if (!asm_path) {
        snprintf(tmp_asm, sizeof tmp_asm, "%s.aot.S", out_dylib);
        asm_path = tmp_asm;
        unlink_tmp = 1;
    }
    pass4_emit_asm(&c, isl, nisl, total_words, asm_path);

    if (out_dylib) {
        char min_flag[64];
        if (!strcmp(sdk, "iphoneos"))
            snprintf(min_flag, sizeof min_flag, "-miphoneos-version-min=%s", min_os ? min_os : "17.0");
        else
            snprintf(min_flag, sizeof min_flag, "-mmacosx-version-min=%s", min_os ? min_os : "14.0");

        char *cc_argv[16];
        int k = 0;
        cc_argv[k++] = "xcrun";
        cc_argv[k++] = "--sdk";
        cc_argv[k++] = (char *)sdk;
        cc_argv[k++] = "clang";
        cc_argv[k++] = "-arch";
        cc_argv[k++] = "arm64";
        cc_argv[k++] = min_flag;
        cc_argv[k++] = "-dynamiclib";
        if (install_name) {
            cc_argv[k++] = "-install_name";
            cc_argv[k++] = (char *)install_name;
        }
        cc_argv[k++] = (char *)asm_path;
        cc_argv[k++] = "-o";
        cc_argv[k++] = (char *)out_dylib;
        cc_argv[k++] = NULL;
        if (run_cmd(cc_argv) != 0) {
            fprintf(stderr, "henge_aot: clang link failed for %s\n", out_dylib);
            return 1;
        }
        char *cs_argv[] = { "codesign", "-f", "-s", "-", (char *)out_dylib, NULL };
        if (run_cmd(cs_argv) != 0) {
            fprintf(stderr, "henge_aot: codesign failed for %s\n", out_dylib);
            return 1;
        }
        if (unlink_tmp) unlink(asm_path);
    }

    if (print_stats) {
        uint64_t tinsns = 0, thot = 0, tcold = 0, tsm = 0, thlp = 0, tnoent = 0;
        for (uint32_t pi = 0; pi < c.npages; pi++) {
            tinsns += c.pages[pi].ninsns;
            thot += c.pages[pi].hot.len;
            tcold += c.pages[pi].cold.len;
            tsm += c.pages[pi].nsm;
            thlp += c.pages[pi].nhlp;
            for (uint32_t j = 0; j < c.pages[pi].ninsns; j++)
                if (!c.pages[pi].insn_clean[j]) tnoent++;
        }
        printf("henge_aot: mode=%s pages=%u insns=%" PRIu64 " hot_words=%" PRIu64 " (%.2f w/i) "
               "cold_words=%" PRIu64 " (%.2f w/i) total_words=%u (%.2f w/i) no_entry=%" PRIu64 " (%.1f%%) slow_mem=%" PRIu64 " helpers=%" PRIu64 " hle_hooks=%u llint_br=%u\n",
               c.mem_mode == HV_AOT_MEM_WIN1 ? "win1" : "swtlb",
               c.npages, tinsns, thot, tinsns ? (double)thot / (double)tinsns : 0.0,
               tcold, tinsns ? (double)tcold / (double)tinsns : 0.0,
               total_words, tinsns ? (double)total_words / (double)tinsns : 0.0,
               tnoent, tinsns ? 100.0 * (double)tnoent / (double)tinsns : 0.0, tsm, thlp, c.hle_hooks, c.llint_br_hooks);
    }

    for (uint32_t pi = 0; pi < c.npages; pi++) {
        free(c.pages[pi].hot.data);
        free(c.pages[pi].cold.data);
        free(c.pages[pi].fix);
        free(c.pages[pi].sm);
        free(c.pages[pi].hlp);
    }
    free(c.pages);
    free(c.pht);
    free(isl);
    return 0;
}
