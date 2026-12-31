#include "translate.h"

#include <string.h>
#include <stdlib.h>

#include "classify.h"
#include "memop.h"
#include "mmu.h"
#include "window.h"
#include "operands.h"
#include "sysreg.h"

/* A block has two parts. The hot part is the code that runs every time: the translated
   instructions. The cold part is what hardly ever does: exits not chained yet, memory slow
   paths, branch-cache misses, and the literal pool. In a region of 1 MB (the reach of the
   short branches between them) hot parts grow from the bottom and cold parts from the top,
   so code that runs sits together. What runs is a small part of what a translation holds,
   and macOS runs so much code, so thinly, that how much fits in the CPU's caches and branch
   tables is a large part of how fast it goes. HV_K2=1: one part, in the order written.

   Each part is built in a static buffer and copied into the JIT region once. Branches between
   them are put right when it is known where they went (rel, hv_translate_place). */

#define MAX_WORDS 16384
#define MAX_LITS 2048
#define MAX_OOL 1024
#define WORDS_PER_INSN_MAX 96 /* stop the block before the buffer could overflow */
#define MAX_RELS 8192
#define MAX_ISLS (3 * MAX_OOL)
#define JIT_CHUNK_WORDS (256u * 1024) /* 1 MB: CBZ, B.cond and LDR (literal) reach both ways from anywhere in it */

/* The out-of-line exact recheck ends in a cbz back into the hot part, and that cbz
   reaches imm19 words: -1 MB .. +1 MB. The cold part sits at the far end of a chunk
   and the access it resumes at near the start of one, so the worst case is
   JIT_CHUNK_WORDS - 2 words back (see emit_ool and the cross-part patch in
   hv_translate_place, which writes a 19-bit field without a range check). */
_Static_assert(JIT_CHUNK_WORDS - 2 <= (1u << 18), "the out-of-line recheck's cbz must reach the hot part");

enum { FIX_LDR, FIX_ADR };

typedef struct {
    uint32_t at, kind, idx;
    uint8_t cold; /* the instruction is in the cold part */
} LitFix;

enum { OOL_EXIT, OOL_SLOW, OOL_SYS, OOL_MRS, OOL_MSR, OOL_EXC, OOL_GROUP };

typedef struct {
    uint32_t at;        /* the branch that jumps here */
    uint32_t at2;       /* optional second branch jumping to the same stub (e.g. store TBZ bit 0) */
    uint32_t join;      /* slow paths come back here */
    uint64_t pc;        /* exit target, or the guest PC of the slow-path instruction */
    uint32_t insn;
    uint8_t kind;
    uint8_t has_at2;
    uint8_t nrestore;
    uint8_t restore[4]; /* scratch registers to reload from cpu->spill first */
    /* Loads and stores: redo the TLB check exactly (the fast one rejects an
       access in a page's last HV_TLB_ADJ bytes) and go back if it passes. */
    uint8_t recheck, addr, t, u, bytes;
    uint64_t site;      /* guest PC of the instruction that branches out of line */
    uint32_t retry;     /* loads and stores: where their translation starts, to run again after a refill */
    uint32_t rflags;    /* hv_tlb_refill's flags for it (0: no refill, straight to the helper) */
    uint32_t flags;     /* the same for every load or store, with bit 9 only if a refill may do */
    uint8_t plain;      /* exits: an ordinary branch (see put_branch_exit); 2: one whose exit_req check is done already */
    uint8_t cold;       /* emitted from the cold part (e.g. a group's fallback plain copy) */
    uint8_t retry_hot;  /* retry offset lives in hot even though o->cold is set (windowed Lfull_cold) */
    uint8_t reload_win; /* reload HV_SCR1 (x13) = cpu->win_base in retry trampoline before jumping back to hot retry */
    uint8_t sp_tlb;     /* access checked cpu->sp_tlb[el_idx]: pass HV_REFILL_SPTLB to hv_tlb_refill */
} Ool;

/* Loads and stores on one base register, close together in a block: the first
   checks the TLB once for the whole range they touch and leaves the page's
   host addend in cpu->gaddend[slot]; the rest use it with no check of their
   own. If that check fails, the block runs a plain translation of the
   instructions from the first through `end` instead (copy_at) and comes back
   after them. See plan_groups. */
#define MAX_GROUPS 16
#define GROUP_SLOTS 4
#define GROUP_SPAN 4096      /* bytes one software-TLB group may cover (same 16 KB page) */
#define WIN_GROUP_SPAN 16384 /* bytes one windowed EL0 group may cover (guarded by 32 KB WGUARD) */
#define GROUP_INSNS 48       /* and instructions */
#define MAX_WIN_PROOFS 32    /* max intra-block hardware-window proofs per translated block */
typedef struct {
    int32_t lo, hi;       /* bytes touched, relative to the base at the first access */
    uint8_t store, base, slot, live, need_slot, win, win_reloaded, has_slot, has_align;
    uint16_t first, last, end;
    uint32_t copy_at;
} Group;

typedef struct {
    uint64_t next_pc;      /* guest PC immediately after the proving instruction (pc + 4) */
    uint32_t win_join_hot; /* hot word offset to rejoin when proof is unused */
    uint32_t rejoin_b[6];  /* cold word offsets of `B` instructions that rejoin hot (or exit if used) */
    uint8_t nrejoin;
} WinProof;

typedef struct {
    uint32_t hot[MAX_WORDS], cold[MAX_WORDS];
    uint32_t *w;        /* the part being written */
    uint32_t n;         /* its words so far */
    uint32_t other_n;   /* the other part's */
    int in_cold;        /* writing what belongs in the cold part */
    int flat;           /* HV_K2: all in one, in the order written */
    struct { uint32_t at, target; uint8_t from_cold; } rel[MAX_RELS]; /* a branch in one part to a word in the other */
    uint32_t nrel;
    struct { uint32_t at; uint8_t island, cold; } isl[MAX_ISLS]; /* branches to the shared code's islands */
    uint32_t nisl;
    struct { uint32_t at, join; uint8_t cold; } back[MAX_OOL]; /* a slow path's word that says how far before it the block goes on */
    uint32_t nback;
    uint32_t nhot, ncold; /* the finished block's parts in words, ncold with the pool */
    uint64_t pool[MAX_LITS];
    uint64_t pool_va_mask[MAX_LITS / 64];
    uint64_t pool_nodedup_mask[MAX_LITS / 64];
    uint32_t npool;
    LitFix fix[MAX_LITS];
    uint32_t nfix;
    Ool ool[MAX_OOL];
    uint32_t nool;
    struct {
        uint32_t slot, at, flags, stub, cond_at, xgen;
        uint32_t slot_at, xslot_at, xcheck_at, xkey_idx;
        uint64_t target, xpg, xpa;
        HvRam *xram;
        uint8_t cold, stub_cold, has_cond, xearly, is_cross, xsub;
    } site[MAX_OOL]; /* chainable exits: their slot, the B chaining patches, its stub, where to; the hot part's conditional branch to it if chaining may patch that too */
    struct { uint32_t at; uint64_t ret; uint8_t cold, plus1; } call_hi[64];
    uint32_t ncall_hi;
    struct { uint32_t at; uint64_t cva; uint8_t el_idx, reg; } const_tlb[64];
    uint32_t nconst_tlb;
    struct { uint64_t got_va; uint16_t pool_idx, site_idx; } tpl_got[4];
    uint32_t ntpl_got;
    struct { uint16_t hot_at, cold_at; } wft[MAX_RELS];
    uint32_t nwft;
    uint8_t tpl_ok;
    uint8_t next_is_ret;
    int site_direct;    /* the exit just written needs nothing done before its B: no check, no restores */
    uint32_t nsite;
    uint32_t place_seg;
    uint32_t pool_at;    /* where the literal pool is, in the cold part */
    uint32_t flags;
    int slow_mem;
    uint64_t page;       /* guest VA of the 16 KB page the block is in */
    uint64_t block_va;   /* guest VA of instruction 0 in this block */
    uint64_t block_pa;   /* guest PA of instruction 0 in this block */
    int no_ijc;          /* indirect branches always go to the dispatcher (breakpoints, tests' stop PC) */
    HvMachine *m;
    uint64_t cur_pc;     /* guest PC of the instruction being translated (or whose out-of-line exit is) */
    /* Grouped accesses (Group). */
    Group grp[MAX_GROUPS];
    uint32_t ngrp;
    int8_t gid[HV_MAX_BLOCK_INSNS];     /* the group an instruction is in, or -1 */
    uint8_t grole[HV_MAX_BLOCK_INSNS];  /* 1: its first access, 2: a later one */
    int32_t goff[HV_MAX_BLOCK_INSNS];   /* the access's address minus the base at the group's first */
    uint8_t is_gend[HV_MAX_BLOCK_INSNS]; /* 1 at the last instruction of a live group (clears pinned group state) */
    uint32_t after[HV_MAX_BLOCK_INSNS + 1]; /* where each instruction's translation ends; [ntrans] is after trailing rc_flush */
    uint32_t insn_off[HV_MAX_BLOCK_INSNS];  /* hot word offset at start of guest instruction i */
    uint8_t insn_clean[HV_MAX_BLOCK_INSNS]; /* 1 if instruction i starts with no live pin_grp/pin_win/rc/group assumption */
    uint8_t is_merge[HV_MAX_BLOCK_INSNS];   /* 1 if an earlier inlined forward branch targets guest instruction i */
    uint8_t is_loop_hdr[HV_MAX_BLOCK_INSNS]; /* 1 if a later inlined backward branch targets guest instruction i */
    uint8_t kind[HV_MAX_BLOCK_INSNS];       /* cached hv_classify(code[i]) for the current block */
    uint8_t gpr_fields[HV_MAX_BLOCK_INSNS]; /* cached hv_gpr_fields(code[i]) for HV_INSN_COPY */
    uint8_t in_grp[HV_MAX_BLOCK_INSNS];     /* 1 if instruction i lies inside (g->first, g->last] of a live group */
    uint8_t win_live_after[HV_MAX_BLOCK_INSNS]; /* 1 if a later instruction in this block may consume pin_win (x13=win_base) */
    uint8_t memop_state[HV_MAX_BLOCK_INSNS]; /* 0: undecoded, 1: valid HvMemOp, 2: invalid */
    uint32_t memop_insn[HV_MAX_BLOCK_INSNS];
    HvMemOp memop[HV_MAX_BLOCK_INSNS];
    struct { uint32_t at, ti; } fwd[MAX_OOL]; /* inlined forward conditional branches patched once insn_off[ti] is known */
    uint32_t nfwd;
    uint32_t sb_safe_end;                   /* exclusive upper bound of guest indices reachable for forward inlining */
    uint64_t inline_b_mask;                 /* bit i = plain forward B at i continues an if/else superblock diamond */
    uint64_t dead_after_mask;               /* bit i = terminating RET/BR/B at i followed by a reachable forward target at i+1 */
    int8_t merge_pin1[64], merge_pin2[64];  /* incoming pinned group meet state at forward merge targets */
    uint8_t merge_pin_seen[64], merge_pin_kill[64];
    uint8_t merge_win[64], merge_win_seen[64]; /* incoming pin_win (0 none, 1 win/kwin/swin, 2 win2) meet state at forward merge targets */
    uint32_t merge_win_ok[64];              /* incoming win_ok_mask meet at forward merge targets */
    int16_t merge_win_lo[64][32];           /* incoming min signed offset from proven V0 */
    int16_t merge_win_hi[64][32];           /* incoming max signed offset from proven V0 */
    uint32_t merge_win_deps[64][32];        /* incoming union of WinProof deps */
    uint8_t merge_win_kind[64][32];         /* incoming window proof kind (1=win1, 2=win2a) */
    uint8_t merge_win_ok_seen[64];
    uint32_t cur_i;
    int nogroup;                        /* translating plain (copies, or the retry when they do not fit) */
    int pin_grp;                        /* group index when host x15 (HV_SCR2) holds base_at_first + lo + addend, else -1 */
    int pin_win;                        /* 1 when host x13 holds cpu->win_base/kwin_base/swin_base, 2 for win2_base */
    int pin_grp2;                       /* second pinned group index in host x13 (HV_SCR1) when !pin_win, else -1 */
    int8_t rc_guest[3];                 /* guest stolen reg (12, 13, 14, 15, 18) cached in host {12, 13, 15}, or -1 */
    uint8_t rc_dirty, rc_lru;           /* dirty bit per slot (0..2) and round-robin eviction cursor */
    uint8_t val_kind[32];               /* 0: unknown, 1: const VA (ADR/ADRP/ADD#imm), 2: 64-bit load from const VA */
    uint32_t dispatch_mask;             /* bit r = reg r holds a jump-table/computed-goto target (skip 2-way PIC on BR) */
    uint32_t sp_derived_mask;           /* bit r = reg r is SP/FP or derived via ADD/SUB/MOV from SP/FP (keep win1-first) */
    uint32_t win_ok_mask;               /* bit r (0..31, 31=SP): reg r proven within [win_ok_lo[r], win_ok_hi[r]] of V0 */
    int16_t win_ok_lo[32];
    int16_t win_ok_hi[32];
    uint32_t win_ok_deps[32];           /* bitmask of WinProof indices that reg r's proof depends on */
    uint8_t win_ok_kind[32];            /* 1: win1 proof, 2: win2a proof */
    WinProof win_proof[MAX_WIN_PROOFS];
    uint32_t nwin_proof;
    uint32_t win_proof_used_mask;
    uint8_t in_excl;                    /* >0 inside translate_excl or inlined leaf (may consume, must not create) */
    int8_t win_proof_made_rn;           /* rn that just created a fresh WinProof in translate_mem, or -1 */
    uint8_t unroll_keep_win;            /* 1 while emitting unrolled loop iterations so pin_win stays live across copies */
    uint64_t val_addr[32];
    const uint32_t *page_host;          /* host 16 KB page for same-page leaf BL inlining, or NULL */
    const uint32_t *src_code;           /* guest instruction array for current block (tiny self-loop unrolling) */
    uint64_t extra_submask;             /* extra 256-byte code_sub bits covered by inlined same-page leaves */
    uint64_t win_cva_min, win_cva_max;  /* [min, max] range of const-VA windowed accesses that skipped put_win_check */
    uint64_t swin_cva_min, swin_cva_max; /* [min, max] range of const-VA [6,14GB) swin reads that skipped check */
    int overflow;
} Emit;

static __thread Emit E; /* each CPU translates on its own thread, outside the translation lock */

static inline int get_memop(Emit *e, uint32_t i, uint32_t insn, HvMemOp *out) {
    if (i < HV_MAX_BLOCK_INSNS && e->memop_state[i] && e->memop_insn[i] == insn) {
        if (e->memop_state[i] == 1) {
            *out = e->memop[i];
            return 0;
        }
        return -1;
    }
    int r = hv_mem_decode(insn, out);
    if (i < HV_MAX_BLOCK_INSNS && !e->memop_state[i]) {
        e->memop_insn[i] = insn;
        e->memop_state[i] = (uint8_t)(r == 0 ? 1 : 2);
        if (r == 0) e->memop[i] = *out;
    }
    return r;
}

/* ---- encodings ---- */

#define STR_X(t, n, off) (0xf9000000u | ((uint32_t)(off) / 8) << 10 | (n) << 5 | (t))
#define LDR_X(t, n, off) (0xf9400000u | ((uint32_t)(off) / 8) << 10 | (n) << 5 | (t))
#define STP_X(t1, t2, n, off) (0xa9000000u | ((((uint32_t)(off) / 8) & 0x7f) << 15) | (t2) << 10 | (n) << 5 | (t1))
#define STP_X_S(t1, t2, n, off) (0xa9000000u | (((uint32_t)((int32_t)(off) / 8) & 0x7f) << 15) | (t2) << 10 | (n) << 5 | (t1))
#define LDP_X(t1, t2, n, off) (0xa9400000u | ((((uint32_t)(off) / 8) & 0x7f) << 15) | (t2) << 10 | (n) << 5 | (t1))
#define LDP_X_S(t1, t2, n, off) (0xa9400000u | (((uint32_t)((int32_t)(off) / 8) & 0x7f) << 15) | (t2) << 10 | (n) << 5 | (t1))
#define BR_X(n) (0xd61f0000u | (n) << 5)
#define BLR_X(n) (0xd63f0000u | (n) << 5)
#define SBFM_X(d, n, immr, imms) (0x93400000u | (immr) << 16 | (imms) << 10 | (n) << 5 | (d))
#define UBFM_X(d, n, immr, imms) (0xd3400000u | (immr) << 16 | (imms) << 10 | (n) << 5 | (d))
#define BFM_X(d, n, immr, imms) (0xb3400000u | (immr) << 16 | (imms) << 10 | (n) << 5 | (d))
#define HV_HOST_CPU 14u /* host register holding &cpu->x[0] (frees guest x28 for JSC notCellMaskRegister) */
#define HV_SCR0 12u     /* free host scratch 0 (guest x12 lives in HvCpu) */
#define HV_SCR1 13u     /* free host scratch 1 (guest x13 lives in HvCpu; also pin_win / pin_grp2) */
#define HV_SCR2 15u     /* free host scratch 2 (guest x15 lives in HvCpu; also pin_grp) */
#define B_OP 0x14000000u
#define MOV_X(d, m) (0xaa0003e0u | (m) << 16 | (d))
#define ADD_SP_TO(d) (0x910003e0u | (d)) /* add xd, sp, #0: what mov from SP is (an ORR would read XZR) */
#define ADD_LSL(d, n, m, sh) (0x8b000000u | (m) << 16 | (sh) << 10 | (n) << 5 | (d))
#define SUB_LSL(d, n, m, sh) (0xcb000000u | (m) << 16 | (sh) << 10 | (n) << 5 | (d))
#define SUB_X(d, n, m) (0xcb000000u | (m) << 16 | (n) << 5 | (d))
#define ADD_EXT(d, n, m, opt, sh) (0x8b200000u | (m) << 16 | (opt) << 13 | (sh) << 10 | (n) << 5 | (d))
#define EOR_LSR(d, n, m, sh) (0xca400000u | (uint32_t)(m) << 16 | (uint32_t)(sh) << 10 | (uint32_t)(n) << 5 | (uint32_t)(d))

static void put(Emit *e, uint32_t w);

/* T = pointer just past the TLB entry for the page of the address in register va, for table `table`
   (0 EL0, 1 EL1, 2 EL1 with PAN). Returns the small negative offset (-16..-64) from T to the entry's
   first field (tag), so LDP loads (tag, addend) at +0 in one op. */
static int32_t put_tlb_slot(Emit *e, int T, int U, int va, int table) {
    if (hv_tlb_tmajor) {
        int pt = hv_tlb_phys_table(table);
        if (pt && U != va && U != T) {
            /* Compute the table base off HV_HOST_CPU (0-dep on va) in parallel with UBFX. */
            put(e, 0xd1400000u | (uint32_t)pt * (HV_TLB_SIZE * 16 / 4096) << 10 | HV_HOST_CPU << 5 | (uint32_t)T);
            put(e, UBFM_X(U, va, HV_TLB_PAGE_BITS, HV_TLB_PAGE_BITS + HV_TLB_BITS - 1));
            put(e, SUB_LSL(T, T, U, 4));
            return -16;
        }
        put(e, UBFM_X(T, va, HV_TLB_PAGE_BITS, HV_TLB_PAGE_BITS + HV_TLB_BITS - 1));
        put(e, SUB_LSL(T, HV_HOST_CPU, T, 4));
        if (pt) put(e, 0xd1400000u | (uint32_t)pt * (HV_TLB_SIZE * 16 / 4096) << 10 | (uint32_t)T << 5 | (uint32_t)T); /* sub T, T, #table's offset */
        return -16;
    }
    put(e, UBFM_X(T, va, HV_TLB_PAGE_BITS, HV_TLB_PAGE_BITS + HV_TLB_BITS - 1));
    put(e, SUB_LSL(T, HV_HOST_CPU, T, 6));
    return -16 - table * HV_CPU_TLB_EL;
}
#define CBNZ_X(t) (0xb5000000u | (t))
#define CBZ_X(t) (0xb4000000u | (t))
#define TBZ_X(t, b) (0x36000000u | ((uint32_t)(b) >> 5) << 31 | ((uint32_t)(b) & 31u) << 19 | (uint32_t)(t))
#define ORR_X_IMM1(d, n) (0xb2400000u | (uint32_t)(n) << 5 | (uint32_t)(d))

static void patch_branch(uint32_t *w, int64_t off);

static inline int64_t sext(uint64_t v, int bits) {
    return (int64_t)(v << (64 - bits)) >> (64 - bits);
}

static void put(Emit *e, uint32_t w) {
    if (e->n < MAX_WORDS) e->w[e->n] = w;
    e->n++;
}

/* Code shared by all blocks, for what they seldom do. It is in the program, out of a B's reach, so each piece of
   the JIT region starts with a branch to each (chunk_take): a block's side of it is a B and a few words of data. */
enum { ISLAND_SLOW, ISLAND_EXIT, ISLAND_CHAIN, ISLAND_XJUMP, ISLAND_IJC, ISLAND_RET, ISLAND_GREFILL, ISLAND_PIC_MISS, ISLANDS };
static const uint32_t islands[ISLANDS * 2] = {
    /* the register is one the site has no use for */
    [2 * ISLAND_SLOW] = LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_SLOW_THUNK), BR_X(HV_SCR1),         /* x12 = the address, x15 = the data after the B */
    [2 * ISLAND_EXIT] = LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_EXIT_THUNK), BR_X(HV_SCR0),         /* x15 = the PC to leave with */
    [2 * ISLAND_CHAIN] = LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_CHAIN_SLOT), BR_X(HV_SCR2),        /* x13 = the exit's slot */
    [2 * ISLAND_XJUMP] = LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_XJUMP_SLOT), BR_X(HV_SCR2),        /* likewise */
    [2 * ISLAND_IJC] = LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_IJC_MISS), BR_X(HV_SCR0),            /* x15 = the branch cache's tag, x13 = the block's flags */
    [2 * ISLAND_RET] = LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_RET_MISS), BR_X(HV_SCR0),            /* x15 = the VA, x13 = the block's flags */
    [2 * ISLAND_GREFILL] = LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_REFILL_THUNK), BR_X(HV_SCR2),    /* x12 = address, x13 = {rflags; b retry; b copy} */
    [2 * ISLAND_PIC_MISS] = LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_PIC_MISS), BR_X(HV_SCR2),       /* x12 = VA, x13 = pic_off | flags, spill[0] = pic_tag */
};

static int compact(const Emit *e) {
    return hv_knob[HV_K_COMPACT] && hv_tlb_tmajor && !e->no_ijc;
}

static void put_island(Emit *e, int island) {
    if (e->nisl < MAX_ISLS) {
        e->isl[e->nisl].at = e->n, e->isl[e->nisl].island = (uint8_t)island, e->isl[e->nisl].cold = (uint8_t)(e->in_cold && !e->flat);
        e->nisl++;
    } else {
        e->overflow = 1;
    }
    put(e, B_OP);
}

/* xR = value < 2^32 */
static void put_small(Emit *e, int reg, uint32_t value) {
    put(e, 0xd2800000u | (value & 0xffff) << 5 | (uint32_t)reg);
    if (value >> 16) put(e, 0xf2a00000u | (value >> 16) << 5 | (uint32_t)reg);
}

/* Fixed 2-word MOVZ+MOVK so PA template clones can patch a fresh slot index in place. */
static void put_small2(Emit *e, int reg, uint32_t value) {
    put(e, 0xd2800000u | (value & 0xffffu) << 5 | (uint32_t)reg);
    put(e, 0xf2a00000u | (value >> 16) << 5 | (uint32_t)reg);
}

static inline void patch_small2(uint32_t *w, int reg, uint32_t value) {
    w[0] = 0xd2800000u | (value & 0xffffu) << 5 | (uint32_t)reg;
    w[1] = 0xf2a00000u | (value >> 16) << 5 | (uint32_t)reg;
}

/* Write the cold part for a while. */
static void cold_on(Emit *e) {
    e->in_cold = 1;
    if (e->flat) return;
    uint32_t n = e->n;
    e->n = e->other_n, e->other_n = n;
    e->w = e->cold;
}

static void cold_off(Emit *e) {
    e->in_cold = 0;
    if (e->flat) return;
    uint32_t n = e->n;
    e->n = e->other_n, e->other_n = n;
    e->w = e->hot;
}

/* The branch at `at` in one part goes to `target` in that part or the other. */
static void plink(Emit *e, uint32_t at, int from_cold, uint32_t target, int to_cold) {
    if (e->flat || from_cold == to_cold) {
        uint32_t *w = e->flat || !from_cold ? e->hot : e->cold;
        patch_branch(&w[at], (int64_t)target - at);
        return;
    }
    if (e->nrel < MAX_RELS) {
        e->rel[e->nrel].at = at, e->rel[e->nrel].target = target, e->rel[e->nrel].from_cold = (uint8_t)from_cold;
        e->nrel++;
    } else {
        e->overflow = 1;
    }
}

/* To the next word to be written. */
static void link_here(Emit *e, uint32_t at, int from_cold) {
    plink(e, at, from_cold, e->n, e->in_cold);
}

/* xR = value with MOVZ or MOVN and then MOVKs, if that takes at most max instructions. */
static int put_mov_imm(Emit *e, int reg, uint64_t value, int max) {
    int zeros = 0, ones = 0;
    for (int i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(value >> 16 * i);
        zeros += h == 0, ones += h == 0xffff;
    }
    int inverted = ones > zeros; /* kernel addresses: start from all ones */
    int n = 4 - (inverted ? ones : zeros);
    if ((n ? n : 1) > max) return 0;
    uint16_t skip = inverted ? 0xffff : 0;
    int first = 1;
    for (uint32_t i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(value >> 16 * i);
        if (h == skip) continue;
        if (first) put(e, (inverted ? 0x92800000u : 0xd2800000u) | i << 21 | (uint32_t)(inverted ? (uint16_t)~h : h) << 5 | (uint32_t)reg);
        else put(e, 0xf2800000u | i << 21 | (uint32_t)h << 5 | (uint32_t)reg); /* movk */
        first = 0;
    }
    if (first) put(e, (inverted ? 0x92800000u : 0xd2800000u) | (uint32_t)reg); /* 0 or all ones */
    return 1;
}

/* ldr xR, =value. The pool sits after the cold code, so a hot block's literal is a load from a line the data
   cache rarely holds (5% of translated-code samples on the Mac): values that take at most three MOVZ/MOVN/MOVK
   (nearly all addresses, user and kernel) can be built in the register instead, in as many words: HV_MOVIMM=1
   (off: no measured gain on the Mac mix, 2026-11-08).
   When is_va is set and PA templates are active, keep the VA in the literal pool and mark pool_va_mask[idx]
   so cloning the template to another 16 KB-aligned VA relocates by adding delta to pool[idx]. */
static void put_pool_lit(Emit *e, int reg, uint64_t value, int is_va, int no_dedup, uint32_t *out_idx) {
    /* Up to 2-instruction MOVZ/MOVN+MOVK is <=8 B total vs 4 B LDR + 8 B pool (12 B) with 0 D-cache load. */
    if (!no_dedup && (!is_va || !e->tpl_ok) && put_mov_imm(e, reg, value, hv_knob[HV_K_MOVIMM] ? 3 : 2)) return;
    uint32_t idx = e->npool;
    if (!no_dedup) {
        for (uint32_t i = 0; i < e->npool; i++) {
            if ((e->pool_nodedup_mask[i >> 6] >> (i & 63)) & 1ull) continue;
            int iv = (int)((e->pool_va_mask[i >> 6] >> (i & 63)) & 1ull);
            if (iv == !!is_va && e->pool[i] == value) {
                idx = i;
                break;
            }
        }
    }
    if (idx == e->npool) {
        if (e->npool >= MAX_LITS) {
            e->overflow = 1;
            idx = MAX_LITS - 1;
        } else {
            e->pool[e->npool] = value;
            if (is_va) e->pool_va_mask[idx >> 6] |= 1ull << (idx & 63);
            if (no_dedup) e->pool_nodedup_mask[idx >> 6] |= 1ull << (idx & 63);
            e->npool++;
        }
    }
    if (e->nfix < MAX_LITS) e->fix[e->nfix++] = (LitFix){e->n, FIX_LDR, idx, (uint8_t)(e->in_cold && !e->flat)};
    else e->overflow = 1;
    put(e, 0x58000000u | reg);
    if (out_idx) *out_idx = idx;
}

static void put_lit(Emit *e, int reg, uint64_t value) {
    put_pool_lit(e, reg, value, 0, 0, NULL);
}

static void put_va_lit(Emit *e, int reg, uint64_t value) {
    put_pool_lit(e, reg, value, 1, 0, NULL);
}

/* adr xR, <16-byte HvHelperInfo in the pool> */

static void put_ool(Emit *e, Ool o) {
    o.at = e->n - 1; /* the branch just emitted */
    o.site = e->cur_pc;
    o.cold = (uint8_t)(e->in_cold && !e->flat);
    e->ool[e->nool++] = o;
}

/* Guest x0/x1 are saved, x0 = target = cpu->pc. Jumps to the target block
   through the indirect-branch cache for this block's flags if it is there and
   nobody asked the CPU to leave, else leaves for the dispatcher (which fills
   the cache). A hit reloads guest x0 and x1, which the hash used as scratch,
   and enters the block directly: no block has a prologue. Tags are VA ^ salt;
   the salt changes when mappings or code do. */
/* Jump to the guest VA in host x15 through the indirect-branch cache for this
   block's flags. Guest x0/x1 stay in their registers on the hit path, and
   nothing is stored: the target block just runs. A miss (or exit_req) saves
   x0/x1 and pc and leaves for the dispatcher, which fills the cache. */
static void put_boost_br(Emit *e, int target_reg) {
    if (!e->m || !e->m->aot || (e->flags & HV_BLOCK_EL1)) {
        put(e, BR_X(target_reg));
        return;
    }
    if (target_reg != (int)HV_SCR0) put(e, MOV_X(HV_SCR0, target_reg));
    put(e, SBFM_X(HV_SCR2, HV_SCR0, 48, 63));              /* asr x15, x12, #48 */
    put(e, UBFM_X(HV_SCR2, HV_SCR2, 50, 49));              /* lsl x15, x15, #14 */
    put(e, STR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_AOT_SLIDE)); /* cpu->aot_slide = slide */
    put(e, UBFM_X(HV_SCR0, HV_SCR0, 0, 47));               /* x12 &= 0xffffffffffff */
    if (hv_window_enabled()) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
    put(e, BR_X(HV_SCR0));
}

static void put_ijc_jump_reg(Emit *e, int check, int src) {
    if (e->no_ijc) {
        put(e, STP_X(0, 1, HV_HOST_CPU, 0));
        put(e, MOV_X(0, src));
        put(e, STR_X(0, HV_HOST_CPU, HV_CPU_PC));
        put(e, LDR_X(1, HV_HOST_CPU, HV_CPU_EXIT));
        put(e, BR_X(1));
        return;
    }
    int p0 = e->in_cold;
    uint32_t to_exit = 0;
    if (check) {
        put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR0); /* ldr w12, [x14, #exit_req] */
        to_exit = e->n;
        put(e, 0x35000000u | HV_SCR0);                      /* cbnz w12, exit (src still holds the VA) */
    }
    /* The tag, VA ^ salt, also picks the slot (hv_ijc_index). Because salt is zero in bits 47..0,
       (salt >> 16) is zero in bits 31..0 (below HV_IJC_BITS), so (src ^ (src >> 16)) ^ (tag >> 46)
       matches (tag ^ (tag >> 16) ^ (tag >> 46)) in all slot bits while cutting one EOR off the chain.
       For EL0 blocks in the dyld shared region [6 GB, 14 GB), probe ijc_shared_salt first (93%+ of
       targets live under shared salt, e.g. JSC LLInt / WebKit computed-goto dispatch); _hv_ijc_miss_thunk
       recovers VA via bit 4 (flags | 16) and probes per-ASID ijc_salt[0] on a miss. */
    int use_shared = !(e->flags & HV_BLOCK_EL1) &&
                     (((e->block_va & 0x00ffffffffffffffull) - 0x180000000ull) < (256ull << 25));
    uint32_t salt = use_shared ? HV_CPU_IJC_SHARED_SALT : (HV_CPU_IJC_SALT + 8 * (e->flags & HV_BLOCK_EL1));
    uint32_t tab = HV_CPU_IJC_TAB + 8 * (e->flags & (HV_IJC_TABLES - 1));
    if (src != (int)HV_SCR2) {
        put(e, LDR_X(HV_SCR2, HV_HOST_CPU, salt));
        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, tab));
        put(e, 0xca400000u | (uint32_t)src << 16 | 16 << 10 | (uint32_t)src << 5 | HV_SCR1); /* eor x13, src, src, lsr #16 */
        put(e, 0xca000000u | HV_SCR2 << 16 | (uint32_t)src << 5 | HV_SCR2);                  /* eor x15, src, x15: the tag */
        put(e, 0xca400000u | HV_SCR2 << 16 | 46 << 10 | HV_SCR1 << 5 | HV_SCR1);             /* eor x13, x13, x15, lsr #46 */
        put(e, UBFM_X(HV_SCR1, HV_SCR1, 2, 2 + HV_IJC_BITS - 2));                            /* ubfx x13, x13, #2, #bits - 1: the set */
    } else {
        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, salt));
        put(e, 0xca400000u | HV_SCR2 << 16 | 16 << 10 | HV_SCR2 << 5 | HV_SCR1);             /* eor x13, x15, x15, lsr #16 */
        put(e, 0xca000000u | HV_SCR0 << 16 | HV_SCR2 << 5 | HV_SCR2);                        /* eor x15, x15, x12: the tag */
        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, tab));
        put(e, 0xca400000u | HV_SCR2 << 16 | 46 << 10 | HV_SCR1 << 5 | HV_SCR1);             /* eor x13, x13, x15, lsr #46 */
        put(e, UBFM_X(HV_SCR1, HV_SCR1, 2, 2 + HV_IJC_BITS - 2));
    }
    put(e, ADD_LSL(HV_SCR0, HV_SCR0, HV_SCR1, 5));
    put(e, LDP_X(HV_SCR1, HV_SCR0, HV_SCR0, 0));              /* way 0: x13 = tag, x12 = target in one load */
    put(e, 0xca000000u | HV_SCR2 << 16 | HV_SCR1 << 5 | HV_SCR1); /* eor x13, x13, x15 */
    uint32_t to_way1 = e->n;
    put(e, CBNZ_X(HV_SCR1));
    put_boost_br(e, HV_SCR0);                                   /* hit: x0, x1 are the guest's */
    if (!p0) cold_on(e);
    link_here(e, to_way1, p0);
    /* Way 0 missed: recompute set pointer in cold code and check way 1 with one LDP. */
    put(e, 0xca400000u | HV_SCR2 << 16 | 16 << 10 | HV_SCR2 << 5 | HV_SCR1); /* eor x13, x15, x15, lsr #16 */
    put(e, 0xca400000u | HV_SCR2 << 16 | 46 << 10 | HV_SCR1 << 5 | HV_SCR1); /* eor x13, x13, x15, lsr #46 */
    put(e, UBFM_X(HV_SCR1, HV_SCR1, 2, 2 + HV_IJC_BITS - 2));
    put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_IJC_TAB + 8 * (e->flags & (HV_IJC_TABLES - 1))));
    put(e, ADD_LSL(HV_SCR0, HV_SCR0, HV_SCR1, 5));
    put(e, LDP_X(HV_SCR1, HV_SCR0, HV_SCR0, 16));             /* way 1: x13 = tag, x12 = target */
    put(e, 0xca000000u | HV_SCR2 << 16 | HV_SCR1 << 5 | HV_SCR1);
    uint32_t to_miss = e->n;
    put(e, CBNZ_X(HV_SCR1));
    put_boost_br(e, HV_SCR0);
    patch_branch(&e->w[to_miss], (int64_t)e->n - to_miss);    /* miss: x15 is the tag, so the VA is x15 ^ salt */
    if (compact(e)) {
        put_small(e, HV_SCR1, e->flags | (use_shared ? 16u : 0u));
        put_island(e, ISLAND_IJC);
        if (check) {
            link_here(e, to_exit, p0);
            if (src != (int)HV_SCR2) put(e, MOV_X(HV_SCR2, src));
            put_island(e, ISLAND_EXIT);
        }
        if (!p0) cold_off(e);
        return;
    }
    put(e, LDR_X(HV_SCR1, HV_HOST_CPU, salt));
    put(e, 0xca000000u | HV_SCR2 << 16 | HV_SCR1 << 5 | HV_SCR1); /* eor x13, x13, x15: the VA */
    put(e, STR_X(30, HV_HOST_CPU, HV_CPU_X(30)));
    put(e, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_IJC_THUNK));
    put(e, BLR_X(HV_SCR2));                                   /* the block exists? then the thunk goes there */
    put(e, e->flags);
    put(e, STP_X(0, 1, HV_HOST_CPU, 0));
    put(e, MOV_X(0, HV_SCR1));
    if (check) {
        uint32_t to_common = e->n;
        put(e, B_OP);
        link_here(e, to_exit, p0);                          /* exit_req: src is the VA */
        put(e, STP_X(0, 1, HV_HOST_CPU, 0));
        put(e, MOV_X(0, src));
        patch_branch(&e->w[to_common], (int64_t)e->n - to_common);
    }
    put(e, STR_X(0, HV_HOST_CPU, HV_CPU_PC));
    put_va_lit(e, 1, e->cur_pc);                               /* say where, for --stats */
    put(e, STR_X(1, HV_HOST_CPU, HV_CPU_MISS_SITE));
    put(e, LDR_X(1, HV_HOST_CPU, HV_CPU_EXIT));
    put(e, BR_X(1));
    if (!p0) cold_off(e);
}

static void put_ijc_jump(Emit *e, int check) {
    put_ijc_jump_reg(e, check, HV_SCR2);
}

/* L1d-resident per-site 2-way PIC in front of the 4 MiB IJC for BR/BLR (flags 0 or EL1+SPX+PAN).
   Hot path checks Way 0 directly off x14 (0 extra hot words); cold path checks Way 1 on the same
   cache line before falling through to the 2-way IJC and demoting Way 0 -> Way 1 on refill.
   Tags use ret_salt[bank], saved to spill[0] before the cold IJC lookup so concurrent remote TLBIs that
   bump ret_salt can never race a stale target into pic_tab. */
static void put_pic_ijc_jump_reg(Emit *e, int check, int src, uint64_t pc) {
    int p0 = e->in_cold;
    uint32_t bank = (e->flags & HV_BLOCK_EL1) ? 1u : 0u;
    uint64_t site_pa = e->block_pa + (pc - e->block_va);
    uint32_t bits = bank ? HV_PIC_EL1_BITS : HV_PIC_EL0_BITS;
    uint32_t set_bytes = bank ? 32u : 64u;
    uint32_t pic_id = (uint32_t)(((site_pa >> 2) ^ (site_pa >> 11)) & ((1u << bits) - 1u));
    uint32_t pic_off = HV_CPU_PIC_TAB + (bank ? HV_PIC_EL0_BYTES : 0u) + pic_id * set_bytes;
    _Static_assert(HV_CPU_PIC_TAB + HV_PIC_EL0_BYTES + HV_PIC_EL1_BYTES <= 32768u, "pic_tab fits in direct LDR_X/STR_X imm12");
    uint32_t to_exit = 0;
    if (check) {
        put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR0); /* ldr w12, [x14, #exit_req] */
        to_exit = e->n;
        put(e, 0x35000000u | HV_SCR0);                                   /* cbnz w12, exit */
    }
    uint32_t to_miss1;
    if (src == (int)HV_SCR2) {
        /* Keep exact VA in x15 across the check so a concurrent ret_salt bump can never corrupt the miss VA.
           Empty pic_tab tags are odd (1); valid guest PCs have bit 0 == 0 and ret_salt uses bits 63..48,
           so VA ^ ret_salt can never equal an empty tag (eliminating a hot CBZ_X guard). */
        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_RET_SALT(bank)));
        put(e, LDR_X(HV_SCR1, HV_HOST_CPU, pic_off));                            /* Way 0 direct x14-indexed PIC tag (0 ALU dep) */
        put(e, 0xca000000u | HV_SCR0 << 16 | HV_SCR2 << 5 | HV_SCR0);            /* eor x12, x15, ret_salt = pic_tag */
        put(e, 0xca000000u | HV_SCR0 << 16 | HV_SCR1 << 5 | HV_SCR1);            /* eor x13, x13, x12 */
        to_miss1 = e->n;
        put(e, CBNZ_X(HV_SCR1));
        put(e, LDR_X(HV_SCR1, HV_HOST_CPU, pic_off + 8u));                       /* Way 0 target (x12 still = pic_tag) */
        put_boost_br(e, HV_SCR1);
    } else {
        put(e, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_RET_SALT(bank)));
        put(e, 0xca000000u | HV_SCR2 << 16 | (uint32_t)src << 5 | HV_SCR2);      /* eor x15, src, ret_salt */
        put(e, LDR_X(HV_SCR1, HV_HOST_CPU, pic_off));                            /* Way 0 tag + target (0 ALU dep) */
        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, pic_off + 8u));
        put(e, 0xca000000u | HV_SCR2 << 16 | HV_SCR1 << 5 | HV_SCR1);            /* eor x13, x13, x15 */
        to_miss1 = e->n;
        put(e, CBNZ_X(HV_SCR1));
        put_boost_br(e, HV_SCR0);
    }
    if (!p0) cold_on(e);
    link_here(e, to_miss1, p0);
    /* Way 1 (and Ways 2-3 for 4-way EL0, all in 1 L1d cache line): catches polymorphic C++ vtables & JSC ICs. */
    uint32_t tag_reg = src == (int)HV_SCR2 ? HV_SCR0 : HV_SCR2;
    uint32_t nways = bank ? 2u : 4u;
    for (uint32_t w = 1u; w < nways; w++) {
        put(e, LDR_X(HV_SCR1, HV_HOST_CPU, pic_off + w * 16u));
        put(e, 0xca000000u | tag_reg << 16 | HV_SCR1 << 5 | HV_SCR1);            /* eor x13, x13, pic_tag */
        uint32_t to_wn_miss = e->n;
        put(e, CBNZ_X(HV_SCR1));
        put(e, LDR_X(HV_SCR1, HV_HOST_CPU, pic_off + w * 16u + 8u));
        put_boost_br(e, HV_SCR1);
        patch_branch(&e->w[to_wn_miss], (int64_t)e->n - to_wn_miss);
    }
    /* Save pic_tag BEFORE reading the 2-way IJC so any concurrent ret_salt bump invalidates the fill. */
    put(e, STR_X(tag_reg, HV_HOST_CPU, HV_CPU_SPILL(0)));
    if (compact(e)) {
        put(e, MOV_X(HV_SCR0, src));
        put_small(e, HV_SCR1, pic_off | (e->flags & 15u));
        put_island(e, ISLAND_PIC_MISS);
        if (check) {
            link_here(e, to_exit, p0);
            if (src != (int)HV_SCR2) put(e, MOV_X(HV_SCR2, src));
            put_island(e, ISLAND_EXIT);
        }
        if (!p0) cold_off(e);
        return;
    }
    uint32_t salt = HV_CPU_IJC_SALT + 8u * bank;
    uint32_t tab = HV_CPU_IJC_TAB + 8u * (e->flags & (HV_IJC_TABLES - 1));
    put(e, LDR_X(HV_SCR2, HV_HOST_CPU, salt));
    put(e, LDR_X(HV_SCR0, HV_HOST_CPU, tab));
    put(e, 0xca400000u | (uint32_t)src << 16 | 16 << 10 | (uint32_t)src << 5 | HV_SCR1);
    put(e, 0xca000000u | HV_SCR2 << 16 | (uint32_t)src << 5 | HV_SCR2);
    put(e, 0xca400000u | HV_SCR2 << 16 | 46 << 10 | HV_SCR1 << 5 | HV_SCR1);
    put(e, UBFM_X(HV_SCR1, HV_SCR1, 2, 2 + HV_IJC_BITS - 2));
    put(e, ADD_LSL(HV_SCR0, HV_SCR0, HV_SCR1, 5));
    put(e, LDP_X(HV_SCR1, HV_SCR0, HV_SCR0, 0));                                 /* way 0 */
    put(e, 0xca000000u | HV_SCR2 << 16 | HV_SCR1 << 5 | HV_SCR1);
    uint32_t hit0 = e->n;
    put(e, CBZ_X(HV_SCR1));
    /* Way 1 */
    put(e, 0xca400000u | HV_SCR2 << 16 | 16 << 10 | HV_SCR2 << 5 | HV_SCR1);
    put(e, 0xca400000u | HV_SCR2 << 16 | 46 << 10 | HV_SCR1 << 5 | HV_SCR1);
    put(e, UBFM_X(HV_SCR1, HV_SCR1, 2, 2 + HV_IJC_BITS - 2));
    put(e, LDR_X(HV_SCR0, HV_HOST_CPU, tab));
    put(e, ADD_LSL(HV_SCR0, HV_SCR0, HV_SCR1, 5));
    put(e, LDP_X(HV_SCR1, HV_SCR0, HV_SCR0, 16));                                /* way 1 */
    put(e, 0xca000000u | HV_SCR2 << 16 | HV_SCR1 << 5 | HV_SCR1);
    uint32_t to_ijc_miss = e->n;
    put(e, CBNZ_X(HV_SCR1));
    /* IJC hit (way 0 or way 1): demote Way 0 -> Way 1, install Way 0, and branch to x12. */
    patch_branch(&e->w[hit0], (int64_t)e->n - hit0);
    put(e, LDR_X(HV_SCR1, HV_HOST_CPU, pic_off));
    put(e, LDR_X(HV_SCR2, HV_HOST_CPU, pic_off + 8u));
    put(e, STR_X(HV_SCR1, HV_HOST_CPU, pic_off + 16u));
    put(e, STR_X(HV_SCR2, HV_HOST_CPU, pic_off + 24u));
    put(e, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_SPILL(0)));
    put(e, STR_X(HV_SCR2, HV_HOST_CPU, pic_off));
    put(e, STR_X(HV_SCR0, HV_HOST_CPU, pic_off + 8u));
    put_boost_br(e, HV_SCR0);
    /* IJC miss: resolve via compact island or hv_ijc_thunk. */
    patch_branch(&e->w[to_ijc_miss], (int64_t)e->n - to_ijc_miss);
    if (compact(e)) {
        put_small(e, HV_SCR1, e->flags);
        put_island(e, ISLAND_IJC);
        if (check) {
            link_here(e, to_exit, p0);
            put(e, MOV_X(HV_SCR2, src));
            put_island(e, ISLAND_EXIT);
        }
        if (!p0) cold_off(e);
        return;
    }
    put(e, LDR_X(HV_SCR1, HV_HOST_CPU, salt));
    put(e, 0xca000000u | HV_SCR2 << 16 | HV_SCR1 << 5 | HV_SCR1);
    put(e, STR_X(30, HV_HOST_CPU, HV_CPU_X(30)));
    put(e, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_IJC_THUNK));
    put(e, BLR_X(HV_SCR2));
    put(e, e->flags);
    put(e, STP_X(0, 1, HV_HOST_CPU, 0));
    put(e, MOV_X(0, HV_SCR1));
    if (check) {
        uint32_t to_common = e->n;
        put(e, B_OP);
        link_here(e, to_exit, p0);
        put(e, STP_X(0, 1, HV_HOST_CPU, 0));
        put(e, MOV_X(0, src));
        patch_branch(&e->w[to_common], (int64_t)e->n - to_common);
    }
    put(e, STR_X(0, HV_HOST_CPU, HV_CPU_PC));
    put_va_lit(e, 1, e->cur_pc);
    put(e, STR_X(1, HV_HOST_CPU, HV_CPU_MISS_SITE));
    put(e, LDR_X(1, HV_HOST_CPU, HV_CPU_EXIT));
    put(e, BR_X(1));
    if (!p0) cold_off(e);
}

/* A direct branch to another page through hv_xjump_thunk (the cache lookup in
   one shared copy): a BR, so the CPU's own stack of return addresses gets nothing it
   would use on the guest's next return. check: test exit_req first. */
static void put_xjump(Emit *e, uint64_t target, int check) {
    if (e->no_ijc) {
        e->tpl_ok = 0;
        put_va_lit(e, HV_SCR2, target);
        put_ijc_jump(e, 1);
        return;
    }
    uint32_t info = e->npool;
    if (info + 2 <= MAX_LITS) {
        e->pool[info] = (uint64_t)((e->flags & 0x7fffffffu) | (check ? 1u << 31 : 0));
        e->pool[info + 1] = target;
        e->pool_va_mask[(info + 1) >> 6] |= 1ull << ((info + 1) & 63);
        e->pool_nodedup_mask[info >> 6] |= 1ull << (info & 63);
        e->pool_nodedup_mask[(info + 1) >> 6] |= 1ull << ((info + 1) & 63);
        e->npool += 2;
    } else {
        e->overflow = 1;
        info = MAX_LITS - 2;
    }
    if (e->nfix < MAX_LITS)
        e->fix[e->nfix++] = (LitFix){e->n, FIX_ADR, info, (uint8_t)(e->in_cold && !e->flat)};
    else
        e->overflow = 1;
    put(e, 0x10000000u | HV_SCR1); /* adr x13, info */
    put(e, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_XJUMP_THUNK));
    put(e, BR_X(HV_SCR2));
}

/* Leave the block with pc = target. */
static void put_exit(Emit *e, uint64_t target) {
    if (compact(e)) {
        put_va_lit(e, HV_SCR2, target);
        put_island(e, ISLAND_EXIT);
        return;
    }
    put(e, STP_X(0, 1, HV_HOST_CPU, 0));
    put_va_lit(e, 0, target);
    put(e, STR_X(0, HV_HOST_CPU, HV_CPU_PC));
    put(e, LDR_X(1, HV_HOST_CPU, HV_CPU_EXIT));
    put(e, BR_X(1));
}

/* A direct branch to target. Within the block's own 16 KB page the exit is
   chainable: it jumps to the block whose entry the dispatcher stored in this
   exit's slot (plain data, so chaining never rewrites code), as long as nobody
   has asked the CPU to leave. The hit path touches only the free scratch
   registers, so guest x0/x1 stay live and the target needs no prologue. An
   empty slot leaves with its address in last_stub so the dispatcher can fill
   it. A same-page target always has the same physical mapping as this block,
   so the chain stays correct across page-table changes. Other pages go through
   the indirect-branch cache. */
/* plain: an ordinary branch, not an exit that synchronises (ISB, a system
   register write, an interrupt let through). One going forward (to a higher
   address than the branch) skips the exit_req check: blocks only run forward
   that way, so any loop of chained blocks still has a checked edge, and a CPU
   asked to leave reaches one soon. */
static int check_exits_always(void) {
    static int v = -1; /* HV_EXIT_CHECKS: check on every exit (debugging) */
    if (v < 0) v = getenv("HV_EXIT_CHECKS") != NULL;
    return v;
}

/* A direct branch to another page can chain too, if a check that the target
   page is still mapped where it was comes first: its TLB entry (the slot is
   known now, as the VA is) must allow fetching and hold the host addend the
   page had when this block was translated. The block the dispatcher chains
   it to must be in that physical page (chain() in dispatch.c). The addend is
   looked up now, in the translating CPU's page tables; 0 if it cannot be. */
static uint64_t cross_addend_cold(Emit *e, uint64_t target, int cold) {
    static int off = -1; /* HV_NO_XCHAIN: exits to other pages always look the target up */
    if (off < 0) off = getenv("HV_NO_XCHAIN") != NULL;
    HvCpu *cpu = hv_self;
    if (off || !cpu || e->no_ijc || !e->m->chain) return 0;
    int el = (e->flags & HV_BLOCK_EL1) ? 1 : 0;
    if (cold) return hv_itlb_lookup_or_walk(cpu, target, el);
    return hv_itlb_lookup_or_fill(cpu, target, el);
}

static uint64_t cross_addend(Emit *e, uint64_t target) {
    return cross_addend_cold(e, target, e->in_cold);
}

static uint32_t alloc_slot(HvMachine *m) {
    /* Translations run in parallel. The counters are looked at before they are bumped, so that a long run with
       no eviction or flush cannot take them round past 2^32 and hand out a slot in use. */
    uint32_t k = __atomic_load_n(&m->slot_take, __ATOMIC_RELAXED) < m->nslot_free
               ? __atomic_fetch_add(&m->slot_take, 1, __ATOMIC_RELAXED) : ~0u;
    if (k < m->nslot_free) return m->slot_free[k]; /* freed by the last eviction */
    if (__atomic_load_n(&m->nslots, __ATOMIC_RELAXED) < m->max_slots) {
        uint32_t idx = __atomic_fetch_add(&m->nslots, 1, __ATOMIC_RELAXED);
        if (idx < m->max_slots) return idx;
    }
    return ~0u; /* out of slots until an eviction or flush: no chaining */
}

static int use_xjump(void) {
    static int v = -1; /* HV_INLINE_XJUMP: each direct branch to another page has its own cache lookup */
    if (v < 0) v = getenv("HV_INLINE_XJUMP") == NULL;
    return v;
}

static void put_branch_exit(Emit *e, uint64_t target, int plain) {
    int check = !(plain && (target > e->cur_pc || plain == 2) && !check_exits_always());
    int p0 = e->in_cold;
    e->site_direct = 0;
    uint32_t slot_index = ~0u;
    int same_page = (target & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page;
    uint64_t xa = same_page ? 0 : cross_addend(e, target);
    /* Only an exit the block keeps a site for (nsite) gets a slot: placing records where its code is, which is how
       an eviction knows the slot is free again once that code is gone. */
    if ((same_page || xa) && e->nsite < MAX_OOL) slot_index = alloc_slot(e->m);
    if (slot_index == ~0u) {
        /* Another page may be remapped under us, so look it up by VA instead of chaining.
           Pool-backed put_xjump stays PA-template compatible (pool_va_mask relocates target). */
        if (!same_page && use_xjump()) put_xjump(e, target, check);
        else {
            e->tpl_ok = 0;
            put_va_lit(e, HV_SCR2, target);
            put_ijc_jump(e, check);
        }
        return;
    }
    uint64_t *slot = &e->m->slots[slot_index];
    *slot = 0;
    e->m->slot_site[slot_index] = 0; /* until placed: what it held is a dropped block's */
    e->m->slot_stub[slot_index] = 0;
    e->m->slot_cond[slot_index] = 0;
    e->m->slot_xa[slot_index] = xa;
    e->m->slot_xpa[slot_index] = 0;
    e->m->slot_info[slot_index] = (HvExitInfo){.flags = e->flags & 0x7fffffffu, .target = target};
    uint32_t to_exit = ~0u;
    if (check) {
        put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR2); /* ldr w15, [x14, #exit_req] */
        to_exit = e->n;
        put(e, 0x35000000u | HV_SCR2);                                    /* cbnz w15, slow (patched below) */
    }
    uint32_t to_miss = ~0u, xcheck_at = 0, xkey_idx = 0;
    if (xa) {
        /* The target page's fetch tag in the dedicated iTLB (table 3): its VA|el and addend,
           against what they were. Entry `code` sits at x14 - (code + 1) * 16, tag at +0. */
        uint64_t el = (e->flags & HV_BLOCK_EL1) ? 1ull : 0ull;
        uint32_t code = hv_tlb_code((uint32_t)(target >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 3);
        uint32_t down = (((code + 1u) * 16u) + 4095u) & ~4095u;
        uint32_t pos = down - (code + 1u) * 16u;
        xcheck_at = e->n;
        put(e, 0xd1400000u | (down >> 12) << 10 | HV_HOST_CPU << 5 | HV_SCR1); /* sub x13, x14, #down */
        put(e, LDR_X(HV_SCR1, HV_SCR1, pos));
        put_pool_lit(e, HV_SCR2, hv_exec_key((target & ~((1ull << HV_TLB_PAGE_BITS) - 1)) | el, (int64_t)xa), 0, e->tpl_ok, &xkey_idx);
        put(e, 0xca000000u | HV_SCR2 << 16 | HV_SCR1 << 5 | HV_SCR1);     /* eor x13, x13, x15 */
        to_miss = e->n;
        put(e, CBNZ_X(HV_SCR1));                                          /* not mapped so now: refill iTLB / branch cache */
    }
    /* Chaining rewrites this B to go straight to the target block (one aligned
       B may be rewritten while other CPUs run it); until then, or when the
       target is out of B's range, it goes to the stub, into hv_chain_thunk. */
    uint32_t site_at = e->n;
    put(e, B_OP | 1);
    if (!p0) cold_on(e);
    link_here(e, site_at, p0);
    uint32_t si = e->nsite;
    if (si < MAX_OOL) {
        e->site[si].slot = slot_index;
        e->site[si].flags = e->flags;
        e->site[si].target = target;
        e->site[si].at = site_at;
        e->site[si].cold = (uint8_t)(p0 && !e->flat);
        e->site[si].stub = e->n;
        e->site[si].has_cond = 0;
        e->site[si].xearly = 0;
        e->site[si].is_cross = xa != 0;
        e->site[si].xgen = 0;
        e->site[si].xcheck_at = xcheck_at;
        e->site[si].xkey_idx = xkey_idx;
        e->site[si].slot_at = 0;
        e->site[si].xslot_at = 0;
        e->site[si].stub_cold = (uint8_t)(e->in_cold && !e->flat);
        e->nsite++;
        e->site_direct = !check && !xa;
    }
    if (check) link_here(e, to_exit, p0);
    if (compact(e)) {
        if (si < MAX_OOL) e->site[si].slot_at = e->n;
        if (e->tpl_ok) put_small2(e, HV_SCR1, slot_index);
        else put_small(e, HV_SCR1, slot_index);
        put_island(e, ISLAND_CHAIN);
        if (xa) {
            link_here(e, to_miss, p0);
            if (si < MAX_OOL) e->site[si].xslot_at = e->n;
            if (e->tpl_ok) put_small2(e, HV_SCR1, slot_index);
            else put_small(e, HV_SCR1, slot_index);
            put_island(e, ISLAND_XJUMP); /* exit_req was checked above if it had to be */
        }
        if (!p0) cold_off(e);
        return;
    }
    e->tpl_ok = 0;
    put(e, STR_X(30, HV_HOST_CPU, HV_CPU_X(30)));
    put(e, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_CHAIN_THUNK));
    if ((e->n & 1) == 0) put(e, 0xd503201f);                         /* nop: the data starts 8-byte aligned */
    put(e, BLR_X(HV_SCR2));
    put(e, (uint32_t)(uintptr_t)slot);
    put(e, (uint32_t)((uintptr_t)slot >> 32));
    put(e, (uint32_t)target);
    put(e, (uint32_t)(target >> 32));
    if (xa) {
        link_here(e, to_miss, p0);
        if (use_xjump()) put_xjump(e, target, 0); /* exit_req was checked above if it had to be */
        else {
            put_va_lit(e, HV_SCR2, target);
            put_ijc_jump(e, 0);
        }
    }
    if (!p0) cold_off(e);
}

/* Call hv_helper(cpu, info) and continue unless it leaves. */
/* Call hv_helper: guest x30 saved, a blr to hv_helper_thunk with x6 = its HvHelperInfo,
   and x0 reloaded when it comes back. Host x6 and x15 are clobbered. */
static void put_helper(Emit *e, uint64_t pc, uint32_t insn, uint32_t op);

/* A memory slow path whose thunk may refill the TLB and resume at `retry`:
   the op word carries the refill flags (bits 18..8) and how far back retry is
   from where the helper would resume (bits 31..19, in words). */
static void put_helper_refill(Emit *e, uint64_t pc, uint32_t insn, uint32_t rflags, uint32_t retry, int sp_tlb) {
    put_helper(e, pc, insn, HV_OP_MEM);
    uint32_t resume = e->n; /* where BLR returns (thunk already reloads x0) */
    uint32_t back = resume - retry;
    if (back < (1u << 13) && rflags < (1u << 11))
        e->pool[e->npool - 1] = (uint64_t)insn | (uint64_t)((HV_OP_MEM | (sp_tlb ? 0x80u : 0u)) | rflags << 8 | back << 19) << 32;
}

static int is_stolen(int reg);
static uint32_t slot_of(int reg);

/* The return address is where it goes back to, so the thunk's RET goes where the CPU expects
   and leaves its stack of return addresses as it was. The HvHelperInfo is in the pool. */
static void put_helper(Emit *e, uint64_t pc, uint32_t insn, uint32_t op) {
    uint32_t info = e->npool;
    if (info + 2 <= MAX_LITS) {
        e->pool[info] = pc;
        e->pool[info + 1] = (uint64_t)insn | (uint64_t)op << 32;
        e->pool_va_mask[info >> 6] |= 1ull << (info & 63);
        e->pool_nodedup_mask[info >> 6] |= 1ull << (info & 63);
        e->pool_nodedup_mask[(info + 1) >> 6] |= 1ull << ((info + 1) & 63);
        e->npool += 2;
    } else {
        e->overflow = 1;
        info = MAX_LITS - 2;
    }
    /* Pass guest Xt in free scratch x13 so hv_fast_el_helper handles all 32 registers (x0..x31) without NEON save. */
    if ((op == HV_OP_SYS || op == HV_OP_MSR) && ((insn >> 19) & 3u)) {
        int rt = insn & 0x1f;
        if (rt == 31) put(e, 0xd2800000u | HV_SCR1); /* movz x13, #0 */
        else if (is_stolen(rt)) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, slot_of(rt)));
        else put(e, MOV_X(HV_SCR1, rt));
    }
    put(e, STR_X(30, HV_HOST_CPU, HV_CPU_X(30)));
    put(e, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_HELPER_THUNK));
    e->fix[e->nfix++] = (LitFix){e->n, FIX_ADR, info, (uint8_t)(e->in_cold && !e->flat)};
    put(e, 0x10000000u | HV_SCR0); /* adr x12, info */
    put(e, BLR_X(HV_SCR2));
    /* Zero-NEON MRS in hv_fast_el_helper writes cpu->x[rt]; reload callee-saved/non-AFTER_C dest regs
       (skipping x0..x8, x16, x17, x30 reloaded by AFTER_C and stolen x12..x15, x18). */
    if (op == HV_OP_MRS) {
        int rt = insn & 0x1f;
        if (rt < 31 && !((0xc007f1ffu >> rt) & 1u)) put(e, LDR_X(rt, HV_HOST_CPU, HV_CPU_X(rt)));
    }
}

/* d = n + imm for |imm| < 2^24; n and d are general registers, never SP. */
static void put_add_imm(Emit *e, int d, int n, int64_t imm) {
    if (imm == 0) {
        if (d != n) put(e, MOV_X(d, n));
        return;
    }
    uint32_t op = imm < 0 ? 0xd1000000u : 0x91000000u;
    uint64_t a = imm < 0 ? (uint64_t)-imm : (uint64_t)imm;
    if (a < 4096) {
        put(e, op | (uint32_t)a << 10 | n << 5 | d);
        return;
    }
    put(e, op | 1u << 22 | (uint32_t)(a >> 12) << 10 | n << 5 | d);
    if (a & 0xfff) put(e, op | (uint32_t)(a & 0xfff) << 10 | d << 5 | d);
}

/* ---- scratch registers ---- */

/* Host registers that can be borrowed: any guest-allocated one, saved in cpu->spill. */
/* Host x12, x13 and x15 hold no guest register (guest x12, x13, x14, x15 and x18 live in the
   HvCpu: the 4 lowest-priority caller-saved temporaries plus platform x18), so they
   are free scratch: picked first and never spilled. */
static const uint8_t candidates[] = {HV_SCR0, HV_SCR1, HV_SCR2, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8,
                                     16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30};

static int is_free(int reg) {
    return reg == (int)HV_SCR0 || reg == (int)HV_SCR1 || reg == (int)HV_SCR2;
}

static int pick(uint32_t *used) {
    for (unsigned i = 0; i < sizeof candidates; i++) {
        int r = candidates[i];
        if (!(*used & (1u << r))) {
            *used |= 1u << r;
            return r;
        }
    }
    return -1;
}

/* Free scratch registers need no saving; the rest go to cpu->spill in order. */
static int need_spill(const uint8_t *regs, int n, uint8_t *out) {
    int k = 0;
    for (int i = 0; i < n; i++)
        if (!is_free(regs[i])) out[k++] = regs[i];
    return k;
}

static void spill(Emit *e, const uint8_t *regs, int n) {
    uint8_t r[4];
    n = need_spill(regs, n, r);
    int i = 0;
    for (; i + 1 < n; i += 2) put(e, STP_X(r[i], r[i + 1], HV_HOST_CPU, HV_CPU_SPILL(i)));
    if (i < n) put(e, STR_X(r[i], HV_HOST_CPU, HV_CPU_SPILL(i)));
}

static void unspill(Emit *e, const uint8_t *regs, int n) {
    uint8_t r[4];
    n = need_spill(regs, n, r);
    int i = 0;
    for (; i + 1 < n; i += 2) put(e, LDP_X(r[i], r[i + 1], HV_HOST_CPU, HV_CPU_SPILL(i)));
    if (i < n) put(e, LDR_X(r[i], HV_HOST_CPU, HV_CPU_SPILL(i)));
}

/* Where a register the translator does not keep in a host register lives. */
static int is_stolen(int reg) {
    return reg == 18 || reg == (int)HV_HOST_CPU || is_free(reg);
}

static uint32_t slot_of(int reg) {
    return reg == 31 ? HV_CPU_SP : HV_CPU_X(reg);
}

/* Lazy per-block 3-slot register cache mapping any stolen guest register ({x12, x13, x14, x15, x18})
   into host scratch registers {x12, x13, x15}. Keeps values resident across ALU, adr/adrp, branches,
   and grouped loads/stores, flushing dirty slots lazily (paired STP when x12/x13 sit in home slots). */
static const uint8_t rc_host[3] = {HV_SCR0, HV_SCR1, HV_SCR2};

static inline uint8_t rc_host_bit(int hreg) {
    return hreg == (int)HV_SCR0 ? 1u : hreg == (int)HV_SCR1 ? 2u : hreg == (int)HV_SCR2 ? 4u : 0u;
}

static inline int rc_home_slot(int greg) {
    return greg == (int)HV_SCR0 ? 0 : greg == (int)HV_SCR1 ? 1 : greg == (int)HV_SCR2 ? 2 : -1;
}

static inline int use_rc(const Emit *e) {
    (void)e;
    return hv_knob[HV_K_REGCACHE] && !hv_knob[HV_K_TEST3];
}

static inline void rc_reset(Emit *e) {
    e->rc_guest[0] = e->rc_guest[1] = e->rc_guest[2] = -1;
    e->rc_dirty = 0;
    e->rc_lru = 0;
}

static inline int rc_find(const Emit *e, int greg) {
    for (int i = 0; i < 3; i++)
        if (e->rc_guest[i] == greg) return i;
    return -1;
}

static void rc_flush_slot(Emit *e, int i, int drop) {
    if ((e->rc_dirty & (1u << i)) && e->rc_guest[i] >= 0)
        put(e, STR_X(rc_host[i], HV_HOST_CPU, slot_of(e->rc_guest[i])));
    e->rc_dirty &= (uint8_t)~(1u << i);
    if (drop) e->rc_guest[i] = -1;
}

static void rc_flush(Emit *e, uint8_t mask, int drop) {
    uint8_t d = e->rc_dirty & mask;
    if ((d & 3u) == 3u && e->rc_guest[0] == (int)HV_SCR0 && e->rc_guest[1] == (int)HV_SCR1) {
        put(e, STP_X(HV_SCR0, HV_SCR1, HV_HOST_CPU, HV_CPU_X(HV_SCR0)));
        e->rc_dirty &= (uint8_t)~3u;
        if (drop) e->rc_guest[0] = e->rc_guest[1] = -1;
        if (mask & 4u) rc_flush_slot(e, 2, drop);
        return;
    }
    for (int i = 0; i < 3; i++)
        if (mask & (1u << i)) rc_flush_slot(e, i, drop);
}

static void rc_clobber_host(Emit *e, uint8_t mask) {
    rc_flush(e, mask, 1);
    if (mask & 2u) {
        e->pin_win = 0;
        e->pin_grp2 = -1;
    }
    if (mask & 4u) e->pin_grp = -1;
}

static void rc_clobber_guest(Emit *e, int greg) {
    int s = rc_find(e, greg);
    if (s >= 0) rc_flush_slot(e, s, 1);
}

static void rc_flush_all(Emit *e) {
    rc_clobber_host(e, 7u);
}

/* Allocate (or find existing) cache slot for stolen guest reg `greg`, avoiding host slot bits in `avoid`.
   Sets `*existed` to 1 if `greg` was already resident. Returns slot index 0..2, or -1 if no slot is free. */
static int rc_alloc(Emit *e, int greg, uint8_t avoid, int *existed) {
    int s = rc_find(e, greg);
    if (s >= 0 && !(avoid & (1u << s))) {
        *existed = 1;
        return s;
    }
    *existed = 0;
    if (s >= 0) rc_flush_slot(e, s, 1); /* resident in an avoided slot: flush before moving */
    int home = rc_home_slot(greg);
    int pick_s = -1;
    int x7_busy = e->pin_win || e->pin_grp2 >= 0;
    if (home >= 0 && !(avoid & (1u << home)) && e->rc_guest[home] < 0 && !(home == 1 && x7_busy)) pick_s = home;
    for (int i = 0; pick_s < 0 && i < 3; i++)
        if (!(avoid & (1u << i)) && e->rc_guest[i] < 0 && !(i == 1 && x7_busy)) pick_s = i;
    if (pick_s < 0 && home >= 0 && !(avoid & (1u << home)) && e->rc_guest[home] < 0) pick_s = home;
    for (int i = 0; pick_s < 0 && i < 3; i++)
        if (!(avoid & (1u << i)) && e->rc_guest[i] < 0) pick_s = i;
    if (pick_s < 0 && home >= 0 && !(avoid & (1u << home))) pick_s = home;
    for (int i = 0; pick_s < 0 && i < 3; i++)
        if (!(avoid & (1u << i)) && !(e->rc_dirty & (1u << i))) pick_s = i;
    for (int t = 0; pick_s < 0 && t < 3; t++) {
        int i = (e->rc_lru + t) % 3;
        if (!(avoid & (1u << i))) {
            pick_s = i;
            e->rc_lru = (uint8_t)((i + 1) % 3);
        }
    }
    if (pick_s < 0) return -1;
    if (e->rc_guest[pick_s] >= 0) rc_flush_slot(e, pick_s, 1);
    if (pick_s == 1) {
        e->pin_win = 0;
        e->pin_grp2 = -1;
    }
    if (pick_s == 2) e->pin_grp = -1;
    e->rc_guest[pick_s] = (int8_t)greg;
    return pick_s;
}

/* ---- instruction groups ---- */

static void translate_copy(Emit *e, uint32_t insn) {
    uint32_t fields = e->cur_i < HV_MAX_BLOCK_INSNS ? e->gpr_fields[e->cur_i] : (uint32_t)hv_gpr_fields(insn);
    if (!fields) {
        /* Data processing (100x and x101 in bits 28..25) always names registers: one without known
           fields must not run, for it would use the host's own x18 and x28. */
        if ((insn & 0x1c000000) == 0x10000000 || (insn & 0x0e000000) == 0x0a000000) {
            rc_flush_all(e);
            put_helper(e, e->cur_pc, insn, HV_OP_UNDEF);
        } else {
            put(e, insn);
        }
        return;
    }
    int stolen[4] = {-1, -1, -1, -1}; /* per field: the guest register to rename, or -1 */
    uint32_t used = 0;
    int any = 0;
    for (int f = 0; f < 4; f++) {
        if (!(fields & (1u << f))) continue;
        int r = hv_field_reg(insn, f);
        used |= 1u << r;
        if (is_stolen(r)) { /* guest SP is the host SP while blocks run: copied as it is */
            stolen[f] = r;
            any = 1;
        }
    }
    if (!any) {
        put(e, insn);
        return;
    }
    int guest_of[4] = {-1, -1, -1, -1}, scratch_of[4], slot_idx[4] = {-1, -1, -1, -1}, existed[4] = {0};
    uint8_t regs[4];
    int n = 0;
    for (int f = 0; f < 4; f++) {
        if (stolen[f] < 0) continue;
        int k = 0;
        while (k < n && guest_of[k] != stolen[f]) k++;
        if (k == n) guest_of[n++] = stolen[f];
    }
    int rc = use_rc(e);
    if (rc) {
        int keep_pin = e->pin_grp >= 0 && n <= 2;
        int keep_x7 = (e->pin_grp2 >= 0 || e->pin_win) && n <= (keep_pin ? 1 : 2);
        uint8_t pin_avoid = (uint8_t)((keep_pin ? 4u : 0u) | (keep_x7 ? 2u : 0u));
        uint8_t locked = 0;
        for (int k = 0; k < n; k++) {
            int s = rc_find(e, guest_of[k]);
            if (s >= 0 && !(pin_avoid & (1u << s))) locked |= (uint8_t)(1u << s);
        }
        used |= (1u << HV_SCR0) | (1u << HV_SCR1) | (1u << HV_SCR2); /* fallback 4th stolen reg borrows a non-free reg */
        for (int k = 0; k < n; k++) {
            int s = rc_find(e, guest_of[k]);
            if (s >= 0 && !(pin_avoid & (1u << s))) {
                slot_idx[k] = s;
                existed[k] = 1;
                scratch_of[k] = rc_host[s];
            } else {
                s = rc_alloc(e, guest_of[k], (uint8_t)(locked | pin_avoid), &existed[k]);
                if (s >= 0) {
                    slot_idx[k] = s;
                    scratch_of[k] = rc_host[s];
                    locked |= (uint8_t)(1u << s);
                } else {
                    scratch_of[k] = pick(&used);
                }
            }
            regs[k] = (uint8_t)scratch_of[k];
        }
    } else {
        int uses_15 = 0;
        for (int k = 0; k < n; k++)
            if (guest_of[k] == (int)HV_SCR2) uses_15 = 1;
        if (uses_15 && e->pin_grp >= 0) e->pin_grp = -1;
        if (e->pin_grp >= 0 && __builtin_popcount((~used) & ((1u << HV_SCR0) | (1u << HV_SCR1))) >= n) used |= 1u << HV_SCR2;
        for (int k = 0; k < n; k++) {
            scratch_of[k] = is_free(guest_of[k]) ? guest_of[k] : pick(&used);
            if (!is_free(guest_of[k])) rc_clobber_host(e, rc_host_bit(scratch_of[k]));
            else if (scratch_of[k] == (int)HV_SCR1) {
                e->pin_win = 0;
                e->pin_grp2 = -1;
            }
            regs[k] = (uint8_t)scratch_of[k];
        }
    }
    spill(e, regs, n);
    /* All copied forms only write Rd but for MOVK and BFM (BFI, BFXIL), so what is in Rd alone
       needs no loading first. */
    int rd_read = (insn & 0x7f800000) == 0x72800000 || (insn & 0x7f800000) == 0x33000000 || hv_knob[HV_K_TEST3];
    for (int k = 0; k < n; k++) {
        int read = 0;
        for (int f = 0; f < 4; f++)
            if (stolen[f] == guest_of[k] && (f || rd_read)) read = 1;
        if (read && !existed[k]) put(e, LDR_X(scratch_of[k], HV_HOST_CPU, slot_of(guest_of[k])));
    }
    uint32_t out = insn;
    for (int f = 0; f < 4; f++) {
        if (stolen[f] < 0) continue;
        int k = 0;
        while (guest_of[k] != stolen[f]) k++;
        out = hv_field_set(out, f, scratch_of[k]);
    }
    put(e, out);
    if (stolen[0] >= 0) { /* Rd was renamed: every copied form with an Rd field writes it */
        int k = 0;
        while (guest_of[k] != stolen[0]) k++;
        if (slot_idx[k] >= 0) e->rc_dirty |= (uint8_t)(1u << slot_idx[k]);
        else put(e, STR_X(scratch_of[k], HV_HOST_CPU, slot_of(stolen[0])));
    }
    unspill(e, regs, n);
}

/* Write a translation-time constant to guest register rd (31 is XZR here). */
static void put_const_to_ex(Emit *e, int rd, uint64_t value, int is_va) {
    if (rd == 31) return;
    if (!is_stolen(rd)) {
        put_pool_lit(e, rd, value, is_va, 0, NULL);
        return;
    }
    rc_clobber_guest(e, rd);
    int slot = e->rc_guest[0] < 0 ? 0
             : (e->pin_grp2 < 0 && !e->pin_win && e->rc_guest[1] < 0) ? 1
             : (e->pin_grp < 0 && e->rc_guest[2] < 0) ? 2
             : e->rc_guest[1] < 0 ? 1
             : (e->pin_grp >= 0 ? 0 : 2);
    uint8_t s = rc_host[slot];
    rc_clobber_host(e, (uint8_t)(1u << slot));
    spill(e, &s, 1);
    put_pool_lit(e, s, value, is_va, 0, NULL);
    put(e, STR_X(s, HV_HOST_CPU, slot_of(rd)));
    unspill(e, &s, 1);
}

static void put_const_to(Emit *e, int rd, uint64_t value) {
    put_const_to_ex(e, rd, value, 0);
}

static void put_va_const_to(Emit *e, int rd, uint64_t value) {
    put_const_to_ex(e, rd, value, 1);
}

static void translate_pcrel(Emit *e, uint32_t insn, uint64_t pc) {
    int64_t imm = sext(((insn >> 5) & 0x7ffff) << 2 | ((insn >> 29) & 3), 21);
    uint64_t value = (insn >> 31) ? (pc & ~0xfffull) + ((uint64_t)imm << 12) : pc + imm;
    int rd = insn & 0x1f;
    if (rd < 31) {
        e->val_kind[rd] = 1;
        e->val_addr[rd] = value;
    }
    if (rd != 31 && use_rc(e) && is_stolen(rd)) {
        int existed = 0;
        int s = rc_alloc(e, rd, (uint8_t)((e->pin_grp >= 0 ? 4u : 0u) | ((e->pin_grp2 >= 0 || e->pin_win) ? 2u : 0u)), &existed);
        if (s >= 0) {
            put_va_lit(e, rc_host[s], value);
            e->rc_dirty |= (uint8_t)(1u << s);
            return;
        }
    }
    put_va_const_to(e, rd, value);
}

/* What a PAC instruction actually modifies here (signing is a no-op):
   0: no-op (PAC*, and AUT* when !TEST3 since PAC* never writes signature bits),
   1: strips x30 (XPACLRI), 2: strips x17, 3: strips rd (XPACI/XPACD), 4: PACGA zeroes rd. */
static int pac_effect(uint32_t insn) {
    if ((insn & 0xfffff01f) == 0xd503201f) {
        uint32_t imm = ((insn >> 8) & 0xf) << 3 | ((insn >> 5) & 7);
        if (imm == 7) return 1; /* XPACLRI */
        if (hv_knob[HV_K_TEST3]) {
            if (imm >= 28) return 1;
            if (imm == 12 || imm == 14) return 2;
        }
        return 0; /* PACI and AUTI hints: signing is a no-op so pointers are already canonical */
    }
    if ((insn & 0xffe0fc00) == 0x9ac03000) return 4;
    uint32_t opcode = (insn >> 10) & 0x3f;
    if (opcode >= 16) return 3; /* XPACI / XPACD */
    return (hv_knob[HV_K_TEST3] && (opcode & 4)) ? 3 : 0; /* AUTIA/AUTIB/AUTDA/AUTDB elided */
}

/* Bits 54..48 take bit 55's value. Guest pointers are never signed, so for a
   canonical pointer this changes nothing; it only clears a stray PAC field. */
static void put_strip(Emit *e, int r) {
    if (r == 31) return;
    if (!is_stolen(r) && !hv_knob[HV_K_TEST3]) {
        /* Non-stolen regs (e.g. x30 in AUTIASP/AUTIBSP): use only x12 so x13 (pin_win) and x15 (pin_grp) stay live. */
        rc_clobber_host(e, 1u);
        put(e, SBFM_X(HV_SCR0, r, 55, 55));
        put(e, BFM_X(r, HV_SCR0, 16, 6));
        return;
    }
    rc_flush(e, 7u, 1);
    uint32_t used = (1u << r) | (e->pin_grp >= 0 ? (1u << HV_SCR2) : 0u) | ((e->pin_win || e->pin_grp2 >= 0) ? (1u << HV_SCR1) : 0u);
    if (!is_stolen(r)) {
        uint8_t t = pick(&used);
        if (t == HV_SCR1) {
            e->pin_win = 0;
            e->pin_grp2 = -1;
        }
        spill(e, &t, 1);
        put(e, SBFM_X(t, r, 55, 55));
        put(e, BFM_X(r, t, 16, 6));
        unspill(e, &t, 1);
        return;
    }
    uint8_t regs[2];
    regs[0] = pick(&used);
    regs[1] = pick(&used);
    if (regs[0] == HV_SCR1 || regs[1] == HV_SCR1) {
        e->pin_win = 0;
        e->pin_grp2 = -1;
    }
    spill(e, regs, 2);
    put(e, LDR_X(regs[0], HV_HOST_CPU, slot_of(r)));
    put(e, SBFM_X(regs[1], regs[0], 55, 55));
    put(e, BFM_X(regs[0], regs[1], 16, 6));
    put(e, STR_X(regs[0], HV_HOST_CPU, slot_of(r)));
    unspill(e, regs, 2);
}

static void translate_pac(Emit *e, uint32_t insn) {
    int eff = pac_effect(insn);
    int rd = insn & 0x1f;
    if (eff == 0) return;
    if (eff == 1) {
        /* AUTIASP/AUTIBSP immediately followed by RET: signing is a no-op and RETAA/RETAB already
           skip x30 stripping, so elide the 2-cycle serial SBFX+BFI on the arm64e return critical path. */
        if (e->next_is_ret && (insn == 0xd50323bfu || insn == 0xd50323ffu)) return;
        e->val_kind[30] = 0;
        e->win_ok_mask &= ~(1u << 30);
        put_strip(e, 30);
        return;
    }
    if (eff == 2) {
        e->val_kind[17] = 0;
        e->win_ok_mask &= ~(1u << 17);
        put_strip(e, 17);
        return;
    }
    if (eff == 4) { /* PACGA: a fixed code keeps sign/verify pairs consistent */
        if (rd < 31) {
            e->val_kind[rd] = 0;
            e->win_ok_mask &= ~(1u << rd);
        }
        if (rd == 31) return;
        if (is_stolen(rd)) {
            rc_clobber_guest(e, rd);
            put(e, STR_X(31, HV_HOST_CPU, slot_of(rd)));
        } else {
            put(e, 0xd2800000u | rd); /* movz xd, #0 */
        }
        return;
    }
    /* AUTIA/AUTIB/XPACI strip bits 54..48 without changing canonical pointers; preserve GOT val_kind==2
       so arm64e ADRP + LDR + AUTIA + BR/BLR stubs still hit got_direct_target's guarded direct chain. */
    if (rd < 31) {
        if (e->val_kind[rd] != 2) e->val_kind[rd] = 0;
        e->win_ok_mask &= ~(1u << rd);
    }
    put_strip(e, rd);
}

/* HV_SUPERBLOCKS=1: a conditional branch does not end its block; the block goes
   on with the instruction after it (the taken side leaves out of line). */
static int superblocks(void) {
    return hv_knob[HV_K_SUPERBLOCKS];
}

/* The block may go on past a conditional branch at pc: the next instruction is
   in the same page and the block is not long already. */
static int go_on(Emit *e, uint64_t pc) {
    return ((pc + 4) & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page && e->cur_i + 1 < 64;
}

/* Calls and returns the way the host's CPU can predict them. It keeps a stack of return
   addresses of its own, filled by its BL and used by its RET, and those are right nearly
   always, even in code run for the first time. A return reached through a register-indirect
   branch gets none of that, and a mispredicted branch costs some twenty instructions' time.
   So a guest call is a host BL, whose return address (H: the code for what follows the call)
   goes in a table by the guest's return address; a guest return that finds its own address
   there is a host RET to H. Otherwise the indirect-branch cache, as ever.

   A table and not a stack, so calls and returns don't wait for each other: a stack's top has
   to go through memory from each to the next. One table per block-flags value, so what H
   assumes about the CPU's state still holds; tags are VA ^ ret_salt, which changes whenever
   what is in the table may have gone out of date (see ret_new in mmu.c). Host x6, x7 and x15
   are free at a call and a return, and x30 is about to be set.

       bl   L
    H: (exit to the block after the call)
    L: add  x7, x28, #entry, lsl #12
       str  x30, [x7, #entry & 0xfff + 8]
       ldr  x30, =return address
       ldr  x6, [x28, #salt]
       eor  x6, x6, x30
       str  x6, [x7, #entry & 0xfff]                                    */
static int use_ras(const Emit *e) {
    return !hv_knob[HV_K_NO_RAS] && !e->no_ijc; /* HV_NO_RAS: every return through the indirect-branch cache */
}

/* Push the host return trampoline onto the CPU's hardware RSB via BL L so put_return's RET x6
   predicts accurately on Apple Silicon, and record {ret ^ ret_salt, H} in ret_tab. */
static void put_call(Emit *e, uint64_t ret, int x15_live) {
    uint32_t off = HV_CPU_RET_TAB + (e->flags & (HV_IJC_TABLES - 1)) * HV_RET_TAB_BYTES + (((uint32_t)ret >> 2) & ((1u << HV_RET_BITS) - 1)) * 16;
    uint32_t to_l = e->n;
    put(e, 0x94000000u); /* bl L: pushes H onto hardware RSB and sets x30 = H */
    put_branch_exit(e, ret, 1);
    patch_branch(&e->w[to_l], (int64_t)e->n - to_l);
    uint32_t hi = off >> 12, lo = off & 0xfffu;
    int direct_stp = !x15_live && (lo <= 496 || lo >= 3584);
    uint8_t plus1 = (uint8_t)(direct_stp && lo >= 3584);
    if (e->ncall_hi < 64) {
        e->call_hi[e->ncall_hi].at = e->n;
        e->call_hi[e->ncall_hi].ret = ret;
        e->call_hi[e->ncall_hi].cold = (uint8_t)(e->in_cold && !e->flat);
        e->call_hi[e->ncall_hi].plus1 = plus1;
        e->ncall_hi++;
    } else {
        e->tpl_ok = 0;
    }
    if (!x15_live) {
        /* Always write {tag, H} with a single 16-byte STP to match put_return's 16-byte LDP (avoiding
           the ~10-15 cycle Apple Silicon STLF stall from two 8-byte STRs). `lo` is invariant across
           16 KB ASLR slides so PA-template relocation only patches the `hi` ADD. */
        int32_t soff = direct_stp ? (lo <= 496 ? (int32_t)lo : (int32_t)lo - 4096) : 0;
        put(e, 0x91400000u | (hi + plus1) << 10 | HV_HOST_CPU << 5 | HV_SCR1); /* add x13, x14, #hi, lsl #12 */
        if (!direct_stp && lo) put(e, 0x91000000u | lo << 10 | HV_SCR1 << 5 | HV_SCR1); /* add x13, x13, #lo */
        put(e, MOV_X(HV_SCR2, 30));                                       /* x15 = H */
        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_RET_SALT(e->flags & HV_BLOCK_EL1))); /* issue in parallel with ret literal */
        put_va_lit(e, 30, ret);
        put(e, 0xca000000u | 30 << 16 | HV_SCR0 << 5 | HV_SCR0);          /* eor x12, x12, x30 */
        put(e, STP_X_S(HV_SCR0, HV_SCR2, HV_SCR1, soff));
    } else {
        put(e, 0x91400000u | hi << 10 | HV_HOST_CPU << 5 | HV_SCR1);      /* add x13, x14, #off, lsl #12 */
        put(e, STR_X(30, HV_SCR1, lo + 8));
        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_RET_SALT(e->flags & HV_BLOCK_EL1)));
        put_va_lit(e, 30, ret);
        put(e, 0xca000000u | 30 << 16 | HV_SCR0 << 5 | HV_SCR0);          /* eor x12, x12, x30 */
        put(e, STR_X(HV_SCR0, HV_SCR1, lo));
    }
}

/* The other half: a return. A miss goes through the indirect-branch cache. */
static void put_return(Emit *e) {
    uint32_t tab = HV_CPU_RET_TAB + (e->flags & (HV_IJC_TABLES - 1)) * HV_RET_TAB_BYTES;
    /* Issue RET_SALT load on cycle 0 in parallel with ret_tab address math + LDP so tag^salt is ready when LDP completes. */
    put(e, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_RET_SALT(e->flags & HV_BLOCK_EL1))); /* x15 = ret_salt */
    put(e, 0x91400000u | (tab >> 12) << 10 | HV_HOST_CPU << 5 | HV_SCR1);          /* x13 = x14 + tab */
    put(e, UBFM_X(HV_SCR0, 30, 2, 2 + HV_RET_BITS - 1));                           /* x12 = hash(x30) */
    put(e, 0xca000000u | 30 << 16 | HV_SCR2 << 5 | HV_SCR2);                       /* x15 = ret_salt ^ x30 */
    put(e, ADD_LSL(HV_SCR1, HV_SCR1, HV_SCR0, 4));                                 /* x13 = &ret_tab[hash] */
    put(e, 0xa9400000u | HV_SCR1 << 10 | HV_SCR1 << 5 | HV_SCR0);                  /* ldp x12, x13, [x13] (x12=tag, x13=H) */
    put(e, 0xca000000u | HV_SCR2 << 16 | HV_SCR0 << 5 | HV_SCR0);                  /* eor x12, x12, x15 */
    uint32_t to_miss = e->n;
    put(e, CBNZ_X(HV_SCR0));
    if (e->m && e->m->aot && !(e->flags & HV_BLOCK_EL1)) {
        put(e, MOV_X(HV_SCR0, HV_SCR1));
        put(e, SBFM_X(HV_SCR2, HV_SCR0, 48, 63));              /* asr x15, x12, #48 */
        put(e, UBFM_X(HV_SCR2, HV_SCR2, 50, 49));              /* lsl x15, x15, #14 */
        put(e, STR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_AOT_SLIDE)); /* cpu->aot_slide = slide */
        put(e, UBFM_X(HV_SCR0, HV_SCR0, 0, 47));               /* x12 &= 0xffffffffffff */
        if (hv_window_enabled()) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
        put(e, 0xd65f0000u | HV_SCR0 << 5);                    /* ret x12 */
    } else {
        put(e, 0xd65f0000u | HV_SCR1 << 5);                                        /* ret x13 */
    }
    int p0 = e->in_cold;
    if (!p0) cold_on(e);
    link_here(e, to_miss, p0);
    put(e, MOV_X(HV_SCR2, 30));
    if (compact(e)) {
        put_small(e, HV_SCR1, e->flags);
        put_island(e, ISLAND_RET);
    } else {
        put_ijc_jump(e, 1);
    }
    if (!p0) cold_off(e);
}

/* HV_HOIST_CHECK: a conditional branch back (a loop's) tests exit_req before it, in the hot part, where the test is
   one load and a branch not taken; its exit then needs none, so chaining takes the guest's branch straight to the
   target block, one taken branch an iteration (as forward ones are) where the exit's own test made it two. Asked to
   leave: the branch's condition again, and out to the dispatcher at whichever PC it picks. bare: the branch
   instruction with no offset, x15 free. */
static int hoist_check(Emit *e, uint64_t target, uint64_t pc) {
    return hv_knob[HV_K_HOIST] && target <= pc && !check_exits_always() && !e->no_ijc;
}

static void put_exit_to(Emit *e, uint64_t va) { /* to the dispatcher at va, guest x0/x1 kept */
    if (compact(e)) {
        put_exit(e, va);
        return;
    }
    put(e, STP_X(0, 1, HV_HOST_CPU, 0));
    put_va_lit(e, 0, va);
    put(e, STR_X(0, HV_HOST_CPU, HV_CPU_PC));
    put(e, LDR_X(1, HV_HOST_CPU, HV_CPU_EXIT));
    put(e, BR_X(1));
}

static void put_hoisted_check(Emit *e, uint32_t bare, uint64_t target, uint64_t pc) {
    put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR2); /* ldr w15, [x14, #exit_req] */
    uint32_t to_req = e->n;
    put(e, 0x35000000u | HV_SCR2);                                    /* cbnz w15, asked (below) */
    int p0 = e->in_cold;
    if (!p0) cold_on(e);
    link_here(e, to_req, p0);
    uint32_t to_taken = e->n;
    put(e, bare);                                                     /* the guest's condition: taken? */
    put_exit_to(e, pc + 4);
    patch_branch(&e->w[to_taken], (int64_t)e->n - to_taken);
    put_exit_to(e, target);
    if (!p0) cold_off(e);
}

static int try_inline_back_branch(Emit *e, uint32_t bare, uint64_t target, uint64_t pc, int hoist) {
    /* A backward conditional branch to a clean instruction already emitted in this block (including
       self-loops at i == 0) already ran put_hoisted_check for exit_req; emit the direct hot branch
       now with zero chain slot, zero cold stub, and zero first-iteration dispatcher exit. */
    if (!hoist || e->in_cold || e->no_ijc || !e->m->chain || target < e->block_va || target > pc) return 0;
    if (target == e->m->stop_pc || target == e->m->stop_pc2 || ((target - e->block_va) & 3)) return 0;
    uint32_t ti = (uint32_t)((target - e->block_va) >> 2);
    if (ti > e->cur_i || !e->insn_clean[ti]) return 0;
    uint32_t w = bare;
    if (!hv_branch_retarget(&w, (int64_t)e->insn_off[ti] - (int64_t)e->n)) return 0;
    put(e, w);
    return 1;
}

static int translate_one(Emit *e, uint32_t insn, uint64_t pc);
static void put_win_check(Emit *e, int dst, int addr, int win_bits);
static void put_swin_mask_check(Emit *e, int addr, uint32_t *miss1, uint32_t *miss2);

/* Wave 71D: 2x/4x unroll tiny clean backward self-loops (1..6 non-branching insns) so exit_req
   (b946038f) is checked once every 2..4 iterations instead of every iteration, and 1-iter loops skip it. */
static int try_unroll_back_branch(Emit *e, uint32_t bare, uint64_t target, uint64_t pc, int hoist) {
    if (!hoist || e->in_cold || e->flat || e->no_ijc || !e->m->chain || e->m->trace || !e->src_code || hv_knob[HV_K_TEST3])
        return 0;
    if (target < e->block_va || target >= pc || ((target - e->block_va) & 3)) return 0;
    uint32_t ti = (uint32_t)((target - e->block_va) >> 2);
    if (ti >= e->cur_i || !e->insn_clean[ti]) return 0;
    uint32_t body_n = e->cur_i - ti;
    if (body_n < 1u || body_n > 12u) return 0;
    uint32_t n_exits = 0;
    for (uint32_t k = ti; k <= e->cur_i; k++) {
        uint64_t kpc = e->block_va + 4ull * k;
        if (kpc == e->m->stop_pc || kpc == e->m->stop_pc2) return 0;
        if (k > ti && (e->is_merge[k] || e->is_loop_hdr[k])) return 0;
        if (k < e->cur_i) {
            HvInsnKind kk = (HvInsnKind)e->kind[k];
            if (kk == HV_INSN_BRANCH) {
                uint32_t binsn = e->src_code[k];
                int cond = (binsn & 0x7c000000u) != 0x14000000u &&
                           ((binsn & 0xff000000u) != 0x54000000u || (binsn & 0xfu) < 14u);
                if (!cond) return 0;
                int64_t boff = (binsn & 0xff000000u) == 0x54000000u ? (sext((binsn >> 5) & 0x7ffff, 19) << 2)
                             : (binsn & 0x7e000000u) == 0x36000000u ? (sext((binsn >> 5) & 0x3fff, 14) << 2)
                                                                   : (sext((binsn >> 5) & 0x7ffff, 19) << 2);
                uint64_t bt = kpc + (uint64_t)boff;
                /* Allow up to 2 forward early-exit guards targeting strictly past the loop back-edge. */
                if (boff <= 0 || bt <= pc || ++n_exits > 2u) return 0;
            } else if (kk != HV_INSN_COPY && kk != HV_INSN_MEMORY && kk != HV_INSN_PCREL &&
                       kk != HV_INSN_LOAD_LITERAL && kk != HV_INSN_PAC && kk != HV_INSN_PREFETCH) {
                return 0;
            }
        }
    }
    /* Wave 77C / 79C: WGUARD stride-pinned loop unrolling for EL0 (win1/swin/win2) and EL1 (kwin).
       Supports both 1-pointer loops (strlen/memset/zero-scan) and 2-pointer loops (memcpy/memcmp/strcpy):
       pin host base(s) ONCE before 4x..8x unrolled 1-word accesses; any miss or WGUARD fault jumps to
       back_hot (ti) with architectural base registers exact. */
    int is_el1 = (e->flags & HV_BLOCK_EL1) != 0;
    int win_bits = !is_el1 ? hv_window_enabled() : 0;
    int kwin_shift = is_el1 ? hv_kwindow_shift() : 0;
    int stride_win = is_el1 ? (kwin_shift != 0) : hv_window_has_primary(win_bits);
    /* (A) 2-pointer stride-pinned loop: load [r0], #s0 + load/store [r1], #s1 + 0..3 clean copy insns. */
    if (stride_win && e->m && e->m->wft_enabled && !e->in_cold && !e->flat &&
        body_n >= 2u && body_n <= 5u && n_exits == 0 &&
        e->kind[ti] == HV_INSN_MEMORY && e->kind[ti + 1u] == HV_INSN_MEMORY) {
        HvMemOp s0, s1;
        if (get_memop(e, ti, e->src_code[ti], &s0) == 0 &&
            get_memop(e, ti + 1u, e->src_code[ti + 1u], &s1) == 0 &&
            s0.load && !s0.store &&
            (s0.kind == HV_MEM_SINGLE || s0.kind == HV_MEM_PAIR) &&
            (s1.kind == HV_MEM_SINGLE || s1.kind == HV_MEM_PAIR) &&
            !s0.unpriv && !s1.unpriv &&
            s0.mode == HV_ADDR_POST && s1.mode == HV_ADDR_POST &&
            s0.imm > 0 && s0.imm <= 64 && s1.imm > 0 && s1.imm <= 64 &&
            s0.rn < 31 && s1.rn < 31 && s0.rn != s1.rn &&
            !is_stolen(s0.rn) && !is_stolen(s1.rn) &&
            (s0.vec || (!is_stolen(s0.rt) && (s0.kind != HV_MEM_PAIR || !is_stolen(s0.rt2)))) &&
            (s1.vec || (!is_stolen(s1.rt) && (s1.kind != HV_MEM_PAIR || !is_stolen(s1.rt2)))) &&
            !(s0.load && !s0.vec && (s0.rt == s0.rn || s0.rt == s1.rn || (s0.kind == HV_MEM_PAIR && (s0.rt2 == s0.rn || s0.rt2 == s1.rn)))) &&
            !(s1.load && !s1.vec && (s1.rt == s0.rn || s1.rt == s1.rn || (s1.kind == HV_MEM_PAIR && (s1.rt2 == s0.rn || s1.rt2 == s1.rn))))) {
            int body_ok = 1;
            for (uint32_t k = ti + 2u; k < e->cur_i && body_ok; k++) {
                if (e->kind[k] != HV_INSN_COPY) { body_ok = 0; break; }
                uint32_t f = e->gpr_fields[k], bi = e->src_code[k];
                if (!f) { body_ok = 0; break; }
                for (int fi = 0; fi < 4; fi++) {
                    if (f & (1u << fi)) {
                        int r = hv_field_reg(bi, fi);
                        if (is_stolen(r)) { body_ok = 0; break; }
                    }
                }
                if ((f & 1u) && ((bi & 31u) == (uint32_t)s0.rn || (bi & 31u) == (uint32_t)s1.rn)) body_ok = 0;
            }
            uint32_t sextra = (body_n <= 3u && s0.imm <= 32 && s1.imm <= 32) ? 7u : 3u;
            int64_t sc0 = 1ll << s0.size, sc1 = 1ll << s1.size;
            int64_t mo0 = (int64_t)(sextra - 1u) * s0.imm, mo1 = (int64_t)(sextra - 1u) * s1.imm;
            int enc0 = s0.kind == HV_MEM_PAIR ? (s0.imm % sc0 == 0 && (mo0 / sc0) < 64)
                                              : ((s0.imm % sc0 == 0 && (mo0 >> s0.size) < 4096) || mo0 < 256);
            int enc1 = s1.kind == HV_MEM_PAIR ? (s1.imm % sc1 == 0 && (mo1 / sc1) < 64)
                                              : ((s1.imm % sc1 == 0 && (mo1 >> s1.size) < 4096) || mo1 < 256);
            uint32_t need_hot = sextra * (body_n + 3u) + 32u;
            if (body_ok && enc0 && enc1 && mo0 <= 256 && mo1 <= 256 &&
                e->n + need_hot < MAX_WORDS && e->other_n + 64u < MAX_WORDS &&
                e->nwft + 2u * sextra < MAX_RELS && e->nrel + 12u < MAX_RELS && e->nool + 2u < MAX_OOL) {
                uint32_t inv_bare = ((bare & 0xff000000u) == 0x54000000u) ? (bare ^ 1u) : (bare ^ (1u << 24));
                rc_reset(e);
                e->pin_grp = -1;
                e->pin_grp2 = -1;
                e->pin_win = 0;
                e->sp_derived_mask = (1u << 31) | (1u << 29);
                e->win_ok_mask = 0;
                memset(e->val_kind, 0, sizeof e->val_kind);
                uint32_t sexit[7], swft[14];
                uint32_t nw = 0;
                sexit[0] = e->n;
                put(e, inv_bare);
                uint32_t m0, m1;
                if (is_el1) {
                    put(e, LDP_X(HV_SCR0, HV_SCR1, HV_HOST_CPU, HV_CPU_KWIN_TAG)); /* x12=tag, x13=kwin_base */
                    put(e, EOR_LSR(HV_SCR2, HV_SCR0, s0.rn, kwin_shift));
                    m0 = e->n; put(e, CBNZ_X(HV_SCR2));
                    put(e, EOR_LSR(HV_SCR2, HV_SCR0, s1.rn, kwin_shift));
                    m1 = e->n; put(e, CBNZ_X(HV_SCR2));
                    put(e, ADD_LSL(HV_SCR2, s0.rn, HV_SCR1, 0)); /* x15 = s0.rn + kwin_base */
                    put(e, ADD_LSL(HV_SCR1, s1.rn, HV_SCR1, 0)); /* x13 = s1.rn + kwin_base */
                } else {
                    put_win_check(e, HV_SCR0, s0.rn, win_bits);
                    m0 = e->n; put(e, CBNZ_X(HV_SCR0));
                    put_win_check(e, HV_SCR0, s1.rn, win_bits);
                    m1 = e->n; put(e, CBNZ_X(HV_SCR0));
                    put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_WIN_BASE));
                    put(e, ADD_LSL(HV_SCR2, s0.rn, HV_SCR0, 0)); /* x15 = s0.rn + win_base */
                    put(e, ADD_LSL(HV_SCR1, s1.rn, HV_SCR0, 0)); /* x13 = s1.rn + win_base */
                }
                uint32_t pin_join = e->n;
                for (uint32_t u = 0; u < sextra; u++) {
                    if (u > 0) {
                        sexit[u] = e->n;
                        put(e, inv_bare);
                    }
                    const HvMemOp *ops[2] = {&s0, &s1};
                    const uint32_t bases[2] = {HV_SCR2, HV_SCR1};
                    const int64_t scs[2] = {sc0, sc1};
                    for (int p = 0; p < 2; p++) {
                        const HvMemOp *op = ops[p];
                        int64_t off_u = (int64_t)u * op->imm;
                        uint32_t out_u;
                        if (op->kind == HV_MEM_PAIR) {
                            uint32_t opc = op->vec ? op->size - 2u : (op->sign ? 1u : op->size == 3 ? 2u : 0u);
                            out_u = opc << 30 | 0x29000000u | (uint32_t)op->vec << 26 | (uint32_t)op->load << 22 |
                                    ((uint32_t)(off_u >> op->size) & 0x7fu) << 15 | (uint32_t)op->rt2 << 10 |
                                    bases[p] << 5 | (uint32_t)op->rt;
                        } else {
                            uint32_t size = op->vec ? (op->size == 4 ? 0 : op->size) : op->size;
                            uint32_t opc = op->vec ? ((op->size == 4 ? 2u : 0u) | op->load)
                                                   : (op->store ? 0 : op->sign == 64 ? 2 : op->sign == 32 ? 3 : 1);
                            if (off_u % scs[p] == 0 && (off_u >> op->size) < 4096)
                                out_u = size << 30 | 0x39000000u | (uint32_t)op->vec << 26 | opc << 22 |
                                        (uint32_t)(off_u >> op->size) << 10 | bases[p] << 5 | (uint32_t)op->rt;
                            else
                                out_u = size << 30 | 0x38000000u | (uint32_t)op->vec << 26 | opc << 22 |
                                        ((uint32_t)off_u & 0x1ffu) << 12 | bases[p] << 5 | (uint32_t)op->rt;
                        }
                        put(e, out_u);
                        swft[nw] = e->nwft++;
                        e->wft[swft[nw]].hot_at = (uint16_t)(e->n - 1);
                        nw++;
                    }
                    put_add_imm(e, s0.rn, s0.rn, s0.imm);
                    put_add_imm(e, s1.rn, s1.rn, s1.imm);
                    for (uint32_t k = ti + 2u; k < e->cur_i; k++) put(e, e->src_code[k]);
                }
                uint32_t back_hot = e->n;
                put_hoisted_check(e, bare, target, pc);
                uint32_t bw = bare;
                if (hv_branch_retarget(&bw, (int64_t)e->insn_off[ti] - (int64_t)e->n)) {
                    put(e, bw);
                } else {
                    put(e, bare);
                    put_ool(e, (Ool){.kind = OOL_EXIT, .pc = target, .plain = 2});
                }
                for (uint32_t u = 0; u < sextra; u++)
                    hv_branch_retarget(&e->w[sexit[u]], (int64_t)e->n - (int64_t)sexit[u]);
                cold_on(e);
                int w2s = !is_el1 ? hv_window_win2_shift() : 0;
                uint32_t w2m0 = ~0u, w2m1 = ~0u;
                if (w2s) {
                    uint32_t cw2 = e->n;
                    plink(e, m0, 0, cw2, 1);
                    plink(e, m1, 0, cw2, 1);
                    put(e, LDP_X(HV_SCR0, HV_SCR2, HV_HOST_CPU, HV_CPU_WIN2_TAG)); /* x12=tag, x15=win2_base */
                    put(e, EOR_LSR(HV_SCR1, HV_SCR0, s0.rn, w2s));
                    w2m0 = e->n; put(e, CBNZ_X(HV_SCR1));
                    put(e, EOR_LSR(HV_SCR1, HV_SCR0, s1.rn, w2s));
                    w2m1 = e->n; put(e, CBNZ_X(HV_SCR1));
                    put(e, ADD_LSL(HV_SCR1, s1.rn, HV_SCR2, 0)); /* x13 = s1.rn + win2_base */
                    put(e, ADD_LSL(HV_SCR2, s0.rn, HV_SCR2, 0)); /* x15 = s0.rn + win2_base */
                    put(e, B_OP);
                    plink(e, e->n - 1, 1, pin_join, 0);
                }
                uint32_t cold_fb = e->n;
                if (w2s) {
                    plink(e, w2m0, 1, cold_fb, 1);
                    plink(e, w2m1, 1, cold_fb, 1);
                } else {
                    plink(e, m0, 0, cold_fb, 1);
                    plink(e, m1, 0, cold_fb, 1);
                }
                for (uint32_t k = 0; k < nw; k++) e->wft[swft[k]].cold_at = (uint16_t)cold_fb;
                put(e, B_OP);
                plink(e, e->n - 1, 1, back_hot, 0);
                cold_off(e);
                return 1;
            }
        }
    }
    /* (B) 1-pointer stride-pinned loop (EL0 win1/swin/win2 or EL1 kwin). */
    if (stride_win && e->m && e->m->wft_enabled && !e->in_cold && !e->flat &&
        body_n <= 4u && n_exits == 0 && e->kind[ti] == HV_INSN_MEMORY) {
        HvMemOp sop;
        if (get_memop(e, ti, e->src_code[ti], &sop) == 0 &&
            (sop.kind == HV_MEM_SINGLE || sop.kind == HV_MEM_PAIR) &&
            !sop.unpriv && sop.mode == HV_ADDR_POST && sop.imm > 0 && sop.imm <= 64 &&
            sop.rn < 31 && !is_stolen(sop.rn) &&
            (sop.vec || (!is_stolen(sop.rt) && (sop.kind != HV_MEM_PAIR || !is_stolen(sop.rt2)))) &&
            !(sop.load && !sop.vec && (sop.rt == sop.rn || (sop.kind == HV_MEM_PAIR && sop.rt2 == sop.rn)))) {
            int body_ok = 1;
            for (uint32_t k = ti + 1u; k < e->cur_i && body_ok; k++) {
                if (e->kind[k] != HV_INSN_COPY) { body_ok = 0; break; }
                uint32_t f = e->gpr_fields[k], bi = e->src_code[k];
                if (!f) { body_ok = 0; break; }
                for (int fi = 0; fi < 4; fi++) {
                    if (f & (1u << fi)) {
                        int r = hv_field_reg(bi, fi);
                        if (is_stolen(r)) { body_ok = 0; break; }
                    }
                }
                if ((f & 1u) && (bi & 31u) == (uint32_t)sop.rn) body_ok = 0; /* writes base reg */
            }
            uint32_t sextra = (body_n <= 2u && sop.imm <= 32) ? 7u : (sop.imm <= 32 ? 3u : 1u);
            int64_t scale = 1ll << sop.size;
            int64_t max_off = (int64_t)(sextra - 1u) * sop.imm;
            int enc_ok = sop.kind == HV_MEM_PAIR
                       ? (sop.imm % scale == 0 && (max_off / scale) < 64)
                       : ((sop.imm % scale == 0 && (max_off >> sop.size) < 4096) || max_off < 256);
            uint32_t need_hot = sextra * (body_n + 2u) + 24u;
            if (body_ok && enc_ok && max_off <= 256 &&
                e->n + need_hot < MAX_WORDS && e->other_n + 64u < MAX_WORDS &&
                e->nwft + sextra < MAX_RELS && e->nrel + 8u < MAX_RELS && e->nool + 2u < MAX_OOL) {
                uint32_t inv_bare = ((bare & 0xff000000u) == 0x54000000u) ? (bare ^ 1u) : (bare ^ (1u << 24));
                rc_reset(e);
                e->pin_grp = -1;
                e->pin_grp2 = -1;
                e->pin_win = 0;
                e->sp_derived_mask = (1u << 31) | (1u << 29);
                e->win_ok_mask = 0;
                memset(e->val_kind, 0, sizeof e->val_kind);
                uint32_t sexit[7], swft[7];
                sexit[0] = e->n;
                put(e, inv_bare);
                uint32_t w1_miss;
                if (is_el1) {
                    put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_KWIN_TAG));
                    put(e, EOR_LSR(HV_SCR2, HV_SCR2, sop.rn, kwin_shift));
                    w1_miss = e->n;
                    put(e, CBNZ_X(HV_SCR2));
                    put(e, ADD_LSL(HV_SCR2, sop.rn, HV_SCR1, 0));
                } else {
                    put_win_check(e, HV_SCR2, sop.rn, win_bits);
                    w1_miss = e->n;
                    put(e, CBNZ_X(HV_SCR2));
                    put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
                    put(e, ADD_LSL(HV_SCR2, sop.rn, HV_SCR1, 0));
                }
                uint32_t pin_join = e->n;
                for (uint32_t u = 0; u < sextra; u++) {
                    if (u > 0) {
                        sexit[u] = e->n;
                        put(e, inv_bare);
                    }
                    int64_t off_u = (int64_t)u * sop.imm;
                    uint32_t out_u;
                    if (sop.kind == HV_MEM_PAIR) {
                        uint32_t opc = sop.vec ? sop.size - 2u : (sop.sign ? 1u : sop.size == 3 ? 2u : 0u);
                        out_u = opc << 30 | 0x29000000u | (uint32_t)sop.vec << 26 | (uint32_t)sop.load << 22 |
                                ((uint32_t)(off_u >> sop.size) & 0x7fu) << 15 | (uint32_t)sop.rt2 << 10 | HV_SCR2 << 5 | (uint32_t)sop.rt;
                    } else {
                        uint32_t size = sop.vec ? (sop.size == 4 ? 0 : sop.size) : sop.size;
                        uint32_t opc = sop.vec ? ((sop.size == 4 ? 2u : 0u) | sop.load)
                                               : (sop.store ? 0 : sop.sign == 64 ? 2 : sop.sign == 32 ? 3 : 1);
                        if (off_u % scale == 0 && (off_u >> sop.size) < 4096)
                            out_u = size << 30 | 0x39000000u | (uint32_t)sop.vec << 26 | opc << 22 |
                                    (uint32_t)(off_u >> sop.size) << 10 | HV_SCR2 << 5 | (uint32_t)sop.rt;
                        else
                            out_u = size << 30 | 0x38000000u | (uint32_t)sop.vec << 26 | opc << 22 |
                                    ((uint32_t)off_u & 0x1ffu) << 12 | HV_SCR2 << 5 | (uint32_t)sop.rt;
                    }
                    put(e, out_u);
                    swft[u] = e->nwft++;
                    e->wft[swft[u]].hot_at = (uint16_t)(e->n - 1);
                    put_add_imm(e, sop.rn, sop.rn, sop.imm);
                    for (uint32_t k = ti + 1u; k < e->cur_i; k++) put(e, e->src_code[k]);
                }
                uint32_t back_hot = e->n;
                put_hoisted_check(e, bare, target, pc);
                uint32_t bw = bare;
                if (hv_branch_retarget(&bw, (int64_t)e->insn_off[ti] - (int64_t)e->n)) {
                    put(e, bw);
                } else {
                    put(e, bare);
                    put_ool(e, (Ool){.kind = OOL_EXIT, .pc = target, .plain = 2});
                }
                for (uint32_t u = 0; u < sextra; u++)
                    hv_branch_retarget(&e->w[sexit[u]], (int64_t)e->n - (int64_t)sexit[u]);
                cold_on(e);
                int w2s = !is_el1 ? hv_window_win2_shift() : 0;
                int use_sw = (!is_el1 && win_bits == 2 && !sop.store);
                uint32_t sw_m1 = ~0u, sw_m2 = ~0u, w2_miss = ~0u, w2b_miss = ~0u;
                if (use_sw) {
                    plink(e, w1_miss, 0, e->n, 1);
                    put_swin_mask_check(e, sop.rn, &sw_m1, &sw_m2);
                    put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_SWIN_BASE));
                    put(e, ADD_LSL(HV_SCR2, sop.rn, HV_SCR1, 0));
                    put(e, B_OP);
                    plink(e, e->n - 1, 1, pin_join, 0);
                }
                if (w2s) {
                    uint32_t cw2 = e->n;
                    if (use_sw) plink(e, sw_m1, 1, cw2, 1);
                    else plink(e, w1_miss, 0, cw2, 1);
                    put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2_TAG));
                    put(e, EOR_LSR(HV_SCR2, HV_SCR2, sop.rn, w2s));
                    w2_miss = e->n;
                    put(e, CBNZ_X(HV_SCR2));
                    put(e, ADD_LSL(HV_SCR2, sop.rn, HV_SCR1, 0));
                    put(e, B_OP);
                    plink(e, e->n - 1, 1, pin_join, 0);
                    uint32_t cw2b = e->n;
                    plink(e, w2_miss, 1, cw2b, 1);
                    put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2B_TAG));
                    put(e, EOR_LSR(HV_SCR2, HV_SCR2, sop.rn, w2s));
                    w2b_miss = e->n;
                    put(e, CBNZ_X(HV_SCR2));
                    put(e, ADD_LSL(HV_SCR2, sop.rn, HV_SCR1, 0));
                    put(e, B_OP);
                    plink(e, e->n - 1, 1, pin_join, 0);
                }
                uint32_t cold_fb = e->n;
                if (use_sw) {
                    if (!w2s) plink(e, sw_m1, 1, cold_fb, 1);
                    plink(e, sw_m2, 1, cold_fb, 1);
                }
                if (w2s) plink(e, w2b_miss, 1, cold_fb, 1);
                if (!use_sw && !w2s) plink(e, w1_miss, 0, cold_fb, 1);
                for (uint32_t u = 0; u < sextra; u++) e->wft[swft[u]].cold_at = (uint16_t)cold_fb;
                put(e, B_OP);
                plink(e, e->n - 1, 1, back_hot, 0);
                cold_off(e);
                return 1;
            }
        }
    }
    /* Unrolled copies run with nogroup=1 and do not refresh gaddend slots; if a live group starts
       inside the loop body and extends past the loop into an early-exit merge target, unrolling
       would let the 2nd iteration jump to that target with the 1st iteration's stale gaddend. */
    if (n_exits > 0 && !e->nogroup) {
        for (uint32_t g = 0; g < e->ngrp; g++) {
            if (e->grp[g].live && e->grp[g].first >= ti && e->grp[g].first < e->cur_i && e->grp[g].last > e->cur_i)
                return 0;
        }
    }
    uint32_t extra = (body_n <= 3u && n_exits == 0) ? 3u : 1u;
    uint32_t est = extra * (body_n * WORDS_PER_INSN_MAX + 6u) + 32u;
    if (e->n + est >= MAX_WORDS || e->other_n + est >= MAX_WORDS ||
        e->npool + extra * 8u >= MAX_LITS || e->nool + extra * 12u >= MAX_OOL ||
        e->nfwd + extra * n_exits >= MAX_OOL || e->nrel + extra * 16u >= MAX_RELS)
        return 0;
    uint32_t inv_bare = ((bare & 0xff000000u) == 0x54000000u) ? (bare ^ 1u) : (bare ^ (1u << 24));
    rc_reset(e);
    e->pin_grp = -1;
    e->pin_grp2 = -1;
    e->pin_win = 0;
    e->sp_derived_mask = (1u << 31) | (1u << 29);
    e->win_ok_mask = 0;
    memset(e->val_kind, 0, sizeof e->val_kind);
    uint32_t exit_br[3];
    uint64_t saved_pc = e->cur_pc;
    uint32_t saved_i = e->cur_i;
    int saved_nogroup = e->nogroup;
    for (uint32_t u = 0; u < extra; u++) {
        exit_br[u] = e->n;
        put(e, inv_bare);
        e->nogroup = 1;
        e->unroll_keep_win = (uint8_t)(u + 1 < extra);
        e->cur_i = HV_MAX_BLOCK_INSNS;
        for (uint32_t k = ti; k < saved_i; k++) {
            e->cur_pc = e->block_va + 4ull * k;
            translate_one(e, e->src_code[k], e->cur_pc);
        }
        rc_flush(e, 7u, 1);
        e->pin_grp = -1;
        e->pin_grp2 = -1;
        e->sp_derived_mask = (1u << 31) | (1u << 29);
        e->win_ok_mask = 0;
        memset(e->val_kind, 0, sizeof e->val_kind);
    }
    e->unroll_keep_win = 0;
    e->pin_win = 0;
    e->win_ok_mask = 0;
    e->cur_pc = saved_pc;
    e->cur_i = saved_i;
    e->nogroup = saved_nogroup;
    put_hoisted_check(e, bare, target, pc);
    uint32_t bw = bare;
    if (hv_branch_retarget(&bw, (int64_t)e->insn_off[ti] - (int64_t)e->n)) {
        put(e, bw);
    } else {
        put(e, bare);
        put_ool(e, (Ool){.kind = OOL_EXIT, .pc = target, .plain = 2});
    }
    for (uint32_t u = 0; u < extra; u++)
        hv_branch_retarget(&e->w[exit_br[u]], (int64_t)e->n - (int64_t)exit_br[u]);
    return 1;
}

static int try_inline_fwd_branch(Emit *e, uint32_t bare, uint64_t target, uint64_t pc) {
    /* A forward conditional branch whose target is already inside this superblock (a diamond if/guard
       or early return) becomes a single direct hot branch with zero chain slot, zero cold stub, and
       zero duplicate block translation at the merge point. */
    if (!superblocks() || e->in_cold || e->no_ijc || !e->m->chain || e->m->trace || e->nfwd >= MAX_OOL) return 0;
    if (target <= pc + 4 || ((target - e->block_va) & 3)) return 0;
    uint64_t diff = (target - e->block_va) >> 2;
    if (diff >= e->sb_safe_end) return 0;
    uint32_t ti = (uint32_t)diff;
    if (!e->is_merge[ti]) return 0;
    e->fwd[e->nfwd].at = e->n;
    e->fwd[e->nfwd].ti = ti;
    e->nfwd++;
    if (ti < 64) {
        if (!e->merge_win_seen[ti]) {
            e->merge_win[ti] = (uint8_t)e->pin_win;
            e->merge_win_seen[ti] = 1;
        } else if (e->merge_win[ti] != (uint8_t)e->pin_win) {
            e->merge_win[ti] = 0;
        }
        if (!e->merge_win_ok_seen[ti]) {
            e->merge_win_ok[ti] = e->win_ok_mask;
            if (e->win_ok_mask) {
                memcpy(e->merge_win_lo[ti], e->win_ok_lo, sizeof e->win_ok_lo);
                memcpy(e->merge_win_hi[ti], e->win_ok_hi, sizeof e->win_ok_hi);
                memcpy(e->merge_win_deps[ti], e->win_ok_deps, sizeof e->win_ok_deps);
                memcpy(e->merge_win_kind[ti], e->win_ok_kind, sizeof e->win_ok_kind);
            }
            e->merge_win_ok_seen[ti] = 1;
        } else {
            uint32_t both = e->merge_win_ok[ti] & e->win_ok_mask;
            for (uint32_t m = both; m; m &= m - 1u) {
                int r = __builtin_ctz(m);
                if (e->merge_win_kind[ti][r] != e->win_ok_kind[r]) {
                    both &= ~(1u << r);
                    continue;
                }
                if (e->win_ok_lo[r] < e->merge_win_lo[ti][r]) e->merge_win_lo[ti][r] = e->win_ok_lo[r];
                if (e->win_ok_hi[r] > e->merge_win_hi[ti][r]) e->merge_win_hi[ti][r] = e->win_ok_hi[r];
                e->merge_win_deps[ti][r] |= e->win_ok_deps[r];
            }
            e->merge_win_ok[ti] = both;
        }
        if (!e->merge_pin_seen[ti]) {
            e->merge_pin1[ti] = (int8_t)e->pin_grp;
            e->merge_pin2[ti] = (int8_t)e->pin_grp2;
            e->merge_pin_seen[ti] = 1;
        } else {
            if (e->merge_pin1[ti] != e->pin_grp) e->merge_pin1[ti] = -1;
            if (e->merge_pin2[ti] != e->pin_grp2) e->merge_pin2[ti] = -1;
        }
    }
    put(e, bare);
    return 1;
}

static int is_fp_insn(uint32_t insn);
static int is_group_safe_sysreg(uint32_t insn, uint32_t flags, int log);

/* Scan a short straight-line same-page leaf callee (0..16 non-branching insns ending in RET/RETAA/RETAB,
   none modifying x30). Used by snapshot/merge/group planners and try_inline_leaf_call. */
static int scan_inline_leaf(const HvMachine *m, const uint32_t *page_host, uint64_t page, uint64_t target,
                            uint32_t flags, uint32_t *leaf_out, uint32_t *n_out) {
    if (!page_host) return 0;
    uint64_t pmask = (1ull << HV_TLB_PAGE_BITS) - 1;
    if ((target & ~pmask) != page || target == m->stop_pc || target == m->stop_pc2) return 0;
    uint32_t c_off = (uint32_t)((target & pmask) >> 2);
    uint32_t c_lim = (1u << (HV_TLB_PAGE_BITS - 2)) - c_off;
    uint32_t n = 0;
    for (; n <= 16 && n < c_lim; n++) {
        uint64_t cpc = target + 4ull * n;
        if (cpc == m->stop_pc || cpc == m->stop_pc2) return 0;
        uint32_t ci = __atomic_load_n(&page_host[c_off + n], __ATOMIC_RELAXED);
        if (ci == 0xd65f03c0u || ci == 0xd65f0bffu || ci == 0xd65f0fffu) { /* RET x30, RETAA, RETAB */
            if (n_out) *n_out = n;
            return 1;
        }
        if (n == 16) return 0;
        HvInsnKind ck = hv_classify(ci);
        if ((flags & HV_BLOCK_FPOFF) && ck != HV_INSN_UNDEFINED && is_fp_insn(ci)) return 0;
        if (ck == HV_INSN_COPY) {
            uint32_t f = (uint32_t)hv_gpr_fields(ci);
            if ((f & HV_FIELD_RD) && (ci & 31u) == 30u) return 0;
        } else if (ck == HV_INSN_PCREL || ck == HV_INSN_LOAD_LITERAL) {
            if ((ci & 31u) == 30u) return 0;
        } else if (ck == HV_INSN_PAC) {
            if (pac_effect(ci) == 1) return 0;
        } else if (ck == HV_INSN_PREFETCH) {
            /* ok */
        } else if (ck == HV_INSN_BARRIER) {
            uint32_t op2 = (ci >> 5) & 7u;
            if (op2 != 2 && op2 != 4 && op2 != 5 && op2 != 7) return 0;
        } else if (ck == HV_INSN_SYSREG) {
            if (!is_group_safe_sysreg(ci, flags, m->log)) return 0;
            if (((ci >> 21) & 1u) && (ci & 31u) == 30u) return 0; /* MRS x30 clobbers LR */
        } else if (ck == HV_INSN_MEMORY) {
            HvMemOp cop;
            if (hv_mem_decode(ci, &cop) != 0) return 0;
            if (cop.load && !cop.vec && (cop.rt == 30 || (cop.kind == HV_MEM_PAIR && cop.rt2 == 30))) return 0;
            if ((cop.mode == HV_ADDR_PRE || cop.mode == HV_ADDR_POST) && cop.rn == 30) return 0;
            if (cop.kind == HV_MEM_CAS && cop.rs == 30) return 0;
            if (cop.kind == HV_MEM_CASP && (cop.rs == 30 || cop.rs == 29)) return 0;
            if (cop.kind == HV_MEM_EXCL && cop.store && cop.rs == 30) return 0;
        } else {
            return 0;
        }
        if (leaf_out) leaf_out[n] = ci;
    }
    return 0;
}

/* Inline a short straight-line same-page leaf callee. Returns 2 if the caller superblock can
   continue inline at pc+4, 1 if the block ended with a branch exit to pc+4, or 0 if not inlined. */
static int try_inline_leaf_call(Emit *e, uint64_t target, uint64_t pc) {
    if (!superblocks() || !e->page_host || e->in_cold || e->flat || e->no_ijc || !e->m->chain || e->m->trace ||
        hv_knob[HV_K_TEST3])
        return 0;
    uint32_t leaf[16], n = 0;
    if (!scan_inline_leaf(e->m, e->page_host, e->page, target, e->flags, leaf, &n)) return 0;
    if (e->n + (n + 3u) * WORDS_PER_INSN_MAX >= MAX_WORDS || e->other_n + (n + 3u) * WORDS_PER_INSN_MAX >= MAX_WORDS ||
        e->npool + 16u >= MAX_LITS || e->nool + 16u >= MAX_OOL || e->nrel + 32u >= MAX_RELS)
        return 0;
    uint64_t pmask = (1ull << HV_TLB_PAGE_BITS) - 1;
    uint32_t slo = (uint32_t)((target & pmask) >> 8);
    uint32_t shi = (uint32_t)(((target + (uint64_t)n * 4u) & pmask) >> 8);
    uint64_t sm = ~0ull << slo;
    if (shi < 63u) sm &= (1ull << (shi + 1u)) - 1ull;
    e->extra_submask |= sm;
    rc_reset(e);
    e->pin_grp = -1;
    e->pin_grp2 = -1;
    put_va_const_to(e, 30, pc + 4);
    e->win_ok_mask &= ~(1u << 30);
    memset(e->val_kind, 0, sizeof e->val_kind);
    uint64_t saved_pc = e->cur_pc;
    uint32_t saved_i = e->cur_i;
    int saved_nogroup = e->nogroup;
    e->nogroup = 1;
    e->in_excl++;
    e->cur_i = HV_MAX_BLOCK_INSNS;
    for (uint32_t k = 0; k < n; k++) {
        e->cur_pc = target + 4ull * k;
        translate_one(e, leaf[k], e->cur_pc);
    }
    e->in_excl--;
    e->cur_pc = saved_pc;
    e->cur_i = saved_i;
    e->nogroup = saved_nogroup;
    rc_flush(e, 7u, 1);
    e->pin_grp = -1;
    e->pin_grp2 = -1;
    memset(e->val_kind, 0, sizeof e->val_kind);
    if (go_on(e, pc) && pc + 4 != e->m->stop_pc && pc + 4 != e->m->stop_pc2) return 2;
    e->pin_win = 0;
    put_branch_exit(e, pc + 4, 1);
    return 1;
}

/* Ends the block (returns 1), or 0 for a conditional branch or continued leaf call the block goes on past. */
static int translate_branch(Emit *e, uint32_t insn, uint64_t pc) {
    rc_flush(e, 7u, 0);
    if ((insn & 0x7c000000) == 0x14000000) { /* B, BL */
        uint64_t target = pc + (sext(insn & 0x3ffffff, 26) << 2);
        if (insn >> 31) {
            int lc = try_inline_leaf_call(e, target, pc);
            if (lc) return lc == 1;
        }
        if (!(insn >> 31) && e->cur_i < 64 && ((e->inline_b_mask >> e->cur_i) & 1ull) &&
            try_inline_fwd_branch(e, B_OP, target, pc)) {
            rc_reset(e);
            e->pin_grp = -1;
            e->pin_grp2 = -1;
            e->pin_win = 0;
            e->win_ok_mask = 0;
            memset(e->val_kind, 0, sizeof e->val_kind);
            return 0;
        }
        rc_reset(e);
        e->pin_grp = -1;
        e->pin_grp2 = -1;
        /* Unconditional backward B to a clean instruction already emitted in this block (while(1)/for(;;) loop):
           emit hoisted exit_req check + direct hot B with zero chain slot, zero cold trampoline, and zero first-iter exit. */
        if (!(insn >> 31) && hoist_check(e, target, pc) && !e->in_cold && !e->no_ijc && e->m->chain &&
            target >= e->block_va && target <= pc && target != e->m->stop_pc && target != e->m->stop_pc2 &&
            !((target - e->block_va) & 3)) {
            uint32_t ti = (uint32_t)((target - e->block_va) >> 2);
            uint32_t bw = B_OP;
            if (ti <= e->cur_i && e->insn_clean[ti] &&
                hv_branch_retarget(&bw, (int64_t)e->insn_off[ti] - (int64_t)(e->n + 2))) {
                put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR2); /* ldr w15, [x14, #exit_req] */
                uint32_t to_req = e->n;
                put(e, 0x35000000u | HV_SCR2);                                    /* cbnz w15, cold_exit */
                put(e, bw);                                                       /* b loop_hdr */
                cold_on(e);
                link_here(e, to_req, 0);
                put_exit_to(e, target);
                cold_off(e);
                if (e->cur_i < 64 && ((e->dead_after_mask >> e->cur_i) & 1ull)) {
                    e->pin_win = 0;
                    e->win_ok_mask = 0;
                    memset(e->val_kind, 0, sizeof e->val_kind);
                    return 0;
                }
                return 1;
            }
        }
        if (insn >> 31) {
            if (use_ras(e)) put_call(e, pc + 4, 0);
            else put_va_const_to(e, 30, pc + 4);
        }
        put_branch_exit(e, target, 1);
        if (!(insn >> 31) && !e->in_cold && e->cur_i < 64 && ((e->dead_after_mask >> e->cur_i) & 1ull)) {
            e->pin_win = 0;
            e->win_ok_mask = 0;
            memset(e->val_kind, 0, sizeof e->val_kind);
            return 0;
        }
        return 1;
    }
    if ((insn & 0xff000000) == 0x54000000) { /* B.cond, BC.cond */
        uint64_t target = pc + (sext((insn >> 5) & 0x7ffff, 19) << 2);
        uint32_t cond = insn & 0xf;
        if (cond >= 14) {
            rc_reset(e);
            e->pin_grp = -1;
            e->pin_grp2 = -1;
            put_branch_exit(e, target, 1);
            return 1;
        }
        int hoist = hoist_check(e, target, pc);
        if (!try_unroll_back_branch(e, 0x54000000u | cond, target, pc, hoist)) {
            if (hoist) {
                e->rc_guest[2] = -1;
                e->pin_grp = -1; /* put_hoisted_check only touches x15; keep pin_grp2 (x7) live */
                put_hoisted_check(e, 0x54000000u | cond, target, pc);
            }
            if (!try_inline_back_branch(e, 0x54000000u | cond, target, pc, hoist) &&
                !try_inline_fwd_branch(e, 0x54000000u | cond, target, pc)) {
                put(e, 0x54000000u | cond);
                put_ool(e, (Ool){.kind = OOL_EXIT, .pc = target, .plain = (uint8_t)(hoist ? 2 : 1)});
            }
        }
        if (superblocks() && go_on(e, pc)) return 0;
        rc_reset(e);
        e->pin_grp = -1;
        e->pin_grp2 = -1;
        put_branch_exit(e, pc + 4, 1);
        return 1;
    }
    /* CBZ/CBNZ (imm19) and TBZ/TBNZ (imm14) */
    int tb = (insn & 0x7e000000) == 0x36000000;
    uint64_t target = pc + (tb ? sext((insn >> 5) & 0x3fff, 14) << 2 : sext((insn >> 5) & 0x7ffff, 19) << 2);
    uint32_t bare = tb ? insn & ~(0x3fffu << 5) : insn & ~(0x7ffffu << 5);
    int rt = insn & 0x1f;
    if (!is_stolen(rt)) {
        int hoist = hoist_check(e, target, pc);
        if (!try_unroll_back_branch(e, bare, target, pc, hoist)) {
            if (hoist) {
                e->rc_guest[2] = -1;
                e->pin_grp = -1; /* put_hoisted_check only touches x15; keep pin_grp2 (x7) live */
                put_hoisted_check(e, bare, target, pc);
            }
            if (!try_inline_back_branch(e, bare, target, pc, hoist) &&
                !try_inline_fwd_branch(e, bare, target, pc)) {
                put(e, bare);
                put_ool(e, (Ool){.kind = OOL_EXIT, .pc = target, .plain = (uint8_t)(hoist ? 2 : 1)});
            }
        }
        if (superblocks() && go_on(e, pc)) return 0;
        rc_reset(e);
        e->pin_grp = -1;
        e->pin_grp2 = -1;
        put_branch_exit(e, pc + 4, 1);
        return 1;
    }
    uint8_t s = HV_SCR2; /* free scratch (never spilled/restored) */
    int hoist = hoist_check(e, target, pc);
    int cached = use_rc(e) ? rc_find(e, rt) : -1;
    if (cached >= 0 && !(hoist && rc_host[cached] == HV_SCR2)) {
        s = rc_host[cached];
    } else {
        s = (hoist || e->pin_grp >= 0) ? HV_SCR0 : HV_SCR2;
        int slot = s == HV_SCR0 ? 0 : 2;
        if (s == HV_SCR2) e->pin_grp = -1;
        put(e, LDR_X(s, HV_HOST_CPU, slot_of(rt)));
        if (use_rc(e)) {
            e->rc_guest[slot] = (int8_t)rt;
            e->rc_dirty &= (uint8_t)~(1u << slot);
        } else {
            e->rc_guest[slot] = -1;
        }
    }
    if (hoist) {
        e->rc_guest[2] = -1;
        e->pin_grp = -1; /* put_hoisted_check only touches x15; keep pin_grp2 (x7) live */
        put_hoisted_check(e, (bare & ~0x1fu) | s, target, pc);
    }
    if (!try_inline_back_branch(e, (bare & ~0x1fu) | s, target, pc, hoist) &&
        !try_inline_fwd_branch(e, (bare & ~0x1fu) | s, target, pc)) {
        put(e, (bare & ~0x1fu) | s);
        put_ool(e, (Ool){.kind = OOL_EXIT, .pc = target, .plain = (uint8_t)(hoist ? 2 : 1)});
    }
    if (superblocks() && go_on(e, pc)) return 0;
    rc_reset(e);
    e->pin_grp = -1;
    e->pin_grp2 = -1;
    put_branch_exit(e, pc + 4, 1);
    return 1;
}

/* BR, BLR, RET and their PAC forms. Ends the block. The target is looked up
   inline in the indirect-branch cache for this block's flags: a hit jumps
   straight to the target block's first entry (which reloads guest x1 and x0);
   a miss leaves for the dispatcher, which fills the cache. Tags are VA ^ salt,
   and the salt changes whenever mappings or code change. */
/* Peek at a GOT slot (loaded via ADRP + [ADD #imm] + LDR) in RAM to see if it holds a
   chainable target VA. Returns 1 and writes *out if direct chaining can guard against it. */
static int got_direct_target(Emit *e, uint64_t got_va, uint64_t *out) {
    HvCpu *cpu = hv_self;
    HvMachine *m = e->m;
    if (!cpu || (got_va & 7) || e->no_ijc || !m->chain || e->in_cold || e->flat || e->nsite >= MAX_OOL) return 0;
    if (__atomic_load_n(&m->slot_take, __ATOMIC_RELAXED) >= m->nslot_free &&
        __atomic_load_n(&m->nslots, __ATOMIC_RELAXED) >= m->max_slots) return 0;
    int el = (e->flags & HV_BLOCK_EL1) ? 1 : 0;
    const void *p = NULL;
    const HvTlbEntry *de = hv_tlb_ent(cpu, (uint32_t)(got_va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), hv_tlb_table(cpu, el));
    uint64_t dtag = de->tag;
    if (hv_tlb_is_r(dtag) && hv_tlb_tag_va(dtag) == (got_va & ~((1ull << HV_TLB_PAGE_BITS) - 1))) {
        p = (const void *)(uintptr_t)(got_va + (uint64_t)de->addend);
    } else {
        HvWalk w;
        hv_mmu_walk(cpu, got_va, HV_ACC_READ, el, &w);
        if (w.fsc || !w.r) return 0;
        p = hv_phys_ptr(m, w.pa, 8);
    }
    if (!p) return 0; /* RAM-only: never trigger an MMIO read during translation */
    uint64_t target = __atomic_load_n((const uint64_t *)p, __ATOMIC_RELAXED);
    if ((target & 3) || (int)((target >> 55) & 1) != el || target == m->stop_pc || target == m->stop_pc2) return 0;
    int same_page = (target & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page;
    if (!same_page && !cross_addend(e, target)) return 0;
    *out = target;
    return 1;
}

static void translate_branch_reg(Emit *e, uint32_t insn, uint64_t pc) {
    rc_flush(e, 7u, 0);
    uint32_t opc = (insn >> 21) & 3;
    int rn = (insn >> 5) & 0x1f;
    if (opc == 2 && ((insn >> 11) & 0x1f) == 1) rn = 30; /* RETAA, RETAB: the Rn field is all ones, the target is x30 */
    if (opc == 2 && rn == 30 && use_ras(e)) { /* RET, the usual way out of a function */
        rc_reset(e);
        e->pin_grp = -1;
        e->pin_grp2 = -1;
        put_return(e);
        return;
    }
    int src = HV_SCR2;
    if (is_stolen(rn)) {
        int cached = use_rc(e) ? rc_find(e, rn) : -1;
        if (cached >= 0) {
            if (rc_host[cached] != HV_SCR2) put(e, MOV_X(HV_SCR2, rc_host[cached]));
        } else {
            put(e, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(rn)));
        }
    } else if (opc == 1 && rn == 30) {
        put(e, MOV_X(HV_SCR2, 30));                         /* BLR x30: save before put_call overwrites x30 */
    } else {
        src = rn;                                           /* 31 is XZR here; skip hot mov x15, rn */
    }
    rc_reset(e);
    e->pin_grp = -1;
    e->pin_grp2 = -1;
    if (opc == 1) { /* BLR: after reading Rn */
        if (use_ras(e)) put_call(e, pc + 4, src == (int)HV_SCR2);
        else put_va_lit(e, 30, pc + 4);
    }
    /* Dyld / GOT stubs (ADRP + [ADD] + LDR + [AUTIA] + BR/BLR): guard runtime target == expected and jump via
       a direct chained B (with exec_tag + exit_req checks), avoiding the 4 MiB IJC lookup and indirect BR. */
    uint64_t expected = 0;
    if ((opc == 0 || opc == 1) && rn < 31 && e->val_kind[rn] == 2 && got_direct_target(e, e->val_addr[rn], &expected)) {
        uint32_t pool_idx = 0;
        uint32_t site_idx = e->nsite;
        put_pool_lit(e, HV_SCR1, expected, 0, 1, &pool_idx);
        put(e, 0xca000000u | (uint32_t)src << 16 | HV_SCR1 << 5 | HV_SCR1); /* eor x13, x13, src */
        uint32_t to_miss = e->n;
        put(e, CBNZ_X(HV_SCR1));
        put_branch_exit(e, expected, 1);
        if (e->nsite == site_idx + 1 && e->ntpl_got < 4) {
            e->tpl_got[e->ntpl_got].got_va = e->val_addr[rn];
            e->tpl_got[e->ntpl_got].pool_idx = (uint16_t)pool_idx;
            e->tpl_got[e->ntpl_got].site_idx = (uint16_t)site_idx;
            e->ntpl_got++;
        } else {
            e->tpl_ok = 0;
        }
        cold_on(e);
        link_here(e, to_miss, 0);
        put_ijc_jump_reg(e, 1, src);
        cold_off(e);
        return;
    }
    /* Computed-goto / jump-table dispatch (BR xN from register-indexed load or table ADD, e.g. JSC LLInt
       bytecode dispatch and clang switch tables): 2-way PIC misses ~98%, so jump directly via 2-way IJC. */
    int computed_goto = (opc == 0) && rn < 31 && ((e->dispatch_mask >> rn) & 1u);
    if ((opc == 0 || opc == 1) && !computed_goto && !e->no_ijc && !hv_knob[HV_K_NOPIC] && !hv_knob[HV_K_TEST3] &&
        (src != (int)HV_SCR2 || compact(e)) &&
        ((e->flags & ~HV_BLOCK_ENIA) == 0 || e->flags == (HV_BLOCK_EL1 | HV_BLOCK_SPX | HV_BLOCK_PAN))) {
        put_pic_ijc_jump_reg(e, 1, src, pc);
        return;
    }
    put_ijc_jump_reg(e, 1, src);
}

/* Loads and stores. A, T and U are borrowed host registers: A holds the guest
   address and then the host address, T and U index the TLB and then stand in
   for x18/x28 operands. A miss goes out of line to hv_mem_emulate, which does
   the whole instruction (writeback included) and comes back to the join. */
static void translate_mem(Emit *e, uint32_t insn, uint64_t pc);
static void put_load_field(Emit *e, int rt, uint32_t off);
static void put_store_field(Emit *e, int rt, uint32_t off);

/* LDXR/LDAXR and STXR/STLXR (not the pairs), the way QEMU does them: LDXR is
   an ordinary load that records the address, size and value; STXR, if the
   address still matches, is a compare-and-swap of that value (CASAL, through
   the ordinary fast path), and succeeds if memory still held it. Another CPU's
   store in between makes it fail, and so does an exception (which clears the
   address), as on hardware; only an ABA change goes unnoticed. */
static void translate_excl(Emit *e, uint32_t insn, uint64_t pc) {
    uint32_t size = insn >> 30;
    int rn = (insn >> 5) & 0x1f, rt = insn & 0x1f, rs = (insn >> 16) & 0x1f;
    int load = (insn >> 22) & 1;
    if (!load && (rs == 31 || rs == rt || rs == rn)) { /* the status register is the CAS's compare value: keep these in C */
        put_helper(e, pc, insn, HV_OP_MEM);
        return;
    }
    int a = rn;
    if (rn == 31) {
        put(e, ADD_SP_TO(HV_SCR2));
        a = HV_SCR2;
    } else if (is_stolen(rn)) {
        put(e, LDR_X(HV_SCR2, HV_HOST_CPU, slot_of(rn)));
        a = HV_SCR2;
    }
    if (load) {
        put(e, STR_X(a, HV_HOST_CPU, HV_CPU_EXCL_ADDR));
        put(e, 0x52800000u | (1u << size) << 5 | HV_SCR0);        /* movz w12, #bytes */
        put(e, 0xb9000000u | (HV_CPU_EXCL_SIZE / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR0); /* str w12, [x14, #excl_size] */
        if ((insn >> 15) & 1) /* LDAXR: keep the acquire (other CPUs' stores must be seen in order) */
            translate_mem(e, size << 30 | 0x08dffc00u | (uint32_t)rn << 5 | (uint32_t)rt, pc); /* ldar{b,h} rt, [rn] */
        else
            translate_mem(e, size << 30 | 0x39400000u | (uint32_t)rn << 5 | (uint32_t)rt, pc); /* ldr{b,h} rt, [rn] */
        put_store_field(e, rt, HV_CPU_EXCL_VAL);
        return;
    }
    put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_EXCL_ADDR));
    put(e, 0xca000000u | (uint32_t)a << 16 | HV_SCR0 << 5 | HV_SCR0); /* eor x12, x12, xa */
    uint32_t to_fail = e->n;
    put(e, CBNZ_X(HV_SCR0));
    put(e, 0x92800000u | HV_SCR0);                           /* movn x12, #0: the monitor clears either way */
    put(e, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_EXCL_ADDR));
    put_load_field(e, rs, HV_CPU_EXCL_VAL);                /* rs = the value LDXR saw */
    translate_mem(e, size << 30 | 0x08e0fc00u | (uint32_t)rs << 16 | (uint32_t)rn << 5 | (uint32_t)rt, pc); /* casal */
    /* rs now holds what memory held: success if that is what LDXR saw. */
    if (is_stolen(rs)) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, slot_of(rs)));
    else put(e, MOV_X(HV_SCR1, rs));
    put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_EXCL_VAL));
    put(e, 0xca000000u | HV_SCR1 << 16 | HV_SCR0 << 5 | HV_SCR0); /* eor x12, x12, x13 */
    uint32_t to_lost = e->n;
    put(e, CBNZ_X(HV_SCR0));
    put_const_to(e, rs, 0);
    uint32_t to_done = e->n;
    put(e, B_OP);
    patch_branch(&e->w[to_fail], (int64_t)e->n - to_fail);
    put(e, 0x92800000u | HV_SCR0);
    put(e, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_EXCL_ADDR));
    patch_branch(&e->w[to_lost], (int64_t)e->n - to_lost);
    put_const_to(e, rs, 1);
    patch_branch(&e->w[to_done], (int64_t)e->n - to_done);
}

/* Flag-free check that addr lies inside the EL0 window (dst == 0 iff in range).
   win_bits == 8:   8 GB  [4 GB, 12 GB): (addr >> 32) in {1, 2} iff ((addr >> 32) - 1) >> 1 == 0.
   win_bits == 16: 16 GB  [4 GB, 20 GB): (addr >> 32) in {1..4} iff ((addr >> 32) - 1) >> 2 == 0.
   win_bits == 12: 12 GB  [0, 12 GB):    (addr >> 32) in {0..2} iff ((addr >> 32) + 1) >> 2 == 0.
   win_bits 30..40: 2^win_bits [0, 2^win_bits). */
static inline int va_in_win_safe(uint64_t va, int win_bits) {
    uint64_t guard = 65536ull; /* symmetric lower+upper WGUARD (2 * 32 KB) */
    if (win_bits == 2) return va >= (1ull << 32) && va < (3ull << 31) - guard;
    if (win_bits == 4) return va >= (1ull << 32) && va < (2ull << 32) - guard;
    if (win_bits == 8) return va >= (1ull << 32) && va < (3ull << 32) - guard;
    if (win_bits == 16) return va >= (1ull << 32) && va < (5ull << 32) - guard;
    if (win_bits == 12) return va >= 16384ull && va < (3ull << 32) - guard;
    if (win_bits >= 30 && win_bits <= 40) return va >= 16384ull && va < (1ull << win_bits) - guard;
    return 0;
}

static inline int va_in_swin_safe(uint64_t va) {
    return va >= 0x180000000ull && va < 0x380000000ull - 32768ull;
}

static void put_win_check(Emit *e, int dst, int addr, int win_bits) {
    if (win_bits == 2) {
        put(e, UBFM_X(dst, addr, 31, 63));
        put(e, 0xd1000800u | (uint32_t)dst << 5 | (uint32_t)dst); /* sub dst, dst, #2 */
    } else if (win_bits == 4) {
        put(e, UBFM_X(dst, addr, 32, 63));
        put(e, 0xd1000400u | (uint32_t)dst << 5 | (uint32_t)dst); /* sub dst, dst, #1 */
    } else if (win_bits == 8 || win_bits == 16) {
        put(e, UBFM_X(dst, addr, 32, 63));
        put(e, 0xd1000400u | (uint32_t)dst << 5 | (uint32_t)dst); /* sub dst, dst, #1 */
        put(e, UBFM_X(dst, dst, win_bits == 8 ? 1u : 2u, 63));
    } else if (win_bits == 12) {
        put(e, UBFM_X(dst, addr, 32, 63));
        put(e, 0x91000400u | (uint32_t)dst << 5 | (uint32_t)dst); /* add dst, dst, #1 */
        put(e, UBFM_X(dst, dst, 2, 63));
    } else {
        put(e, UBFM_X(dst, addr, (uint32_t)win_bits, 63));
    }
}

/* Flag-free check that addr lies in [6 GB, 14 GB) AND its 32 MB chunk bit is set in cpu->swin_mask[4]
   (pure-RO confirmed shared-dyld chunk, avoiding SIGBUS fallbacks on __DATA_DIRTY or diverged processes).
   Uses x15 and x13 as scratch; outputs two branch sites (miss1, miss2) to patch to swin_miss. */
static void put_swin_mask_check(Emit *e, int addr, uint32_t *miss1, uint32_t *miss2) {
    put(e, UBFM_X(HV_SCR2, addr, 25, 63));                           /* x15 = addr >> 25 */
    put(e, 0xd1030000u | (HV_SCR2 << 5) | HV_SCR2);                  /* sub x15, x15, #192 (6 GB >> 25) */
    put(e, UBFM_X(HV_SCR1, HV_SCR2, 8, 63));                         /* x13 = ch >> 8 (0 iff ch < 256) */
    *miss1 = e->n;
    put(e, CBNZ_X(HV_SCR1));
    put(e, UBFM_X(HV_SCR1, HV_SCR2, 6, 63));                         /* x13 = ch >> 6 (word 0..3) */
    put(e, ADD_LSL(HV_SCR1, HV_HOST_CPU, HV_SCR1, 3));               /* x13 = x14 + word * 8 */
    put(e, LDR_X(HV_SCR1, HV_SCR1, HV_CPU_SWIN_MASK));               /* x13 = cpu->swin_mask[word] */
    put(e, 0x9ac02400u | (HV_SCR2 << 16) | (HV_SCR1 << 5) | HV_SCR1);/* lsrv x13, x13, x15 (shifts by ch & 63) */
    *miss2 = e->n;
    put(e, TBZ_X(HV_SCR1, 0));                                       /* bit 0 == 0 -> miss2 (saves UBFM + 1 cycle) */
}

static void translate_mem(Emit *e, uint32_t insn, uint64_t pc) {
    HvMemOp op;
    if (get_memop(e, e->cur_i, insn, &op) != 0) {
        rc_flush_all(e);
        put_helper(e, pc, insn, HV_OP_UNDEF);
        return;
    }
    static int c_excl = -1; /* HV_C_EXCL: keep every exclusive on the C path (debugging) */
    if (c_excl < 0) c_excl = getenv("HV_C_EXCL") != NULL;
    if (op.kind == HV_MEM_EXCL && op.bytes == 1u << op.size && !e->slow_mem && !c_excl) {
        rc_flush_all(e);
        e->in_excl++;
        translate_excl(e, insn, pc);
        e->in_excl--;
        return;
    }
    /* CASP on the host address: pairs must be even and consecutive. When at most one pair touches a
       stolen register (x12/x13, x14/x15, x18/x19) and free scratch x12/x13/x15 are available,
       host address lives in x15 and x12/x13 serve as the aligned stand-in pair with zero spills. */
    int casp = op.kind == HV_MEM_CASP;
    int casp_rs_st = casp && (is_stolen(op.rs) || is_stolen(op.rs + 1));
    int casp_rt_st = casp && (is_stolen(op.rt) || is_stolen((op.rt + 1) & 31));
    int casp_st = casp_rs_st || casp_rt_st;
    if (casp_st && (hv_knob[HV_K_TEST3] || (casp_rs_st && casp_rt_st && op.rs != op.rt))) casp = -1;
    if (e->slow_mem || op.kind == HV_MEM_EXCL || casp < 0) {
        rc_flush_all(e);
        put_helper(e, pc, insn, HV_OP_MEM);
        return;
    }
    if (casp) op.align = 1; /* a misaligned one goes to the helper, which raises the alignment fault */
    int literal = op.mode == HV_ADDR_LITERAL;
    int vec_kind = op.kind == HV_MEM_VEC_MULTI || op.kind == HV_MEM_VEC_SINGLE;
    int pair = op.kind == HV_MEM_PAIR;
    int rmw = op.kind == HV_MEM_CAS || op.kind == HV_MEM_ATOMIC || casp;
    int rm_used = op.mode == HV_ADDR_REG || (vec_kind && op.mode == HV_ADDR_POST && op.rm != 31);

    /* Grouped (see Group): pin host_base = base_at_first + grp->lo + addend in x15 across the stretch,
       so each subsequent access compiles to a single [x15, #gimm] instruction with no gaddend reload or ADD. */
    int role = 0;
    Group *grp = NULL;
    if (!e->nogroup && e->cur_i < HV_MAX_BLOCK_INSNS && e->gid[e->cur_i] >= 0 && e->grp[e->gid[e->cur_i]].live) {
        role = e->grole[e->cur_i];
        grp = &e->grp[e->gid[e->cur_i]];
    }
    int g_el = op.unpriv || !(e->flags & HV_BLOCK_EL1) ? 0 : (e->flags & HV_BLOCK_PAN) ? 2 : 1;
    if (role && !hv_knob[HV_K_TEST3]) {
        int gid = (int)(grp - e->grp);
        int pinned = 1;
        int host = HV_SCR2;
        int use_pin2 = 0;
        int rt_stolen = !op.vec && is_stolen(op.rt);
        int rt2_stolen = pair && !op.vec && is_stolen(op.rt2);
        int both_stolen = rt_stolen && rt2_stolen && op.rt2 != op.rt;
        if (role == 1) {
            int had_win = e->pin_win;
            rc_flush_all(e);
            uint32_t grp_retry = e->n;
            int64_t lo = grp->lo, len = grp->hi - grp->lo;
            int ch = HV_SCR0;
            if (op.rn == 31) {
                if (lo) put_add_imm(e, HV_SCR0, 31, lo);
                else put(e, ADD_SP_TO(HV_SCR0));
            } else if (is_stolen(op.rn)) {
                put(e, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(op.rn)));
                if (lo) put_add_imm(e, HV_SCR0, HV_SCR0, lo);
            } else if (lo) {
                put_add_imm(e, HV_SCR0, op.rn, lo);
            } else {
                ch = op.rn;
            }
            int win_bits = hv_window_enabled();
            int kwin_shift = hv_kwindow_shift();
            int block_el1 = (e->flags & HV_BLOCK_EL1) != 0;
            /* EL1 kernel stacks live in virtual/vmalloc space, never linear physmap kwin: route them straight
               to SW-TLB instead of guaranteed kwin misses (when group meets non-windowed span/align rules). */
            int el1_sp_like = op.rn == 31 || op.rn == 29 || (op.rn < 31 && ((e->sp_derived_mask >> op.rn) & 1u));
            int kwin_el1_ok = block_el1 && g_el >= 1 && kwin_shift &&
                              !(el1_sp_like && !grp->has_align && len <= GROUP_SPAN);
            if (kwin_el1_ok && op.rn < 31 && e->val_kind[op.rn] == 1) {
                uint64_t kw_tag = hv_kwindow_latched_tag(e->m);
                if (kw_tag != ~0ull && ((e->val_addr[op.rn] + (uint64_t)lo) >> kwin_shift) != kw_tag)
                    kwin_el1_ok = 0;
            }
            int gwin_skip_store = (e->m && e->m->aot && grp->store && (!grp->need_slot || grp->has_slot) &&
                                   !grp->has_align && len <= GROUP_SPAN &&
                                   op.rn != 31 && op.rn != 29 &&
                                   !(op.rn < 31 && ((e->sp_derived_mask >> op.rn) & 1u)));
            int gwin = (!e->in_cold && !e->flat)
                     ? (!block_el1 && g_el == 0 && !gwin_skip_store && hv_window_has_primary(win_bits) ? 1 : kwin_el1_ok ? 2 : 0)
                     : 0;
            grp->win = (uint8_t)gwin;
            if (gwin) {
                /* Windowed group: ch inside window guarantees ch + [0..WIN_GROUP_SPAN) stays inside window + 32 KB guard. */
                int gwin_const_in = 0;
                if (gwin == 1 && !hv_knob[HV_K_TEST3] && op.rn < 31 && e->val_kind[op.rn] == 1) {
                    uint64_t gcva = e->val_addr[op.rn] + (uint64_t)lo;
                    if (va_in_win_safe(gcva, win_bits)) {
                        gwin_const_in = 1;
                        if (gcva < e->win_cva_min) e->win_cva_min = gcva;
                        if (gcva > e->win_cva_max) e->win_cva_max = gcva;
                    }
                }
                uint32_t go = ~0u;
                int kwin_paired = 0;
                int w2s_g = (gwin == 1) ? hv_window_win2_shift() : 0;
                int gwin2_hot = (gwin == 1 && w2s_g && (!grp->need_slot || grp->has_slot) &&
                                 (e->block_va >= (1ull << 36) || (hv_knob[HV_K_WIN2FIRST] && win_bits == 2)) &&
                                 !((e->sp_derived_mask >> op.rn) & 1u) && !gwin_const_in && ch != (int)HV_SCR1);
                if (gwin2_hot) grp->win = 3;
                int gwant_pin = gwin2_hot ? 2 : 1;
                int g_had = (had_win == gwant_pin);
                if (!gwin_const_in) {
                    if (gwin2_hot) {
                        if (g_had) {
                            put(e, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_WIN2_TAG));
                        } else {
                            put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2_TAG));
                            kwin_paired = 1;
                        }
                        put(e, EOR_LSR(HV_SCR2, HV_SCR2, ch, w2s_g));
                    } else if (gwin == 2) {
                        if (!g_had && ch != (int)HV_SCR1) {
                            put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_KWIN_TAG));
                            kwin_paired = 1;
                        } else {
                            put(e, LDR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_KWIN_TAG));
                        }
                        put(e, EOR_LSR(HV_SCR2, HV_SCR2, ch, kwin_shift));
                    } else {
                        put_win_check(e, HV_SCR2, ch, win_bits);
                    }
                    put(e, CBNZ_X(HV_SCR2));
                    go = e->nool;
                    put_ool(e, (Ool){.kind = OOL_GROUP, .pc = (uint64_t)gid, .nrestore = 3, .restore = {HV_SCR0, HV_SCR1, HV_SCR2},
                                     .addr = (uint8_t)ch});
                }
                if (!g_had && !kwin_paired) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, gwin == 2 ? HV_CPU_KWIN_BASE : gwin2_hot ? HV_CPU_WIN2_BASE : HV_CPU_WIN_BASE));
                if (grp->has_slot) put(e, STR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_GADDEND + 8 * grp->slot));
                put(e, ADD_LSL(HV_SCR2, ch, HV_SCR1, 0)); /* x15 = win_base/kwin_base/win2_base + base_at_first + grp->lo */
                if (go != ~0u) e->ool[go].join = e->n;
                /* OOL_GROUP restores x13 = win_base/kwin_base/win2_base when win_live_after[grp->first] is set;
                   keep e->pin_win in lockstep so a following access never observes a mismatched base in x13. */
                e->pin_win = (go == ~0u || (grp->first < HV_MAX_BLOCK_INSNS && e->win_live_after[grp->first])) ? gwant_pin : 0;
            } else {
                int use_sptlb = hv_knob[HV_K_SPTLB] && (op.rn == 31 || op.rn == 29) && !e->in_cold && !e->flat;
                uint32_t tbz_at = 0;
                if (use_sptlb) {
                    uint32_t sp_off = HV_CPU_SP_TLB + (uint32_t)g_el * 16u;
                    put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, sp_off)); /* single-copy atomic 16-B LDP (tag, addend) */
                    tbz_at = e->n;
                    put(e, TBZ_X(HV_SCR2, 0));              /* empty {0,0}, RO, or code-protected -> ool */
                } else {
                    int32_t gtlb = put_tlb_slot(e, HV_SCR1, HV_SCR2, ch, g_el);
                    put(e, LDP_X_S(HV_SCR2, HV_SCR1, HV_SCR1, gtlb)); /* x15 = tag, x13 = addend */
                    if (grp->store) {
                        tbz_at = e->n;
                        put(e, TBZ_X(HV_SCR2, 0));
                    }
                }
                put(e, SUB_X(HV_SCR2, ch, HV_SCR2));
                if (len > HV_TLB_ADJ + 1) put_add_imm(e, HV_SCR2, HV_SCR2, len - 1 - HV_TLB_ADJ);
                put(e, UBFM_X(HV_SCR2, HV_SCR2, HV_TLB_PAGE_BITS, 63));
                put(e, CBNZ_X(HV_SCR2));
                put_ool(e, (Ool){.kind = OOL_GROUP, .pc = (uint64_t)gid, .nrestore = 3, .restore = {HV_SCR0, HV_SCR1, HV_SCR2},
                                 .at2 = tbz_at, .has_at2 = (uint8_t)(grp->store != 0 || use_sptlb),
                                 .addr = (uint8_t)ch, .retry = grp_retry,
                                 .flags = (uint32_t)(grp->store ? 1 : 0) | (uint32_t)g_el << 1 | (use_sptlb ? (1u << 11) : 0u)});
                if (grp->has_slot) put(e, STR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_GADDEND + 8 * grp->slot));
                put(e, ADD_LSL(HV_SCR2, ch, HV_SCR1, 0)); /* x15 = host address of base_at_first + grp->lo */
            }
        } else if (e->pin_grp == gid) {
            host = HV_SCR2;
        } else if (e->pin_grp2 == gid && !both_stolen) {
            host = HV_SCR1;
            use_pin2 = 1;
        } else {
            /* Reload win_base or gaddend and pin hb in x13 (keeping e->pin_grp live in x15) when possible, else x15. */
            if (grp->win && !grp->has_slot) grp->win_reloaded = 1;
            if (!grp->win && !e->pin_win && e->pin_grp >= 0 && !both_stolen) {
                host = HV_SCR1;
                use_pin2 = 1;
            }
            int reuse_win = grp->win && !grp->has_slot && e->pin_win == (grp->win == 3 ? 2 : 1);
            uint32_t addend_off = (grp->win && !grp->has_slot)
                ? (grp->win == 2 ? HV_CPU_KWIN_BASE : grp->win == 3 ? HV_CPU_WIN2_BASE : HV_CPU_WIN_BASE)
                : HV_CPU_GADDEND + 8 * grp->slot;
            uint8_t dst_bit = use_pin2 ? 2u : 4u;
            int dst_slot = use_pin2 ? 1 : 2;
            if (is_stolen(op.rn)) {
                int rs = use_rc(e) ? rc_find(e, op.rn) : -1;
                int base_reg = HV_SCR0;
                if (rs >= 0 && rs != dst_slot) {
                    rc_clobber_host(e, dst_bit);
                    base_reg = rc_host[rs];
                } else {
                    rc_clobber_host(e, (uint8_t)(1u | dst_bit));
                    put(e, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(op.rn)));
                }
                if (reuse_win) {
                    put(e, ADD_LSL(host, base_reg, HV_SCR1, 0));
                } else {
                    put(e, LDR_X(host, HV_HOST_CPU, addend_off));
                    put(e, ADD_LSL(host, base_reg, host, 0));
                }
            } else {
                rc_clobber_host(e, dst_bit);
                if (reuse_win) {
                    put(e, op.rn == 31 ? ADD_EXT(host, 31, HV_SCR1, 3, 0) : ADD_LSL(host, op.rn, HV_SCR1, 0));
                } else {
                    put(e, LDR_X(host, HV_HOST_CPU, addend_off));
                    put(e, op.rn == 31 ? ADD_EXT(host, 31, host, 3, 0) : ADD_LSL(host, op.rn, host, 0));
                }
            }
            int64_t cur_delta = (int64_t)e->goff[e->cur_i] - (op.mode == HV_ADDR_POST ? 0 : op.imm);
            int64_t shift = (int64_t)grp->lo - cur_delta;
            if (shift) put_add_imm(e, host, host, shift);
        }
        int64_t gimm = (int64_t)e->goff[e->cur_i] - grp->lo;
        int64_t scale = 1ll << op.size;
        int ordered = op.kind == HV_MEM_ORDERED;
        int fits = ordered ? (op.mode == HV_ADDR_BASE ? (gimm == 0) : (gimm >= -256 && gimm < 256))
                 : pair ? (gimm % scale == 0 && gimm / scale >= -64 && gimm / scale < 64)
                        : ((gimm >= 0 && gimm % scale == 0 && gimm / scale < 4096) || (gimm >= -256 && gimm < 256));
        if (!fits) {
            if (both_stolen) {
                rc_clobber_host(e, 7u);
                put_add_imm(e, HV_SCR2, HV_SCR2, gimm);
                pinned = 0;
            } else if (use_pin2 && (rt_stolen || rt2_stolen)) {
                rc_clobber_host(e, 2u);
                put_add_imm(e, HV_SCR1, HV_SCR1, gimm);
                pinned = 0;
            } else {
                rc_clobber_host(e, 1u);
                put_add_imm(e, HV_SCR0, host, gimm);
                host = HV_SCR0;
            }
            gimm = 0;
        }
        int rt = op.rt, rt2 = op.rt2;
        int rt_slot = -1, rt2_slot = -1, rt_existed = 0, rt2_existed = 0;
        uint8_t avoid = (uint8_t)((((!use_pin2 && pinned) || host == (int)HV_SCR2 || e->pin_grp >= 0) ? 4u : 0u) |
                                  (((use_pin2 && pinned) || host == (int)HV_SCR1) ? 2u : 0u) |
                                  (host == (int)HV_SCR0 ? 1u : 0u));
        if (use_rc(e) && !(both_stolen && !pinned)) {
            if (rt_stolen) {
                int o2 = (rt2_stolen && op.rt2 != op.rt) ? rc_find(e, op.rt2) : -1;
                uint8_t lock_other = (o2 >= 0 && o2 < 2) ? (uint8_t)(1u << o2) : 0u;
                rt_slot = rc_alloc(e, op.rt, (uint8_t)(avoid | lock_other), &rt_existed);
                if (rt_slot >= 0) rt = rc_host[rt_slot];
            }
            if (rt2_stolen) {
                if (op.rt2 == op.rt) {
                    rt2_slot = rt_slot;
                    rt2_existed = rt_existed;
                    rt2 = rt;
                } else {
                    uint8_t lock_rt = rt_slot >= 0 ? (uint8_t)(1u << rt_slot) : 0u;
                    rt2_slot = rc_alloc(e, op.rt2, (uint8_t)(avoid | lock_rt), &rt2_existed);
                    if (rt2_slot >= 0) rt2 = rc_host[rt2_slot];
                }
            }
        } else {
            if (rt_stolen) {
                rt = host == (int)HV_SCR0 ? (int)HV_SCR1 : (int)HV_SCR0;
                rc_clobber_host(e, rc_host_bit(rt));
            }
            if (rt2_stolen) {
                rt2 = (op.rt2 == op.rt) ? rt : (rt == (int)HV_SCR0 ? (int)HV_SCR1 : (int)HV_SCR0);
                rc_clobber_host(e, rc_host_bit(rt2));
            }
        }
        if (!op.load) {
            if (rt_stolen && !rt_existed) put(e, LDR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
            if (rt2_stolen && rt2 != rt && !rt2_existed) put(e, LDR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
        }
        uint32_t out;
        if (ordered) {
            if (op.mode == HV_ADDR_BASE)
                out = (insn & ~(0x1fu << 5) & ~0x1fu) | (uint32_t)host << 5 | (uint32_t)rt;
            else
                out = (insn & ~(0x1ffu << 12) & ~(0x1fu << 5) & ~0x1fu) |
                      (((uint32_t)gimm & 0x1ffu) << 12) | (uint32_t)host << 5 | (uint32_t)rt;
        } else if (pair) {
            uint32_t opc = op.vec ? op.size - 2u : (op.sign ? 1u : op.size == 3 ? 2u : 0u);
            out = opc << 30 | 0x29000000u | (uint32_t)op.vec << 26 | (uint32_t)op.load << 22 |
                  ((uint32_t)(gimm >> op.size) & 0x7f) << 15 | rt2 << 10 | (uint32_t)host << 5 | rt;
        } else {
            uint32_t size, opc;
            if (op.vec) {
                size = op.size == 4 ? 0 : op.size;
                opc = (op.size == 4 ? 2u : 0u) | op.load;
            } else {
                size = op.size;
                opc = op.store ? 0 : op.sign == 64 ? 2 : op.sign == 32 ? 3 : 1;
            }
            if (gimm >= 0 && gimm % scale == 0 && (gimm >> op.size) < 4096)
                out = size << 30 | 0x39000000u | (uint32_t)op.vec << 26 | opc << 22 | (uint32_t)(gimm >> op.size) << 10 | (uint32_t)host << 5 | rt;
            else
                out = size << 30 | 0x38000000u | (uint32_t)op.vec << 26 | opc << 22 | ((uint32_t)gimm & 0x1ff) << 12 | (uint32_t)host << 5 | rt;
        }
        uint8_t pre_dirty = e->rc_dirty;
        put(e, out);
        uint32_t win_adr = 0, wft_i = ~0u;
        int wft_hot = grp->win && e->m && e->m->wft_enabled && !e->flat;
        if (wft_hot) {
            if (e->nwft < MAX_RELS) {
                wft_i = e->nwft++;
                e->wft[wft_i].hot_at = (uint16_t)(e->n - 1);
            } else {
                e->overflow = 1;
            }
        } else if (grp->win) { /* adr xzr, cold_acc: fault handler maps cold RAM or jumps to helper fallback */
            win_adr = e->n;
            put(e, 0x1000001fu);
        }
        if (op.load) {
            if (rt_slot >= 0) e->rc_dirty |= (uint8_t)(1u << rt_slot);
            else if (rt_stolen) put(e, STR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
            if (rt2_slot >= 0) e->rc_dirty |= (uint8_t)(1u << rt2_slot);
            else if (rt2_stolen) put(e, STR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
        }
        if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) put_add_imm(e, op.rn, op.rn, op.imm);
        if (grp->win) {
            uint32_t win_join_hot = e->n;
            cold_on(e);
            uint32_t cold_acc = e->n;
            if (wft_hot) {
                if (wft_i != ~0u) e->wft[wft_i].cold_at = (uint16_t)cold_acc;
            } else {
                plink(e, win_adr, 0, cold_acc, 1);
            }
            int keep_x15 = pinned && e->cur_i < grp->last;
            if (keep_x15) put(e, STR_X(15, HV_HOST_CPU, HV_CPU_SPILL(0)));
            for (int k = 0; k < 2; k++)
                if (e->rc_guest[k] >= 0 && (pre_dirty & (1u << k)))
                    put(e, STR_X(rc_host[k], HV_HOST_CPU, slot_of(e->rc_guest[k])));
            put_helper(e, pc, insn, HV_OP_MEM);
            for (int k = 0; k < 2; k++)
                if (e->rc_guest[k] >= 0)
                    put(e, LDR_X(rc_host[k], HV_HOST_CPU, slot_of(e->rc_guest[k])));
            if (keep_x15) put(e, LDR_X(15, HV_HOST_CPU, HV_CPU_SPILL(0)));
            if (e->pin_win) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, e->pin_win == 2 ? HV_CPU_WIN2_BASE : (grp->win == 2 ? HV_CPU_KWIN_BASE : HV_CPU_WIN_BASE)));
            put(e, B_OP);
            plink(e, e->n - 1, 1, win_join_hot, 0);
            cold_off(e);
        }
        if (use_pin2) e->pin_grp2 = pinned ? gid : -1;
        else e->pin_grp = pinned ? gid : -1;
        return;
    }

    int had_win = e->pin_win;
    rc_flush_all(e);
    uint32_t used = 0;
    if (!literal) used |= 1u << op.rn;
    if (!op.vec) used |= 1u << op.rt | (pair ? 1u << op.rt2 : 0);
    if (rm_used) used |= 1u << op.rm;
    if (rmw) used |= 1u << op.rs;
    if (casp) used |= 1u << (op.rs + 1) | 1u << op.rt | 1u << ((op.rt + 1) & 31);
    /* Guest x12, x13 and x15 live in the HvCpu: their host registers are as free as ever. */
    if (!hv_knob[HV_K_TEST3]) used &= ~(1u << HV_SCR0 | 1u << HV_SCR1 | 1u << HV_SCR2);
    uint8_t s[3];
    if (casp_st) {
        s[0] = HV_SCR2, s[1] = HV_SCR0, s[2] = HV_SCR1; /* host addr in x15 leaves aligned even pair (x12, x13) free for stolen CASP pair */
    } else {
        for (int i = 0; i < 3; i++) s[i] = pick(&used);
    }
    int A = s[0], T = s[1], U = s[2];
    uint32_t retry = e->n; /* a refilled TLB miss runs the access again from here */
    spill(e, s, 3);

    if (role == 1) {
        /* Fallback when HV_K_TEST3 exercises spilled scratch paths. */
        int64_t lo = grp->lo, len = grp->hi - grp->lo;
        int ch = A; /* the register the check reads: base + lo */
        if (op.rn == 31) {
            if (lo) put_add_imm(e, A, 31, lo); /* ADD/SUB (immediate) read SP as register 31 */
            else put(e, ADD_SP_TO(A));
        } else if (is_stolen(op.rn)) {
            put(e, LDR_X(A, HV_HOST_CPU, slot_of(op.rn)));
            if (lo) put_add_imm(e, A, A, lo);
        } else if (lo) {
            put_add_imm(e, A, op.rn, lo);
        } else {
            ch = op.rn;
        }
        int32_t gtlb = put_tlb_slot(e, T, U, ch, g_el);
        put(e, LDP_X_S(U, T, T, gtlb)); /* U = tag, T = addend */
        uint32_t tbz_at = 0;
        if (grp->store) {
            tbz_at = e->n;
            put(e, TBZ_X(U, 0));
        }
        put(e, SUB_X(U, ch, U));
        if (len > HV_TLB_ADJ + 1) put_add_imm(e, U, U, len - 1 - HV_TLB_ADJ);
        put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
        put(e, CBNZ_X(U));
        put_ool(e, (Ool){.kind = OOL_GROUP, .pc = (uint64_t)(grp - e->grp), .nrestore = 3, .restore = {A, T, U},
                         .at2 = tbz_at, .has_at2 = (uint8_t)(grp->store != 0)});
        put(e, STR_X(T, HV_HOST_CPU, HV_CPU_GADDEND + 8 * grp->slot));
        put(e, ADD_LSL(A, ch, T, 0)); /* host address of base + lo */
    } else if (role == 2) {
        put(e, LDR_X(U, HV_HOST_CPU, HV_CPU_GADDEND + 8 * grp->slot));
        if (is_stolen(op.rn)) {
            put(e, LDR_X(A, HV_HOST_CPU, slot_of(op.rn)));
            put(e, ADD_LSL(A, A, U, 0));
        } else {
            put(e, op.rn == 31 ? ADD_EXT(A, 31, U, 3, 0) : ADD_LSL(A, op.rn, U, 0)); /* host address of the base */
        }
    }
    /* Grouped: A + gimm is the host address (the access encodes gimm when it can). */
    int64_t gimm = role ? (op.mode == HV_ADDR_POST ? 0 : op.imm) - (role == 1 ? grp->lo : 0) : 0;

    /* Effective address into A, or used where it is: a guest base register with nothing added. */
    int sp_base = !literal && op.rn == 31; /* the guest SP, which is the host SP while blocks run */
    int base_stolen = !literal && (sp_base || is_stolen(op.rn));
    int direct = !literal && !base_stolen &&
                 (op.mode == HV_ADDR_BASE || op.mode == HV_ADDR_POST ||
                  ((op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE) && op.imm == 0));
    int addr = direct ? op.rn : A;
    int base = op.rn;
    if (role) {
        /* the address is in A already */
    } else if (literal) {
        put_va_lit(e, A, pc + op.imm);
    } else if (sp_base && (op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE) && op.imm != 0) {
        /* ADD/SUB (immediate) read SP directly as Rn=31: skip the redundant `add A, sp, #0`. */
        put_add_imm(e, A, 31, op.imm);
    } else if (sp_base && op.mode == HV_ADDR_REG) {
        /* ADD (extended register) also reads SP directly as Rn=31. */
        int rm = op.rm;
        if (is_stolen(rm)) {
            put(e, LDR_X(T, HV_HOST_CPU, slot_of(rm)));
            rm = T;
        }
        put(e, ADD_EXT(A, 31, rm, op.ext, op.shift));
    } else {
        if (base_stolen) {
            put(e, sp_base ? ADD_SP_TO(A) : LDR_X(A, HV_HOST_CPU, slot_of(op.rn)));
            base = A;
        }
        switch (op.mode) {
        case HV_ADDR_OFFSET:
        case HV_ADDR_PRE:
            if (!direct) put_add_imm(e, A, base, op.imm);
            break;
        case HV_ADDR_REG: {
            int rm = op.rm;
            if (is_stolen(rm)) {
                put(e, LDR_X(T, HV_HOST_CPU, slot_of(rm)));
                rm = T;
            }
            put(e, ADD_EXT(A, base, rm, op.ext, op.shift));
            break;
        }
        default:
            if (!direct && base != A) put(e, MOV_X(A, base));
            break;
        }
    }

    /* TLB: index from the first byte; the tag check (see HvTlbEntry) also
       makes an access that runs into the next page miss. Uses no flags. */
    int el_idx = g_el;
    uint32_t slow = ~0u;
    /* HV_EL0_WINDOW (window.c): user memory is mapped at win_base + VA, so the access runs on that address
       when the VA is below 2^bits. A page not mapped there faults; the handler maps it if the TLB entry
       allows the access, or else sends the context to Lfull (in the cold section), the usual TLB path,
       through the ADR XZR marker that follows the access. */
    int win_bits = hv_window_enabled();
    int kwin_shift = hv_kwindow_shift();
    int block_el1 = (e->flags & HV_BLOCK_EL1) != 0;
    if (hv_knob[HV_K_MEMRANGE] && !e->in_cold && !role && T != addr && U != addr) {
        /* Dynamic VA range diagnostic (2 GB buckets across [0, 512 GB) + bucket 256 for >=512 GB).
           Uses only non-flag-setting instructions on T/U; clears pin_win so T is never live across it. */
        had_win = 0;
        e->pin_win = 0;
        put(e, UBFM_X(T, addr, 31, 38));                                  /* ubfx T, addr, #31, #8 */
        put(e, UBFM_X(U, addr, 39, 55));                                  /* ubfx U, addr, #39, #17 (TBI-safe) */
        put(e, 0xb4000040u | (uint32_t)U);                                /* cbz U, +2 */
        put(e, 0xd2800000u | (256u << 5) | (uint32_t)T);                  /* movz T, #256 */
        put(e, LDR_X(U, HV_HOST_CPU, block_el1 ? HV_CPU_MEM_VA2G1 : HV_CPU_MEM_VA2G0));
        put(e, 0xb40000a0u | (uint32_t)U);                                /* cbz U, +5 (null guard) */
        put(e, ADD_LSL(U, U, T, 3));                                      /* add U, U, T, lsl #3 */
        put(e, LDR_X(T, U, 0));                                           /* ldr T, [U] */
        put(e, 0x91000400u | ((uint32_t)T << 5) | (uint32_t)T);           /* add T, T, #1 */
        put(e, STR_X(T, U, 0));                                           /* str T, [U] */
    }
    uint8_t sp_tmp[4];
    int vec_win = vec_kind && !base_stolen && !(op.mode == HV_ADDR_POST && op.rm != 31);
    int win_kind = op.kind == HV_MEM_SINGLE || op.kind == HV_MEM_PAIR || op.kind == HV_MEM_LDRA ||
                   op.kind == HV_MEM_LITERAL || op.kind == HV_MEM_ORDERED ||
                   op.kind == HV_MEM_CAS || op.kind == HV_MEM_ATOMIC || vec_win;
    int win_elig = !role && !e->in_cold && !e->flat && win_kind &&
                   !(op.kind == HV_MEM_PAIR && op.load && !op.vec && (op.rt == op.rn || op.rt2 == op.rn)) &&
                   !casp && !e->slow_mem && !need_spill(s, 3, sp_tmp);
    int sp_like = sp_base || (!literal && op.rn < 31 && ((e->sp_derived_mask >> op.rn) & 1u));
    int el1_sp_like = sp_like || (!literal && op.rn == 29);
    int kwin_el1_ok = block_el1 && g_el >= 1 && kwin_shift && !el1_sp_like;
    if (kwin_el1_ok && !hv_knob[HV_K_TEST3]) {
        uint64_t kw_tag = hv_kwindow_latched_tag(e->m);
        if (kw_tag != ~0ull) {
            if (literal) {
                if (((pc + (uint64_t)op.imm) >> kwin_shift) != kw_tag) kwin_el1_ok = 0;
            } else if (op.rn < 31 && e->val_kind[op.rn] == 1 &&
                       (op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST)) {
                uint64_t kcva = e->val_addr[op.rn] + (uint64_t)(op.mode == HV_ADDR_POST ? 0 : op.imm);
                if ((kcva >> kwin_shift) != kw_tag) kwin_el1_ok = 0;
            }
        }
    }
    int swin_only = (win_bits == 1 || win_bits == 3);
    int win1_skip_store = (e->m && e->m->aot && op.store && !sp_like && (literal || op.rn != 29));
    int el0_win_ok = !block_el1 && g_el == 0 && !win1_skip_store &&
                     (hv_window_has_primary(win_bits) || (swin_only && !op.store && !rmw && !sp_like && addr != (int)HV_SCR1 && addr != (int)HV_SCR2));
    int win = !win_elig ? 0 : el0_win_ok ? 1 : kwin_el1_ok ? 2 : 0;
    /* Wave 80B: if compile-time const VA is known for an EL0 access and falls outside win1, swin, and win2,
       skip window codegen completely so it routes straight to direct const-VA SW-TLB (0 guaranteed-miss branch, 0 cold bloat). */
    int win_const_in = 0, swin_hot = 0;
    uint64_t wcva = 0;
    int w2s_hot = (win == 1) ? hv_window_win2_shift() : 0;
    if (win == 1 && !hv_knob[HV_K_TEST3]) {
        int has_wcva = 0;
        if (literal) {
            wcva = pc + (uint64_t)op.imm;
            has_wcva = 1;
        } else if (op.rn < 31 && e->val_kind[op.rn] == 1 &&
                   (op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST)) {
            wcva = e->val_addr[op.rn] + (uint64_t)(op.mode == HV_ADDR_POST ? 0 : op.imm);
            has_wcva = 1;
        }
        if (has_wcva) {
            if (hv_window_has_primary(win_bits)) win_const_in = va_in_win_safe(wcva, win_bits);
            if (!win_const_in && hv_window_has_swin(win_bits) && !op.store && !rmw && va_in_swin_safe(wcva)) {
                if (win_bits != 3 || hv_swin_chunk_confirmed(e->m, wcva)) {
                    swin_hot = 1;
                    if (win_bits == 3) e->tpl_ok = 0; /* swin_hot depends on VA in [6,14 GB) */
                }
            }
            if (!win_const_in && !swin_hot && (!w2s_hot || wcva < (1ull << 36)))
                win = 0;
        }
    }
    if (win == 1 && win_bits == 3 && !swin_hot) {
        /* HV_EL0_WINDOW=3: const-VA confirmed-RO swin loads only (also holds when HV_K_TEST3 is set);
           keep all dynamic heap/stack loads on inline SW-TLB / sp_tlb with zero swin range-check or cold OOL detour. */
        win = 0;
    }
    /* A pair/ordered/atomic's host address goes in its own register: Lfull needs the guest one again. When that is A,
       prefer U (free after put_win_check) for non-RMW pairs/ordered so T (x13 = win_base/win2_base) stays pinned. */
    int host = A;
    if (win && (op.kind == HV_MEM_PAIR || op.kind == HV_MEM_ORDERED || op.kind == HV_MEM_CAS || op.kind == HV_MEM_ATOMIC) && addr == A) {
        if ((!op.vec && is_stolen(op.rt)) || (rmw && is_stolen(op.rs))) win = 0;
        else if (!(pair && !op.vec && is_stolen(op.rt2))) host = U;
        else host = T;
    }
    int reg_offset = op.kind == HV_MEM_SINGLE || op.kind == HV_MEM_LITERAL || op.kind == HV_MEM_LDRA;
    uint32_t win_cbnz = ~0u, win_cbnz2 = ~0u, win_access = 0, win_adr = 0, win_wft_i = ~0u;
    int win_wft_hot = win && e->m && e->m->wft_enabled && !e->flat;
    int rm_uses_T = op.mode == HV_ADDR_REG && is_stolen(op.rm);
    int win_cold_ok = win && (!rmw || (!is_stolen(op.rt) && !is_stolen(op.rs))) && T == (int)HV_SCR1 && host != (int)HV_SCR1 &&
                      !(!reg_offset && !op.vec && is_stolen(op.rt)) &&
                      !((op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) && base_stolen && !sp_base);
    int swin_dyn_hot = (win == 1 && win_bits == 1 && !swin_hot);
    int win2_hot = (win == 1 && w2s_hot &&
                    (e->block_va >= (1ull << 36) || (hv_knob[HV_K_WIN2FIRST] && win_bits == 2)) &&
                    !literal && !sp_like && !win_const_in && !swin_hot && !swin_dyn_hot &&
                    T == (int)HV_SCR1 && T != addr && T != U && (reg_offset || host != addr) && win_cold_ok);
    uint32_t wbase_off = (win == 2) ? HV_CPU_KWIN_BASE : win2_hot ? HV_CPU_WIN2_BASE : (swin_only ? HV_CPU_SWIN_BASE : HV_CPU_WIN_BASE);
    int want_pin = win2_hot ? 2 : 1;
    int win_reused = win && had_win == want_pin && T == (int)HV_SCR1 && !rm_uses_T && !swin_dyn_hot && !(swin_hot && !swin_only);
    int win_keep = win_cold_ok && !rm_uses_T && !(swin_hot && !swin_only);
    int win_proved = 0;
    if (win) {
        /* Intra-block window bounds proof (Wave 78B + Wave 85B): if base op.rn already passed a matching
           win1 (kind=1) or win2a (kind=2) check in this block and this access stays within +-16000 B of
           the proven VA (guarded on both sides by symmetric 32 KB WGUARD), skip the tag/range check. */
        uint8_t want_proof_kind = (uint8_t)(win2_hot ? 2 : 1);
        if (!win_const_in && !swin_hot && !swin_dyn_hot && !literal && !e->in_cold && !hv_knob[HV_K_TEST3] &&
            (op.mode == HV_ADDR_BASE || op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) &&
            ((e->win_ok_mask >> op.rn) & 1u) && e->win_ok_kind[op.rn] == want_proof_kind) {
            int64_t eff_imm = (op.mode == HV_ADDR_POST ? 0 : op.imm);
            int64_t a_lo = (int64_t)e->win_ok_lo[op.rn] + eff_imm;
            int64_t a_hi = (int64_t)e->win_ok_hi[op.rn] + eff_imm + (int64_t)op.bytes - 1;
            if (a_lo >= -16000 && a_hi <= 16000) {
                win_proved = 1;
                e->win_proof_used_mask |= e->win_ok_deps[op.rn];
            }
        }
        int kwin_paired = 0;
        if (win_const_in) {
            if (wcva < e->win_cva_min) e->win_cva_min = wcva;
            if (wcva > e->win_cva_max) e->win_cva_max = wcva;
        } else if (win_proved) {
            /* Tag/range check elided: symmetric WGUARD catches out-of-window offsets via SIGBUS -> cold_full. */
        } else if (swin_hot) {
            if (wcva < e->swin_cva_min) e->swin_cva_min = wcva;
            if (wcva > e->swin_cva_max) e->swin_cva_max = wcva;
            uint32_t sch = (uint32_t)((wcva - 0x180000000ull) >> 25);
            put(e, LDR_X(U, HV_HOST_CPU, HV_CPU_SWIN_MASK + (sch >> 6) * 8u));
            put(e, UBFM_X(U, U, sch & 63u, sch & 63u));
            win_cbnz = e->n;
            put(e, CBZ_X(U)); /* chunk is RW/unconfirmed/dummy -> straight to SW-TLB with 0 SIGBUS */
        } else if (swin_dyn_hot) {
            /* HV_EL0_WINDOW=1 (swin-only): check [6, 14 GB) RO chunk mask inline; use CBZ (not TBZ) for +-1 MB reach. */
            put(e, UBFM_X(HV_SCR2, addr, 25, 63));
            put(e, 0xd1030000u | (HV_SCR2 << 5) | HV_SCR2);                  /* sub x15, x15, #192 (6 GB >> 25) */
            put(e, UBFM_X(HV_SCR1, HV_SCR2, 8, 63));                         /* x13 = ch >> 8 */
            win_cbnz = e->n;
            put(e, CBNZ_X(HV_SCR1));
            put(e, UBFM_X(HV_SCR1, HV_SCR2, 6, 63));                         /* x13 = ch >> 6 */
            put(e, ADD_LSL(HV_SCR1, HV_HOST_CPU, HV_SCR1, 3));
            put(e, LDR_X(HV_SCR1, HV_SCR1, HV_CPU_SWIN_MASK));
            put(e, 0x9ac02400u | (HV_SCR2 << 16) | (HV_SCR1 << 5) | HV_SCR1);/* lsrv x13, x13, x15 */
            put(e, 0x92400000u | (HV_SCR1 << 5) | HV_SCR1);                  /* and x13, x13, #1 */
            win_cbnz2 = e->n;
            put(e, CBZ_X(HV_SCR1));
        } else if (win2_hot) {
            if (win_reused) {
                put(e, LDR_X(U, HV_HOST_CPU, HV_CPU_WIN2_TAG));
            } else {
                put(e, LDP_X(U, T, HV_HOST_CPU, HV_CPU_WIN2_TAG));
                kwin_paired = 1;
            }
            put(e, EOR_LSR(U, U, addr, w2s_hot));
            win_cbnz = e->n;
            put(e, CBNZ_X(U)); /* not-taken branch to cold_win2b/cold_win1 */
        } else {
            if (win == 2) {
                if (!win_reused && T != addr && T != U) {
                    put(e, LDP_X(U, T, HV_HOST_CPU, HV_CPU_KWIN_TAG));
                    kwin_paired = 1;
                } else {
                    put(e, LDR_X(U, HV_HOST_CPU, HV_CPU_KWIN_TAG));
                }
                put(e, EOR_LSR(U, U, addr, kwin_shift));
            } else {
                put_win_check(e, U, addr, win_bits);
            }
            win_cbnz = e->n;
            put(e, CBNZ_X(U)); /* not-taken branch to cold Lfull */
        }
        if (!win_reused && !kwin_paired) put(e, LDR_X(T, HV_HOST_CPU, swin_hot ? HV_CPU_SWIN_BASE : wbase_off));
        win_access = e->n;
    } else if (!role) {
    int can_refill = op.bytes <= 64 && !e->slow_mem;
    int use_sptlb = hv_knob[HV_K_SPTLB] && (sp_base || (!literal && op.rn == 29)) && can_refill && !e->in_cold && !e->flat && !hv_knob[HV_K_TEST3];
    int has_cva = 0;
    uint64_t cva = 0;
    if (!use_sptlb && hv_tlb_tmajor && !e->in_cold && !e->flat && !hv_knob[HV_K_TEST3] && e->nconst_tlb < 64) {
        if (literal) {
            has_cva = 1;
            cva = pc + (uint64_t)op.imm;
        } else if (op.rn < 31 && e->val_kind[op.rn] == 1 &&
                   (op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST)) {
            has_cva = 1;
            cva = e->val_addr[op.rn] + (uint64_t)(op.mode == HV_ADDR_POST ? 0 : op.imm);
        }
    }
    uint32_t tbz_at = 0;
    if (use_sptlb) {
        uint32_t sp_off = HV_CPU_SP_TLB + (uint32_t)el_idx * 16u;
        put(e, LDP_X(U, T, HV_HOST_CPU, sp_off)); /* single-copy atomic 16-B LDP (tag, addend) */
        tbz_at = e->n;
        put(e, TBZ_X(U, 0)); /* bit 0 == 0 (empty {0,0}, RO, or code-protected) -> slow */
    } else if (has_cva) {
        /* Constant-VA direct TLB lookup (HV_MEM_LITERAL and ADRP + [ADD] + LDR/STR):
           breaks the serial data dependency from addr -> ubfx -> sub -> ldp so the
           L2-cache TLB load issues in parallel with computing addr. */
        uint32_t code = hv_tlb_code((uint32_t)(cva >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), el_idx);
        uint32_t down = (((code + 1u) * 16u) + 4095u) & ~4095u;
        uint32_t pos = down - (code + 1u) * 16u;
        uint32_t ct_at = e->n;
        put(e, 0xd1400000u | (down >> 12) << 10 | HV_HOST_CPU << 5 | (uint32_t)T); /* sub T, x28, #down */
        if (pos || e->tpl_ok)
            put(e, 0x91000000u | pos << 10 | (uint32_t)T << 5 | (uint32_t)T); /* add T, T, #pos */
        if (e->tpl_ok) {
            e->const_tlb[e->nconst_tlb].at = ct_at;
            e->const_tlb[e->nconst_tlb].cva = cva;
            e->const_tlb[e->nconst_tlb].el_idx = (uint8_t)el_idx;
            e->const_tlb[e->nconst_tlb].reg = (uint8_t)T;
            e->nconst_tlb++;
        }
        put(e, LDP_X_S(U, T, T, 0));
        if (op.store) {
            tbz_at = e->n;
            put(e, TBZ_X(U, 0));
        } else if (op.align && op.bytes > 1) {
            put(e, ORR_X_IMM1(U, U));
        }
    } else {
        int32_t tlb = put_tlb_slot(e, T, U, addr, el_idx);
        put(e, LDP_X_S(U, T, T, tlb)); /* U = tag (+0), T = addend (+8) */
        if (op.store) {
            tbz_at = e->n;
            put(e, TBZ_X(U, 0)); /* bit 0 == 0 (RO, code-protected, or empty) -> slow */
        } else if (op.align && op.bytes > 1) {
            put(e, ORR_X_IMM1(U, U)); /* normalize RO tag (page_va - 16) to page_va - 15 before alignment subtract */
        }
    }
    put(e, SUB_X(U, addr, U));
    if (op.align && op.bytes > 1) {
        /* and U, U, #~(0x3fff & ~(bytes-1)) after taking the adjustment back off:
           zero only if same page and aligned */
        uint32_t k = __builtin_ctz(op.bytes);
        put(e, 0xd1000000u | HV_TLB_ADJ << 10 | U << 5 | U); /* sub U, U, #ADJ */
        put(e, 0x92400000u | 50u << 16 | (49u + k) << 10 | U << 5 | U);
    } else {
        if (op.bytes > HV_TLB_ADJ + 1) put_add_imm(e, U, U, op.bytes - 1 - HV_TLB_ADJ);
        put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
    }
    put(e, CBNZ_X(U));
    /* No guest register (including writeback base) has been modified yet at the TLB check,
       so writeback, RMW, ordered, and vector forms can all use the light TLB refill and retry. */
    uint32_t align_bit = (op.align && op.bytes > 1) ? (1u << 10) : 0;
    /* hv_tlb_refill's flags: bit 10 align, bit 9 set (refill enabled), bit 0 write, bits 2..1 table, 8..3 bytes - 1 */
    uint32_t rflags = can_refill ? (1u << 9) | align_bit | (uint32_t)(op.store ? 1 : 0) | (uint32_t)el_idx << 1 | (op.bytes - 1) << 3 : 0;
    uint32_t recheck_max = op.store ? HV_TLB_ADJ : HV_TLB_ADJ + 1;
    int cva_safe = has_cva && ((cva & ((1ull << HV_TLB_PAGE_BITS) - 1)) < (1ull << HV_TLB_PAGE_BITS) - (HV_TLB_ADJ + 1));
    put_ool(e, (Ool){.kind = OOL_SLOW, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U},
                     .at2 = tbz_at, .has_at2 = (uint8_t)(op.store != 0 || use_sptlb),
                     /* Loads up to 16 bytes need exact recheck for RO pages (tag = page_va - 16 misses off = 0x3ff0); stores up to 15 bytes. */
                     .recheck = !use_sptlb && !cva_safe && hv_knob[HV_K_RECHECK] && !(op.align && op.bytes > 1) && op.bytes <= recheck_max, .addr = (uint8_t)addr,
                     .t = (uint8_t)T, .u = (uint8_t)U, .bytes = (uint8_t)op.bytes,
                     .retry = retry, .rflags = rflags,
                     .flags = (can_refill ? (1u << 9) | align_bit : 0) | (uint32_t)(op.store ? 1 : 0) | (uint32_t)el_idx << 1 | (op.bytes - 1) << 3,
                     .sp_tlb = (uint8_t)use_sptlb});
    slow = e->nool - 1;
    }
    /* Single loads and stores take [addr, addend] directly (T holds addend); the rest want the host address in host. */
    if (!reg_offset && !role) put(e, ADD_LSL(host, addr, T, 0));
    if (role) {
        int64_t scale = 1ll << op.size;
        int fits = op.kind == HV_MEM_ORDERED ? (gimm >= -256 && gimm < 256)
                 : pair ? (gimm % scale == 0 && gimm / scale >= -64 && gimm / scale < 64)
                        : ((gimm >= 0 && gimm % scale == 0 && gimm / scale < 4096) || (gimm >= -256 && gimm < 256));
        if (!fits) {
            put_add_imm(e, A, A, gimm);
            gimm = 0;
        }
    }

    /* Stand-ins for stolen operands: when reg_offset && !role, T holds addend so Rt uses U;
       else T and U are both free (except win && PAIR && host==T, where rt_stolen is already 0). */
    int rt = op.rt, rt2 = op.rt2, rs = op.rs;
    int rt_stolen = !op.vec && !casp && is_stolen(op.rt);
    int rt2_stolen = pair && !op.vec && is_stolen(op.rt2);
    int rs_stolen = rmw && !casp && is_stolen(op.rs);
    if (casp_st) {
        int st_pair = casp_rs_st ? op.rs : op.rt;
        if (st_pair == 12) {
            put(e, LDP_X(HV_SCR0, HV_SCR1, HV_HOST_CPU, HV_CPU_X(12)));
        } else if (st_pair == 14) {
            put(e, LDP_X(HV_SCR0, HV_SCR1, HV_HOST_CPU, HV_CPU_X(14)));
        } else { /* st_pair == 18 */
            put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_X(18)));
            put(e, MOV_X(HV_SCR1, 19));
        }
        if (casp_rs_st) rs = HV_SCR0;
        if (casp_rt_st) rt = HV_SCR0;
    } else if (reg_offset && !role) {
        if (rt_stolen) rt = U;
    } else if (rmw) {
        if (rs_stolen) rs = T;
        if (rt_stolen) rt = (op.rt == op.rs) ? T : U;
    } else {
        if (rt_stolen) rt = T;
        if (rt2_stolen) rt2 = (op.rt2 == op.rt) ? T : U;
    }
    if (rs_stolen) put(e, LDR_X(rs, HV_HOST_CPU, slot_of(op.rs)));
    /* Only RMW forms have an Rs; elsewhere bits 20..16 are immediate bits. */
    int plain_load = op.load && !rmw && !hv_knob[HV_K_TEST3]; /* it only overwrites them */
    if (rt_stolen && !plain_load && !(rmw && rs_stolen && rt == rs)) put(e, LDR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
    if (rt2_stolen && rt2 != rt && !plain_load) put(e, LDR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));

    uint32_t out;
    switch (op.kind) {
    case HV_MEM_PAIR: {
        uint32_t opc = op.vec ? op.size - 2u : (op.sign ? 1u : op.size == 3 ? 2u : 0u);
        out = opc << 30 | 0x29000000u | (uint32_t)op.vec << 26 | (uint32_t)op.load << 22 | rt2 << 10 | (uint32_t)host << 5 | rt;
        if (role) out |= ((uint32_t)(gimm >> op.size) & 0x7f) << 15;
        break;
    }
    case HV_MEM_SINGLE:
    case HV_MEM_LITERAL:
    case HV_MEM_LDRA: {
        uint32_t size, opc;
        if (op.vec) {
            size = op.size == 4 ? 0 : op.size;
            opc = (op.size == 4 ? 2u : 0u) | op.load;
        } else {
            size = op.size;
            opc = op.store ? 0 : op.sign == 64 ? 2 : op.sign == 32 ? 3 : 1;
        }
        if (role && gimm >= 0 && gimm % (1ll << op.size) == 0 && (gimm >> op.size) < 4096) /* [A, #gimm] */
            out = size << 30 | 0x39000000u | (uint32_t)op.vec << 26 | opc << 22 | (uint32_t)(gimm >> op.size) << 10 | (uint32_t)A << 5 | rt;
        else if (role) /* LDUR/STUR [A, #gimm] */
            out = size << 30 | 0x38000000u | (uint32_t)op.vec << 26 | opc << 22 | ((uint32_t)gimm & 0x1ff) << 12 | (uint32_t)A << 5 | rt;
        else /* LDR/STR (register), LSL #0: [addr, T] */
            out = size << 30 | 0x38206800u | (uint32_t)op.vec << 26 | opc << 22 | (uint32_t)T << 16 | (uint32_t)addr << 5 | rt;
        break;
    }
    case HV_MEM_VEC_MULTI:
    case HV_MEM_VEC_SINGLE:
        out = (insn & ~(1u << 23) & ~(0x1fu << 16) & ~(0x1fu << 5)) | (uint32_t)host << 5;
        break;
    default: /* ORDERED, CAS, ATOMIC: same instruction on the host address */
        out = (insn & ~(0x1fu << 5) & ~0x1fu) | (uint32_t)host << 5 | rt;
        if ((insn & 0x3f200c00) == 0x19000000) /* LDAPUR/STLUR: encode gimm when grouped, else 0 */
            out = (out & ~(0x1ffu << 12)) | (role ? (((uint32_t)gimm & 0x1ffu) << 12) : 0u);
        if (rmw) out = (out & ~(0x1fu << 16)) | rs << 16;
        break;
    }
    put(e, out);
    if (win_wft_hot) {
        if (e->nwft < MAX_RELS) {
            win_wft_i = e->nwft++;
            e->wft[win_wft_i].hot_at = (uint16_t)(e->n - 1);
        } else {
            e->overflow = 1;
        }
    } else if (win) { /* adr xzr, Lfull_cold: executes as nothing; the fault handler reads where it points */
        win_adr = e->n;
        put(e, 0x1000001fu);
    }

    if (rmw) {
        if (casp_rs_st) {
            if (op.rs == 12) {
                put(e, STP_X(HV_SCR0, HV_SCR1, HV_HOST_CPU, HV_CPU_X(12)));
            } else if (op.rs == 14) {
                put(e, STP_X(HV_SCR0, HV_SCR1, HV_HOST_CPU, HV_CPU_X(14)));
            } else { /* op.rs == 18 */
                put(e, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_X(18)));
                put(e, MOV_X(19, HV_SCR1));
            }
        }
        if (rs_stolen && op.kind == HV_MEM_CAS) put(e, STR_X(rs, HV_HOST_CPU, slot_of(op.rs)));
        if (rt_stolen && op.kind == HV_MEM_ATOMIC) put(e, STR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
    } else if (op.load) {
        if (rt_stolen) put(e, STR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
        if (rt2_stolen) put(e, STR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
    }

    /* Base writeback. */
    if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) {
        int b = op.rn;
        if (base_stolen && !sp_base) {
            put(e, LDR_X(T, HV_HOST_CPU, slot_of(op.rn)));
            b = T;
        }
        if (vec_kind && op.rm != 31) {
            int rm = op.rm;
            if (is_stolen(rm)) {
                put(e, LDR_X(U, HV_HOST_CPU, slot_of(rm)));
                rm = U;
            }
            put(e, sp_base ? ADD_EXT(31, 31, rm, 3, 0) : ADD_LSL(b, b, rm, 0)); /* add sp, sp, rm, uxtx */
        } else {
            put_add_imm(e, b, b, op.imm); /* the immediate forms take SP as it is */
        }
        if (base_stolen && !sp_base) put(e, STR_X(T, HV_HOST_CPU, slot_of(op.rn)));
    }
    unspill(e, s, 3);
    if (win) {
        uint32_t win_join_hot = e->n;
        int restore_win = win_keep && (e->unroll_keep_win || (e->cur_i < HV_MAX_BLOCK_INSNS && e->win_live_after[e->cur_i]));
        int proof_id = -1;
        int64_t proof_off = 0;
        /* Create WinProofs on EL0 stack/frame pointers (win1) and win2_hot heap pointers (win2a):
           both are guarded by symmetric 32 KB WGUARD on both sides, so subsequent accesses within +-16 KB
           elide tag/range checks and base reloads (1 host insn per guest load/store). */
        if (((win == 1 && sp_like && !win2_hot) || win2_hot) && win_cbnz != ~0u && win_keep && !swin_hot && !swin_dyn_hot && !win_proved && !e->in_excl && !literal && !vec_kind &&
            !hv_knob[HV_K_TEST3] && e->nwin_proof < MAX_WIN_PROOFS &&
            (op.mode == HV_ADDR_BASE || op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) &&
            !(op.load && !op.vec && (op.rt == op.rn || (pair && op.rt2 == op.rn))) &&
            !(rmw && (op.rs == op.rn || op.rt == op.rn))) {
            proof_off = (op.mode == HV_ADDR_PRE) ? 0 : (op.mode == HV_ADDR_POST) ? op.imm : -op.imm;
            if (proof_off >= -16000 && proof_off <= 16000) {
                proof_id = (int)e->nwin_proof++;
                e->win_proof[proof_id].next_pc = pc + 4;
                e->win_proof[proof_id].win_join_hot = win_join_hot;
                e->win_proof[proof_id].nrejoin = 0;
            }
        }
        cold_on(e);
#define WIN_REJOIN() do { \
    put(e, B_OP); \
    if (proof_id >= 0 && e->win_proof[proof_id].nrejoin < 6) \
        e->win_proof[proof_id].rejoin_b[e->win_proof[proof_id].nrejoin++] = e->n - 1; \
    else \
        plink(e, e->n - 1, 1, win_join_hot, 0); \
} while (0)
        int use_cold_win1 = win2_hot && win_cbnz != ~0u && addr != (int)HV_SCR1 && addr != (int)HV_SCR2 && (reg_offset || host != addr);
        int w2s_b = (win == 1 && !swin_hot && !swin_dyn_hot) ? hv_window_win2_shift() : 0;
        int use_win2b_hot = win2_hot && w2s_b && win_cbnz != ~0u && addr != (int)HV_SCR1 && addr != (int)HV_SCR2 && (reg_offset || host != addr);
        int w2s = (win == 1 && !win2_hot && !swin_hot && !swin_dyn_hot) ? hv_window_win2_shift() : 0;
        int use_win2 = w2s && win_cbnz != ~0u && win_cold_ok && addr != (int)HV_SCR1 && addr != (int)HV_SCR2 && (reg_offset || host != addr);
        /* Wave 80B: skip unreachable cold_swin on SP/FP/sp_derived accesses (stacks are never in RO dyld [6, 14 GB)),
           and factor cold_win2b_hot/cold_win1/cold_swin/cold_win2/cold_win2b to share ONE cold_win_hit tail. */
        int use_swin = (win == 1 && win_bits == 2 && !swin_hot && !swin_dyn_hot && !op.store && !rmw && !sp_like &&
                        win_cbnz != ~0u && (win_cold_ok || win2_hot) &&
                        addr != (int)HV_SCR1 && addr != (int)HV_SCR2 && (reg_offset || host != addr));
        uint32_t win2b_hot_miss = ~0u, win1_miss = ~0u, swin_miss = ~0u, swin_miss2 = ~0u, win2_miss = ~0u, win2b_miss = ~0u;
        uint32_t hit_b[5];
        int nhit_b = 0;
        if (use_win2b_hot) {
            uint32_t cold_win2b_hot = e->n;
            plink(e, win_cbnz, 0, cold_win2b_hot, 1);
            put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2B_TAG));
            put(e, EOR_LSR(HV_SCR2, HV_SCR2, addr, w2s_b));
            win2b_hot_miss = e->n;
            put(e, CBNZ_X(HV_SCR2));
            if (use_cold_win1 || use_swin || use_win2) {
                hit_b[nhit_b++] = e->n;
                put(e, B_OP);
            }
        }
        if (use_cold_win1) {
            uint32_t cold_win1 = e->n;
            if (use_win2b_hot) plink(e, win2b_hot_miss, 1, cold_win1, 1);
            else plink(e, win_cbnz, 0, cold_win1, 1);
            put_win_check(e, HV_SCR2, addr, win_bits);
            win1_miss = e->n;
            put(e, CBNZ_X(HV_SCR2));
            put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
            if (use_swin || use_win2) {
                hit_b[nhit_b++] = e->n;
                put(e, B_OP);
            }
        }
        /* Under HV_EL0_WINDOW=2, check swin BEFORE win2 on loads: put_swin_mask_check rejects >=64 GB heap
           pointers in 4 ALU insns (0 memory loads) straight into cold_win2, while [6, 14 GB) dyld reads hit
           swin without paying win2's LDP WIN2_TAG, and [6, 14 GB) RW chunks skip win2 straight to cold_full. */
        if (use_swin) {
            uint32_t cold_swin = e->n;
            if (use_cold_win1) plink(e, win1_miss, 1, cold_swin, 1);
            else if (use_win2b_hot) plink(e, win2b_hot_miss, 1, cold_swin, 1);
            else plink(e, win_cbnz, 0, cold_swin, 1);
            put_swin_mask_check(e, addr, &swin_miss, &swin_miss2);
            put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_SWIN_BASE));
            if (use_win2) {
                hit_b[nhit_b++] = e->n;
                put(e, B_OP);
            }
        }
        if (use_win2) {
            uint32_t cold_win2 = e->n;
            if (use_swin) plink(e, swin_miss, 1, cold_win2, 1);
            else plink(e, win_cbnz, 0, cold_win2, 1);
            put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2_TAG));
            put(e, EOR_LSR(HV_SCR2, HV_SCR2, addr, w2s));
            win2_miss = e->n;
            put(e, CBNZ_X(HV_SCR2));
            hit_b[nhit_b++] = e->n;
            put(e, B_OP);

            uint32_t cold_win2b = e->n;
            plink(e, win2_miss, 1, cold_win2b, 1);
            put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2B_TAG));
            put(e, EOR_LSR(HV_SCR2, HV_SCR2, addr, w2s));
            win2b_miss = e->n;
            put(e, CBNZ_X(HV_SCR2));
        }
        uint32_t win_hit_adr = ~0u;
        if (use_win2b_hot || use_cold_win1 || use_swin || use_win2) {
            uint32_t cold_win_hit = e->n;
            for (int hb = 0; hb < nhit_b; hb++) plink(e, hit_b[hb], 1, cold_win_hit, 1);
            if (!reg_offset) put(e, ADD_LSL(host, addr, HV_SCR1, 0));
            if (rt_stolen && !plain_load) put(e, LDR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
            if (rt2_stolen && rt2 != rt && !plain_load) put(e, LDR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
            put(e, out);
            win_hit_adr = e->n;
            put(e, 0x1000001fu); /* adr xzr, cold_full (Lsw_tlb) */
            if (op.load) {
                if (rt_stolen) put(e, STR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
                if (rt2_stolen) put(e, STR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
            }
            if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) put_add_imm(e, op.rn, op.rn, op.imm);
            if (restore_win) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, wbase_off));
            WIN_REJOIN();
        }
        uint32_t cold_full = e->n;
        if (win_hit_adr != ~0u) plink(e, win_hit_adr, 1, cold_full, 1);
        if (use_win2b_hot && !use_cold_win1 && !use_swin && !use_win2) plink(e, win2b_hot_miss, 1, cold_full, 1);
        if (use_cold_win1 && !use_swin && !use_win2) plink(e, win1_miss, 1, cold_full, 1);
        if (use_swin) {
            if (!use_win2) plink(e, swin_miss, 1, cold_full, 1);
            plink(e, swin_miss2, 1, cold_full, 1); /* [6, 14 GB) RW chunk can never be in >=64 GB win2 */
        }
        if (use_win2) plink(e, win2b_miss, 1, cold_full, 1);
        if (!use_swin && !use_win2 && !use_cold_win1 && !use_win2b_hot && win_cbnz != ~0u) {
            plink(e, win_cbnz, 0, cold_full, 1);
        }
        if (win_cbnz2 != ~0u) plink(e, win_cbnz2, 0, cold_full, 1);
        if (win_wft_hot) {
            if (win_wft_i != ~0u) e->wft[win_wft_i].cold_at = (uint16_t)cold_full;
        } else {
            plink(e, win_adr, 0, cold_full, 1);
        }
        int32_t tlb = put_tlb_slot(e, T, U, addr, el_idx);
        put(e, LDP_X_S(U, T, T, tlb)); /* U = tag, T = addend */
        uint32_t tbz_at = 0;
        if (op.store) {
            tbz_at = e->n;
            put(e, TBZ_X(U, 0));
        } else if (op.align && op.bytes > 1) {
            put(e, ORR_X_IMM1(U, U));
        }
        put(e, SUB_X(U, addr, U));
        if (op.align && op.bytes > 1) {
            uint32_t k = __builtin_ctz(op.bytes);
            put(e, 0xd1000000u | HV_TLB_ADJ << 10 | U << 5 | U); /* sub U, U, #ADJ */
            put(e, 0x92400000u | 50u << 16 | (49u + k) << 10 | U << 5 | U);
        } else {
            if (op.bytes > HV_TLB_ADJ + 1) put_add_imm(e, U, U, op.bytes - 1 - HV_TLB_ADJ);
            put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
        }
        put(e, CBNZ_X(U));
        int can_refill = op.bytes <= 64;
        uint32_t align_bit = (op.align && op.bytes > 1) ? (1u << 10) : 0;
        uint32_t rflags = can_refill ? (1u << 9) | align_bit | (uint32_t)(op.store ? 1 : 0) | (uint32_t)el_idx << 1 | (op.bytes - 1) << 3 : 0;
        uint32_t recheck_max = op.store ? HV_TLB_ADJ : HV_TLB_ADJ + 1;
        int win_compact = compact(e) && T == (int)HV_SCR1 && U == (int)HV_SCR2 && addr != (int)HV_SCR1 && addr != (int)HV_SCR2;
        put_ool(e, (Ool){.kind = OOL_SLOW, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U},
                         .at2 = tbz_at, .has_at2 = (uint8_t)(op.store != 0),
                         .recheck = hv_knob[HV_K_RECHECK] && !(op.align && op.bytes > 1) && op.bytes <= recheck_max, .addr = (uint8_t)addr,
                         .t = (uint8_t)T, .u = (uint8_t)U, .bytes = (uint8_t)op.bytes,
                         .retry = win_compact ? cold_full : retry, .retry_hot = (uint8_t)!win_compact,
                         .reload_win = (uint8_t)((!win_compact && win_reused) ? (win2_hot ? 3 : win) : 0), .rflags = rflags,
                         .flags = (can_refill ? (1u << 9) | align_bit : 0) | (uint32_t)(op.store ? 1 : 0) | (uint32_t)el_idx << 1 | (op.bytes - 1) << 3});
        slow = e->nool - 1;
        if (win_keep) {
            /* Emit the cold-path TLB-hit access inline and restore x7 = win_base so hot code keeps x7 pinned. */
            if (!reg_offset) put(e, ADD_LSL(host, addr, T, 0));
            if (rt_stolen && !plain_load) put(e, LDR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
            if (rt2_stolen && rt2 != rt && !plain_load) put(e, LDR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
            put(e, out);
            if (op.load) {
                if (rt_stolen) put(e, STR_X(rt, HV_HOST_CPU, slot_of(op.rt)));
                if (rt2_stolen) put(e, STR_X(rt2, HV_HOST_CPU, slot_of(op.rt2)));
            }
            if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) put_add_imm(e, op.rn, op.rn, op.imm);
            if (restore_win) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, wbase_off));
            WIN_REJOIN();
            e->ool[slow].join = e->n;
            if (restore_win) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, wbase_off));
            WIN_REJOIN();
        } else {
            put(e, B_OP);
            plink(e, e->n - 1, 1, win_access, 0);
            e->ool[slow].join = e->n;
            put(e, B_OP);
            plink(e, e->n - 1, 1, win_join_hot, 0);
        }
#undef WIN_REJOIN
        cold_off(e);
        if (restore_win) e->pin_win = want_pin;
        if (proof_id >= 0) {
            e->win_ok_mask |= 1u << op.rn;
            e->win_ok_lo[op.rn] = (int16_t)proof_off;
            e->win_ok_hi[op.rn] = (int16_t)proof_off;
            e->win_ok_deps[op.rn] = 1u << proof_id;
            e->win_ok_kind[op.rn] = (uint8_t)(win2_hot ? 2 : 1);
            e->win_proof_made_rn = (int8_t)op.rn;
        }
    } else if (slow != ~0u) {
        e->ool[slow].join = e->n;
    }
}

/* DC ZVA: zero the 64-byte block holding Xt, on the host's own copy when the
   TLB maps it writable (xnu's bzero does this a million times a second).
   The host's DC ZVA block is 64 bytes too (checked at translation time);
   a miss, a code page or a device takes the SYS helper. */
static int host_zva_is_64(void) {
    static int known = -1;
    if (known < 0) {
        uint64_t dczid;
        __asm__ volatile("mrs %0, dczid_el0" : "=r"(dczid));
        known = (dczid & 0x1f) == 4;
    }
    return known;
}

/* IC IVAU at EL1 (xnu: 100K+ a second), without the helper when the page holds
   no translated code: look the address up like a load, find its host page, and
   check the main RAM's code-page flags. A TLB miss, another RAM region or a
   code page take the helper, which invalidates. */
static void translate_ic_ivau(Emit *e, uint32_t insn, uint64_t pc) {
    HvRam *ram = e->m->main_ram;
    int rt = insn & 0x1f;
    rc_flush_all(e);
    e->pin_grp = -1;
    e->pin_grp2 = -1;
    e->pin_win = 0;
    int A = HV_SCR0, T = HV_SCR1, U = HV_SCR2;
    if (is_stolen(rt)) put(e, LDR_X(A, HV_HOST_CPU, slot_of(rt)));
    else put(e, MOV_X(A, rt)); /* rt 31 is XZR here */
    int el_idx = (e->flags & HV_BLOCK_PAN) ? 2 : 1;
    int32_t tlb = put_tlb_slot(e, T, U, A, el_idx);
    put(e, LDP_X_S(U, T, T, tlb)); /* U = tag, T = addend */
    put(e, SUB_X(U, A, U));
    put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
    put(e, CBNZ_X(U));
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn});
    uint32_t o1 = e->nool - 1;
    put(e, ADD_LSL(A, A, T, 0));                                   /* host address */
    put_lit(e, U, (uint64_t)(uintptr_t)ram->host);
    put(e, SUB_X(A, A, U));
    put(e, UBFM_X(A, A, HV_TLB_PAGE_BITS, 63));                    /* page index in the main RAM */
    put(e, UBFM_X(U, A, ram->pages_log2, 63));
    put(e, CBNZ_X(U));                                             /* not in it */
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn});
    uint32_t o2 = e->nool - 1;
    put_lit(e, U, (uint64_t)(uintptr_t)ram->code_pages);
    put(e, 0x38606800u | (uint32_t)A << 16 | (uint32_t)U << 5 | (uint32_t)U); /* ldrb wU, [xU, xA] */
    put(e, CBNZ_X(U) & ~(1u << 31));                               /* cbnz wU: code there */
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn});
    uint32_t o3 = e->nool - 1;
    e->ool[o1].join = e->ool[o2].join = e->ool[o3].join = e->n;
}

static void translate_dc_zva(Emit *e, uint32_t insn, uint64_t pc) {
    int rt = insn & 0x1f;
    int win_bits = hv_window_enabled();
    int block_el1 = (e->flags & HV_BLOCK_EL1) != 0;
    /* Keep EL1 DC ZVA on inline SW-TLB so XNU physmap bzero never falls through to HV_OP_SYS. */
    int zva_win = (!block_el1 && win_bits >= 2 && win_bits != 3 && !e->in_cold && !e->flat && !hv_knob[HV_K_TEST3]) ? 1 : 0;
    if (zva_win) {
        int had_win = e->pin_win;
        uint32_t zbase_off = HV_CPU_WIN_BASE;
        e->pin_grp = -1;
        e->pin_grp2 = -1;
        e->pin_win = 0;
        if (is_stolen(rt)) put(e, LDR_X(15, HV_HOST_CPU, slot_of(rt)));
        else put(e, MOV_X(15, rt));
        put(e, 0x92400000u | 58u << 16 | 57u << 10 | 15u << 5 | 15u); /* and x15, x15, #~63 */
        put_win_check(e, HV_SCR0, HV_SCR2, win_bits);
        uint32_t win_cbnz = e->n;
        put(e, CBNZ_X(HV_SCR0));
        if (!had_win) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, zbase_off));
        put(e, ADD_LSL(HV_SCR2, HV_SCR2, HV_SCR1, 0));
        put(e, 0xd50b7420u | HV_SCR2); /* dc zva, x15 */
        uint32_t win_adr = 0, zva_wft_i = ~0u;
        int zva_wft_hot = e->m && e->m->wft_enabled && !e->flat;
        if (zva_wft_hot) {
            if (e->nwft < MAX_RELS) {
                zva_wft_i = e->nwft++;
                e->wft[zva_wft_i].hot_at = (uint16_t)(e->n - 1);
            } else {
                e->overflow = 1;
            }
        } else {
            win_adr = e->n;
            put(e, 0x1000001fu); /* adr xzr, cold_sys */
        }
        uint32_t join_hot = e->n;
        int restore_zva = e->cur_i < HV_MAX_BLOCK_INSNS && e->win_live_after[e->cur_i];
        cold_on(e);
        int w2s = (zva_win == 1) ? hv_window_win2_shift() : 0;
        uint32_t w2_miss = ~0u, w2_adr = ~0u, w2b_miss = ~0u, w2b_adr = ~0u;
        if (w2s) {
            uint32_t cold_win2 = e->n;
            plink(e, win_cbnz, 0, cold_win2, 1);
            put(e, LDP_X(HV_SCR0, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2_TAG));
            put(e, EOR_LSR(HV_SCR0, HV_SCR0, HV_SCR2, w2s));
            w2_miss = e->n;
            put(e, CBNZ_X(HV_SCR0));
            put(e, ADD_LSL(HV_SCR2, HV_SCR2, HV_SCR1, 0));
            put(e, 0xd50b7420u | HV_SCR2); /* dc zva, x15 */
            w2_adr = e->n;
            put(e, 0x1000001fu); /* adr xzr, cold_sys */
            if (restore_zva) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
            put(e, B_OP);
            plink(e, e->n - 1, 1, join_hot, 0);

            uint32_t cold_win2b = e->n;
            plink(e, w2_miss, 1, cold_win2b, 1);
            put(e, LDP_X(HV_SCR0, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2B_TAG));
            put(e, EOR_LSR(HV_SCR0, HV_SCR0, HV_SCR2, w2s));
            w2b_miss = e->n;
            put(e, CBNZ_X(HV_SCR0));
            put(e, ADD_LSL(HV_SCR2, HV_SCR2, HV_SCR1, 0));
            put(e, 0xd50b7420u | HV_SCR2); /* dc zva, x15 */
            w2b_adr = e->n;
            put(e, 0x1000001fu); /* adr xzr, cold_sys */
            if (restore_zva) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
            put(e, B_OP);
            plink(e, e->n - 1, 1, join_hot, 0);
        }
        uint32_t cold_at = e->n;
        if (w2s) {
            plink(e, w2_adr, 1, cold_at, 1);
            plink(e, w2b_miss, 1, cold_at, 1);
            plink(e, w2b_adr, 1, cold_at, 1);
        } else {
            plink(e, win_cbnz, 0, cold_at, 1);
        }
        if (zva_wft_hot) {
            if (zva_wft_i != ~0u) e->wft[zva_wft_i].cold_at = (uint16_t)cold_at;
        } else {
            plink(e, win_adr, 0, cold_at, 1);
        }
        put_helper(e, pc, insn, HV_OP_SYS);
        if (restore_zva) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, zbase_off));
        put(e, B_OP);
        plink(e, e->n - 1, 1, join_hot, 0);
        cold_off(e);
        if (restore_zva) e->pin_win = 1;
        return;
    }
    rc_flush_all(e);
    e->pin_grp = -1;
    e->pin_grp2 = -1;
    e->pin_win = 0;
    int A = HV_SCR0, T = HV_SCR1, U = HV_SCR2;
    if (is_stolen(rt)) put(e, LDR_X(A, HV_HOST_CPU, slot_of(rt)));
    else put(e, MOV_X(A, rt)); /* rt 31 is XZR here */
    put(e, 0x92400000u | 58u << 16 | 57u << 10 | A << 5 | A); /* and A, A, #~63 */
    int el_idx = !(e->flags & HV_BLOCK_EL1) ? 0 : (e->flags & HV_BLOCK_PAN) ? 2 : 1;
    int32_t tlb = put_tlb_slot(e, T, U, A, el_idx);
    put(e, LDP_X_S(U, T, T, tlb)); /* U = tag, T = addend */
    uint32_t tbz_at = e->n;
    put(e, TBZ_X(U, 0));
    put(e, SUB_X(U, A, U));
    put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
    put(e, CBNZ_X(U));
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn,
                     .at2 = tbz_at, .has_at2 = 1});
    uint32_t slow = e->nool - 1;
    put(e, ADD_LSL(A, A, T, 0));
    put(e, 0xd50b7420u | A); /* dc zva, A */
    e->ool[slow].join = e->n;
}

/* System registers that are plain storage, or host registers that already
   hold the guest's value: MRS/MSR to these need no helper and do not end the
   block. Anything with side effects (DAIF, SPSel writes, the MMU, timers, GIC)
   still goes through the helper. Returns 1 if handled. */
#define SR(op0, op1, crn, crm, op2) ((op0) << 14 | (op1) << 11 | (crn) << 7 | (crm) << 3 | (op2))

static void put_load_field(Emit *e, int rt, uint32_t off) {
    if (rt == 31) return;
    if (!is_stolen(rt)) {
        put(e, LDR_X(rt, HV_HOST_CPU, off));
        return;
    }
    if (use_rc(e)) {
        uint8_t avoid = (uint8_t)((e->pin_grp >= 0 ? 4u : 0u) | ((e->pin_grp2 >= 0 || e->pin_win) ? 2u : 0u));
        int existed = 0;
        int s = rc_alloc(e, rt, avoid, &existed);
        if (s >= 0) {
            put(e, LDR_X(rc_host[s], HV_HOST_CPU, off));
            e->rc_dirty |= (uint8_t)(1u << s);
            return;
        }
    }
    rc_flush_all(e);
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    put(e, LDR_X(s, HV_HOST_CPU, off));
    put(e, STR_X(s, HV_HOST_CPU, slot_of(rt)));
    unspill(e, &s, 1);
}

static void put_store_field(Emit *e, int rt, uint32_t off) {
    if (!is_stolen(rt)) {
        put(e, STR_X(rt, HV_HOST_CPU, off)); /* 31 stores XZR */
        return;
    }
    if (use_rc(e)) {
        int s = rc_find(e, rt);
        if (s >= 0) {
            put(e, STR_X(rc_host[s], HV_HOST_CPU, off));
            return;
        }
        uint8_t avoid = (uint8_t)((e->pin_grp >= 0 ? 4u : 0u) | ((e->pin_grp2 >= 0 || e->pin_win) ? 2u : 0u));
        int existed = 0;
        s = rc_alloc(e, rt, avoid, &existed);
        if (s >= 0) {
            put(e, LDR_X(rc_host[s], HV_HOST_CPU, slot_of(rt)));
            put(e, STR_X(rc_host[s], HV_HOST_CPU, off));
            return;
        }
    }
    rc_flush_all(e);
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    put(e, LDR_X(s, HV_HOST_CPU, slot_of(rt)));
    put(e, STR_X(s, HV_HOST_CPU, off));
    unspill(e, &s, 1);
}

/* MRS/MSR of NZCV, FPCR, FPSR: the host registers are the guest's. */
static void put_native_sysreg(Emit *e, uint32_t insn, int read) {
    int rt = insn & 0x1f;
    if (!is_stolen(rt)) {
        put(e, insn);
        return;
    }
    rc_flush_all(e);
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    if (read) {
        put(e, (insn & ~0x1fu) | s);
        put(e, STR_X(s, HV_HOST_CPU, slot_of(rt)));
    } else {
        put(e, LDR_X(s, HV_HOST_CPU, slot_of(rt)));
        put(e, (insn & ~0x1fu) | s);
    }
    unspill(e, &s, 1);
}

/* MRS/MSR of a PSTATE bit kept in cpu->pstate_extra at the same position as in the register. */
static void put_pstate_bit(Emit *e, int rt, int bit, int read) {
    rc_flush_all(e);
    uint32_t used = 1u << rt;
    uint8_t s[3];
    for (int i = 0; i < 3; i++) s[i] = pick(&used);
    int t = s[0], u = s[1], v = s[2];
    spill(e, s, 3);
    put(e, LDR_X(t, HV_HOST_CPU, HV_CPU_PSTATE_EXTRA));
    if (read) {
        put(e, UBFM_X(t, t, bit, bit));                       /* ubfx t, t, #bit, #1 */
        put(e, UBFM_X(t, t, (64 - bit) & 63, 63 - bit));      /* lsl t, t, #bit */
        if (rt != 31) put(e, is_stolen(rt) ? STR_X(t, HV_HOST_CPU, slot_of(rt)) : MOV_X(rt, t));
    } else {
        int r = rt;
        if (rt == 31) {
            put(e, 0xd2800000u | v);                          /* movz v, #0 */
            r = v;
        } else if (is_stolen(rt)) {
            put(e, LDR_X(v, HV_HOST_CPU, slot_of(rt)));
            r = v;
        }
        put(e, 0xca000000u | (uint32_t)r << 16 | (uint32_t)t << 5 | (uint32_t)u); /* eor u, t, r */
        put(e, UBFM_X(u, u, bit, bit));                       /* the bit that differs */
        put(e, 0xca000000u | (uint32_t)u << 16 | (uint32_t)bit << 10 | (uint32_t)t << 5 | (uint32_t)t); /* eor t, t, u, lsl #bit */
        put(e, STR_X(t, HV_HOST_CPU, HV_CPU_PSTATE_EXTRA));
    }
    unspill(e, s, 3);
}

/* The commonest PSTATE writes, at EL1, without the helper. DAIF: a masked
   interrupt let through is taken before the next instruction (leave if either
   line is up; the dispatcher sorts out masking). SPSel: the guest SP is the
   host SP, so the switch swaps it with the banked one, then continues through
   the new flags' branch cache. PAN: the bit, then likewise. Returns 0 if not
   handled, 1 if the block carries on, 2 if it ended. */
static int translate_msr_inline(Emit *e, uint32_t insn, uint64_t pc) {
    if (!(e->flags & HV_BLOCK_EL1) || e->m->log >= 3) return 0;
    int imm_form = ((insn >> 19) & 3) == 0;
    uint32_t field = ((insn >> 16) & 7) << 3 | ((insn >> 5) & 7), imm = (insn >> 8) & 0xf;
    uint32_t reg = (insn >> 5) & 0xffff;
    int daif_reg = !imm_form && reg == (3u << 14 | 3u << 11 | 4u << 7 | 2u << 3 | 1u); /* MSR DAIF, Xt */
    if (!e->no_ijc && ((imm_form && (field == 036 || field == 037)) || daif_reg)) {
        if (daif_reg) {
            int rt = insn & 0x1f;
            if (rt == 31) put(e, 0xd2800000u | HV_SCR0);                              /* movz x12, #0 */
            else if (is_stolen(rt)) put(e, LDR_X(HV_SCR0, HV_HOST_CPU, slot_of(rt)));
            else put(e, MOV_X(HV_SCR0, rt));
            put(e, 0x92400000u | 58u << 16 | 3u << 10 | HV_SCR0 << 5 | HV_SCR0);      /* and x12, x12, #0x3c0 */
        } else {
            put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_DAIF));
            put(e, 0xd2800000u | (imm << 6) << 5 | HV_SCR1);                          /* movz x13, #imm << 6 */
            put(e, (field == 036 ? 0xaa000000u : 0x8a200000u) | HV_SCR1 << 16 | HV_SCR0 << 5 | HV_SCR0); /* orr / bic x12, x12, x13 */
        }
        put(e, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_DAIF));
        if (daif_reg || (field == 037 && (imm & 3))) { /* it may have unmasked I or F */
            put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_LINES_PTR));
            if (!daif_reg && (imm & 3) == 2) {
                put(e, 0xb9400000u | HV_SCR1 << 5 | HV_SCR1);                         /* ldr w13, [x13, #0] (irq_line only) */
                put(e, 0x35000000u | HV_SCR1);                                        /* cbnz w13, ool */
            } else {
                put(e, LDR_X(HV_SCR1, HV_SCR1, 0));                                   /* irq and fiq lines */
                put(e, CBNZ_X(HV_SCR1));
            }
            put_ool(e, (Ool){.kind = OOL_EXIT, .pc = pc + 4, .plain = 3});
        }
        return 1;
    }
    if (imm_form && field == 003) { /* MSR UAO, #imm */
        uint8_t s = 15;
        spill(e, &s, 1);
        put(e, LDR_X(s, HV_HOST_CPU, HV_CPU_PSTATE_EXTRA));
        put(e, ((imm & 1) ? 0xb2690000u : 0x9268f800u) | (uint32_t)s << 5 | s);
        put(e, STR_X(s, HV_HOST_CPU, HV_CPU_PSTATE_EXTRA));
        unspill(e, &s, 1);
        return 1;
    }
    if (!imm_form && reg == SR(3, 0, 1, 0, 0)) {
        /* SCTLR_EL1 writes usually only flip PAC enables (EnIA/IB/DA/DB); only M/WXN/E0E/EE need the helper. */
        int rt = insn & 0x1f;
        uint32_t used = (rt < 31 && !is_stolen(rt)) ? (1u << rt) : 0;
        uint8_t s[3];
        for (int i = 0; i < 3; i++) s[i] = (uint8_t)pick(&used);
        uint8_t V = s[0], C = s[1], M = s[2];
        spill(e, s, 3);
        int r = rt;
        if (rt != 31 && is_stolen(rt)) {
            put(e, LDR_X(V, HV_HOST_CPU, slot_of(rt)));
            r = V;
        }
        put(e, 0xb2790400u | (uint32_t)r << 5 | V);             /* orr V, r_or_xzr, #0x180 */
        put(e, 0x927af800u | (uint32_t)V << 5 | V);             /* and V, V, #~0x20 */
        put(e, LDR_X(C, HV_HOST_CPU, HV_CPU_SCTLR_EL1));
        put(e, 0xca000000u | (uint32_t)V << 16 | (uint32_t)C << 5 | C); /* eor C, C, V */
        put(e, 0xd2800020u | M);                                /* movz M, #1 */
        put(e, 0xf2a06100u | M);                                /* movk M, #0x0308, lsl #16 */
        put(e, 0x8a000000u | (uint32_t)M << 16 | (uint32_t)C << 5 | C); /* and C, C, M */
        put(e, CBNZ_X(C));
        put_ool(e, (Ool){.kind = OOL_MSR, .pc = pc, .insn = insn, .nrestore = 3, .restore = {V, C, M}});
        put(e, STR_X(V, HV_HOST_CPU, HV_CPU_SCTLR_EL1));
        unspill(e, s, 3);
        return 1;
    }
    if (!imm_form && (reg == SR(3, 0, 2, 0, 0) || reg == SR(3, 0, 2, 0, 1) ||
                      reg == SR(3, 0, 2, 0, 2) || reg == SR(3, 0, 1, 0, 2))) {
        /* TTBR0/TTBR1/TCR/CPACR are frequently rewritten unchanged on switches: trap only if the value changes. */
        uint32_t off = reg == SR(3, 0, 2, 0, 0) ? HV_CPU_TTBR0_EL1
                     : reg == SR(3, 0, 2, 0, 1) ? HV_CPU_TTBR1_EL1
                     : reg == SR(3, 0, 2, 0, 2) ? HV_CPU_TCR_EL1
                                                : HV_CPU_CPACR_EL1;
        int rt = insn & 0x1f;
        uint32_t used = (rt < 31 && !is_stolen(rt)) ? (1u << rt) : 0;
        uint8_t s[2] = {(uint8_t)pick(&used), 0};
        int need2 = rt != 31 && is_stolen(rt);
        if (need2) s[1] = (uint8_t)pick(&used);
        spill(e, s, need2 ? 2 : 1);
        put(e, LDR_X(s[0], HV_HOST_CPU, off));
        if (rt != 31) {
            int r = rt;
            if (need2) {
                put(e, LDR_X(s[1], HV_HOST_CPU, slot_of(rt)));
                r = s[1];
            }
            put(e, 0xca000000u | (uint32_t)r << 16 | (uint32_t)s[0] << 5 | s[0]);
        }
        put(e, CBNZ_X(s[0]));
        /* TTBR0_EL1 written from EL1 kernel space (TTBR1) cannot change the executing mapping or block flags:
           resume directly at the next instruction in the block after the helper runs instead of exiting. */
        int cont = reg == SR(3, 0, 2, 0, 0) && ((pc >> 55) & 1) != 0 &&
                   pc + 4 != e->m->stop_pc && pc + 4 != e->m->stop_pc2;
        uint32_t slow = e->nool;
        put_ool(e, (Ool){.kind = OOL_MSR, .pc = pc, .insn = insn, .plain = (uint8_t)cont, .nrestore = (uint8_t)(need2 ? 2 : 1), .restore = {s[0], s[1]}});
        unspill(e, s, need2 ? 2 : 1);
        if (cont) e->ool[slow].join = e->n;
        return 1;
    }
    if (e->no_ijc) return 0;
    if (!imm_form && reg == (3u << 14 | 0u << 11 | 4u << 7 | 2u << 3 | 0u)) { /* MSR SPSel, Xt: bit 0 picks, at run time */
        int rt = insn & 0x1f;
        uint32_t flags = e->flags, to_set = 0;
        if (rt != 31) {
            if (is_stolen(rt)) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, slot_of(rt)));
            else put(e, MOV_X(HV_SCR1, rt));
            to_set = e->n;
            put(e, 0x37000000u | HV_SCR1);                                            /* tbnz x13, #0, set (patched) */
        }
        for (uint32_t on = 0; on < (rt == 31 ? 1u : 2u); on++) {
            if (on) patch_branch(&e->w[to_set], (int64_t)e->n - to_set);
            if (!!(flags & HV_BLOCK_SPX) != on) {
                put(e, ADD_SP_TO(HV_SCR0));
                put(e, STR_X(HV_SCR0, HV_HOST_CPU, on ? HV_CPU_SP_EL0 : HV_CPU_SP_EL1));
                put(e, LDR_X(HV_SCR0, HV_HOST_CPU, on ? HV_CPU_SP_EL1 : HV_CPU_SP_EL0));
                put(e, 0x9100001fu | (HV_SCR0 << 5));                                 /* mov sp, x12 */
                put(e, (on ? 0x52800020u : 0x52800000u) | HV_SCR0);
                put(e, 0xb9000000u | (HV_CPU_SPSEL / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR0);
            }
            put_va_lit(e, HV_SCR2, pc + 4);
            e->flags = on ? flags | HV_BLOCK_SPX : flags & ~HV_BLOCK_SPX;
            put_ijc_jump(e, 1);
            e->flags = flags;
        }
        return 2;
    }
    if (imm_form && (field == 005 || field == 004)) { /* SPSel, PAN */
        uint32_t flags = e->flags, bit = field == 005 ? HV_BLOCK_SPX : HV_BLOCK_PAN, on = imm & 1;
        if (!!(flags & bit) == on) return 1; /* already so: nothing changes */
        if (field == 005) {
            put(e, ADD_SP_TO(HV_SCR0));                                               /* mov x12, sp */
            put(e, STR_X(HV_SCR0, HV_HOST_CPU, on ? HV_CPU_SP_EL0 : HV_CPU_SP_EL1));  /* the one in use goes to its bank */
            put(e, LDR_X(HV_SCR0, HV_HOST_CPU, on ? HV_CPU_SP_EL1 : HV_CPU_SP_EL0));
            put(e, 0x9100001fu | (HV_SCR0 << 5));                                     /* mov sp, x12 */
            put(e, (on ? 0x52800020u : 0x52800000u) | HV_SCR0);                       /* movz w12, #on */
            put(e, 0xb9000000u | (HV_CPU_SPSEL / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR0); /* str w12, [x14, #spsel] */
        } else {
            put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_PSTATE_EXTRA));
            put(e, 0xd2a00800u | HV_SCR1);                                            /* movz x13, #0x40, lsl #16: PAN */
            put(e, (on ? 0xaa000000u : 0x8a200000u) | HV_SCR1 << 16 | HV_SCR0 << 5 | HV_SCR0);
            put(e, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_PSTATE_EXTRA));
        }
        put_va_lit(e, 15, pc + 4);
        e->flags = on ? flags | bit : flags & ~bit;
        put_ijc_jump(e, 1);
        e->flags = flags;
        return 2;
    }
    return 0;
}

/* The guest's physical counter is the host's mach_absolute_time: the counter
   register the commpage names plus the commpage's offset, read the way libsystem
   does; its virtual counter is that less the CPU's CNTVOFF (the count when the
   machine started). EL0 reads check CNTKCTL_EL1's enables and trap through the
   helper when they are off. */
#define COMMPAGE_TIMEBASE_OFFSET 0xfffffc088ull
#define COMMPAGE_TIMEBASE_TYPE   0xfffffc090ull
static int translate_counter(Emit *e, uint32_t insn, uint64_t pc, int physical) {
    static int type = -1;
    if (type < 0) type = *(volatile uint8_t *)(uintptr_t)COMMPAGE_TIMEBASE_TYPE;
    if (type == 0) return 0; /* the kernel's own path: leave it to the helper */
    int rt = insn & 0x1f;
    if (rt == 31) return 1;
    rc_flush_all(e);
    if (!(e->flags & HV_BLOCK_EL1)) {
        put(e, 0xb9400000u | (HV_CPU_EL0_CNT / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR0); /* ldr w12, [x14, #el0_cnt] */
        put(e, 0x36000000u | (physical ? 0u : 1u) << 19 | HV_SCR0);          /* tbz w12, #enable, helper (patched) */
        put_ool(e, (Ool){.kind = OOL_MRS, .pc = pc, .insn = insn});
    }
    uint32_t slow = e->nool - 1;
    int el0 = !(e->flags & HV_BLOCK_EL1);
    int r = is_stolen(rt) ? (int)HV_SCR2 : rt;
    if (type == 1) put(e, 0xd5033fdfu);                                      /* isb; then CNTVCT_EL0 */
    put(e, (type == 1 ? 0xd53be040u : type == 2 ? 0xd53be0c0u : 0xd53cfac0u) | (uint32_t)r);
    put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_COMMPAGE_TB));
    put(e, LDR_X(HV_SCR0, HV_SCR0, 0));
    put(e, ADD_LSL(r, r, HV_SCR0, 0));
    if (!physical) {
        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_CNTVOFF));
        put(e, SUB_X(r, r, HV_SCR0));
    }
    if (r != rt) put(e, STR_X(r, HV_HOST_CPU, slot_of(rt)));
    if (el0) e->ool[slow].join = e->n;
    return 1;
}

static int translate_sysreg_inline(Emit *e, uint32_t insn, uint64_t pc) {
    if (((insn >> 19) & 3) == 0 || e->m->log >= 3) return 0; /* MSR (immediate) or sysreg trace */
    int read = (insn >> 21) & 1, rt = insn & 0x1f;
    uint32_t reg = (insn >> 5) & 0xffff;
    int el1 = (e->flags & HV_BLOCK_EL1) != 0, spx = el1 && (e->flags & HV_BLOCK_SPX) != 0;
    int fp_ok = !(e->flags & HV_BLOCK_FPOFF);
    switch (reg) {
    case SR(3, 3, 14, 0, 2): /* CNTVCT_EL0 */
    case SR(3, 3, 14, 0, 6): /* CNTVCTSS_EL0 */
    case SR(3, 3, 14, 0, 1): /* CNTPCT_EL0 */
    case SR(3, 3, 14, 0, 5): /* CNTPCTSS_EL0 */
        if (!read) return 0;
        return translate_counter(e, insn, pc, reg == SR(3, 3, 14, 0, 1) || reg == SR(3, 3, 14, 0, 5));
    case SR(3, 3, 4, 2, 0): /* NZCV */
        put_native_sysreg(e, insn, read);
        return 1;
    case SR(3, 3, 4, 4, 0): /* FPCR */
        if (fp_ok && !read) { /* only the bits the guest has (HV_FPCR_BITS), through x15, which is free */
            rc_flush_all(e);
            int from = is_stolen(rt) ? 15 : rt;
            if (from != rt) put(e, LDR_X(15, HV_HOST_CPU, slot_of(rt)));
            put(e, 0x92702800u | (uint32_t)from << 5 | 15);     /* and x15, from, #HV_FPCR_BITS */
            _Static_assert(HV_FPCR_BITS == 0x7ffull << 16, "the AND above");
            put(e, (insn & ~0x1fu) | 15);
            return 1;
        }
        /* fall through */
    case SR(3, 3, 4, 4, 1): /* FPSR */
        if (!fp_ok) return 0; /* traps: leave it to the helper */
        put_native_sysreg(e, insn, read);
        return 1;
    case SR(3, 3, 13, 0, 2): /* TPIDR_EL0 */
        if (read) put_load_field(e, rt, HV_CPU_TPIDR_EL0);
        else put_store_field(e, rt, HV_CPU_TPIDR_EL0);
        return 1;
    case SR(3, 3, 13, 0, 3): /* TPIDRRO_EL0: EL0 may only read it */
        if (read) put_load_field(e, rt, HV_CPU_TPIDRRO_EL0);
        else if (el1) put_store_field(e, rt, HV_CPU_TPIDRRO_EL0);
        else return 0;
        return 1;
    case SR(3, 0, 13, 0, 4): /* TPIDR_EL1 */
    case SR(3, 0, 13, 0, 1): /* CONTEXTIDR_EL1 */
    case SR(3, 0, 4, 0, 1):  /* ELR_EL1 */
    case SR(3, 0, 4, 0, 0):  /* SPSR_EL1 */
    case SR(3, 0, 5, 2, 0):  /* ESR_EL1 */
    case SR(3, 0, 6, 0, 0):  /* FAR_EL1 */
    case SR(3, 0, 7, 4, 0):  /* PAR_EL1 */
    case SR(3, 0, 1, 0, 1):  /* ACTLR_EL1 */
    case SR(3, 0, 10, 3, 0): /* AMAIR_EL1 */
    case SR(2, 0, 0, 2, 2): { /* MDSCR_EL1 */
        if (!el1) return 0;
        uint32_t off = reg == SR(3, 0, 13, 0, 4) ? HV_CPU_TPIDR_EL1
                     : reg == SR(3, 0, 13, 0, 1) ? HV_CPU_CONTEXTIDR_EL1
                     : reg == SR(3, 0, 4, 0, 1)  ? HV_CPU_ELR_EL1
                     : reg == SR(3, 0, 4, 0, 0)  ? HV_CPU_SPSR_EL1
                     : reg == SR(3, 0, 5, 2, 0)  ? HV_CPU_ESR_EL1
                     : reg == SR(3, 0, 6, 0, 0)  ? HV_CPU_FAR_EL1
                     : reg == SR(3, 0, 7, 4, 0)  ? HV_CPU_PAR_EL1
                     : reg == SR(3, 0, 1, 0, 1)  ? HV_CPU_ACTLR_EL1
                     : reg == SR(3, 0, 10, 3, 0) ? HV_CPU_AMAIR_EL1
                                                 : HV_CPU_MDSCR_EL1;
        if (read) put_load_field(e, rt, off);
        else put_store_field(e, rt, off);
        return 1;
    }
    case SR(3, 0, 12, 1, 0): /* ISR_EL1: pending IRQ (bit 7) / FIQ (bit 6), read directly from lines_ptr */
        if (!el1 || !read) return 0;
        if (rt == 31) return 1;
        rc_flush_all(e);
        {
            int dst = is_stolen(rt) ? (int)HV_SCR1 : rt;
            put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_LINES_PTR));
            put(e, 0xd2800000u | (uint32_t)dst);                                  /* mov dst, #0 */
            put(e, 0xb4000000u | (10u << 5) | HV_SCR0);                           /* cbz x12, +10 (skip to done) */
            put(e, 0x29400000u | (HV_SCR2 << 10) | (HV_SCR0 << 5) | HV_SCR0);     /* ldp w12, w15, [x12] */
            put(e, 0x4b000000u | (HV_SCR0 << 16) | (31u << 5) | HV_SCR1);         /* sub w13, wzr, w12 */
            put(e, 0x2a000000u | (HV_SCR0 << 16) | (HV_SCR1 << 5) | HV_SCR1);     /* orr w13, w13, w12 */
            put(e, 0x531f7c00u | (HV_SCR1 << 5) | HV_SCR1);                       /* lsr w13, w13, #31 (!!irq) */
            put(e, 0x4b000000u | (HV_SCR2 << 16) | (31u << 5) | HV_SCR0);         /* sub w12, wzr, w15 */
            put(e, 0x2a000000u | (HV_SCR2 << 16) | (HV_SCR0 << 5) | HV_SCR0);     /* orr w12, w12, w15 */
            put(e, 0x531f7c00u | (HV_SCR0 << 5) | HV_SCR0);                       /* lsr w12, w12, #31 (!!fiq) */
            put(e, 0x53196000u | (HV_SCR1 << 5) | HV_SCR1);                       /* lsl w13, w13, #7 */
            put(e, 0x2a000000u | (HV_SCR0 << 16) | (6u << 10) | (HV_SCR1 << 5) | (uint32_t)dst); /* orr wdst, w13, w12, lsl #6 */
            if (dst != rt) put(e, STR_X(dst, HV_HOST_CPU, slot_of(rt)));
        }
        return 1;
    case SR(3, 0, 12, 0, 0): /* VBAR_EL1 (writes clear low 11 bits) */
        if (!el1) return 0;
        if (read) put_load_field(e, rt, HV_CPU_VBAR_EL1);
        else if (rt == 31) put_store_field(e, 31, HV_CPU_VBAR_EL1);
        else {
            rc_flush_all(e);
            uint8_t s = 15;
            spill(e, &s, 1);
            int r = rt;
            if (is_stolen(rt)) {
                put(e, LDR_X(s, HV_HOST_CPU, slot_of(rt)));
                r = s;
            }
            put(e, 0x9275d000u | (uint32_t)r << 5 | s); /* and s, r, #~0x7ff */
            put(e, STR_X(s, HV_HOST_CPU, HV_CPU_VBAR_EL1));
            unspill(e, &s, 1);
        }
        return 1;
    case SR(3, 0, 14, 1, 0): /* CNTKCTL_EL1 (also mirrors EL0 enables in el0_cnt) */
        if (!el1) return 0;
        if (read) put_load_field(e, rt, HV_CPU_CNTKCTL_EL1);
        else {
            put_store_field(e, rt, HV_CPU_CNTKCTL_EL1);
            if (rt == 31) {
                put(e, 0xb9000000u | (HV_CPU_EL0_CNT / 4) << 10 | HV_HOST_CPU << 5 | 31u);
            } else {
                rc_flush_all(e);
                uint8_t s = 15;
                spill(e, &s, 1);
                int r = rt;
                if (is_stolen(rt)) {
                    put(e, LDR_X(s, HV_HOST_CPU, slot_of(rt)));
                    r = s;
                }
                put(e, 0x12000400u | (uint32_t)r << 5 | s); /* and w15, wR, #3 */
                put(e, 0xb9000000u | (HV_CPU_EL0_CNT / 4) << 10 | HV_HOST_CPU << 5 | s);
                unspill(e, &s, 1);
            }
        }
        return 1;
    case SR(3, 3, 14, 3, 1): { /* CNTV_CTL_EL0: (ctl & 3) | (((ctl & 1) && now >= cval) ? 4 : 0), flagless */
        if (!read || !el1) return 0;
        static int cntv_type = -1;
        if (cntv_type < 0) cntv_type = *(volatile uint8_t *)(uintptr_t)COMMPAGE_TIMEBASE_TYPE;
        if (cntv_type == 0) return 0;
        if (rt == 31) return 1;
        rc_flush_all(e);
        int dst = is_stolen(rt) ? (int)HV_SCR0 : rt;
        if (cntv_type == 1) put(e, 0xd5033fdfu);
        put(e, (cntv_type == 1 ? 0xd53be040u : cntv_type == 2 ? 0xd53be0c0u : 0xd53cfac0u) | HV_SCR2);
        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_COMMPAGE_TB));
        put(e, LDR_X(HV_SCR0, HV_SCR0, 0));
        put(e, ADD_LSL(HV_SCR2, HV_SCR2, HV_SCR0, 0));
        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_CNTVOFF));
        put(e, SUB_X(HV_SCR2, HV_SCR2, HV_SCR0));                /* x15 = virtual now (a) */
        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_CNTV_CVAL));   /* x12 = cntv_cval (b) */
        put(e, SUB_X(HV_SCR1, HV_SCR2, HV_SCR0));                /* x13 = a - b (d) */
        put(e, 0xca000000u | (HV_SCR0 << 16) | (HV_SCR2 << 5) | HV_SCR2);     /* eor x15, x15, x12 (a ^ b) */
        put(e, 0x8a000000u | (HV_SCR0 << 16) | (HV_SCR2 << 5) | HV_SCR0);     /* and x12, x15, x12 ((a ^ b) & b) */
        put(e, 0x8a200000u | (HV_SCR2 << 16) | (HV_SCR1 << 5) | HV_SCR1);     /* bic x13, x13, x15 (d & ~(a ^ b)) */
        put(e, 0xaa000000u | (HV_SCR1 << 16) | (HV_SCR0 << 5) | HV_SCR0);     /* orr x12, x12, x13 (bit 63 = a < b) */
        put(e, UBFM_X(HV_SCR0, HV_SCR0, 63, 63));                             /* lsr x12, x12, #63 */
        put(e, 0x52800020u | HV_SCR2);                                        /* movz w15, #1 */
        put(e, 0x4b000000u | (HV_SCR0 << 16) | (HV_SCR2 << 5) | HV_SCR0);     /* sub w12, w15, w12 (w12 = a >= b) */
        put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_CNTV_CTL));
        put(e, 0x12000400u | (HV_SCR1 << 5) | HV_SCR1);                       /* and w13, w13, #3 */
        put(e, 0x0a000000u | (HV_SCR1 << 16) | (HV_SCR0 << 5) | HV_SCR0);     /* and w12, w12, w13 (enable & ge) */
        put(e, 0x2a000000u | (HV_SCR0 << 16) | (2u << 10) | (HV_SCR1 << 5) | (uint32_t)dst); /* orr wdst, w13, w12, lsl #2 */
        if (is_stolen(rt)) put(e, STR_X(dst, HV_HOST_CPU, slot_of(rt)));
        return 1;
    }
    case SR(3, 0, 1, 0, 0):  /* SCTLR_EL1 (writes use translate_msr_inline) */
    case SR(3, 0, 2, 0, 0):  /* TTBR0_EL1 (writes switch process) */
    case SR(3, 0, 2, 0, 1):  /* TTBR1_EL1 (writes use translate_msr_inline) */
    case SR(3, 0, 2, 0, 2):  /* TCR_EL1 (writes flush TLB) */
    case SR(3, 0, 10, 2, 0): /* MAIR_EL1 (writes flush TLB) */
    case SR(3, 0, 1, 0, 2):  /* CPACR_EL1 (writes change block FP flags) */
    case SR(3, 0, 0, 0, 5):  /* MPIDR_EL1 */
    case SR(3, 3, 14, 3, 2): { /* CNTV_CVAL_EL0 (EL0 gated by CNTKCTL, writes arm timer) */
        if (!read || !el1) return 0;
        uint32_t off = reg == SR(3, 0, 1, 0, 0)  ? HV_CPU_SCTLR_EL1
                     : reg == SR(3, 0, 2, 0, 0)  ? HV_CPU_TTBR0_EL1
                     : reg == SR(3, 0, 2, 0, 1)  ? HV_CPU_TTBR1_EL1
                     : reg == SR(3, 0, 2, 0, 2)  ? HV_CPU_TCR_EL1
                     : reg == SR(3, 0, 10, 2, 0) ? HV_CPU_MAIR_EL1
                     : reg == SR(3, 0, 1, 0, 2)  ? HV_CPU_CPACR_EL1
                     : reg == SR(3, 0, 0, 0, 5)  ? HV_CPU_MPIDR
                                                 : HV_CPU_CNTV_CVAL;
        put_load_field(e, rt, off);
        return 1;
    }
    case SR(3, 0, 0, 0, 0): /* MIDR_EL1 */
        if (!read || !el1) return 0;
        put_const_to(e, rt, HV_MIDR);
        return 1;
    case SR(2, 0, 1, 1, 4): /* OSLSR_EL1 */
        if (!read || !el1) return 0;
        put_const_to(e, rt, 0x8);
        return 1;
    case SR(3, 3, 0, 0, 7): /* DCZID_EL0 */
        if (!read) return 0;
        put_const_to(e, rt, 4);
        return 1;
    case SR(3, 3, 0, 0, 1): /* CTR_EL0 */
        if (!read) return 0;
        if (!el1) {
            rc_flush_all(e);
            put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_SCTLR_EL1));
            put(e, 0x36000000u | (15u << 19) | HV_SCR0); /* tbz x12, #15, ool (UCT) */
            put_ool(e, (Ool){.kind = OOL_MRS, .pc = pc, .insn = insn});
            uint32_t slow = e->nool - 1;
            put_const_to(e, rt, hv_ctr_el0());
            e->ool[slow].join = e->n;
        } else {
            put_const_to(e, rt, hv_ctr_el0());
        }
        return 1;
    case SR(3, 3, 14, 0, 0): /* CNTFRQ_EL0 */
        if (!read) return 0;
        if (!el1) {
            rc_flush_all(e);
            put(e, 0xb9400000u | (HV_CPU_EL0_CNT / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR0); /* ldr w12, [x14, #el0_cnt] */
            put(e, 0x34000000u | HV_SCR0);                                   /* cbz w12, ool */
            put_ool(e, (Ool){.kind = OOL_MRS, .pc = pc, .insn = insn});
            uint32_t slow = e->nool - 1;
            put_const_to(e, rt, HV_CNTFRQ);
            e->ool[slow].join = e->n;
        } else {
            put_const_to(e, rt, HV_CNTFRQ);
        }
        return 1;
    case SR(3, 0, 4, 2, 3): /* PAN: a block is translated for one PAN state (HV_BLOCK_PAN) and every write ends it */
        if (!read || !el1) return 0;
        put_const_to(e, rt, (e->flags & HV_BLOCK_PAN) ? HV_PSTATE_PAN : 0);
        return 1;
    case SR(3, 0, 4, 2, 4): /* UAO */
        if (!el1) return 0;
        put_pstate_bit(e, rt, 23, read);
        return 1;
    case SR(3, 0, 4, 1, 0): /* SP_EL0: only while it is banked (SPSel = 1) */
        if (!el1 || !spx) return 0;
        if (read) put_load_field(e, rt, HV_CPU_SP_EL0);
        else put_store_field(e, rt, HV_CPU_SP_EL0);
        return 1;
    case SR(3, 3, 4, 2, 1): /* DAIF: reads only; writes can unmask interrupts */
        if (!read || !el1) return 0;
        put_load_field(e, rt, HV_CPU_DAIF);
        return 1;
    case SR(3, 0, 4, 2, 0): /* SPSel */
        if (!read || !el1) return 0;
        put_const_to(e, rt, (uint64_t)spx);
        return 1;
    case SR(3, 0, 4, 2, 2): /* CurrentEL */
        if (!read || !el1) return 0;
        put_const_to(e, rt, 4);
        return 1;
    case SR(3, 3, 4, 2, 5): /* DIT: one bit of PSTATE, nothing depends on it here */
    case SR(3, 3, 4, 2, 6): /* SSBS */
        put_pstate_bit(e, rt, reg == SR(3, 3, 4, 2, 5) ? 24 : 12, read);
        return 1;
    default:
        break;
    }
    if (el1) {
        uint32_t op0 = reg >> 14, op1 = (reg >> 11) & 7, crn = (reg >> 7) & 15, crm = (reg >> 3) & 15;
        /* PAuth keys (CRn 2, CRm 1..3), Debug (op0 2: MDSCR/OSLSR handled above), PMU (op0 3, CRn 9), Apple impdef (op0 3, CRn 15). */
        int pauth = op0 == 3 && op1 == 0 && crn == 2 && crm >= 1 && crm <= 3;
        int debug = op0 == 2;
        int pmu = op0 == 3 && crn == 9;
        int impdef = op0 == 3 && crn == 15 && !e->m->log;
        if (pauth || debug || pmu || impdef) {
            if (read) put_const_to(e, rt, 0);
            return 1;
        }
    }
    return 0;
}

static int is_fp_insn(uint32_t insn) {
    uint32_t op0 = (insn >> 25) & 0xf;
    if ((op0 & 0x7) == 0x7) return 1;                        /* SIMD and FP data processing */
    if ((op0 & 0x5) == 0x4 && ((insn >> 26) & 1)) return 1;  /* SIMD and FP loads and stores */
    return 0;
}

/* Returns 1 if the instruction ends the block. */
static int translate_one(Emit *e, uint32_t insn, uint64_t pc) {
    /* One verified CSET in EL1: the helper lets the policy replace only the
       answer observed by selected account/activation/cloud processes. */
    if (insn == 0x1a9f07e8 && (e->flags & HV_BLOCK_EL1) && e->m->cpus[0] &&
        e->m->compat_match && e->m->compat_match(e->m->cpus[0], pc)) {
        e->tpl_ok = 0;
        rc_flush_all(e);
        put_helper(e, pc, insn, HV_OP_COMPAT);
        return 0;
    }
    HvInsnKind kind = e->cur_i < HV_MAX_BLOCK_INSNS ? (HvInsnKind)e->kind[e->cur_i] : hv_classify(insn);
    if ((e->flags & HV_BLOCK_FPOFF) && kind != HV_INSN_UNDEFINED && is_fp_insn(insn)) {
        rc_flush_all(e);
        put_helper(e, pc, insn, HV_OP_FPTRAP);
        return 1;
    }
    switch (kind) {
    case HV_INSN_COPY:
        if (insn == 0xd503201fu || (insn & 0xffffff3fu) == 0xd503241fu) return 0; /* elide NOP and BTI hints */
        translate_copy(e, insn);
        {
            uint32_t fields = e->cur_i < HV_MAX_BLOCK_INSNS ? e->gpr_fields[e->cur_i] : (uint32_t)hv_gpr_fields(insn);
            if (!fields) {
                if ((insn & 0x1c000000) == 0x10000000 || (insn & 0x0e000000) == 0x0a000000) {
                    memset(e->val_kind, 0, sizeof e->val_kind);
                    e->sp_derived_mask = (1u << 31) | (1u << 29);
                    e->win_ok_mask = 0;
                }
            } else if (fields & HV_FIELD_RD) {
                int rd = insn & 31;
                if ((insn & 0xbf800000u) == 0x91000000u) {
                    int rn = (insn >> 5) & 31;
                    int64_t imm = (int64_t)((insn >> 10) & 0xfff) << (((insn >> 22) & 1) ? 12 : 0);
                    if ((insn >> 30) & 1) imm = -imm;
                    if ((e->win_ok_mask >> rn) & 1u) {
                        int64_t nlo = (int64_t)e->win_ok_lo[rn] + imm;
                        int64_t nhi = (int64_t)e->win_ok_hi[rn] + imm;
                        if (nlo >= -16000 && nhi <= 16000) {
                            e->win_ok_lo[rd] = (int16_t)nlo;
                            e->win_ok_hi[rd] = (int16_t)nhi;
                            e->win_ok_deps[rd] = e->win_ok_deps[rn];
                            e->win_ok_kind[rd] = e->win_ok_kind[rn];
                            e->win_ok_mask |= 1u << rd;
                        } else {
                            e->win_ok_mask &= ~(1u << rd);
                        }
                    } else {
                        e->win_ok_mask &= ~(1u << rd);
                    }
                    if (rd < 31) {
                        if (rn < 31 && e->val_kind[rn] == 1) {
                            e->val_kind[rd] = 1;
                            e->val_addr[rd] = e->val_addr[rn] + (uint64_t)imm;
                        } else {
                            e->val_kind[rd] = 0;
                        }
                        if (rn < 31 && ((e->dispatch_mask >> rn) & 1u)) e->dispatch_mask |= 1u << rd;
                        else e->dispatch_mask &= ~(1u << rd);
                        if ((e->sp_derived_mask >> rn) & 1u) e->sp_derived_mask |= 1u << rd;
                        else e->sp_derived_mask &= ~(1u << rd);
                    }
                } else if (rd < 31) {
                    if ((insn & 0xffe0ffe0u) == 0xaa0003e0u) {
                        int rm = (insn >> 16) & 31;
                        if (rm < 31) {
                            e->val_kind[rd] = e->val_kind[rm];
                            e->val_addr[rd] = e->val_addr[rm];
                            if ((e->dispatch_mask >> rm) & 1u) e->dispatch_mask |= 1u << rd;
                            else e->dispatch_mask &= ~(1u << rd);
                            if ((e->sp_derived_mask >> rm) & 1u) e->sp_derived_mask |= 1u << rd;
                            else e->sp_derived_mask &= ~(1u << rd);
                            if ((e->win_ok_mask >> rm) & 1u) {
                                e->win_ok_lo[rd] = e->win_ok_lo[rm];
                                e->win_ok_hi[rd] = e->win_ok_hi[rm];
                                e->win_ok_deps[rd] = e->win_ok_deps[rm];
                                e->win_ok_kind[rd] = e->win_ok_kind[rm];
                                e->win_ok_mask |= 1u << rd;
                            } else {
                                e->win_ok_mask &= ~(1u << rd);
                            }
                        } else {
                            e->val_kind[rd] = 0;
                            e->dispatch_mask &= ~(1u << rd);
                            e->sp_derived_mask &= ~(1u << rd);
                            e->win_ok_mask &= ~(1u << rd);
                        }
                    } else if (((insn & 0xff200000u) == 0x8b000000u || (insn & 0xffe00000u) == 0x8b200000u) &&
                               (((insn >> 16) & 31) != 31)) {
                        /* 64-bit ADD Xd, Xn, Rm (shifted/extended): switch/LLInt computed-goto target calc. */
                        e->val_kind[rd] = 0;
                        e->dispatch_mask |= 1u << rd;
                        e->sp_derived_mask &= ~(1u << rd);
                        e->win_ok_mask &= ~(1u << rd);
                    } else {
                        e->val_kind[rd] = 0;
                        e->dispatch_mask &= ~(1u << rd);
                        e->sp_derived_mask &= ~(1u << rd);
                        e->win_ok_mask &= ~(1u << rd);
                    }
                } else {
                    /* rd == 31 writes SP (not XZR) on ADD/SUB (imm/ext, S=0) and logical (imm, opc != 3). */
                    int rd_is_sp = ((insn & 0x3f800000u) == 0x11000000u) ||
                                   ((insn & 0x3fe00000u) == 0x0b200000u) ||
                                   ((insn & 0x1f800000u) == 0x12000000u && ((insn >> 29) & 3u) != 3u);
                    if (rd_is_sp) e->win_ok_mask &= ~(1u << 31);
                }
            }
        }
        return 0;
    case HV_INSN_PCREL:
        translate_pcrel(e, insn, pc);
        if ((insn & 31) < 31) {
            e->dispatch_mask &= ~(1u << (insn & 31));
            e->sp_derived_mask &= ~(1u << (insn & 31));
            e->win_ok_mask &= ~(1u << (insn & 31));
        }
        return 0;
    case HV_INSN_BRANCH:
        return translate_branch(e, insn, pc);
    case HV_INSN_BRANCH_REG:
        translate_branch_reg(e, insn, pc);
        if (!e->in_cold && e->cur_i < 64 && ((e->dead_after_mask >> e->cur_i) & 1ull)) {
            e->pin_win = 0;
            e->sp_derived_mask = (1u << 31) | (1u << 29);
            e->win_ok_mask = 0;
            memset(e->val_kind, 0, sizeof e->val_kind);
            return 0;
        }
        return 1;
    case HV_INSN_PAC:
        translate_pac(e, insn);
        return 0;
    case HV_INSN_PREFETCH:
        return 0;
    case HV_INSN_LOAD_LITERAL:
    case HV_INSN_MEMORY:
        e->win_proof_made_rn = -1;
        translate_mem(e, insn, pc);
        if (!e->in_cold) {
            HvMemOp op;
            if (get_memop(e, e->cur_i, insn, &op) == 0) {
                uint8_t nk = 0;
                uint64_t na = 0;
                if (op.kind == HV_MEM_LITERAL && !op.vec && op.size == 3 && !op.sign && op.rt < 31) {
                    nk = 2, na = pc + (uint64_t)op.imm;
                } else if ((op.kind == HV_MEM_SINGLE || op.kind == HV_MEM_LDRA) && op.load && !op.vec && op.size == 3 && !op.sign &&
                           op.rt < 31 && op.rn < 31 && e->val_kind[op.rn] == 1 &&
                           (op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST)) {
                    nk = 2, na = e->val_addr[op.rn] + (uint64_t)(op.mode == HV_ADDR_POST ? 0 : op.imm);
                }
                if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) {
                    if (op.rn < 31) {
                        if (e->val_kind[op.rn] == 1 && op.kind != HV_MEM_VEC_MULTI && op.kind != HV_MEM_VEC_SINGLE)
                            e->val_addr[op.rn] += (uint64_t)op.imm;
                        else e->val_kind[op.rn] = 0;
                    }
                    if (e->win_proof_made_rn != (int)op.rn) {
                        if (op.kind != HV_MEM_VEC_MULTI && op.kind != HV_MEM_VEC_SINGLE && ((e->win_ok_mask >> op.rn) & 1u)) {
                            int64_t nlo = (int64_t)e->win_ok_lo[op.rn] + op.imm;
                            int64_t nhi = (int64_t)e->win_ok_hi[op.rn] + op.imm;
                            if (nlo >= -16000 && nhi <= 16000) {
                                e->win_ok_lo[op.rn] = (int16_t)nlo;
                                e->win_ok_hi[op.rn] = (int16_t)nhi;
                            } else {
                                e->win_ok_mask &= ~(1u << op.rn);
                            }
                        } else {
                            e->win_ok_mask &= ~(1u << op.rn);
                        }
                    }
                }
                if (op.kind == HV_MEM_VEC_MULTI || op.kind == HV_MEM_VEC_SINGLE) {
                    if (op.rn < 31) e->val_kind[op.rn] = 0;
                    e->win_ok_mask &= ~(1u << op.rn);
                }
                if ((op.kind == HV_MEM_CAS || op.kind == HV_MEM_CASP || op.kind == HV_MEM_ATOMIC || op.kind == HV_MEM_EXCL) && op.rs < 31) {
                    e->val_kind[op.rs] = 0;
                    e->sp_derived_mask &= ~(1u << op.rs);
                    e->win_ok_mask &= ~(1u << op.rs);
                    if (op.kind == HV_MEM_CASP && op.rs + 1 < 31) {
                        e->val_kind[op.rs + 1] = 0;
                        e->sp_derived_mask &= ~(1u << (op.rs + 1));
                        e->win_ok_mask &= ~(1u << (op.rs + 1));
                    }
                }
                if ((op.load || op.kind == HV_MEM_CAS || op.kind == HV_MEM_CASP || op.kind == HV_MEM_ATOMIC) && !op.vec) {
                    if (op.rt < 31) {
                        e->val_kind[op.rt] = 0;
                        e->sp_derived_mask &= ~(1u << op.rt);
                        e->win_ok_mask &= ~(1u << op.rt);
                        if (op.kind == HV_MEM_SINGLE && op.load && op.size == 3 && !op.sign && op.mode == HV_ADDR_REG)
                            e->dispatch_mask |= 1u << op.rt;
                        else
                            e->dispatch_mask &= ~(1u << op.rt);
                    }
                    if (op.kind == HV_MEM_PAIR && op.rt2 < 31) {
                        e->val_kind[op.rt2] = 0;
                        e->dispatch_mask &= ~(1u << op.rt2);
                        e->sp_derived_mask &= ~(1u << op.rt2);
                        e->win_ok_mask &= ~(1u << op.rt2);
                    }
                    if (op.kind == HV_MEM_CASP && op.rt + 1 < 31) {
                        e->val_kind[op.rt + 1] = 0;
                        e->dispatch_mask &= ~(1u << (op.rt + 1));
                        e->sp_derived_mask &= ~(1u << (op.rt + 1));
                        e->win_ok_mask &= ~(1u << (op.rt + 1));
                    }
                }
                if (nk) e->val_kind[op.rt] = nk, e->val_addr[op.rt] = na;
            } else {
                memset(e->val_kind, 0, sizeof e->val_kind);
                e->dispatch_mask = 0;
                e->sp_derived_mask = (1u << 31) | (1u << 29);
                e->win_ok_mask = 0;
            }
        }
        return 0;
    case HV_INSN_SYSREG:
        if (translate_sysreg_inline(e, insn, pc)) {
            int read = (insn >> 21) & 1;
            int rt = insn & 31;
            if (read && rt < 31) {
                e->val_kind[rt] = 0;
                e->dispatch_mask &= ~(1u << rt);
                e->sp_derived_mask &= ~(1u << rt);
                e->win_ok_mask &= ~(1u << rt);
            }
            return 0;
        }
        memset(e->val_kind, 0, sizeof e->val_kind);
        e->dispatch_mask = 0;
        e->sp_derived_mask = (1u << 31) | (1u << 29);
        e->win_ok_mask = 0;
        rc_flush_all(e);
        if (((insn >> 21) & 1) && ((insn >> 19) & 3)) { /* MRS */
            put_helper(e, pc, insn, HV_OP_MRS);
            return 0;
        }
        {
            int r = translate_msr_inline(e, insn, pc);
            if (r) return r - 1; /* 1: carries on, 2: the block ended */
        }
        put_helper(e, pc, insn, HV_OP_MSR); /* state blocks depend on may change */
        if (((insn >> 19) & 3) == 0 && (e->flags & HV_BLOCK_EL1)) {
            /* MSR SPSel/PAN, #imm at EL1: the flags of the next block are known, so
               go to it through that flags' indirect-branch cache instead of the dispatcher. */
            uint32_t op1 = (insn >> 16) & 7, op2 = (insn >> 5) & 7, imm = (insn >> 8) & 1;
            uint32_t bit = op1 == 0 && op2 == 5 ? HV_BLOCK_SPX : op1 == 0 && op2 == 4 ? HV_BLOCK_PAN : 0;
            if (bit) {
                uint32_t flags = e->flags;
                put_va_lit(e, 15, pc + 4);
                e->flags = imm ? flags | bit : flags & ~bit;
                put_ijc_jump(e, 1);
                e->flags = flags;
                return 1;
            }
        }
        {
            /* Writes blocks are translated against (the flags: FP enable, PAN,
               SPSel) or that change translation leave for the dispatcher. The
               rest carry on: DAIF writes inside the block (the helper asks to
               leave if an interrupt is now due), others through a chainable exit,
               which still notices exit_req. */
            uint32_t reg = (insn >> 5) & 0xffff;
#define SR(op0, op1, crn, crm, op2) ((op0) << 14 | (op1) << 11 | (crn) << 7 | (crm) << 3 | (op2))
            int imm_form = ((insn >> 19) & 3) == 0;
            uint32_t field = ((insn >> 16) & 7) << 3 | ((insn >> 5) & 7);
            if ((imm_form && (field == 036 || field == 037)) || (!imm_form && reg == SR(3, 3, 4, 2, 1))) {
                /* An interrupt this let through is taken before the next instruction. */
                put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR0); /* ldr w12, [x14, #exit_req] */
                put(e, 0x35000000u | HV_SCR0);                                   /* cbnz w12, out of line */
                put_ool(e, (Ool){.kind = OOL_EXIT, .pc = pc + 4, .plain = 3});
                return 0;
            }
            if (!imm_form && reg == SR(3, 0, 4, 2, 0) && (e->flags & HV_BLOCK_EL1) && !e->no_ijc) {
                /* MSR SPSel, Xt at EL1: bit 0 of Xt picks the next block's flags, so pick the
                   cache at run time (the immediate form knows it now). */
                int rt = insn & 0x1f, r = rt;
                if (rt != 31 && is_stolen(rt)) {
                    put(e, LDR_X(15, HV_HOST_CPU, slot_of(rt)));
                    r = 15;
                }
                uint32_t flags = e->flags, to_set = 0;
                if (rt != 31) {
                    to_set = e->n;
                    put(e, 0x37000000u | (uint32_t)r); /* tbnz xr, #0, set (patched below) */
                }
                for (int set = 0; set < (rt == 31 ? 1 : 2); set++) {
                    if (set) patch_branch(&e->w[to_set], (int64_t)e->n - to_set);
                    put_va_lit(e, 15, pc + 4);
                    e->flags = set ? flags | HV_BLOCK_SPX : flags & ~HV_BLOCK_SPX;
                    put_ijc_jump(e, 1);
                    e->flags = flags;
                }
                return 1;
            }
            /* TTBR0 (a process switch) and SCTLR carry on too: the indirect-branch
               cache reads the new salt at run time, and a change that matters to
               chained exits sets exit_req. */
            if (!imm_form && reg != SR(3, 0, 1, 0, 2) && reg != SR(3, 0, 4, 2, 3) && reg != SR(3, 0, 4, 2, 0) &&
                reg != SR(3, 0, 2, 0, 1) && reg != SR(3, 0, 2, 0, 2) && !e->no_ijc) {
                put_branch_exit(e, pc + 4, 0);
                return 1;
            }
#undef SR
        }
        put_exit(e, pc + 4);
        return 1;
    case HV_INSN_SYS: {
        memset(e->val_kind, 0, sizeof e->val_kind);
        e->win_ok_mask = 0;
        rc_flush_all(e);
        uint32_t crn = (insn >> 12) & 0xf, crm = (insn >> 8) & 0xf, op1 = (insn >> 16) & 7, op2 = (insn >> 5) & 7;
        /* Data-cache maintenance by VA or set/way: memory here is coherent, so
           there is nothing to do. DC ZVA writes memory and AT translates, so
           those still go to the helper. */
        int dc_zva = op1 == 3 && crm == 4 && op2 == 1;
        int at = crm == 8 || crm == 9;
        if (crn == 7 && crm != 1 && crm != 5 && !dc_zva && !at) return 0;
        if (dc_zva && !e->slow_mem && host_zva_is_64()) {
            translate_dc_zva(e, insn, pc);
            return 0;
        }
        if (crn == 7 && op1 == 3 && crm == 5 && op2 == 1 && !hv_ic_ivau_drops()) return 0; /* IC IVAU: nothing to do, see there */
        if (crn == 7 && op1 == 0 && (crm == 1 || crm == 5) && op2 == 0 && (e->flags & HV_BLOCK_EL1)) {
            static int ic_flush = -1;
            if (ic_flush < 0) ic_flush = getenv("HV_IC_FLUSH") != NULL;
            if (!ic_flush) return 0; /* EL1 IC IALLU/IALLUIS: coherent by write-tracking (unless HV_IC_FLUSH) */
        }
        if (crn == 7 && op1 == 3 && crm == 5 && op2 == 1 && (e->flags & HV_BLOCK_EL1) && !e->slow_mem && e->m->main_ram) {
            translate_ic_ivau(e, insn, pc);
            return 0;
        }
        put_helper(e, pc, insn, HV_OP_SYS);
        /* DC and AT continue, and so does IC IVAU: invalidating code sets exit_req,
           so the block leaves at its next exit if it mattered. So do TLBIs: the
           helper leaves itself when one may cover the page this block runs from
           (see hv_helper). IC IALLU leaves. */
        if (crn == 7 && ((crm != 1 && crm != 5) || (op1 == 3 && crm == 5 && op2 == 1))) return 0;
        static int tlbi_leaves = -1; /* HV_TLBI_LEAVES: every TLBI ends its block, as before */
        if (tlbi_leaves < 0) tlbi_leaves = getenv("HV_TLBI_LEAVES") != NULL;
        if (crn == 8 && !e->no_ijc && !tlbi_leaves) return 0;
        put_exit(e, pc + 4);
        return 1;
    }
    case HV_INSN_BARRIER: {
        uint32_t op2 = (insn >> 5) & 7;
        if (op2 == 2) {
            /* CLREX: clear the guest's exclusive monitor address inline without a helper round-trip. */
            e->rc_guest[2] = -1;
            e->pin_grp = -1;
            put(e, 0x9280000fu);                      /* movn x15, #0 (~0ull) */
            put(e, STR_X(15, HV_HOST_CPU, HV_CPU_EXCL_ADDR));
            return 0;
        }
        if (op2 == 6) { /* ISB: later instructions must see earlier system register writes */
            /* Writes that change how blocks are translated already left. What is
               left to synchronise is code invalidation, which sets exit_req: the
               chainable exit checks it. */
            rc_flush_all(e);
            if (e->no_ijc) put_exit(e, pc + 4);
            else put_branch_exit(e, pc + 4, 0);
            return 1;
        }
        put(e, insn); /* DSB, DMB, SB */
        return 0;
    }
    case HV_INSN_WAIT:
        rc_flush_all(e);
        if (((insn >> 5) & 7) == 3) put_helper(e, pc, insn, HV_OP_WFI);
        else { /* WFE: waiting for another CPU; the helper waits for the monitored word, then the block goes on */
            put_helper(e, pc, insn, HV_OP_WFE);
            if (e->no_ijc) put_exit(e, pc + 4);
            else put_branch_exit(e, pc + 4, 0); /* checks exit_req: the wait may have ended for a request */
            return 1;
        }
        put_exit(e, pc + 4);
        return 1;
    case HV_INSN_EXCEPTION:
        memset(e->val_kind, 0, sizeof e->val_kind);
        rc_flush_all(e);
        if ((insn & 0xffe0001f) == 0xd4000002 && (e->flags & HV_BLOCK_EL1)) {
            /* Inline vmapple PAC HVCs (0xc1000000, 0xc1000002..0xc1000006, called by XNU on every context switch):
               all are no-ops returning 0 in x0, avoiding a full 1 KB SIMD save/restore into hv_helper. */
            static int psci_log = -1;
            if (psci_log < 0) psci_log = getenv("HV_PSCI_LOG") != NULL;
            if (!e->m->log && !psci_log && !e->in_cold) {
                put(e, 0x52b82000u | HV_SCR0);                                        /* movz w12, #0xc100, lsl #16 */
                put(e, 0x4b000000u | (HV_SCR0 << 16) | (0u << 5) | HV_SCR0);          /* sub  w12, w0, w12 */
                put(e, 0x53037c00u | (HV_SCR0 << 5) | HV_SCR1);                       /* lsr  w13, w12, #3 */
                put(e, 0x35000000u | HV_SCR1);                                        /* cbnz w13, ool_exc */
                put_ool(e, (Ool){.kind = OOL_EXC, .pc = pc, .insn = insn});
                uint32_t o1 = e->nool - 1;
                put(e, 0x52800fa0u | HV_SCR1);                                        /* movz w13, #0x7d (bits 0,2,3,4,5,6) */
                put(e, 0x1ac02400u | (HV_SCR0 << 16) | (HV_SCR1 << 5) | HV_SCR1);     /* lsrv w13, w13, w12 */
                put(e, 0x36000000u | HV_SCR1);                                        /* tbz  w13, #0, ool_exc */
                put_ool(e, (Ool){.kind = OOL_EXC, .pc = pc, .insn = insn});
                uint32_t o2 = e->nool - 1;
                put(e, 0xd2800000u); /* movz x0, #0 */
                e->ool[o1].join = e->ool[o2].join = e->n;
                return 0;
            }
            put_helper(e, pc, insn, HV_OP_EXCEPTION);
            return 0; /* HVC returns like a call */
        }
        put_helper(e, pc, insn, HV_OP_EXCEPTION);
        put_exit(e, pc + 4);
        return 1;
    case HV_INSN_ERET:
        rc_flush_all(e);
        put_helper(e, pc, insn, HV_OP_ERET);
        put_exit(e, pc + 4);
        return 1;
    case HV_INSN_UNDEFINED:
        rc_flush_all(e);
        put_helper(e, pc, insn, HV_OP_UNDEF);
        put_exit(e, pc + 4);
        return 1;
    }
    return 1;
}

static void patch_branch(uint32_t *w, int64_t off) {
    uint32_t op = *w;
    if ((op & 0x7c000000) == B_OP) *w = (op & 0xfc000000) | (off & 0x3ffffff);
    else if ((op & 0x7e000000) == 0x36000000) *w = (op & ~(0x3fffu << 5)) | (uint32_t)(off & 0x3fff) << 5;
    else *w = (op & ~(0x7ffffu << 5)) | (uint32_t)(off & 0x7ffff) << 5; /* B.cond, CBZ, LDR literal */
}

/* The branch at `at` (in hot or cold) to the next cold word. Hot TBZ and TBNZ reach only 32 KB,
   so they go through one word at the end of the hot part. */
static uint32_t link_site(Emit *e, uint32_t at, int from_cold) {
    if (!from_cold && !e->flat && (e->hot[at] & 0x7e000000) == 0x36000000) {
        uint32_t v = e->other_n++;
        if (v >= MAX_WORDS || (int64_t)v - at >= 8192) e->overflow = 1;
        else e->hot[v] = B_OP;
        patch_branch(&e->hot[at], (int64_t)v - at);
        at = v;
    } else if ((from_cold || e->flat) && ((e->flat ? e->hot[at] : e->cold[at]) & 0x7e000000) == 0x36000000) {
        if ((int64_t)e->n - at >= 8192 || (int64_t)e->n - at < -8192) e->overflow = 1;
    }
    link_here(e, at, from_cold);
    return at;
}

/* A load's or store's slow path as data for hv_slow_thunk, which checks exactly, refills the TLB or calls the helper:
     [mov x6, address]; adr x15, data; b island
     data: .word insn; .word op | flags << 8 | recheck << 19 | (join - after the check) << 20 | (join - retry) << 25
           .quad pc >> 2 | (data - join, in words) << 46                                                             */
static int slow_stub(Emit *e, const Ool *o) {
    uint8_t r[4];
    if ((o->cold && o->retry_hot) || !compact(e) || o->t != (int)HV_SCR1 || o->u != (int)HV_SCR2 || o->addr == (int)HV_SCR1 || o->addr == (int)HV_SCR2 || need_spill(o->restore, o->nrestore, r) ||
        o->flags >= 1u << 11 || e->nback >= MAX_OOL) return 0;
    uint32_t after = o->join - (o->at + 1), retry = o->join - o->retry;
    if (after >= 32 || retry >= 128) return 0;
    link_site(e, o->at, o->cold);
    if (o->has_at2) link_site(e, o->at2, o->cold);
    if (o->addr != (int)HV_SCR0) put(e, MOV_X(HV_SCR0, o->addr));
    put(e, 0x10000000u | 2u << 5 | 15); /* adr x15, .+8 */
    put_island(e, ISLAND_SLOW);
    put(e, o->insn);
    put(e, (HV_OP_MEM | (o->sp_tlb ? 0x80u : 0u)) | o->flags << 8 | (o->recheck ? 1u << 19 : 0) | after << 20 | retry << 25);
    put(e, (uint32_t)(o->pc >> 2));
    e->back[e->nback].at = e->n, e->back[e->nback].join = o->join, e->back[e->nback++].cold = o->cold;
    put(e, (uint32_t)(o->pc >> 34) & 0x3fff); /* and the distance, when it is known (hv_translate_place) */
    return 1;
}

/* Written in the cold part; branches back to hot or to a cold fallback copy according to o->cold. */
static void emit_ool(Emit *e) {
    for (uint32_t i = 0; i < e->nool; i++) {
        Ool *o = &e->ool[i];
        if (o->kind == OOL_SLOW && slow_stub(e, o)) continue;
        int refill = o->kind == OOL_SLOW && o->rflags;
        uint32_t retry = o->retry;
        if (refill && !e->flat && (!o->cold || o->retry_hot)) { /* the refill's way back counts words, so a word near it to go on from */
            retry = e->n;
            if (o->reload_win) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, o->reload_win == 3 ? HV_CPU_WIN2_BASE : o->reload_win == 2 ? HV_CPU_KWIN_BASE : ((hv_window_enabled() == 1 || hv_window_enabled() == 3) ? HV_CPU_SWIN_BASE : HV_CPU_WIN_BASE)));
            put(e, B_OP);
            plink(e, e->n - 1, 1, o->retry, 0);
        }
        uint32_t site_at = link_site(e, o->at, o->cold);
        if (o->has_at2) link_site(e, o->at2, o->cold);
        if (o->recheck) { /* the fast check refuses a page's last 15/16 bytes: check exactly, and go back if it fits */
            int store = o->flags & 1, el_idx = (o->flags >> 1) & 3;
            int32_t tlb = put_tlb_slot(e, o->t, o->u, o->addr, el_idx);
            put(e, LDP_X_S(o->u, o->t, o->t, tlb)); /* u = tag, t = addend */
            uint32_t skip_recheck = 0;
            if (store) {
                skip_recheck = e->n;
                put(e, TBZ_X(o->u, 0)); /* RO / code-protected / empty cannot pass store recheck */
            } else {
                put(e, ORR_X_IMM1(o->u, o->u)); /* normalize RO tag (page_va - 16) -> page_va - 15 */
            }
            put(e, SUB_X(o->u, o->addr, o->u));
            if ((int64_t)o->bytes - 1 - HV_TLB_ADJ != 0)
                put_add_imm(e, o->u, o->u, (int64_t)o->bytes - 1 - HV_TLB_ADJ);
            put(e, UBFM_X(o->u, o->u, HV_TLB_PAGE_BITS, 63));
            put(e, CBZ_X(o->u));
            plink(e, e->n - 1, 1, o->at + 1, o->cold);
            if (store) patch_branch(&e->w[skip_recheck], (int64_t)e->n - skip_recheck);
        }
        if (o->kind == OOL_GROUP) {
            Group *g = &e->grp[o->pc];
            if (g->win && !g->win_reloaded && compact(e) && !e->flat && !hv_knob[HV_K_TEST3] && !o->cold) {
                int w2s = (g->win == 1) ? hv_window_win2_shift() : 0;
                int w2s_b = (g->win == 1 || g->win == 3) ? hv_window_win2_shift() : 0;
                uint32_t wb_off = (g->win == 2) ? HV_CPU_KWIN_BASE : (g->win == 3) ? HV_CPU_WIN2_BASE : HV_CPU_WIN_BASE;
                int g_el_idx = (g->win == 2) ? ((e->flags & HV_BLOCK_PAN) ? 2 : 1) : 0;
                int g_restore_win = (g->first < HV_MAX_BLOCK_INSNS && e->win_live_after[g->first]);
                uint32_t g_hit_b[5];
                int g_nhit_b = 0;
                if (g->win == 3 && w2s_b && o->addr != (int)HV_SCR1 && o->addr != (int)HV_SCR2) {
                    /* win2-first group missed win2a: try win2b before win1/swin/SW-TLB. */
                    put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2B_TAG));
                    put(e, EOR_LSR(HV_SCR2, HV_SCR2, o->addr, w2s_b));
                    uint32_t w2b_miss = e->n;
                    put(e, CBNZ_X(HV_SCR2));
                    g_hit_b[g_nhit_b++] = e->n;
                    put(e, B_OP);
                    link_here(e, w2b_miss, 1);
                }
                if (g->win == 3 && o->addr != (int)HV_SCR1 && o->addr != (int)HV_SCR2) {
                    /* win2-first JSC JIT group missed win2: try primary EL0 win1 before swin/SW-TLB. */
                    put_win_check(e, HV_SCR2, o->addr, hv_window_enabled());
                    uint32_t w1_miss = e->n;
                    put(e, CBNZ_X(HV_SCR2));
                    put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_WIN_BASE));
                    g_hit_b[g_nhit_b++] = e->n;
                    put(e, B_OP);
                    link_here(e, w1_miss, 1);
                }
                uint32_t g_sw_m2 = ~0u;
                if ((g->win == 1 || g->win == 3) && !g->store && g->base != 31 && g->base != 29 &&
                    hv_window_enabled() == 2 && o->addr != (int)HV_SCR1 && o->addr != (int)HV_SCR2) {
                    /* Global RO shared-dyld window (m->swin, [6, 14 GB)) checked BEFORE win2: skip SP/FP groups. */
                    uint32_t sw_m1;
                    put_swin_mask_check(e, o->addr, &sw_m1, &g_sw_m2);
                    put(e, LDR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_SWIN_BASE));
                    g_hit_b[g_nhit_b++] = e->n;
                    put(e, B_OP);
                    link_here(e, sw_m1, 1);
                }
                if (w2s && o->addr != (int)HV_SCR1 && o->addr != (int)HV_SCR2) {
                    /* Dynamic secondary EL0 heap window (HV_WIN2 win2a, then win2b). */
                    put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2_TAG));
                    put(e, EOR_LSR(HV_SCR2, HV_SCR2, o->addr, w2s));
                    uint32_t w2_miss = e->n;
                    put(e, CBNZ_X(HV_SCR2));
                    g_hit_b[g_nhit_b++] = e->n;
                    put(e, B_OP);
                    link_here(e, w2_miss, 1);

                    put(e, LDP_X(HV_SCR2, HV_SCR1, HV_HOST_CPU, HV_CPU_WIN2B_TAG));
                    put(e, EOR_LSR(HV_SCR2, HV_SCR2, o->addr, w2s));
                    uint32_t w2b_miss = e->n;
                    put(e, CBNZ_X(HV_SCR2));
                    g_hit_b[g_nhit_b++] = e->n;
                    put(e, B_OP);
                    link_here(e, w2b_miss, 1);
                }
                if (g_sw_m2 != ~0u) link_here(e, g_sw_m2, 1);
                /* Out-of-window group (e.g. 64-512 GB EL0 heap or out-of-kwin EL1 region): check the software
                   TLB once for the whole span, refill via ISLAND_GREFILL on a cold same-page miss (avoiding
                   HV_EXIT_NOGROUP exit storms), and share ONE g_win_hit rejoin tail with win2/swin/win1. */
                int64_t len = g->hi - g->lo;
                if (!g->has_align && len <= (1ll << HV_TLB_PAGE_BITS) - HV_TLB_ADJ - 2) {
                    uint32_t tlb_retry = e->n;
                    int32_t gtlb = put_tlb_slot(e, HV_SCR1, HV_SCR2, o->addr, g_el_idx);
                    put(e, LDP_X_S(HV_SCR2, HV_SCR1, HV_SCR1, gtlb));
                    uint32_t to_copy1 = ~0u;
                    if (g->store) {
                        to_copy1 = e->n;
                        put(e, TBZ_X(HV_SCR2, 0));
                    }
                    put(e, SUB_X(HV_SCR2, o->addr, HV_SCR2));
                    if (len > HV_TLB_ADJ + 1) put_add_imm(e, HV_SCR2, HV_SCR2, len - 1 - HV_TLB_ADJ);
                    put(e, UBFM_X(HV_SCR2, HV_SCR2, HV_TLB_PAGE_BITS, 63));
                    uint32_t to_copy2 = e->n;
                    put(e, CBNZ_X(HV_SCR2));
                    uint32_t g_win_hit = e->n;
                    for (int hb = 0; hb < g_nhit_b; hb++) plink(e, g_hit_b[hb], 1, g_win_hit, 1);
                    if (g->has_slot) put(e, STR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_GADDEND + 8 * g->slot));
                    put(e, ADD_LSL(HV_SCR2, o->addr, HV_SCR1, 0));
                    if (g_restore_win) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, wb_off));
                    put(e, B_OP);
                    plink(e, e->n - 1, 1, o->join, 0);
                    if (to_copy1 != ~0u) link_here(e, to_copy1, 1);
                    link_here(e, to_copy2, 1);
                    int64_t check_len = (len > HV_TLB_ADJ + 1 ? len : HV_TLB_ADJ + 1) + (!g->store ? 1 : 0);
                    put(e, UBFM_X(HV_SCR1, o->addr, 0, HV_TLB_PAGE_BITS - 1));
                    put_add_imm(e, HV_SCR1, HV_SCR1, check_len - 1);
                    put(e, 0x36000000u | (HV_TLB_PAGE_BITS << 19) | (2u << 5) | HV_SCR1); /* tbz x13, #14, .+8 */
                    put(e, B_OP);
                    plink(e, e->n - 1, 1, g->copy_at, 1);
                    if (o->addr == (int)HV_SCR0) put(e, STR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_SPILL(0)));
                    else put(e, MOV_X(HV_SCR0, o->addr));
                    put(e, 0x10000000u | (2u << 5) | HV_SCR1); /* adr x13, .+8 */
                    put_island(e, ISLAND_GREFILL);
                    uint32_t gflags = (uint32_t)(g->store ? 1 : 0) | ((uint32_t)g_el_idx << 1);
                    put(e, (1u << 9) | gflags);
                    if (o->addr == (int)HV_SCR0) {
                        uint32_t to_reload = e->n;
                        put(e, B_OP);
                        put(e, B_OP);
                        plink(e, e->n - 1, 1, g->copy_at, 1);
                        link_here(e, to_reload, 1);
                        put(e, LDR_X(HV_SCR0, HV_HOST_CPU, HV_CPU_SPILL(0)));
                        put(e, B_OP);
                        plink(e, e->n - 1, 1, tlb_retry, 1);
                    } else {
                        put(e, B_OP);
                        plink(e, e->n - 1, 1, tlb_retry, 1);
                        put(e, B_OP);
                        plink(e, e->n - 1, 1, g->copy_at, 1);
                    }
                    continue;
                }
                if (g_nhit_b > 0) {
                    uint32_t to_fallback = e->n;
                    put(e, B_OP);
                    uint32_t g_win_hit = e->n;
                    for (int hb = 0; hb < g_nhit_b; hb++) plink(e, g_hit_b[hb], 1, g_win_hit, 1);
                    if (g->has_slot) put(e, STR_X(HV_SCR1, HV_HOST_CPU, HV_CPU_GADDEND + 8 * g->slot));
                    put(e, ADD_LSL(HV_SCR2, o->addr, HV_SCR1, 0));
                    if (g_restore_win) put(e, LDR_X(HV_SCR1, HV_HOST_CPU, wb_off));
                    put(e, B_OP);
                    plink(e, e->n - 1, 1, o->join, 0);
                    link_here(e, to_fallback, 1);
                }
            }
            if (!g->win && compact(e) && !e->flat && !hv_knob[HV_K_TEST3] && !o->cold) {
                int64_t len = g->hi - g->lo;
                /* RO read groups add +16 instead of +15, so guard against retrying when off + check_len == 16 KB. */
                int64_t check_len = (len > HV_TLB_ADJ + 1 ? len : HV_TLB_ADJ + 1) + (!g->store ? 1 : 0);
                put(e, UBFM_X(HV_SCR1, o->addr, 0, HV_TLB_PAGE_BITS - 1));
                put_add_imm(e, HV_SCR1, HV_SCR1, check_len - 1);
                put(e, 0x36000000u | (HV_TLB_PAGE_BITS << 19) | (2u << 5) | HV_SCR1); /* tbz x13, #14, .+8 */
                put(e, B_OP);
                plink(e, e->n - 1, 1, g->copy_at, 1);
                if (o->addr != (int)HV_SCR0) put(e, MOV_X(HV_SCR0, o->addr));
                put(e, 0x10000000u | (2u << 5) | HV_SCR1); /* adr x13, .+8 */
                put_island(e, ISLAND_GREFILL);
                put(e, (1u << 9) | o->flags);
                put(e, B_OP);
                plink(e, e->n - 1, 1, o->retry, 0);
                put(e, B_OP);
                plink(e, e->n - 1, 1, g->copy_at, 1);
                continue;
            }
            unspill(e, o->restore, o->nrestore);
            put(e, B_OP);
            plink(e, e->n - 1, 1, g->copy_at, !e->flat);
            continue;
        }
        if (refill) {
            /* A TLB miss: hv_helper_thunk tries the light refill first (x13 = the
               address; x13 is never a guest register) and, if it filled the TLB,
               comes back to run the access again; else it is the usual helper. */
            put(e, MOV_X(HV_SCR1, o->addr));
            unspill(e, o->restore, o->nrestore);
            put_helper_refill(e, o->pc, o->insn, o->rflags, retry, o->sp_tlb);
            put(e, B_OP);
            plink(e, e->n - 1, 1, o->join, o->cold);
            continue;
        }
        unspill(e, o->restore, o->nrestore);
        if (o->kind == OOL_EXIT) {
            e->cur_pc = o->site;
            if (o->plain == 3) {
                /* Unchainable exit (e.g. MSR DAIF unmasking a pending interrupt): must always reach the dispatcher. */
                put_exit(e, o->pc);
            } else {
                put_branch_exit(e, o->pc, o->plain); /* branches */
                /* With nothing to do on the way, chaining can take the hot part's own branch there:
                   a taken branch that goes where it means to, like the guest's, in place of two. */
                if (!o->cold && e->site_direct && !o->nrestore && (e->flat || (e->hot[site_at] & 0x7e000000) != 0x36000000)) {
                    e->site[e->nsite - 1].has_cond = 1;
                    e->site[e->nsite - 1].cond_at = site_at;
                }
            }
        } else if (o->kind == OOL_MSR) {
            put_helper(e, o->pc, o->insn, HV_OP_MSR);
            if (o->plain == 1) {
                put(e, B_OP);
                plink(e, e->n - 1, 1, o->join, o->cold);
            } else {
                put_exit(e, o->pc + 4);
            }
        } else {
            uint32_t op = o->kind == OOL_SYS ? HV_OP_SYS
                        : o->kind == OOL_MRS ? HV_OP_MRS
                        : o->kind == OOL_EXC ? HV_OP_EXCEPTION
                                             : HV_OP_MEM;
            put_helper(e, o->pc, o->insn, op);
            put(e, B_OP);
            plink(e, e->n - 1, 1, o->join, o->cold);
        }
    }
}

/* Find the groups (see Group) in the instructions a block may hold. Only
   instructions whose effect on general registers is plain are walked through:
   ALU and SIMD (writing at most Rd), PC-relative, PAC, prefetches and other
   loads and stores; anything else ends every group. */
static int group_op(const HvMemOp *op, int win_el0) {
    int ordered_base = win_el0 && op->kind == HV_MEM_ORDERED && op->mode == HV_ADDR_BASE;
    int ok_kind = op->kind == HV_MEM_SINGLE || op->kind == HV_MEM_PAIR || op->kind == HV_MEM_LDRA ||
                  (op->kind == HV_MEM_ORDERED && op->mode == HV_ADDR_OFFSET) || ordered_base;
    if (!(ok_kind && (!op->align || ordered_base) && !op->unpriv && op->bytes <= 64))
        return 0;
    if (op->mode == HV_ADDR_OFFSET || ordered_base) return 1;
    return (op->mode == HV_ADDR_PRE || op->mode == HV_ADDR_POST) && (op->rn == 31 || !is_stolen(op->rn));
}

/* 1 if `insn` is a plain single-register inline MRS/MSR that never traps or clobbers pin_grp when !is_stolen(rt). */
static int is_group_safe_sysreg(uint32_t insn, uint32_t flags, int log) {
    if (log >= 3 || ((insn >> 19) & 3) == 0) return 0;
    int read = (insn >> 21) & 1;
    uint32_t reg = (insn >> 5) & 0xffff;
    int el1 = (flags & HV_BLOCK_EL1) != 0;
    int fp_ok = !(flags & HV_BLOCK_FPOFF);
    if (reg == (3u << 14 | 3u << 11 | 13u << 7 | 0u << 3 | 2u)) return 1;            /* TPIDR_EL0 */
    if (reg == (3u << 14 | 3u << 11 | 13u << 7 | 0u << 3 | 3u)) return read || el1;  /* TPIDRRO_EL0 */
    if (el1 && reg == (3u << 14 | 0u << 11 | 13u << 7 | 0u << 3 | 4u)) return 1;     /* TPIDR_EL1 */
    if (reg == (3u << 14 | 3u << 11 | 4u << 7 | 2u << 3 | 0u)) return 1;             /* NZCV */
    if (fp_ok && reg == (3u << 14 | 3u << 11 | 4u << 7 | 4u << 3 | 1u)) return 1;    /* FPSR */
    if (fp_ok && read && reg == (3u << 14 | 3u << 11 | 4u << 7 | 4u << 3 | 0u)) return 1; /* MRS FPCR */
    return 0;
}

static void pre_scan_merges(Emit *e, const uint32_t *code, uint32_t max, uint64_t va) {
    uint32_t clear_n = max < HV_MAX_BLOCK_INSNS ? max : HV_MAX_BLOCK_INSNS;
    e->nfwd = 0;
    e->sb_safe_end = 0;
    e->inline_b_mask = 0;
    e->dead_after_mask = 0;
    memset(e->is_merge, 0, clear_n);
    memset(e->is_loop_hdr, 0, clear_n);
    /* Backward branch targets (conditional and unconditional B) are loop headers: clear val_kind
       and pinned state there so ADRP/ADD base registers before a loop never hardcode iteration-0's
       TLB slot across a page boundary. */
    for (uint32_t i = 0; i < clear_n; i++) {
        if ((HvInsnKind)e->kind[i] != HV_INSN_BRANCH) continue;
        uint32_t insn = code[i];
        int64_t boff;
        if ((insn & 0xfc000000u) == 0x14000000u) {
            boff = sext(insn & 0x3ffffff, 26) << 2;
        } else {
            int cond = (insn & 0x7c000000) != 0x14000000 &&
                       ((insn & 0xff000000) != 0x54000000 || (insn & 0xf) < 14);
            if (!cond) continue;
            boff = (insn & 0xff000000u) == 0x54000000u ? (sext((insn >> 5) & 0x7ffff, 19) << 2)
                 : (insn & 0x7e000000u) == 0x36000000u ? (sext((insn >> 5) & 0x3fff, 14) << 2)
                                                       : (sext((insn >> 5) & 0x7ffff, 19) << 2);
        }
        if (boff <= 0) {
            int64_t ti = (int64_t)i + (boff >> 2);
            if (ti >= 0 && ti <= (int64_t)i) e->is_loop_hdr[(uint32_t)ti] = 1;
        }
    }
    if (!superblocks() || e->no_ijc || !e->m->chain || e->m->trace) return;
    uint32_t safe = 0;
    uint64_t cond_fwd = 0;
    for (; safe < clear_n; safe++) {
        uint64_t pc = va + 4ull * safe;
        if (safe > 0 && (pc == e->m->stop_pc || pc == e->m->stop_pc2)) break;
        uint32_t insn = code[safe];
        HvInsnKind k = (HvInsnKind)e->kind[safe];
        if ((e->flags & HV_BLOCK_FPOFF) && k != HV_INSN_UNDEFINED && is_fp_insn(insn)) break;
        if (k == HV_INSN_COPY || k == HV_INSN_PCREL || k == HV_INSN_LOAD_LITERAL ||
            k == HV_INSN_MEMORY || k == HV_INSN_PREFETCH || k == HV_INSN_PAC) continue;
        if (k == HV_INSN_BARRIER) {
            uint32_t op2 = (insn >> 5) & 7;
            if (op2 == 2 || op2 == 4 || op2 == 5 || op2 == 7) continue;
            break;
        }
        if (k == HV_INSN_SYSREG && is_group_safe_sysreg(insn, e->flags, e->m->log)) continue;
        if (k == HV_INSN_BRANCH_REG) {
            /* Continue superblock past an early-exit RET/BR (not BLR) when an earlier forward branch targets safe+1. */
            if (((insn >> 21) & 3u) != 1u && ((pc + 4) & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page &&
                safe + 1 < 64 && ((cond_fwd >> (safe + 1)) & 1ull)) {
                e->dead_after_mask |= 1ull << safe;
                continue;
            }
            break;
        }
        if (k == HV_INSN_BRANCH) {
            int cond = (insn & 0x7c000000) != 0x14000000 &&
                       ((insn & 0xff000000) != 0x54000000 || (insn & 0xf) < 14);
            if (cond && ((pc + 4) & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page && safe + 1 < 64) {
                int64_t boff = (insn & 0xff000000u) == 0x54000000u ? (sext((insn >> 5) & 0x7ffff, 19) << 2)
                             : (insn & 0x7e000000u) == 0x36000000u ? (sext((insn >> 5) & 0x3fff, 14) << 2)
                                                                   : (sext((insn >> 5) & 0x7ffff, 19) << 2);
                if (boff > 4) {
                    uint32_t ti = safe + (uint32_t)(boff >> 2);
                    if (ti < 64) cond_fwd |= 1ull << ti;
                }
                continue;
            }
            /* Unconditional B when an earlier forward branch skips over it to safe+1: inline short else-B or emit exit and continue. */
            if ((insn & 0xfc000000u) == 0x14000000u && ((pc + 4) & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page &&
                safe + 1 < 64 && ((cond_fwd >> (safe + 1)) & 1ull)) {
                int64_t boff = sext(insn & 0x3ffffff, 26) << 2;
                if (boff > 4 && boff <= 64 && safe + (uint32_t)(boff >> 2) < 64) {
                    e->inline_b_mask |= 1ull << safe;
                    cond_fwd |= 1ull << (safe + (uint32_t)(boff >> 2));
                } else {
                    e->dead_after_mask |= 1ull << safe;
                }
                continue;
            }
            if ((insn & 0xfc000000u) == 0x94000000u && !hv_knob[HV_K_TEST3] &&
                ((pc + 4) & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page && safe + 1 < 64) {
                uint64_t target = pc + (sext(insn & 0x3ffffff, 26) << 2);
                if (scan_inline_leaf(e->m, e->page_host, e->page, target, e->flags, NULL, NULL)) continue;
            }
            break;
        }
        break;
    }
    uint32_t end = safe;
    if (safe < clear_n) {
        uint64_t pc = va + 4ull * safe;
        if (safe == 0 || (pc != e->m->stop_pc && pc != e->m->stop_pc2)) end = safe + 1;
    }
    e->sb_safe_end = end;
    for (uint32_t i = 0; i < safe; i++) {
        uint32_t insn = code[i];
        if ((HvInsnKind)e->kind[i] != HV_INSN_BRANCH) continue;
        int64_t boff;
        if ((insn & 0x7c000000u) == 0x14000000u) {
            if (!((e->inline_b_mask >> i) & 1ull)) continue;
            boff = sext(insn & 0x3ffffff, 26) << 2;
        } else {
            boff = (insn & 0xff000000u) == 0x54000000u ? (sext((insn >> 5) & 0x7ffff, 19) << 2)
                 : (insn & 0x7e000000u) == 0x36000000u ? (sext((insn >> 5) & 0x3fff, 14) << 2)
                                                       : (sext((insn >> 5) & 0x7ffff, 19) << 2);
        }
        if (boff <= 4) continue;
        uint32_t ti = i + (uint32_t)(boff >> 2);
        if (ti < end) e->is_merge[ti] = 1;
    }
}

static void plan_groups(Emit *e, const uint32_t *code, uint32_t max, uint64_t va) {
    e->ngrp = 0;
    uint32_t clear_n = max < HV_MAX_BLOCK_INSNS ? max : HV_MAX_BLOCK_INSNS;
    memset(e->gid, -1, clear_n * sizeof e->gid[0]);
    memset(e->is_gend, 0, clear_n * sizeof e->is_gend[0]);
    memset(e->in_grp, 0, clear_n * sizeof e->in_grp[0]);
    if (e->nogroup || e->slow_mem || hv_knob[HV_K_MEMRANGE]) return;
    /* HV_WINDOW_NOGROUP: user blocks leave every access to the window (an A/B against grouping's one TLB check). */
    static int win_nogroup = -1;
    if (win_nogroup < 0) win_nogroup = getenv("HV_WINDOW_NOGROUP") != NULL;
    if (win_nogroup && hv_window_enabled() && !(e->flags & HV_BLOCK_EL1)) return;
    int win_el0 = !e->in_cold && !e->flat && !hv_knob[HV_K_TEST3] &&
                  ((!(e->flags & HV_BLOCK_EL1) && hv_window_has_primary(hv_window_enabled())) ||
                   ((e->flags & HV_BLOCK_EL1) && hv_kwindow_shift()));
    int64_t max_span = win_el0 ? WIN_GROUP_SPAN : GROUP_SPAN;
    int cur[32];
    int64_t delta[32];
    int alias_id[32], next_alias = 32;
    int64_t alias_off[32];
    for (int r = 0; r < 32; r++) cur[r] = -1, delta[r] = 0, alias_id[r] = r, alias_off[r] = 0;
    int8_t m_cur[64][32];
    int32_t m_delta[64][32];
    uint8_t m_has[64], m_kill[64];
    memset(m_has, 0, sizeof m_has);
    memset(m_kill, 0, sizeof m_kill);
    int fallthrough_dead = 0;
#define KILL(r) (cur[(r) & 31] = -1, alias_id[(r) & 31] = next_alias++, alias_off[(r) & 31] = 0)
#define RESET_ALIASES() do { for (int _ar = 0; _ar < 32; _ar++) alias_id[_ar] = next_alias++, alias_off[_ar] = 0; } while (0)
    for (uint32_t i = 0; i < max && i < HV_MAX_BLOCK_INSNS; i++) {
        if (e->is_merge[i]) {
            RESET_ALIASES();
            if (i >= 64 || m_kill[i] || !m_has[i]) {
                for (int r = 0; r < 32; r++) cur[r] = -1, delta[r] = 0;
            } else if (fallthrough_dead) {
                for (int r = 0; r < 32; r++) cur[r] = m_cur[i][r], delta[r] = m_delta[i][r];
            } else {
                for (int r = 0; r < 32; r++)
                    if (cur[r] != m_cur[i][r] || delta[r] != m_delta[i][r]) cur[r] = -1, delta[r] = 0;
            }
        } else if (fallthrough_dead) {
            RESET_ALIASES();
            for (int r = 0; r < 32; r++) cur[r] = -1, delta[r] = 0;
        }
        if (e->is_loop_hdr[i]) {
            /* Do not carry pre-loop groups across a loop header so the header stays insn_clean and inlines its back-edge. */
            RESET_ALIASES();
            for (int r = 0; r < 32; r++) cur[r] = -1, delta[r] = 0;
        }
        fallthrough_dead = 0;
        uint32_t insn = code[i];
        uint64_t pc = va + 4ull * i;
        if (i > 0 && (pc == e->m->stop_pc || pc == e->m->stop_pc2)) break;
        HvInsnKind kind = (HvInsnKind)e->kind[i];
        if ((e->flags & HV_BLOCK_FPOFF) && kind != HV_INSN_UNDEFINED && is_fp_insn(insn)) break;
        if (i < 64 && ((e->dead_after_mask >> i) & 1ull)) {
            if (i + 1 < 64) m_kill[i + 1] = 1;
            for (int r = 0; r < 32; r++) cur[r] = -1, delta[r] = 0;
            fallthrough_dead = 1;
            continue;
        }
        if (kind == HV_INSN_BRANCH) {
            /* Under HV_SUPERBLOCKS=1, forward conditional branches continue the block: propagate
               active groups along both fallthrough and forward merge targets (meet at is_merge[ti])
               so accesses after if/guard diamonds reuse the single TLB check and pinned host base. */
            if (i < 64 && ((e->inline_b_mask >> i) & 1ull)) {
                int64_t boff = sext(insn & 0x3ffffff, 26) << 2;
                if (boff > 4) {
                    uint32_t ti = i + (uint32_t)(boff >> 2);
                    if (ti < 64 && ti < e->sb_safe_end && e->is_merge[ti]) {
                        if (!m_has[ti]) {
                            for (int r = 0; r < 32; r++) m_cur[ti][r] = (int8_t)cur[r], m_delta[ti][r] = (int32_t)delta[r];
                            m_has[ti] = 1;
                        } else {
                            for (int r = 0; r < 32; r++)
                                if (m_cur[ti][r] != cur[r] || m_delta[ti][r] != delta[r]) m_cur[ti][r] = -1;
                        }
                    } else if (ti < 64) {
                        m_kill[ti] = 1;
                    }
                }
                for (int r = 0; r < 32; r++) cur[r] = -1, delta[r] = 0;
                fallthrough_dead = 1;
                continue;
            }
            if ((insn & 0xfc000000u) == 0x94000000u) {
                if (superblocks() && !hv_knob[HV_K_TEST3] &&
                    ((pc + 4) & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page && i + 1 < 64) {
                    uint64_t target = pc + (sext(insn & 0x3ffffff, 26) << 2);
                    if (scan_inline_leaf(e->m, e->page_host, e->page, target, e->flags, NULL, NULL)) {
                        RESET_ALIASES();
                        for (int r = 0; r < 32; r++) cur[r] = -1, delta[r] = 0;
                        continue;
                    }
                }
                break;
            }
            int cond = (insn & 0x7c000000) != 0x14000000 &&
                       ((insn & 0xff000000) != 0x54000000 || (insn & 0xf) < 14);
            if (!superblocks() || !cond || ((pc + 4) & ~((1ull << HV_TLB_PAGE_BITS) - 1)) != e->page || i + 1 >= 64)
                break;
            int64_t boff = (insn & 0xff000000u) == 0x54000000u ? (sext((insn >> 5) & 0x7ffff, 19) << 2)
                         : (insn & 0x7e000000u) == 0x36000000u ? (sext((insn >> 5) & 0x3fff, 14) << 2)
                                                               : (sext((insn >> 5) & 0x7ffff, 19) << 2);
            if (boff <= 0) {
                for (int r = 0; r < 32; r++) cur[r] = -1, delta[r] = 0;
            } else if (boff > 4) {
                uint32_t ti = i + (uint32_t)(boff >> 2);
                if (ti < 64 && ti < e->sb_safe_end && e->is_merge[ti]) {
                    if (!m_has[ti]) {
                        for (int r = 0; r < 32; r++) m_cur[ti][r] = (int8_t)cur[r], m_delta[ti][r] = (int32_t)delta[r];
                        m_has[ti] = 1;
                    } else {
                        for (int r = 0; r < 32; r++)
                            if (m_cur[ti][r] != cur[r] || m_delta[ti][r] != delta[r]) m_cur[ti][r] = -1;
                    }
                }
            }
            continue;
        }
        if (kind == HV_INSN_COPY) {
            uint32_t fields = e->gpr_fields[i];
            /* SIMD/FP ops, hints, and CMP/CMN/TST/CCMP/CCMN write no GPR; XZR destinations never write SP. */
            if (!(fields & HV_FIELD_RD)) continue;
            int rd = insn & 31;
            if (rd == 31 && !(fields & HV_FIELD_RD_SP)) continue;
            /* 64-bit ADD/SUB Xd, Xn, #imm (including SP adjustments and frame-pointer MOV X29, SP):
               keep Xd in Xn's group and pre-first-load alias equivalence class with updated offset. */
            if ((insn & 0xbf800000u) == 0x91000000u) {
                int rn = (insn >> 5) & 31;
                int64_t imm = (int64_t)((insn >> 10) & 0xfff) << (((insn >> 22) & 1) ? 12 : 0);
                if ((insn >> 30) & 1) imm = -imm;
                int aid = alias_id[rn];
                int64_t aoff = alias_off[rn] + imm;
                if (cur[rn] >= 0) {
                    int64_t next_d = delta[rn] + imm;
                    if (next_d >= -max_span && next_d <= max_span) {
                        cur[rd] = cur[rn];
                        delta[rd] = next_d;
                        alias_id[rd] = aid;
                        alias_off[rd] = aoff;
                        continue;
                    }
                }
                cur[rd] = -1;
                alias_id[rd] = aid;
                alias_off[rd] = aoff;
                continue;
            }
            /* 64-bit MOV Xd, Xm (ORR Xd, XZR, Xm): keep Xd in Xm's group and pre-first-load alias class. */
            if ((insn & 0xffe0ffe0u) == 0xaa0003e0u) {
                int rm = (insn >> 16) & 31;
                if (rm < 31) {
                    int aid = alias_id[rm];
                    int64_t aoff = alias_off[rm];
                    if (cur[rm] >= 0) {
                        cur[rd] = cur[rm];
                        delta[rd] = delta[rm];
                    } else {
                        cur[rd] = -1;
                    }
                    alias_id[rd] = aid;
                    alias_off[rd] = aoff;
                    continue;
                }
            }
            KILL(rd);
            continue;
        }
        if (kind == HV_INSN_PCREL || kind == HV_INSN_LOAD_LITERAL) {
            KILL(insn);
            continue;
        }
        if (kind == HV_INSN_PAC) {
            int eff = pac_effect(insn);
            if (eff == 1) KILL(30);
            else if (eff == 2) KILL(17);
            else if (eff == 3 || eff == 4) KILL(insn);
            continue;
        }
        if (kind == HV_INSN_PREFETCH) continue;
        if (kind == HV_INSN_BARRIER) {
            uint32_t op2 = (insn >> 5) & 7;
            if (op2 == 4 || op2 == 5 || op2 == 7) continue; /* DSB, DMB, SB: 1 host word, no GPR writes */
            break;
        }
        if (kind == HV_INSN_SYSREG && is_group_safe_sysreg(insn, e->flags, e->m->log)) {
            int read = (insn >> 21) & 1;
            int rt = insn & 31;
            if (read && rt < 31) KILL(rt);
            continue;
        }
        if (kind != HV_INSN_MEMORY) break;
        HvMemOp op;
        if (get_memop(e, i, insn, &op) != 0) break;
        int op_win = win_el0 && !((e->flags & HV_BLOCK_EL1) && (op.rn == 31 || op.rn == 29)) &&
                     !(e->m && e->m->aot && !(e->flags & HV_BLOCK_EL1) && op.store && op.rn != 31 && op.rn != 29);
        int64_t op_max_span = op_win ? WIN_GROUP_SPAN : GROUP_SPAN;
        if (group_op(&op, op_win)) {
            int b = op.rn;
            int64_t off = delta[b] + (op.mode == HV_ADDR_POST ? 0 : op.imm);
            Group *g = cur[b] >= 0 ? &e->grp[cur[b]] : NULL;
            if (g) {
                int64_t lo = off < g->lo ? off : g->lo, hi = off + op.bytes > g->hi ? off + op.bytes : g->hi;
                if (hi - lo > op_max_span || i - g->first > GROUP_INSNS) g = NULL;
                else {
                    g->lo = (int32_t)lo, g->hi = (int32_t)hi, g->last = (uint16_t)i, g->store |= op.store;
                    if (op.align) g->has_align = 1;
                    e->gid[i] = (int8_t)cur[b], e->grole[i] = 2, e->goff[i] = (int32_t)off;
                }
            }
            if (!g && e->ngrp < MAX_GROUPS) {
                cur[b] = (int)e->ngrp;
                delta[b] = 0;
                off = op.mode == HV_ADDR_POST ? 0 : op.imm;
                e->grp[e->ngrp++] = (Group){.lo = (int32_t)off, .hi = (int32_t)(off + op.bytes), .store = op.store,
                                            .base = (uint8_t)b, .has_align = (uint8_t)(op.align != 0),
                                            .first = (uint16_t)i, .last = (uint16_t)i};
                e->gid[i] = (int8_t)cur[b], e->grole[i] = 1, e->goff[i] = (int32_t)off;
                /* Propagate this new group to pre-first-load aliases (e.g. mov x19, x0 or add x29, sp, #imm). */
                for (int j = 0; j < 32; j++) {
                    if (j == b || cur[j] >= 0 || alias_id[j] != alias_id[b]) continue;
                    int64_t ad = alias_off[j] - alias_off[b];
                    if (ad >= -max_span && ad <= max_span) {
                        cur[j] = cur[b];
                        delta[j] = ad;
                    }
                }
            } else if (!g) {
                cur[b] = -1;
            }
            if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) {
                delta[b] += op.imm;
                alias_off[b] += op.imm;
            }
            if (op.load && !op.vec) {
                KILL(op.rt);
                if (op.kind == HV_MEM_PAIR) KILL(op.rt2);
            }
            continue;
        }
        /* Another load or store: what it may write. */
        if (op.load && !op.vec) KILL(op.rt), KILL(op.rt2);
        KILL(op.rs);
        if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) KILL(op.rn);
        if (op.kind == HV_MEM_VEC_MULTI || op.kind == HV_MEM_VEC_SINGLE) KILL(op.rn);
    }
#undef RESET_ALIASES
#undef KILL
    /* A group needs a second access. Determine whether x15 can ever be clobbered before g->last;
       if not, role 1 keeps the host base pinned in x15 for the whole stretch and skips gaddend. */
    for (uint32_t k = 0; k < e->ngrp; k++) {
        Group *g = &e->grp[k];
        g->live = g->last > g->first ? 1 : 0;
        g->need_slot = 0;
        g->win_reloaded = 0;
    }
    uint16_t slot_free[GROUP_SLOTS] = {0};
    for (uint32_t k = 0; k < e->ngrp; k++) {
        Group *g = &e->grp[k];
        if (!g->live) continue;
        int need = hv_knob[HV_K_TEST3] ? 1 : 0;
        for (uint32_t i = g->first; i <= g->last && !need; i++) {
            uint32_t insn = code[i];
            if (i < g->last && e->gid[i] == (int)k) {
                HvMemOp op;
                if (get_memop(e, i, insn, &op) == 0 && op.kind == HV_MEM_PAIR && !op.vec &&
                    is_stolen(op.rt) && is_stolen(op.rt2) && op.rt != op.rt2)
                    need = 1;
            }
            if (i == g->first) continue;
            if (e->is_merge[i]) {
                need = 1;
                break;
            }
            HvInsnKind kind = (HvInsnKind)e->kind[i];
            if (kind == HV_INSN_MEMORY) {
                if (e->gid[i] != (int)k) need = 1;
            } else if (kind == HV_INSN_LOAD_LITERAL) {
                need = 1;
            } else if (kind == HV_INSN_PAC) {
                int eff = pac_effect(insn);
                if ((eff == 3 || eff == 4) && is_stolen(insn & 31)) need = 1;
            } else if (kind == HV_INSN_SYSREG) {
                if (is_stolen(insn & 31)) need = 1;
            } else if (kind == HV_INSN_PCREL) {
                if (!use_rc(e) && ((insn & 31) == 14 || (insn & 31) == 15 || (insn & 31) == 18)) need = 1;
            } else if (kind == HV_INSN_COPY) {
                uint32_t f = e->gpr_fields[i];
                if (!f) {
                    if ((insn & 0x1c000000) == 0x10000000 || (insn & 0x0e000000) == 0x0a000000) need = 1;
                } else if (use_rc(e)) {
                    int st[4], nst = 0;
                    for (int fi = 0; fi < 4; fi++)
                        if (f & (1u << fi)) {
                            int r = hv_field_reg(insn, fi);
                            if (is_stolen(r)) {
                                int m = 0;
                                while (m < nst && st[m] != r) m++;
                                if (m == nst) st[nst++] = r;
                            }
                        }
                    if (nst >= 3) need = 1;
                } else {
                    for (int fi = 0; fi < 4; fi++)
                        if (f & (1u << fi)) {
                            int r = hv_field_reg(insn, fi);
                            if (r == 14 || r == 15 || r == 18) need = 1;
                        }
                }
            } else if (kind == HV_INSN_BRANCH) {
                /* Stolen-reg forward CBZ/TBZ picks s = 6 when pin_grp >= 0, preserving x15 across
                   forward conditional branches; inline B and backward hoisted branches clobber x15. */
                if ((insn & 0x7c000000u) == 0x14000000u) {
                    need = 1;
                } else {
                    int64_t boff = (insn & 0xff000000u) == 0x54000000u ? (sext((insn >> 5) & 0x7ffff, 19) << 2)
                                 : (insn & 0x7e000000u) == 0x36000000u ? (sext((insn >> 5) & 0x3fff, 14) << 2)
                                                                       : (sext((insn >> 5) & 0x7ffff, 19) << 2);
                    if (boff <= 0) need = 1;
                }
            } else if (kind != HV_INSN_PREFETCH && kind != HV_INSN_BARRIER) {
                need = 1;
            }
        }
        g->need_slot = (uint8_t)need;
        g->has_slot = 0;
        if (!need) {
            g->slot = 0;
            continue;
        }
        /* Windowed EL0 groups that spill pin_grp take a free gaddend slot when available so win2_base and
           SW-TLB addends stay reloadable; if all slots are busy, EL0 groups (guaranteed gwin==1) still stay live
           and reload cpu->win_base, whereas EL1 groups may fall back to SW-TLB (out-of-kwin const VA, LDTR/STTR,
           or SP_TLB) and therefore require a real gaddend slot to avoid clobbering slot 0. */
        int is_win_el0 = !e->in_cold && !e->flat && !hv_knob[HV_K_TEST3] &&
                         !(e->flags & HV_BLOCK_EL1) && hv_window_has_primary(hv_window_enabled()) &&
                         !(e->m && e->m->aot && g->store && g->base != 31 && g->base != 29);
        if (!is_win_el0) g->live = 0;
        for (int s = 0; s < GROUP_SLOTS; s++)
            if (slot_free[s] <= g->first) {
                g->slot = (uint8_t)s, g->live = 1, g->has_slot = 1;
                slot_free[s] = (uint16_t)(g->last + 1);
                break;
            }
    }
    /* A failed group runs its instructions plain, through its last access and
       through every later-starting group that runs on past it (whose first
       access the plain copy then makes too). */
    for (uint32_t k = 0; k < e->ngrp; k++) {
        Group *g = &e->grp[k];
        if (!g->live) continue;
        uint16_t end = g->last;
        for (int again = 1; again;) {
            again = 0;
            for (uint32_t j = 0; j < e->ngrp; j++) {
                Group *h = &e->grp[j];
                if (h->live && h->first > g->first && h->first <= end && h->last > end) end = h->last, again = 1;
            }
        }
        g->end = end;
        e->is_gend[end] = 1;
        for (uint32_t m = (uint32_t)g->first + 1u; m <= g->last && m < clear_n; m++) e->in_grp[m] = 1;
    }
}

/* In the cold part: 4-word HV_EXIT_NOGROUP stub per live group (replaces duplicating the entire
   group ungrouped in cold code, cutting JIT cold footprint dramatically and eliminating ring evictions).
   At g->first, rc_flush_all() already ran and no group access has executed, so all architectural state
   is exact; dispatch.c runs an HV_BLOCK_NOGROUP block from va + 4 * g->first and chains back to normal
   grouped blocks on exit. Returns -1 if stubs do not fit. */
static int emit_group_exits(Emit *e, uint64_t va, uint32_t ntrans) {
    for (uint32_t k = 0; k < e->ngrp; k++) {
        Group *g = &e->grp[k];
        if (!g->live || g->first >= ntrans) continue;
        if (e->n + 8 > MAX_WORDS || e->npool + 2 > MAX_LITS || e->nrel + 4 > MAX_RELS || e->nisl + 2 > MAX_ISLS)
            return -1;
        g->copy_at = e->n;
        put(e, 0x52800000u | ((uint32_t)HV_EXIT_NOGROUP << 5) | HV_SCR0); /* mov w12, #HV_EXIT_NOGROUP */
        put(e, 0xb9000000u | (HV_CPU_REASON / 4) << 10 | HV_HOST_CPU << 5 | HV_SCR0); /* str w12, [x14, #exit_reason] */
        put_va_lit(e, HV_SCR2, va + 4ull * g->first);
        if (compact(e) && !e->flat) {
            put_island(e, ISLAND_EXIT);
        } else {
            put(e, STP_X(0, 1, HV_HOST_CPU, HV_CPU_X(0)));
            put(e, STR_X(HV_SCR2, HV_HOST_CPU, HV_CPU_PC));
            put(e, LDR_X(1, HV_HOST_CPU, HV_CPU_EXIT));
            put(e, BR_X(1));
        }
    }
    return 0;
}

static int translate_emit(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t max, int nogroup);

int hv_translate_emit(HvMachine *m, HvBlock *b, const uint32_t *guest, uint32_t avail) {
    /* Snapshot only up to the first unconditional block-ending instruction (average 5-8 insns
       instead of copying all 128 insns / 8 cache lines from guest RAM). */
    uint32_t code[HV_MAX_BLOCK_INSNS], limit = avail < HV_MAX_BLOCK_INSNS ? avail : HV_MAX_BLOCK_INSNS, max = 0;
    int sb = superblocks();
    uint64_t page = b->va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    const uint32_t *page_host = (b->ram && b->pg < b->ram->npages)
                              ? (const uint32_t *)(const void *)(b->ram->host + (b->pg << HV_TLB_PAGE_BITS)) : NULL;
    uint64_t cond_fwd = 0;
    while (max < limit) {
        uint32_t insn = __atomic_load_n(&guest[max], __ATOMIC_RELAXED);
        HvInsnKind k = hv_classify(insn);
        E.kind[max] = (uint8_t)k;
        if (k == HV_INSN_COPY) E.gpr_fields[max] = (uint8_t)hv_gpr_fields(insn);
        uint32_t cur = max;
        code[max++] = insn;
        uint64_t next_pc = b->va + 4ull * max;
        if (next_pc == m->stop_pc || next_pc == m->stop_pc2) break;
        if (k == HV_INSN_BRANCH_REG) {
            if (sb && ((insn >> 21) & 3u) != 1u && (next_pc & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == page &&
                max < 64 && ((cond_fwd >> max) & 1ull))
                continue;
            break;
        }
        if (k == HV_INSN_ERET || k == HV_INSN_WAIT || k == HV_INSN_UNDEFINED) break;
        if (k == HV_INSN_BRANCH) {
            int cond = (insn & 0x7c000000) != 0x14000000 &&
                       ((insn & 0xff000000) != 0x54000000 || (insn & 0xf) < 14);
            if (sb && cond && (next_pc & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == page && max < 64) {
                int64_t boff = (insn & 0xff000000u) == 0x54000000u ? (sext((insn >> 5) & 0x7ffff, 19) << 2)
                             : (insn & 0x7e000000u) == 0x36000000u ? (sext((insn >> 5) & 0x3fff, 14) << 2)
                                                                   : (sext((insn >> 5) & 0x7ffff, 19) << 2);
                if (boff > 4) {
                    uint32_t ti = cur + (uint32_t)(boff >> 2);
                    if (ti < 64) cond_fwd |= 1ull << ti;
                }
                continue;
            }
            if (sb && (insn & 0xfc000000u) == 0x14000000u && (next_pc & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == page &&
                max < 64 && ((cond_fwd >> max) & 1ull)) {
                int64_t boff = sext(insn & 0x3ffffff, 26) << 2;
                if (boff > 4 && boff <= 64 && cur + (uint32_t)(boff >> 2) < 64)
                    cond_fwd |= 1ull << (cur + (uint32_t)(boff >> 2));
                continue;
            }
            if (sb && !hv_knob[HV_K_TEST3] && !m->trace && m->chain && (insn & 0xfc000000u) == 0x94000000u &&
                (next_pc & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == page && max < 64) {
                uint64_t target = (b->va + 4ull * cur) + (sext(insn & 0x3ffffff, 26) << 2);
                if (scan_inline_leaf(m, page_host, page, target, b->flags, NULL, NULL)) continue;
            }
            break;
        } else if (k == HV_INSN_BARRIER) {
            if (((insn >> 5) & 7) == 6) break; /* ISB */
        } else if (k == HV_INSN_EXCEPTION) {
            if (!((insn & 0xffe0001f) == 0xd4000002 && (b->flags & HV_BLOCK_EL1))) break;
        } else if ((b->flags & HV_BLOCK_FPOFF) && is_fp_insn(insn)) {
            break;
        }
    }
    if (max) memset(E.memop_state, 0, max);
    /* HV_GROUPS=1: group accesses (pinned host base + 4-word HV_EXIT_NOGROUP cold fallback). */
    if (hv_knob[HV_K_GROUPS] && !(b->flags & HV_BLOCK_NOGROUP)) {
        if (translate_emit(m, b, code, max, 0) == 0) return 0;
        hv_translate_discard_slots(m);
    }
    if (translate_emit(m, b, code, max, 1) == 0) return 0;
    hv_translate_discard_slots(m);
    return -1;
}

static int translate_emit(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t max, int nogroup) {
    Emit *e = &E;
    e->n = e->other_n = e->npool = e->nfix = e->nool = e->nsite = e->nrel = e->nisl = e->nback = e->ncall_hi = e->nconst_tlb = 0;
    e->w = e->hot;
    e->in_cold = 0;
    e->flat = hv_knob[HV_K_TEST2];
    e->overflow = 0;
    e->flags = b->flags & ~HV_BLOCK_NOGROUP;
    e->slow_mem = m->slow_mem || hv_knob[HV_K_PREDSTAT]; /* HV_PREDSTAT (measuring): every access through hv_mem_emulate */
    e->page = b->va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    e->block_va = b->va;
    e->block_pa = b->pa;
    e->no_ijc = !m->chain;
    e->m = m;
    e->nogroup = nogroup;
    e->page_host = (b->ram && b->pg < b->ram->npages)
                 ? (const uint32_t *)(const void *)(b->ram->host + (b->pg << HV_TLB_PAGE_BITS)) : NULL;
    e->src_code = code;
    e->extra_submask = 0;
    e->win_cva_min = ~0ull;
    e->win_cva_max = 0;
    e->swin_cva_min = ~0ull;
    e->swin_cva_max = 0;
    e->tpl_ok = (uint8_t)(hv_knob[HV_K_PATPL] && m->tpl && compact(e) && !e->flat && !e->no_ijc &&
                          !e->slow_mem && !m->trace && m->log < 4 && m->stop_pc == ~0ull && m->stop_pc2 == ~0ull);
    memset(e->pool_va_mask, 0, sizeof e->pool_va_mask);
    memset(e->pool_nodedup_mask, 0, sizeof e->pool_nodedup_mask);
    e->pin_grp = -1;
    e->pin_win = 0;
    e->pin_grp2 = -1;
    e->ntpl_got = 0;
    e->nwft = 0;
    e->dispatch_mask = 0;
    e->sp_derived_mask = (1u << 31) | (1u << 29);
    e->win_ok_mask = 0;
    e->nwin_proof = 0;
    e->win_proof_used_mask = 0;
    e->in_excl = 0;
    e->win_proof_made_rn = -1;
    e->unroll_keep_win = 0;
    rc_reset(e);
    memset(e->val_kind, 0, sizeof e->val_kind);
    memset(e->merge_pin_seen, 0, sizeof e->merge_pin_seen);
    memset(e->merge_pin_kill, 0, sizeof e->merge_pin_kill);
    memset(e->merge_win, 0, sizeof e->merge_win);
    memset(e->merge_win_seen, 0, sizeof e->merge_win_seen);
    memset(e->merge_win_ok_seen, 0, sizeof e->merge_win_ok_seen);

    /* No prologue: hv_enter, chained exits and the indirect-branch cache all
       enter with guest x0 and x1 live. */
    pre_scan_merges(e, code, max, b->va);
    plan_groups(e, code, max, b->va);
    {
        uint32_t lim = max < HV_MAX_BLOCK_INSNS ? max : HV_MAX_BLOCK_INSNS;
        uint8_t live = 0;
        for (int32_t k = (int32_t)lim - 1; k >= 0; k--) {
            e->win_live_after[k] = live;
            HvInsnKind kk = (HvInsnKind)e->kind[k];
            if (kk == HV_INSN_MEMORY || kk == HV_INSN_LOAD_LITERAL ||
                (kk == HV_INSN_SYS && (code[k] & 0xffffffe0u) == 0xd50b7420u)) {
                live = 1;
            } else if (kk == HV_INSN_BRANCH) {
                if ((code[k] & 0x7c000000u) == 0x14000000u || (code[k] & 0xfe000000u) == 0xd6000000u)
                    live = 0;
            } else if (kk == HV_INSN_SYSREG && m->log < 3 &&
                       ((code[k] & 0xffffffe0u) == 0xd53bd060u || (code[k] & 0xffffffe0u) == 0xd53bd040u) &&
                       !is_stolen((int)(code[k] & 31u))) {
                /* Non-stolen MRS TPIDRRO_EL0 / TPIDR_EL0 emits a single LDR without touching x7. */
            } else if (kk != HV_INSN_COPY && kk != HV_INSN_PCREL && kk != HV_INSN_PAC &&
                       kk != HV_INSN_PREFETCH && kk != HV_INSN_BARRIER) {
                live = 0;
            }
        }
    }
    uint32_t i = 0;
    int ended = 0;
    int prev_dead = 0;
    while (i < max && !ended) {
        uint64_t pc = b->va + 4ull * i;
        if (i > 0 && (pc == m->stop_pc || pc == m->stop_pc2)) break; /* so the dispatcher sees stop_pc at a block start */
        e->cur_pc = pc;
        e->cur_i = i;
        int in_grp = !e->nogroup && e->in_grp[i];
        if (e->is_merge[i]) {
            int fall_pin1 = e->pin_grp, fall_pin2 = e->pin_grp2;
            int fall_win = e->pin_win;
            rc_flush(e, 7u, 1);
            rc_reset(e);
            if (i < 64 && !e->merge_pin_kill[i] && e->merge_pin_seen[i]) {
                if (prev_dead) {
                    e->pin_grp = e->merge_pin1[i];
                    e->pin_grp2 = e->merge_pin2[i];
                } else {
                    e->pin_grp = (fall_pin1 == e->merge_pin1[i]) ? fall_pin1 : -1;
                    e->pin_grp2 = (fall_pin2 == e->merge_pin2[i]) ? fall_pin2 : -1;
                }
            } else {
                e->pin_grp = -1;
                e->pin_grp2 = -1;
            }
            if (i < 64 && e->merge_win_seen[i])
                e->pin_win = prev_dead ? e->merge_win[i] : (fall_win == e->merge_win[i] ? fall_win : 0);
            else
                e->pin_win = 0;
            if (i < 64 && e->merge_win_ok_seen[i]) {
                if (prev_dead) {
                    e->win_ok_mask = e->merge_win_ok[i];
                    if (e->win_ok_mask) {
                        memcpy(e->win_ok_lo, e->merge_win_lo[i], sizeof e->win_ok_lo);
                        memcpy(e->win_ok_hi, e->merge_win_hi[i], sizeof e->win_ok_hi);
                        memcpy(e->win_ok_deps, e->merge_win_deps[i], sizeof e->win_ok_deps);
                        memcpy(e->win_ok_kind, e->merge_win_kind[i], sizeof e->win_ok_kind);
                    }
                } else {
                    uint32_t both = e->win_ok_mask & e->merge_win_ok[i];
                    for (uint32_t m = both; m; m &= m - 1u) {
                        int r = __builtin_ctz(m);
                        if (e->win_ok_kind[r] != e->merge_win_kind[i][r]) {
                            both &= ~(1u << r);
                            continue;
                        }
                        if (e->merge_win_lo[i][r] < e->win_ok_lo[r]) e->win_ok_lo[r] = e->merge_win_lo[i][r];
                        if (e->merge_win_hi[i][r] > e->win_ok_hi[r]) e->win_ok_hi[r] = e->merge_win_hi[i][r];
                        e->win_ok_deps[r] |= e->merge_win_deps[i][r];
                    }
                    e->win_ok_mask = both;
                }
            } else {
                e->win_ok_mask = 0;
            }
            memset(e->val_kind, 0, sizeof e->val_kind);
            e->dispatch_mask = 0;
            e->sp_derived_mask = (1u << 31) | (1u << 29);
        }
        if (e->is_loop_hdr[i]) {
            if (!in_grp) {
                rc_flush_all(e);
                e->pin_grp = -1;
                e->pin_grp2 = -1;
                e->pin_win = 0;
            }
            e->win_ok_mask = 0;
            memset(e->val_kind, 0, sizeof e->val_kind);
            e->dispatch_mask = 0;
            e->sp_derived_mask = (1u << 31) | (1u << 29);
        }
        prev_dead = (i < 64 && (((e->inline_b_mask | e->dead_after_mask) >> i) & 1ull)) ? 1 : 0;
        int any_val = 0;
        for (int r = 0; r < 31; r++) any_val |= e->val_kind[r];
        e->insn_off[i] = e->n;
        e->insn_clean[i] = (uint8_t)(!e->in_cold && !in_grp && !e->pin_win && !e->win_ok_mask && !any_val && e->pin_grp < 0 && e->pin_grp2 < 0 &&
                                     e->rc_guest[0] < 0 && e->rc_guest[1] < 0 && e->rc_guest[2] < 0);
        uint32_t n0 = e->n;
        e->next_is_ret = (uint8_t)(i + 1 < max && code[i + 1] == 0xd65f03c0u &&
                                   pc + 4 != m->stop_pc && pc + 4 != m->stop_pc2);
        ended = translate_one(e, code[i], pc);
        e->next_is_ret = 0;
        if (m->stats_interval) {
            HvInsnKind k = (HvInsnKind)e->kind[i];
            m->stats.kind_insns[k & 15]++;
            m->stats.kind_words[k & 15] += e->n - n0;
        }
        if (e->is_gend[i]) {
            e->pin_grp = -1;
            e->pin_grp2 = -1;
            if (e->pin_win && !(i < HV_MAX_BLOCK_INSNS && e->win_live_after[i]))
                e->pin_win = 0;
        }
        e->after[i] = e->n;
        i++;
        if (e->n + WORDS_PER_INSN_MAX * 2 > MAX_WORDS || e->other_n + WORDS_PER_INSN_MAX * 2 > MAX_WORDS || e->npool + 8 > MAX_LITS || e->nool + 4 > MAX_OOL || e->nrel + 256 > MAX_RELS) break;
    }
    if (!ended && !prev_dead) {
        rc_flush_all(e);
        e->after[i] = e->n;
        put_branch_exit(e, b->va + 4ull * i, 1);
    } else {
        e->after[i] = e->n;
    }
    for (uint32_t k = 0; k < e->nfwd; k++) {
        uint32_t at = e->fwd[k].at, ti = e->fwd[k].ti;
        if (ti < i && hv_branch_retarget(&e->hot[at], (int64_t)e->insn_off[ti] - (int64_t)at)) continue;
        if (e->nool < MAX_OOL) e->ool[e->nool++] = (Ool){.kind = OOL_EXIT, .at = at, .pc = b->va + 4ull * ti, .plain = 1};
        else e->overflow = 1;
    }
    b->ninsns = i;
    uint32_t inline_words = e->n;
    if (hv_knob[HV_K_PADPCT] > 0) {
        /* Causal I-cache footprint diagnostic: unreachable NOPs placed after the terminating exit
           so executed instruction count is unchanged while hot code footprint grows by PADPCT%. */
        uint32_t pad = (inline_words * (uint32_t)hv_knob[HV_K_PADPCT] + 50u) / 100u;
        if (pad > MAX_WORDS - e->n) pad = MAX_WORDS - e->n;
        for (uint32_t p = 0; p < pad; p++) put(e, 0xd503201fu);
    }
    cold_on(e);
    if (!e->nogroup && e->ngrp && emit_group_exits(e, b->va, i) != 0) return -1;
    emit_ool(e);
    /* Resolve Wave 78B WinProof cold rejoin branches: unused proofs rejoin hot directly; used proofs
       exit cleanly at next_pc so out-of-window misses never fall into unchecked consumer accesses. */
    for (uint32_t p = 0; p < e->nwin_proof; p++) {
        WinProof *wp = &e->win_proof[p];
        if (!wp->nrejoin) continue;
        if ((e->win_proof_used_mask >> p) & 1u) {
            uint32_t exit_at = e->n;
            e->cur_pc = wp->next_pc;
            put_branch_exit(e, wp->next_pc, 0);
            for (uint32_t k = 0; k < wp->nrejoin; k++) plink(e, wp->rejoin_b[k], 1, exit_at, 1);
        } else {
            for (uint32_t k = 0; k < wp->nrejoin; k++) plink(e, wp->rejoin_b[k], 1, wp->win_join_hot, 0);
        }
    }
    if (m->stats_interval) {
        m->stats.words_inline += inline_words;
        m->stats.words_ool += e->n - (e->flat ? inline_words : 0);
        m->stats.words_pool += e->npool * 2;
    }

    /* Pool after the cold code, 8-byte aligned; both parts start 8-byte aligned. */
    if (e->n & 1) put(e, 0xd503201f);
    uint32_t pool_at = e->n;
    uint32_t ncold = e->n + e->npool * 2;
    cold_off(e);
    if (e->n & 1) put(e, 0xd503201f);
    if (e->flat) e->ncold = 0, e->nhot = ncold;
    else e->ncold = ncold, e->nhot = e->n;
    if (e->nhot > MAX_WORDS || e->ncold > MAX_WORDS || e->overflow) return -1;

    for (uint32_t k = 0; k < e->nfix; k++) {
        LitFix *f = &e->fix[k];
        plink(e, f->at, f->cold, pool_at + f->idx * 2, !e->flat);
    }

    e->pool_at = pool_at;
    return 0;
}

uint32_t hv_translate_last_words(void) { return E.flat ? E.pool_at : E.nhot; } /* hot words (no pool) of this thread's last block */
uint64_t hv_translate_extra_submask(void) { return E.extra_submask; }

/* A B, TBZ/TBNZ, B.cond, CBZ or CBNZ now going off words away, if it reaches. 1 if it does. */
int hv_branch_retarget(uint32_t *w, int64_t off) {
    uint32_t op = *w;
    if ((op & 0x7c000000) == B_OP) {
        if (off < -(1 << 25) || off >= (1 << 25)) return 0;
        *w = (op & 0xfc000000) | (off & 0x3ffffff);
        return 1;
    }
    if ((op & 0x7e000000) == 0x36000000) {
        if (off < -(1 << 13) || off >= (1 << 13)) return 0;
        *w = (op & ~(0x3fffu << 5)) | (uint32_t)(off & 0x3fff) << 5;
        return 1;
    }
    if (off < -(1 << 18) || off >= (1 << 18)) return 0;
    *w = (op & ~(0x7ffffu << 5)) | (uint32_t)(off & 0x7ffff) << 5;
    return 1;
}

/* Each CPU places code in its own 1 MB at a time. */
static __thread struct {
    HvMachine *m;
    uint64_t gen;
    uint32_t *hot, *cold;
    uint32_t *islands;
    uint32_t seg, epoch;  /* the ring segment it is in, and that segment's epoch then (taken back since: gone) */
    uint32_t cid;         /* 1 MB chunk index inside m->jit.base for m->wft_base */
} chunk;

static int chunk_take(HvMachine *m, uint32_t hot, uint32_t cold, uint32_t need_wft, uint32_t **hot_at, uint32_t **cold_at) {
    uint64_t gen = __atomic_load_n(&m->jit_gen, __ATOMIC_ACQUIRE);
    int wft_full = m->wft_enabled && chunk.hot && chunk.cid < m->wft_nchunks &&
                   m->wft_len[chunk.cid] + need_wft > HV_WFT_CHUNK_CAP;
    if (chunk.m != m || chunk.gen != gen || !chunk.hot || (size_t)(chunk.cold - chunk.hot) < (size_t)hot + cold ||
        wft_full || (m->jit.seg_words && m->jit.seg_epoch[chunk.seg] != chunk.epoch)) {
        size_t want = JIT_CHUNK_WORDS;
        if (want > m->jit.capacity) want = m->jit.capacity;
        if (m->jit.seg_words && want > m->jit.seg_words) want = m->jit.seg_words;
        if (want < (size_t)hot + cold + 2 * ISLANDS) want = (size_t)hot + cold + 2 * ISLANDS;
        uint32_t *p = hv_jit_reserve(&m->jit, want);
        if (!p) {
            chunk.hot = NULL;
            return -1;
        }
        chunk.m = m, chunk.gen = gen, chunk.hot = p, chunk.cold = p + ((want + 1) & ~(size_t)1);
        chunk.islands = p;
        chunk.cid = (uint32_t)((size_t)(p - m->jit.base) >> HV_WFT_CHUNK_SHIFT);
        hv_jit_write(&m->jit, p, islands, sizeof islands);
        hv_jit_finish(&m->jit, p, 2 * ISLANDS);
        chunk.hot += 2 * ISLANDS;
        if (m->jit.seg_words) {
            chunk.seg = (uint32_t)((size_t)(p - m->jit.base) / m->jit.seg_words);
            chunk.epoch = m->jit.seg_epoch[chunk.seg];
        }
    }
    *hot_at = chunk.hot;
    chunk.hot += hot;
    chunk.cold -= cold;
    *cold_at = chunk.cold;
    return 0;
}

static void wft_publish(HvMachine *m, uint32_t *dst, uint32_t *cold, const Emit *e) {
    if (!m->wft_enabled || e->flat || !e->nwft) return;
    uint32_t cid = (uint32_t)((size_t)(dst - m->jit.base) >> HV_WFT_CHUNK_SHIFT);
    if (cid >= m->wft_nchunks) return;
    uint32_t len = m->wft_len[cid];
    if (len + e->nwft > HV_WFT_CHUNK_CAP) return;
    uint32_t *cbase = m->jit.base + ((size_t)cid << HV_WFT_CHUNK_SHIFT);
    struct HvWinFaultEnt *ents = m->wft_base + (size_t)cid * HV_WFT_CHUNK_CAP;
    for (uint32_t k = 0; k < e->nwft; k++) {
        ents[len + k].fault_off = (uint32_t)((dst + e->wft[k].hot_at) - cbase);
        ents[len + k].tlb_off = (uint32_t)((cold + e->wft[k].cold_at) - cbase);
    }
    __atomic_store_n(&m->wft_len[cid], len + e->nwft, __ATOMIC_RELEASE);
}

static HvRam *ram_of_host_tr(HvMachine *m, const uint8_t *host) {
    HvRam *mr = m->main_ram;
    if (mr && (uint64_t)(host - mr->host) < mr->size) return mr;
    for (int i = 0; i < m->nram; i++)
        if ((uint64_t)(host - m->ram[i].host) < m->ram[i].size) return &m->ram[i];
    return NULL;
}

int hv_translate_place(HvMachine *m, HvBlock *b) {
    Emit *e = &E;
    uint32_t pad = hv_knob[HV_K_TEST1] & ~1u; /* HV_K1: words of nothing after each block's hot part, to see what density is worth */
    uint32_t *dst, *cold;
    if (chunk_take(m, e->nhot + pad, e->ncold, e->nwft, &dst, &cold) != 0) return -1;
    e->place_seg = m->jit.seg_words ? chunk.seg : 0u;
    for (uint32_t k = 0; k < e->nrel; k++) {
        uint32_t at = e->rel[k].at, target = e->rel[k].target;
        if (e->rel[k].from_cold) patch_branch(&e->cold[at], (dst + target) - (cold + at));
        else patch_branch(&e->hot[at], (cold + target) - (dst + at));
    }
    for (uint32_t k = 0; k < e->nisl; k++) {
        uint32_t at = e->isl[k].at, *from = (e->isl[k].cold ? cold : dst) + at;
        patch_branch(&(e->isl[k].cold ? e->cold : e->hot)[at], chunk.islands + 2 * e->isl[k].island - from);
    }
    for (uint32_t k = 0; k < e->nback; k++) { /* from the slow path's first word of data (it is the last) */
        uint32_t at = e->back[k].at, *w = &(e->flat ? e->hot : e->cold)[at];
        uint32_t *join_p = (e->flat || !e->back[k].cold ? dst : cold) + e->back[k].join;
        *w = (*w & 0x3fff) | (uint32_t)(((e->flat ? dst : cold) + at - 3) - join_p) << 14;
    }
    /* Exits to blocks that exist already (same page or cross page, verified under tr_mu on commit)
       are chained now in the copy about to be written: no trip through the dispatcher to do it. */
    for (uint32_t k = 0; k < e->nsite && !m->trace; k++) { /* tracing logs every block entry */
        uint32_t slot = e->site[k].slot;
        uint64_t t = e->site[k].target;
        uint64_t xa = m->slot_xa[slot];
        if (e->site[k].flags != b->flags || t == m->stop_pc || t == m->stop_pc2) continue; /* the dispatcher stops there */
        const uint32_t *code = NULL;
        if (!xa) {
            if (t == b->va) code = dst;
            else {
                uint64_t pa = (b->pa & ~((1ull << HV_TLB_PAGE_BITS) - 1)) | (t & ((1ull << HV_TLB_PAGE_BITS) - 1));
                int same_slice = (((b->pa ^ pa) & ~0x7ffull) == 0);
                if (!same_slice) e->site[k].has_cond = 0;
                HvBlock *tb = hv_block_find_live(m, hv_block_hash(t, pa, b->flags), t, pa, b->flags);
                /* Cross-CPU targets are ISB-safe: hv_jit_finish2 runs dsb ish + isb on this CPU,
                   and other CPUs entering b see jit_pub_seq advanced (after tb) and run isb first. */
                if (tb) {
                    code = tb->code;
                    if (!same_slice && b->ram) {
                        e->site[k].xram = b->ram;
                        e->site[k].xpg = b->pg;
                        e->site[k].xpa = pa;
                        e->site[k].xgen = tb->gen;
                        e->site[k].xsub = tb->sub_idx;
                        e->site[k].xearly = 1;
                    }
                }
            }
        } else {
            uint64_t tpage = t & ~((1ull << HV_TLB_PAGE_BITS) - 1);
            const uint8_t *host = (const uint8_t *)(uintptr_t)(tpage + xa);
            HvRam *tram = ram_of_host_tr(m, host);
            if (tram) {
                uint64_t page_pa = tram->pa + (uint64_t)(host - tram->host);
                uint64_t tpg = (page_pa - tram->pa) >> HV_TLB_PAGE_BITS;
                uint64_t tpa = page_pa | (t & ((1ull << HV_TLB_PAGE_BITS) - 1));
                HvBlock *tb = hv_block_find_live(m, hv_block_hash(t, tpa, b->flags), t, tpa, b->flags);
                if (tb) {
                    code = tb->code;
                    e->site[k].xram = tram;
                    e->site[k].xpg = tpg;
                    e->site[k].xpa = tpa;
                    e->site[k].xgen = tb->gen;
                    e->site[k].xsub = tb->sub_idx;
                    e->site[k].xearly = 1;
                }
            }
        }
        if (!code) continue;
        m->slots[slot] = (uint64_t)(uintptr_t)code;
        uint32_t at = e->site[k].at;
        int64_t off = code - ((e->site[k].cold ? cold : dst) + at);
        if (off >= -(1 << 25) && off < (1 << 25)) {
            uint32_t *warr = e->site[k].cold ? e->cold : e->hot;
            warr[at] = (off == 1 || (off == 2 && !e->site[k].cold && at + 1 < e->nhot && warr[at + 1] == 0xd503201fu))
                     ? 0xd503201fu
                     : (0x14000000u | (uint32_t)(off & 0x3ffffff));
        }
        if (!xa && e->site[k].has_cond) hv_branch_retarget(&e->hot[e->site[k].cond_at], code - (dst + e->site[k].cond_at));
        if (m->stats_interval) m->stats.chained_early++;
    }
    if (e->flat) {
        hv_jit_write(&m->jit, dst, e->hot, e->pool_at * 4);
        hv_jit_write(&m->jit, dst + e->pool_at, e->pool, e->npool * 8);
    } else {
        hv_jit_write(&m->jit, dst, e->hot, e->nhot * 4);
        hv_jit_write(&m->jit, cold, e->cold, e->pool_at * 4);
        hv_jit_write(&m->jit, cold + e->pool_at, e->pool, e->npool * 8);
    }
    /* Publish fault-table entries (RELEASE) before making the new block's instructions visible. */
    wft_publish(m, dst, cold, e);
    /* Invalidate only instruction words, skipping the trailing data literal pool. */
    hv_jit_finish2(&m->jit, dst, e->flat ? e->pool_at : e->nhot, e->flat ? NULL : cold, e->flat ? 0 : e->pool_at); /* one wait for both parts */
    b->code = dst;
    for (uint32_t k = 0; k < e->nsite; k++) {
        m->slot_site[e->site[k].slot] = hv_slot_enc(m, (e->site[k].cold ? cold : dst) + e->site[k].at);
        m->slot_stub[e->site[k].slot] = hv_slot_enc(m, (e->site[k].stub_cold ? cold : dst) + e->site[k].stub);
        int same_slice_cond = e->site[k].has_cond && !e->site[k].is_cross && (((b->va ^ e->site[k].target) & ~0x7ffull) == 0);
        m->slot_cond[e->site[k].slot] = same_slice_cond ? hv_slot_enc(m, dst + e->site[k].cond_at) : 0u;
    }
    return 0;
}

uint32_t hv_translate_placed_seg(void) { return E.place_seg; }

void hv_translate_discard_slots(HvMachine *m) {
    Emit *e = &E;
    for (uint32_t k = 0; k < e->nsite; k++) {
        uint32_t idx = e->site[k].slot;
        m->slots[idx] = 0;
        m->slot_site[idx] = 0;
        m->slot_stub[idx] = 0;
        m->slot_cond[idx] = 0;
        m->slot_xa[idx] = 0;
        m->slot_xpa[idx] = 0;
        hv_slot_trash_push(m, idx);
    }
    e->nsite = 0;
}

int hv_translate_commit_slots(HvMachine *m) {
    Emit *e = &E;
    if (!e->nsite) return 0;
    uint32_t seg = e->place_seg;
    if (m->seg_slots_len[seg] + e->nsite > m->seg_slots_cap[seg]) {
        uint32_t cap = m->seg_slots_cap[seg] ? m->seg_slots_cap[seg] * 2u : 4096u;
        while (cap < m->seg_slots_len[seg] + e->nsite) cap *= 2u;
        uint32_t *arr = realloc(m->seg_slots[seg], (size_t)cap * sizeof *arr);
        if (!arr) return -1;
        m->seg_slots[seg] = arr;
        m->seg_slots_cap[seg] = cap;
    }
    for (uint32_t k = 0; k < e->nsite; k++) {
        uint32_t idx = e->site[k].slot;
        m->seg_slots[seg][m->seg_slots_len[seg]++] = idx;
        if (m->slots[idx]) {
            if (e->site[k].xearly) {
                HvRam *tram = e->site[k].xram;
                uint64_t tpg = e->site[k].xpg;
                if (hv_ram_block_gen(tram, tpg, e->site[k].xsub) != e->site[k].xgen) {
                    /* Target page was modified between place and commit: unchain before publishing b. */
                    m->slots[idx] = 0;
                    uint32_t *site = hv_slot_dec(m, m->slot_site[idx]);
                    uint32_t *stub = hv_slot_dec(m, m->slot_stub[idx]);
                    if (site && stub) {
                        uint32_t insn = 0x14000000u | (uint32_t)((stub - site) & 0x3ffffff);
                        hv_jit_write(&m->jit, site, &insn, 4);
                        hv_jit_finish_branch(&m->jit, site);
                    }
                    continue;
                }
                m->slot_xpa[idx] = hv_xpa_enc(m, tram, tpg, e->site[k].xpa);
                hv_slot_xlist_insert(m, seg, tram, tpg, idx);
                if (m->stats_interval) m->stats.xchained++;
            }
            uint32_t tseg = hv_jit_seg_of(m, (const uint32_t *)(uintptr_t)m->slots[idx]);
            if (tseg != seg) hv_slot_tlist_insert(m, seg, tseg, idx);
        }
    }
    e->nsite = 0;
    return 0;
}

int hv_translate_block(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail) {
    if (hv_translate_emit(m, b, code, avail) != 0) return -1;
    return hv_translate_place(m, b);
}

/* ---- PA-keyed relocatable block template cache (HV_PA_TPL) ----
   Caches pristine pre-place Emit buffers keyed by (PA, flags, page_gen) in two alternating
   heap slabs so cross-process ASLR retranslations (retrans_pa) and post-eviction rebuilds
   clone and relocate in microseconds instead of re-decoding and re-emitting from scratch. */

typedef struct { uint32_t at, target; uint8_t from_cold; } HvTplRel;
typedef struct { uint32_t at; uint8_t island, cold; } HvTplIsl;
typedef struct { uint32_t at, join; uint8_t cold; } HvTplBack;
typedef struct {
    uint32_t at, flags, stub, cond_at;
    uint32_t slot_at, xslot_at, xcheck_at, xkey_idx;
    uint64_t target;
    uint8_t cold, stub_cold, has_cond, is_cross;
} HvTplSite;
typedef struct { uint32_t at; uint64_t ret; uint8_t cold, plus1; } HvTplCallHi;
typedef struct { uint32_t at; uint64_t cva; uint8_t el_idx, reg; } HvTplConstTlb;
typedef struct { uint64_t got_va; uint16_t pool_idx, site_idx; } HvTplGot;
typedef struct { uint16_t hot_at, cold_at; } HvTplWft;

typedef struct {
    uint64_t va;
    uint64_t extra_submask;
    uint64_t win_cva_min, win_cva_max;
    uint64_t swin_cva_min, swin_cva_max;
    uint32_t ninsns;
    uint32_t nhot, pool_at, ncold;
    uint16_t npool, nrel, nisl, nback, nsite, ncall_hi;
    uint16_t nconst_tlb, ntpl_got, nwft;
} HvTplHdr;

typedef struct {
    uint64_t key;
    uint32_t page_gen;
    uint32_t slab_gen;
    uint32_t off;
    uint32_t slab_idx;
} HvTplEnt;

typedef struct HvTplCache {
    pthread_mutex_t mu;
    uint8_t *slab[2];
    size_t slab_cap;
    size_t used[2];
    uint32_t slab_gen[2];
    uint32_t next_gen;
    uint32_t active;
    uint32_t nsets;
    uint32_t rr;
    HvTplEnt *sets;
} HvTplCache;

static inline uint64_t tpl_key(uint64_t pa, uint32_t flags) {
    return (pa & 0x00ffffffffffffffull) | ((uint64_t)(flags & 0x3fu) << 56);
}

static inline uint32_t tpl_set(const HvTplCache *c, uint64_t key) {
    uint64_t h = (key >> 2) * 0x9e3779b97f4a7c15ull;
    return (uint32_t)(h ^ (h >> 32)) & (c->nsets - 1u);
}

static inline size_t tpl_align8(size_t n) {
    return (n + 7u) & ~(size_t)7u;
}

void hv_tpl_init(HvMachine *m, size_t jit_bytes) {
    HvTplCache *c = calloc(1, sizeof *c);
    if (!c) return;
    int large = jit_bytes >= (32u << 20);
    c->slab_cap = large ? (16u << 20) : (256u << 10);
    c->nsets = large ? 16384u : 1024u;
    c->slab[0] = malloc(c->slab_cap);
    c->slab[1] = malloc(c->slab_cap);
    c->sets = calloc((size_t)c->nsets * 2u, sizeof *c->sets);
    if (!c->slab[0] || !c->slab[1] || !c->sets) {
        free(c->slab[0]);
        free(c->slab[1]);
        free(c->sets);
        free(c);
        return;
    }
    pthread_mutex_init(&c->mu, NULL);
    c->slab_gen[0] = 1;
    c->slab_gen[1] = 2;
    c->next_gen = 3;
    c->active = 0;
    m->tpl = c;
}

void hv_tpl_clear(HvMachine *m) {
    HvTplCache *c = m->tpl;
    if (!c) return;
    pthread_mutex_lock(&c->mu);
    c->used[0] = c->used[1] = 0;
    c->slab_gen[0] = c->next_gen++;
    c->slab_gen[1] = c->next_gen++;
    if (c->next_gen >= 0xfffffff0u) {
        memset(c->sets, 0, (size_t)c->nsets * 2u * sizeof *c->sets);
        c->slab_gen[0] = 1;
        c->slab_gen[1] = 2;
        c->next_gen = 3;
    }
    c->active = 0;
    pthread_mutex_unlock(&c->mu);
}

void hv_tpl_free(HvMachine *m) {
    HvTplCache *c = m->tpl;
    if (!c) return;
    pthread_mutex_destroy(&c->mu);
    free(c->slab[0]);
    free(c->slab[1]);
    free(c->sets);
    free(c);
    m->tpl = NULL;
}

void hv_tpl_record(HvMachine *m, const HvBlock *b) {
    Emit *e = &E;
    HvTplCache *c = m->tpl;
    if (!c || (b->flags & HV_BLOCK_NOGROUP) || !e->tpl_ok || e->flat || e->overflow) return;
    if (e->nhot > 2048 || e->pool_at > 2048 || e->npool > 256 || e->nrel > 512 ||
        e->nisl > 256 || e->nback > 128 || e->nsite > 64 || e->ncall_hi > 64 || e->nconst_tlb > 64 || e->nwft > 512)
        return;
    uint32_t vm_words = (e->npool + 63u) >> 6;
    size_t sz = sizeof(HvTplHdr);
    sz += (size_t)e->nhot * 4u;
    sz += (size_t)e->pool_at * 4u;
    sz = tpl_align8(sz);
    sz += (size_t)e->npool * 8u;
    sz += (size_t)vm_words * 8u;
    sz += (size_t)e->nsite * sizeof(HvTplSite);
    sz += (size_t)e->ncall_hi * sizeof(HvTplCallHi);
    sz += (size_t)e->nconst_tlb * sizeof(HvTplConstTlb);
    sz += (size_t)e->ntpl_got * sizeof(HvTplGot);
    sz += (size_t)e->nrel * sizeof(HvTplRel);
    sz += (size_t)e->nisl * sizeof(HvTplIsl);
    sz += (size_t)e->nback * sizeof(HvTplBack);
    sz += (size_t)e->nwft * sizeof(HvTplWft);
    sz = tpl_align8(sz);
    if (sz > c->slab_cap) return;

    uint64_t key = tpl_key(b->pa, b->flags);
    uint32_t set = tpl_set(c, key);

    pthread_mutex_lock(&c->mu);
    if (c->used[c->active] + sz > c->slab_cap) {
        c->active ^= 1u;
        c->used[c->active] = 0;
        c->slab_gen[c->active] = c->next_gen++;
        if (c->next_gen >= 0xfffffff0u) {
            memset(c->sets, 0, (size_t)c->nsets * 2u * sizeof *c->sets);
            c->slab_gen[0] = 1;
            c->slab_gen[1] = 2;
            c->next_gen = 3;
            c->used[c->active ^ 1u] = 0;
        }
    }
    uint32_t si = c->active;
    uint32_t off = (uint32_t)c->used[si];
    c->used[si] += sz;
    uint8_t *p = c->slab[si] + off;
    uint8_t *base = p;

    HvTplHdr hdr = {
        .va = b->va,
        .extra_submask = e->extra_submask,
        .win_cva_min = e->win_cva_min,
        .win_cva_max = e->win_cva_max,
        .swin_cva_min = e->swin_cva_min,
        .swin_cva_max = e->swin_cva_max,
        .ninsns = b->ninsns,
        .nhot = e->nhot,
        .pool_at = e->pool_at,
        .ncold = e->ncold,
        .npool = (uint16_t)e->npool,
        .nrel = (uint16_t)e->nrel,
        .nisl = (uint16_t)e->nisl,
        .nback = (uint16_t)e->nback,
        .nsite = (uint16_t)e->nsite,
        .ncall_hi = (uint16_t)e->ncall_hi,
        .nconst_tlb = (uint16_t)e->nconst_tlb,
        .ntpl_got = (uint16_t)e->ntpl_got,
        .nwft = (uint16_t)e->nwft,
    };
    memcpy(p, &hdr, sizeof hdr);
    p += sizeof hdr;
    if (e->nhot) {
        memcpy(p, e->hot, (size_t)e->nhot * 4u);
        p += (size_t)e->nhot * 4u;
    }
    if (e->pool_at) {
        memcpy(p, e->cold, (size_t)e->pool_at * 4u);
        p += (size_t)e->pool_at * 4u;
    }
    p = base + tpl_align8((size_t)(p - base));
    if (e->npool) {
        memcpy(p, e->pool, (size_t)e->npool * 8u);
        p += (size_t)e->npool * 8u;
        memcpy(p, e->pool_va_mask, (size_t)vm_words * 8u);
        p += (size_t)vm_words * 8u;
    }
    for (uint32_t k = 0; k < e->nsite; k++) {
        HvTplSite ts = {
            .at = e->site[k].at,
            .flags = e->site[k].flags,
            .stub = e->site[k].stub,
            .cond_at = e->site[k].cond_at,
            .slot_at = e->site[k].slot_at,
            .xslot_at = e->site[k].xslot_at,
            .xcheck_at = e->site[k].xcheck_at,
            .xkey_idx = e->site[k].xkey_idx,
            .target = e->site[k].target,
            .cold = e->site[k].cold,
            .stub_cold = e->site[k].stub_cold,
            .has_cond = e->site[k].has_cond,
            .is_cross = e->site[k].is_cross,
        };
        memcpy(p, &ts, sizeof ts);
        p += sizeof ts;
    }
    for (uint32_t k = 0; k < e->ncall_hi; k++) {
        HvTplCallHi tc = {e->call_hi[k].at, e->call_hi[k].ret, e->call_hi[k].cold, e->call_hi[k].plus1};
        memcpy(p, &tc, sizeof tc);
        p += sizeof tc;
    }
    for (uint32_t k = 0; k < e->nconst_tlb; k++) {
        HvTplConstTlb ct = {e->const_tlb[k].at, e->const_tlb[k].cva, e->const_tlb[k].el_idx, e->const_tlb[k].reg};
        memcpy(p, &ct, sizeof ct);
        p += sizeof ct;
    }
    for (uint32_t k = 0; k < e->ntpl_got; k++) {
        HvTplGot tg = {e->tpl_got[k].got_va, e->tpl_got[k].pool_idx, e->tpl_got[k].site_idx};
        memcpy(p, &tg, sizeof tg);
        p += sizeof tg;
    }
    for (uint32_t k = 0; k < e->nrel; k++) {
        HvTplRel tr = {e->rel[k].at, e->rel[k].target, e->rel[k].from_cold};
        memcpy(p, &tr, sizeof tr);
        p += sizeof tr;
    }
    for (uint32_t k = 0; k < e->nisl; k++) {
        HvTplIsl ti = {e->isl[k].at, e->isl[k].island, e->isl[k].cold};
        memcpy(p, &ti, sizeof ti);
        p += sizeof ti;
    }
    for (uint32_t k = 0; k < e->nback; k++) {
        HvTplBack tb = {e->back[k].at, e->back[k].join, e->back[k].cold};
        memcpy(p, &tb, sizeof tb);
        p += sizeof tb;
    }
    for (uint32_t k = 0; k < e->nwft; k++) {
        HvTplWft tw = {e->wft[k].hot_at, e->wft[k].cold_at};
        memcpy(p, &tw, sizeof tw);
        p += sizeof tw;
    }

    HvTplEnt *w0 = &c->sets[(size_t)set * 2u];
    HvTplEnt *w1 = w0 + 1;
    HvTplEnt *dst;
    if (w0->key == key) dst = w0;
    else if (w1->key == key) dst = w1;
    else if (w0->slab_gen != c->slab_gen[w0->slab_idx & 1u]) dst = w0;
    else if (w1->slab_gen != c->slab_gen[w1->slab_idx & 1u]) dst = w1;
    else dst = (c->rr++ & 1u) ? w1 : w0;
    uint32_t tgen = b->ram ? hv_ram_tpl_gen(b->ram, b->pg, b->pa) : b->gen;
    *dst = (HvTplEnt){.key = key, .page_gen = tgen, .slab_gen = c->slab_gen[si], .off = off, .slab_idx = si};
    pthread_mutex_unlock(&c->mu);
}

static int tpl_try_clone_inner(HvMachine *m, HvBlock *b, uint32_t max_hot, uint32_t max_cold) {
    HvTplCache *c = m->tpl;
    if (!c || (b->flags & HV_BLOCK_NOGROUP) || !hv_knob[HV_K_PATPL] || !m->chain || !hv_knob[HV_K_COMPACT] || !hv_tlb_tmajor ||
        hv_knob[HV_K_TEST2] || m->slow_mem || hv_knob[HV_K_PREDSTAT] || m->trace || m->log >= 4 ||
        m->stop_pc != ~0ull || m->stop_pc2 != ~0ull)
        return 0;

    uint64_t key = tpl_key(b->pa, b->flags);
    uint32_t set = tpl_set(c, key);
    Emit *e = &E;
    HvTplHdr hdr;
    uint64_t va_mask[4] = {0, 0, 0, 0};

    pthread_mutex_lock(&c->mu);
    HvTplEnt *w = &c->sets[(size_t)set * 2u];
    HvTplEnt *hit = NULL;
    uint32_t want_tgen = b->ram ? hv_ram_tpl_gen(b->ram, b->pg, b->pa) : b->gen;
    for (int i = 0; i < 2; i++) {
        uint32_t si = w[i].slab_idx & 1u;
        if (w[i].key == key && w[i].page_gen == want_tgen && w[i].slab_gen == c->slab_gen[si]) {
            hit = &w[i];
            break;
        }
    }
    if (!hit) {
        pthread_mutex_unlock(&c->mu);
        return 0;
    }
    const uint8_t *base = c->slab[hit->slab_idx & 1u] + hit->off;
    const uint8_t *p = base;
    memcpy(&hdr, p, sizeof hdr);
    p += sizeof hdr;
    if (((b->va ^ hdr.va) & ((1ull << HV_TLB_PAGE_BITS) - 1)) != 0 || ((b->va >> 55) & 1) != ((hdr.va >> 55) & 1) ||
        hdr.nhot > max_hot || hdr.ncold > max_cold) {
        pthread_mutex_unlock(&c->mu);
        return 0;
    }
    if (hdr.nhot) {
        memcpy(e->hot, p, (size_t)hdr.nhot * 4u);
        p += (size_t)hdr.nhot * 4u;
    }
    if (hdr.pool_at) {
        memcpy(e->cold, p, (size_t)hdr.pool_at * 4u);
        p += (size_t)hdr.pool_at * 4u;
    }
    p = base + tpl_align8((size_t)(p - base));
    uint32_t vm_words = (hdr.npool + 63u) >> 6;
    if (hdr.npool) {
        memcpy(e->pool, p, (size_t)hdr.npool * 8u);
        p += (size_t)hdr.npool * 8u;
        memcpy(va_mask, p, (size_t)vm_words * 8u);
        p += (size_t)vm_words * 8u;
    }
    for (uint32_t k = 0; k < hdr.nsite; k++) {
        HvTplSite ts;
        memcpy(&ts, p, sizeof ts);
        p += sizeof ts;
        e->site[k].slot = ~0u;
        e->site[k].at = ts.at;
        e->site[k].flags = ts.flags;
        e->site[k].stub = ts.stub;
        e->site[k].cond_at = ts.cond_at;
        e->site[k].xgen = 0;
        e->site[k].slot_at = ts.slot_at;
        e->site[k].xslot_at = ts.xslot_at;
        e->site[k].xcheck_at = ts.xcheck_at;
        e->site[k].xkey_idx = ts.xkey_idx;
        e->site[k].target = ts.target;
        e->site[k].xpg = 0;
        e->site[k].xpa = 0;
        e->site[k].xram = NULL;
        e->site[k].cold = ts.cold;
        e->site[k].stub_cold = ts.stub_cold;
        e->site[k].has_cond = ts.has_cond;
        e->site[k].xearly = 0;
        e->site[k].is_cross = ts.is_cross;
    }
    for (uint32_t k = 0; k < hdr.ncall_hi; k++) {
        HvTplCallHi tc;
        memcpy(&tc, p, sizeof tc);
        p += sizeof tc;
        e->call_hi[k].at = tc.at;
        e->call_hi[k].ret = tc.ret;
        e->call_hi[k].cold = tc.cold;
        e->call_hi[k].plus1 = tc.plus1;
    }
    for (uint32_t k = 0; k < hdr.nconst_tlb; k++) {
        HvTplConstTlb ct;
        memcpy(&ct, p, sizeof ct);
        p += sizeof ct;
        e->const_tlb[k].at = ct.at;
        e->const_tlb[k].cva = ct.cva;
        e->const_tlb[k].el_idx = ct.el_idx;
        e->const_tlb[k].reg = ct.reg;
    }
    for (uint32_t k = 0; k < hdr.ntpl_got && k < 4; k++) {
        HvTplGot tg;
        memcpy(&tg, p, sizeof tg);
        p += sizeof tg;
        e->tpl_got[k].got_va = tg.got_va;
        e->tpl_got[k].pool_idx = tg.pool_idx;
        e->tpl_got[k].site_idx = tg.site_idx;
    }
    for (uint32_t k = 0; k < hdr.nrel; k++) {
        HvTplRel tr;
        memcpy(&tr, p, sizeof tr);
        p += sizeof tr;
        e->rel[k].at = tr.at;
        e->rel[k].target = tr.target;
        e->rel[k].from_cold = tr.from_cold;
    }
    for (uint32_t k = 0; k < hdr.nisl; k++) {
        HvTplIsl ti;
        memcpy(&ti, p, sizeof ti);
        p += sizeof ti;
        e->isl[k].at = ti.at;
        e->isl[k].island = ti.island;
        e->isl[k].cold = ti.cold;
    }
    for (uint32_t k = 0; k < hdr.nback; k++) {
        HvTplBack tb;
        memcpy(&tb, p, sizeof tb);
        p += sizeof tb;
        e->back[k].at = tb.at;
        e->back[k].join = tb.join;
        e->back[k].cold = tb.cold;
    }
    for (uint32_t k = 0; k < hdr.nwft; k++) {
        HvTplWft tw;
        memcpy(&tw, p, sizeof tw);
        p += sizeof tw;
        e->wft[k].hot_at = tw.hot_at;
        e->wft[k].cold_at = tw.cold_at;
    }
    pthread_mutex_unlock(&c->mu);

    e->flat = 0;
    e->in_cold = 0;
    e->overflow = 0;
    e->flags = b->flags;
    e->slow_mem = 0;
    e->page = b->va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    e->block_va = b->va;
    e->block_pa = b->pa;
    e->no_ijc = 0;
    e->m = m;
    e->tpl_ok = 0;
    e->extra_submask = hdr.extra_submask;
    e->nhot = hdr.nhot;
    e->pool_at = hdr.pool_at;
    e->ncold = hdr.ncold;
    e->npool = hdr.npool;
    e->nrel = hdr.nrel;
    e->nisl = hdr.nisl;
    e->nback = hdr.nback;
    e->nsite = hdr.nsite;
    e->ncall_hi = hdr.ncall_hi;
    e->nconst_tlb = hdr.nconst_tlb;
    e->ntpl_got = hdr.ntpl_got;
    e->nwft = hdr.nwft;

    uint64_t delta = b->va - hdr.va;
    if (hdr.win_cva_min <= hdr.win_cva_max) {
        int wb = hv_window_enabled();
        if (!wb || !va_in_win_safe(hdr.win_cva_min + delta, wb) || !va_in_win_safe(hdr.win_cva_max + delta, wb)) {
            e->nsite = 0;
            return 0;
        }
    }
    if (hdr.swin_cva_min <= hdr.swin_cva_max) {
        /* swin_hot encodes constant chunk bit offset into swin_mask[word], so require delta == 0 (dyld shared VA). */
        if (!hv_window_has_swin(hv_window_enabled()) || delta != 0) {
            e->nsite = 0;
            return 0;
        }
    }
    for (uint32_t k = 0; k < e->ntpl_got; k++) {
        uint16_t pi = e->tpl_got[k].pool_idx, si = e->tpl_got[k].site_idx;
        uint64_t new_expected = 0;
        if (pi >= e->npool || si >= e->nsite ||
            !got_direct_target(e, e->tpl_got[k].got_va + delta, &new_expected)) {
            e->nsite = 0;
            return 0;
        }
        int new_cross = (new_expected & ~((1ull << HV_TLB_PAGE_BITS) - 1)) != e->page;
        if (new_cross != (e->site[si].is_cross != 0)) {
            e->nsite = 0;
            return 0;
        }
        e->pool[pi] = new_expected;
        e->site[si].target = new_expected - delta;
    }
    uint64_t xas[64];
    for (uint32_t k = 0; k < e->nsite; k++) {
        if (!e->site[k].is_cross) {
            xas[k] = 0;
            continue;
        }
        uint64_t new_target = e->site[k].target + delta;
        /* Cold cross-page edges whose target is not yet in iTLB keep xa == 0 instead of aborting the
           clone: xcheck_at + 3 is rewritten to `movz x7, #1` so taking that edge goes via hv_xjump_refill. */
        xas[k] = cross_addend_cold(e, new_target, e->site[k].cold);
    }

    uint32_t slots[64];
    for (uint32_t k = 0; k < e->nsite; k++) {
        uint32_t s = alloc_slot(m);
        if (s == ~0u) {
            for (uint32_t j = 0; j < k; j++) hv_slot_trash_push(m, slots[j]);
            e->nsite = 0;
            return 0;
        }
        slots[k] = s;
    }

    if (delta) {
        for (uint32_t w = 0; w < vm_words; w++) {
            uint64_t mask = va_mask[w];
            while (mask) {
                uint32_t bit = (uint32_t)__builtin_ctzll(mask);
                e->pool[(w << 6) + bit] += delta;
                mask &= mask - 1u;
            }
        }
        uint64_t dwords = delta >> 2;
        for (uint32_t k = 0; k < e->nback; k++) {
            uint32_t at = e->back[k].at;
            uint64_t pc46 = (uint64_t)e->cold[at - 1] | ((uint64_t)(e->cold[at] & 0x3fffu) << 32);
            pc46 = (pc46 + dwords) & ((1ull << 46) - 1u);
            e->cold[at - 1] = (uint32_t)pc46;
            e->cold[at] = (uint32_t)(pc46 >> 32) & 0x3fffu;
        }
        for (uint32_t k = 0; k < e->ncall_hi; k++) {
            uint64_t new_ret = e->call_hi[k].ret + delta;
            uint32_t new_off = HV_CPU_RET_TAB + (b->flags & (HV_IJC_TABLES - 1)) * HV_RET_TAB_BYTES +
                               (((uint32_t)new_ret >> 2) & ((1u << HV_RET_BITS) - 1)) * 16u;
            uint32_t new_hi = (new_off >> 12) + e->call_hi[k].plus1;
            uint32_t *warr = e->call_hi[k].cold ? e->cold : e->hot;
            warr[e->call_hi[k].at] = 0x91400000u | (new_hi << 10) | (HV_HOST_CPU << 5) | HV_SCR1;
        }
        for (uint32_t k = 0; k < e->nconst_tlb; k++) {
            uint64_t ncva = e->const_tlb[k].cva + delta;
            uint32_t code = hv_tlb_code((uint32_t)(ncva >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), e->const_tlb[k].el_idx);
            uint32_t down = (((code + 1u) * 16u) + 4095u) & ~4095u;
            uint32_t pos = down - (code + 1u) * 16u;
            uint32_t r = e->const_tlb[k].reg;
            e->hot[e->const_tlb[k].at] = 0xd1400000u | (down >> 12) << 10 | HV_HOST_CPU << 5 | r;
            e->hot[e->const_tlb[k].at + 1] = 0x91000000u | pos << 10 | r << 5 | r;
        }
    }

    uint64_t el = (b->flags & HV_BLOCK_EL1) ? 1ull : 0ull;
    for (uint32_t k = 0; k < e->nsite; k++) {
        uint32_t s = slots[k];
        uint64_t new_target = e->site[k].target + delta;
        uint64_t xa = xas[k];
        m->slots[s] = 0;
        m->slot_site[s] = 0;
        m->slot_stub[s] = 0;
        m->slot_cond[s] = 0;
        m->slot_xa[s] = xa;
        m->slot_xpa[s] = 0;
        m->slot_info[s] = (HvExitInfo){.flags = b->flags & 0x7fffffffu, .target = new_target};
        uint32_t *sw = e->site[k].stub_cold ? e->cold : e->hot;
        patch_small2(&sw[e->site[k].slot_at], HV_SCR1, s);
        if (e->site[k].is_cross) {
            patch_small2(&sw[e->site[k].xslot_at], HV_SCR1, s);
            uint32_t *xw = e->site[k].cold ? e->cold : e->hot;
            if (xa) {
                uint32_t code = hv_tlb_code((uint32_t)(new_target >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 3);
                uint32_t down = (((code + 1u) * 16u) + 4095u) & ~4095u;
                uint32_t pos = down - (code + 1u) * 16u;
                xw[e->site[k].xcheck_at] = 0xd1400000u | (down >> 12) << 10 | (HV_HOST_CPU << 5) | HV_SCR1;
                xw[e->site[k].xcheck_at + 1] = LDR_X(HV_SCR1, HV_SCR1, pos);
                e->pool[e->site[k].xkey_idx] = hv_exec_key((new_target & ~((1ull << HV_TLB_PAGE_BITS) - 1)) | el, (int64_t)xa);
            } else {
                /* Target not in iTLB during clone: force cbnz x13 at xcheck_at+4 to take xslot_at (hv_xjump_refill). */
                xw[e->site[k].xcheck_at + 3] = 0xd2800020u | HV_SCR1; /* movz x13, #1 */
            }
        }
        e->site[k].slot = s;
        e->site[k].target = new_target;
        e->site[k].xearly = 0;
    }

    b->ninsns = hdr.ninsns;
    if (m->stats_interval) {
        m->stats.words_inline += e->nhot;
        m->stats.words_ool += e->pool_at;
        m->stats.words_pool += e->npool * 2u;
    }
    return 1;
}

int hv_tpl_try_clone(HvMachine *m, HvBlock *b) {
    return tpl_try_clone_inner(m, b, MAX_WORDS, MAX_WORDS);
}

int hv_tpl_try_clone_fit(HvMachine *m, HvBlock *b, uint32_t max_hot, uint32_t max_cold) {
    return tpl_try_clone_inner(m, b, max_hot, max_cold);
}

/* ---- Same-page batch cloning on PA template hits (Wave 43b) ---- */

typedef struct {
    uint32_t slot, xgen;
    uint64_t xpg, xpa;
    HvRam *xram;
    uint8_t xearly, xsub;
} BatchSlot;

static __thread struct {
    BatchSlot s[HV_TPL_BATCH_MAX * 64];
    uint32_t n;
} BS;

int hv_tpl_plan_batch(HvMachine *m, uint64_t va0, uint64_t pa0, uint32_t flags, uint32_t gen, HvTplBatch *out) {
    HvTplCache *c = m->tpl;
    out->n = 0;
    if (!c || !hv_knob[HV_K_PATPL] || !m->chain || !hv_knob[HV_K_COMPACT] || !hv_tlb_tmajor ||
        hv_knob[HV_K_TEST2] || m->slow_mem || hv_knob[HV_K_PREDSTAT] || m->trace || m->log >= 4 ||
        m->stop_pc != ~0ull || m->stop_pc2 != ~0ull)
        return 0;

    uint64_t page_va = va0 & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    uint64_t page_pa = pa0 & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    uint32_t max_words = JIT_CHUNK_WORDS / 4u;
    if (m->jit.seg_words && max_words > m->jit.seg_words / 4u) max_words = (uint32_t)(m->jit.seg_words / 4u);

    pthread_mutex_lock(&c->mu);
    const HvTplEnt *ents[HV_TPL_BATCH_MAX];
    uint64_t key0 = tpl_key(pa0, flags);
    uint32_t set0 = tpl_set(c, key0);
    HvTplEnt *w0 = &c->sets[(size_t)set0 * 2u];
    HvTplEnt *hit0 = NULL;
    for (int i = 0; i < 2; i++) {
        uint32_t si = w0[i].slab_idx & 1u;
        if (w0[i].key == key0 && w0[i].page_gen == gen && w0[i].slab_gen == c->slab_gen[si]) {
            hit0 = &w0[i];
            break;
        }
    }
    if (!hit0) {
        pthread_mutex_unlock(&c->mu);
        return 0;
    }
    HvTplHdr hdr0;
    memcpy(&hdr0, c->slab[hit0->slab_idx & 1u] + hit0->off, sizeof hdr0);
    if (hdr0.ntpl_got || ((va0 ^ hdr0.va) & ((1ull << HV_TLB_PAGE_BITS) - 1)) != 0 || ((va0 >> 55) & 1) != ((hdr0.va >> 55) & 1)) {
        pthread_mutex_unlock(&c->mu);
        return 0;
    }
    out->va[0] = va0;
    out->pa[0] = pa0;
    out->nhot[0] = hdr0.nhot;
    out->ncold[0] = hdr0.ncold;
    out->extra_submask[0] = hdr0.extra_submask;
    ents[0] = hit0;
    out->n = 1;
    out->total_hot = hdr0.nhot;
    out->total_cold = hdr0.ncold;
    out->total_wft = hdr0.nwft;

    if (!hv_knob[HV_K_TEST1]) {
        for (uint32_t qi = 0; qi < out->n && out->n < HV_TPL_BATCH_MAX; qi++) {
            const uint8_t *base = c->slab[ents[qi]->slab_idx & 1u] + ents[qi]->off;
            HvTplHdr hdr;
            memcpy(&hdr, base, sizeof hdr);
            uint64_t delta = out->va[qi] - hdr.va;
            const uint8_t *p = base + sizeof hdr + (size_t)hdr.nhot * 4u + (size_t)hdr.pool_at * 4u;
            p = base + tpl_align8((size_t)(p - base));
            uint32_t vm_words = (hdr.npool + 63u) >> 6;
            p += (size_t)hdr.npool * 8u + (size_t)vm_words * 8u;
            for (uint32_t k = 0; k < hdr.nsite && out->n < HV_TPL_BATCH_MAX; k++) {
                HvTplSite ts;
                memcpy(&ts, p + (size_t)k * sizeof ts, sizeof ts);
                if (ts.is_cross) continue;
                uint64_t tva = ts.target + delta;
                if ((tva & ~((1ull << HV_TLB_PAGE_BITS) - 1)) != page_va) continue;
                int dup = 0;
                for (uint32_t j = 0; j < out->n; j++)
                    if (out->va[j] == tva) { dup = 1; break; }
                if (dup) continue;
                uint64_t tpa = page_pa | (tva & ((1ull << HV_TLB_PAGE_BITS) - 1));
                if (hv_block_find_live(m, hv_block_hash(tva, tpa, flags), tva, tpa, flags)) continue;
                HvRam *bram = hv_ram_lookup(m, tpa);
                uint32_t b_tgen = bram ? hv_ram_tpl_gen(bram, (tpa - bram->pa) >> HV_TLB_PAGE_BITS, tpa) : gen;
                uint64_t tkey = tpl_key(tpa, flags);
                uint32_t tset = tpl_set(c, tkey);
                HvTplEnt *tw = &c->sets[(size_t)tset * 2u];
                HvTplEnt *thit = NULL;
                for (int wi = 0; wi < 2; wi++) {
                    uint32_t si = tw[wi].slab_idx & 1u;
                    if (tw[wi].key == tkey && tw[wi].page_gen == b_tgen && tw[wi].slab_gen == c->slab_gen[si]) {
                        thit = &tw[wi];
                        break;
                    }
                }
                if (!thit) continue;
                HvTplHdr thdr;
                memcpy(&thdr, c->slab[thit->slab_idx & 1u] + thit->off, sizeof thdr);
                if (thdr.ntpl_got || ((tva ^ thdr.va) & ((1ull << HV_TLB_PAGE_BITS) - 1)) != 0 ||
                    ((tva >> 55) & 1) != ((thdr.va >> 55) & 1))
                    continue;
                if (out->total_hot + thdr.nhot + out->total_cold + thdr.ncold > max_words) continue;
                uint32_t idx = out->n++;
                out->va[idx] = tva;
                out->pa[idx] = tpa;
                out->nhot[idx] = thdr.nhot;
                out->ncold[idx] = thdr.ncold;
                out->extra_submask[idx] = thdr.extra_submask;
                ents[idx] = thit;
                out->total_hot += thdr.nhot;
                out->total_cold += thdr.ncold;
                out->total_wft += thdr.nwft;
            }
        }
    }
    pthread_mutex_unlock(&c->mu);
    return 1;
}

int hv_translate_batch_reserve(HvMachine *m, HvTplBatch *batch) {
    BS.n = 0;
    if (chunk_take(m, batch->total_hot, batch->total_cold, batch->total_wft, &batch->hot_base, &batch->cold_base) != 0) return -1;
    batch->seg = m->jit.seg_words ? chunk.seg : 0u;
    uint32_t *hp = batch->hot_base;
    uint32_t *cp = batch->cold_base;
    /* Assign addresses in reverse BFS order (matching dispatch.c's k = batch.n - 1 .. 0 loop) so
       hv_translate_batch_place_one publishes wft_base entries in strictly ascending fault_off order. */
    for (int i = (int)batch->n - 1; i >= 0; i--) {
        batch->dst[i] = hp;
        batch->cold[i] = cp;
        hp += batch->nhot[i];
        cp += batch->ncold[i];
    }
    return 0;
}

void hv_translate_batch_place_one(HvMachine *m, HvBlock *b, uint32_t *dst, uint32_t *cold,
                                  const uint64_t *bva, uint32_t *const *bcode, uint32_t bcount) {
    Emit *e = &E;
    for (uint32_t k = 0; k < e->nrel; k++) {
        uint32_t at = e->rel[k].at, target = e->rel[k].target;
        if (e->rel[k].from_cold) patch_branch(&e->cold[at], (dst + target) - (cold + at));
        else patch_branch(&e->hot[at], (cold + target) - (dst + at));
    }
    for (uint32_t k = 0; k < e->nisl; k++) {
        uint32_t at = e->isl[k].at, *from = (e->isl[k].cold ? cold : dst) + at;
        patch_branch(&(e->isl[k].cold ? e->cold : e->hot)[at], chunk.islands + 2 * e->isl[k].island - from);
    }
    for (uint32_t k = 0; k < e->nback; k++) {
        uint32_t at = e->back[k].at, *w = &e->cold[at];
        uint32_t *join_p = (!e->back[k].cold ? dst : cold) + e->back[k].join;
        *w = (*w & 0x3fff) | (uint32_t)((cold + at - 3) - join_p) << 14;
    }
    for (uint32_t k = 0; k < e->nsite && !m->trace; k++) {
        uint32_t slot = e->site[k].slot;
        uint64_t t = e->site[k].target;
        uint64_t xa = m->slot_xa[slot];
        if (e->site[k].flags != b->flags || t == m->stop_pc || t == m->stop_pc2) continue;
        const uint32_t *code = NULL;
        if (!xa) {
            if (t == b->va) code = dst;
            else {
                int same_slice = (((b->va ^ t) & ~0x7ffull) == 0);
                if (!same_slice) e->site[k].has_cond = 0;
                if (same_slice) {
                    for (uint32_t bi = 0; bi < bcount; bi++)
                        if (bva[bi] == t) { code = bcode[bi]; break; }
                }
                if (!code) {
                    uint64_t pa = (b->pa & ~((1ull << HV_TLB_PAGE_BITS) - 1)) | (t & ((1ull << HV_TLB_PAGE_BITS) - 1));
                    HvBlock *tb = hv_block_find_live(m, hv_block_hash(t, pa, b->flags), t, pa, b->flags);
                    if (tb) {
                        code = tb->code;
                        if (!same_slice && b->ram) {
                            e->site[k].xram = b->ram;
                            e->site[k].xpg = b->pg;
                            e->site[k].xpa = pa;
                            e->site[k].xgen = tb->gen;
                            e->site[k].xsub = tb->sub_idx;
                            e->site[k].xearly = 1;
                        }
                    }
                }
            }
        } else {
            uint64_t tpage = t & ~((1ull << HV_TLB_PAGE_BITS) - 1);
            const uint8_t *host = (const uint8_t *)(uintptr_t)(tpage + xa);
            HvRam *tram = ram_of_host_tr(m, host);
            if (tram) {
                uint64_t page_pa = tram->pa + (uint64_t)(host - tram->host);
                uint64_t tpg = (page_pa - tram->pa) >> HV_TLB_PAGE_BITS;
                uint64_t tpa = page_pa | (t & ((1ull << HV_TLB_PAGE_BITS) - 1));
                HvBlock *tb = hv_block_find_live(m, hv_block_hash(t, tpa, b->flags), t, tpa, b->flags);
                if (tb) {
                    code = tb->code;
                    e->site[k].xram = tram;
                    e->site[k].xpg = tpg;
                    e->site[k].xpa = tpa;
                    e->site[k].xgen = tb->gen;
                    e->site[k].xsub = tb->sub_idx;
                    e->site[k].xearly = 1;
                }
            }
        }
        if (!code) continue;
        m->slots[slot] = (uint64_t)(uintptr_t)code;
        uint32_t at = e->site[k].at;
        int64_t off = code - ((e->site[k].cold ? cold : dst) + at);
        if (off >= -(1 << 25) && off < (1 << 25)) {
            uint32_t *warr = e->site[k].cold ? e->cold : e->hot;
            warr[at] = (off == 1 || (off == 2 && !e->site[k].cold && at + 1 < e->nhot && warr[at + 1] == 0xd503201fu))
                     ? 0xd503201fu
                     : (0x14000000u | (uint32_t)(off & 0x3ffffff));
        }
        if (!xa && e->site[k].has_cond) hv_branch_retarget(&e->hot[e->site[k].cond_at], code - (dst + e->site[k].cond_at));
        if (m->stats_interval) m->stats.chained_early++;
    }
    hv_jit_write(&m->jit, dst, e->hot, e->nhot * 4);
    hv_jit_write(&m->jit, cold, e->cold, e->pool_at * 4);
    hv_jit_write(&m->jit, cold + e->pool_at, e->pool, e->npool * 8);
    wft_publish(m, dst, cold, e);
    b->code = dst;
    for (uint32_t k = 0; k < e->nsite; k++) {
        uint32_t idx = e->site[k].slot;
        m->slot_site[idx] = hv_slot_enc(m, (e->site[k].cold ? cold : dst) + e->site[k].at);
        m->slot_stub[idx] = hv_slot_enc(m, (e->site[k].stub_cold ? cold : dst) + e->site[k].stub);
        int same_slice_cond = e->site[k].has_cond && !e->site[k].is_cross && (((b->va ^ e->site[k].target) & ~0x7ffull) == 0);
        m->slot_cond[idx] = same_slice_cond ? hv_slot_enc(m, dst + e->site[k].cond_at) : 0u;
        BS.s[BS.n++] = (BatchSlot){
            .slot = idx,
            .xgen = e->site[k].xgen,
            .xpg = e->site[k].xpg,
            .xpa = e->site[k].xpa,
            .xram = e->site[k].xram,
            .xearly = e->site[k].xearly,
            .xsub = e->site[k].xsub,
        };
    }
    e->nsite = 0;
}

void hv_translate_batch_finish(HvMachine *m, const HvTplBatch *batch) {
    hv_jit_finish2(&m->jit, batch->hot_base, batch->total_hot, batch->cold_base, batch->total_cold);
}

void hv_translate_batch_discard_slots(HvMachine *m) {
    for (uint32_t k = 0; k < BS.n; k++) {
        uint32_t idx = BS.s[k].slot;
        m->slots[idx] = 0;
        m->slot_site[idx] = 0;
        m->slot_stub[idx] = 0;
        m->slot_cond[idx] = 0;
        m->slot_xa[idx] = 0;
        m->slot_xpa[idx] = 0;
        hv_slot_trash_push(m, idx);
    }
    BS.n = 0;
}

int hv_translate_batch_commit_slots(HvMachine *m, uint32_t seg) {
    if (!BS.n) return 0;
    if (m->seg_slots_len[seg] + BS.n > m->seg_slots_cap[seg]) {
        uint32_t cap = m->seg_slots_cap[seg] ? m->seg_slots_cap[seg] * 2u : 4096u;
        while (cap < m->seg_slots_len[seg] + BS.n) cap *= 2u;
        uint32_t *arr = realloc(m->seg_slots[seg], (size_t)cap * sizeof *arr);
        if (!arr) return -1;
        m->seg_slots[seg] = arr;
        m->seg_slots_cap[seg] = cap;
    }
    for (uint32_t k = 0; k < BS.n; k++) {
        uint32_t idx = BS.s[k].slot;
        m->seg_slots[seg][m->seg_slots_len[seg]++] = idx;
        if (m->slots[idx]) {
            if (BS.s[k].xearly) {
                HvRam *tram = BS.s[k].xram;
                uint64_t tpg = BS.s[k].xpg;
                if (hv_ram_block_gen(tram, tpg, BS.s[k].xsub) != BS.s[k].xgen) {
                    m->slots[idx] = 0;
                    uint32_t *site = hv_slot_dec(m, m->slot_site[idx]);
                    uint32_t *stub = hv_slot_dec(m, m->slot_stub[idx]);
                    if (site && stub) {
                        uint32_t insn = 0x14000000u | (uint32_t)((stub - site) & 0x3ffffff);
                        hv_jit_write(&m->jit, site, &insn, 4);
                        hv_jit_finish_branch(&m->jit, site);
                    }
                    continue;
                }
                m->slot_xpa[idx] = hv_xpa_enc(m, BS.s[k].xram, BS.s[k].xpg, BS.s[k].xpa);
                hv_slot_xlist_insert(m, seg, tram, tpg, idx);
                if (m->stats_interval) m->stats.xchained++;
            }
            uint32_t tseg = hv_jit_seg_of(m, (const uint32_t *)(uintptr_t)m->slots[idx]);
            if (tseg != seg) hv_slot_tlist_insert(m, seg, tseg, idx);
        }
    }
    BS.n = 0;
    return 0;
}
