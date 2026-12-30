#include "interp.h"

#include <pthread.h>
#include <stdint.h>
#include <string.h>

#include "classify.h"
#include "exception.h"
#include "machine.h"
#include "memop.h"
#include "mmu.h"
#include "sysreg.h"

/* ---- Static RO SIMD/FP/Crypto thunk interface (core/interp_simd.S) ---- */

typedef struct HvSimdFrame {
    __uint128_t v[4]; /* v0=Vd(in/out), v1=Vn, v2=Vm, v3=Va */
    uint64_t gpr;     /* x0 (in/out) */
    uint64_t nzcv;    /* out NZCV */
} HvSimdFrame;

_Static_assert(offsetof(HvSimdFrame, v) == 0, "HvSimdFrame layout");
_Static_assert(offsetof(HvSimdFrame, gpr) == 64, "HvSimdFrame layout");
_Static_assert(offsetof(HvSimdFrame, nzcv) == 72, "HvSimdFrame layout");

extern const uint32_t hv_simd_keys[];
extern const uint32_t hv_simd_count;
extern void hv_simd_exec_thunk(HvSimdFrame *frame, uint32_t index);

/* Open-addressed O(1) lookup table from canonical SIMD/FP/Crypto word -> thunk index. */
#define SIMD_HT_BITS 14u
#define SIMD_HT_SIZE (1u << SIMD_HT_BITS)
#define SIMD_HT_MASK (SIMD_HT_SIZE - 1u)

static struct {
    uint32_t key;
    uint16_t idx;
} simd_ht[SIMD_HT_SIZE];

static pthread_once_t simd_ht_once = PTHREAD_ONCE_INIT;

static inline uint32_t simd_hash(uint32_t k) {
    k ^= k >> 16;
    k *= 0x85ebca6bu;
    k ^= k >> 13;
    return k & SIMD_HT_MASK;
}

static void simd_ht_init(void) {
    uint32_t n = hv_simd_count;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t k = hv_simd_keys[i];
        uint32_t s = simd_hash(k);
        while (simd_ht[s].key) s = (s + 1u) & SIMD_HT_MASK;
        simd_ht[s].key = k;
        simd_ht[s].idx = (uint16_t)i;
    }
}

static inline int simd_thunk_find(uint32_t key) {
    uint32_t s = simd_hash(key);
    for (;;) {
        uint32_t k = simd_ht[s].key;
        if (k == key) return (int)simd_ht[s].idx;
        if (!k) return -1;
        s = (s + 1u) & SIMD_HT_MASK;
    }
}

/* ---- Register / bit helpers ---- */

static inline uint64_t gpr_r(const HvCpu *cpu, uint32_t r) {
    return r == 31u ? 0ull : cpu->x[r];
}

static inline void gpr_w(HvCpu *cpu, uint32_t r, uint64_t v) {
    if (r != 31u) cpu->x[r] = v;
}

static inline uint64_t gpr_sp_r(const HvCpu *cpu, uint32_t r) {
    return r == 31u ? cpu->sp : cpu->x[r];
}

static inline void gpr_sp_w(HvCpu *cpu, uint32_t r, uint64_t v) {
    if (r == 31u) cpu->sp = v;
    else cpu->x[r] = v;
}

static inline int64_t sext64(uint64_t v, int bits) {
    return (int64_t)(v << (64 - bits)) >> (64 - bits);
}

static inline uint64_t ror64(uint64_t v, uint32_t s) {
    s &= 63u;
    return s ? (v >> s) | (v << (64u - s)) : v;
}

static inline uint32_t ror32(uint32_t v, uint32_t s) {
    s &= 31u;
    return s ? (v >> s) | (v << (32u - s)) : v;
}

static inline uint64_t strip_pac(uint64_t v) {
    uint64_t sign = (v >> 55) & 1ull;
    uint64_t fill = sign ? 0x007f000000000000ull : 0ull;
    return (v & ~0x007f000000000000ull) | fill;
}

static inline int cond_holds(uint64_t nzcv, uint32_t cond) {
    uint32_t n = (uint32_t)((nzcv >> 31) & 1u);
    uint32_t z = (uint32_t)((nzcv >> 30) & 1u);
    uint32_t c = (uint32_t)((nzcv >> 29) & 1u);
    uint32_t v = (uint32_t)((nzcv >> 28) & 1u);
    int r;
    switch (cond >> 1) {
    case 0: r = (int)z; break;                      /* EQ / NE */
    case 1: r = (int)c; break;                      /* CS / CC */
    case 2: r = (int)n; break;                      /* MI / PL */
    case 3: r = (int)v; break;                      /* VS / VC */
    case 4: r = (int)(c && !z); break;              /* HI / LS */
    case 5: r = (int)(n == v); break;               /* GE / LT */
    case 6: r = (int)(n == v && !z); break;         /* GT / LE */
    default: return 1;                              /* AL / NV both hold */
    }
    return (cond & 1u) ? !r : r;
}

static inline uint64_t add_with_carry(uint64_t x, uint64_t y, uint32_t carry_in, uint32_t sf, uint64_t *nzcv_out) {
    if (sf) {
        __uint128_t sum = (__uint128_t)x + (__uint128_t)y + (__uint128_t)carry_in;
        uint64_t res = (uint64_t)sum;
        if (nzcv_out) {
            uint64_t n = (res >> 63) & 1ull;
            uint64_t z = (res == 0ull) ? 1ull : 0ull;
            uint64_t c = (uint64_t)(sum >> 64) & 1ull;
            uint64_t v = (((x ^ res) & (y ^ res)) >> 63) & 1ull;
            *nzcv_out = (n << 31) | (z << 30) | (c << 29) | (v << 28);
        }
        return res;
    } else {
        uint32_t x32 = (uint32_t)x;
        uint32_t y32 = (uint32_t)y;
        uint64_t sum = (uint64_t)x32 + (uint64_t)y32 + (uint64_t)carry_in;
        uint32_t res = (uint32_t)sum;
        if (nzcv_out) {
            uint64_t n = (res >> 31) & 1ull;
            uint64_t z = (res == 0u) ? 1ull : 0ull;
            uint64_t c = (sum >> 32) & 1ull;
            uint64_t v = (((x32 ^ res) & (y32 ^ res)) >> 31) & 1ull;
            *nzcv_out = (n << 31) | (z << 30) | (c << 29) | (v << 28);
        }
        return (uint64_t)res;
    }
}

/* Arm ARM DecodeBitMasks(N, imms, immr, immediate). Returns 1 on valid, 0 on undef. */
static inline int decode_bitmasks(uint32_t n, uint32_t imms, uint32_t immr, int immediate, uint32_t sf,
                                  uint64_t *wmask_out, uint64_t *tmask_out) {
    uint32_t not_imms = (~imms) & 0x3fu;
    uint32_t comb = (n << 6) | not_imms;
    if (comb == 0u) return 0;
    uint32_t len = 31u - (uint32_t)__builtin_clz(comb);
    if (len < 1u) return 0;
    if (!sf && len > 5u) return 0;
    uint32_t esize = 1u << len;
    uint32_t levels = esize - 1u;
    uint32_t s = imms & levels;
    uint32_t r = immr & levels;
    if (immediate && s == levels) return 0;

    uint32_t diff = (s - r) & levels;
    uint64_t welem = (s == 63u) ? ~0ull : ((1ull << (s + 1u)) - 1ull);
    uint64_t telem = (diff == 63u) ? ~0ull : ((1ull << (diff + 1u)) - 1ull);

    /* Rotate welem right by r within esize bits. */
    if (r) {
        if (esize == 64u) welem = (welem >> r) | (welem << (64u - r));
        else welem = ((welem >> r) | (welem << (esize - r))) & ((1ull << esize) - 1ull);
    }

    /* Replicate esize-bit pattern up to 64 bits. */
    uint64_t wmask = welem;
    uint64_t tmask = telem;
    for (uint32_t sz = esize; sz < 64u; sz <<= 1) {
        wmask |= wmask << sz;
        tmask |= tmask << sz;
    }
    if (!sf) {
        wmask &= 0xffffffffull;
        tmask &= 0xffffffffull;
    }
    if (wmask_out) *wmask_out = wmask;
    if (tmask_out) *tmask_out = tmask;
    return 1;
}

static inline uint64_t shift_reg(uint64_t v, uint32_t shift_type, uint32_t amount, uint32_t sf) {
    if (sf) {
        amount &= 63u;
        switch (shift_type) {
        case 0: return v << amount;
        case 1: return v >> amount;
        case 2: return (uint64_t)((int64_t)v >> amount);
        default: return ror64(v, amount);
        }
    } else {
        uint32_t v32 = (uint32_t)v;
        amount &= 31u;
        switch (shift_type) {
        case 0: return (uint64_t)(v32 << amount);
        case 1: return (uint64_t)(v32 >> amount);
        case 2: return (uint64_t)(uint32_t)((int32_t)v32 >> amount);
        default: return (uint64_t)ror32(v32, amount);
        }
    }
}

static inline uint64_t extend_reg(uint64_t v, uint32_t option, uint32_t shift, uint32_t sf) {
    uint64_t ext;
    switch (option) {
    case 0: ext = (uint8_t)v; break;
    case 1: ext = (uint16_t)v; break;
    case 2: ext = (uint32_t)v; break;
    case 3: ext = v; break;
    case 4: ext = (uint64_t)(int64_t)(int8_t)v; break;
    case 5: ext = (uint64_t)(int64_t)(int16_t)v; break;
    case 6: ext = (uint64_t)(int64_t)(int32_t)v; break;
    default: ext = v; break;
    }
    ext <<= shift;
    return sf ? ext : (uint64_t)(uint32_t)ext;
}

static inline uint32_t crc32_step(uint32_t acc, uint64_t data, uint32_t bytes, uint32_t poly) {
    for (uint32_t i = 0; i < bytes; i++) {
        acc ^= (uint32_t)((data >> (i * 8u)) & 0xffu);
        for (int b = 0; b < 8; b++)
            acc = (acc & 1u) ? ((acc >> 1) ^ poly) : (acc >> 1);
    }
    return acc;
}

static inline uint64_t rbit64(uint64_t x) {
    x = ((x >> 1) & 0x5555555555555555ull) | ((x & 0x5555555555555555ull) << 1);
    x = ((x >> 2) & 0x3333333333333333ull) | ((x & 0x3333333333333333ull) << 2);
    x = ((x >> 4) & 0x0f0f0f0f0f0f0f0full) | ((x & 0x0f0f0f0f0f0f0f0full) << 4);
    return __builtin_bswap64(x);
}

static inline uint32_t rbit32(uint32_t x) {
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
    return __builtin_bswap32(x);
}

/* ---- FP trap check matching core/translate.c ---- */

static inline int fp_trapped(const HvCpu *cpu) {
    uint32_t fpen = (uint32_t)((cpu->cpacr_el1 >> 20) & 3u);
    return fpen == 0u || fpen == 2u || (fpen == 1u && cpu->el == 0u);
}

static inline int is_fp_insn(uint32_t insn) {
    uint32_t op0 = (insn >> 25) & 0xfu;
    if ((op0 & 0x7u) == 0x7u) return 1;
    if ((op0 & 0x5u) == 0x4u && ((insn >> 26) & 1u)) return 1;
    return 0;
}

/* ---- IEEE 754 VFPExpandImm helpers ---- */

static inline uint16_t vfp_expand_imm16(uint32_t imm8) {
    uint32_t a = (imm8 >> 7) & 1u;
    uint32_t b = (imm8 >> 6) & 1u;
    uint32_t cd = (imm8 >> 4) & 3u;
    uint32_t efgh = imm8 & 0xfu;
    return (uint16_t)((a << 15) | ((b ^ 1u) << 14) | ((b ? 3u : 0u) << 12) | (cd << 10) | (efgh << 6));
}

static inline uint32_t vfp_expand_imm32(uint32_t imm8) {
    uint32_t a = (imm8 >> 7) & 1u;
    uint32_t b = (imm8 >> 6) & 1u;
    uint32_t cd = (imm8 >> 4) & 3u;
    uint32_t efgh = imm8 & 0xfu;
    return (a << 31) | ((b ^ 1u) << 30) | ((b ? 0x1fu : 0u) << 25) | (cd << 23) | (efgh << 19);
}

static inline uint64_t vfp_expand_imm64(uint32_t imm8) {
    uint64_t a = (imm8 >> 7) & 1u;
    uint64_t b = (imm8 >> 6) & 1u;
    uint64_t cd = (imm8 >> 4) & 3u;
    uint64_t efgh = imm8 & 0xfu;
    return (a << 63) | ((b ^ 1ull) << 62) | ((b ? 0xffull : 0ull) << 54) | (cd << 52) | (efgh << 48);
}

/* ---- SIMD / FP / Crypto execution ---- */

static int exec_simd_fp(HvCpu *cpu, uint32_t insn, uint64_t pc) {
    pthread_once(&simd_ht_once, simd_ht_init);

    uint32_t rd = insn & 31u;
    uint32_t rn = (insn >> 5) & 31u;
    uint32_t rm = (insn >> 16) & 31u;
    uint32_t ra = (insn >> 10) & 31u;

    /* ---- Scalar FP (bits 30=0, 28=1 -> (insn & 0x50000000) == 0x10000000) ---- */
    if ((insn & 0x50000000u) == 0x10000000u) {
        if ((insn >> 29) & 1u) goto undef;
        uint32_t sf = insn >> 31;
        uint32_t type = (insn >> 22) & 3u;

        /* 1. Scalar FP 3-source (FMADD/FMSUB/FNMADD/FNMSUB) */
        if ((insn >> 24) & 1u) {
            if (sf || type == 2u) goto undef;
            uint32_t canon = (insn & ~0x001f7fffu) | (2u << 16) | (3u << 10) | (1u << 5);
            int idx = simd_thunk_find(canon);
            if (idx < 0) goto undef;
            HvSimdFrame f;
            f.v[0] = cpu->v[rd];
            f.v[1] = cpu->v[rn];
            f.v[2] = cpu->v[rm];
            f.v[3] = cpu->v[ra];
            f.gpr = 0;
            hv_simd_exec_thunk(&f, (uint32_t)idx);
            cpu->v[rd] = f.v[0];
            cpu->pc = pc + 4;
            return 0;
        }

        /* 2. Scalar FP <-> fixed-point */
        if (!((insn >> 21) & 1u)) {
            uint32_t op = (insn >> 16) & 7u;
            int gpr_src = (op == 2u || op == 3u);
            uint32_t canon = (insn & ~0x000003ffu) | (gpr_src ? 0u : (1u << 5));
            int idx = simd_thunk_find(canon);
            if (idx < 0) goto undef;
            HvSimdFrame f;
            f.v[0] = cpu->v[rd];
            f.v[1] = gpr_src ? 0 : cpu->v[rn];
            f.v[2] = 0;
            f.v[3] = 0;
            f.gpr = gpr_src ? gpr_r(cpu, rn) : 0;
            hv_simd_exec_thunk(&f, (uint32_t)idx);
            if (gpr_src) cpu->v[rd] = f.v[0];
            else gpr_w(cpu, rd, f.gpr);
            cpu->pc = pc + 4;
            return 0;
        }

        /* 3. Scalar FP <-> integer (FCVT*, SCVTF, UCVTF, FMOV, FJCVTZS) */
        if (((insn >> 10) & 0x3fu) == 0u) {
            uint32_t rmode = (insn >> 19) & 3u;
            uint32_t op = (insn >> 16) & 7u;
            int gpr_src = (op == 2u || op == 3u || op == 7u);
            uint32_t canon = (insn & ~0x000003ffu) | (gpr_src ? 0u : (1u << 5));
            int idx = simd_thunk_find(canon);
            if (idx < 0) goto undef;
            HvSimdFrame f;
            f.v[0] = cpu->v[rd];
            f.v[1] = gpr_src ? 0 : cpu->v[rn];
            f.v[2] = 0;
            f.v[3] = 0;
            f.gpr = gpr_src ? gpr_r(cpu, rn) : 0;
            hv_simd_exec_thunk(&f, (uint32_t)idx);
            if (gpr_src) {
                cpu->v[rd] = f.v[0];
            } else {
                gpr_w(cpu, rd, f.gpr);
                if (rmode == 3u && op == 6u) cpu->nzcv = f.nzcv & 0xf0000000ull; /* FJCVTZS */
            }
            cpu->pc = pc + 4;
            return 0;
        }

        if (sf || type == 2u) goto undef;
        uint32_t low2 = (insn >> 10) & 3u;

        /* 4. FCCMP / FCCMPE */
        if (low2 == 1u) {
            uint32_t cond = (insn >> 12) & 0xfu;
            if (!cond_holds(cpu->nzcv, cond)) {
                cpu->nzcv = (uint64_t)(insn & 0xfu) << 28;
            } else {
                uint32_t op_e = (insn >> 4) & 1u;
                uint32_t canon = 0x1e202000u | (type << 22) | (2u << 16) | (1u << 5) | (op_e << 4);
                int idx = simd_thunk_find(canon);
                if (idx < 0) goto undef;
                HvSimdFrame f = {.v = {0, cpu->v[rn], cpu->v[rm], 0}, .gpr = 0};
                hv_simd_exec_thunk(&f, (uint32_t)idx);
                cpu->nzcv = f.nzcv & 0xf0000000ull;
            }
            cpu->pc = pc + 4;
            return 0;
        }

        /* 5. FCSEL */
        if (low2 == 3u) {
            uint32_t cond = (insn >> 12) & 0xfu;
            uint32_t src = cond_holds(cpu->nzcv, cond) ? rn : rm;
            uint64_t v = (uint64_t)cpu->v[src];
            if (type == 0u) v = (uint32_t)v;
            else if (type == 3u) v = (uint16_t)v;
            cpu->v[rd] = (__uint128_t)v;
            cpu->pc = pc + 4;
            return 0;
        }

        /* 6. Scalar FP 2-source */
        if (low2 == 2u) {
            uint32_t canon = (insn & ~0x001f03ffu) | (2u << 16) | (1u << 5);
            int idx = simd_thunk_find(canon);
            if (idx < 0) goto undef;
            HvSimdFrame f = {.v = {cpu->v[rd], cpu->v[rn], cpu->v[rm], 0}, .gpr = 0};
            hv_simd_exec_thunk(&f, (uint32_t)idx);
            cpu->v[rd] = f.v[0];
            cpu->pc = pc + 4;
            return 0;
        }

        /* 7. Scalar FMOV (immediate) */
        if ((insn >> 12) & 1u) {
            if (rn != 0u) goto undef;
            uint32_t imm8 = (insn >> 13) & 0xffu;
            uint64_t v = type == 0u ? (uint64_t)vfp_expand_imm32(imm8)
                       : type == 1u ? vfp_expand_imm64(imm8)
                                    : (uint64_t)vfp_expand_imm16(imm8);
            cpu->v[rd] = (__uint128_t)v;
            cpu->pc = pc + 4;
            return 0;
        }

        /* 8. FCMP / FCMPE */
        if ((insn >> 13) & 1u) {
            if (((insn >> 14) & 3u) != 0u || (insn & 7u) != 0u) goto undef;
            uint32_t opc = (insn >> 3) & 3u;
            uint32_t canon = 0x1e202000u | (type << 22) | (((opc & 1u) ? 0u : 2u) << 16) | (1u << 5) | (opc << 3);
            int idx = simd_thunk_find(canon);
            if (idx < 0) goto undef;
            HvSimdFrame f = {.v = {0, cpu->v[rn], (opc & 1u) ? 0 : cpu->v[rm], 0}, .gpr = 0};
            hv_simd_exec_thunk(&f, (uint32_t)idx);
            cpu->nzcv = f.nzcv & 0xf0000000ull;
            cpu->pc = pc + 4;
            return 0;
        }

        /* 9. Scalar FP 1-source */
        {
            uint32_t canon = (insn & ~0x000003ffu) | (1u << 5);
            int idx = simd_thunk_find(canon);
            if (idx < 0) goto undef;
            HvSimdFrame f = {.v = {cpu->v[rd], cpu->v[rn], 0, 0}, .gpr = 0};
            hv_simd_exec_thunk(&f, (uint32_t)idx);
            cpu->v[rd] = f.v[0];
            cpu->pc = pc + 4;
            return 0;
        }
    }

    /* ---- Crypto SHA512 / SHA3 (bit 31 == 1) ---- */
    if (insn >> 31) {
        if ((insn & 0xffe00000u) == 0xce800000u) { /* XAR */
            uint32_t imm6 = (insn >> 10) & 0x3fu;
            uint64_t vn[2], vm[2], vd[2];
            memcpy(vn, &cpu->v[rn], 16);
            memcpy(vm, &cpu->v[rm], 16);
            vd[0] = ror64(vn[0] ^ vm[0], imm6);
            vd[1] = ror64(vn[1] ^ vm[1], imm6);
            memcpy(&cpu->v[rd], vd, 16);
            cpu->pc = pc + 4;
            return 0;
        }
        uint32_t canon;
        HvSimdFrame f = {.v = {cpu->v[rd], cpu->v[rn], 0, 0}, .gpr = 0};
        if ((insn & 0xffc08000u) == 0xce000000u) { /* EOR3, BCAX */
            f.v[2] = cpu->v[rm];
            f.v[3] = cpu->v[ra];
            canon = (insn & ~0x001f7fffu) | (2u << 16) | (3u << 10) | (1u << 5);
        } else if ((insn & 0xffe0f000u) == 0xce608000u) { /* SHA512H/H2/SU1, RAX1 */
            f.v[2] = cpu->v[rm];
            canon = (insn & ~0x001f03ffu) | (2u << 16) | (1u << 5);
        } else if ((insn & 0xfffffc00u) == 0xcec08000u) { /* SHA512SU0 */
            canon = (insn & ~0x000003ffu) | (1u << 5);
        } else {
            goto undef;
        }
        int idx = simd_thunk_find(canon);
        if (idx < 0) goto undef;
        hv_simd_exec_thunk(&f, (uint32_t)idx);
        cpu->v[rd] = f.v[0];
        cpu->pc = pc + 4;
        return 0;
    }

    uint32_t q = (insn >> 30) & 1u;
    uint32_t u = (insn >> 29) & 1u;
    uint32_t scalar = (insn >> 28) & 1u;
    uint32_t size = (insn >> 22) & 3u;

    /* ---- Bit 24 == 1: Indexed, Shift by imm, Modified imm ---- */
    if ((insn >> 24) & 1u) {
        if (!((insn >> 10) & 1u)) {
            /* Indexed element: extract selected element into lane 0 of f.v[2] and execute index-0 thunk. */
            uint32_t op = (insn >> 12) & 0xfu;
            int is_fmlal = !scalar && size == 2u && (u ? (op == 8u || op == 12u) : (op == 0u || op == 4u));
            int is_fcmla = !scalar && u && (op & 9u) == 1u;
            uint32_t h = (insn >> 11) & 1u;
            uint32_t l = (insn >> 21) & 1u;
            uint32_t m = (insn >> 20) & 1u;
            HvSimdFrame f = {.v = {cpu->v[rd], cpu->v[rn], 0, 0}, .gpr = 0};
            uint32_t canon;
            if (is_fmlal || (size <= 1u && !is_fcmla)) {
                uint32_t vm = (insn >> 16) & 0xfu;
                uint32_t el = (h << 2) | (l << 1) | m;
                uint16_t lanes[8];
                memcpy(lanes, &cpu->v[vm], 16);
                f.v[2] = (__uint128_t)lanes[el];
                canon = (insn & ~0x003f0bffu) | (2u << 16) | (1u << 5);
            } else if (is_fcmla) {
                uint32_t vm = (insn >> 16) & 0x1fu;
                if (size == 1u) {
                    if (!q && h) goto undef;
                    uint32_t el = (h << 1) | l;
                    uint32_t lanes[4];
                    memcpy(lanes, &cpu->v[vm], 16);
                    f.v[2] = (__uint128_t)lanes[el];
                } else if (size == 2u) {
                    if (!q || l) goto undef;
                    uint64_t lanes[2];
                    memcpy(lanes, &cpu->v[vm], 16);
                    f.v[2] = (__uint128_t)lanes[h];
                } else {
                    goto undef;
                }
                canon = (insn & ~0x003f0bffu) | (2u << 16) | (1u << 5);
            } else if (size == 2u) {
                uint32_t vm = (insn >> 16) & 0x1fu;
                uint32_t el = (h << 1) | l;
                uint32_t lanes[4];
                memcpy(lanes, &cpu->v[vm], 16);
                f.v[2] = (__uint128_t)lanes[el];
                canon = (insn & ~0x003f0bffu) | (2u << 16) | (1u << 5);
            } else {
                /* size == 3 (FP64) */
                if (!q || l) goto undef;
                uint32_t vm = (insn >> 16) & 0x1fu;
                uint64_t lanes[2];
                memcpy(lanes, &cpu->v[vm], 16);
                f.v[2] = (__uint128_t)lanes[h];
                canon = (insn & ~0x003f0bffu) | (2u << 16) | (1u << 5);
            }
            int idx = simd_thunk_find(canon);
            if (idx < 0) goto undef;
            hv_simd_exec_thunk(&f, (uint32_t)idx);
            cpu->v[rd] = f.v[0];
            cpu->pc = pc + 4;
            return 0;
        }

        if ((insn >> 23) & 1u) goto undef;
        if ((insn >> 19) & 0xfu) {
            /* Shift by immediate (vector + scalar, including FP fixed-point & saturating shifts). */
            uint32_t canon = (insn & ~0x000003ffu) | (1u << 5);
            int idx = simd_thunk_find(canon);
            if (idx < 0) goto undef;
            HvSimdFrame f = {.v = {cpu->v[rd], cpu->v[rn], 0, 0}, .gpr = 0};
            hv_simd_exec_thunk(&f, (uint32_t)idx);
            cpu->v[rd] = f.v[0];
            cpu->pc = pc + 4;
            return 0;
        }

        /* Modified immediate (MOVI, MVNI, ORR, BIC, FMOV) */
        if (scalar) goto undef;
        uint32_t cmode = (insn >> 12) & 0xfu;
        uint32_t o2 = (insn >> 11) & 1u;
        if (o2 && (u || cmode != 15u)) goto undef;
        if (!o2 && u && cmode == 15u && !q) goto undef;

        uint32_t imm8 = (((insn >> 16) & 7u) << 5) | ((insn >> 5) & 0x1fu);
        uint64_t imm64 = 0;
        int mode = 0; /* 0=MOVI, 1=MVNI, 2=ORR, 3=BIC */
        if (cmode < 8u) {
            uint32_t w = imm8 << ((cmode >> 1) * 8u);
            imm64 = ((uint64_t)w << 32) | w;
            mode = (cmode & 1u) ? (u ? 3 : 2) : (u ? 1 : 0);
        } else if (cmode < 12u) {
            uint32_t h = imm8 << (((cmode >> 1) & 1u) * 8u);
            uint32_t w = (h << 16) | h;
            imm64 = ((uint64_t)w << 32) | w;
            mode = (cmode & 1u) ? (u ? 3 : 2) : (u ? 1 : 0);
        } else if (cmode < 14u) {
            uint32_t w = cmode == 12u ? ((imm8 << 8) | 0xffu) : ((imm8 << 16) | 0xffffu);
            imm64 = ((uint64_t)w << 32) | w;
            mode = u ? 1 : 0;
        } else if (cmode == 14u) {
            if (!u) {
                imm64 = (uint64_t)imm8 * 0x0101010101010101ull;
            } else {
                for (int b = 0; b < 8; b++)
                    if ((imm8 >> b) & 1u) imm64 |= 0xffull << (b * 8);
            }
            mode = 0;
        } else {
            if (o2) {
                uint64_t h = vfp_expand_imm16(imm8);
                imm64 = h | (h << 16) | (h << 32) | (h << 48);
            } else if (!u) {
                uint64_t w = vfp_expand_imm32(imm8);
                imm64 = w | (w << 32);
            } else {
                imm64 = vfp_expand_imm64(imm8);
            }
            mode = 0;
        }

        uint64_t dst[2];
        memcpy(dst, &cpu->v[rd], 16);
        switch (mode) {
        case 0: dst[0] = imm64; dst[1] = q ? imm64 : 0ull; break;
        case 1: dst[0] = ~imm64; dst[1] = q ? ~imm64 : 0ull; break;
        case 2: dst[0] |= imm64; dst[1] = q ? (dst[1] | imm64) : 0ull; break;
        default: dst[0] &= ~imm64; dst[1] = q ? (dst[1] & ~imm64) : 0ull; break;
        }
        memcpy(&cpu->v[rd], dst, 16);
        cpu->pc = pc + 4;
        return 0;
    }

    /* ---- AES / SHA1 / SHA256 ---- */
    if ((insn & 0xffffcc00u) == 0x4e284800u || (insn & 0xffffcc00u) == 0x5e280800u) {
        uint32_t canon = (insn & ~0x000003ffu) | (1u << 5);
        int idx = simd_thunk_find(canon);
        if (idx < 0) goto undef;
        HvSimdFrame f = {.v = {cpu->v[rd], cpu->v[rn], 0, 0}, .gpr = 0};
        hv_simd_exec_thunk(&f, (uint32_t)idx);
        cpu->v[rd] = f.v[0];
        cpu->pc = pc + 4;
        return 0;
    }
    if ((insn & 0xffe08c00u) == 0x5e000000u) {
        uint32_t canon = (insn & ~0x001f03ffu) | (2u << 16) | (1u << 5);
        int idx = simd_thunk_find(canon);
        if (idx < 0) goto undef;
        HvSimdFrame f = {.v = {cpu->v[rd], cpu->v[rn], cpu->v[rm], 0}, .gpr = 0};
        hv_simd_exec_thunk(&f, (uint32_t)idx);
        cpu->v[rd] = f.v[0];
        cpu->pc = pc + 4;
        return 0;
    }

    /* ---- Bit 24 == 0, Bit 21 == 0 ---- */
    if (!((insn >> 21) & 1u)) {
        uint32_t b15 = (insn >> 15) & 1u;
        uint32_t op = (insn >> 11) & 0xfu;

        if (!((insn >> 10) & 1u)) {
            if (scalar || b15) goto undef;
            if (u) { /* EXT */
                if (size != 0u || (!q && ((insn >> 14) & 1u))) goto undef;
                uint32_t imm4 = (insn >> 11) & 0xfu;
                uint32_t nbytes = q ? 16u : 8u;
                uint8_t cat[32], out[16] = {0};
                memcpy(cat, &cpu->v[rn], nbytes);
                memcpy(cat + nbytes, &cpu->v[rm], nbytes);
                memcpy(out, cat + imm4, nbytes);
                memcpy(&cpu->v[rd], out, 16);
                cpu->pc = pc + 4;
                return 0;
            }
            if (!((insn >> 11) & 1u)) { /* TBL / TBX */
                if (size != 0u) goto undef;
                uint32_t len = ((insn >> 13) & 3u) + 1u;
                uint32_t is_tbx = (insn >> 12) & 1u;
                uint32_t nbytes = q ? 16u : 8u;
                uint8_t tbl[64], idx_b[16], cur_d[16], out[16] = {0};
                for (uint32_t k = 0; k < len; k++) memcpy(tbl + k * 16u, &cpu->v[(rn + k) & 31u], 16);
                memcpy(idx_b, &cpu->v[rm], 16);
                memcpy(cur_d, &cpu->v[rd], 16);
                uint32_t tlen = len * 16u;
                for (uint32_t i = 0; i < nbytes; i++)
                    out[i] = idx_b[i] < tlen ? tbl[idx_b[i]] : (is_tbx ? cur_d[i] : 0u);
                memcpy(&cpu->v[rd], out, 16);
                cpu->pc = pc + 4;
                return 0;
            }
            /* UZP1/2, TRN1/2, ZIP1/2 -> thunk */
            uint32_t canon = (insn & ~0x001f03ffu) | (2u << 16) | (1u << 5);
            int idx = simd_thunk_find(canon);
            if (idx < 0) goto undef;
            HvSimdFrame f = {.v = {cpu->v[rd], cpu->v[rn], cpu->v[rm], 0}, .gpr = 0};
            hv_simd_exec_thunk(&f, (uint32_t)idx);
            cpu->v[rd] = f.v[0];
            cpu->pc = pc + 4;
            return 0;
        }

        if (b15 || size != 0u) {
            /* 3-same-extra or FP16 3-same -> thunk */
            uint32_t canon = (insn & ~0x001f03ffu) | (2u << 16) | (1u << 5);
            int idx = simd_thunk_find(canon);
            if (idx < 0) goto undef;
            HvSimdFrame f = {.v = {cpu->v[rd], cpu->v[rn], cpu->v[rm], 0}, .gpr = 0};
            hv_simd_exec_thunk(&f, (uint32_t)idx);
            cpu->v[rd] = f.v[0];
            cpu->pc = pc + 4;
            return 0;
        }

        /* AdvSIMD copy (DUP elem, DUP gen, INS gen, INS elem, SMOV, UMOV) */
        uint32_t imm5 = (insn >> 16) & 0x1fu;
        if (!(imm5 & 0xfu)) goto undef;
        uint32_t sz = (uint32_t)__builtin_ctz(imm5 & 0xfu);
        uint32_t esize = 1u << sz;
        uint32_t index = imm5 >> (sz + 1u);

        if (scalar) {
            if (u || op != 0u) goto undef;
            uint8_t vn_b[16], out[16] = {0};
            memcpy(vn_b, &cpu->v[rn], 16);
            memcpy(out, vn_b + index * esize, esize);
            memcpy(&cpu->v[rd], out, 16);
            cpu->pc = pc + 4;
            return 0;
        }
        if (u) {
            if (!q) goto undef;
            uint32_t src_idx = op >> sz;
            uint8_t vn_b[16], vd_b[16];
            memcpy(vn_b, &cpu->v[rn], 16);
            memcpy(vd_b, &cpu->v[rd], 16);
            memcpy(vd_b + index * esize, vn_b + src_idx * esize, esize);
            memcpy(&cpu->v[rd], vd_b, 16);
            cpu->pc = pc + 4;
            return 0;
        }
        switch (op) {
        case 0u: { /* DUP (element) */
            if (!q && !(imm5 & 7u)) goto undef;
            uint8_t vn_b[16], out[16] = {0};
            memcpy(vn_b, &cpu->v[rn], 16);
            uint32_t nbytes = q ? 16u : 8u;
            for (uint32_t off = 0; off < nbytes; off += esize)
                memcpy(out + off, vn_b + index * esize, esize);
            memcpy(&cpu->v[rd], out, 16);
            cpu->pc = pc + 4;
            return 0;
        }
        case 1u: { /* DUP (general) */
            if (!q && !(imm5 & 7u)) goto undef;
            uint64_t val = gpr_r(cpu, rn);
            uint8_t out[16] = {0};
            uint32_t nbytes = q ? 16u : 8u;
            for (uint32_t off = 0; off < nbytes; off += esize)
                memcpy(out + off, &val, esize);
            memcpy(&cpu->v[rd], out, 16);
            cpu->pc = pc + 4;
            return 0;
        }
        case 3u: { /* INS (general) */
            if (!q) goto undef;
            uint64_t val = gpr_r(cpu, rn);
            uint8_t vd_b[16];
            memcpy(vd_b, &cpu->v[rd], 16);
            memcpy(vd_b + index * esize, &val, esize);
            memcpy(&cpu->v[rd], vd_b, 16);
            cpu->pc = pc + 4;
            return 0;
        }
        case 5u: { /* SMOV */
            if (!((imm5 & 3u) || (q && (imm5 & 4u)))) goto undef;
            uint8_t vn_b[16];
            memcpy(vn_b, &cpu->v[rn], 16);
            uint64_t raw = 0;
            memcpy(&raw, vn_b + index * esize, esize);
            int64_t sv = sext64(raw, (int)(esize * 8u));
            gpr_w(cpu, rd, q ? (uint64_t)sv : (uint64_t)(uint32_t)sv);
            cpu->pc = pc + 4;
            return 0;
        }
        case 7u: { /* UMOV */
            if (!(q ? (imm5 & 0xfu) == 8u : (imm5 & 7u) != 0u)) goto undef;
            uint8_t vn_b[16];
            memcpy(vn_b, &cpu->v[rn], 16);
            uint64_t raw = 0;
            memcpy(&raw, vn_b + index * esize, esize);
            gpr_w(cpu, rd, raw);
            cpu->pc = pc + 4;
            return 0;
        }
        default:
            goto undef;
        }
    }

    /* ---- Bit 24 == 0, Bit 21 == 1: 3-same, 3-diff, 2-reg misc / pairwise / across ---- */
    {
        uint32_t canon;
        HvSimdFrame f = {.v = {cpu->v[rd], cpu->v[rn], 0, 0}, .gpr = 0};
        if (((insn >> 10) & 1u) || !((insn >> 11) & 1u)) {
            /* 3-same or 3-diff */
            f.v[2] = cpu->v[rm];
            canon = (insn & ~0x001f03ffu) | (2u << 16) | (1u << 5);
        } else {
            /* 2-reg misc / FP16 misc / pairwise / across */
            canon = (insn & ~0x000003ffu) | (1u << 5);
        }
        int idx = simd_thunk_find(canon);
        if (idx < 0) goto undef;
        hv_simd_exec_thunk(&f, (uint32_t)idx);
        cpu->v[rd] = f.v[0];
        cpu->pc = pc + 4;
        return 0;
    }

undef:
    hv_raise_undef(cpu, pc);
    return HV_EXIT_EXCEPTION;
}

/* ---- Fast inline SW-TLB data path for single/pair loads & stores ---- */

static inline uint8_t *fast_tlb_host(HvCpu *cpu, uint64_t va, uint32_t bytes, int is_store,
                                     int table, int tmajor, int slow_or_watch) {
    if (__builtin_expect(slow_or_watch, 0)) return NULL;
    if (__builtin_expect((va & ((1ull << HV_TLB_PAGE_BITS) - 1u)) + bytes > (1ull << HV_TLB_PAGE_BITS), 0))
        return NULL;
    if (__builtin_expect(va + bytes < va, 0)) return NULL;

    uint32_t slot = (uint32_t)((va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1u));
    uint32_t code = tmajor ? ((uint32_t)table << HV_TLB_BITS) | slot : (slot << 2) | (uint32_t)table;
    HvTlbEntry *e = &cpu->tlb[HV_TLB_ENTRIES - 1u - code];
    uint64_t want = (va & ~((1ull << HV_TLB_PAGE_BITS) - 1u)) - HV_TLB_ADJ;
    uint64_t tag = e->tag;

    if (__builtin_expect(is_store ? (tag == want) : ((tag | 1ull) == want), 1))
        return (uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);

    /* Cold miss: try lightweight TLB refill (populates SW-TLB and 64-128 KB neighbors). */
    uint32_t rflags = (is_store ? 1u : 0u) | ((uint32_t)table << 1) | ((bytes - 1u) << 3);
    if (hv_tlb_refill(cpu, va, rflags) == 0) {
        tag = e->tag;
        if (is_store ? (tag == want) : ((tag | 1ull) == want))
            return (uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
    }
    return NULL;
}

static inline uint64_t mem_extend(uint64_t v, uint32_t size, uint32_t sign) {
    int bits = 8 << size;
    if (sign == 64u) return (uint64_t)sext64(v, bits);
    if (sign == 32u) return (uint64_t)(uint32_t)sext64(v, bits);
    return bits == 64 ? v : (v & ((1ull << bits) - 1ull));
}

static inline int exec_memory(HvCpu *cpu, uint32_t insn, uint64_t pc,
                              int table, int tmajor, int slow_or_watch) {
    uint32_t v = (insn >> 26) & 1u;

    /* Fast path 1: Load/Store Register (unsigned offset, unscaled imm9, pre/post-index, reg offset). */
    if (__builtin_expect((insn & 0x38000000u) == 0x38000000u, 1)) {
        uint32_t raw_size = insn >> 30;
        uint32_t opc = (insn >> 22) & 3u;
        uint32_t bit24 = (insn >> 24) & 1u;
        uint32_t bit21 = (insn >> 21) & 1u;

        /* Skip atomics, LDAPR, LDRA, unprivileged LDTR/STTR, and prefetch (handled below / by hv_mem_emulate). */
        if (!bit24 && bit21 && (((insn >> 10) & 3u) != 2u)) goto slow;
        if (!v && opc == 2u && raw_size == 3u) {
            /* PRFM / PRFUM */
            if (bit24 || (bit21 && ((insn >> 10) & 3u) == 2u) || (!bit21 && ((insn >> 10) & 3u) == 0u)) {
                cpu->pc = pc + 4;
                return 0;
            }
            goto slow;
        }
        if (!bit24 && !bit21 && ((insn >> 10) & 3u) == 2u) goto slow; /* LDTR/STTR or unallocated SIMD */

        uint32_t size, is_store = 0, sign = 0;
        if (v) {
            if (opc & 2u) {
                if (raw_size != 0u) goto slow;
                size = 4u;
            } else {
                size = raw_size;
            }
            is_store = !(opc & 1u);
        } else {
            size = raw_size;
            if (opc == 0u) is_store = 1u;
            else if (opc == 2u) sign = 64u;
            else if (opc == 3u) {
                if (size >= 2u) goto slow;
                sign = 32u;
            }
        }

        uint32_t bytes = 1u << size;
        uint32_t rn = (insn >> 5) & 31u;
        uint32_t rt = insn & 31u;
        uint64_t base = gpr_sp_r(cpu, rn);
        uint64_t va;
        int wb_mode = 0; /* 0=none, 1=pre, 2=post */
        int64_t imm = 0;

        if (bit24) {
            va = base + ((uint64_t)((insn >> 10) & 0xfffu) << size);
        } else if (bit21) {
            uint32_t option = (insn >> 13) & 7u;
            if (!(option & 2u)) goto slow;
            uint32_t rm = (insn >> 16) & 31u;
            uint32_t sh = ((insn >> 12) & 1u) ? size : 0u;
            uint64_t mval = gpr_r(cpu, rm);
            if (option == 2u) mval = (uint32_t)mval;
            else if (option == 6u) mval = (uint64_t)(int64_t)(int32_t)mval;
            va = base + (mval << sh);
        } else {
            imm = sext64((insn >> 12) & 0x1ffu, 9);
            uint32_t sub = (insn >> 10) & 3u;
            if (sub == 0u) {
                va = base + (uint64_t)imm;
            } else if (sub == 1u) {
                va = base;
                wb_mode = 2;
            } else {
                va = base + (uint64_t)imm;
                wb_mode = 1;
            }
        }

        uint8_t *host = fast_tlb_host(cpu, va, bytes, (int)is_store, table, tmajor, slow_or_watch);
        if (__builtin_expect(host != NULL, 1)) {
            if (is_store) {
                if (!v) {
                    uint64_t val = gpr_r(cpu, rt);
                    switch (size) {
                    case 3u: memcpy(host, &val, 8); break;
                    case 2u: memcpy(host, &val, 4); break;
                    case 1u: memcpy(host, &val, 2); break;
                    default: *host = (uint8_t)val; break;
                    }
                } else {
                    memcpy(host, &cpu->v[rt], bytes);
                }
                if (wb_mode == 1) gpr_sp_w(cpu, rn, va);
                else if (wb_mode == 2) gpr_sp_w(cpu, rn, base + (uint64_t)imm);
            } else {
                if (!v) {
                    uint64_t val = 0;
                    switch (size) {
                    case 3u: memcpy(&val, host, 8); break;
                    case 2u: memcpy(&val, host, 4); break;
                    case 1u: memcpy(&val, host, 2); break;
                    default: val = *host; break;
                    }
                    if (sign) val = mem_extend(val, size, sign);
                    if (wb_mode == 1) gpr_sp_w(cpu, rn, va);
                    else if (wb_mode == 2) gpr_sp_w(cpu, rn, base + (uint64_t)imm);
                    gpr_w(cpu, rt, val);
                } else {
                    __uint128_t tmp = 0;
                    memcpy(&tmp, host, bytes);
                    if (wb_mode == 1) gpr_sp_w(cpu, rn, va);
                    else if (wb_mode == 2) gpr_sp_w(cpu, rn, base + (uint64_t)imm);
                    cpu->v[rt] = tmp;
                }
            }
            cpu->pc = pc + 4;
            return 0;
        }
        goto slow;
    }

    /* Fast path 2: Load/Store Register Pair (LDP/STP/LDNP/STNP/LDPSW). */
    if ((insn & 0x38000000u) == 0x28000000u) {
        uint32_t opc = insn >> 30;
        uint32_t l = (insn >> 22) & 1u;
        uint32_t mode = (insn >> 23) & 3u;
        if (opc == 3u) goto slow;
        uint32_t size, sign = 0;
        if (v) {
            size = 2u + opc;
        } else if (opc == 1u) {
            if (!l || mode == 0u) goto slow;
            size = 2u;
            sign = 64u;
        } else {
            size = opc ? 3u : 2u;
        }
        uint32_t esize = 1u << size;
        uint32_t bytes = esize * 2u;
        uint32_t rn = (insn >> 5) & 31u;
        uint32_t rt = insn & 31u;
        uint32_t rt2 = (insn >> 10) & 31u;
        int64_t imm = sext64((insn >> 15) & 0x7fu, 7) << size;
        uint64_t base = gpr_sp_r(cpu, rn);
        uint64_t va = (mode == 1u) ? base : (base + (uint64_t)imm);
        uint8_t *host = fast_tlb_host(cpu, va, bytes, !l, table, tmajor, slow_or_watch);
        if (__builtin_expect(host != NULL, 1)) {
            if (!l) {
                if (v) {
                    memcpy(host, &cpu->v[rt], esize);
                    memcpy(host + esize, &cpu->v[rt2], esize);
                } else {
                    uint64_t a = gpr_r(cpu, rt), b = gpr_r(cpu, rt2);
                    memcpy(host, &a, esize);
                    memcpy(host + esize, &b, esize);
                }
                if (mode == 3u) gpr_sp_w(cpu, rn, va);
                else if (mode == 1u) gpr_sp_w(cpu, rn, base + (uint64_t)imm);
            } else {
                if (v) {
                    __uint128_t a = 0, b = 0;
                    memcpy(&a, host, esize);
                    memcpy(&b, host + esize, esize);
                    if (mode == 3u) gpr_sp_w(cpu, rn, va);
                    else if (mode == 1u) gpr_sp_w(cpu, rn, base + (uint64_t)imm);
                    cpu->v[rt] = a;
                    cpu->v[rt2] = b;
                } else {
                    uint64_t a = 0, b = 0;
                    memcpy(&a, host, esize);
                    memcpy(&b, host + esize, esize);
                    a = mem_extend(a, size, sign);
                    b = mem_extend(b, size, sign);
                    if (mode == 3u) gpr_sp_w(cpu, rn, va);
                    else if (mode == 1u) gpr_sp_w(cpu, rn, base + (uint64_t)imm);
                    gpr_w(cpu, rt, a);
                    gpr_w(cpu, rt2, b);
                }
            }
            cpu->pc = pc + 4;
            return 0;
        }
        goto slow;
    }

    /* Fast path 3: Load Register (literal) and PRFM (literal). */
    if ((insn & 0x3b000000u) == 0x18000000u) {
        uint32_t opc = insn >> 30;
        if (!v && opc == 3u) { /* PRFM (literal) */
            cpu->pc = pc + 4;
            return 0;
        }
        if (v && opc == 3u) goto slow;
        uint32_t size = v ? (2u + opc) : (opc == 1u ? 3u : 2u);
        uint32_t sign = (!v && opc == 2u) ? 64u : 0u;
        uint32_t bytes = 1u << size;
        uint64_t va = pc + (uint64_t)(sext64((insn >> 5) & 0x7ffffu, 19) * 4);
        uint8_t *host = fast_tlb_host(cpu, va, bytes, 0, table, tmajor, slow_or_watch);
        if (__builtin_expect(host != NULL, 1)) {
            uint32_t rt = insn & 31u;
            if (v) {
                __uint128_t tmp = 0;
                memcpy(&tmp, host, bytes);
                cpu->v[rt] = tmp;
            } else {
                uint64_t val = 0;
                memcpy(&val, host, bytes);
                gpr_w(cpu, rt, mem_extend(val, size, sign));
            }
            cpu->pc = pc + 4;
            return 0;
        }
        goto slow;
    }

slow:
    if (hv_mem_emulate(cpu, insn, pc) != 0) return HV_EXIT_EXCEPTION;
    cpu->pc = pc + 4;
    return 0;
}

/* ---- 1-entry interpreter instruction page cache ---- */

typedef struct InterpICache {
    uint64_t lo;
    uint64_t len;
    const uint32_t *base;
    uint32_t el;
    int tlb_table;
    int tlb_tmajor;
    int slow_or_watch;
    int fp_trap;
    int async_check;
} InterpICache;

static inline void icache_refresh_ctx(const HvCpu *cpu, InterpICache *ic) {
    const HvMachine *m = cpu->m;
    ic->tlb_table = hv_tlb_table(cpu, (int)cpu->el);
    ic->tlb_tmajor = hv_tlb_tmajor;
    ic->slow_or_watch = (m && (m->slow_mem || m->watch_va || m->watch_pa)) ? 1 : 0;
    ic->fp_trap = fp_trapped(cpu);
}

static inline void icache_invalidate(const HvCpu *cpu, InterpICache *ic) {
    ic->len = 0;
    ic->base = NULL;
    ic->async_check = 1;
    icache_refresh_ctx(cpu, ic);
}

static __attribute__((noinline)) int fetch_insn_slow(HvCpu *cpu, InterpICache *ic, uint64_t pc, uint32_t *out) {
    uint64_t pa;
    uint32_t avail;
    const uint32_t *code = hv_mmu_fetch(cpu, pc, &pa, &avail);
    if (__builtin_expect(!code, 0)) {
        icache_invalidate(cpu, ic);
        return HV_EXIT_EXCEPTION;
    }
    *out = *code;

    /* Populate 1-entry i-cache: whole 16 KB page if iTLB holds it, else [pc, pc + avail*4). */
    uint64_t pmask = (1ull << HV_TLB_PAGE_BITS) - 1ull;
    uint64_t page_va = pc & ~pmask;
    HvTlbEntry *t = hv_tlb_ent(cpu, (uint32_t)(pc >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1u), 3);
    if (t->tag == hv_exec_key(page_va | (uint64_t)(cpu->el != 0u), t->addend)) {
        ic->lo = page_va;
        ic->len = 1ull << HV_TLB_PAGE_BITS;
        ic->base = (const uint32_t *)(uintptr_t)(page_va + (uint64_t)t->addend);
    } else {
        ic->lo = pc;
        ic->len = (uint64_t)avail * 4ull;
        ic->base = code;
    }
    ic->el = cpu->el;
    return 0;
}

static inline int fetch_insn(HvCpu *cpu, InterpICache *ic, uint64_t pc, uint32_t *out) {
    if (__builtin_expect((pc - ic->lo) < ic->len && (pc & 3ull) == 0ull && cpu->el == ic->el, 1)) {
        *out = ic->base[(pc - ic->lo) >> 2];
        return 0;
    }
    return fetch_insn_slow(cpu, ic, pc, out);
}

/* ---- Core single-instruction executor (assumes host FPCR/FPSR are guest's) ---- */

static inline int interp_step_one(HvCpu *cpu, InterpICache *ic) {
    uint64_t pc = cpu->pc;
    uint32_t insn;
    if (__builtin_expect(fetch_insn(cpu, ic, pc, &insn) != 0, 0)) return HV_EXIT_EXCEPTION;

    /* Legacy VMM compatibility hook (matches core/translate.c). */
    if (__builtin_expect(insn == 0x1a9f07e8u && cpu->el == 1u && cpu->m && cpu->m->cpus[0] &&
                             cpu->m->compat_match && cpu->m->compat_match(cpu->m->cpus[0], pc),
                         0)) {
        cpu->x[8] = (cpu->nzcv & (1ull << 30)) == 0ull;
        if (cpu->m->compat_apply) cpu->m->compat_apply(cpu);
        cpu->pc = pc + 4;
        return 0;
    }

    /* Check CPACR_EL1.FPEN trapping for FP/SIMD ops and FP loads/stores. */
    if (__builtin_expect(ic->fp_trap && is_fp_insn(insn), 0)) {
        if (hv_classify(insn) == HV_INSN_UNDEFINED) {
            hv_raise_undef(cpu, pc);
            icache_invalidate(cpu, ic);
            return HV_EXIT_EXCEPTION;
        }
        hv_raise_sync(cpu, HV_EC_FP_ACCESS, (1u << 24) | (0xeu << 20), 0, pc);
        icache_invalidate(cpu, ic);
        return HV_EXIT_EXCEPTION;
    }

    uint32_t op0 = (insn >> 25) & 0xfu;

    /* ---- 100x: Data Processing (Immediate) ---- */
    if ((op0 & 0xeu) == 0x8u) {
        uint32_t op = (insn >> 23) & 7u;
        uint32_t rd = insn & 31u;
        uint32_t sf = insn >> 31;

        switch (op) {
        case 0u:
        case 1u: { /* ADR / ADRP */
            int64_t imm = sext64((((insn >> 5) & 0x7ffffu) << 2) | ((insn >> 29) & 3u), 21);
            uint64_t val = sf ? ((pc & ~0xfffull) + ((uint64_t)imm << 12)) : (pc + (uint64_t)imm);
            gpr_w(cpu, rd, val);
            cpu->pc = pc + 4;
            return 0;
        }
        case 2u: { /* ADD/ADDS/SUB/SUBS (immediate) */
            uint32_t sub = (insn >> 30) & 1u;
            uint32_t s = (insn >> 29) & 1u;
            uint32_t sh = (insn >> 22) & 1u;
            uint32_t rn = (insn >> 5) & 31u;
            uint64_t imm = (uint64_t)((insn >> 10) & 0xfffu) << (sh ? 12u : 0u);
            uint64_t lhs = gpr_sp_r(cpu, rn);
            uint64_t rhs = sub ? ~imm : imm;
            uint64_t res = add_with_carry(lhs, rhs, sub, sf, s ? &cpu->nzcv : NULL);
            if (s) gpr_w(cpu, rd, res);
            else gpr_sp_w(cpu, rd, res);
            cpu->pc = pc + 4;
            return 0;
        }
        case 4u: { /* Logical (immediate): AND/ORR/EOR/ANDS */
            uint32_t opc = (insn >> 29) & 3u;
            uint32_t n = (insn >> 22) & 1u;
            uint32_t immr = (insn >> 16) & 0x3fu;
            uint32_t imms = (insn >> 10) & 0x3fu;
            uint32_t rn = (insn >> 5) & 31u;
            uint64_t imm;
            if (!decode_bitmasks(n, imms, immr, 1, sf, &imm, NULL)) goto undef;
            uint64_t lhs = gpr_r(cpu, rn);
            if (!sf) lhs = (uint32_t)lhs;
            uint64_t res;
            switch (opc) {
            case 0u: res = lhs & imm; gpr_sp_w(cpu, rd, res); break;
            case 1u: res = lhs | imm; gpr_sp_w(cpu, rd, res); break;
            case 2u: res = lhs ^ imm; gpr_sp_w(cpu, rd, res); break;
            default:
                res = lhs & imm;
                cpu->nzcv = ((sf ? (res >> 63) : ((res >> 31) & 1ull)) << 31) | ((res == 0ull ? 1ull : 0ull) << 30);
                gpr_w(cpu, rd, res);
                break;
            }
            cpu->pc = pc + 4;
            return 0;
        }
        case 5u: { /* Move wide: MOVN / MOVZ / MOVK */
            uint32_t opc = (insn >> 29) & 3u;
            uint32_t hw = (insn >> 21) & 3u;
            if (opc == 1u || (!sf && (hw & 2u))) goto undef;
            uint32_t shift = hw * 16u;
            uint64_t imm16 = (insn >> 5) & 0xffffu;
            uint64_t res;
            if (opc == 0u) {
                res = ~(imm16 << shift);
            } else if (opc == 2u) {
                res = imm16 << shift;
            } else {
                res = (gpr_r(cpu, rd) & ~(0xffffull << shift)) | (imm16 << shift);
            }
            if (!sf) res = (uint32_t)res;
            gpr_w(cpu, rd, res);
            cpu->pc = pc + 4;
            return 0;
        }
        case 6u: { /* Bitfield: SBFM / BFM / UBFM */
            uint32_t opc = (insn >> 29) & 3u;
            uint32_t n = (insn >> 22) & 1u;
            uint32_t immr = (insn >> 16) & 0x3fu;
            uint32_t imms = (insn >> 10) & 0x3fu;
            uint32_t rn = (insn >> 5) & 31u;
            if (opc == 3u || n != sf || (!sf && ((immr | imms) & 32u))) goto undef;
            uint64_t wmask, tmask;
            if (!decode_bitmasks(n, imms, immr, 0, sf, &wmask, &tmask)) goto undef;
            uint64_t src = sf ? gpr_r(cpu, rn) : (uint32_t)gpr_r(cpu, rn);
            uint64_t dst = (opc == 1u) ? (sf ? gpr_r(cpu, rd) : (uint32_t)gpr_r(cpu, rd)) : 0ull;
            uint64_t rot = sf ? ror64(src, immr) : (uint64_t)ror32((uint32_t)src, immr);
            uint64_t bot = (dst & ~wmask) | (rot & wmask);
            uint64_t top = (opc == 0u) ? (((src >> imms) & 1ull) ? (sf ? ~0ull : 0xffffffffull) : 0ull) : dst;
            uint64_t res = (top & ~tmask) | (bot & tmask);
            if (!sf) res = (uint32_t)res;
            gpr_w(cpu, rd, res);
            cpu->pc = pc + 4;
            return 0;
        }
        case 7u: { /* EXTR */
            uint32_t opc = (insn >> 29) & 3u;
            uint32_t n = (insn >> 22) & 1u;
            uint32_t o0 = (insn >> 21) & 1u;
            uint32_t rm = (insn >> 16) & 31u;
            uint32_t lsb = (insn >> 10) & 0x3fu;
            uint32_t rn = (insn >> 5) & 31u;
            if (opc != 0u || o0 != 0u || n != sf || (!sf && (lsb & 32u))) goto undef;
            uint64_t vn = gpr_r(cpu, rn), vm = gpr_r(cpu, rm);
            uint64_t res;
            if (sf) {
                res = lsb ? ((vn << (64u - lsb)) | (vm >> lsb)) : vm;
            } else {
                uint32_t n32 = (uint32_t)vn, m32 = (uint32_t)vm;
                res = (uint64_t)(lsb ? ((n32 << (32u - lsb)) | (m32 >> lsb)) : m32);
            }
            gpr_w(cpu, rd, res);
            cpu->pc = pc + 4;
            return 0;
        }
        default:
            goto undef;
        }
    }

    /* ---- 101x: Branches, Exception, System ---- */
    if ((op0 & 0xeu) == 0xau) {
        if ((insn & 0x7c000000u) == 0x14000000u) { /* B, BL */
            int64_t off = sext64(insn & 0x3ffffffu, 26) << 2;
            if (insn >> 31) cpu->x[30] = pc + 4;
            if (off <= 0) ic->async_check = 1;
            cpu->pc = pc + (uint64_t)off;
            return 0;
        }
        if ((insn & 0x7e000000u) == 0x34000000u) { /* CBZ, CBNZ */
            uint32_t sf = insn >> 31;
            uint32_t op = (insn >> 24) & 1u;
            uint64_t val = gpr_r(cpu, insn & 31u);
            if (!sf) val = (uint32_t)val;
            int taken = ((val == 0ull) ^ (op != 0u));
            int64_t off = sext64((insn >> 5) & 0x7ffffu, 19) << 2;
            if (taken && off <= 0) ic->async_check = 1;
            cpu->pc = taken ? (pc + (uint64_t)off) : (pc + 4);
            return 0;
        }
        if ((insn & 0x7e000000u) == 0x36000000u) { /* TBZ, TBNZ */
            uint32_t bit = ((insn >> 31) << 5) | ((insn >> 19) & 31u);
            uint32_t op = (insn >> 24) & 1u;
            uint32_t bval = (uint32_t)((gpr_r(cpu, insn & 31u) >> bit) & 1ull);
            int taken = (bval == op);
            int64_t off = sext64((insn >> 5) & 0x3fffu, 14) << 2;
            if (taken && off <= 0) ic->async_check = 1;
            cpu->pc = taken ? (pc + (uint64_t)off) : (pc + 4);
            return 0;
        }
        if ((insn & 0xff000000u) == 0x54000000u) { /* B.cond / BC.cond */
            int taken = cond_holds(cpu->nzcv, insn & 0xfu);
            int64_t off = sext64((insn >> 5) & 0x7ffffu, 19) << 2;
            if (taken && off <= 0) ic->async_check = 1;
            cpu->pc = taken ? (pc + (uint64_t)off) : (pc + 4);
            return 0;
        }
        if ((insn & 0xfe000000u) == 0xd6000000u) { /* Unconditional branch (register) / ERET */
            uint32_t opc = (insn >> 21) & 0xfu;
            if (opc == 4u) { /* ERET / ERETAA / ERETAB */
                hv_eret(cpu);
                icache_invalidate(cpu, ic);
                return 0;
            }
            if (opc == 5u) goto undef; /* DRPS */
            uint32_t op = (insn >> 21) & 3u;
            uint32_t rn = (insn >> 5) & 31u;
            if (op == 2u && ((insn >> 11) & 0x1fu) == 1u) rn = 30u; /* RETAA / RETAB */
            uint64_t target = gpr_r(cpu, rn);
            if (op == 1u) cpu->x[30] = pc + 4; /* BLR / BLRAA* */
            ic->async_check = 1;
            cpu->pc = target;
            return 0;
        }
        if ((insn & 0xff000000u) == 0xd4000000u) { /* SVC, HVC, SMC, BRK, HLT, DCPS */
            int r = hv_exception_insn(cpu, insn, pc);
            icache_invalidate(cpu, ic);
            if (r == 0) {
                cpu->pc = pc + 4;
                return 0;
            }
            if (cpu->halted) return HV_EXIT_HALT;
            if (cpu->off) return HV_EXIT_BRANCH;
            return HV_EXIT_EXCEPTION;
        }
        if ((insn & 0xffc00000u) == 0xd5000000u) { /* System */
            HvInsnKind k = hv_classify(insn);
            switch (k) {
            case HV_INSN_COPY:
                if (insn == 0xd500401fu) cpu->nzcv ^= (1ull << 29); /* CFINV */
                cpu->pc = pc + 4;
                return 0;
            case HV_INSN_PAC: {
                uint32_t imm = (((insn >> 8) & 0xfu) << 3) | ((insn >> 5) & 7u);
                if (imm == 7u) cpu->x[30] = strip_pac(cpu->x[30]); /* XPACLRI */
                cpu->pc = pc + 4;
                return 0;
            }
            case HV_INSN_BARRIER: {
                uint32_t op2 = (insn >> 5) & 7u;
                if (op2 == 2u) {
                    cpu->excl_addr = ~0ull; /* CLREX */
                } else if (op2 == 4u || op2 == 5u) {
                    __atomic_thread_fence(__ATOMIC_SEQ_CST); /* DSB / DMB */
                } else if (op2 == 6u) {
                    icache_invalidate(cpu, ic); /* ISB */
                }
                cpu->pc = pc + 4;
                return 0;
            }
            case HV_INSN_WAIT:
                cpu->pc = pc + 4;
                if (((insn >> 5) & 7u) == 3u) { /* WFI */
                    cpu->exit_reason = HV_EXIT_WFI;
                    return HV_EXIT_WFI;
                }
                ic->async_check = 1;
                return 0;
            case HV_INSN_SYSREG: {
                int r;
                if (((insn >> 21) & 1u) && ((insn >> 19) & 3u)) {
                    r = hv_sysreg_mrs(cpu, insn, pc);
                } else {
                    r = hv_sysreg_msr(cpu, insn, pc);
                    icache_invalidate(cpu, ic);
                }
                if (r != 0) {
                    icache_invalidate(cpu, ic);
                    return HV_EXIT_EXCEPTION;
                }
                cpu->pc = pc + 4;
                return 0;
            }
            case HV_INSN_SYS: {
                int r = hv_sysreg_sys(cpu, insn, pc);
                icache_invalidate(cpu, ic);
                if (r != 0) return HV_EXIT_EXCEPTION;
                cpu->pc = pc + 4;
                return 0;
            }
            default:
                goto undef;
            }
        }
        goto undef;
    }

    /* ---- x1x0: Loads and Stores ---- */
    if ((op0 & 0x5u) == 0x4u) {
        int r = exec_memory(cpu, insn, pc, ic->tlb_table, ic->tlb_tmajor, ic->slow_or_watch);
        if (__builtin_expect(r != 0, 0)) icache_invalidate(cpu, ic);
        return r;
    }

    /* ---- x101: Data Processing (Register) ---- */
    if ((op0 & 0x7u) == 0x5u) {
        uint32_t sf = insn >> 31;
        uint32_t op2 = (insn >> 21) & 0xfu;
        uint32_t rd = insn & 31u;
        uint32_t rn = (insn >> 5) & 31u;
        uint32_t rm = (insn >> 16) & 31u;

        if (!((insn >> 28) & 1u)) {
            if ((op2 & 9u) == 9u) { /* ADD/ADDS/SUB/SUBS (extended register) */
                uint32_t imm3 = (insn >> 10) & 7u;
                if ((op2 & 6u) || imm3 > 4u) goto undef;
                uint32_t sub = (insn >> 30) & 1u;
                uint32_t s = (insn >> 29) & 1u;
                uint32_t opt = (insn >> 13) & 7u;
                uint64_t lhs = gpr_sp_r(cpu, rn);
                uint64_t rhs = extend_reg(gpr_r(cpu, rm), opt, imm3, sf);
                uint64_t res = add_with_carry(lhs, sub ? ~rhs : rhs, sub, sf, s ? &cpu->nzcv : NULL);
                if (s) gpr_w(cpu, rd, res);
                else gpr_sp_w(cpu, rd, res);
                cpu->pc = pc + 4;
                return 0;
            }
            uint32_t imm6 = (insn >> 10) & 0x3fu;
            if (!sf && imm6 >= 32u) goto undef;
            uint32_t sh_type = (insn >> 22) & 3u;
            if ((op2 & 8u) != 0u) { /* ADD/ADDS/SUB/SUBS (shifted register) */
                if (sh_type == 3u) goto undef;
                uint32_t sub = (insn >> 30) & 1u;
                uint32_t s = (insn >> 29) & 1u;
                uint64_t lhs = gpr_r(cpu, rn);
                uint64_t rhs = shift_reg(gpr_r(cpu, rm), sh_type, imm6, sf);
                uint64_t res = add_with_carry(lhs, sub ? ~rhs : rhs, sub, sf, s ? &cpu->nzcv : NULL);
                gpr_w(cpu, rd, res);
                cpu->pc = pc + 4;
                return 0;
            }
            /* Logical (shifted register): AND/BIC/ORR/ORN/EOR/EON/ANDS/BICS */
            uint32_t opc = (insn >> 29) & 3u;
            uint32_t invert = (insn >> 21) & 1u;
            uint64_t lhs = sf ? gpr_r(cpu, rn) : (uint32_t)gpr_r(cpu, rn);
            uint64_t rhs = shift_reg(gpr_r(cpu, rm), sh_type, imm6, sf);
            if (invert) rhs = sf ? ~rhs : (uint32_t)~rhs;
            uint64_t res;
            switch (opc) {
            case 0u: res = lhs & rhs; break;
            case 1u: res = lhs | rhs; break;
            case 2u: res = lhs ^ rhs; break;
            default:
                res = lhs & rhs;
                cpu->nzcv = ((sf ? (res >> 63) : ((res >> 31) & 1ull)) << 31) | ((res == 0ull ? 1ull : 0ull) << 30);
                break;
            }
            gpr_w(cpu, rd, res);
            cpu->pc = pc + 4;
            return 0;
        }

        uint32_t s = (insn >> 29) & 1u;
        uint32_t opcode = (insn >> 10) & 0x3fu;

        switch (op2) {
        case 0u:
            if (opcode == 0u) { /* ADC / ADCS / SBC / SBCS */
                uint32_t sub = (insn >> 30) & 1u;
                uint32_t cin = (uint32_t)((cpu->nzcv >> 29) & 1ull);
                uint64_t lhs = gpr_r(cpu, rn);
                uint64_t rhs = gpr_r(cpu, rm);
                uint64_t res = add_with_carry(lhs, sub ? ~rhs : rhs, cin, sf, s ? &cpu->nzcv : NULL);
                gpr_w(cpu, rd, res);
                cpu->pc = pc + 4;
                return 0;
            }
            if ((insn & 0xffe07c10u) == 0xba000400u) { /* RMIF */
                uint32_t imm6 = (insn >> 15) & 0x3fu;
                uint64_t mask = (uint64_t)(insn & 0xfu) << 28;
                uint64_t bits = (ror64(gpr_r(cpu, rn), imm6) & 0xfu) << 28;
                cpu->nzcv = (cpu->nzcv & ~mask) | (bits & mask);
                cpu->pc = pc + 4;
                return 0;
            }
            if ((insn & 0xffffbc1fu) == 0x3a00080du) { /* SETF8 / SETF16 */
                uint32_t is16 = (insn >> 14) & 1u;
                uint32_t val = (uint32_t)gpr_r(cpu, rn);
                uint32_t n = (val >> (is16 ? 15u : 7u)) & 1u;
                uint32_t z = ((val & (is16 ? 0xffffu : 0xffu)) == 0u) ? 1u : 0u;
                uint32_t v = ((val >> (is16 ? 16u : 8u)) ^ n) & 1u;
                cpu->nzcv = (cpu->nzcv & (1ull << 29)) | ((uint64_t)n << 31) | ((uint64_t)z << 30) | ((uint64_t)v << 28);
                cpu->pc = pc + 4;
                return 0;
            }
            goto undef;

        case 2u: { /* CCMN / CCMP */
            if (!s || (insn & ((1u << 10) | (1u << 4)))) goto undef;
            uint32_t cond = (insn >> 12) & 0xfu;
            if (cond_holds(cpu->nzcv, cond)) {
                uint32_t sub = (insn >> 30) & 1u;
                uint32_t is_imm = (insn >> 11) & 1u;
                uint64_t rhs = is_imm ? (uint64_t)rm : gpr_r(cpu, rm);
                add_with_carry(gpr_r(cpu, rn), sub ? ~rhs : rhs, sub, sf, &cpu->nzcv);
            } else {
                cpu->nzcv = (uint64_t)(insn & 0xfu) << 28;
            }
            cpu->pc = pc + 4;
            return 0;
        }

        case 4u: { /* CSEL / CSINC / CSINV / CSNEG */
            if (s || ((insn >> 11) & 1u)) goto undef;
            uint32_t cond = (insn >> 12) & 0xfu;
            uint64_t res;
            if (cond_holds(cpu->nzcv, cond)) {
                res = gpr_r(cpu, rn);
            } else {
                res = gpr_r(cpu, rm);
                if ((insn >> 30) & 1u) res = ~res;
                if ((insn >> 10) & 1u) res = res + 1ull;
            }
            if (!sf) res = (uint32_t)res;
            gpr_w(cpu, rd, res);
            cpu->pc = pc + 4;
            return 0;
        }

        case 6u: {
            if (s) goto undef;
            if ((insn >> 30) & 1u) { /* 1-source */
                uint32_t opcode2 = rm;
                if (opcode2 == 0u) {
                    uint64_t v = gpr_r(cpu, rn);
                    uint64_t res;
                    switch (opcode) {
                    case 0u: /* RBIT */
                        res = sf ? rbit64(v) : (uint64_t)rbit32((uint32_t)v);
                        break;
                    case 1u: /* REV16 */
                        if (sf) {
                            res = ((v & 0x00ff00ff00ff00ffull) << 8) | ((v >> 8) & 0x00ff00ff00ff00ffull);
                        } else {
                            uint32_t w = (uint32_t)v;
                            res = (uint64_t)(((w & 0x00ff00ffu) << 8) | ((w >> 8) & 0x00ff00ffu));
                        }
                        break;
                    case 2u: /* REV32 (64-bit) / REV (32-bit) */
                        if (sf) {
                            uint32_t lo = __builtin_bswap32((uint32_t)v);
                            uint32_t hi = __builtin_bswap32((uint32_t)(v >> 32));
                            res = ((uint64_t)hi << 32) | lo;
                        } else {
                            res = (uint64_t)__builtin_bswap32((uint32_t)v);
                        }
                        break;
                    case 3u: /* REV (64-bit only) */
                        if (!sf) goto undef;
                        res = __builtin_bswap64(v);
                        break;
                    case 4u: /* CLZ */
                        if (sf) res = v ? (uint64_t)__builtin_clzll(v) : 64ull;
                        else res = (uint32_t)v ? (uint64_t)__builtin_clz((uint32_t)v) : 32ull;
                        break;
                    case 5u: /* CLS */
                        if (sf) {
                            uint64_t x = v ^ (uint64_t)((int64_t)v >> 63);
                            res = x ? (uint64_t)__builtin_clzll(x) - 1ull : 63ull;
                        } else {
                            uint32_t w = (uint32_t)v;
                            uint32_t x = w ^ (uint32_t)((int32_t)w >> 31);
                            res = x ? (uint64_t)__builtin_clz(x) - 1ull : 31ull;
                        }
                        break;
                    default:
                        goto undef;
                    }
                    gpr_w(cpu, rd, res);
                    cpu->pc = pc + 4;
                    return 0;
                }
                if (opcode2 == 1u && sf && (opcode < 8u || (opcode < 18u && rn == 31u))) {
                    /* PAC*, AUT*, XPACI/XPACD matching core/translate.c's pac_effect() */
                    if (opcode >= 16u && rd != 31u) cpu->x[rd] = strip_pac(cpu->x[rd]);
                    cpu->pc = pc + 4;
                    return 0;
                }
                goto undef;
            }
            /* 2-source */
            if (sf && opcode == 12u) { /* PACGA */
                gpr_w(cpu, rd, 0ull);
                cpu->pc = pc + 4;
                return 0;
            }
            uint64_t vn = gpr_r(cpu, rn), vm = gpr_r(cpu, rm);
            uint64_t res;
            switch (opcode) {
            case 2u: /* UDIV */
                if (sf) res = vm ? (vn / vm) : 0ull;
                else res = (uint32_t)vm ? (uint64_t)((uint32_t)vn / (uint32_t)vm) : 0ull;
                break;
            case 3u: /* SDIV */
                if (sf) {
                    int64_t a = (int64_t)vn, b = (int64_t)vm;
                    if (b == 0) res = 0ull;
                    else if (a == INT64_MIN && b == -1) res = (uint64_t)INT64_MIN;
                    else res = (uint64_t)(a / b);
                } else {
                    int32_t a = (int32_t)vn, b = (int32_t)vm;
                    if (b == 0) res = 0ull;
                    else if (a == INT32_MIN && b == -1) res = (uint64_t)(uint32_t)INT32_MIN;
                    else res = (uint64_t)(uint32_t)(a / b);
                }
                break;
            case 8u:  res = shift_reg(vn, 0u, (uint32_t)vm, sf); break; /* LSLV */
            case 9u:  res = shift_reg(vn, 1u, (uint32_t)vm, sf); break; /* LSRV */
            case 10u: res = shift_reg(vn, 2u, (uint32_t)vm, sf); break; /* ASRV */
            case 11u: res = shift_reg(vn, 3u, (uint32_t)vm, sf); break; /* RORV */
            default:
                if (opcode >= 16u && opcode < 24u && (((opcode & 3u) == 3u) == sf)) {
                    uint32_t bytes = 1u << (opcode & 3u);
                    uint32_t poly = (opcode & 4u) ? 0x82f63b78u : 0xedb88320u;
                    res = (uint64_t)crc32_step((uint32_t)vn, vm, bytes, poly);
                    break;
                }
                goto undef;
            }
            gpr_w(cpu, rd, res);
            cpu->pc = pc + 4;
            return 0;
        }

        default:
            if (op2 & 8u) { /* 3-source: MADD/MSUB/SMADDL/SMSUBL/SMULH/UMADDL/UMSUBL/UMULH */
                if ((insn >> 29) & 3u) goto undef;
                uint32_t op31 = op2 & 7u;
                uint32_t o0 = (insn >> 15) & 1u;
                uint32_t ra = (insn >> 10) & 31u;
                uint64_t vn = gpr_r(cpu, rn), vm = gpr_r(cpu, rm), va = gpr_r(cpu, ra);
                uint64_t res;
                if (op31 == 0u) {
                    if (sf) res = o0 ? (va - vn * vm) : (va + vn * vm);
                    else res = (uint64_t)(uint32_t)(o0 ? ((uint32_t)va - (uint32_t)vn * (uint32_t)vm)
                                                       : ((uint32_t)va + (uint32_t)vn * (uint32_t)vm));
                } else if (sf && op31 == 1u) {
                    int64_t p = (int64_t)(int32_t)vn * (int64_t)(int32_t)vm;
                    res = o0 ? (va - (uint64_t)p) : (va + (uint64_t)p);
                } else if (sf && op31 == 2u && !o0) {
                    __int128 p = (__int128)(int64_t)vn * (__int128)(int64_t)vm;
                    res = (uint64_t)(p >> 64);
                } else if (sf && op31 == 5u) {
                    uint64_t p = (uint64_t)(uint32_t)vn * (uint64_t)(uint32_t)vm;
                    res = o0 ? (va - p) : (va + p);
                } else if (sf && op31 == 6u && !o0) {
                    __uint128_t p = (__uint128_t)vn * (__uint128_t)vm;
                    res = (uint64_t)(p >> 64);
                } else {
                    goto undef;
                }
                gpr_w(cpu, rd, res);
                cpu->pc = pc + 4;
                return 0;
            }
            goto undef;
        }
    }

    /* ---- x111: SIMD and Floating Point ---- */
    if ((op0 & 0x7u) == 0x7u) {
        return exec_simd_fp(cpu, insn, pc);
    }

undef:
    hv_raise_undef(cpu, pc);
    icache_invalidate(cpu, ic);
    return HV_EXIT_EXCEPTION;
}

/* ---- Host FPCR/FPSR save/restore helpers ---- */

static inline void fp_save_and_enter(HvCpu *cpu, uint64_t *host_fpcr, uint64_t *host_fpsr) {
    uint64_t fpcr = cpu->fpcr & HV_FPCR_BITS;
    uint64_t fpsr = cpu->fpsr;
    cpu->fpcr = fpcr;
    __asm__ volatile("mrs %0, fpcr\n\tmrs %1, fpsr\n\tmsr fpcr, %2\n\tmsr fpsr, %3"
                     : "=&r"(*host_fpcr), "=&r"(*host_fpsr)
                     : "r"(fpcr), "r"(fpsr));
}

static inline void fp_leave_and_restore(HvCpu *cpu, uint64_t host_fpcr, uint64_t host_fpsr) {
    uint64_t fpcr, fpsr;
    __asm__ volatile("mrs %0, fpcr\n\tmrs %1, fpsr\n\tmsr fpcr, %2\n\tmsr fpsr, %3"
                     : "=&r"(fpcr), "=&r"(fpsr)
                     : "r"(host_fpcr), "r"(host_fpsr));
    cpu->fpcr = fpcr & HV_FPCR_BITS;
    cpu->fpsr = fpsr;
}

/* ---- Public APIs ---- */

int hv_interp_step(HvCpu *cpu) {
    uint64_t host_fpcr, host_fpsr;
    InterpICache ic = {0, 0, NULL, ~0u, 0, 0, 0, 0, 0};
    icache_refresh_ctx(cpu, &ic);
    fp_save_and_enter(cpu, &host_fpcr, &host_fpsr);
    int rc = interp_step_one(cpu, &ic);
    fp_leave_and_restore(cpu, host_fpcr, host_fpsr);
    return rc;
}

uint64_t hv_interp_run(HvCpu *cpu, uint64_t max_insns, int (*stop_check)(HvCpu *, uint64_t pc)) {
    HvMachine *m = cpu->m;
    HvPerCpu *pcs = cpu->pc_state;
    InterpICache ic = {0, 0, NULL, ~0u, 0, 0, 0, 0, 1};
    icache_refresh_ctx(cpu, &ic);
    uint64_t executed = 0;
    uint64_t last_fault = ~0ull;
    uint64_t stop_pc = m ? m->stop_pc : ~0ull;
    uint64_t stop_pc2 = m ? m->stop_pc2 : ~0ull;
    uint64_t host_fpcr, host_fpsr;

    fp_save_and_enter(cpu, &host_fpcr, &host_fpsr);

    for (;;) {
        if (__builtin_expect(ic.async_check || (executed & 63ull) == 0ull, 0)) {
            ic.async_check = 0;
            if (__builtin_expect(cpu->halted != 0, 0)) {
                cpu->exit_reason = HV_EXIT_HALT;
                break;
            }
            if (__builtin_expect(cpu->off != 0, 0)) {
                cpu->exit_reason = HV_EXIT_BRANCH;
                break;
            }
            if (__builtin_expect(__atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED) != 0, 0)) {
                cpu->exit_reason = HV_EXIT_BRANCH;
                break;
            }
            if (__builtin_expect(pcs && ((pcs->irq_line && !(cpu->daif & HV_PSTATE_I)) ||
                                         (pcs->fiq_line && !(cpu->daif & HV_PSTATE_F))),
                                 0)) {
                cpu->exit_reason = HV_EXIT_BRANCH;
                break;
            }
        }
        if (__builtin_expect(max_insns && executed >= max_insns, 0)) {
            cpu->exit_reason = HV_EXIT_BRANCH;
            break;
        }
        uint64_t pc = cpu->pc;
        if (__builtin_expect(pc == stop_pc || pc == stop_pc2, 0)) {
            if (m && m->stop_hook) {
                fp_leave_and_restore(cpu, host_fpcr, host_fpsr);
                m->stop_hook(cpu);
                fp_save_and_enter(cpu, &host_fpcr, &host_fpsr);
                icache_invalidate(cpu, &ic);
                pc = cpu->pc;
            } else {
                cpu->exit_reason = HV_EXIT_HALT;
                break;
            }
        }
        if (__builtin_expect(stop_check != NULL, 0)) {
            if (stop_check(cpu, pc) != 0) {
                cpu->exit_reason = HV_EXIT_BRANCH;
                break;
            }
        }

        int rc = interp_step_one(cpu, &ic);
        executed++;
        if (__builtin_expect(rc == 0, 1)) {
            last_fault = ~0ull;
            continue;
        }
        if (rc == HV_EXIT_EXCEPTION) {
            if (cpu->pc == last_fault) {
                cpu->exit_reason = HV_EXIT_FAULT_LOOP;
                break;
            }
            last_fault = cpu->pc;
            continue;
        }
        cpu->exit_reason = (uint32_t)rc;
        break;
    }

    fp_leave_and_restore(cpu, host_fpcr, host_fpsr);
    return executed;
}
