#include "mmu.h"
#include "aot.h"
#include "window.h"

#include <stdlib.h>
#include <string.h>

#include "exception.h"
#include "gicv3.h"
#include "machine.h"
#include "translate.h"

/* VMSAv8-64 stage 1 translation for the EL1&0 regime, 4 KB, 16 KB and 64 KB
   granules, 48-bit VA and PA. There is no stage 2: HengeVM is the hypervisor. */

#define PAGE_MASK ((1ull << HV_TLB_PAGE_BITS) - 1)
#define OA_MASK 0x0000ffffffffffffull

static int granule_bits(uint32_t tg, int ttbr1) {
    if (ttbr1) return tg == 1 ? 14 : tg == 3 ? 16 : 12; /* TG1: 01 16K, 10 4K, 11 64K */
    return tg == 2 ? 14 : tg == 1 ? 16 : 12;            /* TG0: 00 4K, 01 64K, 10 16K */
}

/* This file is built with -mgeneral-regs-only, and the walk and the TLB fill
   call nothing in libc: hv_tlb_refill runs them from translated code without
   saving the guest's SIMD registers, which libc's memory routines would use. */
static HvRam *ram_of(HvMachine *m, uint64_t pa) {
    HvRam *mr = m->main_ram;
    if (mr && pa - mr->pa < mr->size) return mr;
    for (int i = 0; i < m->nram; i++)
        if (pa - m->ram[i].pa < m->ram[i].size) return &m->ram[i];
    return NULL;
}

/* A descriptor: RAM, 8 bytes, aligned. Device memory as a page table is not supported. */
static int read_desc(HvMachine *m, uint64_t pa, uint64_t *out) {
    HvRam *r = ram_of(m, pa);
    if (!r || pa + 8 - r->pa > r->size) return -1;
    *out = __atomic_load_n((const uint64_t *)(const void *)(r->host + (pa - r->pa)), __ATOMIC_RELAXED);
    return 0;
}

/* Per-vCPU 256-entry (128 sets x 2 ways) L2 page-walk cache (HV_WALK_CACHE). Caches valid L2->L3
   host pointers (each covers 32 MiB on macOS's 16 KB granule, 8 GiB total) keyed by (region, hi, granule,
   ttbr_base) so entries survive user process switches and hits read L3 descriptors directly without
   ram_of. Two ways per set fit inside one 128-byte Apple Silicon cache line. Uses plain loops with
   no libc calls because this file is built with -mgeneral-regs-only. */
static void wc_clear_all(HvPerCpu *p) {
    if (!p) return;
    for (int i = 0; i < HV_WALK_CACHE_SIZE; i++) p->wc_ent[i].tag = 0;
}

static void wc_clear_half(HvPerCpu *p, int hi) {
    if (!p) return;
    uint64_t want = (uint64_t)hi << 3;
    for (int i = 0; i < HV_WALK_CACHE_SIZE; i++)
        if ((p->wc_ent[i].tag & 9ull) == (want | 1ull)) p->wc_ent[i].tag = 0;
}

static void wc_drop_range(HvCpu *cpu, uint64_t va, uint64_t len, int hi) {
    HvPerCpu *p = cpu->pc_state;
    if (!p) return;
    if (!len) {
        wc_clear_half(p, hi);
        return;
    }
    uint64_t tcr = cpu->tcr_el1;
    int g = granule_bits(hi ? (tcr >> 30) & 3 : (tcr >> 14) & 3, hi);
    uint32_t tsz = hi ? (tcr >> 16) & 63 : tcr & 63;
    if (tsz < 16) tsz = 16;
    if (tsz > 39) tsz = 39;
    int inputsize = 64 - (int)tsz;
    int l2_shift = g + (g - 3);
    uint64_t in_mask = inputsize >= 64 ? ~0ull : ((1ull << inputsize) - 1);
    uint64_t lo = va & in_mask;
    if (len > in_mask - lo) {
        wc_clear_half(p, hi);
        return;
    }
    uint64_t r_lo = lo >> l2_shift;
    uint64_t r_hi = (lo + len - 1) >> l2_shift;
    uint64_t want_bits = ((uint64_t)hi << 3) | 1ull;
    uint64_t want_g = ((uint64_t)((g - 12) >> 1) << 1);
    for (int i = 0; i < HV_WALK_CACHE_SIZE; i++) {
        uint64_t tag = p->wc_ent[i].tag;
        if ((tag & 9ull) != want_bits) continue;
        if ((tag & 6ull) != want_g) {
            p->wc_ent[i].tag = 0;
            continue;
        }
        uint64_t r = tag >> 4;
        if (r >= r_lo && r <= r_hi) p->wc_ent[i].tag = 0;
    }
}

static void wc_drop_va(HvCpu *cpu, uint64_t va) {
    HvPerCpu *p = cpu->pc_state;
    if (!p) return;
    uint64_t tcr = cpu->tcr_el1;
    int hi = (va >> 55) & 1;
    int g = granule_bits(hi ? (tcr >> 30) & 3 : (tcr >> 14) & 3, hi);
    uint32_t tsz = hi ? (tcr >> 16) & 63 : tcr & 63;
    if (tsz < 16) tsz = 16;
    if (tsz > 39) tsz = 39;
    int inputsize = 64 - (int)tsz;
    int l2_shift = g + (g - 3);
    uint64_t va_in = va & (inputsize >= 64 ? ~0ull : ((1ull << inputsize) - 1));
    uint64_t region = va_in >> l2_shift;
    uint64_t want_tag = (region << 4) | ((uint64_t)hi << 3) | ((uint64_t)((g - 12) >> 1) << 1) | 1ull;
    for (int i = 0; i < HV_WALK_CACHE_SIZE; i++)
        if (p->wc_ent[i].tag == want_tag) p->wc_ent[i].tag = 0;
}

static void wc_bump_remote(HvCpu *target, int kernel) {
    if (target->pc_state) __atomic_fetch_add(&target->pc_state->wc_gen[kernel ? 1 : 0], 1, __ATOMIC_SEQ_CST);
}

typedef struct HvL3Ctx {
    const uint64_t *l3_host;
    uint32_t l3_idx;
    int ap_table;
    int pxn_table;
    int uxn_table;
} HvL3Ctx;

static void mmu_walk_ctx(HvCpu *cpu, uint64_t va, HvAccess acc, int el, HvWalk *out, int use_cache, HvL3Ctx *l3ctx) {
    *out = (HvWalk){0};
    if (l3ctx) l3ctx->l3_host = NULL;
    uint64_t sctlr = cpu->sctlr_el1;
    if (!(sctlr & 1)) {
        /* MMU off: flat, everything allowed. Data is Device-nGnRnE, fetches Normal. */
        out->pa = va;
        out->r = out->w = out->x = 1;
        out->block_size = 1ull << 30;
        out->attr = acc == HV_ACC_EXEC ? 0xff : 0x00;
        return;
    }

    uint64_t tcr = cpu->tcr_el1;
    int hi = (va >> 55) & 1;
    int tbi = hi ? (tcr >> 38) & 1 : (tcr >> 37) & 1;
    int tbid = hi ? (tcr >> 52) & 1 : (tcr >> 51) & 1;
    if (acc == HV_ACC_EXEC && tbid) tbi = 0;
    uint32_t tsz = hi ? (tcr >> 16) & 63 : tcr & 63;
    int epd = hi ? (tcr >> 23) & 1 : (tcr >> 7) & 1;
    int hpd = hi ? (tcr >> 42) & 1 : (tcr >> 41) & 1;
    int g = granule_bits(hi ? (tcr >> 30) & 3 : (tcr >> 14) & 3, hi);
    if (tsz < 16) tsz = 16;
    if (tsz > 39) tsz = 39;
    int inputsize = 64 - (int)tsz;

    /* Bits above the input size must all match bit 55 (or bit 63 without TBI). */
    int top = tbi ? 55 : 63;
    uint64_t mask = (top - inputsize + 1 >= 64 ? ~0ull : ((1ull << (top - inputsize + 1)) - 1)) << inputsize;
    if ((va & mask) != (hi ? mask : 0) || epd) {
        out->fsc = HV_FSC_TRANSLATION(0);
        return;
    }

    int stride = g - 3;
    int levels = (inputsize - g + stride - 1) / stride;
    int level = 4 - levels;
    uint64_t ttbr_base = (hi ? cpu->ttbr1_el1 : cpu->ttbr0_el1) & OA_MASK & ~1ull;
    uint64_t base = ttbr_base;
    int ap_table = 0, pxn_table = 0, uxn_table = 0;
    const uint64_t *l3_host = NULL, *l3_tbl = NULL;

    HvPerCpu *pc = (use_cache && levels >= 2) ? cpu->pc_state : NULL;
    uint64_t wc_tag = 0;
    uint32_t wc_base = 0;
    if (pc) {
        uint32_t gen = __atomic_load_n(&pc->wc_gen[hi], __ATOMIC_ACQUIRE);
        if (gen != pc->wc_seen_gen[hi]) {
            wc_clear_half(pc, hi);
            pc->wc_seen_gen[hi] = gen;
        }
        if (pc->wc_tcr != tcr) {
            wc_clear_all(pc);
            pc->wc_tcr = tcr;
        }
        int l2_shift = g + stride;
        uint64_t va_in = va & (inputsize >= 64 ? ~0ull : ((1ull << inputsize) - 1));
        uint64_t region = va_in >> l2_shift;
        wc_tag = (region << 4) | ((uint64_t)hi << 3) | ((uint64_t)((g - 12) >> 1) << 1) | 1ull;
        uint32_t wc_set = (uint32_t)((region ^ (region >> 7) ^ (ttbr_base >> 14) ^ ((uint64_t)hi << 6)) & (HV_WALK_CACHE_SETS - 1));
        wc_base = wc_set * HV_WALK_CACHE_WAYS;
        const HvWalkCacheEntry *w0 = &pc->wc_ent[wc_base];
        const HvWalkCacheEntry *w1 = &pc->wc_ent[wc_base + 1];
        const HvWalkCacheEntry *hit = (w0->tag == wc_tag && w0->ttbr_base == ttbr_base) ? w0
                                    : (w1->tag == wc_tag && w1->ttbr_base == ttbr_base) ? w1
                                                                                        : NULL;
        if (hit) {
            uint64_t val = hit->l3_val;
            l3_host = l3_tbl = (const uint64_t *)(uintptr_t)(val & ~0xfffull);
            ap_table = (int)(val & 3);
            pxn_table = (int)((val >> 2) & 1);
            uxn_table = (int)((val >> 3) & 1);
            level = 3;
            if (cpu->m && cpu->m->stats_interval) cpu->m->stats.wc_hits++;
        } else if (cpu->m && cpu->m->stats_interval) {
            cpu->m->stats.wc_misses++;
        }
    }

    for (;; level++) {
        int shift = g + stride * (3 - level);
        int idx_bits = level == 4 - levels ? inputsize - shift : stride;
        uint64_t idx = (va >> shift) & ((1ull << idx_bits) - 1);
        uint64_t desc;
        if (l3_host) {
            desc = __atomic_load_n(&l3_host[idx], __ATOMIC_RELAXED);
            l3_host = NULL;
        } else if (read_desc(cpu->m, base + idx * 8, &desc) != 0) {
            out->fsc = 0x14 + level; /* synchronous external abort on a table walk */
            out->s1ptw = 1;
            return;
        }
        if (!(desc & 1)) {
            out->fsc = HV_FSC_TRANSLATION(level);
            return;
        }
        if (level < 3 && (desc & 2)) { /* table */
            base = desc & OA_MASK & ~((1ull << g) - 1);
            if (!hpd) {
                pxn_table |= (desc >> 59) & 1;
                uxn_table |= (desc >> 60) & 1;
                ap_table |= (desc >> 61) & 3;
            }
            if (level == 2 && pc) {
                HvRam *r = ram_of(cpu->m, base);
                if (r && base + (1ull << g) - r->pa <= r->size) {
                    uintptr_t hp = (uintptr_t)(r->host + (base - r->pa));
                    if (!(hp & 0xfffull)) {
                        l3_tbl = (const uint64_t *)hp;
                        HvWalkCacheEntry *w0 = &pc->wc_ent[wc_base];
                        if (w0->tag && (w0->tag != wc_tag || w0->ttbr_base != ttbr_base)) pc->wc_ent[wc_base + 1] = *w0;
                        w0->l3_val = (uint64_t)hp | (uint64_t)(ap_table & 3) | ((uint64_t)pxn_table << 2) | ((uint64_t)uxn_table << 3);
                        w0->ttbr_base = ttbr_base;
                        w0->tag = wc_tag;
                    }
                }
            }
            continue;
        }
        if (level == 3 && !(desc & 2)) {
            out->fsc = HV_FSC_TRANSLATION(level);
            return;
        }
        if (level < 3) { /* block: 4K at levels 1-2, 16K and 64K at level 2 */
            if (level == 0 || (g != 12 && level == 1)) {
                out->fsc = HV_FSC_TRANSLATION(level);
                return;
            }
        }
        uint64_t size = 1ull << shift;
        out->block_size = size;
        out->pa = (desc & OA_MASK & ~(size - 1)) | (va & (size - 1));
        out->attr = (cpu->mair_el1 >> (((desc >> 2) & 7) * 8)) & 0xff;
        if (!(desc & (1u << 10))) {
            out->fsc = HV_FSC_ACCESS(level);
            return;
        }
        int ap = (desc >> 6) & 3;
        int uxn = ((desc >> 54) & 1) | uxn_table;
        int pxn = ((desc >> 53) & 1) | pxn_table;
        int el0_access = (ap & 1) && !(ap_table & 1);
        int read_only = (ap & 2) || (ap_table & 2);
        out->el0_acc = (uint8_t)el0_access;
        if (el == 0) {
            out->r = el0_access;
            out->w = el0_access && !read_only;
            out->x = !uxn;
        } else {
            int pan = (cpu->pstate_extra & HV_PSTATE_PAN) && el0_access;
            out->r = !pan;
            out->w = !pan && !read_only;
            /* EL1 never executes what EL0 can write. */
            out->x = !pxn && !(el0_access && !read_only);
        }
        if ((sctlr >> 19) & 1 && !read_only && (el == 0 ? el0_access : 1)) out->x = 0; /* WXN */
        int ok = acc == HV_ACC_READ ? out->r : acc == HV_ACC_WRITE ? out->w : out->x;
        if (!ok) {
            out->fsc = HV_FSC_PERMISSION(level);
            return;
        }
        if (l3ctx && level == 3 && g == HV_TLB_PAGE_BITS && l3_tbl) {
            l3ctx->l3_host = l3_tbl;
            l3ctx->l3_idx = (uint32_t)idx;
            l3ctx->ap_table = ap_table;
            l3ctx->pxn_table = pxn_table;
            l3ctx->uxn_table = uxn_table;
        }
        return;
    }
}

static void mmu_walk(HvCpu *cpu, uint64_t va, HvAccess acc, int el, HvWalk *out, int use_cache) {
    mmu_walk_ctx(cpu, va, acc, el, out, use_cache, NULL);
}

void hv_mmu_walk(HvCpu *cpu, uint64_t va, HvAccess acc, int el, HvWalk *out) {
    mmu_walk(cpu, va, acc, el, out, hv_knob[HV_K_WALKCACHE]);
}

const uint64_t *hv_mmu_el0_l3_table(HvCpu *cpu, uint64_t va, int *ap_table_out, int *uxn_table_out) {
    HvWalk w;
    HvL3Ctx ctx = {0};
    mmu_walk_ctx(cpu, va, HV_ACC_READ, 0, &w, hv_knob[HV_K_WALKCACHE], &ctx);
    if (!ctx.l3_host) return NULL;
    if (ap_table_out) *ap_table_out = ctx.ap_table;
    if (uxn_table_out) *uxn_table_out = ctx.uxn_table;
    return ctx.l3_host;
}

const uint64_t *hv_mmu_el1_l3_table(HvCpu *cpu, uint64_t va, int *ap_table_out) {
    HvWalk w;
    HvL3Ctx ctx = {0};
    mmu_walk_ctx(cpu, va, HV_ACC_READ, 1, &w, hv_knob[HV_K_WALKCACHE], &ctx);
    if (!ctx.l3_host) return NULL;
    if (ap_table_out) *ap_table_out = ctx.ap_table;
    return ctx.l3_host;
}

int hv_tlb_tmajor;

static inline uint64_t empty_tag(const HvCpu *cpu, const HvTlbEntry *e) {
    return hv_tlb_none(hv_tlb_index_of(cpu, e));
}

static inline void tlb_empty(HvCpu *cpu, HvTlbEntry *e) {
    e->tag = empty_tag(cpu, e);
    e->addend = 0;
}

/* 1-entry L1d-hot stack TLB per data table (cpu->sp_tlb[0..2]): tag == 0 means empty,
   valid tags are always RW (bit 0 == 1) and written only inside walk_begin..walk_end. */
static inline void sp_tlb_clear_all(HvCpu *cpu) {
    for (int t = 0; t < 3; t++) {
        __atomic_store_n(&cpu->sp_tlb[t].tag, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&cpu->sp_tlb[t].addend, 0, __ATOMIC_RELAXED);
    }
}

static inline void sp_tlb_clear_half(HvCpu *cpu, int kernel) {
    int t0 = kernel ? 1 : 0, t1 = kernel ? 3 : 2;
    for (int t = t0; t < t1; t++) {
        uint64_t tag = __atomic_load_n(&cpu->sp_tlb[t].tag, __ATOMIC_RELAXED);
        if (tag && (int)((hv_tlb_tag_va(tag) >> 55) & 1) == kernel)
            __atomic_store_n(&cpu->sp_tlb[t].tag, 0, __ATOMIC_RELAXED);
    }
}

static inline void sp_tlb_clear_va(HvCpu *cpu, uint64_t va, int kernel) {
    uint64_t pg = va & 0x00ffffffffffc000ull;
    int t0 = kernel ? 1 : 0, t1 = kernel ? 3 : 2;
    for (int t = t0; t < t1; t++) {
        uint64_t tag = __atomic_load_n(&cpu->sp_tlb[t].tag, __ATOMIC_RELAXED);
        if (tag && (hv_tlb_tag_va(tag) & 0x00ffffffffffc000ull) == pg)
            __atomic_store_n(&cpu->sp_tlb[t].tag, 0, __ATOMIC_RELAXED);
    }
}

static inline void sp_tlb_clear_range(HvCpu *cpu, uint64_t va, uint64_t len, int kernel) {
    if (!len) return;
    uint64_t lo = va & 0x00ffffffffffffffull;
    uint64_t hi = lo + len;
    int wrap = hi < lo;
    int t0 = kernel ? 1 : 0, t1 = kernel ? 3 : 2;
    for (int t = t0; t < t1; t++) {
        uint64_t tag = __atomic_load_n(&cpu->sp_tlb[t].tag, __ATOMIC_RELAXED);
        if (!tag) continue;
        uint64_t tva = hv_tlb_tag_va(tag);
        if ((int)((tva >> 55) & 1) != kernel) continue;
        uint64_t pg = tva & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK;
        if (wrap || (pg < hi && pg + PAGE_MASK + 1 > lo))
            __atomic_store_n(&cpu->sp_tlb[t].tag, 0, __ATOMIC_RELAXED);
    }
}

static inline void sp_tlb_set(HvCpu *cpu, int table, uint64_t tag, int64_t addend) {
    HvTlbEntry *se = &cpu->sp_tlb[table];
    __atomic_store_n(&se->tag, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&se->addend, addend, __ATOMIC_RELAXED);
    __atomic_store_n(&se->tag, tag, __ATOMIC_RELEASE);
}

/* Guest page VA of a non-empty TLB entry in `table` (table 3 is iTLB, tables 0..2 are data). */
static inline uint64_t entry_va(const HvTlbEntry *e, int table) {
    return table == 3 ? (hv_exec_key(e->tag, e->addend) & ~(uint64_t)PAGE_MASK) : hv_tlb_tag_va(e->tag);
}

static inline uint32_t write_bloom_bit(uint64_t pg) {
    return (uint32_t)((pg ^ (pg >> 15)) & (HV_WRITE_BLOOM_BITS - 1u));
}

static inline void write_bloom_set(HvPerCpu *p, uint64_t pg) {
    if (!p) return;
    uint32_t b = write_bloom_bit(pg);
    uint64_t mask = 1ull << (b & 63u);
    uint64_t cur = __atomic_load_n(&p->write_bloom[b >> 6], __ATOMIC_RELAXED);
    if (!(cur & mask)) __atomic_store_n(&p->write_bloom[b >> 6], cur | mask, __ATOMIC_RELAXED);
}

/* Record up to four TLB slots (0..HV_TLB_SIZE-1) that mapped RAM page pg writable (packed into one u64:
   0 = never writable, 4 x 16-bit (slot+1) lanes, lane 3 == 0xffffu = 5+ distinct slots -> full scan).
   Four slots cover physmap + kernel copy + user aliases/recycles without falling back to whole-TLB scans. */
_Static_assert(HV_TLB_SIZE <= 0xfffdu, "wr_slot 16-bit packing");
static inline void wr_slot_note(HvRam *r, uint64_t pg, uint32_t slot) {
    if (!r || !r->wr_slot) return;
    uint64_t want = (uint64_t)(slot + 1u);
    uint64_t cur = __atomic_load_n(&r->wr_slot[pg], __ATOMIC_RELAXED);
    for (;;) {
        uint64_t s0 = cur & 0xffffu, s1 = (cur >> 16) & 0xffffu, s2 = (cur >> 32) & 0xffffu, s3 = cur >> 48;
        if (s0 == want || s1 == want || s2 == want || s3 == want || s3 == 0xffffu) return;
        uint64_t next;
        if (!s0) next = want;
        else if (!s1) next = cur | (want << 16);
        else if (!s2) next = cur | (want << 32);
        else if (!s3) next = cur | (want << 48);
        else next = (cur & 0x0000ffffffffffffull) | (0xffffull << 48);
        if (__atomic_compare_exchange_n(&r->wr_slot[pg], &cur, next, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) return;
    }
}

#define SHARED_LO 0x180000000ull
#define SHARED_CHUNKS 256 /* 8 GB */

static inline void user_fill_clear_seen(HvCpu *cpu) {
    volatile uint64_t *s = cpu->user_fill_seen;
    for (uint32_t i = 0; i < HV_TLB_ENTRIES / 64; i++) s[i] = 0;
}

static inline void user_fill_clear_list(HvCpu *cpu, uint32_t nu) {
    if (nu <= HV_USER_FILLS) {
        for (uint32_t k = 0; k < nu; k++) {
            uint16_t code = cpu->user_fills[k];
            cpu->user_fill_seen[code >> 6] &= ~(1ull << (code & 63));
        }
    } else {
        user_fill_clear_seen(cpu);
    }
}

static inline void shared_fill_clear_seen(HvCpu *cpu) {
    volatile uint64_t *s = cpu->shared_fill_seen;
    for (uint32_t i = 0; i < HV_TLB_ENTRIES / 64; i++) s[i] = 0;
}

static inline void shared_fill_clear_list(HvCpu *cpu, uint32_t ns) {
    if (ns <= HV_SHARED_FILLS) {
        for (uint32_t k = 0; k < ns; k++) {
            uint16_t code = cpu->shared_fills[k];
            cpu->shared_fill_seen[code >> 6] &= ~(1ull << (code & 63));
        }
    } else {
        shared_fill_clear_seen(cpu);
    }
}

static inline void note_user_fill(HvCpu *cpu, uint64_t page_va, uint16_t code) {
    uint64_t c = ((page_va & 0x00ffffffffffffffull) - SHARED_LO) >> 25;
    if (c < SHARED_CHUNKS) {
        cpu->shared_chunks_used[c >> 6] |= 1ull << (c & 63);
        uint64_t bit = 1ull << (code & 63);
        if (!(cpu->shared_fill_seen[code >> 6] & bit)) {
            cpu->shared_fill_seen[code >> 6] |= bit;
            if (cpu->nshared_fills < HV_SHARED_FILLS) cpu->shared_fills[cpu->nshared_fills] = code;
            if (cpu->nshared_fills <= HV_SHARED_FILLS) cpu->nshared_fills++;
        }
        return;
    }
    uint64_t bit = 1ull << (code & 63);
    if (!(cpu->user_fill_seen[code >> 6] & bit)) {
        cpu->user_fill_seen[code >> 6] |= bit;
        if (cpu->nuser_fills < HV_USER_FILLS) cpu->user_fills[cpu->nuser_fills] = code;
        if (cpu->nuser_fills <= HV_USER_FILLS) cpu->nuser_fills++;
    }
}

static inline void note_kernel_fill(HvCpu *cpu, uint16_t code) {
    if (cpu->nkernel_fills < HV_KERNEL_FILLS) cpu->kernel_fills[cpu->nkernel_fills] = code;
    if (cpu->nkernel_fills <= HV_KERNEL_FILLS) cpu->nkernel_fills++;
}

static void tlb_flush_impl(HvCpu *cpu, int local_only) {
    if (cpu->m) cpu->m->stats.tlb_flushes++;
    if (local_only) hv_window_drop_cpu(cpu);
    else hv_window_drop_all(cpu);
    hv_kwindow_drop_all(cpu);
    if (cpu->pc_state) {
        uint32_t g0 = __atomic_add_fetch(&cpu->pc_state->wc_gen[0], 1, __ATOMIC_SEQ_CST);
        uint32_t g1 = __atomic_add_fetch(&cpu->pc_state->wc_gen[1], 1, __ATOMIC_SEQ_CST);
        wc_clear_all(cpu->pc_state);
        cpu->pc_state->wc_seen_gen[0] = g0;
        cpu->pc_state->wc_seen_gen[1] = g1;
    }
    sp_tlb_clear_all(cpu);
    if (cpu->pc_state) {
        __atomic_store_n(&cpu->pc_state->shared_ttbr0, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&cpu->pc_state->shared_kept_ttbr0, 0, __ATOMIC_RELEASE);
    }
    if (cpu->m) cpu->m->stats.reset_why[0]++;
    hv_ijc_reset(cpu, 0); /* mappings changed: branch targets cached by VA are no longer trusted */
    hv_ijc_reset(cpu, 1);
    /* Only the entries filled since the last flush can be valid (both logs, unless one ran over). */
    uint32_t nu = cpu->nuser_fills, ns = cpu->nshared_fills, nk = cpu->nkernel_fills;
    if (nu <= HV_USER_FILLS && ns <= HV_SHARED_FILLS && nk <= HV_KERNEL_FILLS) {
        for (uint32_t k = 0; k < nu; k++) tlb_empty(cpu, hv_tlb_at(cpu, cpu->user_fills[k]));
        for (uint32_t k = 0; k < ns; k++) tlb_empty(cpu, hv_tlb_at(cpu, cpu->shared_fills[k]));
        for (uint32_t k = 0; k < nk; k++) tlb_empty(cpu, hv_tlb_at(cpu, cpu->kernel_fills[k]));
    } else {
        memset(cpu->tlb, 0x80, sizeof cpu->tlb);
        for (uint32_t i = 0; i < 4; i++) /* the slots whose empty tag is the other one */
            for (int t = 0; t < 4; t++) tlb_empty(cpu, hv_tlb_ent(cpu, (0x200u & (HV_TLB_SIZE - 1)) + i, t));
    }
    cpu->nuser_fills = 0;
    user_fill_clear_list(cpu, nu);
    cpu->nshared_fills = 0;
    shared_fill_clear_list(cpu, ns);
    for (int w = 0; w < 4; w++) cpu->shared_chunks_used[w] = 0;
    cpu->nkernel_fills = 0;
    hv_tlb_stash_drop(cpu, -1);
    if (cpu->pc_state) {
        /* All TLB entries are empty before clearing the write bloom filter. */
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (uint32_t i = 0; i < HV_WRITE_BLOOM_WORDS; i++)
            __atomic_store_n(&cpu->pc_state->write_bloom[i], 0, __ATOMIC_RELAXED);
    }
}

void hv_tlb_flush(HvCpu *cpu) { tlb_flush_impl(cpu, 0); }
void hv_tlb_flush_local(HvCpu *cpu) { tlb_flush_impl(cpu, 1); }

/* Clear the tables of one half (user tables are the even flags values, kernel ones odd). */
static uint32_t hint_slot(uint64_t key) {
    return (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> 52);
}

/* The tag of an empty way in the set at index (hv_ijc_index): one no lookup in that set compares with. A lookup of tag 0
   (a guest branch to the salt itself) looks in set 0 only, and one of tag 4 in set 1. */
static inline uint64_t ijc_none(uint32_t index) { return index ? 0 : 4; }

void hv_ijc_empty(HvPerCpu *p, uint32_t tables) {
    if (!p || !p->ijc) return;
    for (int t = 0; t < HV_IJC_TABLES; t++) {
        uint64_t *tab = p->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8);
        if (tables & p->ijc_tables_used & 1u << t) memset(tab, 0, HV_IJC_TABLE_BYTES);
        if (tables & 1u << t) tab[0] = tab[2] = ijc_none(0);
    }
    p->ijc_tables_used &= ~tables;
}

/* Drop only IJC and return-table entries pointing into an evicted JIT segment [lo, hi).
   Preserves surviving segments' branch predictions while leaving zero dangling code pointers. */
void hv_ijc_drop_code_range(HvCpu *cpu, const void *lo, const void *hi) {
    uintptr_t lo_a = (uintptr_t)lo, hi_a = (uintptr_t)hi;
    HvPerCpu *p = cpu->pc_state;
    if (p) {
        size_t nslots = HV_IJC_TABLE_BYTES / 16;
        for (int t = 0; t < HV_IJC_TABLES; t++) {
            if (!(p->ijc_tables_used & (1u << t))) continue;
            uint64_t *tab = p->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8);
            for (size_t i = 0; i < nslots; i++) {
                uintptr_t code = (uintptr_t)tab[i * 2 + 1];
                if (code >= lo_a && code < hi_a) {
                    tab[i * 2] = i < 2 ? ijc_none(0) : 0;
                    tab[i * 2 + 1] = 0;
                }
            }
        }
    }
    for (size_t s = 0; s < HV_PIC_TOTAL_ENTRIES; s++) {
        uintptr_t code = (uintptr_t)cpu->pic_tab[s][1];
        if (code >= lo_a && code < hi_a) {
            cpu->pic_tab[s][0] = 1;
            cpu->pic_tab[s][1] = 0;
        }
    }
    size_t ret_n = HV_RET_TAB_BYTES / 16;
    for (int t = 0; t < HV_IJC_TABLES; t++) {
        uint64_t *rt = (uint64_t *)cpu->ret_tab[t];
        for (size_t i = 0; i < ret_n; i++) {
            uintptr_t code = (uintptr_t)rt[i * 2 + 1];
            if (code >= lo_a && code < hi_a) {
                rt[i * 2] = i == 0 ? 4 : 0;
                rt[i * 2 + 1] = 0;
            }
        }
    }
}

static void ijc_clear(HvCpu *cpu, int kernel) {
    if (!cpu->pc_state) return;
    memset(cpu->pc_state->ijc_hint[kernel], 0, sizeof cpu->pc_state->ijc_hint[kernel]);
    hv_ijc_empty(cpu->pc_state, kernel ? 0xaaaa : 0x5555);
}

/* ASIDs live in TTBR0 unless TCR.A1 puts them in TTBR1; then every process looks alike to us. */
static int current_asid(HvCpu *cpu) {
    return (cpu->tcr_el1 >> 22) & 1 ? -1 : (int)(cpu->ttbr0_el1 >> 48);
}

/* ---- the (user id, page) set ---- */

static uint64_t ucode_key(uint32_t cid, uint64_t va) {
    return ((uint64_t)cid << 40 | ((va >> HV_TLB_PAGE_BITS) & 0xffffffffffull)) + 1; /* never 0, the empty slot */
}

static uint32_t ucode_slot(uint64_t key) {
    return (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> (64 - HV_UCODE_BITS));
}

static void clear_last_fill(HvPerCpu *p, int half) {
    if (!p) return;
    for (int i = 0; i < 64; i++) p->last_fill[half][i] = 0;
}

static void ucode_clear(HvPerCpu *m) {
    clear_last_fill(m, 0);
    if (m && m->ucode) memset(m->ucode, 0, (sizeof *m->ucode) << HV_UCODE_BITS);
    if (m) m->ucode_count = 0;
}

static int ucode_has(HvPerCpu *m, uint32_t cid, uint64_t va) {
    uint64_t key = ucode_key(cid, va);
    for (uint32_t i = ucode_slot(key);; i = (i + 1) & ((1u << HV_UCODE_BITS) - 1)) {
        if (m->ucode[i] == key) return 1;
        if (!m->ucode[i]) return 0;
    }
}

static void shared_ijc_reset(HvCpu *cpu) {
    cpu->ijc_shared_salt = 0;
    HvPerCpu *p = cpu->pc_state;
    if (!p) return;
    __atomic_store_n(&p->shared_ijc_cid, 0, __ATOMIC_RELEASE);
    p->shared_ijc_attrs = 0;
    p->shared_ijc_seed_ttbr0 = 0;
    for (int w = 0; w < 4; w++) {
        p->shared_ijc_avail[w] = 0;
        p->shared_ijc_cached[w] = 0;
    }
}

static uint64_t user_l2_table(HvCpu *cpu, uint64_t ttbr0, uint64_t *attrs);

/* Insert (cid, page) into ucode; returns 1 if ucode filled and triggered hv_ijc_reset(cpu, 0). */
static int ucode_add_cid(HvCpu *cpu, uint32_t cid, uint64_t va) {
    HvPerCpu *m = cpu->pc_state;
    if (!m || !cid) return 0;
    uint64_t key = ucode_key(cid, va);
    uint32_t i = ucode_slot(key);
    for (; m->ucode[i]; i = (i + 1) & ((1u << HV_UCODE_BITS) - 1))
        if (m->ucode[i] == key) return 0;
    if (m->ucode_count >= (1u << HV_UCODE_BITS) / 2) { /* half full: start the user half over */
        ucode_clear(m);
        hv_ijc_reset(cpu, 0);
        hv_ijc_switch(cpu);
        return 1;
    }
    m->ucode[i] = key;
    m->ucode_count++;
    return 0;
}

void hv_ucode_add(HvCpu *cpu, uint64_t va) {
    uint32_t cid = (uint32_t)(cpu->ijc_salt[0] >> 48);
    if (ucode_add_cid(cpu, cid, va))
        ucode_add_cid(cpu, (uint32_t)(cpu->ijc_salt[0] >> 48), va);
}

/* A user id no tag in the tables uses yet; when they run out, empty the user tables and start over. */
static uint16_t fresh_cid(HvCpu *cpu) {
    if (cpu->next_cid == 0 || cpu->next_cid > 0xffff) {
        if (cpu->pc_state && cpu->pc_state->cid_chunks) memset(cpu->pc_state->cid_chunks, 0, 65536 * sizeof *cpu->pc_state->cid_chunks);
        clear_last_fill(cpu->pc_state, 0);
        clear_last_fill(cpu->pc_state, 1);
        ijc_clear(cpu, 0);
        ucode_clear(cpu->pc_state);
        shared_ijc_reset(cpu);
        memset(cpu->asid_cid, 0, sizeof cpu->asid_cid);
        cpu->nasid_log = 0;
        cpu->next_cid = 1;
    }
    if (cpu->pc_state && cpu->pc_state->cid_chunks)
        for (int w = 0; w < 4; w++) cpu->pc_state->cid_chunks[cpu->next_cid][w] = 0;
    return (uint16_t)cpu->next_cid++;
}

static uint16_t fresh_ret_cid(HvCpu *cpu) {
    uint32_t c = __atomic_fetch_add(&cpu->next_ret_cid, 1, __ATOMIC_RELAXED);
    if (c == 0 || c >= 0xf000) {
        hv_ret_clear(cpu); /* wipes ret_tab, pic_tab, and asid_ret_cid; resets next_ret_cid = 2 */
        c = __atomic_fetch_add(&cpu->next_ret_cid, 1, __ATOMIC_RELAXED);
    }
    return (uint16_t)c;
}

static void clear_all_asid_ret(HvCpu *cpu) {
    if (cpu->nasid_log <= HV_ASID_LOG)
        for (uint32_t k = 0; k < cpu->nasid_log; k++) __atomic_store_n(&cpu->asid_ret_cid[cpu->asid_log[k]], 0, __ATOMIC_RELEASE);
    else
        memset(cpu->asid_ret_cid, 0, sizeof cpu->asid_ret_cid);
}

/* Empty a half of the return tables by giving it a new salt. From the CPU's own thread;
   the salts run out here, and it is the only one that may clear the tables. */
static void ret_new(HvCpu *cpu, int kernel) {
    if (kernel) {
        if (cpu->ret_salt[1].v >> 48 >= 0xf000) {
            hv_ret_clear(cpu); /* both halves: nothing is left under any salt */
            return;
        }
        __atomic_add_fetch(&cpu->ret_salt[1].v, 1ull << 48, __ATOMIC_RELAXED);
        return;
    }
    uint16_t rcid = fresh_ret_cid(cpu);
    int cur = current_asid(cpu);
    if (cur >= 0) __atomic_store_n(&cpu->asid_ret_cid[cur], rcid, __ATOMIC_RELEASE);
    __atomic_store_n(&cpu->ret_salt[0].v, (uint64_t)rcid << 48, __ATOMIC_RELEASE);
}

/* The same from another CPU's thread. 0 if it is too near running out to do it here. */
static int ret_new_remote(HvCpu *cpu, int kernel) {
    if (kernel) {
        if (__atomic_load_n(&cpu->ret_salt[1].v, __ATOMIC_RELAXED) >> 48 >= 0xff00) return 0;
        __atomic_add_fetch(&cpu->ret_salt[1].v, 1ull << 48, __ATOMIC_RELAXED);
        return 1;
    }
    if (__atomic_load_n(&cpu->next_ret_cid, __ATOMIC_RELAXED) >= 0xff00) return 0;
    uint32_t c = __atomic_fetch_add(&cpu->next_ret_cid, 1, __ATOMIC_RELAXED);
    if (c >= 0xff00) return 0;
    __atomic_store_n(&cpu->ret_salt[0].v, (uint64_t)c << 48, __ATOMIC_RELEASE);
    return 1;
}

#define HV_WALK_ANY (~0ull)
static void walk_begin(HvCpu *cpu, uint64_t va);
static void walk_end(HvCpu *cpu);

void hv_ijc_switch(HvCpu *cpu) {
    int asid = current_asid(cpu);
    if (asid < 0) { /* no ASIDs to tell processes apart: a switch forgets the old one */
        ret_new(cpu, 0);
        cpu->ijc_shared_salt = 0;
        cpu->ijc_salt[0] = (uint64_t)fresh_cid(cpu) << 48;
        return;
    }
    /* Bracket with walk_begin(HV_WALK_ANY)/walk_end so concurrent remote TLBIs targeting this ASID detect
       asid_ret_cid/asid_cid restoration and retry instead of leaving a stale salt live. */
    walk_begin(cpu, HV_WALK_ANY);
    uint64_t base = cpu->ttbr0_el1 & OA_MASK & ~1ull;
    uint16_t cid = __atomic_load_n(&cpu->asid_cid[asid], __ATOMIC_ACQUIRE);
    if (!cid || cpu->asid_base[asid] != base) {
        cid = fresh_cid(cpu);
        __atomic_store_n(&cpu->asid_cid[asid], cid, __ATOMIC_RELEASE);
        __atomic_store_n(&cpu->asid_ret_cid[asid], 0, __ATOMIC_RELEASE);
        cpu->asid_base[asid] = base;
        cpu->cid_asid[cid] = (uint16_t)asid;
        if (cpu->nasid_log < HV_ASID_LOG) cpu->asid_log[cpu->nasid_log] = (uint16_t)asid;
        if (cpu->nasid_log <= HV_ASID_LOG) cpu->nasid_log++;
    }
    cpu->ijc_salt[0] = (uint64_t)cid << 48;
    uint16_t rcid = __atomic_load_n(&cpu->asid_ret_cid[asid], __ATOMIC_ACQUIRE);
    if (!rcid) {
        rcid = fresh_ret_cid(cpu);
        __atomic_store_n(&cpu->asid_ret_cid[asid], rcid, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&cpu->ret_salt[0].v, (uint64_t)rcid << 48, __ATOMIC_RELEASE);
    walk_end(cpu);
}

void hv_ijc_drop_asid(HvCpu *cpu, uint16_t asid) {
    if (cpu->m) cpu->m->stats.ijc_resets++;
    __atomic_store_n(&cpu->asid_cid[asid], 0, __ATOMIC_RELEASE);
    __atomic_store_n(&cpu->asid_ret_cid[asid], 0, __ATOMIC_RELEASE);
    int cur = current_asid(cpu);
    if (cur == asid || cur < 0) hv_ijc_switch(cpu); /* without ASIDs, any drop may be about the current process */
}

void hv_ijc_reset(HvCpu *cpu, int kernel) {
    if (cpu->m && cpu->m->stats_interval) cpu->m->stats.ijc_reset_kind[kernel ? 1 : 0]++;
    if (!kernel) clear_all_asid_ret(cpu);
    ret_new(cpu, kernel);
    clear_last_fill(cpu->pc_state, 0);
    clear_last_fill(cpu->pc_state, 1);
    /* Every entry of the half is dead now (new ids or kernel generation): so are their hints. */
    if (cpu->pc_state) memset(cpu->pc_state->ijc_hint[kernel], 0, sizeof cpu->pc_state->ijc_hint[kernel]);
    if (cpu->m) {
        cpu->m->stats.ijc_resets++;
        memset(cpu->pc_state->ijc_pages[kernel], 0, sizeof cpu->pc_state->ijc_pages[kernel]);
    }
    if (kernel) {
        /* Kernel VAs have 0xffff in bits 63..48, so the salt must not make that 0 (the empty tag). */
        if (++cpu->kernel_gen >= 0xffff) {
            ijc_clear(cpu, 1);
            cpu->kernel_gen = 1;
        }
        cpu->ijc_salt[1] = (uint64_t)cpu->kernel_gen << 48;
        return;
    }
    /* Every process gets a new user id: clear the ids given since the last time (all, if the log ran over).
       The (id, page) set keeps the dead ids' pages (no live id matches them) until it is half full. */
    if (cpu->nasid_log <= HV_ASID_LOG)
        for (uint32_t k = 0; k < cpu->nasid_log; k++) cpu->asid_cid[cpu->asid_log[k]] = 0;
    else
        memset(cpu->asid_cid, 0, sizeof cpu->asid_cid);
    cpu->nasid_log = 0;
    shared_ijc_reset(cpu);
    clear_last_fill(cpu->pc_state, 0);
    hv_ijc_switch(cpu);
}

/* TTBR0 changed or an ASID was dropped: only user-half (TTBR0) translations go;
   the kernel's TTBR1 entries stay. */
static void tlb_flush_user_slots_impl(HvCpu *cpu, int keep_shared_ijc) {
    if (cpu->m) cpu->m->stats.tlb_flushes++;
    wc_clear_half(cpu->pc_state, 0);
    sp_tlb_clear_half(cpu, 0);
    if (!keep_shared_ijc) {
        cpu->ijc_shared_salt = 0;
        if (cpu->pc_state) cpu->pc_state->shared_ijc_seed_ttbr0 = 0;
    }
    /* On XNU's post-TTBR0 local TLBI VMALLE1 (keep_shared_ijc==1), preserve verified shared-dyld TLB
       entries when HV_SHARED_KEEP is active, user/shared fill lists did not overflow, and
       shared_kept_ttbr0 matches the current ttbr0_el1 from the immediately preceding switch. */
    uint32_t n = cpu->nuser_fills, ns = cpu->nshared_fills;
    int keep_shared_tlb = keep_shared_ijc && hv_knob[HV_K_SHAREDKEEP] && cpu->pc_state &&
                          cpu->ttbr0_el1 && n <= HV_USER_FILLS && ns <= HV_SHARED_FILLS &&
                          __atomic_load_n(&cpu->pc_state->shared_kept_ttbr0, __ATOMIC_ACQUIRE) == cpu->ttbr0_el1;
    if (!keep_shared_tlb && cpu->pc_state) {
        __atomic_store_n(&cpu->pc_state->shared_ttbr0, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&cpu->pc_state->shared_kept_ttbr0, 0, __ATOMIC_RELEASE);
    }
    cpu->nuser_fills = 0;
    user_fill_clear_list(cpu, n);
    if (!keep_shared_tlb) {
        cpu->nshared_fills = 0;
        shared_fill_clear_list(cpu, ns);
        for (int w = 0; w < 4; w++) cpu->shared_chunks_used[w] = 0;
    }
    if (n <= HV_USER_FILLS && (keep_shared_tlb || ns <= HV_SHARED_FILLS)) {
        for (uint32_t k = 0; k < n; k++) {
            uint16_t code = cpu->user_fills[k];
            HvTlbEntry *e = hv_tlb_at(cpu, code);
            if (!hv_tlb_is_none(e->tag) && !((entry_va(e, hv_tlb_table_of(code)) >> 55) & 1)) tlb_empty(cpu, e); /* the slot may hold a kernel page by now */
        }
        if (!keep_shared_tlb) {
            for (uint32_t k = 0; k < ns; k++) {
                uint16_t code = cpu->shared_fills[k];
                HvTlbEntry *e = hv_tlb_at(cpu, code);
                if (!hv_tlb_is_none(e->tag) && !((entry_va(e, hv_tlb_table_of(code)) >> 55) & 1)) tlb_empty(cpu, e);
            }
        }
        return;
    }
    for (int t = 0; t < 4; t++)
        for (uint32_t i = 0; i < HV_TLB_SIZE; i++) {
            HvTlbEntry *e = hv_tlb_ent(cpu, i, t);
            if (!hv_tlb_is_none(e->tag) && !((entry_va(e, t) >> 55) & 1)) tlb_empty(cpu, e);
        }
}

static void tlb_flush_user_slots(HvCpu *cpu) {
    tlb_flush_user_slots_impl(cpu, 0);
}

void hv_tlb_flush_user(HvCpu *cpu) {
    hv_window_drop_all(cpu);
    tlb_flush_user_slots(cpu);
}

void hv_tlb_flush_user_all(HvCpu *cpu) {
    hv_tlb_flush_user(cpu);
    hv_tlb_stash_drop(cpu, -1);
    hv_ijc_reset(cpu, 0);
}

/* Post-TTBR0 local TLBI VMALLE1 (HV_SWITCH_FLUSH >= 4): flush this CPU's active user SW-TLB
   and any stale-ASID pool window (same ASID, different TTBR0), keeping other warm process
   windows, stashes, and ASID-tagged user IJC/RAS/PIC intact. */
void hv_tlb_flush_user_switch(HvCpu *cpu) {
    int asid = current_asid(cpu);
    if (asid < 0) {
        hv_tlb_flush_user_all(cpu);
        return;
    }
    hv_window_drop_stale_asid(cpu, asid, cpu->ttbr0_el1);
    tlb_flush_user_slots_impl(cpu, 1);
}

/* A TLBI for a big user range: only the user entries filled since the last
   flush that fall in it (all of them if there were too many to list). */
void hv_tlb_flush_user_range_asid(HvCpu *cpu, uint64_t va, uint64_t len, int asid) {
    hv_window_drop_range_asid(cpu, va, len, asid);
    wc_drop_range(cpu, va, len, 0);
    sp_tlb_clear_range(cpu, va, len, 0);
    uint64_t lo = va & 0x00ffffffffffffffull;
    int hits_shared = !len || lo + len < lo ||
                      (lo < SHARED_LO + ((uint64_t)SHARED_CHUNKS << 25) && lo + len > SHARED_LO);
    if (cpu->pc_state && hits_shared) {
        __atomic_store_n(&cpu->pc_state->shared_ttbr0, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&cpu->pc_state->shared_kept_ttbr0, 0, __ATOMIC_RELEASE);
    }
    uint32_t n = cpu->nuser_fills, ns = cpu->nshared_fills;
    if (n > HV_USER_FILLS || ns > HV_SHARED_FILLS) {
        tlb_flush_user_slots(cpu);
        return;
    }
    if (cpu->m) if (cpu->m->stats_interval) cpu->m->stats.tlb_range_flushes++;
    for (uint32_t k = 0; k < n; k++) {
        uint16_t code = cpu->user_fills[k];
        HvTlbEntry *e = hv_tlb_at(cpu, code);
        if (hv_tlb_is_none(e->tag)) continue;
        uint64_t tag_va = entry_va(e, hv_tlb_table_of(code));
        if ((tag_va >> 55) & 1) continue; /* the slot holds a kernel page by now */
        /* Any overlap (a 4 KB-granule range may start inside the page); tagged addresses: by the low 56 bits. */
        uint64_t pg = tag_va & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK;
        if (pg < lo + len && pg + PAGE_MASK + 1 > lo) tlb_empty(cpu, e);
    }
    if (ns && lo < SHARED_LO + ((uint64_t)SHARED_CHUNKS << 25) && lo + len > SHARED_LO) {
        for (uint32_t k = 0; k < ns; k++) {
            uint16_t code = cpu->shared_fills[k];
            HvTlbEntry *e = hv_tlb_at(cpu, code);
            if (hv_tlb_is_none(e->tag)) continue;
            uint64_t tag_va = entry_va(e, hv_tlb_table_of(code));
            if ((tag_va >> 55) & 1) continue;
            uint64_t pg = tag_va & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK;
            if (pg < lo + len && pg + PAGE_MASK + 1 > lo) tlb_empty(cpu, e);
        }
    }
}

void hv_tlb_flush_user_range(HvCpu *cpu, uint64_t va, uint64_t len) {
    hv_tlb_flush_user_range_asid(cpu, va, len, -1);
}

/* A big range of kernel VAs. A full flush here also dropped every process's entries and both halves of the branch
   caches, and macOS 27 sends ranges like this hundreds of times a second (a phone running it did 120-260 full flushes a
   second, Sequoia none). Up to 64 MB page by page, as small ranges are; past that, a scan for kernel entries in the range
   and the kernel half of the branch caches. */
void hv_tlb_flush_kernel_range(HvCpu *cpu, uint64_t va, uint64_t len) {
    hv_kwindow_drop_range(cpu, va, len);
    wc_drop_range(cpu, va, len, 1);
    if (cpu->m && cpu->m->stats_interval) cpu->m->stats.kernel_ranges++;
    uint64_t first = va & ~(uint64_t)PAGE_MASK;
    if (len <= (4096ull << HV_TLB_PAGE_BITS)) {
        for (uint64_t p = first; p < va + len; p += 1ull << HV_TLB_PAGE_BITS) hv_tlb_flush_va_asid(cpu, p, -1);
        return;
    }
    uint64_t lo = first & 0x00ffffffffffffffull, hi = (va + len) & 0x00ffffffffffffffull; /* tagged addresses: by the low 56 bits */
    sp_tlb_clear_half(cpu, 1);
    for (int t = 0; t < 4; t++)
        for (uint32_t i = 0; i < HV_TLB_SIZE; i++) {
            HvTlbEntry *e = hv_tlb_ent(cpu, i, t);
            if (hv_tlb_is_none(e->tag)) continue;
            uint64_t tag_va = entry_va(e, t);
            if (!((tag_va >> 55) & 1)) continue; /* a process's page */
            uint64_t pg = tag_va & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK;
            if (pg < hi && pg + PAGE_MASK + 1 > lo) tlb_empty(cpu, e);
        }
    hv_ijc_reset(cpu, 1);
}

/* RAM page pg just became code: drop write permission (clear bit 0 of tag) from cpu's entries for it.
   Uses per-page exact wr_slot (0 = never writable, slot+1 = O(1) 3-entry check) before falling back to a full TLB scan. */
void hv_tlb_protect_code_page(HvCpu *cpu, HvRam *ram, uint64_t pg) {
    const uint8_t *host_page = ram->host + (pg << HV_TLB_PAGE_BITS);
    uint64_t ws = ram->wr_slot ? __atomic_load_n(&ram->wr_slot[pg], __ATOMIC_ACQUIRE) : ~0ull;
    if (ws == 0) {
        if (cpu->m && cpu->m->stats_interval) cpu->m->stats.protect_kind[0]++;
        return;
    }
    HvPerCpu *p = cpu->pc_state;
    if (p) {
        uint32_t b = write_bloom_bit(pg);
        if (!(__atomic_load_n(&p->write_bloom[b >> 6], __ATOMIC_ACQUIRE) & (1ull << (b & 63u)))) {
            if (cpu->m && cpu->m->stats_interval) cpu->m->stats.protect_kind[0]++;
            return;
        }
    }
    uint32_t slots[4] = {(uint32_t)(ws & 0xffffu), (uint32_t)((ws >> 16) & 0xffffu),
                         (uint32_t)((ws >> 32) & 0xffffu), (uint32_t)(ws >> 48)};
    if (slots[3] != 0xffffu) {
        for (int t = 0; t < 3; t++) {
            HvTlbEntry *se = &cpu->sp_tlb[t];
            uint64_t stag = __atomic_load_n(&se->tag, __ATOMIC_ACQUIRE);
            if (stag) {
                int64_t saddend = __atomic_load_n(&se->addend, __ATOMIC_RELAXED);
                if ((const uint8_t *)(uintptr_t)(hv_tlb_tag_va(stag) + (uint64_t)saddend) == host_page)
                    __atomic_compare_exchange_n(&se->tag, &stag, 0, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
            }
            for (int lane = 0; lane < 4 && slots[lane]; lane++) {
                HvTlbEntry *e = hv_tlb_ent(cpu, slots[lane] - 1u, t);
                uint64_t tag = __atomic_load_n(&e->tag, __ATOMIC_ACQUIRE);
                if (hv_tlb_is_rw(tag)) {
                    int64_t addend = __atomic_load_n(&e->addend, __ATOMIC_RELAXED);
                    if ((const uint8_t *)(uintptr_t)(hv_tlb_tag_va(tag) + (uint64_t)addend) == host_page)
                        __atomic_compare_exchange_n(&e->tag, &tag, tag & ~1ull, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
                }
            }
        }
        if (cpu->m && cpu->m->stats_interval) cpu->m->stats.protect_kind[1]++;
        return;
    }
    if (cpu->m && cpu->m->stats_interval) cpu->m->stats.protect_kind[2]++;
    hv_tlb_protect_code(cpu, host_page);
}

void hv_tlb_protect_code(HvCpu *cpu, const uint8_t *host_page) {
    for (int t = 0; t < 3; t++) {
        HvTlbEntry *se = &cpu->sp_tlb[t];
        uint64_t stag = __atomic_load_n(&se->tag, __ATOMIC_ACQUIRE);
        if (stag) {
            int64_t saddend = __atomic_load_n(&se->addend, __ATOMIC_RELAXED);
            if ((const uint8_t *)(uintptr_t)(hv_tlb_tag_va(stag) + (uint64_t)saddend) == host_page)
                __atomic_compare_exchange_n(&se->tag, &stag, 0, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
        }
        for (uint32_t i = 0; i < HV_TLB_SIZE; i++) {
            HvTlbEntry *e = hv_tlb_ent(cpu, i, t);
            uint64_t tag = __atomic_load_n(&e->tag, __ATOMIC_ACQUIRE);
            if (!hv_tlb_is_rw(tag)) continue;
            int64_t addend = __atomic_load_n(&e->addend, __ATOMIC_RELAXED);
            if ((const uint8_t *)(uintptr_t)(hv_tlb_tag_va(tag) + (uint64_t)addend) == host_page)
                __atomic_compare_exchange_n(&e->tag, &tag, tag & ~1ull, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
        }
    }
}

/* Forget one salt's cached targets in one 16 KB page. A page's 4096 possible
   targets have 4096 known slots in each table, so only those are looked at. */
/* local: cpu itself (it may empty the page's hint slot afterwards). */
static void ijc_clear_page(HvCpu *cpu, uint64_t page, int kernel, uint64_t salt, int local) {
    HvPerCpu *m = cpu->pc_state;
    uint64_t key = (page ^ salt) | 1;
    __typeof__(m->ijc_hint[0][0]) *h = &m->ijc_hint[kernel][hint_slot(key)];
    uint64_t hk = __atomic_load_n(&h->key, __ATOMIC_RELAXED);
    /* Another key's slot means this one has filled nothing since its own drop or the last reset. */
    uint64_t bits = hk == key ? __atomic_load_n(&h->bits, __ATOMIC_RELAXED) : hk == ~0ull ? ~0ull : 0;
    if (!bits) return;
    for (int t = kernel; t < HV_IJC_TABLES; t += 2) {
        if (!(m->ijc_tables_used >> t & 1)) continue;
        uint64_t *tab = m->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8);
        for (uint32_t piece = 0; piece < 64; piece++) {
            if (!(bits >> piece & 1)) continue;
            for (uint32_t o = piece * 64; o < piece * 64 + 64; o++) {
                uint64_t tag = (page | (uint64_t)o << 2) ^ salt;
                uint32_t i = hv_ijc_index(tag);
                uint64_t *ent = tab + (size_t)i * 2;
                if (ent[0] == tag) ent[0] = ijc_none(i);
                if (ent[2] == tag) ent[2] = ijc_none(i);
            }
        }
    }
    if (local && hk == key) h->key = 0, h->bits = 0;
}

/* The page may hold cached branch targets even if its TLB entry is gone: forget
   them, if the filters say it has any. */
/* remote: another CPU doing it (hv_tlbi_drop_remote_va): returns 0 instead of
   starting the user half over, which only cpu itself may do. */
static int ijc_drop_va(HvCpu *cpu, uint64_t va, int asid, int remote) {
    int kernel = (va >> 55) & 1;
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    int ret_bumped = 0;
    {   /* A return or PIC entry may lead into the page. For the kernel only if it is code the CPU has run.
           For user space, per-ASID ret_salt[0] survives switches, so also clear asid_ret_cid[asid] for
           non-current ASIDs when uexec_bloom indicates the page may hold user code. */
        uint64_t page = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
        uint32_t sl = (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
        const HvTlbEntry *ti = hv_tlb_ent(cpu, sl, 3);
        int some;
        if (kernel) {
            some = ti->tag == hv_exec_key(page | 1ull, ti->addend);
        } else {
            some = hv_uexec_may_have_page(m, page);
        }
        if (some) {
            if (kernel) {
                if (!remote) ret_new(cpu, 1);
                else if (!ret_new_remote(cpu, 1)) return 0;
                ret_bumped = 1;
            } else if (asid < 0) {
                if (remote) return 0;
                clear_all_asid_ret(cpu);
                ret_new(cpu, 0);
                ret_bumped = 1;
            } else {
                __atomic_store_n(&cpu->asid_ret_cid[asid], 0, __ATOMIC_RELEASE);
                int cur = current_asid(cpu);
                if (asid == cur || cur < 0) {
                    if (!remote) ret_new(cpu, 0);
                    else if (!ret_new_remote(cpu, 0)) return 0;
                    ret_bumped = 1;
                }
            }
        }
    }
    if (m && p) {
        int drop = 0;
        if (kernel) {
            uint32_t k = hv_ijc_key(va, cpu->ijc_salt[1]);
            drop = p->ijc_keyed[k >> 6] >> (k & 63) & 1;
        } else if (asid < 0) { /* every address space: any process's targets in the page count */
            uint32_t h = (uint32_t)(va >> HV_TLB_PAGE_BITS) & 0xffff;
            drop = p->ijc_pages[0][h >> 6] >> (h & 63) & 1;
        } else {
            uint64_t salt = current_asid(cpu) < 0 ? cpu->ijc_salt[0] : (uint64_t)cpu->asid_cid[asid] << 48;
            drop = (salt >> 48) && ucode_has(p, (uint32_t)(salt >> 48), va);
        }
        if (drop) {
            if (remote && !kernel && asid < 0) return 0;
            if (!ret_bumped) {
                if (!kernel && asid >= 0) __atomic_store_n(&cpu->asid_ret_cid[asid], 0, __ATOMIC_RELEASE);
                if (kernel || asid < 0 || asid == current_asid(cpu) || current_asid(cpu) < 0) {
                    if (!kernel && asid < 0) clear_all_asid_ret(cpu);
                    if (!remote) ret_new(cpu, kernel);
                    else if (!ret_new_remote(cpu, kernel)) return 0;
                }
            }
            m->stats.reset_why[kernel ? 3 : 2]++;
            uint64_t page = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
            if (kernel) ijc_clear_page(cpu, page, 1, cpu->ijc_salt[1], !remote);
            else if (asid < 0) m->stats.reset_why[5]++, hv_ijc_reset(cpu, 0); /* every address space: their slots differ, so start the user half over */
            else ijc_clear_page(cpu, page, 0, current_asid(cpu) < 0 ? cpu->ijc_salt[0] : (uint64_t)cpu->asid_cid[asid] << 48, !remote);
        }
        /* Shared-region IJC entries (shared_ijc_cid) live under a process-independent salt. */
        if (!kernel) {
            uint16_t scid = __atomic_load_n(&p->shared_ijc_cid, __ATOMIC_ACQUIRE);
            if (scid && (((va & 0x00ffffffffffffffull) - SHARED_LO) >> 25) < SHARED_CHUNKS &&
                ucode_has(p, scid, va)) {
                if (remote) return 0; /* ultra-rare shared code page TLBI: let target drop it and bump ret_salt */
                if (!ret_bumped) {
                    clear_all_asid_ret(cpu);
                    ret_new(cpu, 0);
                    ret_bumped = 1;
                }
                uint64_t page = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
                ijc_clear_page(cpu, page, 0, (uint64_t)scid << 48, 1);
            }
        }
    }
    return 1;
}

void hv_ijc_drop_va(HvCpu *cpu, uint64_t va, int asid) {
    ijc_drop_va(cpu, va, asid, 0);
}

static void stash_drop_va(HvPerCpu *p, uint64_t va, int asid);
static void stash_drop_range(HvPerCpu *p, uint64_t va, uint64_t npages, int asid);

/* Clear only the TLB tables that can legally hold `va` (table 0 = EL0 user only; table 2 = PAN=1 kernel only). */
static inline void tlb_empty_va_tables(HvCpu *cpu, uint32_t idx, int kernel) {
    if (!kernel) {
        tlb_empty(cpu, hv_tlb_ent(cpu, idx, 0));
        tlb_empty(cpu, hv_tlb_ent(cpu, idx, 1));
        tlb_empty(cpu, hv_tlb_ent(cpu, idx, 3));
    } else {
        tlb_empty(cpu, hv_tlb_ent(cpu, idx, 1));
        tlb_empty(cpu, hv_tlb_ent(cpu, idx, 2));
        tlb_empty(cpu, hv_tlb_ent(cpu, idx, 3));
    }
}

void hv_tlb_flush_va_asid(HvCpu *cpu, uint64_t va, int asid) {
    /* Tagged addresses may sit in any slot's tag byte, so check by the low 56 bits. */
    wc_drop_va(cpu, va);
    int kernel = (va >> 55) & 1;
    uint32_t idx = (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    hv_ijc_drop_va(cpu, va, asid);
    if (!kernel) hv_tlb_stash_drop(cpu, asid), hv_window_drop_range_asid(cpu, va, 1, asid);
    else hv_kwindow_drop_range(cpu, va, 1);
    sp_tlb_clear_va(cpu, va, kernel);
    tlb_empty_va_tables(cpu, idx, kernel);
}

/* One page (a TLBI by VA): as hv_tlb_flush_va_asid, but in the stashes only that page's entries go,
   not every entry of the address space (macOS 27 sends tens of thousands a second, and each made a
   process refill its whole TLB the next time it ran). Last-level TLBIs (leaf != 0) cannot invalidate
   L2 table descriptors so they preserve the WalkCache. */
static void tlb_flush_va_page_leaf_impl(HvCpu *cpu, uint64_t va, int asid, int leaf, int drop_win) {
    if (!leaf) wc_drop_va(cpu, va);
    int kernel = (va >> 55) & 1;
    uint32_t idx = (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    hv_ijc_drop_va(cpu, va, asid);
    if (!kernel && cpu->pc_state) {
        stash_drop_va(cpu->pc_state, va, asid);
        if (drop_win) hv_window_drop_range_asid(cpu, va, 1, asid);
    } else if (kernel && drop_win) {
        hv_kwindow_drop_range(cpu, va, 1);
    }
    sp_tlb_clear_va(cpu, va, kernel);
    tlb_empty_va_tables(cpu, idx, kernel);
}

void hv_tlb_flush_va_page_leaf(HvCpu *cpu, uint64_t va, int asid, int leaf) {
    tlb_flush_va_page_leaf_impl(cpu, va, asid, leaf, 1);
}

void hv_tlb_flush_va_page(HvCpu *cpu, uint64_t va, int asid) {
    hv_tlb_flush_va_page_leaf(cpu, va, asid, 0);
}

/* Small-range TLBI: one coalesced stash/window range drop instead of wiping the whole stash and
   calling mmap per page. */
static void tlb_flush_va_range_impl(HvCpu *cpu, uint64_t va, uint64_t len, int asid, int leaf, int drop_win) {
    int kernel = (va >> 55) & 1;
    uint64_t first = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    uint64_t end = va + len;
    uint64_t npages = ((end - first) + PAGE_MASK) >> HV_TLB_PAGE_BITS;
    if (!kernel && cpu->pc_state) {
        stash_drop_range(cpu->pc_state, first, npages, asid);
        if (drop_win && hv_knob[HV_K_EL0WINDOW]) hv_window_drop_range_asid(cpu, first, npages << HV_TLB_PAGE_BITS, asid);
    } else if (kernel && drop_win && hv_knob[HV_K_EL1WINDOW]) {
        hv_kwindow_drop_range(cpu, first, npages << HV_TLB_PAGE_BITS);
    }
    sp_tlb_clear_range(cpu, first, npages << HV_TLB_PAGE_BITS, kernel);
    if (!leaf) wc_drop_range(cpu, first, npages << HV_TLB_PAGE_BITS, kernel);
    for (uint64_t p = first; p < end; p += 1ull << HV_TLB_PAGE_BITS) {
        hv_ijc_drop_va(cpu, p, asid);
        tlb_empty_va_tables(cpu, (uint32_t)(p >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), kernel);
    }
}

void hv_tlb_flush_va_range(HvCpu *cpu, uint64_t va, uint64_t len, int asid, int leaf) {
    tlb_flush_va_range_impl(cpu, va, len, asid, leaf, 1);
}

static void tlb_flush_asid_impl(HvCpu *cpu, uint16_t asid, int drop_win) {
    int cur = current_asid(cpu);
    if (drop_win) hv_window_drop_asid(cpu, cur < 0 ? -1 : (int)asid);
    if (cur == (int)asid || cur < 0) tlb_flush_user_slots(cpu);
    else {
        wc_clear_half(cpu->pc_state, 0);
        sp_tlb_clear_half(cpu, 0);
        if (cpu->pc_state) {
            uint64_t st = __atomic_load_n(&cpu->pc_state->shared_ttbr0, __ATOMIC_ACQUIRE);
            if (st && (uint16_t)(st >> 48) == asid)
                __atomic_compare_exchange_n(&cpu->pc_state->shared_ttbr0, &st, 0, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
            uint64_t sk = __atomic_load_n(&cpu->pc_state->shared_kept_ttbr0, __ATOMIC_ACQUIRE);
            if (sk && (uint16_t)(sk >> 48) == asid)
                __atomic_compare_exchange_n(&cpu->pc_state->shared_kept_ttbr0, &sk, 0, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
        }
    }
    hv_tlb_stash_drop(cpu, (int)asid);
}

void hv_tlb_flush_asid(HvCpu *cpu, uint16_t asid) {
    tlb_flush_asid_impl(cpu, asid, 1);
}

/* A TLBI by range too big to do page by page in the TLB (which then drops its
   user half): forget cached branch targets only in the range's code pages. */
void hv_ijc_drop_range(HvCpu *cpu, uint64_t va, uint64_t len, int asid) {
    HvMachine *m = cpu->m;
    if (!m) return;
    if (asid < 0) { /* every address space */
        m->stats.reset_why[5]++;
        hv_ijc_reset(cpu, 0);
        return;
    }
    __atomic_store_n(&cpu->asid_ret_cid[asid], 0, __ATOMIC_RELEASE);
    if (asid == current_asid(cpu) || current_asid(cpu) < 0) ret_new(cpu, 0);
    /* If the range overlaps [SHARED_LO, +8GB) and shared_ijc_cid has targets in those chunks, drop them too. */
    if (cpu->pc_state && cpu->pc_state->shared_ijc_cid &&
        (va & 0x00ffffffffffffffull) < SHARED_LO + ((uint64_t)SHARED_CHUNKS << 25) &&
        (va & 0x00ffffffffffffffull) + len > SHARED_LO) {
        uint32_t scid = cpu->pc_state->shared_ijc_cid;
        uint64_t sc0 = va >> 25, sc1 = (va + len - 1) >> 25;
        uint64_t sfirst = va >> HV_TLB_PAGE_BITS, slast = (va + len - 1) >> HV_TLB_PAGE_BITS;
        int swide = sc1 - sc0 >= 255;
        uint64_t sn = 0;
        for (uint64_t c = sc0; !swide && c <= sc1 && sn < 4096; c++)
            if (cpu->pc_state->cid_chunks[scid][(c & 255) >> 6] >> (c & 63) & 1) {
                uint64_t a = c << 11 > sfirst ? c << 11 : sfirst, b = ((c + 1) << 11) - 1 < slast ? ((c + 1) << 11) - 1 : slast;
                sn += b - a + 1;
            }
        if (swide || sn >= 4096) {
            clear_all_asid_ret(cpu);
            ret_new(cpu, 0);
            shared_ijc_reset(cpu);
        } else if (sn > 0) {
            clear_all_asid_ret(cpu);
            ret_new(cpu, 0);
            for (uint64_t c = sc0; c <= sc1; c++) {
                if (!(cpu->pc_state->cid_chunks[scid][(c & 255) >> 6] >> (c & 63) & 1)) continue;
                uint64_t a = c << 11 > sfirst ? c << 11 : sfirst, b = ((c + 1) << 11) - 1 < slast ? ((c + 1) << 11) - 1 : slast;
                for (uint64_t p = a; p <= b; p++)
                    if (ucode_has(cpu->pc_state, scid, p << HV_TLB_PAGE_BITS))
                        ijc_clear_page(cpu, p << HV_TLB_PAGE_BITS, 0, (uint64_t)scid << 48, 1);
            }
        }
    }
    uint64_t salt = current_asid(cpu) < 0 ? cpu->ijc_salt[0] : (uint64_t)cpu->asid_cid[asid] << 48;
    uint32_t cid = (uint32_t)(salt >> 48);
    if (!cid) return; /* nothing cached for it */
    uint64_t first = va >> HV_TLB_PAGE_BITS, last = (va + len - 1) >> HV_TLB_PAGE_BITS;
    {   /* nothing cached in the chunks the range covers: nothing to drop */
        uint64_t c0 = va >> 25, c1 = (va + len - 1) >> 25;
        int any = c1 - c0 >= 255;
        for (uint64_t c = c0; !any && c <= c1; c++)
            any = cpu->pc_state->cid_chunks[cid][(c & 255) >> 6] >> (c & 63) & 1;
        if (!any) {
            if (m->stats_interval) m->stats.range_spared++;
            return;
        }
    }
    /* Page by page, but only in the range's 32 MB chunks that hold cached targets (a big unmapping, a heap or a
       file, mostly holds none); past 4096 such pages, scanning costs more than the cold start: drop the address space. */
    uint64_t c0 = va >> 25, c1 = (va + len - 1) >> 25, n = 0;
    int wide = c1 - c0 >= 255; /* the chunk bits wrap at 8 GB */
    for (uint64_t c = c0; !wide && c <= c1 && n < 4096; c++)
        if (cpu->pc_state->cid_chunks[cid][(c & 255) >> 6] >> (c & 63) & 1) {
            uint64_t a = c << 11 > first ? c << 11 : first, b = ((c + 1) << 11) - 1 < last ? ((c + 1) << 11) - 1 : last;
            n += b - a + 1;
        }
    if (wide || n >= 4096) {
        if (m->stats_interval) m->stats.ijc_reset_kind[3]++;
        hv_ijc_drop_asid(cpu, (uint16_t)asid);
        return;
    }
    for (uint64_t c = c0; c <= c1; c++) {
        if (!(cpu->pc_state->cid_chunks[cid][(c & 255) >> 6] >> (c & 63) & 1)) continue;
        uint64_t a = c << 11 > first ? c << 11 : first, b = ((c + 1) << 11) - 1 < last ? ((c + 1) << 11) - 1 : last;
        for (uint64_t p = a; p <= b; p++)
            if (ucode_has(cpu->pc_state, cid, p << HV_TLB_PAGE_BITS)) {
                m->stats.reset_why[2]++;
                ijc_clear_page(cpu, p << HV_TLB_PAGE_BITS, 0, salt, 1);
            }
    }
}

void hv_tlb_flush_va(HvCpu *cpu, uint64_t va) {
    hv_tlb_flush_va_asid(cpu, va, -1);
}

static void stash_drop(HvPerCpu *p, int asid);

/* HV_KVA_HIST (measuring, for a kernel fastmem window): which kernel VAs get TLB fills, per GB from the bottom of xnu's
   kernel VA space, and how many distinct 16 KB pages. hv_kva_hist_dump writes it out. */
#define KVA_GBS 2048 /* buckets: 2048 of 1 GB from 0xfffffe0000000000 by default; HV_KVA_BASE (hex) and HV_KVA_SHIFT move and widen them */
static uint64_t KVA_BASE = 0xfffffe0000000000ull;
static int kva_shift = 30;
static uint64_t kva_fills[KVA_GBS], kva_pages_n[KVA_GBS], kva_below, kva_above;
static uint8_t *kva_seen; /* one bit per page */
static int kva_on = -1;
static void kva_note(uint64_t va) {
    if (kva_on < 0) {
        kva_on = getenv("HV_KVA_HIST") != NULL;
        if (getenv("HV_KVA_BASE")) KVA_BASE = strtoull(getenv("HV_KVA_BASE"), NULL, 16);
        if (getenv("HV_KVA_SHIFT")) kva_shift = atoi(getenv("HV_KVA_SHIFT"));
    }
    if (!kva_on) return;
    if (!kva_seen) kva_seen = calloc((size_t)KVA_GBS << (kva_shift - HV_TLB_PAGE_BITS - 3), 1);
    if (va < KVA_BASE) { __atomic_add_fetch(&kva_below, 1, __ATOMIC_RELAXED); return; }
    uint64_t off = va - KVA_BASE, gb = off >> kva_shift;
    if (gb >= KVA_GBS) { __atomic_add_fetch(&kva_above, 1, __ATOMIC_RELAXED); return; }
    __atomic_add_fetch(&kva_fills[gb], 1, __ATOMIC_RELAXED);
    uint64_t pg = off >> HV_TLB_PAGE_BITS;
    uint8_t bit = (uint8_t)(1u << (pg & 7));
    if (!(__atomic_fetch_or(&kva_seen[pg >> 3], bit, __ATOMIC_RELAXED) & bit)) __atomic_add_fetch(&kva_pages_n[gb], 1, __ATOMIC_RELAXED);
}

void hv_kva_hist_dump(FILE *f) {
    if (kva_on <= 0) return;
    fprintf(f, "kva below %llu above %llu (outside %d buckets of 2^%d bytes from %llx)\n", (unsigned long long)kva_below, (unsigned long long)kva_above, KVA_GBS, kva_shift, (unsigned long long)KVA_BASE);
    for (int g = 0; g < KVA_GBS; g++)
        if (kva_fills[g]) fprintf(f, "kva gb %d fills %llu pages %llu\n", g, (unsigned long long)kva_fills[g], (unsigned long long)kva_pages_n[g]);
}

static void tlb_fill(HvCpu *cpu, uint64_t va, int el, const HvWalk *w) {
    if ((va >> 55) & 1) kva_note(va & ~(uint64_t)PAGE_MASK);
    if (w->block_size < (1ull << HV_TLB_PAGE_BITS)) return; /* smaller guest pages: slow path only */
    HvRam *ram = ram_of(cpu->m, w->pa);
    if (!ram) return;
    uint64_t page_pa = w->pa & ~PAGE_MASK;
    if (page_pa < ram->pa || page_pa + PAGE_MASK + 1 - ram->pa > ram->size) return;
    uint64_t pg = (page_pa - ram->pa) >> HV_TLB_PAGE_BITS;
    uint64_t page_va = va & ~PAGE_MASK;
    int table = hv_tlb_table(cpu, el);
    uint32_t slot = (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    HvTlbEntry *e = hv_tlb_ent(cpu, slot, table);
    uint64_t none = empty_tag(cpu, e);
    if (!w->r) {
        __atomic_store_n(&e->tag, none, __ATOMIC_RELAXED);
        e->addend = 0;
        if (cpu->sp_tlb[table].tag && hv_tlb_tag_va(cpu->sp_tlb[table].tag) == page_va)
            __atomic_store_n(&cpu->sp_tlb[table].tag, 0, __ATOMIC_RELAXED);
        return;
    }
    if (!((page_va >> 55) & 1)) {
        note_user_fill(cpu, page_va, (uint16_t)hv_tlb_code(slot, table));
    } else {
        if (cpu->nkernel_fills < HV_KERNEL_FILLS) cpu->kernel_fills[cpu->nkernel_fills] = (uint16_t)hv_tlb_code(slot, table);
        if (cpu->nkernel_fills <= HV_KERNEL_FILLS) cpu->nkernel_fills++;
    }
    /* Writes to ROM or to pages we translated from take the slow path.
       tlb_fill runs inside walk_begin (SEQ_CST) .. walk_end (RELEASE), and a CPU setting
       code_pages[pg] = 1 (SEQ_CST) waits for any in-flight walk_seq to finish before calling
       hv_tlb_protect_code_page, so no second fence is needed here. */
    int rw = w->w && !ram->readonly && !__atomic_load_n(&ram->code_pages[pg], __ATOMIC_RELAXED);
    /* A watched page takes the slow path for every write. */
    if (cpu->m->watch_va && (cpu->m->watch_va & ~PAGE_MASK & 0x00ffffffffffffffull) == (page_va & 0x00ffffffffffffffull))
        rw = 0;
    if (cpu->m->watch_pa && (cpu->m->watch_pa & ~PAGE_MASK) == page_pa) rw = 0;
    if (rw) write_bloom_set(cpu->pc_state, pg), wr_slot_note(ram, pg, slot);
    else if (cpu->sp_tlb[table].tag && hv_tlb_tag_va(cpu->sp_tlb[table].tag) == page_va)
        __atomic_store_n(&cpu->sp_tlb[table].tag, 0, __ATOMIC_RELAXED);
    int64_t addend = (int64_t)((uint64_t)(uintptr_t)(ram->host + (page_pa - ram->pa)) - page_va);
    uint64_t tag = rw ? page_va - HV_TLB_ADJ : page_va - (HV_TLB_ADJ + 1);
    __atomic_store_n(&e->addend, addend, __ATOMIC_RELAXED);
    __atomic_store_n(&e->tag, tag, __ATOMIC_RELEASE);
}

/* Dedicated instruction TLB (table 3): never evicted by data loads/stores, shared across PAN=0/1.
   tag encodes (page_va | el) and addend in one word. */
static void itlb_fill(HvCpu *cpu, uint64_t va, int el, const HvWalk *w) {
    if ((va >> 55) & 1) kva_note(va & ~(uint64_t)PAGE_MASK);
    if (w->block_size < (1ull << HV_TLB_PAGE_BITS) || !w->x) return;
    HvRam *ram = ram_of(cpu->m, w->pa);
    if (!ram) return;
    uint64_t page_pa = w->pa & ~PAGE_MASK;
    if (page_pa < ram->pa || page_pa + PAGE_MASK + 1 - ram->pa > ram->size) return;
    uint64_t page_va = va & ~PAGE_MASK;
    uint32_t slot = (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    HvTlbEntry *e = hv_tlb_ent(cpu, slot, 3);
    if (!((page_va >> 55) & 1)) {
        note_user_fill(cpu, page_va, (uint16_t)hv_tlb_code(slot, 3));
    } else {
        if (cpu->nkernel_fills < HV_KERNEL_FILLS) cpu->kernel_fills[cpu->nkernel_fills] = (uint16_t)hv_tlb_code(slot, 3);
        if (cpu->nkernel_fills <= HV_KERNEL_FILLS) cpu->nkernel_fills++;
    }
    int64_t addend = (int64_t)((uint64_t)(uintptr_t)(ram->host + (page_pa - ram->pa)) - page_va);
    __atomic_store_n(&e->addend, addend, __ATOMIC_RELAXED);
    __atomic_store_n(&e->tag, hv_exec_key(page_va | (uint64_t)(el != 0), addend), __ATOMIC_RELEASE);
}

/* Prefill up to 3 neighbor executable 16 KB pages in the same 64 KB aligned L3 sub-line into
   EMPTY table-3 (iTLB) slots only. Runs inside walk_begin_group .. walk_end. */
static void prefill_l3_itlb_neighbors(HvCpu *cpu, uint64_t va, int el, const HvL3Ctx *ctx) {
    if (cpu->m->watch_va || cpu->m->watch_pa) return;
    int is_kern = ((va >> 55) & 1) != 0;
    if (!is_kern && cpu->nuser_fills >= HV_USER_FILLS - 4 && cpu->nuser_fills <= HV_USER_FILLS) return;
    uint32_t base_idx = ctx->l3_idx & ~3u;
    uint64_t base_va = va & ~(uint64_t)0xffffull;
    int ap_table = ctx->ap_table, pxn_table = ctx->pxn_table, uxn_table = ctx->uxn_table;
    int wxn = (int)((cpu->sctlr_el1 >> 19) & 1u);
    for (uint32_t k = 0; k < 4; k++) {
        uint32_t idx_k = base_idx + k;
        if (idx_k == ctx->l3_idx) continue;
        uint64_t va_k = base_va + ((uint64_t)k << HV_TLB_PAGE_BITS);
        uint32_t slot_k = (uint32_t)(va_k >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
        HvTlbEntry *ek = hv_tlb_ent(cpu, slot_k, 3);
        if (!hv_tlb_is_none(ek->tag)) continue; /* never evict an existing iTLB entry */
        uint64_t desc = __atomic_load_n(&ctx->l3_host[idx_k], __ATOMIC_RELAXED);
        if ((desc & 0x403ull) != 0x403ull) continue; /* valid 16 KB L3 leaf with AF=1 */
        int ap = (int)((desc >> 6) & 3u);
        int uxn = (int)((desc >> 54) & 1u) | uxn_table;
        int pxn = (int)((desc >> 53) & 1u) | pxn_table;
        int el0_access = (ap & 1) && !(ap_table & 1);
        int read_only = (ap & 2) || (ap_table & 2);
        int x_k = el == 0 ? !uxn : (!pxn && !(el0_access && !read_only));
        if (wxn && !read_only && (el == 0 ? el0_access : 1)) x_k = 0;
        if (!x_k) continue;
        uint64_t pa_k = desc & OA_MASK & ~PAGE_MASK;
        HvRam *rk = ram_of(cpu->m, pa_k);
        if (!rk || pa_k < rk->pa || pa_k + PAGE_MASK + 1 - rk->pa > rk->size) continue;
        if (is_kern) kva_note(va_k);
        if (!is_kern) note_user_fill(cpu, va_k, (uint16_t)hv_tlb_code(slot_k, 3));
        else note_kernel_fill(cpu, (uint16_t)hv_tlb_code(slot_k, 3));
        int64_t addend_k = (int64_t)((uint64_t)(uintptr_t)(rk->host + (pa_k - rk->pa)) - va_k);
        __atomic_store_n(&ek->addend, addend_k, __ATOMIC_RELAXED);
        __atomic_store_n(&ek->tag, hv_exec_key(va_k | (uint64_t)(el != 0), addend_k), __ATOMIC_RELEASE);
    }
}

/* Prefill up to 3 neighbor 16 KB pages in the same 64 KB aligned chunk for block mappings
   (2 MB / 32 MB L2 blocks, 1 GB L1 blocks, MMU-off flat map) into EMPTY iTLB (table 3) slots.
   Zero page-table reads. Runs inside walk_begin_group .. walk_end. */
static void prefill_block_itlb_neighbors(HvCpu *cpu, uint64_t va, int el, const HvWalk *w) {
    if (cpu->m->watch_va || cpu->m->watch_pa || !w->x || w->block_size < (4ull << HV_TLB_PAGE_BITS)) return;
    int is_kern = ((va >> 55) & 1) != 0;
    if (!is_kern && cpu->nuser_fills >= HV_USER_FILLS - 4 && cpu->nuser_fills <= HV_USER_FILLS) return;
    uint64_t base_va = va & ~(uint64_t)0xffffull;
    uint64_t base_pa = w->pa & ~(uint64_t)0xffffull;
    uint32_t self_k = (uint32_t)((va >> HV_TLB_PAGE_BITS) & 3u);
    HvRam *r0 = ram_of(cpu->m, base_pa);
    for (uint32_t k = 0; k < 4; k++) {
        if (k == self_k) continue;
        uint64_t va_k = base_va + ((uint64_t)k << HV_TLB_PAGE_BITS);
        uint32_t slot_k = (uint32_t)(va_k >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
        HvTlbEntry *ek = hv_tlb_ent(cpu, slot_k, 3);
        if (!hv_tlb_is_none(ek->tag)) continue;
        uint64_t pa_k = base_pa + ((uint64_t)k << HV_TLB_PAGE_BITS);
        HvRam *rk = (r0 && pa_k >= r0->pa && pa_k + PAGE_MASK + 1 - r0->pa <= r0->size) ? r0 : ram_of(cpu->m, pa_k);
        if (!rk || pa_k < rk->pa || pa_k + PAGE_MASK + 1 - rk->pa > rk->size) continue;
        if (is_kern) kva_note(va_k);
        if (!is_kern) note_user_fill(cpu, va_k, (uint16_t)hv_tlb_code(slot_k, 3));
        else note_kernel_fill(cpu, (uint16_t)hv_tlb_code(slot_k, 3));
        int64_t addend_k = (int64_t)((uint64_t)(uintptr_t)(rk->host + (pa_k - rk->pa)) - va_k);
        __atomic_store_n(&ek->addend, addend_k, __ATOMIC_RELAXED);
        __atomic_store_n(&ek->tag, hv_exec_key(va_k | (uint64_t)(el != 0), addend_k), __ATOMIC_RELEASE);
    }
}

/* Walks that may fill the TLB are bracketed by the CPU's walk_seq (odd while
   one runs), so another CPU's TLBI can drop entries here itself and know no
   fill from an old page table raced it (hv_tlbi_drop_remote_va).
   Each walk logs the page it may fill first (walk_page), so a TLBI of another page need not count it as a race.
   HV_WALK_ANY: a process switch, which saves and restores many entries and the stashes. */
/* HV_WALK_ANY defined above. */
#define WALK_LOG 8
#define WALK_PAGE_BITS 0x00ffffffffffc000ull  /* by the low 56 bits, as drops compare tagged addresses */
#define WALK_GROUP_BITS 0x00fffffffffe0000ull /* 128 KB aligned 8-page spatial prefill group */

static void walk_begin(HvCpu *cpu, uint64_t va) {
    HvPerCpu *p = cpu->pc_state;
    if (!p) return;
    uint32_t k = p->walk_seq >> 1; /* only this CPU moves it */
    /* The entry is walk k - WALK_LOG's too: a reader that sees it rewritten must also see walk_seq at 2k or past it.
       A release store (walks_elsewhere's acquire fence pairs with it; walk_end's release does not order a later store). */
    __atomic_store_n(&p->walk_page[k & (WALK_LOG - 1)], va == HV_WALK_ANY ? HV_WALK_ANY : va & WALK_PAGE_BITS, __ATOMIC_RELEASE);
    __atomic_add_fetch(&p->walk_seq, 1, __ATOMIC_SEQ_CST); /* after the log entry, as its release */
}

static void walk_begin_group(HvCpu *cpu, uint64_t va) {
    HvPerCpu *p = cpu->pc_state;
    if (!p) return;
    uint32_t k = p->walk_seq >> 1;
    __atomic_store_n(&p->walk_page[k & (WALK_LOG - 1)], (va & WALK_GROUP_BITS) | 1ull, __ATOMIC_RELEASE);
    __atomic_add_fetch(&p->walk_seq, 1, __ATOMIC_SEQ_CST);
}

static void walk_end(HvCpu *cpu) {
    if (cpu->pc_state) __atomic_add_fetch(&cpu->pc_state->walk_seq, 1, __ATOMIC_RELEASE);
}

static HvRam *ram_of_host(HvMachine *m, const uint8_t *host);

uint32_t hv_mmu_access(HvCpu *cpu, uint64_t va, HvAccess acc, int el, uint64_t *pa) {
    /* The TLB entry first, as translated code trusts it: slow paths that are slow for another reason (a page's
       last bytes, the access kind) need no walk (macOS 27: 100-250K a second). */
    if (acc != HV_ACC_EXEC && cpu->m) {
        const HvTlbEntry *e = hv_tlb_ent(cpu, (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), hv_tlb_table(cpu, el));
        uint64_t tag = e->tag;
        int ok = acc == HV_ACC_WRITE ? hv_tlb_is_rw(tag) : hv_tlb_is_r(tag);
        if (ok && hv_tlb_tag_va(tag) == (va & ~(uint64_t)PAGE_MASK)) {
            const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
            HvRam *ram = ram_of_host(cpu->m, host);
            if (ram) {
                *pa = ram->pa + (uint64_t)(host - ram->host);
                return 0;
            }
        }
    }
    HvWalk w;
    walk_begin(cpu, va);
    hv_mmu_walk(cpu, va, acc, el, &w);
    if (!w.fsc) tlb_fill(cpu, va, el, &w);
    walk_end(cpu);
    if (w.fsc) return w.fsc;
    *pa = w.pa;
    return 0;
}

/* HV_WALK_LOG: whether target's walks that ran (or were running) while walk_seq went from s1 to s2 all filled pages
   outside the npages from va, so none can have refilled one of them from the old page tables. By its log of the last
   WALK_LOG walks (a process switch counts as every page). Without the knob, only "no walk at all" passes. */
static int walks_elsewhere(HvCpu *target, uint32_t s1, uint32_t s2, uint64_t va, uint64_t npages) {
    if (s1 == s2 && !(s1 & 1)) return 1;
    if (!hv_knob[HV_K_WALKLOG]) return 0;
    HvPerCpu *p = target->pc_state;
    uint32_t k1 = s1 >> 1, k2 = (s2 + 1) >> 1; /* walks k1 .. k2 - 1 */
    if (k2 - k1 > WALK_LOG) return 0;
    uint64_t lo = va & WALK_PAGE_BITS, span = npages << HV_TLB_PAGE_BITS;
    for (uint32_t k = k1; k != k2; k++) {
        uint64_t pg = __atomic_load_n(&p->walk_page[k & (WALK_LOG - 1)], __ATOMIC_RELAXED);
        if (pg == HV_WALK_ANY) return 0;
        if (pg & 1u) {
            uint64_t g_lo = pg & ~1ull;
            if (((g_lo - lo) & 0x00ffffffffffffffull) < span ||
                ((lo - g_lo) & 0x00ffffffffffffffull) < (8ull << HV_TLB_PAGE_BITS))
                return 0;
        } else if (((pg - lo) & 0x00ffffffffffffffull) < span) {
            return 0;
        }
    }
    /* and no later walk wrote over an entry while it was read: walk k1 + WALK_LOG writes k1's entry once walk_seq is
       2 (k1 + WALK_LOG), before it goes odd */
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint32_t s3 = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
    if ((s3 >> 1) - k1 >= WALK_LOG) return 0;
    if (target->m->stats_interval) target->m->stats.race_other_page++;
    return 1;
}

static int ijc_fills_elsewhere(HvCpu *target, uint32_t c1, uint32_t c2, uint64_t va, uint64_t npages) {
    if (c1 == c2 && !(c1 & 1)) return 1;
    if (!hv_knob[HV_K_WALKLOG]) return 0;
    HvPerCpu *p = target->pc_state;
    uint32_t k1 = c1 >> 1, k2 = (c2 + 1) >> 1; /* fills k1 .. k2 - 1 */
    if (k2 - k1 > WALK_LOG) return 0;
    uint64_t lo = va & WALK_PAGE_BITS, span = npages << HV_TLB_PAGE_BITS;
    const uint64_t page_sz = 1ull << HV_TLB_PAGE_BITS;
    for (uint32_t k = k1; k != k2; k++) {
        uint64_t pg = __atomic_load_n(&p->ijc_va[k & (WALK_LOG - 1)], __ATOMIC_RELAXED) & WALK_PAGE_BITS;
        if (((pg - lo) & 0x00ffffffffffffffull) < span ||
            (((pg + page_sz) - lo) & 0x00ffffffffffffffull) < span)
            return 0;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint32_t c3 = __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST);
    if ((c3 >> 1) - k1 >= WALK_LOG) return 0;
    return 1;
}

static int tlbi_drop_remote_va_leaf_impl(HvCpu *target, uint64_t va, int asid, int leaf, int drop_win) {
    HvPerCpu *p = target->pc_state;
    int kernel = (va >> 55) & 1;
    uint32_t s1 = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
    /* mid-walk: it may be about to fill from the old table, unless the walk is of another page (and not a switch's) */
    if ((s1 & 1) && !walks_elsewhere(target, s1, s1, va, 1)) { if (target->m->stats_interval) target->m->stats.race_kind[0]++; return 0; }
    uint32_t c1 = __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST);
    if ((c1 & 1) && !ijc_fills_elsewhere(target, c1, c1, va, 1)) { if (target->m->stats_interval) target->m->stats.race_kind[1]++; return 0; } /* caching a block it may have looked up through the old mapping */
    if (!kernel) stash_drop_va(p, va, asid);
    if (!leaf) wc_bump_remote(target, kernel);
    uint32_t idx = (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    int fetched = 0; /* the target may be running code from the page: it must leave and look again */
    for (int t = 0; t < 4; t++) { /* skip tables that cannot hold this half (table 2 = PAN kernel; table 0 = EL0 user) */
        if ((!kernel && t == 2) || (kernel && t == 0)) continue;
        HvTlbEntry *e = hv_tlb_ent(target, idx, t);
        uint64_t none = empty_tag(target, e);
        if (t == 3) {
            uint64_t x = __atomic_load_n(&e->tag, __ATOMIC_ACQUIRE);
            if (!hv_tlb_is_none(x) && ((hv_exec_key(x, e->addend) ^ va) & 0x00ffffffffffc000ull) == 0) fetched = 1;
        }
        __atomic_store_n(&e->tag, none, __ATOMIC_RELAXED);
    }
    sp_tlb_clear_va(target, va, kernel);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    /* The window's mapping of the page goes after the TLB slots: its fault handler maps a page only while the slot
       is valid, under the window lock, so a map that read the slot before this is undone here, and one after sees
       it gone. The initiator already dropped matching pool windows; here we drop target's attached window to close
       any race before target's slots were cleared. */
    if (!kernel && drop_win) hv_window_drop_range_cpu(target, va, 1, asid);
    else if (kernel && drop_win) hv_kwindow_drop_range(target, va, 1);
    /* Its cached branch targets in the page too: a cache fill checks the TLB
       entry first (hv_ijc_fill_checked), so one after this sees it gone, and one
       during it changed ijc_seq. */
    if (!ijc_drop_va(target, va, asid, 1)) return -1; /* only target can do it: no use trying again */
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    int ok = walks_elsewhere(target, s1, __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST), va, 1) && /* no fill of it in between */
             ijc_fills_elsewhere(target, c1, __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST), va, 1);
    if (!ok) {
        if (target->m->stats_interval) target->m->stats.race_kind[2]++;
    } else if (fetched) {
        hv_cpu_kick(target);
    }
    return ok;
}

int hv_tlbi_drop_remote_va_leaf(HvCpu *target, uint64_t va, int asid, int leaf) {
    return tlbi_drop_remote_va_leaf_impl(target, va, asid, leaf, 1);
}

int hv_tlbi_drop_remote_va(HvCpu *target, uint64_t va, int asid) {
    return hv_tlbi_drop_remote_va_leaf(target, va, asid, 0);
}

/* Lock-free remote TLBI ASIDE1IS when target is running a different ASID:
   drops target's stashed TLB entries for `asid`, clears `asid_cid[asid]` so
   returning to `asid` allocates a fresh IJC salt, and bumps target's WalkCache
   generation — all bracketed by walk_seq + ijc_seq.
   Returns 1 if done with zero kick/sync, 0 if raced (retry), -1 if target is
   running `asid` (or TCR.A1 == 1) and must handle the TLBI itself. */
int hv_tlbi_drop_remote_asid(HvCpu *target, uint16_t asid) {
    HvPerCpu *p = target->pc_state;
    if (!p) return -1;
    uint32_t s1 = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
    if (s1 & 1) {
        if (target->m && target->m->stats_interval) target->m->stats.race_kind[0]++;
        return 0;
    }
    uint32_t c1 = __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST);
    if (c1 & 1) {
        if (target->m && target->m->stats_interval) target->m->stats.race_kind[1]++;
        return 0;
    }
    uint64_t tcr = __atomic_load_n(&target->tcr_el1, __ATOMIC_ACQUIRE);
    if ((tcr >> 22) & 1) return -1; /* TCR.A1 == 1: no user ASIDs */
    uint64_t ttbr0 = __atomic_load_n(&target->ttbr0_el1, __ATOMIC_ACQUIRE);
    if ((uint16_t)(ttbr0 >> 48) == asid) return -1;
    if (hv_knob[HV_K_SHAREDKEEP]) {
        uint64_t st = __atomic_load_n(&p->shared_ttbr0, __ATOMIC_ACQUIRE);
        if (st && (uint16_t)(st >> 48) == asid) {
            /* Target is not running `asid` (e.g. on dummy TTBR0); clear shared_ttbr0 inside
               the walk_seq bracket so the next tlb_switch_user_impl drops held shared entries. */
            __atomic_compare_exchange_n(&p->shared_ttbr0, &st, 0, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
        }
        uint64_t sk = __atomic_load_n(&p->shared_kept_ttbr0, __ATOMIC_ACQUIRE);
        if (sk && (uint16_t)(sk >> 48) == asid)
            __atomic_compare_exchange_n(&p->shared_kept_ttbr0, &sk, 0, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
    }
    stash_drop(p, (int)asid);
    __atomic_store_n(&target->asid_cid[asid], 0, __ATOMIC_RELEASE);
    __atomic_store_n(&target->asid_ret_cid[asid], 0, __ATOMIC_RELEASE);
    wc_bump_remote(target, 0);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    uint32_t s2 = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
    uint32_t c2 = __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST);
    uint64_t tcr2 = __atomic_load_n(&target->tcr_el1, __ATOMIC_ACQUIRE);
    uint64_t ttbr0_2 = __atomic_load_n(&target->ttbr0_el1, __ATOMIC_ACQUIRE);
    if (s2 != s1 || c2 != c1 || ((tcr2 >> 22) & 1) || (uint16_t)(ttbr0_2 >> 48) == asid) {
        if (target->m && target->m->stats_interval) target->m->stats.race_kind[2]++;
        return 0;
    }
    return 1;
}

/* hv_tlbi_drop_remote_va for npages pages from va at once (big range TLBIs, HV_RANGE_DROP): one pass over the
   stashes instead of one per page, then each page's TLB slots and cached branch targets, all inside one
   walk_seq/ijc_seq window. Same answers: 1 done, 0 raced (try again), -1 only the target can do it. */
static int tlbi_drop_remote_range_leaf_impl(HvCpu *target, uint64_t va, uint64_t npages, int asid, int leaf, int drop_win) {
    HvPerCpu *p = target->pc_state;
    int kernel = (va >> 55) & 1;
    uint32_t s1 = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
    if ((s1 & 1) && !walks_elsewhere(target, s1, s1, va, npages)) { if (target->m->stats_interval) target->m->stats.race_kind[0]++; return 0; }
    uint32_t c1 = __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST);
    if ((c1 & 1) && !ijc_fills_elsewhere(target, c1, c1, va, npages)) { if (target->m->stats_interval) target->m->stats.race_kind[1]++; return 0; }
    if (!kernel) stash_drop_range(p, va, npages, asid);
    if (!leaf) wc_bump_remote(target, kernel);
    int fetched = 0;
    for (uint64_t i = 0; i < npages && i < HV_TLB_SIZE; i++) { /* past HV_TLB_SIZE pages the slots come round again */
        uint32_t idx = (uint32_t)((va >> HV_TLB_PAGE_BITS) + i) & (HV_TLB_SIZE - 1);
        for (int t = 0; t < 4; t++) {
            if ((!kernel && t == 2) || (kernel && t == 0)) continue;
            HvTlbEntry *e = hv_tlb_ent(target, idx, t);
            uint64_t none = empty_tag(target, e);
            /* the slot whatever its tag, as for one page; fetched if it holds code from the range */
            if (t == 3) {
                uint64_t x = __atomic_load_n(&e->tag, __ATOMIC_ACQUIRE);
                if (!hv_tlb_is_none(x)) {
                    uint64_t off = ((hv_exec_key(x, e->addend) & 0x00ffffffffffc000ull) - (va & 0x00ffffffffffc000ull)) & 0x00ffffffffffffffull;
                    if (off < (npages << HV_TLB_PAGE_BITS)) fetched = 1;
                }
            }
            __atomic_store_n(&e->tag, none, __ATOMIC_RELAXED);
        }
    }
    sp_tlb_clear_range(target, va, npages << HV_TLB_PAGE_BITS, kernel);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (!kernel && drop_win) hv_window_drop_range_cpu(target, va, npages << HV_TLB_PAGE_BITS, asid); /* after the slots, as for one page */
    else if (kernel && drop_win) hv_kwindow_drop_range(target, va, npages << HV_TLB_PAGE_BITS);
    if (!kernel && asid >= 0 && npages >= 64 && p->cid_chunks) {
        HvMachine *m = target->m;
        int cur = current_asid(target);
        uint32_t cid = cur < 0 ? (uint32_t)(__atomic_load_n(&target->ijc_salt[0], __ATOMIC_ACQUIRE) >> 48)
                               : (uint32_t)__atomic_load_n(&target->asid_cid[asid], __ATOMIC_ACQUIRE);
        uint16_t scid = __atomic_load_n(&p->shared_ijc_cid, __ATOMIC_ACQUIRE);
        uint64_t va_m = va & 0x00ffffffffffffffull;
        uint64_t len = npages << HV_TLB_PAGE_BITS;
        uint64_t first = va_m >> HV_TLB_PAGE_BITS, last = (va_m + len - 1) >> HV_TLB_PAGE_BITS;
        uint64_t c0 = va_m >> 25, c1 = (va_m + len - 1) >> 25;
        int wide = c1 - c0 >= 255;
        /* Check coarse 32 MB uexec_32m_bloom first, then 256K-bit uexec_bloom, so data-only ranges skip ret_salt. */
        int has_uexec = !m || npages >= 262144;
        if (!has_uexec) {
            for (uint64_t c = c0; c <= c1 && !has_uexec; c++) {
                uint32_t cb = hv_uexec_chunk_bit(c << 25);
                if (!((__atomic_load_n(&m->uexec_32m_bloom[cb >> 6], __ATOMIC_RELAXED) >> (cb & 63u)) & 1u))
                    continue;
                uint64_t a = (c << 11) > first ? (c << 11) : first;
                uint64_t b = (((c + 1) << 11) - 1) < last ? (((c + 1) << 11) - 1) : last;
                for (uint64_t pg = a; pg <= b; pg++) {
                    uint32_t pb = hv_uexec_page_bit(pg << HV_TLB_PAGE_BITS);
                    if ((__atomic_load_n(&m->uexec_bloom[pb >> 6], __ATOMIC_RELAXED) >> (pb & 63u)) & 1u) {
                        has_uexec = 1;
                        break;
                    }
                }
            }
        }
        if (has_uexec) {
            __atomic_store_n(&target->asid_ret_cid[asid], 0, __ATOMIC_RELEASE);
            if (asid == cur || cur < 0) {
                if (!ret_new_remote(target, 0)) return -1;
            }
        }
        if (wide) {
            for (uint64_t i = 0; i < npages; i++)
                if (!ijc_drop_va(target, va_m + (i << HV_TLB_PAGE_BITS), asid, 1)) return -1;
        } else {
            for (uint64_t c = c0; c <= c1; c++) {
                int has_priv = cid && ((__atomic_load_n(&p->cid_chunks[cid][(c & 255) >> 6], __ATOMIC_ACQUIRE) >> (c & 63)) & 1u);
                int has_sh = scid && ((__atomic_load_n(&p->cid_chunks[scid][(c & 255) >> 6], __ATOMIC_ACQUIRE) >> (c & 63)) & 1u);
                if (!has_priv && !has_sh) continue;
                uint64_t a = (c << 11) > first ? (c << 11) : first;
                uint64_t b = (((c + 1) << 11) - 1) < last ? (((c + 1) << 11) - 1) : last;
                for (uint64_t pg = a; pg <= b; pg++)
                    if (!ijc_drop_va(target, pg << HV_TLB_PAGE_BITS, asid, 1)) return -1;
            }
        }
    } else {
        for (uint64_t i = 0; i < npages; i++)
            if (!ijc_drop_va(target, va + (i << HV_TLB_PAGE_BITS), asid, 1)) return -1;
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    int ok = walks_elsewhere(target, s1, __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST), va, npages) &&
             ijc_fills_elsewhere(target, c1, __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST), va, npages);
    if (!ok) {
        if (target->m->stats_interval) target->m->stats.race_kind[2]++;
    } else if (fetched) {
        hv_cpu_kick(target);
    }
    return ok;
}

int hv_tlbi_drop_remote_range_leaf(HvCpu *target, uint64_t va, uint64_t npages, int asid, int leaf) {
    return tlbi_drop_remote_range_leaf_impl(target, va, npages, asid, leaf, 1);
}

int hv_tlbi_drop_remote_range(HvCpu *target, uint64_t va, uint64_t npages, int asid) {
    return hv_tlbi_drop_remote_range_leaf(target, va, npages, asid, 0);
}

uint64_t hv_itlb_lookup_only(HvCpu *cpu, uint64_t va, int el) {
    uint64_t ekey_va = (va & ~PAGE_MASK) | (uint64_t)(el != 0);
    HvTlbEntry *te = hv_tlb_ent(cpu, (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 3);
    if (te->tag == hv_exec_key(ekey_va, te->addend)) return (uint64_t)te->addend;
    return 0;
}

/* Lookup iTLB or WalkCache-backed page walk WITHOUT polluting the iTLB (for cold cross-page edges and PA-template clones). */
uint64_t hv_itlb_lookup_or_walk(HvCpu *cpu, uint64_t va, int el) {
    uint64_t ekey_va = (va & ~PAGE_MASK) | (uint64_t)(el != 0);
    HvTlbEntry *te = hv_tlb_ent(cpu, (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 3);
    if (te->tag == hv_exec_key(ekey_va, te->addend)) return (uint64_t)te->addend;
    HvWalk w;
    mmu_walk(cpu, va, HV_ACC_EXEC, el, &w, hv_knob[HV_K_WALKCACHE]);
    if (w.fsc || w.block_size < (1ull << HV_TLB_PAGE_BITS)) return 0;
    uint64_t page_pa = w.pa & ~PAGE_MASK;
    HvRam *ram = ram_of(cpu->m, page_pa);
    if (!ram || page_pa < ram->pa || page_pa + PAGE_MASK + 1 - ram->pa > ram->size) return 0;
    return (uint64_t)(uintptr_t)(ram->host + (page_pa - ram->pa)) - (va & ~PAGE_MASK);
}

uint64_t hv_itlb_lookup_or_fill(HvCpu *cpu, uint64_t va, int el) {
    uint64_t ekey_va = (va & ~PAGE_MASK) | (uint64_t)(el != 0);
    HvTlbEntry *te = hv_tlb_ent(cpu, (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 3);
    if (te->tag == hv_exec_key(ekey_va, te->addend)) return (uint64_t)te->addend;
    HvWalk w;
    HvL3Ctx l3ctx;
    walk_begin_group(cpu, va);
    mmu_walk_ctx(cpu, va, HV_ACC_EXEC, el, &w, hv_knob[HV_K_WALKCACHE], &l3ctx);
    if (!w.fsc && w.block_size >= (1ull << HV_TLB_PAGE_BITS)) {
        itlb_fill(cpu, va, el, &w);
        if (l3ctx.l3_host) prefill_l3_itlb_neighbors(cpu, va, el, &l3ctx);
        else if (w.block_size >= (4ull << HV_TLB_PAGE_BITS)) prefill_block_itlb_neighbors(cpu, va, el, &w);
    }
    walk_end(cpu);
    if (w.fsc || w.block_size < (1ull << HV_TLB_PAGE_BITS)) return 0;
    if (te->tag == hv_exec_key(ekey_va, te->addend)) return (uint64_t)te->addend;
    uint64_t page_pa = w.pa & ~PAGE_MASK;
    HvRam *ram = ram_of(cpu->m, page_pa);
    if (!ram || page_pa < ram->pa || page_pa + PAGE_MASK + 1 - ram->pa > ram->size) return 0;
    return (uint64_t)(uintptr_t)(ram->host + (page_pa - ram->pa)) - (va & ~PAGE_MASK);
}

const uint32_t *hv_mmu_fetch(HvCpu *cpu, uint64_t va, uint64_t *pa, uint32_t *avail) {
    if (va & 3) {
        hv_raise_sync(cpu, HV_EC_PC_ALIGN, 0, va, va);
        return NULL;
    }
    HvTlbEntry *t = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 3);
    if (t->tag == hv_exec_key((va & ~PAGE_MASK) | (uint64_t)(cpu->el != 0), t->addend)) {
        uint8_t *host = (uint8_t *)(uintptr_t)(va + t->addend);
        HvRam *r = ram_of_host(cpu->m, host);
        if (r) {
            *pa = r->pa + (uint64_t)(host - r->host);
            *avail = (uint32_t)(((1ull << HV_TLB_PAGE_BITS) - (va & PAGE_MASK)) / 4);
            return (const uint32_t *)host;
        }
    }
    HvWalk w;
    HvL3Ctx l3ctx;
    cpu->m->stats.fetch_walks++;
    walk_begin_group(cpu, va);
    mmu_walk_ctx(cpu, va, HV_ACC_EXEC, cpu->el, &w, hv_knob[HV_K_WALKCACHE], &l3ctx);
    if (!w.fsc) {
        itlb_fill(cpu, va, cpu->el, &w);
        if (l3ctx.l3_host) prefill_l3_itlb_neighbors(cpu, va, cpu->el, &l3ctx);
        else if (w.block_size >= (4ull << HV_TLB_PAGE_BITS)) prefill_block_itlb_neighbors(cpu, va, cpu->el, &w);
    }
    walk_end(cpu);
    if (w.fsc) {
        hv_raise_abort(cpu, 1, va, w.fsc, 0, w.s1ptw, va);
        return NULL;
    }
    uint64_t chunk = w.block_size < (1ull << HV_TLB_PAGE_BITS) ? w.block_size : 1ull << HV_TLB_PAGE_BITS;
    uint64_t left = chunk - (va & (chunk - 1));
    const uint32_t *p = hv_phys_ptr(cpu->m, w.pa, 4);
    if (!p) {
        hv_raise_abort(cpu, 1, va, HV_FSC_EXTERNAL, 0, 0, va);
        return NULL;
    }
    HvRam *ram = hv_ram_lookup(cpu->m, w.pa);
    uint64_t ram_left = ram->size - (w.pa - ram->pa);
    if (left > ram_left) left = ram_left;
    *pa = w.pa;
    *avail = (uint32_t)(left / 4);
    return p;
}

/* A TLB miss in translated code, before the full helper: walk and fill, and
   say whether the fast path will now succeed (0) or the helper must do the
   access (a fault, device memory, a write to a code page, an unusual spot in
   the page). Called by hv_helper_thunk with the guest's SIMD registers live,
   so nothing here may use them (see read_desc). flags: bit 0 write, bits 2..1
   the TLB table (0 EL0 or unprivileged, 1 EL1, 2 EL1 with PAN), bits 8..3 bytes - 1. */
/* Prefill up to 7 neighbor 16 KB pages in the same 128 KB aligned L3 cache-line group (already in L1d)
   into EMPTY TLB slots only, so sequential scans take 1/8 as many light refills without evicting
   any live working-set entry. Runs inside walk_begin_group .. walk_end. */
static void prefill_l3_neighbors(HvCpu *cpu, uint64_t va, int el, const HvL3Ctx *ctx) {
    if (cpu->m->watch_va || cpu->m->watch_pa) return;
    int is_kern = ((va >> 55) & 1) != 0;
    if (!is_kern && cpu->nuser_fills >= HV_USER_FILLS - 8 && cpu->nuser_fills <= HV_USER_FILLS) return;
    int table = hv_tlb_table(cpu, el);
    int pan_on = el != 0 && (cpu->pstate_extra & HV_PSTATE_PAN) != 0;
    uint32_t base_idx = ctx->l3_idx & ~7u;
    uint64_t base_va = va & ~(uint64_t)0x1ffffull;
    int ap_table = ctx->ap_table;
    for (uint32_t k = 0; k < 8; k++) {
        uint32_t idx_k = base_idx + k;
        if (idx_k == ctx->l3_idx) continue;
        uint64_t va_k = base_va + ((uint64_t)k << HV_TLB_PAGE_BITS);
        uint32_t slot_k = (uint32_t)(va_k >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
        HvTlbEntry *ek = hv_tlb_ent(cpu, slot_k, table);
        if (!hv_tlb_is_none(ek->tag)) continue; /* never evict an existing entry */
        uint64_t desc = __atomic_load_n(&ctx->l3_host[idx_k], __ATOMIC_RELAXED);
        if ((desc & 0x403ull) != 0x403ull) continue; /* must be valid 16 KB L3 leaf with AF=1 */
        int ap = (int)((desc >> 6) & 3u);
        int el0_access = (ap & 1) && !(ap_table & 1);
        int read_only = (ap & 2) || (ap_table & 2);
        int r_k, w_k;
        if (el == 0) {
            r_k = el0_access;
            w_k = el0_access && !read_only;
        } else {
            int pan = pan_on && el0_access;
            r_k = !pan;
            w_k = !pan && !read_only;
        }
        if (!r_k) continue;
        uint64_t pa_k = desc & OA_MASK & ~PAGE_MASK;
        HvRam *rk = ram_of(cpu->m, pa_k);
        if (!rk || pa_k < rk->pa || pa_k + PAGE_MASK + 1 - rk->pa > rk->size) continue;
        uint64_t pg_k = (pa_k - rk->pa) >> HV_TLB_PAGE_BITS;
        int rw_k = w_k && !rk->readonly && !__atomic_load_n(&rk->code_pages[pg_k], __ATOMIC_RELAXED);
        if (!is_kern) {
            note_user_fill(cpu, va_k, (uint16_t)hv_tlb_code(slot_k, table));
        } else {
            note_kernel_fill(cpu, (uint16_t)hv_tlb_code(slot_k, table));
        }
        if (rw_k) write_bloom_set(cpu->pc_state, pg_k), wr_slot_note(rk, pg_k, slot_k);
        int64_t addend = (int64_t)((uint64_t)(uintptr_t)(rk->host + (pa_k - rk->pa)) - va_k);
        uint64_t tag = rw_k ? va_k - HV_TLB_ADJ : va_k - (HV_TLB_ADJ + 1);
        __atomic_store_n(&ek->addend, addend, __ATOMIC_RELAXED);
        __atomic_store_n(&ek->tag, tag, __ATOMIC_RELEASE);
    }
}

/* Prefill up to 3 neighbor 16 KB pages in the same 64 KB aligned chunk for block mappings
   (2 MB / 32 MB L2 kernel physmap blocks, 1 GB L1 blocks, MMU-off flat map) into EMPTY TLB
   slots only. Zero guest page-table reads. Runs inside walk_begin_group .. walk_end. */
static void prefill_block_neighbors(HvCpu *cpu, uint64_t va, int el, const HvWalk *w) {
    if (cpu->m->watch_va || cpu->m->watch_pa || !w->r || w->block_size < (4ull << HV_TLB_PAGE_BITS)) return;
    int is_kern = ((va >> 55) & 1) != 0;
    if (!is_kern && cpu->nuser_fills >= HV_USER_FILLS - 4 && cpu->nuser_fills <= HV_USER_FILLS) return;
    int table = hv_tlb_table(cpu, el);
    uint64_t base_va = va & ~(uint64_t)0xffffull;
    uint64_t base_pa = w->pa & ~(uint64_t)0xffffull;
    uint32_t self_k = (uint32_t)((va >> HV_TLB_PAGE_BITS) & 3u);
    HvRam *r0 = ram_of(cpu->m, base_pa);
    for (uint32_t k = 0; k < 4; k++) {
        if (k == self_k) continue;
        uint64_t va_k = base_va + ((uint64_t)k << HV_TLB_PAGE_BITS);
        uint32_t slot_k = (uint32_t)(va_k >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
        HvTlbEntry *ek = hv_tlb_ent(cpu, slot_k, table);
        if (!hv_tlb_is_none(ek->tag)) continue;
        uint64_t pa_k = base_pa + ((uint64_t)k << HV_TLB_PAGE_BITS);
        HvRam *rk = (r0 && pa_k >= r0->pa && pa_k + PAGE_MASK + 1 - r0->pa <= r0->size) ? r0 : ram_of(cpu->m, pa_k);
        if (!rk || pa_k < rk->pa || pa_k + PAGE_MASK + 1 - rk->pa > rk->size) continue;
        uint64_t pg_k = (pa_k - rk->pa) >> HV_TLB_PAGE_BITS;
        int rw_k = w->w && !rk->readonly && !__atomic_load_n(&rk->code_pages[pg_k], __ATOMIC_RELAXED);
        if (!is_kern) {
            note_user_fill(cpu, va_k, (uint16_t)hv_tlb_code(slot_k, table));
        } else {
            note_kernel_fill(cpu, (uint16_t)hv_tlb_code(slot_k, table));
        }
        if (rw_k) write_bloom_set(cpu->pc_state, pg_k), wr_slot_note(rk, pg_k, slot_k);
        int64_t addend = (int64_t)((uint64_t)(uintptr_t)(rk->host + (pa_k - rk->pa)) - va_k);
        uint64_t tag = rw_k ? va_k - HV_TLB_ADJ : va_k - (HV_TLB_ADJ + 1);
        __atomic_store_n(&ek->addend, addend, __ATOMIC_RELAXED);
        __atomic_store_n(&ek->tag, tag, __ATOMIC_RELEASE);
    }
}

HV_PRESERVE_MOST int hv_tlb_refill(HvCpu *cpu, uint64_t va, uint32_t flags) {
    int write = flags & 1, table = (flags >> 1) & 3;
    int sp_tlb = (flags & (1u << 11)) != 0;
    uint32_t bytes = ((flags >> 3) & 63) + 1;
    int el = table ? 1 : 0;
    uint64_t off = va & PAGE_MASK;
    if ((flags & (1u << 10)) && (va & (bytes - 1))) return 1; /* aligned access (ordered/RMW): misaligned goes to helper */
    int fast_ok = !(flags & (1u << 10)) && table < 3 && cpu->m && !cpu->m->watch_va && !cpu->m->watch_pa && !hv_knob[HV_K_PREDSTAT];
    if (off + bytes > PAGE_MASK + 1) return fast_ok ? 2 : 1; /* crosses into the next page */
    /* In the page, but where the fast check cannot pass (it allows HV_TLB_ADJ bytes of every access, so a small one in a
       page's last HV_TLB_ADJ bytes misses): a refill would come straight back here. Aligned accesses subtract HV_TLB_ADJ
       back off in their fast check, so any aligned offset inside the page passes. */
    if (!(flags & (1u << 10)) && bytes <= HV_TLB_ADJ + 1 && off + HV_TLB_ADJ > PAGE_MASK) return fast_ok ? 2 : 1;
    if (sp_tlb && table < 3 && cpu->m && !cpu->m->watch_va && !cpu->m->watch_pa) {
        /* Fast promotion from the main TLB into sp_tlb[table] inside walk_begin..walk_end (0 page walks).
           Checks code_pages[pg] inside the walk_seq critical section for Dekker ordering against hv_tlb_protect_code_page. */
        uint64_t page_va = va & ~(uint64_t)PAGE_MASK;
        walk_begin(cpu, va);
        HvTlbEntry *ec = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
        uint64_t tc = __atomic_load_n(&ec->tag, __ATOMIC_ACQUIRE);
        if (hv_tlb_is_rw(tc) && hv_tlb_tag_va(tc) == page_va) {
            int64_t addend = __atomic_load_n(&ec->addend, __ATOMIC_RELAXED);
            const uint8_t *hc = (const uint8_t *)(uintptr_t)(page_va + (uint64_t)addend);
            HvRam *rc = ram_of_host(cpu->m, hc);
            if (rc && !rc->readonly &&
                !__atomic_load_n(&rc->code_pages[(uint64_t)(hc - rc->host) >> HV_TLB_PAGE_BITS], __ATOMIC_RELAXED)) {
                sp_tlb_set(cpu, table, tc, addend);
                walk_end(cpu);
                if (!(flags & (1u << 10))) {
                    uint64_t extra = bytes > HV_TLB_ADJ + 1 ? bytes - 1 - HV_TLB_ADJ : 0;
                    if (((va - tc + extra) >> HV_TLB_PAGE_BITS) != 0) return fast_ok ? 2 : 1;
                }
                return 0;
            }
        }
        walk_end(cpu);
    }
    if (write && !(flags & (1u << 10)) && table < 3) {
        /* If the TLB already holds this page as RO because code_pages[pg] is set, skip the
           redundant page-table walk + tlb_fill + prefill; send to zero-NEON hv_fast_slow_mem. */
        HvTlbEntry *ec = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
        uint64_t tc = __atomic_load_n(&ec->tag, __ATOMIC_ACQUIRE);
        if (!hv_tlb_is_none(tc) && !(tc & 1) && hv_tlb_tag_va(tc) == (va & ~(uint64_t)PAGE_MASK)) {
            const uint8_t *hc = (const uint8_t *)(uintptr_t)(va + (uint64_t)ec->addend);
            HvRam *rc = ram_of_host(cpu->m, hc);
            if (rc && __atomic_load_n(&rc->code_pages[(uint64_t)(hc - rc->host) >> HV_TLB_PAGE_BITS], __ATOMIC_RELAXED))
                return fast_ok ? 2 : 1;
        }
    }
    HvWalk w;
    HvL3Ctx l3ctx;
    walk_begin_group(cpu, va);
    mmu_walk_ctx(cpu, va, write ? HV_ACC_WRITE : HV_ACC_READ, el, &w, hv_knob[HV_K_WALKCACHE], &l3ctx);
    if (!w.fsc) {
        tlb_fill(cpu, va, el, &w);
        if (l3ctx.l3_host) prefill_l3_neighbors(cpu, va, el, &l3ctx);
        else if (w.block_size >= (4ull << HV_TLB_PAGE_BITS)) prefill_block_neighbors(cpu, va, el, &w);
        if (sp_tlb && table < 3) {
            HvTlbEntry *es = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
            uint64_t ts = __atomic_load_n(&es->tag, __ATOMIC_RELAXED);
            if (hv_tlb_is_rw(ts) && hv_tlb_tag_va(ts) == (va & ~(uint64_t)PAGE_MASK))
                sp_tlb_set(cpu, table, ts, es->addend);
        }
    }
    walk_end(cpu);
    if (w.fsc) {
        if (table < 3 && cpu->m && !cpu->m->watch_va && !cpu->m->watch_pa && !hv_knob[HV_K_PREDSTAT])
            return 0x100 | (int)(w.fsc & 0x3fu) | (w.s1ptw ? 0x40 : 0);
        return 1;
    }
    if (!el && !w.x && va >= (1ull << 36)) {
        int w2s = hv_window_win2_shift();
        if (w2s) {
            uint64_t b = va >> w2s;
            if (b != cpu->win2_tag && b != cpu->win2b_tag) hv_window_note_hi_refill(cpu, va);
        }
    }
    if (!el && va - 0x180000000ull < (8ull << 30) && hv_window_has_swin(hv_window_enabled()))
        hv_swin_note_refill(cpu, va, w.w);
    if (el == 1 && ((va >> 55) & 1) && !w.el0_acc && cpu->kwin_tag == ~0ull && hv_kwindow_shift())
        hv_kwindow_note_refill(cpu, va);
    HvTlbEntry *e = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
    uint64_t tag = e->tag;
    if (cpu->m->stats_interval) {
        cpu->m->stats.refills++;
        if (!el) {
            cpu->m->stats.refill_el0_va[va - 0x180000000ull < (8ull << 30) ? 0 : va < (1ull << 36) ? 1 : va < (1ull << 39) ? 2 : 3]++;
            if (va < (1ull << 39)) cpu->m->stats.refill_el0_va32[(va >> 35) & 15u]++;
        }
        cpu->m->stats.refill_map[el][w.block_size <= (1ull << HV_TLB_PAGE_BITS) ? 0 : w.block_size <= (32ull << 20) ? 1 : 2]++;
    }
    if (hv_tlb_is_none(tag) || hv_tlb_tag_va(tag) != (va & ~(uint64_t)PAGE_MASK)) return 1;
    if ((write || sp_tlb) && !(tag & 1)) return fast_ok ? 2 : 1;
    if (!(flags & (1u << 10))) {
        /* Exact match for the fast check: RO tags are page_va - 16 (1 byte stricter than RW's page_va - 15). */
        uint64_t extra = bytes > HV_TLB_ADJ + 1 ? bytes - 1 - HV_TLB_ADJ : 0;
        if (((va - tag + extra) >> HV_TLB_PAGE_BITS) != 0) return fast_ok ? 2 : 1;
    }
    return 0;
}

static inline uint64_t fast_code_sub_mask(uint64_t off, uint64_t len) {
    uint32_t lo = (uint32_t)((off & PAGE_MASK) >> 8);
    uint32_t hi = (uint32_t)(((off + len - 1) & PAGE_MASK) >> 8);
    uint64_t mask = ~0ull << lo;
    if (hi < 63) mask &= (1ull << (hi + 1)) - 1;
    return mask;
}

static int fast_resolve_page(HvCpu *cpu, uint64_t pva, uint32_t len, int write, int el, int table,
                             uint8_t **host_out, HvRam **ram_out, uint64_t *pg_out) {
    uint64_t page_va = pva & ~PAGE_MASK;
    HvTlbEntry *e = hv_tlb_ent(cpu, (pva >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
    uint64_t tag = __atomic_load_n(&e->tag, __ATOMIC_ACQUIRE);
    if (!hv_tlb_is_none(tag) && hv_tlb_tag_va(tag) == page_va) {
        if (!write || (tag & 1)) {
            *host_out = (uint8_t *)(uintptr_t)(pva + (uint64_t)e->addend);
            *ram_out = NULL;
            *pg_out = 0;
            return 0;
        }
        /* Already in TLB as RO: verify guest write permission with a single walk (no tlb_fill). */
        HvWalk w;
        mmu_walk(cpu, pva, HV_ACC_WRITE, el, &w, hv_knob[HV_K_WALKCACHE]);
        if (w.fsc || w.block_size < (1ull << HV_TLB_PAGE_BITS)) return 1;
        HvRam *r = ram_of(cpu->m, w.pa);
        if (!r || r->readonly || w.pa < r->pa || (w.pa - r->pa) + len > r->size) return 1;
        *host_out = r->host + (w.pa - r->pa);
        *ram_out = r;
        *pg_out = (w.pa - r->pa) >> HV_TLB_PAGE_BITS;
        return 0;
    }
    HvWalk w;
    HvL3Ctx l3ctx;
    walk_begin_group(cpu, pva);
    mmu_walk_ctx(cpu, pva, write ? HV_ACC_WRITE : HV_ACC_READ, el, &w, hv_knob[HV_K_WALKCACHE], &l3ctx);
    if (!w.fsc) {
        tlb_fill(cpu, pva, el, &w);
        if (l3ctx.l3_host) prefill_l3_neighbors(cpu, pva, el, &l3ctx);
    }
    walk_end(cpu);
    if (w.fsc || w.block_size < (1ull << HV_TLB_PAGE_BITS)) return 1;
    HvRam *r = ram_of(cpu->m, w.pa);
    if (!r || (write && r->readonly) || w.pa < r->pa || (w.pa - r->pa) + len > r->size) return 1;
    *host_out = r->host + (w.pa - r->pa);
    *ram_out = write ? r : NULL;
    *pg_out = (w.pa - r->pa) >> HV_TLB_PAGE_BITS;
    return 0;
}

/* Check whether writing `len` bytes from `src` to `dst` on a potentially code-protected page can proceed
   without SMC invalidation. Returns 0 on safe (setting *mode: 0 plain RAM, 1 non-code sub-page needing
   post-write write_seq bump, 2 byte-identical no-op), or 1 to fall back cleanly before touching RAM. */
static int fast_check_code_sub(HvRam *r, uint64_t pg, const uint8_t *dst, const uint8_t *src, uint32_t len, int *mode) {
    if (!r || !__atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE)) {
        *mode = 0;
        return 0;
    }
    int diff = 0;
    for (uint32_t i = 0; i < len; i++) {
        if (dst[i] != src[i]) {
            diff = 1;
            break;
        }
    }
    if (!diff) {
        *mode = 2;
        return 0;
    }
    uint64_t smask = fast_code_sub_mask((uint64_t)(dst - r->host), len);
    if (__atomic_load_n(&r->code_sub[pg], __ATOMIC_ACQUIRE) & smask) return 1;
    __atomic_add_fetch(&r->write_seq[pg], 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&r->code_sub[pg], __ATOMIC_SEQ_CST) & smask) return 1;
    *mode = 1;
    return 0;
}

static inline uint64_t fast_sext(uint64_t v, int bits) {
    return (uint64_t)((int64_t)(v << (64 - bits)) >> (64 - bits));
}

/* Byte copy immune to Clang's loop-idiom _memcpy synthesis (which uses NEON q0..q3). */
static inline void fast_copy_bytes(uint8_t *dst, const uint8_t *src, uint32_t n) {
    volatile uint8_t *d = dst;
    for (uint32_t i = 0; i < n; i++) d[i] = src[i];
}

extern void hv_get_qreg(int reg, void *dst);
extern void hv_set_qreg(int reg, const void *src);

int hv_fast_slow_mem(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    if (!m || m->watch_va || m->watch_pa || hv_knob[HV_K_PREDSTAT]) return 1;
    uint32_t insn = (uint32_t)cpu->helper_info[1];
    int rt = (int)(insn & 31u), rn = (int)((insn >> 5) & 31u), rt2 = (int)((insn >> 10) & 31u);
    int is_pair = 0, is_store = 0, is_vec = 0, sign64 = 0, sign32 = 0, addr_mode = 0;
    uint32_t size = 0, esize = 0, bytes = 0;
    uint64_t base = (rn == 31) ? cpu->sp : cpu->x[rn];
    uint64_t va = base, wb = base;

    if ((insn & 0x38000000u) == 0x28000000u) {
        uint32_t opc = insn >> 30, l = (insn >> 22) & 1u, mode = (insn >> 23) & 3u;
        if (opc == 3u) return 1;
        if ((insn >> 26) & 1u) {
            is_vec = 1;
            size = opc + 2u; /* 2=S (4B), 3=D (8B), 4=Q (16B) */
        } else if (opc == 1u) {
            if (!l || mode == 0u) return 1;
            size = 2u;
            sign64 = 1;
        } else {
            size = opc ? 3u : 2u;
        }
        is_pair = 1;
        is_store = !l;
        esize = 1u << size;
        bytes = esize * 2u;
        int64_t imm = (int64_t)((int32_t)(((insn >> 15) & 0x7fu) << 25) >> 25) << size;
        addr_mode = mode == 1u ? 2 : mode == 3u ? 1 : 0;
        va = addr_mode == 2 ? base : base + (uint64_t)imm;
        wb = addr_mode == 1 ? va : addr_mode == 2 ? base + (uint64_t)imm : base;
    } else if ((insn & 0x38000000u) == 0x38000000u) {
        uint32_t opc = (insn >> 22) & 3u;
        uint32_t raw_size = insn >> 30;
        if ((insn >> 26) & 1u) {
            is_vec = 1;
            if (opc >= 2u) {
                if (raw_size != 0u) return 1;
                size = 4u;
                is_store = (opc == 2u);
            } else {
                size = raw_size;
                is_store = (opc == 0u);
            }
        } else {
            size = raw_size;
            if (opc == 0u) {
                is_store = 1;
            } else if (opc == 2u) {
                if (size == 3u) return 1; /* PRFM */
                sign64 = 1;
            } else if (opc == 3u) {
                if (size >= 2u) return 1;
                sign32 = 1;
            }
        }
        esize = 1u << size;
        bytes = esize;
        if ((insn >> 24) & 1u) {
            uint64_t uimm = (uint64_t)((insn >> 10) & 0xfffu) << size;
            va = base + uimm;
        } else if ((insn >> 21) & 1u) {
            uint32_t option = (insn >> 13) & 7u;
            if (((insn >> 10) & 3u) != 2u || !(option & 2u)) return 1; /* atomic / LDAPR / LDRA */
            int rm = (int)((insn >> 16) & 31u);
            uint32_t shift = ((insn >> 12) & 1u) ? size : 0u;
            uint64_t mval = rm == 31 ? 0 : cpu->x[rm];
            if (option == 2u) mval = (uint32_t)mval;
            else if (option == 6u) mval = (uint64_t)(int64_t)(int32_t)mval;
            va = base + (mval << shift);
        } else {
            uint32_t sub = (insn >> 10) & 3u;
            if (sub == 2u) return 1; /* unprivileged LDTR/STTR (or unallocated SIMD) */
            int64_t imm = (int64_t)((int32_t)(((insn >> 12) & 0x1ffu) << 23) >> 23);
            addr_mode = sub == 1u ? 2 : sub == 3u ? 1 : 0;
            va = addr_mode == 2 ? base : base + (uint64_t)imm;
            wb = addr_mode == 1 ? va : addr_mode == 2 ? base + (uint64_t)imm : base;
        }
    } else {
        return 1;
    }

    if (va + bytes < va) return 1; /* 64-bit address wrap */
    int el = (int)cpu->el;
    if (is_vec && (((cpu->cpacr_el1 >> 20) & (el ? 1u : 3u)) != (el ? 1u : 3u))) return 1;
    int table = hv_tlb_table(cpu, el);
    uint32_t n0 = (uint32_t)(PAGE_MASK + 1u - (va & PAGE_MASK));
    if (n0 > bytes) n0 = bytes;
    uint32_t n1 = bytes - n0;

    uint8_t *p0 = NULL, *p1 = NULL;
    HvRam *r0 = NULL, *r1 = NULL;
    uint64_t pg0 = 0, pg1 = 0;
    if (fast_resolve_page(cpu, va, n0, is_store, el, table, &p0, &r0, &pg0) != 0) return 1;
    if (n1 && fast_resolve_page(cpu, va + n0, n1, is_store, el, table, &p1, &r1, &pg1) != 0) return 1;

    uint8_t buf[32] __attribute__((aligned(16)));
    if (is_store) {
        if (is_vec) {
            uint8_t qtmp[16] __attribute__((aligned(16)));
            hv_get_qreg(rt, qtmp);
            fast_copy_bytes(buf, qtmp, esize);
            if (is_pair) {
                hv_get_qreg(rt2, qtmp);
                fast_copy_bytes(buf + esize, qtmp, esize);
            }
        } else {
            uint64_t a = rt == 31 ? 0 : cpu->x[rt];
            uint64_t b = is_pair ? (rt2 == 31 ? 0 : cpu->x[rt2]) : 0;
            for (uint32_t i = 0; i < esize; i++) buf[i] = (uint8_t)(a >> (8u * i));
            if (is_pair)
                for (uint32_t i = 0; i < esize; i++) buf[esize + i] = (uint8_t)(b >> (8u * i));
        }
        int mode0 = 0, mode1 = 0;
        if (fast_check_code_sub(r0, pg0, p0, buf, n0, &mode0) != 0) return 1;
        if (n1 && fast_check_code_sub(r1, pg1, p1, buf + n0, n1, &mode1) != 0) return 1;
        if (mode0 != 2) {
            fast_copy_bytes(p0, buf, n0);
            if (mode0 == 1) __atomic_add_fetch(&r0->write_seq[pg0], 1, __ATOMIC_SEQ_CST);
        }
        if (n1 && mode1 != 2) {
            fast_copy_bytes(p1, buf + n0, n1);
            if (mode1 == 1) __atomic_add_fetch(&r1->write_seq[pg1], 1, __ATOMIC_SEQ_CST);
        }
        if (addr_mode) {
            if (rn == 31) cpu->sp = wb;
            else cpu->x[rn] = wb;
        }
        return 0;
    }

    fast_copy_bytes(buf, p0, n0);
    if (n1) fast_copy_bytes(buf + n0, p1, n1);
    if (is_vec) {
        uint8_t qtmp[16] __attribute__((aligned(16)));
        volatile uint8_t *qz = qtmp;
        for (uint32_t i = 0; i < 16u; i++) qz[i] = 0;
        fast_copy_bytes(qtmp, buf, esize);
        hv_set_qreg(rt, qtmp);
        if (is_pair) {
            for (uint32_t i = 0; i < 16u; i++) qz[i] = 0;
            fast_copy_bytes(qtmp, buf + esize, esize);
            hv_set_qreg(rt2, qtmp);
        }
        if (addr_mode) {
            if (rn == 31) cpu->sp = wb;
            else cpu->x[rn] = wb;
        }
        return 0;
    }
    uint64_t a = 0, b = 0;
    for (uint32_t i = 0; i < esize; i++) a |= (uint64_t)buf[i] << (8u * i);
    if (is_pair)
        for (uint32_t i = 0; i < esize; i++) b |= (uint64_t)buf[esize + i] << (8u * i);
    int bits = (int)(8u * esize);
    if (sign64) {
        a = fast_sext(a, bits);
        if (is_pair) b = fast_sext(b, bits);
    } else if (sign32) {
        a = (uint32_t)fast_sext(a, bits);
    }
    if (addr_mode) {
        if (rn == 31) cpu->sp = wb;
        else cpu->x[rn] = wb;
    }
    if (rt != 31) cpu->x[rt] = a;
    if (is_pair && rt2 != 31) cpu->x[rt2] = b;
    return 0;
}

/* Pick the IJC salt for filling a block at va: shared_ijc_salt for verified dyld shared chunks, else ijc_salt[kernel]. */
static uint64_t ijc_fill_salt(HvCpu *cpu, uint64_t va, int kernel) {
    if (kernel) return cpu->ijc_salt[1];
    uint64_t ssalt = cpu->ijc_shared_salt;
    if (ssalt && cpu->pc_state) {
        uint64_t c = ((va & 0x00ffffffffffffffull) - SHARED_LO) >> 25;
        if (c < SHARED_CHUNKS) {
            HvPerCpu *p = cpu->pc_state;
            if ((p->shared_ijc_cached[c >> 6] >> (c & 63)) & 1u) return ssalt;
            if ((p->shared_ijc_avail[c >> 6] >> (c & 63)) & 1u) {
                uint64_t an = 0, tn = user_l2_table(cpu, cpu->ttbr0_el1, &an);
                uint64_t desc = 0;
                if (tn && an == p->shared_ijc_attrs &&
                    read_desc(cpu->m, tn + ((SHARED_LO >> 25) + c) * 8ull, &desc) == 0 &&
                    desc == p->shared_ijc_l2[c]) {
                    p->shared_ijc_cached[c >> 6] |= 1ull << (c & 63);
                    return ssalt;
                }
            }
        }
    }
    return cpu->ijc_salt[0];
}

/* Put block b in this CPU's indirect-branch cache under its VA (b->va must be in
   the half its flags say: kernel blocks, kernel VAs). */
void hv_ijc_fill(HvCpu *cpu, HvBlock *b) {
    HvMachine *m = cpu->m;
    HvPerCpu *pcs = cpu->pc_state;
    int kernel = b->flags & HV_BLOCK_EL1;
    uint64_t salt = ijc_fill_salt(cpu, b->va, kernel);
    uint64_t *t = pcs->ijc + (size_t)(b->flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8);
    uint64_t tag = b->va ^ salt;
    uint64_t *ent = t + (size_t)hv_ijc_index(tag) * 2;
    if (ent[0] != tag && ent[0] >> 48) ent[2] = ent[0], ent[3] = ent[1]; /* way 0's goes to way 1 (over this one's, if there) */
    ent[0] = tag;
    ent[1] = (uint64_t)(uintptr_t)b->code;
    pcs->ijc_tables_used |= 1u << (b->flags & (HV_IJC_TABLES - 1));
    if (!kernel && salt && salt == cpu->ijc_shared_salt && m && m->stats_interval) m->stats.shared_ijc_fills++;
    {   /* the page's hint: which piece has a target now */
        uint64_t key = ((b->va & ~(uint64_t)PAGE_MASK) ^ salt) | 1, bit = 1ull << ((b->va >> 8) & 63);
        __typeof__(pcs->ijc_hint[0][0]) *h = &pcs->ijc_hint[kernel][hint_slot(key)];
        if (h->key == key) h->bits |= bit;
        else if (!h->key) h->bits = bit, __atomic_store_n(&h->key, key, __ATOMIC_RELEASE);
        else if (h->key != ~0ull) h->bits = ~0ull, __atomic_store_n(&h->key, ~0ull, __ATOMIC_RELEASE);
    }
    /* The filters below are per page: 64-entry direct-mapped cache per half (1 MiB of hot code pages). */
    uint64_t pkey = (b->va & ~(uint64_t)PAGE_MASK) ^ salt ^ 1;
    uint32_t lf_idx = (uint32_t)(((b->va >> HV_TLB_PAGE_BITS) ^ (b->va >> (HV_TLB_PAGE_BITS + 6))) & 63u);
    if (pcs->last_fill[kernel][lf_idx] == pkey) return;
    if (!kernel) {
        uint32_t cid = (uint32_t)(salt >> 48);
        if (ucode_add_cid(cpu, cid, b->va)) {
            /* ucode wrapped and called hv_ijc_reset(cpu, 0): re-insert cleanly under the fresh salt. */
            hv_ijc_fill(cpu, b);
            return;
        }
        uint32_t h = (uint32_t)(b->va >> HV_TLB_PAGE_BITS) & 0xffff;
        pcs->ijc_pages[0][h >> 6] |= 1ull << (h & 63);
        uint32_t ch = (uint32_t)(b->va >> 25) & 255;
        pcs->cid_chunks[cid][ch >> 6] |= 1ull << (ch & 63);
    }
    uint32_t k = hv_ijc_key(b->va, salt);
    if (!(pcs->ijc_keyed[k >> 6] >> (k & 63) & 1)) {
        pcs->ijc_keyed[k >> 6] |= 1ull << (k & 63);
        if (++pcs->ijc_keyed_count > (1u << 17)) { /* an eighth full: start the cache and the filter over */
            m->stats.reset_why[6]++;
            hv_ijc_reset(cpu, 0);
            hv_ijc_reset(cpu, 1);
            memset(pcs->ijc_keyed, 0, sizeof pcs->ijc_keyed);
            pcs->ijc_keyed_count = 0;
            salt = cpu->ijc_salt[kernel];
        }
    }
    pcs->last_fill[kernel][lf_idx] = (b->va & ~(uint64_t)PAGE_MASK) ^ salt ^ 1; /* the salt after any reset above */
}

/* An indirect-branch cache miss in translated code, before the dispatcher: if
   the target's block already exists (found through this CPU's TLB and the
   block hash), cache it and return its code for the thunk to jump to; else 0
   and the dispatcher does it. Called by hv_ijc_thunk with the guest's SIMD
   registers live (see read_desc), so nothing that could reach libc runs: a
   fill that would reset the cache's filters goes to the dispatcher instead.
   flags: the block flags the branch was translated under (the target's too). */
/* Does this CPU's TLB (the table for flags) map b's page where b came from? */
static int tlb_maps_block(HvCpu *cpu, const HvBlock *b) {
    uint64_t el = (b->flags & HV_BLOCK_EL1) ? 1ull : 0ull;
    const HvTlbEntry *e = hv_tlb_ent(cpu, (b->va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 3);
    uint64_t page_va = b->va & ~(uint64_t)PAGE_MASK, page_pa = b->pa & ~(uint64_t)PAGE_MASK;
    return __atomic_load_n(&e->tag, __ATOMIC_RELAXED) == hv_exec_key(page_va | el, e->addend) &&
           (uint64_t)e->addend == (uint64_t)(uintptr_t)(b->ram->host + (page_pa - b->ram->pa)) - page_va;
}

/* The dispatcher caching a block it found for va: only while the TLB still
   says va is there, inside ijc_seq, so another CPU's TLBI can drop this CPU's
   cached targets itself (hv_tlbi_drop_remote_va). */
/* Note on b's physical page the VA page it is cached under (the page's code changing then drops just those targets,
   hv_invalidate_code), then check b is still current. Both read-modify-writes and the load are sequentially
   consistent, against the generation bump and the note's exchange there: either the change sees this note, or this
   sees the new generation and caches nothing. */
static int ijc_note_page(const HvBlock *b) {
    HvRam *r = b->ram;
    if (!r || !r->ijc_va) return 1;
    uint64_t pg = (b->pa - r->pa) >> HV_TLB_PAGE_BITS, v = (b->va & ~(uint64_t)PAGE_MASK) | 2;
    uint64_t *slot = &r->ijc_va[pg];
    uint64_t old = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    /* Already noted (v or ~0): acquire-load block's slice/page gen without a store-load SEQ_CST fence. */
    if (old == v || old == ~0ull) return hv_block_is_live(b);
    while (old != v && old != ~0ull)
        if (__atomic_compare_exchange_n(slot, &old, old ? ~0ull : v, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) break;
    uint32_t cur = b->sub_idx < 8u ? __atomic_load_n(&r->sub_gen[(pg << 3) | b->sub_idx], __ATOMIC_SEQ_CST)
                                   : __atomic_load_n(&r->page_gen[pg], __ATOMIC_SEQ_CST);
    return cur == b->gen;
}

void hv_ijc_drop_code_page(HvCpu *cpu, uint64_t v) {
    if (v == 1 || !cpu->pc_state) {
        clear_all_asid_ret(cpu);
        ret_new(cpu, 0);
        ret_new(cpu, 1);
        return;
    }
    uint64_t page = v & ~(uint64_t)PAGE_MASK;
    int kernel = (page >> 55) & 1;
    if (!kernel) clear_all_asid_ret(cpu);
    ret_new(cpu, kernel);
    if (kernel) {
        ijc_clear_page(cpu, page, 1, cpu->ijc_salt[1], 1);
        return;
    }
    if (current_asid(cpu) < 0) {
        ijc_clear_page(cpu, page, 0, cpu->ijc_salt[0], 1);
        return;
    }
    if (cpu->nasid_log > HV_ASID_LOG) { /* the ids given out are not all known: start the user half over */
        hv_ijc_reset(cpu, 0);
        return;
    }
    /* Every live process id (and shared_ijc_cid) that cached a target in the page. */
    {
        uint16_t scid = cpu->pc_state->shared_ijc_cid;
        if (scid && ucode_has(cpu->pc_state, scid, page)) ijc_clear_page(cpu, page, 0, (uint64_t)scid << 48, 1);
    }
    for (uint32_t k = 0; k < cpu->nasid_log; k++) {
        uint32_t cid = cpu->asid_cid[cpu->asid_log[k]];
        if (cid && ucode_has(cpu->pc_state, cid, page)) ijc_clear_page(cpu, page, 0, (uint64_t)cid << 48, 1);
    }
}

int hv_ijc_fill_checked(HvCpu *cpu, HvBlock *b) {
    HvPerCpu *p = cpu->pc_state;
    if (!p) {
        hv_ijc_fill(cpu, b);
        return 1;
    }
    if (!ijc_note_page(b)) return 0;
    uint32_t ik = __atomic_load_n(&p->ijc_seq, __ATOMIC_RELAXED) >> 1;
    __atomic_store_n(&p->ijc_va[ik & (WALK_LOG - 1)], b->va & ~(uint64_t)PAGE_MASK, __ATOMIC_RELEASE);
    __atomic_add_fetch(&p->ijc_seq, 1, __ATOMIC_SEQ_CST);
    int ok = tlb_maps_block(cpu, b);
    if (ok) hv_ijc_fill(cpu, b);
    __atomic_add_fetch(&p->ijc_seq, 1, __ATOMIC_RELEASE);
    return ok;
}

static HvBlock *ijc_resolve_block(HvCpu *cpu, uint64_t va, uint32_t flags);

void *hv_ijc_resolve(HvCpu *cpu, uint64_t va, uint32_t flags) {
    HvBlock *b = ijc_resolve_block(cpu, va, flags);
    return b ? (void *)b->code : NULL;
}

HV_PRESERVE_MOST void *hv_ijc_resolve_asm(HvCpu *cpu, uint64_t va, uint32_t flags) {
    HvBlock *b = ijc_resolve_block(cpu, va, flags);
    if (!b) {
        if (cpu->m && cpu->m->aot) return hv_aot_ijc_resolve_fast(cpu, va, flags);
        return NULL;
    }
    uintptr_t code = (uintptr_t)b->code;
    if (b->maker != cpu->index + 1) {
        uint64_t pub = __atomic_load_n(&cpu->m->jit_pub_seq, __ATOMIC_ACQUIRE);
        if (cpu->pc_state->seen_pub_seq != pub) {
            cpu->pc_state->seen_pub_seq = pub;
            code |= 1u;
        }
    }
    return (void *)code;
}

HV_PRESERVE_MOST void *hv_xjump_refill(HvCpu *cpu, uint32_t slot_idx) {
    HvMachine *m = cpu->m;
    HvPerCpu *pcs = cpu->pc_state;
    if (!m || !pcs || slot_idx >= m->max_slots) return NULL;
    HvExitInfo info = m->slot_info[slot_idx];
    uint64_t target = info.target;
    uint32_t flags = info.flags;
    int kernel = (flags & HV_BLOCK_EL1) != 0;
    if (!m->chain || (int)((target >> 55) & 1) != kernel || (target & 3) || target == m->stop_pc || target == m->stop_pc2)
        return NULL;
    uint64_t page_va = target & ~(uint64_t)PAGE_MASK;
    uint64_t ekey_va = page_va | (uint64_t)kernel;
    HvTlbEntry *e = hv_tlb_ent(cpu, (uint32_t)(target >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 3);
    if (e->tag != hv_exec_key(ekey_va, e->addend)) {
        HvWalk w;
        HvL3Ctx l3ctx;
        walk_begin_group(cpu, target);
        mmu_walk_ctx(cpu, target, HV_ACC_EXEC, kernel, &w, hv_knob[HV_K_WALKCACHE], &l3ctx);
        if (!w.fsc) {
            itlb_fill(cpu, target, kernel, &w);
            if (l3ctx.l3_host) prefill_l3_itlb_neighbors(cpu, target, kernel, &l3ctx);
        }
        walk_end(cpu);
        if (w.fsc) return NULL;
        if (m->stats_interval) m->stats.light_walks++;
    }
    /* If already chained and the target page still maps to the same physical page, jump straight
       to the chained block without touching the IJC or block hash; future calls hit iTLB inline. */
    uint64_t xa = m->slot_xa[slot_idx];
    if (xa && e->tag == hv_exec_key(ekey_va, (int64_t)xa)) {
        uintptr_t chained = (uintptr_t)__atomic_load_n(&m->slots[slot_idx], __ATOMIC_ACQUIRE);
        if (chained) {
            uint64_t pub = __atomic_load_n(&m->jit_pub_seq, __ATOMIC_ACQUIRE);
            if (pcs->seen_pub_seq != pub) {
                pcs->seen_pub_seq = pub;
                chained |= 1u;
            }
            return (void *)chained;
        }
    }
    return hv_ijc_resolve_asm(cpu, target, flags);
}

/* Host 24 MHz mach_absolute_time via Darwin commpage without calling libc (safe in -mgeneral-regs-only). */
static inline uint64_t fast_host_now(void) {
#if defined(__APPLE__) && defined(__aarch64__)
    uint8_t type = *(volatile uint8_t *)(uintptr_t)0xfffffc090ull;
    uint64_t cnt;
    if (type == 3) {
        __asm__ volatile("mrs %0, S3_4_C15_C10_6" : "=r"(cnt));
    } else if (type == 2) {
        __asm__ volatile("mrs %0, S3_3_C14_C0_6" : "=r"(cnt));
    } else if (type == 1) {
        __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(cnt));
    } else {
        return ~0ull; /* unknown commpage type: conservatively exit to dispatcher when timer_due is set */
    }
    return cnt + *(volatile uint64_t *)(uintptr_t)0xfffffc088ull;
#else
    return ~0ull;
#endif
}

/* Local GICv3 fast helpers (zero libc, zero NEON): caller holds g->cpu[c].lock and spi_pending_cnt == 0. */
static int fast_gic_hppi_local(HvGic *g, int c) {
    HvGicCpu *k = &g->cpu[c];
    uint32_t ctlr = __atomic_load_n(&g->ctlr, __ATOMIC_ACQUIRE);
    int en0 = (ctlr & 1u) && (k->igrpen0 & 1u);
    int en1 = (ctlr & 2u) && (k->igrpen1 & 1u);
    int best = 1023, best_prio = 0x100;
    for (uint32_t bits = k->ppi_on; bits; bits &= bits - 1) {
        int i = __builtin_ctz(bits);
        if (!k->enabled[i] || k->active[i]) continue;
        if (!k->latch[i] && (k->edge[i] || !k->level[i])) continue;
        if (!(k->group[i] ? en1 : en0)) continue;
        if (k->priority[i] < best_prio) {
            best = i;
            best_prio = k->priority[i];
        }
    }
    if (best == 1023) return 1023;
    int run_prio = k->depth ? k->stack[k->depth - 1].prio : 0x100;
    if (best_prio >= (int)(k->pmr & 0xffu) || best_prio >= run_prio) return 1023;
    return best;
}

static inline int fast_gic_target_of(const HvGic *g, int i) {
    uint64_t r = g->route[i];
    if ((r >> 31) & 1u) return 0;
    int nc = g->m->ncpus < HV_MAX_CPUS ? g->m->ncpus : HV_MAX_CPUS;
    int c = (int)(r & 0xffu);
    return c < nc ? c : 0;
}

static inline void fast_gic_sync_spi_count(HvGic *g, int i) {
    int eligible = g->enabled[i] && !g->active[i] && (g->latch[i] || (!g->edge[i] && g->level[i]));
    uint8_t want = eligible ? (uint8_t)(fast_gic_target_of(g, i) + 1) : 0;
    uint8_t old = g->spi_counted[i];
    if (want == old) return;
    if (old) atomic_fetch_sub_explicit(&g->cpu[old - 1].spi_pending_cnt, 1, memory_order_release);
    if (want) atomic_fetch_add_explicit(&g->cpu[want - 1].spi_pending_cnt, 1, memory_order_release);
    g->spi_counted[i] = want;
}

/* Caller holds g->dist_lock and g->cpu[c].lock. */
static int fast_gic_hppi_full(const HvGic *g, int c) {
    const HvGicCpu *k = &g->cpu[c];
    int best = 1023, best_prio = 0x100;
    for (uint32_t bits = k->ppi_on; bits; bits &= bits - 1u) {
        int i = __builtin_ctz(bits);
        if (!k->enabled[i] || k->active[i] || !(k->latch[i] || (!k->edge[i] && k->level[i]))) continue;
        int grp = k->group[i];
        int en = grp ? ((g->ctlr & 2u) && (k->igrpen1 & 1u)) : ((g->ctlr & 1u) && (k->igrpen0 & 1u));
        if (!en) continue;
        if (k->priority[i] < best_prio) best = i, best_prio = k->priority[i];
    }
    for (int w = 0; w < (HV_GIC_NUM_IRQS + 63) / 64; w++) {
        for (uint64_t bits = g->spi_on[w]; bits; bits &= bits - 1ull) {
            int i = w * 64 + __builtin_ctzll(bits);
            if (i < 32 || i >= HV_GIC_NUM_IRQS) continue;
            if (!g->enabled[i] || g->active[i] || !(g->latch[i] || (!g->edge[i] && g->level[i]))) continue;
            if (fast_gic_target_of(g, i) != c) continue;
            int grp = g->group[i];
            int en = grp ? ((g->ctlr & 2u) && (k->igrpen1 & 1u)) : ((g->ctlr & 1u) && (k->igrpen0 & 1u));
            if (!en) continue;
            if (g->priority[i] < best_prio) best = i, best_prio = g->priority[i];
        }
    }
    if (best == 1023) return 1023;
    int run_prio = k->depth ? k->stack[k->depth - 1].prio : 0x100;
    if (best_prio >= (int)(k->pmr & 0xffu) || best_prio >= run_prio) return 1023;
    return best;
}

static void fast_gic_update_local_self(HvGic *g, HvCpu *cpu, int c) {
    HvPerCpu *p = cpu->pc_state;
    HvGicCpu *k = &g->cpu[c];
    int i = fast_gic_hppi_local(g, c);
    int grp = i != 1023 ? k->group[i] : -1;
    int irq = grp == 1, fiq = grp == 0;
    p->irq_line = irq;
    p->fiq_line = fiq;
    if ((irq && !(cpu->daif & HV_PSTATE_I)) || (fiq && !(cpu->daif & HV_PSTATE_F))) {
        __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_RELAXED);
        if (cpu->m->stats_interval) cpu->m->stats.kick_src[4]++;
    }
}

static void fast_gic_update_full_self(HvGic *g, HvCpu *cpu, int c) {
    HvPerCpu *p = cpu->pc_state;
    HvGicCpu *k = &g->cpu[c];
    int i = fast_gic_hppi_full(g, c);
    int grp = i == 1023 ? -1 : i < 32 ? k->group[i] : g->group[i];
    int irq = grp == 1, fiq = grp == 0;
    p->irq_line = irq;
    p->fiq_line = fiq;
    if ((irq && !(cpu->daif & HV_PSTATE_I)) || (fiq && !(cpu->daif & HV_PSTATE_F))) {
        __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_RELAXED);
        if (cpu->m->stats_interval) cpu->m->stats.kick_src[4]++;
    }
}

/* Zero-NEON fast path for MRS ICC_IAR0/1, MSR ICC_EOIR0/1, TTBR0, CNTV_TVAL/CVAL, SYS, SVC, and ERET
   (compiled with -mgeneral-regs-only, zero libc calls). Guest Xt is passed in x2 by put_helper.
   Returns:
     0   : not handled (caller falls back to full hv_helper)
     2   : exception/ERET taken, fast resume refused (caller saves remaining regs and exits to dispatcher)
     >=4 : resume directly into target block or cpu->helper_ret (bit 0 = caller must run ISB) */
static void tlb_switch_user_impl(HvCpu *cpu, uint64_t old, uint64_t now, int win_done);

extern int __ulock_wake(uint32_t operation, void *addr, uint64_t wake_value);

static inline uint32_t fast_exc_target_flags(const HvCpu *cpu, uint64_t *new_extra_out) {
    uint64_t extra = cpu->pstate_extra;
    if (!((cpu->sctlr_el1 >> 23) & 1)) extra |= HV_PSTATE_PAN; /* SCTLR_EL1.SPAN == 0 */
    extra &= ~(1ull << 12);
    if ((cpu->sctlr_el1 >> 44) & 1) extra |= 1ull << 12;      /* SSBS from DSSBS */
    *new_extra_out = extra;
    uint32_t tflags = HV_BLOCK_EL1 | HV_BLOCK_SPX;
    if (extra & HV_PSTATE_PAN) tflags |= HV_BLOCK_PAN;
    uint32_t fpen = (uint32_t)((cpu->cpacr_el1 >> 20) & 3u);
    if (fpen == 0 || fpen == 2) tflags |= HV_BLOCK_FPOFF;
    return tflags;
}

static inline void *fast_ijc_lookup_el1(HvCpu *cpu, uint64_t vec, uint32_t tflags) {
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    if (vec == m->stop_pc || vec == m->stop_pc2 || !((vec >> 55) & 1) || (vec & 3u)) return NULL;
    uint64_t *tab = p->ijc + (size_t)(tflags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8);
    uint64_t tag = vec ^ cpu->ijc_salt[1];
    uint64_t *ent = tab + (size_t)hv_ijc_index(tag) * 2;
    void *code = ent[0] == tag ? (void *)(uintptr_t)ent[1] : ent[2] == tag ? (void *)(uintptr_t)ent[3] : NULL;
    if (!code && m->aot) {
        void *ac = hv_aot_ijc_resolve_fast(cpu, vec, tflags);
        if (ac) code = (void *)(uintptr_t)((uint64_t)(uintptr_t)ac & 0x00000fffffffffffull);
    }
    if (!code) {
        HvBlock *b = ijc_resolve_block(cpu, vec, tflags);
        if (b) code = (void *)b->code;
    }
    return code;
}

HV_PRESERVE_MOST uint64_t hv_fast_el_helper(HvCpu *cpu, const void *info_ptr, uint64_t xt) {
    const HvHelperInfo *info = (const HvHelperInfo *)info_ptr;
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    if (!m || !p || !m->chain || m->trace || m->log >= 2 || cpu->halted || cpu->off) return 0;
    uint32_t op = info->op & 0xffu;
    if (op == HV_OP_MRS) {
        uint32_t insn = info->insn;
        uint32_t reg = (insn >> 5) & 0xffffu;
        uint32_t rt = insn & 31u;
        /* CNTV_TVAL_EL0 (S3_3_C14_C3_0) / CNTV_CTL_EL0 (S3_3_C14_C3_1): zero-NEON virtual timer reads. */
        if (reg == (3u << 14 | 3u << 11 | 14u << 7 | 3u << 3 | 0u) ||
            reg == (3u << 14 | 3u << 11 | 14u << 7 | 3u << 3 | 1u)) {
            if (cpu->el == 0 && !((cpu->cntkctl_el1 >> 8) & 1u)) return 0;
            uint64_t now = fast_host_now();
            if (now == ~0ull) return 0;
            uint64_t cnt = now - cpu->cntvoff;
            uint64_t v = reg == (3u << 14 | 3u << 11 | 14u << 7 | 3u << 3 | 0u)
                       ? (uint64_t)(uint32_t)(cpu->cntv_cval - cnt)
                       : (cpu->cntv_ctl | ((cpu->cntv_ctl & 1u) && cnt >= cpu->cntv_cval ? 4ull : 0ull));
            if (rt != 31u) cpu->x[rt] = v;
            if (m->stats_interval) m->stats.helper[HV_OP_MRS]++;
            return cpu->helper_ret;
        }
        if (cpu->el == 0 || !m->gic || cpu->index >= HV_MAX_CPUS) return 0;
        /* ICC_PMR_EL1 (S3_0_C4_C6_0): zero-NEON GIC priority mask read. */
        if (reg == (3u << 14 | 0u << 11 | 4u << 7 | 6u << 3 | 0u)) {
            if (rt != 31u) cpu->x[rt] = ((HvGic *)m->gic)->cpu[cpu->index].pmr;
            if (m->stats_interval) m->stats.helper[HV_OP_MRS]++;
            return cpu->helper_ret;
        }
        int grp;
        if (reg == (3u << 14 | 0u << 11 | 12u << 7 | 12u << 3 | 0u)) grp = 1;      /* ICC_IAR1_EL1 */
        else if (reg == (3u << 14 | 0u << 11 | 12u << 7 | 8u << 3 | 0u)) grp = 0;  /* ICC_IAR0_EL1 */
        else return 0;
        HvGic *g = m->gic;
        int c = (int)cpu->index;
        HvGicCpu *k = &g->cpu[c];
        uint64_t v = 1023;
        hv_gic_cpu_lock(k);
        if (atomic_load_explicit(&k->spi_pending_cnt, memory_order_acquire) == 0) {
            int i = fast_gic_hppi_local(g, c);
            if (i != 1023 && k->group[i] == grp) {
                k->active[i] = 1;
                k->latch[i] = 0;
                if (k->depth < 32) k->stack[k->depth++] = (HvGicActive){(uint16_t)i, k->priority[i], (uint8_t)grp};
                fast_gic_update_local_self(g, cpu, c);
                v = (uint64_t)i;
            }
            hv_gic_cpu_unlock(k);
        } else {
            hv_gic_cpu_unlock(k);
            hv_gic_dist_lock(g);
            hv_gic_cpu_lock(k);
            int i = fast_gic_hppi_full(g, c);
            if (i != 1023 && (i < 32 ? k->group[i] : g->group[i]) == grp) {
                uint8_t prio;
                if (i < 32) {
                    k->active[i] = 1;
                    k->latch[i] = 0;
                    prio = k->priority[i];
                } else {
                    g->active[i] = 1;
                    g->latch[i] = 0;
                    prio = g->priority[i];
                    fast_gic_sync_spi_count(g, i);
                }
                if (k->depth < 32) k->stack[k->depth++] = (HvGicActive){(uint16_t)i, prio, (uint8_t)grp};
                fast_gic_update_full_self(g, cpu, c);
                v = (uint64_t)i;
            }
            hv_gic_cpu_unlock(k);
            hv_gic_dist_unlock(g);
        }
        if (rt != 31u) cpu->x[rt] = v;
        if (m->stats_interval) m->stats.helper[HV_OP_MRS]++;
        return cpu->helper_ret;
    }
    if (op == HV_OP_MSR) {
        uint32_t insn = info->insn;
        if (((insn >> 19) & 3u) == 0) return 0; /* MSR (immediate) */
        uint32_t reg = (insn >> 5) & 0xffffu;
        /* CNTV_TVAL_EL0 (S3_3_C14_C3_0) / CNTV_CVAL_EL0 (S3_3_C14_C3_2): zero-NEON fast timer re-arm. */
        if (reg == (3u << 14 | 3u << 11 | 14u << 7 | 3u << 3 | 0u) ||
            reg == (3u << 14 | 3u << 11 | 14u << 7 | 3u << 3 | 2u)) {
            if (cpu->el == 0 && !((cpu->cntkctl_el1 >> 8) & 1u)) return 0;
            uint64_t now = fast_host_now();
            if (now == ~0ull) return 0;
            uint64_t new_cval = reg == (3u << 14 | 3u << 11 | 14u << 7 | 3u << 3 | 0u)
                              ? (now - cpu->cntvoff + (uint64_t)(int64_t)(int32_t)xt) : xt;
            if (!(cpu->cntv_ctl & 1u) ||
                ((cpu->cntv_ctl & 2u) && (!p->vtimer_level || !__atomic_load_n(p->vtimer_level, __ATOMIC_RELAXED)))) {
                cpu->cntv_cval = new_cval;
                if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
                return cpu->helper_ret;
            }
            /* Enabled, unmasked virtual timer re-armed in the future while physical timer is off. */
            if (!(cpu->cntv_ctl & 2u) && !(cpu->cntp_ctl & 1u) && p->vtimer_level && (now - cpu->cntvoff) < new_cval) {
                if (!__atomic_load_n(p->vtimer_level, __ATOMIC_RELAXED)) {
                    cpu->cntv_cval = new_cval;
                    uint64_t due = new_cval + cpu->cntvoff;
                    cpu->timer_due = due;
                    if (due && due < __atomic_load_n(&m->kicker_next_wake, __ATOMIC_RELAXED)) hv_kicker_wake(m);
                    if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
                    return cpu->helper_ret;
                }
                HvGic *g = m->gic;
                if (g && cpu->index < HV_MAX_CPUS) {
                    int c = (int)cpu->index;
                    HvGicCpu *k = &g->cpu[c];
                    hv_gic_cpu_lock(k);
                    if (atomic_load_explicit(&k->spi_pending_cnt, memory_order_acquire) == 0) {
                        k->level[27] = 0; /* HV_PPI_VTIMER */
                        fast_gic_update_local_self(g, cpu, c);
                        hv_gic_cpu_unlock(k);
                    } else {
                        hv_gic_cpu_unlock(k);
                        hv_gic_dist_lock(g);
                        hv_gic_cpu_lock(k);
                        k->level[27] = 0;
                        fast_gic_update_full_self(g, cpu, c);
                        hv_gic_cpu_unlock(k);
                        hv_gic_dist_unlock(g);
                    }
                    cpu->cntv_cval = new_cval;
                    uint64_t due = new_cval + cpu->cntvoff;
                    cpu->timer_due = due;
                    if (due && due < __atomic_load_n(&m->kicker_next_wake, __ATOMIC_RELAXED)) hv_kicker_wake(m);
                    if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
                    return cpu->helper_ret;
                }
            }
            return 0;
        }
        /* CNTV_CTL_EL0 (S3_3_C14_C3_1): zero-NEON fast path when disabling/masking or arming in the future. */
        if (reg == (3u << 14 | 3u << 11 | 14u << 7 | 3u << 3 | 1u)) {
            if (cpu->el == 0 && !((cpu->cntkctl_el1 >> 8) & 1u)) return 0;
            uint64_t now = fast_host_now();
            if (now == ~0ull || (cpu->cntp_ctl & 1u) || !p->vtimer_level) return 0;
            uint64_t nv = xt & 3u;
            int want_level = (nv & 1u) && !(nv & 2u) && (now - cpu->cntvoff) >= cpu->cntv_cval;
            if (want_level) return 0; /* asserting timer IRQ: let full helper run */
            uint64_t due = ((nv & 1u) && !(nv & 2u)) ? (cpu->cntv_cval + cpu->cntvoff) : 0;
            if (!__atomic_load_n(p->vtimer_level, __ATOMIC_RELAXED)) {
                cpu->cntv_ctl = nv;
                cpu->timer_due = due;
                if (due && due < __atomic_load_n(&m->kicker_next_wake, __ATOMIC_RELAXED)) hv_kicker_wake(m);
                if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
                return cpu->helper_ret;
            }
            HvGic *g = m->gic;
            if (g && cpu->index < HV_MAX_CPUS) {
                int c = (int)cpu->index;
                HvGicCpu *k = &g->cpu[c];
                hv_gic_cpu_lock(k);
                if (atomic_load_explicit(&k->spi_pending_cnt, memory_order_acquire) == 0) {
                    k->level[27] = 0; /* HV_PPI_VTIMER */
                    fast_gic_update_local_self(g, cpu, c);
                    hv_gic_cpu_unlock(k);
                } else {
                    hv_gic_cpu_unlock(k);
                    hv_gic_dist_lock(g);
                    hv_gic_cpu_lock(k);
                    k->level[27] = 0;
                    fast_gic_update_full_self(g, cpu, c);
                    hv_gic_cpu_unlock(k);
                    hv_gic_dist_unlock(g);
                }
                cpu->cntv_ctl = nv;
                cpu->timer_due = due;
                if (due && due < __atomic_load_n(&m->kicker_next_wake, __ATOMIC_RELAXED)) hv_kicker_wake(m);
                if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
                return cpu->helper_ret;
            }
            return 0;
        }
        if (cpu->el == 0) return 0;
        /* ICC_EOIR1_EL1 (S3_0_C12_C12_1) / ICC_EOIR0_EL1 (S3_0_C12_C8_1) for local SGI/PPIs and self-routed SPIs. */
        if (reg == (3u << 14 | 0u << 11 | 12u << 7 | 12u << 3 | 1u) ||
            reg == (3u << 14 | 0u << 11 | 12u << 7 | 8u << 3 | 1u)) {
            HvGic *g = m->gic;
            uint32_t intid = (uint32_t)(xt & 0xffffffu);
            if (!g || cpu->index >= HV_MAX_CPUS || intid >= HV_GIC_NUM_IRQS) return 0;
            int c = (int)cpu->index;
            HvGicCpu *k = &g->cpu[c];
            if (intid < 32u) {
                hv_gic_cpu_lock(k);
                if (atomic_load_explicit(&k->spi_pending_cnt, memory_order_acquire) == 0) {
                    if (k->depth) k->depth--;
                    if (!(k->icc_ctlr & 2u)) k->active[intid] = 0;
                    fast_gic_update_local_self(g, cpu, c);
                    hv_gic_cpu_unlock(k);
                    if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
                    return cpu->helper_ret;
                }
                hv_gic_cpu_unlock(k);
            }
            hv_gic_dist_lock(g);
            if (intid >= 32u && fast_gic_target_of(g, (int)intid) != c) {
                hv_gic_dist_unlock(g);
                return 0; /* SPI routed to another CPU: let full helper wake target */
            }
            hv_gic_cpu_lock(k);
            if (k->depth) k->depth--;
            if (!(k->icc_ctlr & 2u)) {
                if (intid < 32u) k->active[intid] = 0;
                else {
                    g->active[intid] = 0;
                    fast_gic_sync_spi_count(g, (int)intid);
                }
            }
            fast_gic_update_full_self(g, cpu, c);
            hv_gic_cpu_unlock(k);
            hv_gic_dist_unlock(g);
            if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
            return cpu->helper_ret;
        }
        /* ICC_PMR_EL1 (S3_0_C4_C6_0): zero-NEON GIC priority mask write (local + SPI pending). */
        if (reg == (3u << 14 | 0u << 11 | 4u << 7 | 6u << 3 | 0u)) {
            HvGic *g = m->gic;
            if (!g || cpu->index >= HV_MAX_CPUS) return 0;
            int c = (int)cpu->index;
            HvGicCpu *k = &g->cpu[c];
            hv_gic_cpu_lock(k);
            if (atomic_load_explicit(&k->spi_pending_cnt, memory_order_acquire) == 0) {
                k->pmr = xt & 0xffu;
                fast_gic_update_local_self(g, cpu, c);
                hv_gic_cpu_unlock(k);
            } else {
                hv_gic_cpu_unlock(k);
                hv_gic_dist_lock(g);
                hv_gic_cpu_lock(k);
                k->pmr = xt & 0xffu;
                fast_gic_update_full_self(g, cpu, c);
                hv_gic_cpu_unlock(k);
                hv_gic_dist_unlock(g);
            }
            if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
            return cpu->helper_ret;
        }
        /* ICC_SGI1R_EL1 / ICC_ASGI1R_EL1 / ICC_SGI0R_EL1: zero-NEON fast path for single or multi-target SGIs
           including lock-free ulock wakeup of sleeping WFI targets (when no target has a pending SPI). */
        if (reg == (3u << 14 | 0u << 11 | 12u << 7 | 11u << 3 | 5u) ||
            reg == (3u << 14 | 0u << 11 | 12u << 7 | 11u << 3 | 6u) ||
            reg == (3u << 14 | 0u << 11 | 12u << 7 | 11u << 3 | 7u)) {
            HvGic *g = m->gic;
            if (!g) return 0;
            int intid = (int)((xt >> 24) & 0xfu);
            int irm = (int)((xt >> 40) & 1u);
            uint64_t aff = ((xt >> 16) & 0xffu) | (((xt >> 32) & 0xffu) << 8) | (((xt >> 48) & 0xffu) << 16);
            uint32_t rs = (uint32_t)((xt >> 44) & 0xfu);
            int nc = m->ncpus < HV_MAX_CPUS ? m->ncpus : HV_MAX_CPUS;
            int c = (int)cpu->index;
            uint32_t hit_mask = 0;
            for (int t = 0; t < nc; t++) {
                uint64_t mp = m->cpus[t] ? (m->cpus[t]->mpidr & 0xffffffull) : (uint64_t)t;
                int hit = irm ? t != c : (aff == (mp >> 8) && rs == ((mp & 0xffu) >> 4) && ((xt >> (mp & 0xfu)) & 1u));
                if (hit) hit_mask |= 1u << t;
            }
            if (!hit_mask) {
                if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
                return cpu->helper_ret;
            }
            for (uint32_t bm = hit_mask; bm; bm &= bm - 1u) {
                int t = __builtin_ctz(bm);
                HvCpu *target = m->cpus[t];
                if (!target || !target->pc_state || __atomic_load_n(&target->off, __ATOMIC_ACQUIRE) ||
                    atomic_load_explicit(&g->cpu[t].spi_pending_cnt, memory_order_acquire) != 0)
                    return 0;
            }
            for (uint32_t bm = hit_mask; bm; bm &= bm - 1u) {
                int t = __builtin_ctz(bm);
                HvCpu *target = m->cpus[t];
                HvPerCpu *tp = target->pc_state;
                HvGicCpu *tk = &g->cpu[t];
                hv_gic_cpu_lock(tk);
                if (atomic_load_explicit(&tk->spi_pending_cnt, memory_order_acquire) != 0) {
                    hv_gic_cpu_unlock(tk);
                    return 0; /* re-latching SGI in full helper is idempotent */
                }
                tk->latch[intid] = 1;
                int hi = fast_gic_hppi_local(g, t);
                int grp = hi != 1023 ? tk->group[hi] : -1;
                int irq = grp == 1, fiq = grp == 0;
                __atomic_store_n(&tp->irq_line, irq, __ATOMIC_RELAXED);
                __atomic_store_n(&tp->fiq_line, fiq, __ATOMIC_RELAXED);
                if (irq || fiq) {
                    if (!__atomic_load_n(&target->exit_req, __ATOMIC_SEQ_CST))
                        __atomic_store_n(&target->exit_req, 1, __ATOMIC_SEQ_CST);
                    __asm__ volatile("sev" ::: "memory");
                    __atomic_store_n(&tp->wake_pending, 1u, __ATOMIC_SEQ_CST);
                    if (__builtin_expect(__atomic_load_n(&tp->sleeping, __ATOMIC_SEQ_CST), 0))
                        __ulock_wake(1u | 0x100u | 0x01000000u, &tp->wake_pending, 0);
                    if (m->stats_interval) m->stats.kick_src[1]++;
                }
                hv_gic_cpu_unlock(tk);
            }
            if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
            return cpu->helper_ret;
        }
        /* TTBR0_EL1 (S3_0_C2_C0_0): process switch without saving/restoring NEON q0..q31. */
        if (reg != (3u << 14 | 0u << 11 | 2u << 7 | 0u << 3 | 0u)) return 0;
        if (hv_knob[HV_K_SHAREDKEEP] >= 2 || hv_knob[HV_K_NOSTASH] ||
            current_asid(cpu) < 0 || m->watch_va || m->watch_pa ||
            __atomic_load_n(&cpu->next_ret_cid, __ATOMIC_RELAXED) >= 0xeff0u || cpu->next_cid >= 0xeff0u)
            return 0;
        uint64_t v = xt;
        uint64_t old = cpu->ttbr0_el1;
        if (old != v) {
            int win_done = 0;
            if (hv_knob[HV_K_EL0WINDOW]) {
                uint64_t tmp_a = 0;
                int new_is_real = granule_bits((cpu->tcr_el1 >> 14) & 3, 0) == 14
                                ? (user_l2_table(cpu, v, &tmp_a) != 0) : (v != 0);
                if (!hv_window_switch_fast(cpu, v, new_is_real)) return 0;
                win_done = 1;
            }
            uint64_t now = fast_host_now();
            if (now != ~0ull) cpu->ttbr0_changed_at = now;
            tlb_switch_user_impl(cpu, old, v, win_done);
            hv_ijc_switch(cpu);
        }
        if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
        return cpu->helper_ret;
    }
    if (op == HV_OP_SYS) {
        uint32_t insn = info->insn;
        uint32_t op1 = (insn >> 16) & 7u, crn = (insn >> 12) & 0xfu, crm = (insn >> 8) & 0xfu, op2 = (insn >> 5) & 7u;
        /* DC ZVA (S1_3_C7_C4_1): refill writable TLB entry and execute host dc zva without NEON save. */
        if (crn == 7 && crm == 4 && op1 == 3 && op2 == 1) {
            if (cpu->el == 0 && !((cpu->sctlr_el1 >> 14) & 1u)) return 0; /* SCTLR.DZE */
            if (m->watch_va || m->watch_pa) return 0;
            uint64_t va = xt & ~63ull;
            uint32_t table = (uint32_t)hv_tlb_table(cpu, (int)cpu->el);
            HvTlbEntry *e = hv_tlb_ent(cpu, (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), (int)table);
            if (!hv_tlb_is_rw(e->tag) || ((va - e->tag) >> HV_TLB_PAGE_BITS) != 0) {
                if (hv_tlb_refill(cpu, va, 1u | (table << 1) | (63u << 3) | (1u << 10)) != 0) return 0;
                if (!hv_tlb_is_rw(e->tag) || ((va - e->tag) >> HV_TLB_PAGE_BITS) != 0) return 0;
            }
            void *host = (void *)(uintptr_t)(va + (uint64_t)e->addend);
            __asm__ volatile("dc zva, %0" : : "r"(host) : "memory");
            if (m->stats_interval) m->stats.helper[HV_OP_SYS]++;
            return cpu->helper_ret;
        }
        if (cpu->el == 0) return 0;
        if (crn == 7 && crm == 8 && op1 == 0 && op2 <= 3) { /* AT S1E1R, S1E1W, S1E0R, S1E0W */
            HvWalk w;
            mmu_walk(cpu, xt, (op2 & 1) ? HV_ACC_WRITE : HV_ACC_READ, op2 >= 2 ? 0 : 1, &w, hv_knob[HV_K_WALKCACHE]);
            if (w.fsc) cpu->par_el1 = 1 | (uint64_t)w.fsc << 1 | (uint64_t)w.s1ptw << 9 | 1ull << 11;
            else cpu->par_el1 = (w.pa & 0x0000fffffffff000ull) | (uint64_t)w.attr << 56 | 3u << 7;
            if (m->stats_interval) m->stats.helper[HV_OP_SYS]++;
            return cpu->helper_ret;
        }
        /* Fast single-page TLBI VAE1/VAAE1/VALE1/VAALE1 + IS variants (all-ASID op2==3/7 gated to kernel so ijc_drop_va never calls memset). */
        if (crn == 8 && op1 == 0 && (crm == 1 || crm == 3 || crm == 7) && (op2 == 1 || op2 == 3 || op2 == 5 || op2 == 7)) {
            uint64_t va = (uint64_t)((int64_t)((xt & 0xfffffffffffull) << 20) >> 8);
            int kernel = (int)((va >> 55) & 1);
            int all_asids = (op2 == 3 || op2 == 7);
            if (all_asids && !kernel) return 0;
            int asid = all_asids ? -1 : (int)(xt >> 48);
            if (!kernel && hv_knob[HV_K_EL0WINDOW] && !hv_window_try_drop_fast(cpu, va, 1, asid)) return 0;
            if (kernel && hv_knob[HV_K_EL1WINDOW] && !hv_kwindow_try_drop_fast(cpu, va, 1)) return 0;
            /* If TLBI hits the page currently executing, or ret_salt is about to wrap (which calls memset), fall back. */
            if ((va & 0x00ffffffffffc000ull) == (info->pc & 0x00ffffffffffc000ull)) return 0;
            if ((kernel ? (cpu->ret_salt[1].v >> 48) : __atomic_load_n(&cpu->next_ret_cid, __ATOMIC_RELAXED)) >= 0xeff0u) return 0;
            if (!kernel && cpu->pc_state && cpu->pc_state->shared_ijc_cid &&
                (((va & 0x00ffffffffffffffull) - SHARED_LO) >> 25) < SHARED_CHUNKS &&
                ucode_has(cpu->pc_state, cpu->pc_state->shared_ijc_cid, va))
                return 0;
            int leaf = (op2 == 5 || op2 == 7);
            if ((crm == 1 || crm == 3) && m->ncpus > 1) {
                for (int i = 0; i < m->ncpus; i++) {
                    HvCpu *c = m->cpus[i];
                    if (!c || c == cpu) continue;
                    int r = 0;
                    for (int t = 0; t < 4 && (r = tlbi_drop_remote_va_leaf_impl(c, va, asid, leaf, 0)) == 0; t++)
                        for (int s = 0; s < 64; s++) __asm__ volatile("yield");
                    if (r != 1) return 0; /* rare race or fallback: let full hv_helper post and wait */
                }
                /* Re-check after clearing remote TLB slots so any concurrent fault that mapped va is caught. */
                if (!kernel && hv_knob[HV_K_EL0WINDOW] && !hv_window_try_drop_fast(cpu, va, 1, asid)) return 0;
                if (kernel && hv_knob[HV_K_EL1WINDOW] && !hv_kwindow_try_drop_fast(cpu, va, 1)) return 0;
            }
            tlb_flush_va_page_leaf_impl(cpu, va, asid, leaf, 0);
            m->stats.tlb_flushes++;
            if (m->stats_interval) m->stats.helper[HV_OP_SYS]++;
            return cpu->helper_ret;
        }
        /* Fast range TLBI RVAE1/RVAAE1/RVALE1/RVAALE1 + IS variants (up to 256 pages; all-ASID op2==3/7 gated to kernel). */
        if (crn == 8 && op1 == 0 && (crm == 2 || crm == 5 || crm == 6) && (op2 == 1 || op2 == 3 || op2 == 5 || op2 == 7)) {
            uint32_t tg = (uint32_t)((xt >> 46) & 3u);
            int shift = tg == 1 ? 12 : tg == 2 ? 14 : tg == 3 ? 16 : 0;
            if (!shift) return 0;
            uint64_t pages = (((xt >> 39) & 31u) + 1u) << (5u * ((xt >> 44) & 3u) + 1u);
            uint64_t len = pages << shift;
            if (len > (256ull << HV_TLB_PAGE_BITS)) return 0;
            uint64_t va = (uint64_t)((int64_t)((xt & 0x1fffffffffull) << (64 - 37)) >> (64 - 37 - shift));
            int kernel = (int)((va >> 55) & 1);
            int all_asids = (op2 == 3 || op2 == 7);
            if (all_asids && !kernel) return 0;
            int asid = all_asids ? -1 : (int)(xt >> 48);
            if (!kernel && hv_knob[HV_K_EL0WINDOW] && !hv_window_try_drop_fast(cpu, va, len, asid)) return 0;
            if (kernel && hv_knob[HV_K_EL1WINDOW] && !hv_kwindow_try_drop_fast(cpu, va, len)) return 0;
            uint64_t pc_page = info->pc & 0x00ffffffffffc000ull;
            uint64_t first = va & 0x00ffffffffffc000ull;
            uint64_t end = (va + len - 1) & 0x00ffffffffffc000ull;
            if (pc_page >= first && pc_page <= end) return 0;
            if ((kernel ? (cpu->ret_salt[1].v >> 48) : __atomic_load_n(&cpu->next_ret_cid, __ATOMIC_RELAXED)) >= 0xeff0u) return 0;
            if (!kernel && cpu->pc_state && cpu->pc_state->shared_ijc_cid &&
                first < SHARED_LO + ((uint64_t)SHARED_CHUNKS << 25) && end >= SHARED_LO) {
                uint64_t c0 = first > SHARED_LO ? (first - SHARED_LO) >> 25 : 0;
                uint64_t c1 = (end - SHARED_LO) >> 25;
                if (c1 >= SHARED_CHUNKS) c1 = SHARED_CHUNKS - 1;
                for (uint64_t c = c0; c <= c1; c++)
                    if ((cpu->pc_state->shared_ijc_cached[c >> 6] >> (c & 63)) & 1u) return 0;
            }
            int leaf = (op2 == 5 || op2 == 7);
            uint64_t npages = (((va + len) - (va & ~PAGE_MASK)) + PAGE_MASK) >> HV_TLB_PAGE_BITS;
            if ((crm == 2 || crm == 5) && m->ncpus > 1) {
                for (int i = 0; i < m->ncpus; i++) {
                    HvCpu *c = m->cpus[i];
                    if (!c || c == cpu) continue;
                    int r = 0;
                    for (int t = 0; t < 4 && (r = tlbi_drop_remote_range_leaf_impl(c, va & ~PAGE_MASK, npages, asid, leaf, 0)) == 0; t++)
                        for (int s = 0; s < 64; s++) __asm__ volatile("yield");
                    if (r != 1) return 0;
                }
                if (!kernel && hv_knob[HV_K_EL0WINDOW] && !hv_window_try_drop_fast(cpu, va, len, asid)) return 0;
                if (kernel && hv_knob[HV_K_EL1WINDOW] && !hv_kwindow_try_drop_fast(cpu, va, len)) return 0;
            }
            tlb_flush_va_range_impl(cpu, va, len, asid, leaf, 0);
            m->stats.tlb_flushes++;
            if (m->stats_interval) m->stats.helper[HV_OP_SYS]++;
            return cpu->helper_ret;
        }
        /* Fast TLBI ASIDE1 / ASIDE1IS / ASIDE1OS (op2 == 2): zero-NEON, zero-syscall path when no
           pool window needs unmapping and all remote CPUs accept hv_tlbi_drop_remote_asid lock-free. */
        if (crn == 8 && op1 == 0 && (crm == 1 || crm == 3 || crm == 7) && op2 == 2) {
            int cur = current_asid(cpu);
            uint32_t rcid = __atomic_load_n(&cpu->next_ret_cid, __ATOMIC_RELAXED);
            if (cur < 0 || !((info->pc >> 55) & 1) ||
                cpu->next_cid == 0 || cpu->next_cid >= 0xeff0u || rcid == 0 || rcid >= 0xeff0u)
                return 0;
            uint16_t asid = (uint16_t)(xt >> 48);
            if (hv_knob[HV_K_EL0WINDOW]) {
                if (hv_window_has_stale_asid_fast(cpu, (int)asid, 0)) return 0;
                if (m->swin && cur == (int)asid) return 0;
            }
            if ((crm == 1 || crm == 3) && m->ncpus > 1) {
                for (int i = 0; i < m->ncpus; i++) {
                    HvCpu *c = m->cpus[i];
                    if (!c || c == cpu) continue;
                    int r = 0;
                    for (int t = 0; t < 4 && (r = hv_tlbi_drop_remote_asid(c, asid)) == 0; t++)
                        for (int s = 0; s < 64; s++) __asm__ volatile("yield");
                    if (r != 1) return 0;
                }
                if (hv_knob[HV_K_EL0WINDOW] && hv_window_has_stale_asid_fast(cpu, (int)asid, 0)) return 0;
            }
            tlb_flush_asid_impl(cpu, asid, 0);
            m->stats.reset_why[1]++;
            if (m->stats_interval) m->stats.ijc_reset_kind[2]++;
            hv_ijc_drop_asid(cpu, asid);
            if (m->stats_interval) m->stats.helper[HV_OP_SYS]++;
            return cpu->helper_ret;
        }
        /* Fast post-TTBR0 local TLBI VMALLE1 (HV_SWITCH_FLUSH >= 4) when executing in kernel EL1:
           zero-NEON, zero-syscall, zero-dispatcher-exit user SW-TLB flush while preserving kernel state
           and all warm EL0 process windows (1-in-64 falls through to hv_tlb_check_kernel). */
        if (crn == 8 && op1 == 0 && crm == 7 && op2 == 0 && hv_knob[HV_K_SWITCHFLUSH] >= 4 &&
            ((info->pc >> 55) & 1) && cpu->nuser_fills <= HV_USER_FILLS && cpu->nshared_fills <= HV_SHARED_FILLS) {
            int asid = current_asid(cpu);
            uint64_t now = fast_host_now();
            if (asid >= 0 && now != ~0ull) {
                uint64_t since_switch = now - cpu->ttbr0_changed_at;
                int late = 0;
                if (since_switch >= 4800 && since_switch < 48000) {
                    for (int i = 0; i < 16; i++)
                        if (__atomic_load_n(&m->switch_flush_pc[i], __ATOMIC_RELAXED) == info->pc) late = 1;
                }
                if (since_switch < 4800 || late) {
                    if (since_switch < 4800) {
                        int known = 0;
                        for (int i = 0; i < 16 && !known; i++) {
                            uint64_t have = __atomic_load_n(&m->switch_flush_pc[i], __ATOMIC_RELAXED), zero = 0;
                            if (have == info->pc) known = 1;
                            else if (!have && __atomic_compare_exchange_n(&m->switch_flush_pc[i], &zero, info->pc, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) known = 1;
                        }
                    }
                    static _Thread_local uint32_t fast_sw_nth;
                    if ((hv_knob[HV_K_SWITCHFLUSH] < 5 || (fast_sw_nth++ & 63) != 0) &&
                        (!hv_knob[HV_K_EL0WINDOW] || !hv_window_has_stale_asid_fast(cpu, asid, cpu->ttbr0_el1))) {
                        m->stats.flush_why[0]++;
                        if (m->stats_interval) m->stats.flush_skipped++, m->stats.flush_skipped_late += (uint64_t)late;
                        tlb_flush_user_slots_impl(cpu, 1);
                        if (m->stats_interval) m->stats.helper[HV_OP_SYS]++;
                        return cpu->helper_ret;
                    }
                }
            }
        }
        return 0;
    }
    if (m->no_fast_resume) return 0;
    static const uint64_t extra_mask = (1ull << 22) | (1ull << 23) | (1ull << 12) | (1ull << 24) | (1ull << 25);
    if (op == HV_OP_EXCEPTION) {
        uint32_t insn = info->insn;
        if (((insn >> 21) & 7u) != 0 || (insn & 3u) != 1) return 0; /* only SVC; HVC/BRK/SMC use full helper */
        if (m->stats_interval) m->stats.helper[HV_OP_EXCEPTION]++;
        m->stats.exceptions++;
        uint32_t imm16 = (insn >> 5) & 0xffffu;
        uint32_t esr = (HV_EC_SVC64 << 26) | (1u << 25) | imm16;
        uint64_t ret = info->pc + 4;
        uint64_t spsr = (cpu->nzcv & 0xf0000000ull) | (cpu->daif & HV_PSTATE_DAIF) |
                        (cpu->pstate_extra & extra_mask) | ((uint64_t)cpu->el << 2) | (cpu->el ? cpu->spsel : 0);
        uint32_t k = m->stats.nelchg++ & 15u;
        m->stats.elchg[k].from = ret;
        m->stats.elchg[k].spsr = spsr;
        m->stats.elchg[k].kind = HV_EXC_SYNC;
        m->stats.elchg[k].el = cpu->el;
        m->stats.elchg[k].to = esr;
        uint64_t offset = cpu->el == 0 ? 0x400 : cpu->spsel ? 0x200 : 0x000;
        cpu->spsr_el1 = spsr;
        cpu->elr_el1 = ret;
        cpu->esr_el1 = esr;
        if (cpu->el == 0 || cpu->spsel == 0) cpu->sp_el0 = cpu->sp;
        else cpu->sp_el1 = cpu->sp;
        cpu->el = 1;
        cpu->spsel = 1;
        cpu->sp = cpu->sp_el1;
        cpu->daif = HV_PSTATE_DAIF;
        uint64_t extra = cpu->pstate_extra;
        if (!((cpu->sctlr_el1 >> 23) & 1)) extra |= HV_PSTATE_PAN;
        extra &= ~(1ull << 12);
        if ((cpu->sctlr_el1 >> 44) & 1) extra |= 1ull << 12;
        cpu->pstate_extra = extra;
        cpu->excl_addr = ~0ull;
        cpu->pc = (cpu->vbar_el1 & ~0x7ffull) + offset;
        cpu->exit_reason = HV_EXIT_EXCEPTION;
    } else if (op == HV_OP_ERET) {
        if (m->stats_interval) m->stats.helper[HV_OP_ERET]++;
        uint32_t k = m->stats.nelchg++ & 15u;
        m->stats.elchg[k].from = info->pc;
        m->stats.elchg[k].to = cpu->elr_el1;
        m->stats.elchg[k].spsr = cpu->spsr_el1;
        m->stats.elchg[k].kind = 9;
        m->stats.elchg[k].el = cpu->el;
        uint64_t spsr = cpu->spsr_el1;
        uint32_t mode = (uint32_t)(spsr & 0x1fu);
        uint32_t el = (mode >> 2) & 3u;
        if ((mode & 0x10u) || el > 1u) el = 1u;
        cpu->pc = cpu->elr_el1;
        cpu->nzcv = spsr & 0xf0000000ull;
        cpu->daif = spsr & HV_PSTATE_DAIF;
        cpu->pstate_extra = spsr & extra_mask;
        if (cpu->el == 0 || cpu->spsel == 0) cpu->sp_el0 = cpu->sp;
        else cpu->sp_el1 = cpu->sp;
        cpu->el = el;
        cpu->spsel = el ? (mode & 1u) : 0u;
        cpu->sp = cpu->spsel ? cpu->sp_el1 : cpu->sp_el0;
        cpu->excl_addr = ~0ull;
        cpu->exit_reason = HV_EXIT_BRANCH;
    } else {
        return 0;
    }
    if (cpu->pc == m->stop_pc || cpu->pc == m->stop_pc2) {
        if (m->stats_interval) m->stats.fr_fail[0]++;
        return 2;
    }
    if (__atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED) || __atomic_load_n(&m->flush_pending, __ATOMIC_RELAXED) ||
        __atomic_load_n(&m->stw_active, __ATOMIC_RELAXED)) {
        if (m->stats_interval) m->stats.fr_fail[1]++;
        return 2;
    }
    int fiq = __atomic_load_n(&p->fiq_line, __ATOMIC_RELAXED) && !(cpu->daif & HV_PSTATE_F);
    int irq = !fiq && __atomic_load_n(&p->irq_line, __ATOMIC_RELAXED) && !(cpu->daif & HV_PSTATE_I);
    if (fiq || irq) {
        uint32_t type = fiq ? HV_EXC_FIQ : HV_EXC_IRQ;
        uint64_t offset = cpu->el == 0 ? 0x400 : cpu->spsel ? 0x200 : 0x000;
        uint64_t vec = (cpu->vbar_el1 & ~0x7ffull) + offset + (uint64_t)type * 0x80;
        uint64_t new_extra = 0;
        uint32_t tflags = fast_exc_target_flags(cpu, &new_extra);
        void *code = fast_ijc_lookup_el1(cpu, vec, tflags);
        if (!code) {
            if (m->stats_interval) m->stats.fr_fail[2]++;
            return 2;
        }
        uint64_t spsr = (cpu->nzcv & 0xf0000000ull) | (cpu->daif & HV_PSTATE_DAIF) |
                        (cpu->pstate_extra & extra_mask) | ((uint64_t)cpu->el << 2) | (cpu->el ? cpu->spsel : 0);
        uint64_t ret_pc = cpu->pc;
        m->stats.interrupts++;
        uint32_t k = m->stats.nelchg++ & 15u;
        m->stats.elchg[k].from = ret_pc;
        m->stats.elchg[k].spsr = spsr;
        m->stats.elchg[k].kind = type;
        m->stats.elchg[k].el = cpu->el;
        m->stats.elchg[k].to = 0;
        cpu->spsr_el1 = spsr;
        cpu->elr_el1 = ret_pc;
        if (cpu->el == 0 || cpu->spsel == 0) cpu->sp_el0 = cpu->sp;
        else cpu->sp_el1 = cpu->sp;
        cpu->el = 1;
        cpu->spsel = 1;
        cpu->sp = cpu->sp_el1;
        cpu->daif = HV_PSTATE_DAIF;
        cpu->pstate_extra = new_extra;
        cpu->excl_addr = ~0ull;
        cpu->pc = vec;
        cpu->exit_reason = HV_EXIT_BRANCH;
        uintptr_t target = (uintptr_t)code;
        uint64_t pub = __atomic_load_n(&m->jit_pub_seq, __ATOMIC_ACQUIRE);
        if (p->seen_pub_seq != pub) {
            p->seen_pub_seq = pub;
            target |= 1u;
        }
        if (m->stats_interval) m->stats.fast_resumes++;
        return (uint64_t)target;
    }
    if (cpu->timer_due && ((cpu->cntv_ctl & 3) == 1) && (!(cpu->daif & HV_PSTATE_I) || !(cpu->daif & HV_PSTATE_F)) && fast_host_now() >= cpu->timer_due) {
        /* Force run_loop to service m->tick immediately instead of waiting for since_tick == 64. */
        __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_RELAXED);
        if (m->stats_interval) m->stats.fr_fail[3]++;
        return 2;
    }
    uint32_t flags = cpu->el ? HV_BLOCK_EL1 : 0u;
    if (cpu->el && cpu->spsel) flags |= HV_BLOCK_SPX;
    if (cpu->el && (cpu->pstate_extra & HV_PSTATE_PAN)) flags |= HV_BLOCK_PAN;
    uint32_t fpen = (uint32_t)((cpu->cpacr_el1 >> 20) & 3u);
    if (fpen == 0 || fpen == 2 || (fpen == 1 && cpu->el == 0)) flags |= HV_BLOCK_FPOFF;
    int kernel = (flags & HV_BLOCK_EL1) != 0;
    uint64_t va = cpu->pc;
    if ((int)((va >> 55) & 1) != kernel || (va & 3u)) return 2;
    uint64_t *tab = p->ijc + (size_t)(flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8);
    void *code = NULL;
    if (!kernel && cpu->ijc_shared_salt && (va - 0x180000000ull) < (8ull << 30)) {
        uint64_t stag = va ^ cpu->ijc_shared_salt;
        uint64_t *sent = tab + (size_t)hv_ijc_index(stag) * 2;
        if (sent[0] == stag) code = (void *)(uintptr_t)sent[1];
        else if (sent[2] == stag) code = (void *)(uintptr_t)sent[3];
    }
    if (!code) {
        uint64_t tag = va ^ cpu->ijc_salt[kernel];
        uint64_t *ent = tab + (size_t)hv_ijc_index(tag) * 2;
        code = ent[0] == tag ? (void *)(uintptr_t)ent[1] : ent[2] == tag ? (void *)(uintptr_t)ent[3] : NULL;
    }
    if (!code && m->aot) {
        code = hv_aot_ijc_resolve_fast(cpu, va, flags);
    }
    if (code && m->aot) {
        uint64_t v = (uint64_t)(uintptr_t)code;
        cpu->aot_slide = (uint64_t)(((int64_t)v >> 44) << HV_TLB_PAGE_BITS);
        code = (void *)(uintptr_t)(v & 0x00000fffffffffffull);
    }
    if (!code) {
        HvBlock *b = ijc_resolve_block(cpu, va, flags);
        if (b) code = (void *)b->code;
    }
    if (code) {
        uintptr_t target = (uintptr_t)code;
        uint64_t pub = __atomic_load_n(&m->jit_pub_seq, __ATOMIC_ACQUIRE);
        if (p->seen_pub_seq != pub) {
            p->seen_pub_seq = pub;
            target |= 1u;
        }
        cpu->exit_reason = HV_EXIT_BRANCH;
        if (m->stats_interval) m->stats.fast_resumes++;
        return (uint64_t)target;
    }
    if (m->stats_interval) m->stats.fr_fail[4]++;
    return 2;
}

/* Zero-NEON fast guest Data Abort directly from hv_tlb_refill (compiled with -mgeneral-regs-only,
   zero libc calls). Resolves the EL1 exception vector in IJC before mutating any HvCpu state:
   returns 0 to fall back untouched to full hv_helper, or target code address (bit 0 = ISB). */
HV_PRESERVE_MOST uint64_t hv_fast_dabt(HvCpu *cpu, const void *info_ptr, uint64_t va, uint32_t fault_code) {
    const HvHelperInfo *info = (const HvHelperInfo *)info_ptr;
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    if (!m || !p || !m->chain || m->trace || m->log >= 2 || m->no_fast_resume ||
        cpu->halted || cpu->off || m->watch_va || m->watch_pa || hv_knob[HV_K_PREDSTAT])
        return 0;
    if ((info->op & 0x7fu) != HV_OP_MEM) return 0;
    if (__atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED) ||
        __atomic_load_n(&m->flush_pending, __ATOMIC_RELAXED) ||
        __atomic_load_n(&m->stw_active, __ATOMIC_RELAXED))
        return 0;
    uint64_t offset = cpu->el == 0 ? 0x400 : cpu->spsel ? 0x200 : 0x000;
    uint64_t vec = (cpu->vbar_el1 & ~0x7ffull) + offset;
    uint64_t new_extra = 0;
    uint32_t tflags = fast_exc_target_flags(cpu, &new_extra);
    void *code = fast_ijc_lookup_el1(cpu, vec, tflags);
    if (!code) return 0;
    static const uint64_t extra_mask = (1ull << 22) | (1ull << 23) | (1ull << 12) | (1ull << 24) | (1ull << 25);
    uint32_t fsc = fault_code & 0x3fu;
    uint32_t s1ptw = (fault_code >> 6) & 1u;
    uint32_t write = (info->op >> 8) & 1u;
    uint32_t ec = cpu->el ? HV_EC_DABT_SAME : HV_EC_DABT_LOWER;
    uint32_t iss = fsc | (write << 6) | (s1ptw << 7);
    uint32_t esr = (ec << 26) | (1u << 25) | (iss & 0x1ffffffu);
    uint64_t spsr = (cpu->nzcv & 0xf0000000ull) | (cpu->daif & HV_PSTATE_DAIF) |
                    (cpu->pstate_extra & extra_mask) | ((uint64_t)cpu->el << 2) | (cpu->el ? cpu->spsel : 0);
    m->stats.exceptions++;
    uint32_t k = m->stats.nelchg++ & 15u;
    m->stats.elchg[k].from = info->pc;
    m->stats.elchg[k].spsr = spsr;
    m->stats.elchg[k].kind = HV_EXC_SYNC;
    m->stats.elchg[k].el = cpu->el;
    m->stats.elchg[k].to = esr;
    cpu->spsr_el1 = spsr;
    cpu->elr_el1 = info->pc;
    cpu->esr_el1 = esr;
    cpu->far_el1 = va;
    if (cpu->el == 0 || cpu->spsel == 0) cpu->sp_el0 = cpu->sp;
    else cpu->sp_el1 = cpu->sp;
    cpu->el = 1;
    cpu->spsel = 1;
    cpu->sp = cpu->sp_el1;
    cpu->daif = HV_PSTATE_DAIF;
    cpu->pstate_extra = new_extra;
    cpu->excl_addr = ~0ull;
    cpu->pc = vec;
    cpu->exit_reason = HV_EXIT_BRANCH;
    uintptr_t target = (uintptr_t)code;
    uint64_t pub = __atomic_load_n(&m->jit_pub_seq, __ATOMIC_ACQUIRE);
    if (p->seen_pub_seq != pub) {
        p->seen_pub_seq = pub;
        target |= 1u;
    }
    if (m->stats_interval) m->stats.fast_resumes++;
    return (uint64_t)target;
}

static HvBlock *ijc_resolve_block(HvCpu *cpu, uint64_t va, uint32_t flags) {
    HvMachine *m = cpu->m;
    HvPerCpu *pcs = cpu->pc_state;
    int kernel = (flags & HV_BLOCK_EL1) != 0;
#define FAIL(k) do { if (m->stats_interval) m->stats.light_fail[k]++; return NULL; } while (0)
    if (!m->chain || va == m->stop_pc || va == m->stop_pc2 || (int)((va >> 55) & 1) != kernel || (va & 3)) FAIL(0);
    if (pcs->ijc_keyed_count >= (1u << 17) || pcs->ucode_count + 1 >= (1u << HV_UCODE_BITS) / 2) FAIL(1);
    uint64_t ekey_va = (va & ~(uint64_t)PAGE_MASK) | (uint64_t)kernel;
    HvTlbEntry *e = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 3);
    if (e->tag != hv_exec_key(ekey_va, e->addend)) {
        /* Not in the iTLB (a process switch, or another code page took the slot):
           walk for it here, as hv_tlb_refill does for data. A fault is for the
           dispatcher to take. */
        HvWalk w;
        HvL3Ctx l3ctx;
        walk_begin_group(cpu, va);
        mmu_walk_ctx(cpu, va, HV_ACC_EXEC, kernel, &w, hv_knob[HV_K_WALKCACHE], &l3ctx);
        if (!w.fsc) {
            itlb_fill(cpu, va, kernel, &w);
            if (l3ctx.l3_host) prefill_l3_itlb_neighbors(cpu, va, kernel, &l3ctx);
        }
        walk_end(cpu);
        if (w.fsc || e->tag != hv_exec_key(ekey_va, e->addend)) FAIL(2);
        if (m->stats_interval) m->stats.light_walks++;
    }
    const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
    HvRam *ram = ram_of_host(m, host);
    if (!ram) return NULL;
    uint64_t pa = ram->pa + (uint64_t)(host - ram->host);
    /* This CPU's small cache in front of the block hash first (as the dispatcher's lookup). */
    uint32_t j = (uint32_t)((va >> 2) ^ (va >> 18) ^ ((uint64_t)flags << 13)) & ((1u << HV_JC_BITS) - 1);
    HvBlock *b = pcs->jc[j].va == va ? pcs->jc[j].b : NULL;
    if (!(b && b->pa == pa && b->flags == flags && hv_block_is_live(b))) {
        b = hv_block_find_live(m, hv_block_hash(va, pa, flags), va, pa, flags);
        if (!b) FAIL(3);
#undef FAIL
        if (m->jit.seg_words) pcs->seg_hits[hv_jit_seg_of(m, b->code)]++;
        pcs->jc[j].va = va, pcs->jc[j].b = b;
    }
    if (m->stats_interval) { /* what the fill replaces, as the dispatcher counts it */
        uint64_t *t = pcs->ijc + (size_t)(b->flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8);
        uint64_t salt = cpu->ijc_salt[kernel];
        if (!kernel && cpu->ijc_shared_salt && (va - 0x180000000ull) < (8ull << 30)) {
            uint64_t c = ((b->va & 0x00ffffffffffffffull) - SHARED_LO) >> 25;
            if (c < SHARED_CHUNKS && ((pcs->shared_ijc_avail[c >> 6] >> (c & 63)) & 1u)) salt = cpu->ijc_shared_salt;
        }
        uint64_t tag = b->va ^ salt;
        uint64_t old = t[(size_t)hv_ijc_index(tag) * 2];
        int k = !(old >> 48) ? 0 : (old >> 48) != (tag >> 48) ? 1 : 2;
        if (k == 1) {
            uint32_t c = (uint32_t)(old >> 48);
            if (!(kernel ? (c ^ 0xffff) == cpu->kernel_gen : (c == pcs->shared_ijc_cid || cpu->asid_cid[cpu->cid_asid[c]] == c))) k = 3;
        }
        m->stats.light_kind[k]++;
        m->stats.ijc_light++;
        if (!kernel) m->stats.light_region[(va - 0x180000000ull) < 0x100000000ull ? 0 : 1]++;
    }
    /* Cached only while the TLB still maps it, inside ijc_seq (see hv_ijc_fill_checked). */
    if (!hv_ijc_fill_checked(cpu, b)) return NULL;
    return b;
}

/* ---- user TLB entries kept across process switches (HvTlbStash) ---- */

/* Forget the stashed entries of address space asid (-1: all). Other CPUs call
   this on the target's stashes too, between reading and rechecking its
   walk_seq: saves and restores run inside walk_begin/walk_end, so a TLBI that
   races one of them falls back to waiting for the target. */
static void stash_drop(HvPerCpu *p, int asid) {
    for (int i = 0; i < HV_STASHES; i++) {
        uint64_t t = __atomic_load_n(&p->stash[i].ttbr0, __ATOMIC_SEQ_CST);
        if (t && (asid < 0 || (int)(t >> 48) == asid)) __atomic_add_fetch(&p->stash[i].gen, 1, __ATOMIC_SEQ_CST);
    }
}

/* Forget the stashed entries for va's page in address space asid (-1: all). Other CPUs do this to
   the target's stashes too, under the same walk_seq check as stash_drop; they only ever write tags
   (never an addend), so a restore racing it reads each entry whole or with a tag gone. */
static void stash_drop_va(HvPerCpu *p, uint64_t va, int asid) {
    uint64_t pg = va & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK; /* tagged addresses: by the low 56 bits */
    uint32_t idx = (uint32_t)(pg >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    int tmajor = hv_tlb_tmajor;
    for (int i = 0; i < HV_STASHES; i++) {
        HvTlbStash *s = &p->stash[i];
        uint64_t t = __atomic_load_n(&s->ttbr0, __ATOMIC_SEQ_CST);
        if (!t || (asid >= 0 && (int)(t >> 48) != asid)) continue;
        uint32_t n = __atomic_load_n(&s->n, __ATOMIC_RELAXED);
        if (n > HV_STASH_CAP) n = HV_STASH_CAP;
        for (uint32_t k = 0; k < n; k++) {
            uint16_t code = __atomic_load_n(&s->slot[k], __ATOMIC_RELAXED);
            uint32_t sidx = tmajor ? (code & (HV_TLB_SIZE - 1)) : (code >> 2);
            if (sidx != idx) continue;
            HvTlbEntry *e = &s->ent[k];
            uint64_t tag = __atomic_load_n(&e->tag, __ATOMIC_RELAXED);
            if (hv_tlb_is_none(tag)) continue;
            int table = tmajor ? (code >> HV_TLB_BITS) : (code & 3);
            uint64_t va_pg = (table == 3 ? hv_exec_key(tag, e->addend) : hv_tlb_tag_va(tag)) & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK;
            if (va_pg != pg) continue;
            __atomic_store_n(&e->tag, hv_tlb_none(code), __ATOMIC_RELAXED);
        }
    }
}

/* stash_drop_va for npages pages from va, in one pass. */
static void stash_drop_range(HvPerCpu *p, uint64_t va, uint64_t npages, int asid) {
    uint64_t lo = va & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK, span = npages << HV_TLB_PAGE_BITS;
    uint32_t idx0 = (uint32_t)(lo >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    int filter_idx = npages < HV_TLB_SIZE;
    int tmajor = hv_tlb_tmajor;
    for (int i = 0; i < HV_STASHES; i++) {
        HvTlbStash *s = &p->stash[i];
        uint64_t t = __atomic_load_n(&s->ttbr0, __ATOMIC_SEQ_CST);
        if (!t || (asid >= 0 && (int)(t >> 48) != asid)) continue;
        uint32_t n = __atomic_load_n(&s->n, __ATOMIC_RELAXED);
        if (n > HV_STASH_CAP) n = HV_STASH_CAP;
        for (uint32_t k = 0; k < n; k++) {
            uint16_t code = __atomic_load_n(&s->slot[k], __ATOMIC_RELAXED);
            if (filter_idx) {
                uint32_t sidx = tmajor ? (code & (HV_TLB_SIZE - 1)) : (code >> 2);
                if (((sidx - idx0) & (HV_TLB_SIZE - 1)) >= npages) continue;
            }
            HvTlbEntry *e = &s->ent[k];
            uint64_t tag = __atomic_load_n(&e->tag, __ATOMIC_RELAXED);
            if (hv_tlb_is_none(tag)) continue;
            int table = tmajor ? (code >> HV_TLB_BITS) : (code & 3);
            uint64_t va_pg = (table == 3 ? hv_exec_key(tag, e->addend) : hv_tlb_tag_va(tag)) & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK;
            if (((va_pg - lo) & 0x00ffffffffffffffull) >= span) continue;
            __atomic_store_n(&e->tag, hv_tlb_none(code), __ATOMIC_RELAXED);
        }
    }
}

void hv_tlb_stash_drop(HvCpu *cpu, int asid) {
    if (cpu->pc_state) stash_drop(cpu->pc_state, asid);
}

static int user_entry(const HvTlbEntry *e, int table) {
    if (hv_tlb_is_none(e->tag)) return 0;
    return !((entry_va(e, table) >> 55) & 1);
}

static HvRam *ram_of_host(HvMachine *m, const uint8_t *host) {
    HvRam *mr = m->main_ram;
    if (mr && (uint64_t)(host - mr->host) < mr->size) return mr;
    for (int i = 0; i < m->nram; i++)
        if ((uint64_t)(host - m->ram[i].host) < m->ram[i].size) return &m->ram[i];
    return NULL;
}

/* HV_SWITCH_FLUSH=2 (checking): every entry this CPU holds, in its TLB and in the stashes it would bring back, walked again
   in its own address space. Returns how many no longer match the page tables (a walk fault, or another page), so that
   a whole-TLB flush that is left out would have dropped something the guest expects gone. A cleared access flag alone
   is counted apart (stats) and not as out of date: xnu ages pages with its own TLBIs. */
int hv_tlb_check_all(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    uint64_t ttbr0 = cpu->ttbr0_el1;
    int bad = 0;
    static int told;
    for (int pass = -1; pass < (p ? HV_STASHES : 0); pass++) {
        /* The stash passes walk with cpu->ttbr0_el1 set to the stash's: inside a walk of any page, so another CPU's
           TLBI meanwhile (which reads it for the running ASID, ijc_drop_va) counts as raced and is left to this CPU. */
        if (pass == 0) walk_begin(cpu, HV_WALK_ANY);
        uint32_t n = 4 * HV_TLB_SIZE;
        const HvTlbStash *s = NULL;
        if (pass >= 0) {
            s = &p->stash[pass];
            uint64_t t = __atomic_load_n(&s->ttbr0, __ATOMIC_ACQUIRE);
            if (!t || __atomic_load_n(&s->gen, __ATOMIC_ACQUIRE) != s->saved_gen) continue; /* would not be brought back */
            n = s->n > HV_STASH_CAP ? HV_STASH_CAP : s->n;
            cpu->ttbr0_el1 = t;
        }
        for (uint32_t k = 0; k < n; k++) {
            const HvTlbEntry *e;
            int table;
            if (!s) table = (int)(k / HV_TLB_SIZE), e = hv_tlb_ent(cpu, k % HV_TLB_SIZE, table);
            else table = hv_tlb_tmajor ? s->slot[k] >> HV_TLB_BITS : s->slot[k] & 3, e = &s->ent[k];
            uint64_t tag = e->tag;
            if (hv_tlb_is_none(tag)) continue;
            uint64_t raw = table == 3 ? hv_exec_key(tag, e->addend) : hv_tlb_tag_va(tag);
            int walk_el = table == 3 ? (int)(raw & 1) : (table ? 1 : 0);
            uint64_t va = raw & ~(uint64_t)PAGE_MASK;
            if (s && (va >> 55) & 1) continue; /* stashes hold the user half only */
            HvWalk w;
            mmu_walk(cpu, va, table == 3 ? HV_ACC_EXEC : HV_ACC_READ, walk_el, &w, 0);
            if (m->stats_interval) m->stats.flush_check_entries++;
            const char *why = NULL;
            if (w.fsc >= HV_FSC_ACCESS(0) && w.fsc <= HV_FSC_ACCESS(3)) {
                if (m->stats_interval) m->stats.flush_check_af++;
                continue;
            }
            if (w.fsc >= HV_FSC_PERMISSION(0) && w.fsc <= HV_FSC_PERMISSION(3)) continue; /* PAN or EL: not about where the page is */
            if (w.fsc) why = "no mapping";
            else {
                uint64_t page_pa = w.pa & ~(uint64_t)PAGE_MASK;
                const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
                HvRam *ram = ram_of_host(m, host);
                if (!ram || ram->pa + (uint64_t)(host - ram->host) != page_pa) why = "another page";
            }
            if (why) {
                bad++;
                if (told++ < 16)
                    fprintf(stderr, "hengevm: switch-flush check: %s entry (table %d, va %llx, ttbr0 %llx) is out of date: %s (fsc %x)\n",
                            s ? "stashed" : "live", table, (unsigned long long)va, (unsigned long long)cpu->ttbr0_el1, why, w.fsc);
            }
        }
        cpu->ttbr0_el1 = ttbr0;
    }
    cpu->ttbr0_el1 = ttbr0;
    for (int t = 0; t < 3; t++) {
        uint64_t stag = cpu->sp_tlb[t].tag;
        if (!stag) continue;
        uint64_t va = hv_tlb_tag_va(stag);
        HvWalk w;
        mmu_walk(cpu, va, HV_ACC_WRITE, t ? 1 : 0, &w, 0);
        if (w.fsc && !(w.fsc >= HV_FSC_ACCESS(0) && w.fsc <= HV_FSC_ACCESS(3)) &&
            !(w.fsc >= HV_FSC_PERMISSION(0) && w.fsc <= HV_FSC_PERMISSION(3))) {
            bad++;
        } else if (!w.fsc) {
            const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)cpu->sp_tlb[t].addend);
            HvRam *ram = ram_of_host(m, host);
            if (!ram || ram->pa + (uint64_t)(host - ram->host) != (w.pa & ~(uint64_t)PAGE_MASK)) bad++;
        }
    }
    if (p) walk_end(cpu);
    for (int t = 1; t < 3; t++) {
        uint64_t stag = cpu->sp_tlb[t].tag;
        if (!stag) continue;
        uint64_t va = hv_tlb_tag_va(stag);
        if (!((va >> 55) & 1)) continue;
        HvWalk w;
        mmu_walk(cpu, va, HV_ACC_WRITE, 1, &w, 0);
        if (w.fsc && !(w.fsc >= HV_FSC_ACCESS(0) && w.fsc <= HV_FSC_ACCESS(3)) &&
            !(w.fsc >= HV_FSC_PERMISSION(0) && w.fsc <= HV_FSC_PERMISSION(3))) {
            bad++;
        } else if (!w.fsc) {
            const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)cpu->sp_tlb[t].addend);
            HvRam *ram = ram_of_host(m, host);
            if (!ram || ram->pa + (uint64_t)(host - ram->host) != (w.pa & ~(uint64_t)PAGE_MASK)) bad++;
        }
    }
    if (m->stats_interval) {
        m->stats.flush_checked++;
        if (bad) m->stats.flush_check_bad++;
    }
    return bad;
}

/* HV_SWITCH_FLUSH=5 (checking): walk live kernel TLB entries (tables 1 and 2) against TTBR1 to verify
   that a local TLBI VMALLE1 after a user process switch never leaves a kernel mapping out of date. */
int hv_tlb_check_kernel(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    int bad = 0;
    static int told;
    for (int table = 1; table <= 3; table++) {
        for (uint32_t i = 0; i < HV_TLB_SIZE; i++) {
            const HvTlbEntry *e = hv_tlb_ent(cpu, i, table);
            uint64_t tag = e->tag;
            if (hv_tlb_is_none(tag)) continue;
            uint64_t raw = table == 3 ? hv_exec_key(tag, e->addend) : hv_tlb_tag_va(tag);
            if (!((raw >> 55) & 1)) continue;
            int walk_el = table == 3 ? (int)(raw & 1) : 1;
            uint64_t va = raw & ~(uint64_t)PAGE_MASK;
            HvWalk w;
            mmu_walk(cpu, va, table == 3 ? HV_ACC_EXEC : HV_ACC_READ, walk_el, &w, 0);
            if (m->stats_interval) m->stats.flush_check_entries++;
            const char *why = NULL;
            if (w.fsc >= HV_FSC_ACCESS(0) && w.fsc <= HV_FSC_ACCESS(3)) {
                if (m->stats_interval) m->stats.flush_check_af++;
                continue;
            }
            if (w.fsc >= HV_FSC_PERMISSION(0) && w.fsc <= HV_FSC_PERMISSION(3)) continue;
            if (w.fsc) why = "no mapping";
            else {
                uint64_t page_pa = w.pa & ~(uint64_t)PAGE_MASK;
                const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
                HvRam *ram = ram_of_host(m, host);
                if (!ram || ram->pa + (uint64_t)(host - ram->host) != page_pa) why = "another page";
            }
            if (why) {
                bad++;
                if (told++ < 16)
                    fprintf(stderr, "hengevm: switch-flush kernel check: table %d, va %llx is out of date: %s (fsc %x)\n",
                            table, (unsigned long long)va, why, w.fsc);
            }
        }
    }
    for (int t = 1; t < 3; t++) {
        uint64_t stag = cpu->sp_tlb[t].tag;
        if (!stag) continue;
        uint64_t va = hv_tlb_tag_va(stag);
        if (!((va >> 55) & 1)) continue;
        HvWalk w;
        mmu_walk(cpu, va, HV_ACC_WRITE, 1, &w, 0);
        if (w.fsc && !(w.fsc >= HV_FSC_ACCESS(0) && w.fsc <= HV_FSC_ACCESS(3)) &&
            !(w.fsc >= HV_FSC_PERMISSION(0) && w.fsc <= HV_FSC_PERMISSION(3))) {
            bad++;
        } else if (!w.fsc) {
            const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)cpu->sp_tlb[t].addend);
            HvRam *ram = ram_of_host(m, host);
            if (!ram || ram->pa + (uint64_t)(host - ram->host) != (w.pa & ~(uint64_t)PAGE_MASK)) bad++;
        }
    }
    if (m->stats_interval) {
        m->stats.flush_checked++;
        if (bad) m->stats.flush_check_bad++;
    }
    return bad;
}

/* HV_SHARED_KEEP=1: user entries stay live across a process switch when both address spaces reach them through the
   same page table. xnu nests the dyld shared region: every process's level 2 entries for it point at the same level 3
   tables, so a translation found through one of those tables is the same in every process that shares it. A switch
   compares the old and the new process's level 2 entries over SHARED_CHUNKS 32 MB chunks from SHARED_LO (and the
   level 1 entry's table attributes above them); where they are equal, the entries in that chunk are neither put aside
   nor dropped. Nothing else changes: a TLBI by VA drops the slot whatever its ASID, and one by ASID drops every user
   entry. 16 KB granule with more than a 36-bit user VA only (macOS's); anything else keeps nothing.
   HV_SHARED_KEEP=2 (checking): also walks every live and stashed entry again after one kept switch in 64
   (hv_tlb_check_all), counted as bad in the stats if any no longer matches. */
static int shared_keep_on(void) {
    return hv_knob[HV_K_SHAREDKEEP];
}

/* Level 2 table of address space ttbr0's first 64 GB, or 0; the table attributes on the way in *attrs. */
static uint64_t user_l2_table(HvCpu *cpu, uint64_t ttbr0, uint64_t *attrs) {
    uint64_t tcr = cpu->tcr_el1;
    int inputsize = 64 - (int)(tcr & 63);
    if (granule_bits((tcr >> 14) & 3, 0) != 14 || inputsize < 36 || inputsize > 48 || ((tcr >> 7) & 1)) return 0;
    uint64_t t = ttbr0 & OA_MASK & ~1ull, d;
    *attrs = 0;
    for (int level = inputsize > 47 ? 0 : inputsize > 36 ? 1 : 2; level <= 1; level++) { /* index 0 at each: VAs below 64 GB */
        if (read_desc(cpu->m, t, &d) != 0 || (d & 3) != 3) return 0;
        *attrs = *attrs << 5 | d >> 59;
        t = d & OA_MASK & ~((1ull << 14) - 1);
    }
    return t;
}

/* Valid chunks (bit c: SHARED_LO + c * 32 MB) in ttbr0's level 2 table (for holding across XNU's empty dummy TTBR0).
   When used != NULL, only inspects the chunks currently populated in shared_fills (O(active_chunks) instead of 256). */
static int shared_chunks_valid_used(HvCpu *cpu, uint64_t ttbr0, uint64_t keep[SHARED_CHUNKS / 64], const uint64_t *used) {
    for (uint32_t w = 0; w < SHARED_CHUNKS / 64; w++) keep[w] = 0;
    uint64_t a = 0, t = user_l2_table(cpu, ttbr0, &a);
    if (!t) return 0;
    uint64_t base_off = (SHARED_LO >> 25) * 8ull, span = (uint64_t)SHARED_CHUNKS * 8ull;
    HvRam *r = ram_of(cpu->m, t + base_off);
    if (!r || (t + base_off - r->pa) + span > r->size) return 0;
    const uint64_t *p = (const uint64_t *)(const void *)(r->host + (t + base_off - r->pa));
    uint64_t any = 0;
    for (uint32_t w = 0; w < SHARED_CHUNKS / 64; w++) {
        uint64_t bits = 0;
        const uint64_t *pw = p + w * 64;
        if (used) {
            uint64_t u = used[w];
            while (u) {
                uint32_t b = (uint32_t)__builtin_ctzll(u);
                u &= u - 1;
                if (__atomic_load_n(&pw[b], __ATOMIC_RELAXED) & 1) bits |= 1ull << b;
            }
        } else {
            for (uint32_t b = 0; b < 64; b++)
                if (__atomic_load_n(&pw[b], __ATOMIC_RELAXED) & 1) bits |= 1ull << b;
        }
        keep[w] = bits;
        any |= bits;
    }
    return any != 0;
}

/* Chunks (bit c: SHARED_LO + c * 32 MB) that old and now reach through the same level 2 entry. */
static int shared_chunks_used(HvCpu *cpu, uint64_t old, uint64_t now, uint64_t keep[SHARED_CHUNKS / 64], const uint64_t *used) {
    for (uint32_t w = 0; w < SHARED_CHUNKS / 64; w++) keep[w] = 0;
    uint64_t ao = 0, an = 0, to = user_l2_table(cpu, old, &ao), tn = user_l2_table(cpu, now, &an);
    if (!to || !tn || ao != an) return 0;
    if (to == tn) return shared_chunks_valid_used(cpu, now, keep, used); /* same L2 table (e.g. ProcA -> dummy -> ProcA) */
    uint64_t base_off = (SHARED_LO >> 25) * 8ull, span = (uint64_t)SHARED_CHUNKS * 8ull;
    HvRam *ro = ram_of(cpu->m, to + base_off), *rn = ram_of(cpu->m, tn + base_off);
    if (!ro || !rn || (to + base_off - ro->pa) + span > ro->size || (tn + base_off - rn->pa) + span > rn->size) return 0;
    const uint64_t *po = (const uint64_t *)(const void *)(ro->host + (to + base_off - ro->pa));
    const uint64_t *pn = (const uint64_t *)(const void *)(rn->host + (tn + base_off - rn->pa));
    uint64_t any = 0;
    for (uint32_t w = 0; w < SHARED_CHUNKS / 64; w++) {
        uint64_t bits = 0;
        const uint64_t *ao_w = po + w * 64, *an_w = pn + w * 64;
        if (used) {
            uint64_t u = used[w];
            while (u) {
                uint32_t b = (uint32_t)__builtin_ctzll(u);
                u &= u - 1;
                uint64_t a = __atomic_load_n(&ao_w[b], __ATOMIC_RELAXED);
                uint64_t bv = __atomic_load_n(&an_w[b], __ATOMIC_RELAXED);
                if (a == bv && (a & 1)) bits |= 1ull << b;
            }
        } else {
            for (uint32_t b = 0; b < 64; b++) {
                uint64_t a = __atomic_load_n(&ao_w[b], __ATOMIC_RELAXED);
                uint64_t bv = __atomic_load_n(&an_w[b], __ATOMIC_RELAXED);
                if (a == bv && (a & 1)) bits |= 1ull << b;
            }
        }
        keep[w] = bits;
        any |= bits;
    }
    return any != 0;
}

static int entry_kept(const HvTlbEntry *e, int table, const uint64_t keep[SHARED_CHUNKS / 64]) {
    uint64_t c = ((entry_va(e, table) & 0x00ffffffffffffffull) - SHARED_LO) >> 25;
    return c < SHARED_CHUNKS && (keep[c / 64] >> (c % 64) & 1);
}

int hv_mmu_read_user_l2_desc(HvCpu *cpu, uint64_t ttbr0, uint64_t va_lo, uint32_t chunk, uint64_t *attrs, uint64_t *desc) {
    if (!cpu || !cpu->m || chunk >= SHARED_CHUNKS) return 0;
    uint64_t a = 0, t = user_l2_table(cpu, ttbr0, &a);
    if (!t) return 0;
    uint64_t d = 0;
    if (read_desc(cpu->m, t + ((va_lo >> 25) + chunk) * 8ull, &d) != 0 || (d & 3u) != 3u) return 0;
    *attrs = a;
    *desc = d;
    return 1;
}

int hv_mmu_match_shared_l2(HvCpu *cpu, uint64_t ttbr0, uint64_t va_lo, uint64_t expected_attrs,
                           const uint64_t expected_mask[4], const uint64_t expected_l2[256], uint64_t keep[4]) {
    for (int w = 0; w < 4; w++) keep[w] = 0;
    if (!cpu || !cpu->m) return 0;
    uint64_t a = 0, t = user_l2_table(cpu, ttbr0, &a);
    if (!t || a != expected_attrs) return 0;
    uint64_t base_off = (va_lo >> 25) * 8ull, span = (uint64_t)SHARED_CHUNKS * 8ull;
    HvRam *r = ram_of(cpu->m, t + base_off);
    if (!r || (t + base_off - r->pa) + span > r->size) return 0;
    const uint64_t *p = (const uint64_t *)(const void *)(r->host + (t + base_off - r->pa));
    uint64_t any = 0;
    for (uint32_t w = 0; w < 4; w++) {
        uint64_t u = expected_mask[w], bits = 0;
        while (u) {
            uint32_t b = (uint32_t)__builtin_ctzll(u);
            u &= u - 1;
            uint32_t c = w * 64u + b;
            uint64_t d = __atomic_load_n(&p[c], __ATOMIC_RELAXED);
            if (d == expected_l2[c] && (d & 3u) == 3u) bits |= 1ull << b;
        }
        keep[w] = bits;
        any |= bits;
    }
    return any != 0;
}

/* HV_SHARED_IJC: discover dyld shared-region L2 table entries shared between two distinct address spaces,
   and verify on every process switch that the incoming TTBR0 matches every cached chunk's L2 descriptor
   (O(active_cached_chunks), zero-NEON safe). */
static void shared_ijc_on_switch(HvCpu *cpu, uint64_t old, uint64_t to_l2, uint64_t ao,
                                 uint64_t tn_l2, uint64_t an, const uint64_t *keep) {
    HvPerCpu *p = cpu->pc_state;
    if (!tn_l2) {
        cpu->ijc_shared_salt = 0;
        if (to_l2) p->shared_ijc_seed_ttbr0 = old;
        return;
    }
    uint64_t src_l2 = 0, src_attrs = 0;
    if (to_l2) {
        src_l2 = to_l2;
        src_attrs = ao;
    } else if (p->shared_ijc_seed_ttbr0) {
        src_l2 = user_l2_table(cpu, p->shared_ijc_seed_ttbr0, &src_attrs);
    }
    p->shared_ijc_seed_ttbr0 = 0;
    uint64_t base_off = (SHARED_LO >> 25) * 8ull, span = (uint64_t)SHARED_CHUNKS * 8ull;
    HvRam *rn = ram_of(cpu->m, tn_l2 + base_off);
    if (!rn || (tn_l2 + base_off - rn->pa) + span > rn->size) {
        cpu->ijc_shared_salt = 0;
        return;
    }
    const uint64_t *pn = (const uint64_t *)(const void *)(rn->host + (tn_l2 + base_off - rn->pa));
    if (!p->shared_ijc_cid) {
        if (src_l2 && src_l2 != tn_l2 && src_attrs == an) {
            HvRam *ro = ram_of(cpu->m, src_l2 + base_off);
            if (ro && (src_l2 + base_off - ro->pa) + span <= ro->size) {
                const uint64_t *po = (const uint64_t *)(const void *)(ro->host + (src_l2 + base_off - ro->pa));
                uint32_t found = 0;
                for (uint32_t w = 0; w < 4; w++) {
                    uint64_t bits = 0;
                    for (uint32_t b = 0; b < 64; b++) {
                        uint32_t c = w * 64u + b;
                        uint64_t a = __atomic_load_n(&po[c], __ATOMIC_RELAXED);
                        uint64_t bv = __atomic_load_n(&pn[c], __ATOMIC_RELAXED);
                        if (a == bv && (a & 3u) == 3u) {
                            p->shared_ijc_l2[c] = a;
                            bits |= 1ull << b;
                            found++;
                        }
                    }
                    p->shared_ijc_avail[w] = bits;
                    p->shared_ijc_cached[w] = 0;
                }
                if (found) {
                    uint16_t cid = fresh_cid(cpu);
                    p->shared_ijc_attrs = an;
                    __atomic_store_n(&p->shared_ijc_cid, cid, __ATOMIC_RELEASE);
                    cpu->ijc_shared_salt = (uint64_t)cid << 48;
                    return;
                }
            }
        }
        cpu->ijc_shared_salt = 0;
        return;
    }
    if (an != p->shared_ijc_attrs) {
        cpu->ijc_shared_salt = 0;
        return;
    }
    for (uint32_t w = 0; w < 4; w++) {
        uint64_t u = p->shared_ijc_cached[w];
        while (u) {
            uint32_t b = (uint32_t)__builtin_ctzll(u);
            u &= u - 1;
            uint32_t c = w * 64u + b;
            if (__atomic_load_n(&pn[c], __ATOMIC_RELAXED) != p->shared_ijc_l2[c]) {
                cpu->ijc_shared_salt = 0;
                return;
            }
        }
    }
    cpu->ijc_shared_salt = (uint64_t)p->shared_ijc_cid << 48;
    if (keep && src_l2 && src_l2 != tn_l2 && src_attrs == an) {
        for (uint32_t w = 0; w < 4; w++) {
            uint64_t add = keep[w] & ~p->shared_ijc_avail[w];
            while (add) {
                uint32_t b = (uint32_t)__builtin_ctzll(add);
                add &= add - 1;
                uint32_t c = w * 64u + b;
                uint64_t bv = __atomic_load_n(&pn[c], __ATOMIC_RELAXED);
                if ((bv & 3u) == 3u) {
                    p->shared_ijc_l2[c] = bv;
                    p->shared_ijc_avail[w] |= 1ull << b;
                }
            }
        }
    }
}

/* TTBR0 went from old to now (a process switch): keep old's user entries
   aside, drop them from the TLB, and bring back now's if they were kept and no
   TLBI touched them since. */
static void tlb_switch_user_impl(HvCpu *cpu, uint64_t old, uint64_t now, int win_done) {
    HvPerCpu *p = cpu->pc_state;
    HvMachine *m = cpu->m;
    if (old == now) return; /* the same address space: a TLB tagged by ASID would keep everything too */
    /* WalkCache entries are keyed by ttbr_base so active processes keep their L2 descriptors warm across switches. */
    if (!p || current_asid(cpu) < 0 || m->watch_va || m->watch_pa || hv_knob[HV_K_NOSTASH]) {
        if (p) walk_begin(cpu, HV_WALK_ANY);
        __atomic_store_n(&cpu->ttbr0_el1, now, __ATOMIC_SEQ_CST);
        hv_tlb_flush_user(cpu);
        if (p) walk_end(cpu);
        return;
    }
    walk_begin(cpu, HV_WALK_ANY);
    __atomic_store_n(&cpu->ttbr0_el1, now, __ATOMIC_SEQ_CST);
    sp_tlb_clear_half(cpu, 0);
    m->stats.tlb_flushes++;
    uint32_t n = cpu->nuser_fills, ns = cpu->nshared_fills;
    cpu->nuser_fills = 0;
    user_fill_clear_list(cpu, n);
    uint64_t ao_chk = 0, an_chk = 0;
    uint64_t to_l2 = user_l2_table(cpu, old, &ao_chk);
    uint64_t tn_l2 = user_l2_table(cpu, now, &an_chk);
    HvTlbStash *s = NULL;
    if (old && to_l2 && n <= HV_USER_FILLS && ns <= HV_SHARED_FILLS) {
        for (int i = 0; i < HV_STASHES && !s; i++)
            if (p->stash[i].ttbr0 == old) s = &p->stash[i];
        for (int i = 0; i < HV_STASHES && !s; i++)
            if (!p->stash[i].ttbr0) s = &p->stash[i];
        if (!s) {
            s = &p->stash[0];
            for (int i = 1; i < HV_STASHES; i++)
                if (p->stash[i].used < s->used) s = &p->stash[i];
        }
        __atomic_store_n(&s->ttbr0, old, __ATOMIC_SEQ_CST);
        s->saved_gen = __atomic_load_n(&s->gen, __ATOMIC_SEQ_CST);
        s->used = ++p->stash_clock;
        if (m->stats_interval) m->stats.stash_saves++;
    }
    uint32_t k = 0;
    uint64_t keep[SHARED_CHUNKS / 64];
    int keeping = 0;
    int verify_now = 0;
    uint64_t keep_src_ttbr0 = 0;
    const uint64_t *used_filter = cpu->shared_chunks_used;
    uint64_t prev_shared = __atomic_load_n(&p->shared_ttbr0, __ATOMIC_ACQUIRE);
    /* XNU switches TTBR0 through its empty kernel dummy table (to_l2/tn_l2 == 0) on every context switch:
       ProcA -> dummy -> ProcB. Hold ProcA's shared-region entries across the dummy transition (remembering
       shared_ttbr0 = ProcA), then compare shared_ttbr0 against ProcB when leaving dummy. */
    if (shared_keep_on() && n <= HV_USER_FILLS && ns <= HV_SHARED_FILLS) {
        if (to_l2 && tn_l2) {
            keeping = shared_chunks_used(cpu, old, now, keep, used_filter);
            keep_src_ttbr0 = keeping ? old : 0;
            __atomic_store_n(&p->shared_ttbr0, 0, __ATOMIC_RELEASE);
            verify_now = keeping;
        } else if (to_l2 && !tn_l2) {
            keeping = shared_chunks_valid_used(cpu, old, keep, used_filter);
            __atomic_store_n(&p->shared_ttbr0, keeping ? old : 0, __ATOMIC_RELEASE);
        } else if (!to_l2 && tn_l2 && prev_shared) {
            keeping = shared_chunks_used(cpu, prev_shared, now, keep, used_filter);
            keep_src_ttbr0 = keeping ? prev_shared : 0;
            __atomic_store_n(&p->shared_ttbr0, 0, __ATOMIC_RELEASE);
            verify_now = keeping;
        } else {
            __atomic_store_n(&p->shared_ttbr0, 0, __ATOMIC_RELEASE);
        }
    } else {
        __atomic_store_n(&p->shared_ttbr0, 0, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&p->shared_kept_ttbr0, keeping ? now : 0, __ATOMIC_RELEASE);
    if (hv_knob[HV_K_SHAREDIJC])
        shared_ijc_on_switch(cpu, old, to_l2, ao_chk, tn_l2, an_chk, keeping ? keep : NULL);
    else
        cpu->ijc_shared_salt = 0;
    uint32_t nkept = 0;
    if (n <= HV_USER_FILLS && ns <= HV_SHARED_FILLS) {
        /* Private per-process user fills: always empty; stash up to HV_STASH_CAP unique live
           entries (iterating backwards prefers the most recent entries when n > HV_STASH_CAP). */
        for (uint32_t i = n; i-- > 0;) {
            uint16_t code = cpu->user_fills[i];
            int table = hv_tlb_table_of(code);
            HvTlbEntry *e = hv_tlb_at(cpu, code);
            if (!user_entry(e, table)) continue;
            if (s && k < HV_STASH_CAP) {
                s->slot[k] = code;
                s->ent[k++] = *e;
            }
            tlb_empty(cpu, e);
        }
        /* Shared-region fills (~2,000 dyld entries): O(1) skip when every active shared chunk matches! */
        int all_shared_kept = keeping &&
            ((keep[0] & cpu->shared_chunks_used[0]) == cpu->shared_chunks_used[0]) &&
            ((keep[1] & cpu->shared_chunks_used[1]) == cpu->shared_chunks_used[1]) &&
            ((keep[2] & cpu->shared_chunks_used[2]) == cpu->shared_chunks_used[2]) &&
            ((keep[3] & cpu->shared_chunks_used[3]) == cpu->shared_chunks_used[3]);
        if (all_shared_kept) {
            nkept = ns;
        } else if (ns) {
            uint64_t new_used[4] = {0, 0, 0, 0};
            for (uint32_t i = 0; i < ns; i++) {
                uint16_t code = cpu->shared_fills[i];
                int table = hv_tlb_table_of(code);
                HvTlbEntry *e = hv_tlb_at(cpu, code);
                if (!user_entry(e, table)) {
                    cpu->shared_fill_seen[code >> 6] &= ~(1ull << (code & 63));
                    continue;
                }
                if (keeping && entry_kept(e, table, keep)) {
                    uint64_t c = ((entry_va(e, table) & 0x00ffffffffffffffull) - SHARED_LO) >> 25;
                    if (c < SHARED_CHUNKS) new_used[c >> 6] |= 1ull << (c & 63);
                    cpu->shared_fills[nkept++] = code;
                    continue;
                }
                cpu->shared_fill_seen[code >> 6] &= ~(1ull << (code & 63));
                if (s && k < HV_STASH_CAP) {
                    s->slot[k] = code;
                    s->ent[k++] = *e;
                }
                tlb_empty(cpu, e);
            }
            cpu->nshared_fills = nkept;
            for (int w = 0; w < 4; w++) cpu->shared_chunks_used[w] = new_used[w];
        }
    } else {
        cpu->nshared_fills = 0;
        shared_fill_clear_list(cpu, ns);
        for (int w = 0; w < 4; w++) cpu->shared_chunks_used[w] = 0;
        for (uint32_t i = 0; i < HV_TLB_SIZE; i++)
            for (int t = 0; t < 4; t++)
                if (user_entry(hv_tlb_ent(cpu, i, t), t)) tlb_empty(cpu, hv_tlb_ent(cpu, i, t));
    }
    if (s) s->n = k;
    int new_is_real = granule_bits((cpu->tcr_el1 >> 14) & 3, 0) == 14 ? (tn_l2 != 0) : (now != 0);
    if (!win_done && hv_window_enabled())
        hv_window_switch(cpu, old, now, new_is_real, keep_src_ttbr0, SHARED_LO, keeping ? keep : NULL, SHARED_CHUNKS);
    if (keeping && m->stats_interval) m->stats.shared_keeps++, m->stats.shared_kept += nkept;

    for (int i = 0; i < HV_STASHES; i++) {
        HvTlbStash *r = &p->stash[i];
        if (r->ttbr0 != now) continue;
        int fresh = __atomic_load_n(&r->gen, __ATOMIC_SEQ_CST) == r->saved_gen;
        __atomic_store_n(&r->ttbr0, 0, __ATOMIC_SEQ_CST); /* used up either way: the live TLB has them now */
        if (!fresh) {
            if (m->stats_interval) m->stats.stash_stale++;
            break;
        }
        /* Restore stashed entries inside walk_begin(HV_WALK_ANY) .. walk_end: any CPU setting
           code_pages[pg] = 1 waits for walk_seq to finish before protecting TLBs, so checking
           code_pages[pg] here with no extra fence guarantees code pages are never restored writable.
           Stashed RW entries already recorded their slot in ram->wr_slot[pg] (never cleared) and
           p->write_bloom (only cleared when stashes are dropped), and walk_end() provides SEQ_CST. */
        HvRam *mram = m->main_ram;
        uintptr_t mhost = mram ? (uintptr_t)mram->host : 0;
        uint64_t msize = mram ? mram->size : 0;
        for (uint32_t j = 0; j < r->n; j++) {
            const HvTlbEntry *from = &r->ent[j];
            if (hv_tlb_is_none(from->tag))
                continue; /* its page had a TLBI while it was put aside (stash_drop_va) */
            uint16_t scode = r->slot[j];
            int table = hv_tlb_table_of(scode);
            HvTlbEntry ent = *from;
            if (table < 3 && hv_tlb_is_rw(ent.tag)) {
                uintptr_t haddr = (uintptr_t)(hv_tlb_tag_va(ent.tag) + (uint64_t)ent.addend);
                HvRam *ram = (mram && (uint64_t)(haddr - mhost) < msize) ? mram : ram_of_host(m, (const uint8_t *)haddr);
                if (!ram || ram->readonly) {
                    ent.tag &= ~1ull;
                } else {
                    uint64_t pg = (uint64_t)(haddr - (uintptr_t)ram->host) >> HV_TLB_PAGE_BITS;
                    if (__atomic_load_n(&ram->code_pages[pg], __ATOMIC_RELAXED)) ent.tag &= ~1ull;
                    else write_bloom_set(p, pg);
                }
            }
            HvTlbEntry *e = hv_tlb_at(cpu, scode);
            __atomic_store_n(&e->addend, ent.addend, __ATOMIC_RELAXED);
            __atomic_store_n(&e->tag, ent.tag, __ATOMIC_RELAXED);
            note_user_fill(cpu, entry_va(&ent, table), scode);
        }
        if (m->stats_interval) m->stats.stash_hits++;
        if (m->stats_interval) m->stats.stash_entries += r->n;
        break;
    }
    walk_end(cpu);
    static _Thread_local uint32_t nth_kept;
    if (verify_now && shared_keep_on() >= 2 && !(nth_kept++ & 63) && hv_tlb_check_all(cpu)) {
        if (m->stats_interval) m->stats.shared_bad++;
        hv_tlb_flush_user(cpu);
    }
}

void hv_tlb_switch_user(HvCpu *cpu, uint64_t old, uint64_t now) {
    tlb_switch_user_impl(cpu, old, now, 0);
}
