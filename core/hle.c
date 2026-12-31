#include "hle.h"

#include <string.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

#include "machine.h"
#include "mmu.h"

#define HLE_MAX_SIGS 128
#define HLE_PAGE_SZ (1ull << HV_TLB_PAGE_BITS)
#define HLE_PAGE_MASK (HLE_PAGE_SZ - 1ull)

static HvHleSig g_sigs[HLE_MAX_SIGS];
static int g_nsigs;
HvHleStats hv_hle_g_stats;
#define g_stats hv_hle_g_stats

uint64_t hv_hle_hash64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

int hv_hle_register(uint64_t code_hash64, uint32_t sig_bytes, HvHleKind kind, const char *name) {
    if (!sig_bytes || kind == HV_HLE_NONE) return -1;
    for (int i = 0; i < g_nsigs; i++) {
        if (g_sigs[i].code_hash64 == code_hash64 && g_sigs[i].sig_bytes == sig_bytes) {
            g_sigs[i].kind = kind;
            g_sigs[i].name = name;
            return 0;
        }
    }
    if (g_nsigs >= HLE_MAX_SIGS) return -1;
    g_sigs[g_nsigs++] = (HvHleSig){
        .code_hash64 = code_hash64,
        .sig_bytes = sig_bytes,
        .kind = kind,
        .name = name,
    };
    return 0;
}

void hv_hle_reset(void) {
    g_nsigs = 0;
    memset(&g_stats, 0, sizeof g_stats);
}

HvHleKind hv_hle_match_bytes(const uint8_t *code_ptr, size_t avail_bytes) {
    if (!code_ptr || !g_nsigs) return HV_HLE_NONE;
    for (int i = 0; i < g_nsigs; i++) {
        uint32_t len = g_sigs[i].sig_bytes;
        if (len <= avail_bytes && hv_hle_hash64(code_ptr, len) == g_sigs[i].code_hash64)
            return g_sigs[i].kind;
    }
    return HV_HLE_NONE;
}

void hv_hle_get_stats(HvHleStats *out) {
    if (out) *out = g_stats;
}

/* Resolve one guest page to a host RAM pointer, strictly verifying:
   - no active watchpoints on the machine
   - valid RAM backing (never MMIO)
   - write permission when write==1
   When allow_code != 0 on write, pages with code_pages[pg] != 0 are still resolved and flagged in
   *out_is_code (with *out_ram / *out_pa set) so callers perform Dekker-safe SMC invalidation. */
static uint8_t *resolve_ram_page_ex(HvCpu *cpu, uint64_t va, int write, int allow_code,
                                    HvRam **out_ram, uint64_t *out_pa, int *out_is_code) {
    if (out_is_code) *out_is_code = 0;
    HvMachine *m = cpu->m;
    if (!m || m->watch_va || m->watch_pa) return NULL;
    int el = (int)cpu->el;
    int tbl = hv_tlb_table(cpu, el);
    uint64_t page = va & ~HLE_PAGE_MASK;
    HvTlbEntry *e = hv_tlb_ent(cpu, (uint32_t)((va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1)), tbl);
    uint64_t tag = e->tag;
    int ok = write ? (hv_tlb_is_rw(tag) && hv_tlb_tag_va(tag) == page)
                   : (hv_tlb_is_r(tag) && hv_tlb_tag_va(tag) == page);
    uint8_t *host = NULL;
    HvRam *r = NULL;
    if (!ok) {
        uint32_t rflags = (uint32_t)(write ? 1 : 0) | ((uint32_t)tbl << 1);
        hv_tlb_refill(cpu, va, rflags);
        tag = e->tag;
        ok = write ? (hv_tlb_is_rw(tag) && hv_tlb_tag_va(tag) == page)
                   : (hv_tlb_is_r(tag) && hv_tlb_tag_va(tag) == page);
        if (!ok) {
            if (!write || !allow_code) return NULL;
            /* Code-protected writable pages are kept RO in the SW-TLB; verify architectural write perm. */
            uint64_t pa = 0;
            if (hv_mmu_access(cpu, va, HV_ACC_WRITE, el, &pa) != 0) return NULL;
            r = hv_ram_lookup(m, pa);
            if (!r || r->readonly) return NULL;
            host = r->host + (pa - r->pa);
            uint64_t pg = (pa - r->pa) >> HV_TLB_PAGE_BITS;
            if (out_ram) *out_ram = r;
            if (out_pa) *out_pa = pa;
            if (out_is_code) *out_is_code = __atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE) ? 1 : 0;
            return host;
        }
    }
    host = (uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
    /* Verify the host pointer lies inside main RAM (and not code-protected if writing). */
    r = m->main_ram;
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
        if (__atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE)) {
            if (!allow_code) return NULL;
            if (out_ram) *out_ram = r;
            if (out_pa) *out_pa = r->pa + (uint64_t)(host - r->host);
            if (out_is_code) *out_is_code = 1;
        }
    }
    return host;
}

static inline uint8_t *resolve_ram_page(HvCpu *cpu, uint64_t va, int write) {
    return resolve_ram_page_ex(cpu, va, write, 0, NULL, NULL, NULL);
}

static void hle_smc_pre(HvRam *r, uint64_t pa, uint32_t bytes) {
    uint64_t off = pa - r->pa;
    uint64_t pg = off >> HV_TLB_PAGE_BITS;
    (void)bytes;
    __atomic_add_fetch(&r->write_seq[pg], 1, __ATOMIC_SEQ_CST);
}

static void hle_smc_post(HvMachine *m, HvRam *r, uint64_t pa, uint32_t bytes) {
    uint64_t off = pa - r->pa;
    uint64_t pg = off >> HV_TLB_PAGE_BITS;
    if (!__atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE)) return;
    uint64_t lo = (off & ((1ull << HV_TLB_PAGE_BITS) - 1)) >> 8;
    uint64_t hi = ((off + (bytes ? bytes - 1 : 0)) & ((1ull << HV_TLB_PAGE_BITS) - 1)) >> 8;
    uint64_t smask = 0;
    for (uint64_t c = lo; c <= hi; c++) smask |= 1ull << (c & 63u);
    __atomic_add_fetch(&r->write_seq[pg], 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&r->code_sub[pg], __ATOMIC_SEQ_CST) & smask)
        hv_invalidate_code_range(m, pa, bytes);
}

/* Single-pass page resolution with contiguous host-RAM coalescing for native DRAM speed. */
#define HLE_STACK_CHUNKS 512

static int hle_memset_impl(HvCpu *cpu, uint64_t dst, int c, uint64_t n, int ret_dst) {
    if (n == 0) {
        if (ret_dst) cpu->x[0] = dst;
        return 1;
    }
    if (n > (128ull << 20)) return 0; /* cap single HLE call so interrupts/watchdogs aren't delayed */
    uint8_t *ptrs_stack[HLE_STACK_CHUNKS];
    uint32_t lens_stack[HLE_STACK_CHUNKS];
    HvRam *code_ram[HLE_STACK_CHUNKS];
    uint64_t code_pa[HLE_STACK_CHUNKS];
    uint32_t code_len[HLE_STACK_CHUNKS];
    uint32_t nchunks = 0, ncode = 0;
    uint64_t cur = dst, rem = n;
    int overflow = 0;
    /* Pre-check every page once, coalescing physically contiguous host runs into ptrs_stack. */
    while (rem > 0) {
        uint64_t chunk = HLE_PAGE_SZ - (cur & HLE_PAGE_MASK);
        if (chunk > rem) chunk = rem;
        HvRam *cr = NULL;
        uint64_t cpa = 0;
        int is_code = 0;
        uint8_t *h = resolve_ram_page_ex(cpu, cur, 1, 1, &cr, &cpa, &is_code);
        if (!h) return 0;
        if (is_code) {
            if (ncode >= HLE_STACK_CHUNKS) return 0;
            code_ram[ncode] = cr;
            code_pa[ncode] = cpa;
            code_len[ncode] = (uint32_t)chunk;
            ncode++;
        }
        if (!overflow) {
            if (nchunks > 0 && ptrs_stack[nchunks - 1] + lens_stack[nchunks - 1] == h &&
                lens_stack[nchunks - 1] <= (UINT32_MAX - (uint32_t)chunk)) {
                lens_stack[nchunks - 1] += (uint32_t)chunk;
            } else if (nchunks < HLE_STACK_CHUNKS) {
                ptrs_stack[nchunks] = h;
                lens_stack[nchunks] = (uint32_t)chunk;
                nchunks++;
            } else {
                overflow = 1;
            }
        }
        cur += chunk;
        rem -= chunk;
    }
    if (overflow && ncode > 0) return 0;
    for (uint32_t i = 0; i < ncode; i++)
        hle_smc_pre(code_ram[i], code_pa[i], code_len[i]);
    if (!overflow) {
        for (uint32_t i = 0; i < nchunks; i++)
            memset(ptrs_stack[i], c & 0xff, lens_stack[i]);
    } else {
        cur = dst;
        rem = n;
        while (rem > 0) {
            uint64_t chunk = HLE_PAGE_SZ - (cur & HLE_PAGE_MASK);
            if (chunk > rem) chunk = rem;
            uint8_t *h = resolve_ram_page(cpu, cur, 1);
            if (!h) return 0;
            memset(h, c & 0xff, (size_t)chunk);
            cur += chunk;
            rem -= chunk;
        }
    }
    if (ncode > 0) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        for (uint32_t i = 0; i < ncode; i++)
            hle_smc_post(cpu->m, code_ram[i], code_pa[i], code_len[i]);
    }
    if (ret_dst) cpu->x[0] = dst;
    g_stats.bytes_moved += n;
    return 1;
}

static int hle_memmove_impl(HvCpu *cpu, uint64_t dst, uint64_t src, uint64_t n) {
    if (n == 0 || dst == src) {
        cpu->x[0] = dst;
        return 1;
    }
    if (n > (128ull << 20)) return 0;
    int backwards = (dst > src && dst - src < n);
    uint8_t *src_stack[HLE_STACK_CHUNKS];
    uint8_t *dst_stack[HLE_STACK_CHUNKS];
    uint32_t len_stack[HLE_STACK_CHUNKS];
    HvRam *code_ram[HLE_STACK_CHUNKS];
    uint64_t code_pa[HLE_STACK_CHUNKS];
    uint32_t code_len[HLE_STACK_CHUNKS];
    uint32_t nchunks = 0, ncode = 0;
    int overflow = 0;
    /* Pre-validate all source and destination pages once, caching & coalescing contiguous host runs. */
    for (uint64_t off = 0; off < n; ) {
        uint64_t s_rem = HLE_PAGE_SZ - ((src + off) & HLE_PAGE_MASK);
        uint64_t d_rem = HLE_PAGE_SZ - ((dst + off) & HLE_PAGE_MASK);
        uint64_t step = s_rem < d_rem ? s_rem : d_rem;
        if (step > n - off) step = n - off;
        uint8_t *hs = resolve_ram_page(cpu, src + off, 0);
        HvRam *cr = NULL;
        uint64_t cpa = 0;
        int is_code = 0;
        uint8_t *hd = resolve_ram_page_ex(cpu, dst + off, 1, 1, &cr, &cpa, &is_code);
        if (!hs || !hd) return 0;
        if (is_code) {
            if (ncode >= HLE_STACK_CHUNKS) return 0;
            code_ram[ncode] = cr;
            code_pa[ncode] = cpa;
            code_len[ncode] = (uint32_t)step;
            ncode++;
        }
        if (!overflow) {
            if (nchunks > 0 &&
                src_stack[nchunks - 1] + len_stack[nchunks - 1] == hs &&
                dst_stack[nchunks - 1] + len_stack[nchunks - 1] == hd &&
                len_stack[nchunks - 1] <= (UINT32_MAX - (uint32_t)step)) {
                len_stack[nchunks - 1] += (uint32_t)step;
            } else if (nchunks < HLE_STACK_CHUNKS) {
                src_stack[nchunks] = hs;
                dst_stack[nchunks] = hd;
                len_stack[nchunks] = (uint32_t)step;
                nchunks++;
            } else {
                overflow = 1;
            }
        }
        off += step;
    }
    if (overflow && ncode > 0) return 0;
    for (uint32_t i = 0; i < ncode; i++)
        hle_smc_pre(code_ram[i], code_pa[i], code_len[i]);
    if (!overflow) {
        if (!backwards) {
            for (uint32_t i = 0; i < nchunks; i++)
                memmove(dst_stack[i], src_stack[i], len_stack[i]);
        } else {
            for (uint32_t i = nchunks; i > 0; i--)
                memmove(dst_stack[i - 1], src_stack[i - 1], len_stack[i - 1]);
        }
    } else if (!backwards) {
        uint64_t off = 0;
        while (off < n) {
            uint64_t s_rem = HLE_PAGE_SZ - ((src + off) & HLE_PAGE_MASK);
            uint64_t d_rem = HLE_PAGE_SZ - ((dst + off) & HLE_PAGE_MASK);
            uint64_t step = s_rem < d_rem ? s_rem : d_rem;
            if (step > n - off) step = n - off;
            uint8_t *hs = resolve_ram_page(cpu, src + off, 0);
            uint8_t *hd = resolve_ram_page(cpu, dst + off, 1);
            if (!hs || !hd) return 0;
            memmove(hd, hs, (size_t)step);
            off += step;
        }
    } else {
        uint64_t rem = n;
        while (rem > 0) {
            uint64_t s_end = src + rem;
            uint64_t d_end = dst + rem;
            uint64_t s_off = (s_end & HLE_PAGE_MASK) ? (s_end & HLE_PAGE_MASK) : HLE_PAGE_SZ;
            uint64_t d_off = (d_end & HLE_PAGE_MASK) ? (d_end & HLE_PAGE_MASK) : HLE_PAGE_SZ;
            uint64_t step = s_off < d_off ? s_off : d_off;
            if (step > rem) step = rem;
            rem -= step;
            uint8_t *hs = resolve_ram_page(cpu, src + rem, 0);
            uint8_t *hd = resolve_ram_page(cpu, dst + rem, 1);
            if (!hs || !hd) return 0;
            memmove(hd, hs, (size_t)step);
        }
    }
    if (ncode > 0) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        for (uint32_t i = 0; i < ncode; i++)
            hle_smc_post(cpu->m, code_ram[i], code_pa[i], code_len[i]);
    }
    cpu->x[0] = dst;
    g_stats.bytes_moved += n;
    return 1;
}

static int hle_memcmp_impl(HvCpu *cpu, uint64_t a, uint64_t b, uint64_t n) {
    if (n == 0) {
        cpu->x[0] = 0;
        return 1;
    }
    if (n > (128ull << 20)) return 0;
    uint64_t off = 0;
    while (off < n) {
        uint64_t a_rem = HLE_PAGE_SZ - ((a + off) & HLE_PAGE_MASK);
        uint64_t b_rem = HLE_PAGE_SZ - ((b + off) & HLE_PAGE_MASK);
        uint64_t step = a_rem < b_rem ? a_rem : b_rem;
        if (step > n - off) step = n - off;
        uint8_t *ha = resolve_ram_page(cpu, a + off, 0);
        uint8_t *hb = resolve_ram_page(cpu, b + off, 0);
        if (!ha || !hb) return 0;
        int cmp = memcmp(ha, hb, (size_t)step);
        if (cmp != 0) {
            cpu->x[0] = (uint64_t)(int64_t)cmp;
            g_stats.bytes_moved += off + step;
            return 1;
        }
        off += step;
    }
    cpu->x[0] = 0;
    g_stats.bytes_moved += n;
    return 1;
}

static int hle_strlen_impl(HvCpu *cpu, uint64_t s) {
    uint64_t off = 0;
    const uint64_t limit = 1ull << 20;
    while (off < limit) {
        uint64_t step = HLE_PAGE_SZ - ((s + off) & HLE_PAGE_MASK);
        uint8_t *hs = resolve_ram_page(cpu, s + off, 0);
        if (!hs) return 0;
        const uint8_t *nul = (const uint8_t *)memchr(hs, 0, (size_t)step);
        if (nul) {
            uint64_t len = off + (uint64_t)(nul - hs);
            cpu->x[0] = len;
            g_stats.bytes_moved += len;
            return 1;
        }
        off += step;
    }
    return 0;
}

static int hle_bzero_phys_impl(HvCpu *cpu, uint64_t dst, uint64_t n) {
    if (n == 0 || (dst & 63ull) || (n & 63ull) || n > (16ull << 20)) return 0;
    if (!hle_memset_impl(cpu, dst, 0, n, 0)) return 0;
    cpu->x[0] = dst + n;
    cpu->x[1] = 0;
    cpu->nzcv = 0x60000000ull; /* Z=1, C=1 from subs x1, #0x40 reaching 0 */
    return 1;
}

static int hle_fill_page_impl(HvCpu *cpu, uint64_t dst, uint64_t n, uint32_t pat) {
    if (n == 0 || (dst & 15ull) || (n & 127ull) || n > (16ull << 20)) return 0;
    uint8_t *ptrs_stack[HLE_STACK_CHUNKS];
    uint32_t lens_stack[HLE_STACK_CHUNKS];
    uint32_t nchunks = 0;
    uint64_t cur = dst, rem = n;
    while (rem > 0) {
        uint64_t chunk = HLE_PAGE_SZ - (cur & HLE_PAGE_MASK);
        if (chunk > rem) chunk = rem;
        uint8_t *h = resolve_ram_page(cpu, cur, 1);
        if (!h) return 0;
        if (nchunks > 0 && ptrs_stack[nchunks - 1] + lens_stack[nchunks - 1] == h &&
            lens_stack[nchunks - 1] <= (UINT32_MAX - (uint32_t)chunk)) {
            lens_stack[nchunks - 1] += (uint32_t)chunk;
        } else if (nchunks < HLE_STACK_CHUNKS) {
            ptrs_stack[nchunks] = h;
            lens_stack[nchunks] = (uint32_t)chunk;
            nchunks++;
        } else {
            return 0;
        }
        cur += chunk;
        rem -= chunk;
    }
    for (uint32_t i = 0; i < nchunks; i++) {
#ifdef __APPLE__
        memset_pattern4(ptrs_stack[i], &pat, lens_stack[i]);
#else
        uint32_t *p = (uint32_t *)ptrs_stack[i];
        uint32_t cnt = lens_stack[i] >> 2;
        for (uint32_t k = 0; k < cnt; k++) p[k] = pat;
#endif
    }
    uint64_t p64 = ((uint64_t)pat << 32) | pat;
    cpu->v[0] = ((__uint128_t)p64 << 64) | p64;
    cpu->x[0] = dst + n;
    cpu->x[1] = 0;
    cpu->nzcv = 0x60000000ull;
    g_stats.bytes_moved += n;
    return 1;
}

static int scan_nonzero_bytes(const uint8_t *p, uint32_t len) {
#ifdef __aarch64__
    while (len >= 64u) {
        uint8x16_t v0 = vld1q_u8(p);
        uint8x16_t v1 = vld1q_u8(p + 16);
        uint8x16_t v2 = vld1q_u8(p + 32);
        uint8x16_t v3 = vld1q_u8(p + 48);
        uint8x16_t acc = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
        if (vmaxvq_u8(acc) != 0) return 1;
        p += 64;
        len -= 64u;
    }
#endif
    while (len >= 8u) {
        uint64_t w;
        memcpy(&w, p, 8);
        if (w != 0) return 1;
        p += 8;
        len -= 8u;
    }
    while (len > 0) {
        if (*p++ != 0) return 1;
        len--;
    }
    return 0;
}

static int hle_memcmp_zero_impl(HvCpu *cpu, uint64_t ptr, uint64_t n) {
    if (n == 0) {
        cpu->x[0] = 0;
        return 1;
    }
    if ((n < 64 && (n & 7ull) != 0) || n > (16ull << 20)) return 0;
    uint8_t *ptrs_stack[HLE_STACK_CHUNKS];
    uint32_t lens_stack[HLE_STACK_CHUNKS];
    uint32_t nchunks = 0;
    uint64_t cur = ptr, rem = n;
    /* Pre-validate every page so fault behavior matches XNU's full-range scan. */
    while (rem > 0) {
        uint64_t chunk = HLE_PAGE_SZ - (cur & HLE_PAGE_MASK);
        if (chunk > rem) chunk = rem;
        uint8_t *h = resolve_ram_page(cpu, cur, 0);
        if (!h) return 0;
        if (nchunks > 0 && ptrs_stack[nchunks - 1] + lens_stack[nchunks - 1] == h &&
            lens_stack[nchunks - 1] <= (UINT32_MAX - (uint32_t)chunk)) {
            lens_stack[nchunks - 1] += (uint32_t)chunk;
        } else if (nchunks < HLE_STACK_CHUNKS) {
            ptrs_stack[nchunks] = h;
            lens_stack[nchunks] = (uint32_t)chunk;
            nchunks++;
        } else {
            return 0;
        }
        cur += chunk;
        rem -= chunk;
    }
    int nz = 0;
    for (uint32_t i = 0; i < nchunks; i++) {
        if (scan_nonzero_bytes(ptrs_stack[i], lens_stack[i])) {
            nz = 1;
            break;
        }
    }
    cpu->x[0] = (uint64_t)nz;
    g_stats.bytes_moved += n;
    return 1;
}

int hv_hle_exec(HvCpu *cpu, HvHleKind kind) {
    if (!cpu || kind == HV_HLE_NONE || (unsigned)kind >= 16u) return 0;
    int ok = 0;
    switch (kind) {
    case HV_HLE_MEMSET:
        ok = hle_memset_impl(cpu, cpu->x[0], (int)(cpu->x[1] & 0xff), cpu->x[2], 1);
        break;
    case HV_HLE_BZERO:
        ok = hle_memset_impl(cpu, cpu->x[0], 0, cpu->x[1], 0);
        break;
    case HV_HLE_MEMMOVE:
    case HV_HLE_MEMCPY:
        ok = hle_memmove_impl(cpu, cpu->x[0], cpu->x[1], cpu->x[2]);
        break;
    case HV_HLE_MEMCMP:
        ok = hle_memcmp_impl(cpu, cpu->x[0], cpu->x[1], cpu->x[2]);
        break;
    case HV_HLE_STRLEN:
        ok = hle_strlen_impl(cpu, cpu->x[0]);
        break;
    case HV_HLE_BZERO_PHYS:
        ok = hle_bzero_phys_impl(cpu, cpu->x[0], cpu->x[1]);
        break;
    case HV_HLE_FILL_PAGE:
        ok = hle_fill_page_impl(cpu, cpu->x[0], cpu->x[1], (uint32_t)cpu->x[2]);
        break;
    case HV_HLE_MEMCMP_ZERO:
        ok = hle_memcmp_zero_impl(cpu, cpu->x[0], cpu->x[1]);
        break;
    default:
        ok = 0;
        break;
    }
    if (ok) {
        g_stats.hits[kind]++;
        /* Return to caller (strip PAC if any via guest x30). */
        cpu->pc = cpu->x[30];
        return 1;
    }
    g_stats.fallbacks[kind]++;
    return 0;
}
