/* HV_EL0_WINDOW=mode: guest user memory mapped straight into this process via a machine-wide
   ASID-pinned persistent window pool.

   Modes:
     8       8 GB  [4 GB, 12 GB): skips macOS's unmapped 4 GB __PAGEZERO; 4 x 8 GB = 32 GB VA.
     16     16 GB  [4 GB, 20 GB): skips __PAGEZERO, covers binary + stack + full dyld cache + heap; 2 x 16 GB = 32 GB VA.
     12     12 GB  [0, 12 GB):    legacy 12 GB window; 3 x 12 GB = 36 GB VA.
     30..40  2^mode [0, 2^mode):  power-of-two window from VA 0.

   Each window reserves [va_lo, va_lo + size) plus one never-mapped guard page (WGUARD). A vCPU attached to window w
   sets cpu->win_base = (uint64_t)(uintptr_t)w->base - w->va_lo, so win_base + va lands at w->base + (va - va_lo)
   with zero offset math in translated code. Detached vCPUs (XNU's dummy TTBR0 or an exhausted pool) set
   cpu->win_base = HV_WINDOW_DUMMY_BASE (bit 55 set: always unmapped in host EL0, zero VA cost), so any accidental
   EL0 access faults safely to its software TLB fallback path while the real process's window stays warm in the pool.

   Multi-threaded processes share one HvWindow (tracked by refcount), so one mmap(PROT_NONE) shoots down all vCPUs
   via the host hardware TLB, and pages prefaulted by one vCPU are immediately hot on sibling vCPUs.
   On a window fault, hv_window_signal walks up to 16 contiguous L3 pages in the same 32 MiB L2 table and maps the
   entire physically contiguous run with one vm_remap (and one mprotect for read-only runs).

   Lock order: pool->lock -> w->lock or pool->lock -> slab->lock (never nest w->lock and slab->lock).
   hv_window_signal only takes w->lock (win1) or slab->lock (win2), never pool->lock, and only fires on
   faulting instructions inside translated JIT code where no locks are held. */
#include "window.h"

#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/ucontext.h>

#include "machine.h"
#include "mmu.h"
#include "aot.h"

#define WPAGE (1ull << HV_TLB_PAGE_BITS)
/* Two never-mapped pages (32 KB) past the window: guards accesses starting near the end of the window
   and windowed EL0 groups spanning up to 16 KB so they fault to the TLB path instead of reaching host memory. */
#define WGUARD (2ull * WPAGE)
#define SLOTS 65536u       /* hash slots: twice MAXPAGES */
#define MAXPAGES (SLOTS / 2) /* 32768 pages = 512 MB mapped per window */
#define EVICT_BATCH 1024u  /* partial clock eviction batch when full */
#define BATCH_MAX 32u      /* faulting page + up to 31 contiguous L3 pages per vm_remap (512 KB) */
#define L2_REGION_BYTES (1ull << 25) /* 32 MiB per 16 KB-granule L2 entry */
#define WIN_SHARED_LO 0x180000000ull
#define WIN_SHARED_CHUNKS 256u

#define HV_WINDOW_POOL_MAX 32
#define HV_WIN2_SLABS_MAX 12
/* Non-canonical TTBR1-half host address (bit 55 set): guaranteed unmapped in host EL0 with 0 bytes of VA cost. */
#define HV_WINDOW_DUMMY_BASE 0x0080000000000000ull
/* Default VA budget across all pool windows: 256 GB gives 4x64 GB, 8x32 GB, or 16x16 GB on extended-VA
   iPhones (508 GB VA on iPhone Duo), while a temporary headroom guard keeps >= 24 GB free on smaller-VA devices. */
#define HV_WINDOW_DEFAULT_VA_BUDGET (256ull << 30)

typedef struct HvWindow HvWindow;

/* Decoupled dynamic secondary heap slab (HV_WIN2=30..36): pooled independently from HvWindow so idle
   daemons consume 0 GB of win2 VA while active processes can hold up to 2 simultaneous slabs (win2a + win2b). */
typedef struct HvWin2Slab {
    uint8_t *base;
    uint64_t lo, hi, size;
    uint32_t shift;
    int pool_idx;       /* index in pool->slabs[] for HvRam.win_rw_mask bit (16 + pool_idx) */
    HvWindow *owner;    /* protected by pool->lock */
    uint64_t last_used; /* pool->clock timestamp for LRU replacement (protected by pool->lock) */
    int lock;           /* protects n, rw_n, evict_cursor, fail_streak, live[], slot[], and host mappings */
    uint32_t n, rw_n, evict_cursor, fail_streak;
    uint16_t live[MAXPAGES];
    struct {
        uint64_t va;
        const uint8_t *host;
        uint8_t rw;
        uint16_t pos;
    } slot[SLOTS]; /* va == 0: empty (page 0 is never mapped) */
} HvWin2Slab;

struct HvWindow {
    uint8_t *base;
    uint64_t va_lo;     /* lowest guest VA covered (0 or 4 GB) */
    uint64_t va_hi;     /* va_lo + size */
    uint64_t size;
    int pool_idx;       /* index in pool->win[] for HvRam.win_rw_mask bit (pool_idx) */
    /* Up to 2 decoupled secondary heap slabs (win2a = win2[0], win2b = win2[1]), managed under pool->lock. */
    HvWin2Slab *win2[2];
    uint64_t win2_cand_tag;
    uint32_t win2_cand_cnt;
    uint64_t win2_bad_tags[4]; /* lock-free ring of 2 GB win2 tags blacklisted by SIGBUS-storm circuit breaker */
    uint32_t win2_bad_next;
    uint64_t ttbr0;     /* pinned address space (ASID[63:48] | base PA), 0 = unassigned */
    uint32_t refcount;  /* vCPUs currently attached (protected by pool->lock) */
    uint64_t last_used; /* pool->clock timestamp for LRU replacement (protected by pool->lock) */
    int lock;           /* protects n, rw_n, evict_cursor, shared_*, win2_cand_*, live[], slot[], and host mappings */
    uint32_t n;
    uint32_t rw_n;      /* number of writable entries in slot[]; lets hv_window_protect skip RO/empty windows in O(1) */
    uint32_t evict_cursor;
    uint64_t swin_ok_gen;                    /* sw->gen when w->ttbr0 was verified against sw->live_chunks */
    uint8_t swin_eligible;                   /* 1 iff w->ttbr0 matches every live chunk in m->swin */
    uint64_t shared_attrs;                   /* L0/L1 table attrs when shared_l2[] entries were mapped */
    uint64_t shared_mask[4];                 /* 256-bit mask of 32 MiB chunks in [WIN_SHARED_LO, +8GB) mapped in w */
    uint64_t shared_l2[WIN_SHARED_CHUNKS];   /* exact L2 descriptor recorded when chunk c was mapped into w */
    uint16_t live[MAXPAGES];
    struct {
        uint64_t va;
        const uint8_t *host;
        uint8_t rw;
        uint16_t pos;
    } slot[SLOTS]; /* va == 0: empty (page 0 is never mapped) */
};

typedef struct HvWindowPool {
    int lock; /* protects win[i]->ttbr0 assignment, refcount, last_used, clock, slabs[j]->owner, w->win2[] */
    int nwin;
    int nslabs;
    uint32_t win2_shift;
    uint64_t va_lo;
    uint64_t size;
    uint64_t clock;
    HvWindow *win[HV_WINDOW_POOL_MAX];
    HvWin2Slab *slabs[HV_WIN2_SLABS_MAX];
} HvWindowPool;

/* Single machine-wide TTBR1 kernel direct RAM window (HV_EL1_WINDOW=30..36).
   Maps only kernel-only (AP[1]==0, !el0_acc), non-code, main-RAM pages so one shared
   window serves both PAN=0 and PAN=1 safely with zero process-switch evictions. */
typedef struct HvKernelWindow {
    uint8_t *base;
    uint64_t lo;        /* aligned TTBR1 base VA when latched, or ~0ull when unlatched */
    uint64_t hi;        /* lo + size when latched, else 0 */
    uint64_t size;      /* 1ull << shift */
    uint64_t cand_tag;
    uint32_t cand_cnt;
    uint32_t shift;
    int lock;
    uint32_t n;
    uint32_t rw_n;
    uint32_t evict_cursor;
    uint16_t live[MAXPAGES];
    struct {
        uint64_t va;
        const uint8_t *host;
        uint8_t rw;
        uint16_t pos;
    } slot[SLOTS];
} HvKernelWindow;

/* Single machine-wide 8 GB RO shared-dyld window (HV_EL0_WINDOW=2, [6 GB, 14 GB)).
   Maps strictly read-only (AP[2]==1) pages inside 32 MB L2 chunks verified identical across
   >= 2 distinct real TTBR0s, eliminating 6 GB of duplicated dyld VA per process window and
   doubling the per-process pool from 4 to 8-10 slots inside iPhone Duo's 40 GB VA budget. */
typedef struct HvSharedWindow {
    uint8_t *base;
    uint64_t va_lo;     /* WIN_SHARED_LO (6 GB) */
    uint64_t va_hi;     /* va_lo + size */
    uint64_t size;      /* 8 GB */
    int lock;
    uint32_t n;
    uint32_t evict_cursor;
    uint64_t gen;                            /* incremented whenever a new chunk activates or swin resets */
    uint64_t shared_attrs;
    uint64_t live_chunks[4];                 /* 256-bit mask of chunks with chunk_pages[c] > 0 */
    uint64_t confirmed[4];                   /* 256-bit mask of pure-RO L2 chunks verified across >=2 real TTBR0s */
    uint64_t pending[4];                     /* 256-bit mask of chunks seeded by 1 TTBR0 awaiting 2nd-TTBR0 confirm */
    uint64_t rw_chunks[4];                   /* 256-bit blacklist of chunks containing any writable EL0 page */
    uint16_t chunk_pages[WIN_SHARED_CHUNKS]; /* live mapped page count per 32 MB L2 chunk */
    uint64_t seed_ttbr0[WIN_SHARED_CHUNKS];  /* first real TTBR0 base PA observed per chunk */
    uint64_t shared_l2[WIN_SHARED_CHUNKS];   /* canonical L2 descriptor per chunk */
#define SWIN_OK_CACHE 64
    uint64_t ok_seq[SWIN_OK_CACHE];          /* per-slot monotonic odd/even seqlock for lock-free reads */
    uint64_t ok_ttbr0[SWIN_OK_CACHE];        /* lock-free per-TTBR0 eligibility cache for swin-only (w == NULL) */
    uint64_t ok_gen[SWIN_OK_CACHE];          /* 0 = invalid, else ((gen + 1) << 1) | eligible */
    uint16_t live[MAXPAGES];
    struct {
        uint64_t va;
        const uint8_t *host;
        uint16_t pos;
    } slot[SLOTS];
} HvSharedWindow;

int hv_window_enabled(void) {
    return hv_knob[HV_K_EL0WINDOW];
}

int hv_window_win2_shift(void) {
    if (hv_knob[HV_K_EL0WINDOW] < 2 || hv_knob[HV_K_EL0WINDOW] == 3) return 0;
    int s = hv_knob[HV_K_WIN2];
    return (s >= 30 && s <= 36) ? s : 0;
}

int hv_kwindow_shift(void) {
    int s = hv_knob[HV_K_EL1WINDOW];
    return (s >= 30 && s <= 36) ? s : 0;
}

static void spin_lock(int *l) {
    while (__atomic_exchange_n(l, 1, __ATOMIC_ACQUIRE))
        while (__atomic_load_n(l, __ATOMIC_RELAXED)) {}
}
static void spin_unlock(int *l) { __atomic_store_n(l, 0, __ATOMIC_RELEASE); }

static void pool_lock(HvWindowPool *p) { spin_lock(&p->lock); }
static void pool_unlock(HvWindowPool *p) { spin_unlock(&p->lock); }
static void win_lock(HvWindow *w) { spin_lock(&w->lock); }
static void win_unlock(HvWindow *w) { spin_unlock(&w->lock); }
static void slab_lock(HvWin2Slab *s) { spin_lock(&s->lock); }
static void slab_unlock(HvWin2Slab *s) { spin_unlock(&s->lock); }

static uint64_t win_base_for(const HvWindow *w) {
    return (uint64_t)(uintptr_t)w->base - w->va_lo;
}

static inline int va_in_win1(const HvWindow *w, uint64_t va) {
    return va >= w->va_lo && va < w->va_hi;
}

static inline uint8_t *win_host_for(const HvWindow *w, uint64_t va) {
    if (va_in_win1(w, va)) return w->base + (va - w->va_lo);
    return NULL;
}

static inline void sync_cpu_win2(HvCpu *cpu, const HvWindow *w) {
    uint64_t t0 = ~0ull, b0 = 0, t1 = ~0ull, b1 = 0;
    if (w) {
        HvWin2Slab *s0 = __atomic_load_n(&w->win2[0], __ATOMIC_ACQUIRE);
        if (s0 && s0->base) {
            uint64_t lo = __atomic_load_n(&s0->lo, __ATOMIC_ACQUIRE);
            if (lo != ~0ull) {
                b0 = (uint64_t)(uintptr_t)s0->base - lo;
                t0 = lo >> s0->shift;
            }
        }
        HvWin2Slab *s1 = __atomic_load_n(&w->win2[1], __ATOMIC_ACQUIRE);
        if (s1 && s1->base) {
            uint64_t lo = __atomic_load_n(&s1->lo, __ATOMIC_ACQUIRE);
            if (lo != ~0ull) {
                b1 = (uint64_t)(uintptr_t)s1->base - lo;
                t1 = lo >> s1->shift;
            }
        }
    }
    cpu->win2_tag = t0;
    cpu->win2_base = b0;
    cpu->win2b_tag = t1;
    cpu->win2b_base = b1;
}

static inline void sync_cpu_kwin(HvCpu *cpu, const HvKernelWindow *kw) {
    if (kw && kw->base) {
        uint64_t lo = __atomic_load_n(&kw->lo, __ATOMIC_ACQUIRE);
        if (lo != ~0ull) {
            cpu->kwin_base = (uint64_t)(uintptr_t)kw->base - lo;
            cpu->kwin_tag = lo >> kw->shift;
            return;
        }
    }
    cpu->kwin_tag = ~0ull;
    cpu->kwin_base = 0;
}

static int kwin_reserve(HvMachine *m) {
    int shift = hv_kwindow_shift();
    if (!shift || !m || m->kwin) return 0;
    uint64_t size = 1ull << shift;
    void *p = mmap(NULL, size + 2 * WGUARD, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "henge: HV_EL1_WINDOW=%d (%llu GB) mmap failed; running without kernel window\n",
                shift, (unsigned long long)(size >> 30));
        hv_knob[HV_K_EL1WINDOW] = 0;
        return -1;
    }
    HvKernelWindow *kw = calloc(1, sizeof *kw);
    if (!kw) {
        munmap(p, size + 2 * WGUARD);
        hv_knob[HV_K_EL1WINDOW] = 0;
        return -1;
    }
    kw->base = (uint8_t *)p + WGUARD;
    kw->lo = ~0ull;
    kw->size = size;
    kw->shift = (uint32_t)shift;
    m->kwin = kw;
    fprintf(stderr, "henge: kernel-memory window: 1 x %llu GB TTBR1 direct RAM\n",
            (unsigned long long)(size >> 30));
    return 0;
}

static void kwin_free(HvMachine *m) {
    if (!m || !m->kwin) return;
    HvKernelWindow *kw = m->kwin;
    m->kwin = NULL;
    munmap(kw->base - WGUARD, kw->size + 2 * WGUARD);
    free(kw);
}

static inline void sync_cpu_swin(HvCpu *cpu, const HvSharedWindow *sw, int real) {
    uint64_t val = (sw && sw->base) ? (real ? ((uint64_t)(uintptr_t)sw->base - sw->va_lo) : HV_WINDOW_DUMMY_BASE) : 0;
    if (sw && sw->base && real) {
        for (int k = 0; k < 4; k++) {
            uint64_t msk = __atomic_load_n(&sw->confirmed[k], __ATOMIC_ACQUIRE) &
                           ~__atomic_load_n(&sw->rw_chunks[k], __ATOMIC_ACQUIRE);
            __atomic_store_n(&cpu->swin_mask[k], msk, __ATOMIC_RELEASE);
        }
    } else {
        for (int k = 0; k < 4; k++) __atomic_store_n(&cpu->swin_mask[k], 0, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&cpu->swin_base, val, __ATOMIC_SEQ_CST);
}

static void sw_blacklist_chunk_locked(HvSharedWindow *sw, HvMachine *m, uint32_t ch);

static int sw_l3_has_rw(HvMachine *m, uint64_t l2_desc) {
    if (!m || (l2_desc & 3ull) != 3ull) return 1;
    uint64_t l3_pa = l2_desc & 0x0000ffffffffc000ull;
    HvRam *r = m->main_ram;
    if (!r || l3_pa < r->pa || l3_pa + WPAGE - r->pa > r->size) {
        r = NULL;
        for (int i = 0; i < m->nram; i++) {
            if (l3_pa >= m->ram[i].pa && l3_pa + WPAGE - m->ram[i].pa <= m->ram[i].size) {
                r = &m->ram[i];
                break;
            }
        }
    }
    if (!r) return 1;
    const uint64_t *l3_host = (const uint64_t *)(const void *)(r->host + (l3_pa - r->pa));
    for (uint32_t i = 0; i < 2048u; i++) {
        uint64_t d = __atomic_load_n(&l3_host[i], __ATOMIC_RELAXED);
        if ((d & 3ull) != 3ull) continue;
        if (((d >> 6) & 3u) == 1u) return 1; /* EL0 RW leaf */
    }
    return 0;
}

static void sw_try_confirm_pending(HvCpu *cpu, HvSharedWindow *sw, uint64_t new_ttbr0) {
    uint64_t tbase = new_ttbr0 & 0x0000ffffffffffffull;
    if (!tbase) return;
    spin_lock(&sw->lock);
    uint64_t pany = sw->pending[0] | sw->pending[1] | sw->pending[2] | sw->pending[3];
    if (pany) {
        uint64_t matched[4];
        if (hv_mmu_match_shared_l2(cpu, new_ttbr0, WIN_SHARED_LO, sw->shared_attrs, sw->pending, sw->shared_l2, matched)) {
            int changed = 0;
            for (uint32_t w = 0; w < 4; w++) {
                uint64_t u = matched[w];
                while (u) {
                    uint32_t b = (uint32_t)__builtin_ctzll(u);
                    u &= u - 1;
                    uint32_t ch = w * 64u + b;
                    uint64_t bit = 1ull << b;
                    if (sw->seed_ttbr0[ch] == tbase) continue;
                    sw->pending[w] &= ~bit;
                    if (sw->rw_chunks[w] & bit) continue;
                    if (sw_l3_has_rw(cpu->m, sw->shared_l2[ch])) {
                        sw_blacklist_chunk_locked(sw, cpu->m, ch);
                    } else {
                        sw->confirmed[w] |= bit;
                        changed = 1;
                    }
                }
            }
            if (changed) __atomic_store_n(&sw->gen, sw->gen + 1, __ATOMIC_SEQ_CST);
        }
    }
    spin_unlock(&sw->lock);
}

static int sw_ttbr0_matches_live_locked(HvCpu *cpu, const HvSharedWindow *sw, uint64_t ttbr0, uint64_t *out_gen) {
    *out_gen = sw->gen;
    uint64_t req[4];
    uint64_t any = 0;
    for (int k = 0; k < 4; k++) {
        req[k] = (sw->live_chunks[k] | sw->confirmed[k]) & ~sw->rw_chunks[k];
        any |= req[k];
    }
    if (!any) return 1;
    uint64_t matched[4];
    (void)hv_mmu_match_shared_l2(cpu, ttbr0, WIN_SHARED_LO, sw->shared_attrs, req, sw->shared_l2, matched);
    return matched[0] == req[0] && matched[1] == req[1] &&
           matched[2] == req[2] && matched[3] == req[3];
}

/* Attach cpu->swin_base only if new_ttbr0 shares every live L2 chunk currently mapped in m->swin.
   Caches the verification result per HvWindow against sw->gen so steady-state switches cost 1 atomic load. */
static void swin_attach_for_ttbr0(HvCpu *cpu, HvWindow *w, uint64_t new_ttbr0) {
    HvSharedWindow *sw = (cpu && cpu->m) ? cpu->m->swin : NULL;
    if (!sw || !sw->base) {
        __atomic_store_n(&cpu->swin_base, 0, __ATOMIC_RELEASE);
        return;
    }
    if ((__atomic_load_n(&sw->pending[0], __ATOMIC_RELAXED) |
         __atomic_load_n(&sw->pending[1], __ATOMIC_RELAXED) |
         __atomic_load_n(&sw->pending[2], __ATOMIC_RELAXED) |
         __atomic_load_n(&sw->pending[3], __ATOMIC_RELAXED)) != 0)
        sw_try_confirm_pending(cpu, sw, new_ttbr0);
    uint64_t tbase = new_ttbr0 & 0x0000ffffffffffffull;
    uint32_t cidx = (uint32_t)(((tbase >> 14) ^ (tbase >> 22)) & (SWIN_OK_CACHE - 1u));
    for (int tries = 0; tries < 2; tries++) {
        uint64_t g = __atomic_load_n(&sw->gen, __ATOMIC_ACQUIRE);
        int ok = -1;
        if (w && w->swin_ok_gen == g) {
            ok = w->swin_eligible;
        } else if (!w && tbase) {
            uint64_t s1 = __atomic_load_n(&sw->ok_seq[cidx], __ATOMIC_ACQUIRE);
            if ((s1 & 1u) == 0 && s1 != 0) {
                uint64_t ct = __atomic_load_n(&sw->ok_ttbr0[cidx], __ATOMIC_RELAXED);
                uint64_t cg = __atomic_load_n(&sw->ok_gen[cidx], __ATOMIC_RELAXED);
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                if (__atomic_load_n(&sw->ok_seq[cidx], __ATOMIC_RELAXED) == s1 &&
                    ct == tbase && (cg >> 1) == g + 1) {
                    ok = (int)(cg & 1u);
                }
            }
        }
        if (ok < 0) {
            spin_lock(&sw->lock);
            ok = sw_ttbr0_matches_live_locked(cpu, sw, new_ttbr0, &g);
            if (!w && tbase) {
                uint64_t seq = __atomic_load_n(&sw->ok_seq[cidx], __ATOMIC_RELAXED);
                __atomic_store_n(&sw->ok_seq[cidx], seq + 1, __ATOMIC_RELAXED);
                __atomic_thread_fence(__ATOMIC_RELEASE);
                __atomic_store_n(&sw->ok_ttbr0[cidx], tbase, __ATOMIC_RELAXED);
                __atomic_store_n(&sw->ok_gen[cidx], ((g + 1) << 1) | (uint64_t)(ok != 0), __ATOMIC_RELAXED);
                __atomic_store_n(&sw->ok_seq[cidx], seq + 2, __ATOMIC_RELEASE);
            }
            spin_unlock(&sw->lock);
            if (w) {
                w->swin_eligible = (uint8_t)ok;
                w->swin_ok_gen = g;
            }
        }
        sync_cpu_swin(cpu, sw, ok);
        if (!ok || __atomic_load_n(&sw->gen, __ATOMIC_SEQ_CST) == g) return;
        if (w) w->swin_ok_gen = 0;
    }
    sync_cpu_swin(cpu, sw, 0);
}

static int swin_reserve(HvMachine *m) {
    if (!m || m->swin) return 0;
    uint64_t size = 8ull << 30;
    void *p = mmap(NULL, size + 2 * WGUARD, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return -1;
    HvSharedWindow *sw = calloc(1, sizeof *sw);
    if (!sw) {
        munmap(p, size + 2 * WGUARD);
        return -1;
    }
    sw->base = (uint8_t *)p + WGUARD;
    sw->va_lo = WIN_SHARED_LO;
    sw->va_hi = WIN_SHARED_LO + size;
    sw->size = size;
    sw->gen = 1;
    m->swin = sw;
    return 0;
}

static void swin_free(HvMachine *m) {
    if (!m || !m->swin) return;
    HvSharedWindow *sw = m->swin;
    m->swin = NULL;
    munmap(sw->base - WGUARD, sw->size + 2 * WGUARD);
    free(sw);
}

static uint32_t sw_hash(uint64_t va) { return (uint32_t)((va >> HV_TLB_PAGE_BITS) * 0x9e3779b97f4a7c15ull >> 48); }

static int sw_find(const HvSharedWindow *sw, uint64_t va) {
    for (uint32_t i = sw_hash(va); sw->slot[i].va; i = (i + 1) & (SLOTS - 1))
        if (sw->slot[i].va == va) return (int)i;
    return -1;
}

static void sw_erase(HvSharedWindow *sw, uint32_t i) {
    uint64_t eva = sw->slot[i].va;
    if (eva >= sw->va_lo && eva < sw->va_hi) {
        uint32_t ch = (uint32_t)((eva - sw->va_lo) >> 25);
        if (ch < WIN_SHARED_CHUNKS && sw->chunk_pages[ch] && --sw->chunk_pages[ch] == 0)
            sw->live_chunks[ch >> 6] &= ~(1ull << (ch & 63));
    }
    uint32_t p = sw->slot[i].pos;
    uint32_t last = sw->live[--sw->n];
    if (p != sw->n) {
        sw->live[p] = (uint16_t)last;
        sw->slot[last].pos = (uint16_t)p;
    }
    sw->slot[i].va = 0;
    for (uint32_t j = (i + 1) & (SLOTS - 1); sw->slot[j].va; j = (j + 1) & (SLOTS - 1)) {
        uint32_t h = sw_hash(sw->slot[j].va);
        if (((j - h) & (SLOTS - 1)) >= ((j - i) & (SLOTS - 1))) {
            sw->slot[i] = sw->slot[j];
            sw->live[sw->slot[i].pos] = (uint16_t)i;
            sw->slot[j].va = 0;
            i = j;
        }
    }
}

static void sw_unmap_range(const HvSharedWindow *sw, uint64_t va, uint64_t len) {
    if (!len || va < sw->va_lo || va >= sw->va_hi) return;
    uint64_t max_len = sw->va_hi - va;
    if (len > max_len) len = max_len;
    mmap(sw->base + (va - sw->va_lo), (size_t)len, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
}

static void sw_drop_all_locked(HvSharedWindow *sw, HvMachine *m) {
    if (sw->n) {
        if (sw->n <= 64) {
            uint64_t min_p = ~0ull, max_p = 0;
            for (uint32_t k = 0; k < sw->n; k++) {
                uint32_t i = sw->live[k];
                uint64_t va = sw->slot[i].va;
                if (va < min_p) min_p = va;
                if (va + WPAGE > max_p) max_p = va + WPAGE;
                sw->slot[i].va = 0;
            }
            if (max_p > min_p) sw_unmap_range(sw, min_p, max_p - min_p);
        } else {
            for (uint32_t k = 0; k < sw->n; k++) sw->slot[sw->live[k]].va = 0;
            mmap(sw->base, sw->size, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
        }
        sw->n = 0;
        sw->evict_cursor = 0;
    }
    sw->shared_attrs = 0;
    for (int i = 0; i < 4; i++) sw->confirmed[i] = 0, sw->pending[i] = 0, sw->live_chunks[i] = 0, sw->rw_chunks[i] = 0;
    for (uint32_t c = 0; c < WIN_SHARED_CHUNKS; c++)
        sw->seed_ttbr0[c] = 0, sw->shared_l2[c] = 0, sw->chunk_pages[c] = 0;
    __atomic_store_n(&sw->gen, sw->gen + 1, __ATOMIC_SEQ_CST);
    if (m) {
        for (int c = 0; c < m->ncpus; c++) {
            if (!m->cpus[c]) continue;
            for (int k = 0; k < 4; k++) __atomic_store_n(&m->cpus[c]->swin_mask[k], 0, __ATOMIC_RELEASE);
        }
    }
}

static void sw_blacklist_chunk_locked(HvSharedWindow *sw, HvMachine *m, uint32_t ch) {
    uint64_t bit = 1ull << (ch & 63u);
    sw->rw_chunks[ch >> 6] |= bit;
    sw->confirmed[ch >> 6] &= ~bit;
    sw->pending[ch >> 6] &= ~bit;
    if (sw->chunk_pages[ch]) {
        uint64_t lo = sw->va_lo + ((uint64_t)ch << 25);
        uint64_t hi = lo + L2_REGION_BYTES;
        if (hi > sw->va_hi) hi = sw->va_hi;
        uint64_t min_p = hi, max_p = lo;
        uint32_t dropped = 0;
        for (uint32_t k = 0; k < sw->n;) {
            uint32_t idx = sw->live[k];
            uint64_t p = sw->slot[idx].va;
            if (p >= lo && p < hi) {
                if (p < min_p) min_p = p;
                if (p + WPAGE > max_p) max_p = p + WPAGE;
                dropped++;
                sw_erase(sw, idx);
                continue;
            }
            k++;
        }
        if (dropped > 0 && max_p > min_p) sw_unmap_range(sw, min_p, max_p - min_p);
    }
    sw->live_chunks[ch >> 6] &= ~bit;
    __atomic_store_n(&sw->gen, sw->gen + 1, __ATOMIC_SEQ_CST);
    if (m) {
        for (int c = 0; c < m->ncpus; c++)
            if (m->cpus[c]) __atomic_fetch_and(&m->cpus[c]->swin_mask[ch >> 6], ~bit, __ATOMIC_RELEASE);
    }
}

/* Zero-SIGBUS discovery and RW-chunk blacklisting for HV_EL0_WINDOW=2 (called from hv_tlb_refill).
   Confirms 32 MB shared chunks only when >=2 real TTBR0s share the exact L2 descriptor AND every
   valid EL0 leaf in that L3 page is strictly read-only, eliminating __DATA_DIRTY fallback storms. */
HV_PRESERVE_MOST void hv_swin_note_refill(HvCpu *cpu, uint64_t va, int writable) {
    HvMachine *m = cpu ? cpu->m : NULL;
    HvSharedWindow *sw = m ? m->swin : NULL;
    if (!sw || !sw->base || va < sw->va_lo || va >= sw->va_hi) return;
    uint32_t ch = (uint32_t)((va - sw->va_lo) >> 25);
    if (ch >= WIN_SHARED_CHUNKS) return;
    uint64_t bit = 1ull << (ch & 63u);
    if (writable) {
        if (__atomic_load_n(&sw->rw_chunks[ch >> 6], __ATOMIC_RELAXED) & bit) return;
        spin_lock(&sw->lock);
        if (!(sw->rw_chunks[ch >> 6] & bit)) sw_blacklist_chunk_locked(sw, m, ch);
        spin_unlock(&sw->lock);
        return;
    }
    if (__atomic_load_n(&sw->rw_chunks[ch >> 6], __ATOMIC_RELAXED) & bit) return;
    if (__atomic_load_n(&cpu->swin_mask[ch >> 6], __ATOMIC_RELAXED) & bit) return;
    uint64_t sb = __atomic_load_n(&cpu->swin_base, __ATOMIC_ACQUIRE);
    if (!sb || sb == HV_WINDOW_DUMMY_BASE) return;
    uint64_t tbase = cpu->ttbr0_el1 & 0x0000ffffffffffffull;
    if (!tbase) return;
    uint64_t la = 0, ld = 0;
    if (!hv_mmu_read_user_l2_desc(cpu, cpu->ttbr0_el1, WIN_SHARED_LO, ch, &la, &ld)) return;
    spin_lock(&sw->lock);
    if (sw->rw_chunks[ch >> 6] & bit) {
        spin_unlock(&sw->lock);
        return;
    }
    if (sw->confirmed[ch >> 6] & bit) {
        if (la == sw->shared_attrs && ld == sw->shared_l2[ch]) {
            __atomic_fetch_or(&cpu->swin_mask[ch >> 6], bit, __ATOMIC_RELEASE);
        } else {
            sync_cpu_swin(cpu, sw, 0);
            HvWindow *cw = cpu->pc_state ? __atomic_load_n(&cpu->pc_state->win, __ATOMIC_ACQUIRE) : NULL;
            if (cw) cw->swin_eligible = 0, cw->swin_ok_gen = 0;
        }
        spin_unlock(&sw->lock);
        return;
    }
    if (sw->seed_ttbr0[ch] == 0) {
        if (!sw->shared_attrs) sw->shared_attrs = la;
        if (la == sw->shared_attrs) {
            sw->seed_ttbr0[ch] = tbase;
            sw->shared_l2[ch] = ld;
            sw->pending[ch >> 6] |= bit;
        }
    } else if (sw->seed_ttbr0[ch] != tbase && sw->shared_l2[ch] == ld && sw->shared_attrs == la) {
        sw->pending[ch >> 6] &= ~bit;
        if (sw_l3_has_rw(m, ld)) {
            sw_blacklist_chunk_locked(sw, m, ch);
        } else {
            sw->confirmed[ch >> 6] |= bit;
            __atomic_store_n(&sw->gen, sw->gen + 1, __ATOMIC_SEQ_CST);
            __atomic_fetch_or(&cpu->swin_mask[ch >> 6], bit, __ATOMIC_RELEASE);
        }
    }
    spin_unlock(&sw->lock);
}

static void sort_u64(uint64_t *a, uint32_t n) {
    /* In-place shellsort (Ciura gaps): zero recursion, zero libc qsort callback overhead, ~8 KB stack max. */
    static const uint16_t gaps[] = {701, 301, 132, 57, 23, 10, 4, 1};
    for (unsigned g = 0; g < sizeof gaps / sizeof gaps[0]; g++) {
        uint32_t gap = gaps[g];
        for (uint32_t i = gap; i < n; i++) {
            uint64_t v = a[i];
            uint32_t j = i;
            while (j >= gap && a[j - gap] > v) {
                a[j] = a[j - gap];
                j -= gap;
            }
            a[j] = v;
        }
    }
}

static void sw_evict_some_locked(HvSharedWindow *sw, uint32_t count) {
    if (!sw->n) return;
    if (count >= sw->n) {
        sw_drop_all_locked(sw, NULL);
        return;
    }
    uint64_t vas[EVICT_BATCH];
    if (count > EVICT_BATCH) count = EVICT_BATCH;
    uint32_t nv = 0;
    for (uint32_t evicted = 0; evicted < count && sw->n > 0; evicted++) {
        if (sw->evict_cursor >= sw->n) sw->evict_cursor = 0;
        uint32_t idx = sw->live[sw->evict_cursor];
        vas[nv++] = sw->slot[idx].va;
        sw_erase(sw, idx);
        sw->evict_cursor++;
    }
    sort_u64(vas, nv);
    uint64_t run_lo = 0, run_hi = 0;
    for (uint32_t k = 0; k < nv; k++) {
        uint64_t va = vas[k];
        if (run_hi && va == run_hi) {
            run_hi += WPAGE;
        } else {
            if (run_hi) sw_unmap_range(sw, run_lo, run_hi - run_lo);
            run_lo = va;
            run_hi = va + WPAGE;
        }
    }
    if (run_hi) sw_unmap_range(sw, run_lo, run_hi - run_lo);
}

static uint32_t sw_drop_range(HvSharedWindow *sw, uint64_t va_masked, uint64_t len, int *hits_l2_out) {
    if (hits_l2_out) *hits_l2_out = 0;
    if (!sw || !len || va_masked >= sw->va_hi) return 0;
    uint64_t end = len >= sw->va_hi - va_masked ? sw->va_hi : va_masked + len;
    if (end <= sw->va_lo) return 0;
    uint64_t first = (va_masked > sw->va_lo ? va_masked : sw->va_lo) & ~(WPAGE - 1);
    uint64_t end_pg = (end + WPAGE - 1) & ~(WPAGE - 1);
    if (end_pg > sw->va_hi || end_pg < first) end_pg = sw->va_hi;
    uint32_t dropped = 0;
    int hits_l2 = 0;
    spin_lock(&sw->lock);
    uint32_t c0 = (uint32_t)((first - sw->va_lo) >> 25);
    uint32_t c1 = (uint32_t)(((end_pg - 1u) - sw->va_lo) >> 25);
    for (uint32_t c = c0; c <= c1 && c < WIN_SHARED_CHUNKS; c++) {
        if (((sw->confirmed[c >> 6] | sw->live_chunks[c >> 6]) >> (c & 63)) & 1u) {
            hits_l2 = 1;
            break;
        }
    }
    if (sw->n) {
        uint64_t min_p = end_pg, max_p = first;
        if (((end_pg - first) >> HV_TLB_PAGE_BITS) > sw->n) {
            for (uint32_t k = 0; k < sw->n;) {
                uint32_t i = sw->live[k];
                uint64_t p = sw->slot[i].va;
                if (p >= first && p < end_pg) {
                    if (p < min_p) min_p = p;
                    if (p + WPAGE > max_p) max_p = p + WPAGE;
                    dropped++;
                    sw_erase(sw, i);
                    continue;
                }
                k++;
            }
        } else {
            for (uint64_t p = first; p < end_pg; p += WPAGE) {
                int i = sw_find(sw, p);
                if (i < 0) continue;
                if (p < min_p) min_p = p;
                if (p + WPAGE > max_p) max_p = p + WPAGE;
                dropped++;
                sw_erase(sw, (uint32_t)i);
            }
        }
        if (dropped > 0 && max_p > min_p) sw_unmap_range(sw, min_p, max_p - min_p);
    }
    spin_unlock(&sw->lock);
    if (hits_l2_out) *hits_l2_out = hits_l2;
    return dropped;
}

static int sw_try_drop_fast(HvSharedWindow *sw, uint64_t lo, uint64_t len) {
    if (!sw || !len || lo >= sw->va_hi) return 1;
    uint64_t end = len >= sw->va_hi - lo ? sw->va_hi : lo + len;
    if (end <= sw->va_lo) return 1;
    if (len > 16u * WPAGE) return 0;
    uint64_t first = (lo > sw->va_lo ? lo : sw->va_lo) & ~(WPAGE - 1);
    uint64_t end_pg = (end + WPAGE - 1) & ~(WPAGE - 1);
    if (end_pg > sw->va_hi || end_pg < first) end_pg = sw->va_hi;
    spin_lock(&sw->lock);
    int hit = 0;
    if (sw->n) {
        for (uint64_t pg = first; pg < end_pg; pg += WPAGE) {
            if (sw_find(sw, pg) >= 0) {
                hit = 1;
                break;
            }
        }
    }
    spin_unlock(&sw->lock);
    return !hit;
}

/* Only called while holding win_lock(w) on an idle window (w->refcount == 0). */
static inline void reset_win_meta_locked(HvWindow *w) {
    w->win2_cand_tag = 0;
    w->win2_cand_cnt = 0;
    for (int i = 0; i < 4; i++) __atomic_store_n(&w->win2_bad_tags[i], 0, __ATOMIC_RELAXED);
    __atomic_store_n(&w->win2_bad_next, 0, __ATOMIC_RELAXED);
    w->swin_ok_gen = 0;
    w->swin_eligible = 0;
}

static uint32_t slab_hash(uint64_t va) {
    return (uint32_t)(((va >> HV_TLB_PAGE_BITS) * 0x9e3779b97f4a7c15ull) >> 48) & (SLOTS - 1);
}

static int slab_find(const HvWin2Slab *s, uint64_t va) {
    for (uint32_t i = slab_hash(va), k = 0; k < SLOTS; i = (i + 1) & (SLOTS - 1), k++) {
        if (s->slot[i].va == va) return (int)i;
        if (!s->slot[i].va) return -1;
    }
    return -1;
}

static void slab_erase(HvWin2Slab *s, uint32_t i) {
    if (s->slot[i].rw && s->rw_n) s->rw_n--;
    uint16_t p = s->slot[i].pos;
    uint16_t last = s->live[--s->n];
    if (p < s->n) {
        s->live[p] = last;
        s->slot[last].pos = p;
    }
    s->slot[i].va = 0;
    s->slot[i].rw = 0;
    for (uint32_t j = (i + 1) & (SLOTS - 1); s->slot[j].va; j = (j + 1) & (SLOTS - 1)) {
        uint32_t h = slab_hash(s->slot[j].va);
        int stays = i <= j ? h > i && h <= j : h > i || h <= j;
        if (!stays) {
            s->slot[i] = s->slot[j];
            s->live[s->slot[i].pos] = (uint16_t)i;
            s->slot[j].va = 0;
            s->slot[j].rw = 0;
            i = j;
        }
    }
}

static void slab_unmap_range(const HvWin2Slab *s, uint64_t va, uint64_t len) {
    if (!len || s->lo == ~0ull || va < s->lo || va >= s->hi) return;
    uint64_t max_len = s->hi - va;
    if (len > max_len) len = max_len;
    mmap(s->base + (va - s->lo), (size_t)len, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
}

static void slab_drop_all_locked(HvWin2Slab *s) {
    if (!s->n) return;
    if (s->n <= 64) {
        uint64_t min_p = ~0ull, max_p = 0;
        for (uint32_t k = 0; k < s->n; k++) {
            uint32_t i = s->live[k];
            uint64_t va = s->slot[i].va;
            if (va < min_p) min_p = va;
            if (va + WPAGE > max_p) max_p = va + WPAGE;
            s->slot[i].va = 0;
            s->slot[i].rw = 0;
        }
        if (max_p > min_p) slab_unmap_range(s, min_p, max_p - min_p);
    } else {
        for (uint32_t k = 0; k < s->n; k++) {
            uint32_t i = s->live[k];
            s->slot[i].va = 0;
            s->slot[i].rw = 0;
        }
        mmap(s->base, s->size, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    }
    s->n = 0;
    s->rw_n = 0;
    s->evict_cursor = 0;
}

static void slab_evict_some_locked(HvWin2Slab *s, uint32_t count) {
    if (!s->n) return;
    if (count >= s->n) {
        slab_drop_all_locked(s);
        return;
    }
    uint64_t vas[EVICT_BATCH];
    if (count > EVICT_BATCH) count = EVICT_BATCH;
    uint32_t nv = 0;
    for (uint32_t evicted = 0; evicted < count && s->n > 0; evicted++) {
        if (s->evict_cursor >= s->n) s->evict_cursor = 0;
        uint32_t idx = s->live[s->evict_cursor];
        vas[nv++] = s->slot[idx].va;
        slab_erase(s, idx);
        s->evict_cursor++;
    }
    sort_u64(vas, nv);
    uint64_t run_lo = 0, run_hi = 0;
    for (uint32_t k = 0; k < nv; k++) {
        uint64_t va = vas[k];
        if (run_hi && va == run_hi) {
            run_hi += WPAGE;
        } else {
            if (run_hi) slab_unmap_range(s, run_lo, run_hi - run_lo);
            run_lo = va;
            run_hi = va + WPAGE;
        }
    }
    if (run_hi) slab_unmap_range(s, run_lo, run_hi - run_lo);
}

static inline int range_overlaps_slab(const HvWin2Slab *s, uint64_t va_masked, uint64_t len) {
    if (!s->base || !s->n || s->lo == ~0ull || !len) return 0;
    if (va_masked >= s->hi) return 0;
    uint64_t end = len >= s->hi - va_masked ? s->hi : va_masked + len;
    return end > s->lo;
}

static void slab_drop_range_locked(HvWin2Slab *s, uint64_t va, uint64_t len) {
    if (!s->n || !len || s->lo == ~0ull || va >= s->hi) return;
    uint64_t end = len >= s->hi - va ? s->hi : va + len;
    if (end <= s->lo) return;
    uint64_t first = (va > s->lo ? va : s->lo) & ~(WPAGE - 1);
    uint64_t end_pg = (end + WPAGE - 1) & ~(WPAGE - 1);
    if (end_pg > s->hi || end_pg < first) end_pg = s->hi;
    uint32_t dropped = 0;
    uint64_t min_p = end_pg, max_p = first;
    if (((end_pg - first) >> HV_TLB_PAGE_BITS) > s->n) {
        for (uint32_t k = 0; k < s->n;) {
            uint32_t i = s->live[k];
            uint64_t p = s->slot[i].va;
            if (p >= first && p < end_pg) {
                if (p < min_p) min_p = p;
                if (p + WPAGE > max_p) max_p = p + WPAGE;
                dropped++;
                slab_erase(s, i);
                continue;
            }
            k++;
        }
    } else {
        for (uint64_t p = first; p < end_pg; p += WPAGE) {
            int i = slab_find(s, p);
            if (i < 0) continue;
            if (p < min_p) min_p = p;
            if (p + WPAGE > max_p) max_p = p + WPAGE;
            dropped++;
            slab_erase(s, (uint32_t)i);
        }
    }
    if (dropped > 0 && max_p > min_p) slab_unmap_range(s, min_p, max_p - min_p);
}

/* Detach and unmap all win2 slabs owned by an idle window. Caller holds pool->lock (and NOT w->lock), w->refcount == 0. */
static void detach_win2_slabs_pool_locked(HvWindow *w) {
    for (int k = 0; k < 2; k++) {
        HvWin2Slab *s = w->win2[k];
        if (!s) continue;
        __atomic_store_n(&w->win2[k], NULL, __ATOMIC_RELEASE);
        slab_lock(s);
        slab_drop_all_locked(s);
        __atomic_store_n(&s->lo, ~0ull, __ATOMIC_RELEASE);
        s->hi = 0;
        s->owner = NULL;
        s->last_used = 0;
        slab_unlock(s);
    }
}

static inline void touch_win2_slabs_pool_locked(HvWindow *w, uint64_t clk) {
    for (int k = 0; k < 2; k++) {
        HvWin2Slab *s = w->win2[k];
        if (s) s->last_used = clk;
    }
}

static uint32_t hash(uint64_t va) {
    return (uint32_t)(((va >> HV_TLB_PAGE_BITS) * 0x9e3779b97f4a7c15ull) >> 48) & (SLOTS - 1);
}

static int find(HvWindow *w, uint64_t va) {
    for (uint32_t i = hash(va), k = 0; k < SLOTS; i = (i + 1) & (SLOTS - 1), k++) {
        if (w->slot[i].va == va) return (int)i;
        if (!w->slot[i].va) return -1;
    }
    return -1;
}

/* Remove slot i, moving later entries of its run back (no tombstones). */
static void erase(HvWindow *w, uint32_t i) {
    if (w->slot[i].rw && w->rw_n) w->rw_n--;
    uint16_t p = w->slot[i].pos;
    uint16_t last = w->live[--w->n];
    if (p < w->n) {
        w->live[p] = last;
        w->slot[last].pos = p;
    }
    w->slot[i].va = 0;
    for (uint32_t j = (i + 1) & (SLOTS - 1); w->slot[j].va; j = (j + 1) & (SLOTS - 1)) {
        uint32_t h = hash(w->slot[j].va);
        /* j's entry moves back to i unless its home lies cyclically in (i, j] */
        int stays = i <= j ? h > i && h <= j : h > i || h <= j;
        if (!stays) {
            w->slot[i] = w->slot[j];
            w->live[w->slot[i].pos] = (uint16_t)i;
            w->slot[j].va = 0;
            i = j;
        }
    }
}

static void unmap_range(HvWindow *w, uint64_t va, uint64_t len) {
    uint8_t *p = win_host_for(w, va);
    if (p) mmap(p, len, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
}

static void unmap_page(HvWindow *w, uint64_t va) {
    unmap_range(w, va, WPAGE);
}

static void drop_all_locked(HvWindow *w) {
    if (!w->n) return;
    if (w->n > 64) {
        mmap(w->base, w->size, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
        for (uint32_t k = 0; k < w->n; k++) w->slot[w->live[k]].va = 0;
    } else {
        uint64_t w1_min = ~0ull, w1_max = 0;
        for (uint32_t k = 0; k < w->n; k++) {
            uint32_t i = w->live[k];
            uint64_t va = w->slot[i].va;
            if (va < w1_min) w1_min = va;
            if (va + WPAGE > w1_max) w1_max = va + WPAGE;
            w->slot[i].va = 0;
        }
        if (w1_min < w1_max) unmap_range(w, w1_min, w1_max - w1_min);
    }
    w->n = 0;
    w->rw_n = 0;
    w->evict_cursor = 0;
    w->shared_attrs = 0;
    for (int k = 0; k < 4; k++) w->shared_mask[k] = 0;
}

/* Partial clock eviction: sweep count entries from evict_cursor, sort VAs on stack, and coalesce
   contiguous runs into single PROT_NONE mmap calls instead of issuing ~1000 individual syscalls. */
static void evict_some_locked(HvWindow *w, uint32_t count) {
    if (!w->n) return;
    if (count >= w->n) {
        drop_all_locked(w);
        return;
    }
    uint64_t vas[EVICT_BATCH];
    if (count > EVICT_BATCH) count = EVICT_BATCH;
    uint32_t nv = 0;
    for (uint32_t evicted = 0; evicted < count && w->n > 0; evicted++) {
        if (w->evict_cursor >= w->n) w->evict_cursor = 0;
        uint32_t idx = w->live[w->evict_cursor];
        vas[nv++] = w->slot[idx].va;
        erase(w, idx);
        /* erase() moved live[w->n] into live[evict_cursor]; stepping past it sweeps oldest entries. */
        w->evict_cursor++;
    }
    sort_u64(vas, nv);
    uint64_t run_lo = 0, run_hi = 0;
    for (uint32_t k = 0; k < nv; k++) {
        uint64_t va = vas[k];
        if (run_hi && va == run_hi) {
            run_hi += WPAGE;
        } else {
            if (run_hi) unmap_range(w, run_lo, run_hi - run_lo);
            run_lo = va;
            run_hi = va + WPAGE;
        }
    }
    if (run_hi) unmap_range(w, run_lo, run_hi - run_lo);
}

static void drop_except_locked(HvWindow *w, uint64_t lo, const uint64_t *keep, uint32_t nchunks) {
    if (!w->n) return;
    uint64_t hi = lo + ((uint64_t)nchunks << 25);
    uint32_t below_n = 0, above_n = 0;
    uint64_t below_min = ~0ull, below_max = 0, above_min = ~0ull, above_max = 0;
    /* Coalesce non-kept pages inside [lo, hi) (e.g. per-process writable dyld __DATA chunks) into
       bulk 32 MB chunk-run unmaps instead of issuing one mmap(PROT_NONE) syscall per 16 KB page. */
    uint64_t drop_chunks[4] = {0, 0, 0, 0};
    for (uint32_t k = 0; k < w->n;) {
        uint32_t i = w->live[k];
        uint64_t va = w->slot[i].va, c = (va - lo) >> 25;
        if (!(va >= lo && c < nchunks && (keep[c / 64] >> (c % 64) & 1))) {
            if (va < lo) {
                if (va < below_min) below_min = va;
                if (va + WPAGE > below_max) below_max = va + WPAGE;
                below_n++;
            } else if (va >= hi) {
                if (va < above_min) above_min = va;
                if (va + WPAGE > above_max) above_max = va + WPAGE;
                above_n++;
            } else if (c < 256) {
                drop_chunks[c / 64] |= 1ull << (c % 64);
            } else {
                unmap_page(w, va);
            }
            erase(w, i); /* moves the last live entry into live[k]: check k again */
            continue;
        }
        k++;
    }
    if (below_n == 1) unmap_page(w, below_min);
    else if (below_n > 1) unmap_range(w, below_min, below_max - below_min);
    if (above_n == 1) unmap_page(w, above_min);
    else if (above_n > 1) unmap_range(w, above_min, above_max - above_min);
    if (drop_chunks[0] | drop_chunks[1] | drop_chunks[2] | drop_chunks[3]) {
        uint32_t lim = nchunks < 256u ? nchunks : 256u;
        uint32_t c = 0;
        while (c < lim) {
            if (!((drop_chunks[c / 64] >> (c % 64)) & 1ull)) { c++; continue; }
            uint32_t c0 = c++;
            while (c < lim && ((drop_chunks[c / 64] >> (c % 64)) & 1ull)) c++;
            uint64_t rlo = lo + ((uint64_t)c0 << 25);
            uint64_t rhi = lo + ((uint64_t)c << 25);
            if (rlo < w->va_lo) rlo = w->va_lo;
            if (rhi > w->va_hi) rhi = w->va_hi;
            if (rlo < rhi) unmap_range(w, rlo, rhi - rlo);
        }
    }
    if (lo == WIN_SHARED_LO && nchunks == WIN_SHARED_CHUNKS) {
        for (int s = 0; s < 4; s++) w->shared_mask[s] &= keep[s];
    } else {
        w->shared_attrs = 0;
        for (int s = 0; s < 4; s++) w->shared_mask[s] = 0;
    }
}

static void drop_subrange_locked(HvWindow *w, uint64_t va, uint64_t len, uint64_t r_lo, uint64_t r_hi) {
    if (!w->n || !len || va >= r_hi) return;
    uint64_t end = len >= r_hi - va ? r_hi : va + len;
    if (end <= r_lo) return;
    uint64_t first = (va > r_lo ? va : r_lo) & ~(WPAGE - 1);
    uint64_t end_pg = (end + WPAGE - 1) & ~(WPAGE - 1);
    if (end_pg > r_hi) end_pg = r_hi;
    uint32_t dropped = 0;
    uint64_t min_p = end_pg, max_p = first;
    if (((end_pg - first) >> HV_TLB_PAGE_BITS) > w->n) { /* fewer live entries than pages in range: walk live[] */
        for (uint32_t k = 0; k < w->n;) {
            uint32_t i = w->live[k];
            uint64_t p = w->slot[i].va;
            if (p >= first && p < end_pg) {
                if (p < min_p) min_p = p;
                if (p + WPAGE > max_p) max_p = p + WPAGE;
                dropped++;
                erase(w, i);
                continue;
            }
            k++;
        }
    } else {
        for (uint64_t p = first; p < end_pg; p += WPAGE) {
            int i = find(w, p);
            if (i < 0) continue;
            if (p < min_p) min_p = p;
            if (p + WPAGE > max_p) max_p = p + WPAGE;
            dropped++;
            erase(w, (uint32_t)i);
        }
    }
    if (dropped == 1) unmap_page(w, min_p);
    else if (dropped > 1) unmap_range(w, min_p, max_p - min_p);
}

static void drop_range_locked(HvWindow *w, uint64_t va, uint64_t len) {
    if (!w->n || !len) return;
    va &= 0x00ffffffffffffffull; /* tagged: by the low 56 bits, as the TLB */
    drop_subrange_locked(w, va, len, w->va_lo, w->va_hi);
}

static int window_layout(int mode, uint64_t *va_lo, uint64_t *size) {
    /* Return the full usable guest span covered by put_win_check(); callers reserve
       size + 2*WGUARD with base = p + WGUARD so both [-WGUARD, 0) and [size, size+WGUARD)
       are PROT_NONE guard zones and the top 32 KB of the window (e.g. macOS stacks near 6 GB)
       maps cleanly instead of overflowing past the mmap reservation. */
    if (mode == 2) {
        *va_lo = 1ull << 32; /* 4 GB: skips unmapped __PAGEZERO */
        *size = 1ull << 31;  /* full 2 GB: [4 GB, 6 GB) + global 8 GB RO swin */
        return 1;
    }
    if (mode == 4) {
        *va_lo = 1ull << 32;
        *size = 1ull << 32; /* full 4 GB: [4 GB, 8 GB) */
        return 1;
    }
    if (mode == 8) {
        *va_lo = 1ull << 32;
        *size = 2ull << 32; /* full 8 GB: [4 GB, 12 GB) */
        return 1;
    }
    if (mode == 16) {
        *va_lo = 1ull << 32;
        *size = 4ull << 32; /* full 16 GB: [4 GB, 20 GB) */
        return 1;
    }
    if (mode == 12) {
        *va_lo = 0;
        *size = 3ull << 32; /* full 12 GB: [0, 12 GB) */
        return 1;
    }
    if (mode >= 30 && mode <= 40) {
        *va_lo = 0;
        *size = 1ull << mode;
        return 1;
    }
    return 0;
}

static int pool_target_count(uint64_t va_lo, uint64_t size, int ncpus) {
    const char *env = getenv("HV_EL0_WINDOW_POOL");
    if (env && *env) {
        int v = atoi(env);
        if (v < 1) v = 1;
        if (v > HV_WINDOW_POOL_MAX) v = HV_WINDOW_POOL_MAX;
        return v;
    }
    int want = (int)(HV_WINDOW_DEFAULT_VA_BUDGET / size);
    if (want < 1) want = 1;
    if (want > HV_WINDOW_POOL_MAX) want = HV_WINDOW_POOL_MAX;
    if (va_lo == 0 && size <= (4ull << 30)) {
        int cap = ncpus > 4 ? ncpus : 4;
        if (want > cap) want = cap;
    }
    return want;
}

int hv_window_reserve(HvMachine *m, int ncpus) {
    if (!m) return 0;
    kwin_reserve(m);
    int mode = hv_window_enabled();
    if (!mode) return 0;
    if (mode == 1 || mode == 3) {
        if (m->swin) return 0;
        if (swin_reserve(m) != 0) {
            fprintf(stderr, "henge: HV_EL0_WINDOW=%d global 8 GB swin mmap failed; running without windows\n", mode);
            hv_knob[HV_K_EL0WINDOW] = 0;
            return -1;
        }
        hv_knob[HV_K_WIN2] = 0;
        fprintf(stderr, "henge: user-memory shared window%s: 1 x 8 GB RO swin [6 GB, 14 GB) (8 GB total VA)\n",
                mode == 3 ? " (const-VA RO only)" : " only");
        return 0;
    }
    if (m->win_pool) return 0;
    uint64_t va_lo = 0, size = 0;
    if (!window_layout(mode, &va_lo, &size)) {
        fprintf(stderr, "henge: unsupported HV_EL0_WINDOW=%d (expected 1, 2, 3, 4, 8, 16, 12, or 30..40); running without windows\n", mode);
        hv_knob[HV_K_EL0WINDOW] = 0;
        return -1;
    }
    if (m->main_ram)
        fprintf(stderr, "henge: guest main RAM at host %p (%llu GB)\n", (void *)m->main_ram->host,
                (unsigned long long)(m->main_ram->size >> 30));
    HvWindowPool *pool = calloc(1, sizeof *pool);
    if (!pool) return -1;
    pool->va_lo = va_lo;
    pool->size = size;
    int want = pool_target_count(va_lo, size, ncpus);
    int min_win = ncpus > 1 ? ncpus : 1;
    if (mode == 34 && min_win > 3) min_win = 3; /* 3 x 16 GB = 48 GB fits inside Chickadee's 55 GB Zero-JIT VA with 7 GB headroom */
    if (min_win > HV_WINDOW_POOL_MAX) min_win = HV_WINDOW_POOL_MAX;
retry_mode:;
    /* Hold a temporary VA headroom guard while reserving windows so Metal/iOS allocators never starve. */
    uint64_t headroom = size >= (32ull << 30) ? (8ull << 30) : size >= (8ull << 30) ? (4ull << 30) : (2ull << 30);
    void *guard = mmap(NULL, headroom, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (guard == MAP_FAILED && headroom > (2ull << 30)) {
        headroom = 2ull << 30;
        guard = mmap(NULL, headroom, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    }
    int win2_shift = hv_window_win2_shift();
    uint64_t win2_sz = win2_shift ? (1ull << win2_shift) : 0;
    const char *pool_env = getenv("HV_EL0_WINDOW_POOL");
    /* Largest-first VA bin-packing: reserve big win2 slabs BEFORE swin and smaller primary windows
       so iOS's 40-50 GB high-VA hole is never fragmented before large slabs are attempted. */
    if (win2_shift && pool->nslabs == 0) {
        uint64_t slab_total_sz = win2_sz + 2 * WGUARD;
        int va_cap = (int)(HV_WINDOW_DEFAULT_VA_BUDGET / win2_sz);
        if (va_cap < 2) va_cap = 2;
        int want_slabs = HV_WIN2_SLABS_MAX;
        if (win2_sz >= (16ull << 30) && want_slabs > 2) want_slabs = 2;
        if (want_slabs > va_cap) want_slabs = va_cap;
        const char *senv = getenv("HV_WIN2_SLABS");
        if (senv && *senv) {
            int sv = atoi(senv);
            if (sv >= 1 && sv <= HV_WIN2_SLABS_MAX) want_slabs = sv;
        }
        for (int i = 0; i < want_slabs; i++) {
            HvWin2Slab *s = calloc(1, sizeof *s);
            if (!s) break;
            void *p2 = mmap(NULL, slab_total_sz, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
            if (p2 == MAP_FAILED) {
                free(s);
                break;
            }
            s->base = (uint8_t *)p2 + WGUARD;
            s->lo = ~0ull;
            s->size = win2_sz;
            s->shift = (uint32_t)win2_shift;
            s->pool_idx = pool->nslabs;
            pool->slabs[pool->nslabs++] = s;
        }
    }
    if (mode == 2 && !m->swin && swin_reserve(m) != 0) {
        fprintf(stderr, "henge: HV_EL0_WINDOW=2 global 8 GB swin mmap failed; stepping to 4 GB [4 GB, 8 GB)\n");
        mode = 4;
        hv_knob[HV_K_EL0WINDOW] = 4;
        window_layout(mode, &va_lo, &size);
        pool->va_lo = va_lo;
        pool->size = size;
        want = pool_target_count(va_lo, size, ncpus);
    }
    int primary_want = want;
    /* Leave room for decoupled win2 slabs when HV_EL0_WINDOW=2 + HV_WIN2 are both enabled on tight VA maps. */
    if (win2_shift && mode == 2 && !(pool_env && *pool_env) && primary_want > 10) primary_want = 10;
    for (int i = 0; i < primary_want; i++) {
        HvWindow *w = calloc(1, sizeof *w);
        if (!w) break;
        void *p = mmap(NULL, size + 2 * WGUARD, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) {
            free(w);
            break; /* fall back gracefully to fewer windows */
        }
        w->base = (uint8_t *)p + WGUARD;
        w->va_lo = va_lo;
        w->va_hi = va_lo + size;
        w->size = size;
        w->pool_idx = pool->nwin;
        pool->win[pool->nwin++] = w;
    }
    /* Never run with fewer windows than vCPUs: an unattached vCPU on HV_WINDOW_DUMMY_BASE takes a
       SIGBUS fallback on every EL0 load/store. Also step 16 GB down to 8 GB when no spare pool window
       fits above ncpus (e.g. 2 x 16 GB drops pool hit rate from ~75% to ~25%), unless explicitly pinned. */
    int need_stepdown = pool->nwin < min_win || (mode == 16 && !(pool_env && *pool_env) && pool->nwin <= min_win);
    if (need_stepdown) {
        if (guard != MAP_FAILED) munmap(guard, headroom);
        int got = pool->nwin;
        for (int i = 0; i < pool->nwin; i++) {
            munmap(pool->win[i]->base - WGUARD, pool->win[i]->size + 2 * WGUARD);
            free(pool->win[i]);
            pool->win[i] = NULL;
        }
        pool->nwin = 0;
        if (mode == 16) {
            fprintf(stderr, "henge: only %d x 16 GB window%s fit for %d CPUs; stepping down to 8 GB [4 GB, 12 GB)\n",
                    got, got == 1 ? "" : "s", min_win);
            mode = 8;
            hv_knob[HV_K_EL0WINDOW] = 8;
            window_layout(mode, &va_lo, &size);
            pool->va_lo = va_lo;
            pool->size = size;
            want = pool_target_count(va_lo, size, ncpus);
            goto retry_mode;
        }
        fprintf(stderr, "henge: only %d x %llu GB window fit for %d CPUs; running without windows\n",
                got, (unsigned long long)(size >> 30), min_win);
        for (int i = 0; i < pool->nslabs; i++) {
            munmap(pool->slabs[i]->base - WGUARD, pool->slabs[i]->size + 2 * WGUARD);
            free(pool->slabs[i]);
        }
        swin_free(m);
        free(pool);
        hv_knob[HV_K_EL0WINDOW] = 0;
        return -1;
    }
    if (guard != MAP_FAILED) munmap(guard, headroom);
    if (pool->nslabs == 0 && win2_shift) hv_knob[HV_K_WIN2] = 0;
    pool->win2_shift = pool->nslabs ? (uint32_t)win2_shift : 0;
    m->win_pool = pool;
    uint64_t tot_va = (uint64_t)pool->nwin * (size + 2 * WGUARD) + (uint64_t)pool->nslabs * (win2_sz + 2 * WGUARD) +
                      (m->swin ? (m->swin->size + 2 * WGUARD) : 0);
    fprintf(stderr, "henge: user-memory window pool: %d x %llu GB [%llu GB, %llu GB)",
            pool->nwin, (unsigned long long)(size >> 30), (unsigned long long)(va_lo >> 30),
            (unsigned long long)((va_lo + size) >> 30));
    if (m->swin) fprintf(stderr, " + 1 x 8 GB RO swin [6 GB, 14 GB)");
    if (pool->nslabs)
        fprintf(stderr, " + %d x %llu GB win2 slabs", pool->nslabs, (unsigned long long)(win2_sz >> 30));
    fprintf(stderr, " (%llu GB total VA)\n", (unsigned long long)(tot_va >> 30));
    return 0;
}

void hv_window_pool_free(HvMachine *m) {
    if (!m) return;
    kwin_free(m);
    swin_free(m);
    if (!m->win_pool) return;
    HvWindowPool *pool = m->win_pool;
    m->win_pool = NULL;
    for (int i = 0; i < HV_MAX_CPUS; i++) m->percpu[i].win = NULL;
    for (int i = 0; i < pool->nslabs; i++) {
        HvWin2Slab *s = pool->slabs[i];
        if (!s) continue;
        munmap(s->base - WGUARD, s->size + 2 * WGUARD);
        free(s);
    }
    for (int i = 0; i < pool->nwin; i++) {
        HvWindow *w = pool->win[i];
        if (!w) continue;
        munmap(w->base - WGUARD, w->size + 2 * WGUARD);
        free(w);
    }
    free(pool);
}

void hv_window_free_percpu(struct HvPerCpu *pc) {
    if (pc) pc->win = NULL;
}

int hv_window_attach(HvCpu *cpu) {
    if (!cpu || !cpu->pc_state || !cpu->m) return 0;
    HvMachine *m = cpu->m;
    if (hv_kwindow_shift() && !m->kwin) kwin_reserve(m);
    sync_cpu_kwin(cpu, m->kwin);
    int mode = hv_window_enabled();
    if (!mode) return 0;
    if (mode == 1 || mode == 3) {
        if (!m->swin && hv_window_reserve(m, m->ncpus > 0 ? m->ncpus : 1) != 0) return -1;
        cpu->win_base = 0;
        sync_cpu_win2(cpu, NULL);
        swin_attach_for_ttbr0(cpu, NULL, cpu->ttbr0_el1);
        return 0;
    }
    if (!m->win_pool) {
        /* Tests skip hv_window_reserve: lazily create a pool sized for this machine. */
        if (hv_window_reserve(m, m->ncpus > 0 ? m->ncpus : 1) != 0) return -1;
    }
    HvWindowPool *pool = m->win_pool;
    if (!pool || !pool->nwin) return -1;
    pool_lock(pool);
    HvWindow *cur = cpu->pc_state->win;
    if (cur) {
        if (cur->refcount) cur->refcount--;
        __atomic_store_n(&cpu->pc_state->win, NULL, __ATOMIC_RELEASE);
    }
    /* Claim an idle window (prefer unassigned ttbr0 == 0, else LRU). */
    HvWindow *pick = NULL;
    for (int i = 0; i < pool->nwin; i++) {
        HvWindow *w = pool->win[i];
        if (w->refcount != 0) continue;
        if (!pick || (pick->ttbr0 != 0 && (w->ttbr0 == 0 || w->last_used < pick->last_used))) pick = w;
    }
    if (pick) {
        detach_win2_slabs_pool_locked(pick);
        win_lock(pick);
        drop_all_locked(pick);
        reset_win_meta_locked(pick);
        __atomic_store_n(&pick->ttbr0, cpu->ttbr0_el1, __ATOMIC_RELEASE);
        pick->refcount = 1;
        pick->last_used = ++pool->clock;
        win_unlock(pick);
        __atomic_store_n(&cpu->pc_state->win, pick, __ATOMIC_RELEASE);
        cpu->win_base = win_base_for(pick);
        sync_cpu_win2(cpu, pick);
        swin_attach_for_ttbr0(cpu, pick, cpu->ttbr0_el1);
    } else {
        /* More active CPUs than pool windows: run safely via software TLB until a switch claims one. */
        cpu->win_base = HV_WINDOW_DUMMY_BASE;
        sync_cpu_win2(cpu, NULL);
        swin_attach_for_ttbr0(cpu, NULL, cpu->ttbr0_el1);
    }
    pool_unlock(pool);
    return 0;
}

void hv_window_detach(HvCpu *cpu) {
    if (!cpu) return;
    HvWindowPool *pool = cpu->m ? cpu->m->win_pool : NULL;
    if (pool && cpu->pc_state) {
        pool_lock(pool);
        HvWindow *w = cpu->pc_state->win;
        if (w) {
            if (w->refcount) w->refcount--;
            __atomic_store_n(&cpu->pc_state->win, NULL, __ATOMIC_RELEASE);
        }
        pool_unlock(pool);
    } else if (cpu->pc_state) {
        cpu->pc_state->win = NULL;
    }
    cpu->win_base = 0;
    sync_cpu_win2(cpu, NULL);
    sync_cpu_kwin(cpu, NULL);
    sync_cpu_swin(cpu, NULL, 0);
}

HV_PRESERVE_MOST void hv_window_note_hi_refill(HvCpu *cpu, uint64_t va) {
    HvMachine *m = cpu ? cpu->m : NULL;
    HvWindowPool *pool = m ? m->win_pool : NULL;
    HvWindow *w = (cpu && cpu->pc_state) ? __atomic_load_n(&cpu->pc_state->win, __ATOMIC_ACQUIRE) : NULL;
    if (!pool || !pool->nslabs || !pool->win2_shift || !w) return;
    uint32_t shift = pool->win2_shift;
    uint64_t bsz = 1ull << shift;
    uint64_t tag = va >> shift;
    uint64_t lo = tag << shift;
    if (lo < (1ull << 36)) return; /* stay in [64 GB, ...) heap space, never overlap primary/dyld */
    if (lo < w->va_lo + w->size && lo + bsz > w->va_lo) return;
    /* Skip 2 GB regions blacklisted by the SIGBUS-storm circuit breaker (e.g. UXN=0 JIT or RO-write pages). */
    for (int b = 0; b < 4; b++)
        if (__atomic_load_n(&w->win2_bad_tags[b], __ATOMIC_ACQUIRE) == tag) return;

    /* Fast path: already covered by w->win2[0] or w->win2[1]. */
    HvWin2Slab *s0 = __atomic_load_n(&w->win2[0], __ATOMIC_ACQUIRE);
    HvWin2Slab *s1 = __atomic_load_n(&w->win2[1], __ATOMIC_ACQUIRE);
    uint64_t lo0 = s0 ? __atomic_load_n(&s0->lo, __ATOMIC_ACQUIRE) : ~0ull;
    uint64_t lo1 = s1 ? __atomic_load_n(&s1->lo, __ATOMIC_ACQUIRE) : ~0ull;
    if (lo0 == lo || lo1 == lo) {
        sync_cpu_win2(cpu, w);
        return;
    }
    if ((lo0 != ~0ull && cpu->win2_tag == ~0ull) || (lo1 != ~0ull && cpu->win2b_tag == ~0ull))
        sync_cpu_win2(cpu, w);

    win_lock(w);
    uint32_t cnt;
    if (w->win2_cand_tag == tag) {
        cnt = ++w->win2_cand_cnt;
    } else {
        w->win2_cand_tag = tag;
        w->win2_cand_cnt = 1;
        cnt = 1;
    }
    win_unlock(w);

    int have_both = (lo0 != ~0ull && lo1 != ~0ull);
    if (!have_both && cnt < 32u) return;
    if (have_both && cnt < 128u) return;

    pool_lock(pool);
    if (cpu->pc_state->win != w) {
        pool_unlock(pool);
        return;
    }
    for (int k = 0; k < 2; k++) {
        HvWin2Slab *sk = w->win2[k];
        if (sk && __atomic_load_n(&sk->lo, __ATOMIC_ACQUIRE) == lo) {
            sk->last_used = ++pool->clock;
            sync_cpu_win2(cpu, w);
            pool_unlock(pool);
            return;
        }
    }
    /* Prefer reusing an already-attached slab that was unlatched by the circuit breaker (lo == ~0ull). */
    int slot = -1;
    HvWin2Slab *reuse = NULL;
    for (int k = 0; k < 2; k++) {
        if (!w->win2[k]) {
            if (slot < 0) slot = k;
        } else if (__atomic_load_n(&w->win2[k]->lo, __ATOMIC_ACQUIRE) == ~0ull) {
            slot = k;
            reuse = w->win2[k];
            break;
        }
    }
    if (slot >= 0) {
        HvWin2Slab *pick = reuse;
        if (!pick) {
            for (int i = 0; i < pool->nslabs; i++) {
                HvWin2Slab *s = pool->slabs[i];
                if (s->owner && s->owner->refcount != 0) continue;
                if (!pick || (pick->owner != NULL && (s->owner == NULL || s->last_used < pick->last_used)))
                    pick = s;
            }
        }
        if (pick && (!pick->owner || pick->owner == w || cnt >= 256u)) {
            if (pick->owner && pick->owner != w) {
                HvWindow *prev = pick->owner;
                if (prev->win2[0] == pick) {
                    HvWin2Slab *other = prev->win2[1];
                    __atomic_store_n(&prev->win2[0], other, __ATOMIC_RELEASE);
                    __atomic_store_n(&prev->win2[1], NULL, __ATOMIC_RELEASE);
                } else if (prev->win2[1] == pick) {
                    __atomic_store_n(&prev->win2[1], NULL, __ATOMIC_RELEASE);
                }
            }
            slab_lock(pick);
            slab_drop_all_locked(pick);
            pick->hi = lo + pick->size;
            pick->fail_streak = 0;
            __atomic_store_n(&pick->lo, lo, __ATOMIC_RELEASE);
            pick->owner = w;
            pick->last_used = ++pool->clock;
            slab_unlock(pick);
            __atomic_store_n(&w->win2[slot], pick, __ATOMIC_RELEASE);
            win_lock(w);
            w->win2_cand_tag = 0;
            w->win2_cand_cnt = 0;
            win_unlock(w);
            if (m->stats_interval) m->stats.win2_latches++;
            sync_cpu_win2(cpu, w);
        }
    } else if (cnt >= 64u && w->refcount == 1) {
        /* Adaptive re-latching of win2b when sole vCPU shifts hot heap bucket. */
        HvWin2Slab *s1_cur = w->win2[1];
        slab_lock(s1_cur);
        slab_drop_all_locked(s1_cur);
        s1_cur->hi = lo + s1_cur->size;
        s1_cur->fail_streak = 0;
        __atomic_store_n(&s1_cur->lo, lo, __ATOMIC_RELEASE);
        s1_cur->last_used = ++pool->clock;
        slab_unlock(s1_cur);
        win_lock(w);
        w->win2_cand_tag = 0;
        w->win2_cand_cnt = 0;
        win_unlock(w);
        if (m->stats_interval) m->stats.win2_latches++;
        sync_cpu_win2(cpu, w);
    }
    pool_unlock(pool);
}

static uint32_t kw_hash(uint64_t va) { return (uint32_t)((va >> HV_TLB_PAGE_BITS) * 0x9e3779b97f4a7c15ull >> 48); }

static int kw_find(const HvKernelWindow *kw, uint64_t va) {
    for (uint32_t i = kw_hash(va); kw->slot[i].va; i = (i + 1) & (SLOTS - 1))
        if (kw->slot[i].va == va) return (int)i;
    return -1;
}

static void kw_erase(HvKernelWindow *kw, uint32_t i) {
    if (kw->slot[i].rw && kw->rw_n) kw->rw_n--;
    uint32_t p = kw->slot[i].pos;
    uint32_t last = kw->live[--kw->n];
    if (p != kw->n) {
        kw->live[p] = (uint16_t)last;
        kw->slot[last].pos = (uint16_t)p;
    }
    kw->slot[i].va = 0;
    kw->slot[i].rw = 0;
    for (uint32_t j = (i + 1) & (SLOTS - 1); kw->slot[j].va; j = (j + 1) & (SLOTS - 1)) {
        uint32_t h = kw_hash(kw->slot[j].va);
        if (((j - h) & (SLOTS - 1)) >= ((j - i) & (SLOTS - 1))) {
            kw->slot[i] = kw->slot[j];
            kw->live[kw->slot[i].pos] = (uint16_t)i;
            kw->slot[j].va = 0;
            kw->slot[j].rw = 0;
            i = j;
        }
    }
}

static void kw_unmap_range(const HvKernelWindow *kw, uint64_t va, uint64_t len) {
    if (!len || kw->lo == ~0ull || va < kw->lo || va >= kw->hi) return;
    uint64_t max_len = kw->hi - va;
    if (len > max_len) len = max_len;
    mmap(kw->base + (va - kw->lo), (size_t)len, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
}

static void kw_drop_all_locked(HvKernelWindow *kw) {
    if (!kw->n) return;
    if (kw->n <= 64) {
        uint64_t min_p = ~0ull, max_p = 0;
        for (uint32_t k = 0; k < kw->n; k++) {
            uint32_t i = kw->live[k];
            uint64_t va = kw->slot[i].va;
            if (va < min_p) min_p = va;
            if (va + WPAGE > max_p) max_p = va + WPAGE;
            kw->slot[i].va = 0;
            kw->slot[i].rw = 0;
        }
        if (max_p > min_p) kw_unmap_range(kw, min_p, max_p - min_p);
    } else {
        for (uint32_t k = 0; k < kw->n; k++) {
            uint32_t i = kw->live[k];
            kw->slot[i].va = 0;
            kw->slot[i].rw = 0;
        }
        mmap(kw->base, kw->size, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    }
    kw->n = 0;
    kw->rw_n = 0;
    kw->evict_cursor = 0;
}

static void kw_evict_some_locked(HvKernelWindow *kw, uint32_t count) {
    if (!kw->n) return;
    if (count >= kw->n) {
        kw_drop_all_locked(kw);
        return;
    }
    uint64_t vas[EVICT_BATCH];
    if (count > EVICT_BATCH) count = EVICT_BATCH;
    uint32_t nv = 0;
    for (uint32_t evicted = 0; evicted < count && kw->n > 0; evicted++) {
        if (kw->evict_cursor >= kw->n) kw->evict_cursor = 0;
        uint32_t idx = kw->live[kw->evict_cursor];
        vas[nv++] = kw->slot[idx].va;
        kw_erase(kw, idx);
        kw->evict_cursor++;
    }
    sort_u64(vas, nv);
    uint64_t run_lo = 0, run_hi = 0;
    for (uint32_t k = 0; k < nv; k++) {
        uint64_t va = vas[k];
        if (run_hi && va == run_hi) {
            run_hi += WPAGE;
        } else {
            if (run_hi) kw_unmap_range(kw, run_lo, run_hi - run_lo);
            run_lo = va;
            run_hi = va + WPAGE;
        }
    }
    if (run_hi) kw_unmap_range(kw, run_lo, run_hi - run_lo);
}

HV_PRESERVE_MOST void hv_kwindow_note_refill(HvCpu *cpu, uint64_t va) {
    HvKernelWindow *kw = (cpu && cpu->m) ? cpu->m->kwin : NULL;
    if (!kw || !kw->base || !kw->shift) return;
    if ((va >> 56) != 0xffu) return; /* latch only canonical TTBR1 kernel VAs */
    uint64_t tag = va >> kw->shift;
    uint64_t lo = tag << kw->shift;
    spin_lock(&kw->lock);
    uint64_t cur_lo = kw->lo;
    if (cur_lo != ~0ull) {
        spin_unlock(&kw->lock);
        cpu->kwin_base = (uint64_t)(uintptr_t)kw->base - cur_lo;
        cpu->kwin_tag = cur_lo >> kw->shift;
        return;
    }
    if (kw->cand_tag == tag) {
        if (++kw->cand_cnt >= 8u) {
            kw->hi = lo + kw->size;
            __atomic_store_n(&kw->lo, lo, __ATOMIC_RELEASE);
            if (cpu->m->stats_interval) cpu->m->stats.kwin_latches++;
            spin_unlock(&kw->lock);
            cpu->kwin_base = (uint64_t)(uintptr_t)kw->base - lo;
            cpu->kwin_tag = tag;
            return;
        }
    } else {
        kw->cand_tag = tag;
        kw->cand_cnt = 1;
    }
    spin_unlock(&kw->lock);
}

uint64_t hv_kwindow_latched_tag(const HvMachine *m) {
    const HvKernelWindow *kw = m ? m->kwin : NULL;
    if (!kw || !kw->shift) return ~0ull;
    uint64_t lo = __atomic_load_n(&kw->lo, __ATOMIC_RELAXED);
    return lo == ~0ull ? ~0ull : (lo >> kw->shift);
}

int hv_swin_chunk_confirmed(const HvMachine *m, uint64_t va) {
    const HvSharedWindow *sw = m ? m->swin : NULL;
    if (!sw || !sw->base || va < sw->va_lo || va >= sw->va_hi) return 0;
    uint32_t ch = (uint32_t)((va - sw->va_lo) >> 25);
    if (ch >= WIN_SHARED_CHUNKS) return 0;
    uint64_t bit = 1ull << (ch & 63u);
    return (__atomic_load_n(&sw->confirmed[ch >> 6], __ATOMIC_RELAXED) & bit) != 0 &&
           (__atomic_load_n(&sw->rw_chunks[ch >> 6], __ATOMIC_RELAXED) & bit) == 0;
}

int hv_kwindow_try_drop_fast(HvCpu *cpu, uint64_t va, uint64_t len) {
    HvKernelWindow *kw = (cpu && cpu->m) ? cpu->m->kwin : NULL;
    if (!kw || !len) return 1;
    uint64_t lo = __atomic_load_n(&kw->lo, __ATOMIC_ACQUIRE);
    if (lo == ~0ull) return 1;
    uint64_t va_n = (va & 0x00ffffffffffffffull) | 0xff00000000000000ull;
    uint64_t hi = lo + kw->size;
    if (va_n >= hi) return 1;
    uint64_t end = len >= hi - va_n ? hi : va_n + len;
    if (end <= lo) return 1;
    if (len > 16u * WPAGE) return 0;
    uint64_t first = (va_n > lo ? va_n : lo) & ~(WPAGE - 1);
    uint64_t end_pg = (end + WPAGE - 1) & ~(WPAGE - 1);
    if (end_pg > hi || end_pg < first) end_pg = hi;
    spin_lock(&kw->lock);
    int hit = 0;
    if (kw->n) {
        for (uint64_t pg = first; pg < end_pg; pg += WPAGE) {
            if (kw_find(kw, pg) >= 0) {
                hit = 1;
                break;
            }
        }
    }
    spin_unlock(&kw->lock);
    return !hit;
}

void hv_kwindow_drop_all(HvCpu *cpu) {
    HvKernelWindow *kw = (cpu && cpu->m) ? cpu->m->kwin : NULL;
    if (!kw) return;
    spin_lock(&kw->lock);
    kw_drop_all_locked(kw);
    spin_unlock(&kw->lock);
}

void hv_kwindow_reset_latch(HvCpu *cpu) {
    HvMachine *m = cpu ? cpu->m : NULL;
    HvKernelWindow *kw = m ? m->kwin : NULL;
    if (!kw) return;
    spin_lock(&kw->lock);
    kw_drop_all_locked(kw);
    __atomic_store_n(&kw->lo, ~0ull, __ATOMIC_RELEASE);
    kw->hi = 0;
    kw->cand_tag = 0;
    kw->cand_cnt = 0;
    spin_unlock(&kw->lock);
    for (int i = 0; i < m->ncpus; i++) {
        if (m->cpus[i]) {
            __atomic_store_n(&m->cpus[i]->kwin_tag, ~0ull, __ATOMIC_RELEASE);
            __atomic_store_n(&m->cpus[i]->kwin_base, 0, __ATOMIC_RELEASE);
        }
    }
}

void hv_kwindow_drop_range(HvCpu *cpu, uint64_t va, uint64_t len) {
    HvKernelWindow *kw = (cpu && cpu->m) ? cpu->m->kwin : NULL;
    if (!kw || !len) return;
    uint64_t lo = __atomic_load_n(&kw->lo, __ATOMIC_ACQUIRE);
    if (lo == ~0ull) return;
    uint64_t va_n = (va & 0x00ffffffffffffffull) | 0xff00000000000000ull;
    uint64_t hi = lo + kw->size;
    if (va_n >= hi) return;
    uint64_t end = len >= hi - va_n ? hi : va_n + len;
    if (end <= lo) return;
    uint64_t first = (va_n > lo ? va_n : lo) & ~(WPAGE - 1);
    uint64_t end_pg = (end + WPAGE - 1) & ~(WPAGE - 1);
    if (end_pg > hi || end_pg < first) end_pg = hi;
    spin_lock(&kw->lock);
    if (kw->n) {
        uint32_t dropped = 0;
        uint64_t min_p = end_pg, max_p = first;
        if (((end_pg - first) >> HV_TLB_PAGE_BITS) > kw->n) {
            for (uint32_t k = 0; k < kw->n;) {
                uint32_t i = kw->live[k];
                uint64_t p = kw->slot[i].va;
                if (p >= first && p < end_pg) {
                    if (p < min_p) min_p = p;
                    if (p + WPAGE > max_p) max_p = p + WPAGE;
                    dropped++;
                    kw_erase(kw, i);
                    continue;
                }
                k++;
            }
        } else {
            for (uint64_t p = first; p < end_pg; p += WPAGE) {
                int i = kw_find(kw, p);
                if (i < 0) continue;
                if (p < min_p) min_p = p;
                if (p + WPAGE > max_p) max_p = p + WPAGE;
                dropped++;
                kw_erase(kw, (uint32_t)i);
            }
        }
        if (dropped > 0 && max_p > min_p) kw_unmap_range(kw, min_p, max_p - min_p);
    }
    spin_unlock(&kw->lock);
}

/* Zero-syscall window switch for hv_fast_el_helper (no NEON save/restore):
   performs the switch under pool_lock for dummy TTBR0, same TTBR0, pool HIT,
   empty idle slot (n == 0), or all-busy fallback. Returns 0 without mutating
   state if eviction requires mmap unmaps (caller falls back to full helper). */
int hv_window_switch_fast(HvCpu *cpu, uint64_t new_ttbr0, int new_is_real) {
    HvWindowPool *pool = (cpu && cpu->m && cpu->pc_state) ? cpu->m->win_pool : NULL;
    if (!pool) {
        if (cpu && cpu->m && cpu->m->swin) {
            if (!new_is_real) sync_cpu_swin(cpu, cpu->m->swin, 0);
            else swin_attach_for_ttbr0(cpu, NULL, new_ttbr0);
        }
        return 1;
    }
    HvMachine *m = cpu->m;
    pool_lock(pool);
    HvWindow *cur = cpu->pc_state->win;
    if (!new_is_real) {
        if (cur) {
            if (cur->refcount) cur->refcount--;
            cur->last_used = ++pool->clock;
            __atomic_store_n(&cpu->pc_state->win, NULL, __ATOMIC_RELEASE);
        }
        cpu->win_base = HV_WINDOW_DUMMY_BASE;
        sync_cpu_win2(cpu, NULL);
        sync_cpu_swin(cpu, m->swin, 0);
        pool_unlock(pool);
        return 1;
    }
    if (cur && cur->ttbr0 == new_ttbr0) {
        cur->last_used = ++pool->clock;
        touch_win2_slabs_pool_locked(cur, cur->last_used);
        cpu->win_base = win_base_for(cur);
        sync_cpu_win2(cpu, cur);
        swin_attach_for_ttbr0(cpu, cur, new_ttbr0);
        if (m->stats_interval) m->stats.win_switches++, m->stats.win_pool_hits++;
        pool_unlock(pool);
        return 1;
    }
    if (new_ttbr0) {
        for (int i = 0; i < pool->nwin; i++) {
            HvWindow *w = pool->win[i];
            if (w->ttbr0 == new_ttbr0) {
                if (cur) {
                    if (cur->refcount) cur->refcount--;
                    cur->last_used = ++pool->clock;
                }
                w->refcount++;
                w->last_used = ++pool->clock;
                touch_win2_slabs_pool_locked(w, w->last_used);
                __atomic_store_n(&cpu->pc_state->win, w, __ATOMIC_RELEASE);
                cpu->win_base = win_base_for(w);
                sync_cpu_win2(cpu, w);
                swin_attach_for_ttbr0(cpu, w, new_ttbr0);
                if (m->stats_interval) m->stats.win_switches++, m->stats.win_pool_hits++;
                pool_unlock(pool);
                return 1;
            }
        }
    }
    /* Check LRU idle victim without mutating cur first: only handle fast if empty or none idle. */
    HvWindow *victim = NULL;
    for (int i = 0; i < pool->nwin; i++) {
        HvWindow *w = pool->win[i];
        if (w == cur) {
            if (w->refcount > 1) continue; /* still pinned by another vCPU after we detach */
        } else if (w->refcount != 0) {
            continue;
        }
        if (!victim || (victim->ttbr0 != 0 && (w->ttbr0 == 0 || w->last_used < victim->last_used))) victim = w;
    }
    if (!victim) {
        if (cur) {
            if (cur->refcount) cur->refcount--;
            cur->last_used = ++pool->clock;
            __atomic_store_n(&cpu->pc_state->win, NULL, __ATOMIC_RELEASE);
        }
        cpu->win_base = HV_WINDOW_DUMMY_BASE;
        sync_cpu_win2(cpu, NULL);
        swin_attach_for_ttbr0(cpu, NULL, new_ttbr0);
        if (m->stats_interval) m->stats.win_switches++, m->stats.win_pool_misses++;
        pool_unlock(pool);
        return 1;
    }
    int victim_has_pages = (victim->n != 0);
    for (int k = 0; k < 2 && !victim_has_pages; k++) {
        HvWin2Slab *s = victim->win2[k];
        if (s && __atomic_load_n(&s->n, __ATOMIC_ACQUIRE) != 0) victim_has_pages = 1;
    }
    if (victim_has_pages) {
        pool_unlock(pool);
        return 0; /* eviction needs mmap unmaps: fall back to full helper with NEON saved */
    }
    for (int k = 0; k < 2; k++) {
        HvWin2Slab *s = victim->win2[k];
        if (!s) continue;
        slab_lock(s);
        if (s->n != 0) {
            slab_unlock(s);
            pool_unlock(pool);
            return 0;
        }
        __atomic_store_n(&s->lo, ~0ull, __ATOMIC_RELEASE);
        s->hi = 0;
        s->owner = NULL;
        s->last_used = 0;
        slab_unlock(s);
        __atomic_store_n(&victim->win2[k], NULL, __ATOMIC_RELEASE);
    }
    if (cur) {
        if (cur->refcount) cur->refcount--;
        cur->last_used = ++pool->clock;
    }
    win_lock(victim);
    if (victim->n != 0) {
        /* Should never happen since victim was idle (refcount == 0), but stay strictly safe. */
        win_unlock(victim);
        if (cur) cur->refcount++;
        pool_unlock(pool);
        return 0;
    }
    reset_win_meta_locked(victim);
    __atomic_store_n(&victim->ttbr0, new_ttbr0, __ATOMIC_RELEASE);
    victim->refcount = 1;
    victim->last_used = ++pool->clock;
    win_unlock(victim);
    __atomic_store_n(&cpu->pc_state->win, victim, __ATOMIC_RELEASE);
    cpu->win_base = win_base_for(victim);
    sync_cpu_win2(cpu, victim);
    swin_attach_for_ttbr0(cpu, victim, new_ttbr0);
    if (m->stats_interval) m->stats.win_switches++, m->stats.win_pool_misses++;
    pool_unlock(pool);
    return 1;
}

static int range_hits_shared_mask(const HvWindow *w, uint64_t va_masked, uint64_t end);

int hv_window_try_drop_fast(HvCpu *cpu, uint64_t va, uint64_t len, int asid) {
    HvWindowPool *pool = (cpu && cpu->m) ? cpu->m->win_pool : NULL;
    if (!pool || !len) return 1;
    uint64_t lo = va & 0x00ffffffffffffffull;
    if (cpu->m->swin && !sw_try_drop_fast(cpu->m->swin, lo, len)) return 0;
    uint64_t w1_hi = pool->va_lo + pool->size;
    int in_w1 = lo < w1_hi && (len >= w1_hi - lo ? w1_hi : lo + len) > pool->va_lo;
    int in_hi = pool->nslabs && (lo >= (1ull << 36) || len > (1ull << 36) - lo);
    if (!in_w1 && !in_hi) return 1;
    if (len > 16u * WPAGE) return 0; /* large range: let full helper handle bulk mmap unmaps */
    if (asid >= 0 && ((cpu->tcr_el1 >> 22) & 1)) asid = -1;
    uint64_t w1_end = in_w1 ? (len >= w1_hi - lo ? w1_hi : lo + len) : 0;
    uint64_t first = lo & ~(WPAGE - 1);
    uint64_t last_end = (lo + len + WPAGE - 1) & ~(WPAGE - 1);
    if (in_w1) {
        for (int i = 0; i < pool->nwin; i++) {
            HvWindow *w = pool->win[i];
            uint64_t wt0 = __atomic_load_n(&w->ttbr0, __ATOMIC_ACQUIRE);
            if (!wt0 && !__atomic_load_n(&w->n, __ATOMIC_ACQUIRE)) continue;
            if (asid >= 0 && wt0 && (int)(wt0 >> 48) != asid && !range_hits_shared_mask(w, lo, w1_end)) continue;
            win_lock(w);
            uint64_t wt = __atomic_load_n(&w->ttbr0, __ATOMIC_RELAXED);
            int asid_match = asid < 0 || !wt || (int)(wt >> 48) == asid ||
                             range_hits_shared_mask(w, lo, w1_end);
            int hit = 0;
            if (w->n && asid_match) {
                for (uint64_t pg = first; pg < last_end; pg += WPAGE) {
                    if (find(w, pg) >= 0) {
                        hit = 1;
                        break;
                    }
                }
            }
            win_unlock(w);
            if (hit) return 0;
        }
    }
    if (in_hi) {
        for (int j = 0; j < pool->nslabs; j++) {
            HvWin2Slab *s = pool->slabs[j];
            slab_lock(s);
            int hit = 0;
            if (range_overlaps_slab(s, lo, len)) {
                HvWindow *ow = s->owner;
                uint64_t wt = ow ? __atomic_load_n(&ow->ttbr0, __ATOMIC_RELAXED) : 0;
                if (asid < 0 || !wt || (int)(wt >> 48) == asid) {
                    for (uint64_t pg = first; pg < last_end; pg += WPAGE) {
                        if (slab_find(s, pg) >= 0) {
                            hit = 1;
                            break;
                        }
                    }
                }
            }
            slab_unlock(s);
            if (hit) return 0;
        }
    }
    return 1;
}

int hv_window_has_stale_asid_fast(HvCpu *cpu, int asid, uint64_t keep_ttbr0) {
    HvWindowPool *pool = (cpu && cpu->m) ? cpu->m->win_pool : NULL;
    if (!pool) return 0;
    if (asid < 0 || ((cpu->tcr_el1 >> 22) & 1)) return 1;
    for (int i = 0; i < pool->nwin; i++) {
        HvWindow *w = pool->win[i];
        win_lock(w);
        uint64_t wt = __atomic_load_n(&w->ttbr0, __ATOMIC_RELAXED);
        int stale = w->n != 0 && (!wt || ((int)(wt >> 48) == asid && wt != keep_ttbr0));
        win_unlock(w);
        if (stale) return 1;
    }
    for (int j = 0; j < pool->nslabs; j++) {
        HvWin2Slab *s = pool->slabs[j];
        slab_lock(s);
        int stale = 0;
        if (s->n != 0) {
            HvWindow *ow = s->owner;
            uint64_t wt = ow ? __atomic_load_n(&ow->ttbr0, __ATOMIC_RELAXED) : 0;
            if (!wt || ((int)(wt >> 48) == asid && wt != keep_ttbr0)) stale = 1;
        }
        slab_unlock(s);
        if (stale) return 1;
    }
    return 0;
}

void hv_window_switch(HvCpu *cpu, uint64_t old_ttbr0, uint64_t new_ttbr0, int new_is_real,
                      uint64_t keep_src_ttbr0, uint64_t keep_lo, const uint64_t *keep_mask, uint32_t nchunks) {
    (void)old_ttbr0;
    HvWindowPool *pool = (cpu && cpu->m && cpu->pc_state) ? cpu->m->win_pool : NULL;
    if (!pool) {
        if (cpu && cpu->m && cpu->m->swin) {
            if (!new_is_real) sync_cpu_swin(cpu, cpu->m->swin, 0);
            else swin_attach_for_ttbr0(cpu, NULL, new_ttbr0);
        }
        return;
    }
    HvMachine *m = cpu->m;
    pool_lock(pool);
    HvWindow *cur = cpu->pc_state->win;
    if (!new_is_real) {
        /* XNU dummy TTBR0: detach vCPU to the non-canonical guard base while leaving old process's window warm. */
        if (cur) {
            if (cur->refcount) cur->refcount--;
            cur->last_used = ++pool->clock;
            __atomic_store_n(&cpu->pc_state->win, NULL, __ATOMIC_RELEASE);
        }
        cpu->win_base = HV_WINDOW_DUMMY_BASE;
        sync_cpu_win2(cpu, NULL);
        sync_cpu_swin(cpu, m->swin, 0);
        pool_unlock(pool);
        return;
    }
    if (cur && cur->ttbr0 == new_ttbr0) {
        cur->last_used = ++pool->clock;
        touch_win2_slabs_pool_locked(cur, cur->last_used);
        cpu->win_base = win_base_for(cur);
        sync_cpu_win2(cpu, cur);
        swin_attach_for_ttbr0(cpu, cur, new_ttbr0);
        if (m->stats_interval) m->stats.win_switches++, m->stats.win_pool_hits++;
        pool_unlock(pool);
        return;
    }
    if (cur) {
        if (cur->refcount) cur->refcount--;
        cur->last_used = ++pool->clock;
        __atomic_store_n(&cpu->pc_state->win, NULL, __ATOMIC_RELEASE);
    }
    /* Pool HIT: another vCPU or a prior switch already has new_ttbr0 warm in the pool. */
    if (new_ttbr0) {
        for (int i = 0; i < pool->nwin; i++) {
            HvWindow *w = pool->win[i];
            if (w->ttbr0 == new_ttbr0) {
                w->refcount++;
                w->last_used = ++pool->clock;
                touch_win2_slabs_pool_locked(w, w->last_used);
                __atomic_store_n(&cpu->pc_state->win, w, __ATOMIC_RELEASE);
                cpu->win_base = win_base_for(w);
                sync_cpu_win2(cpu, w);
                swin_attach_for_ttbr0(cpu, w, new_ttbr0);
                if (m->stats_interval) m->stats.win_switches++, m->stats.win_pool_hits++;
                pool_unlock(pool);
                return;
            }
        }
    }
    /* Pool MISS: claim LRU idle window (refcount == 0), preferring unassigned ttbr0 == 0. */
    HvWindow *victim = NULL;
    for (int i = 0; i < pool->nwin; i++) {
        HvWindow *w = pool->win[i];
        if (w->refcount != 0) continue;
        if (!victim || (victim->ttbr0 != 0 && (w->ttbr0 == 0 || w->last_used < victim->last_used))) victim = w;
    }
    if (!victim) {
        /* All pool windows are pinned by other active vCPUs: fall back cleanly to software TLB. */
        cpu->win_base = HV_WINDOW_DUMMY_BASE;
        sync_cpu_win2(cpu, NULL);
        swin_attach_for_ttbr0(cpu, NULL, new_ttbr0);
        if (m->stats_interval) m->stats.win_switches++, m->stats.win_pool_misses++;
        pool_unlock(pool);
        return;
    }
    detach_win2_slabs_pool_locked(victim);
    win_lock(victim);
    uint64_t vkeep[4];
    int vkept = 0;
    if (victim->n && keep_lo == WIN_SHARED_LO && nchunks == WIN_SHARED_CHUNKS &&
        (victim->shared_mask[0] | victim->shared_mask[1] | victim->shared_mask[2] | victim->shared_mask[3])) {
        vkept = hv_mmu_match_shared_l2(cpu, new_ttbr0, WIN_SHARED_LO, victim->shared_attrs,
                                       victim->shared_mask, victim->shared_l2, vkeep);
    }
    if (vkept)
        drop_except_locked(victim, WIN_SHARED_LO, vkeep, WIN_SHARED_CHUNKS);
    else if (keep_mask && keep_src_ttbr0 && victim->ttbr0 == keep_src_ttbr0)
        drop_except_locked(victim, keep_lo, keep_mask, nchunks);
    else
        drop_all_locked(victim);
    reset_win_meta_locked(victim);
    __atomic_store_n(&victim->ttbr0, new_ttbr0, __ATOMIC_RELEASE);
    victim->refcount = 1;
    victim->last_used = ++pool->clock;
    win_unlock(victim);
    __atomic_store_n(&cpu->pc_state->win, victim, __ATOMIC_RELEASE);
    cpu->win_base = win_base_for(victim);
    sync_cpu_win2(cpu, victim);
    swin_attach_for_ttbr0(cpu, victim, new_ttbr0);
    if (m->stats_interval) m->stats.win_switches++, m->stats.win_pool_misses++;
    pool_unlock(pool);
}

void hv_window_drop_all(HvCpu *cpu) {
    HvMachine *m = cpu ? cpu->m : NULL;
    if (m && m->swin) {
        spin_lock(&m->swin->lock);
        sw_drop_all_locked(m->swin, m);
        spin_unlock(&m->swin->lock);
    }
    HvWindowPool *pool = m ? m->win_pool : NULL;
    if (!pool) return;
    pool_lock(pool);
    for (int i = 0; i < pool->nwin; i++) {
        HvWindow *w = pool->win[i];
        win_lock(w);
        drop_all_locked(w);
        if (w->refcount == 0) {
            reset_win_meta_locked(w);
            __atomic_store_n(&w->ttbr0, 0, __ATOMIC_RELEASE);
        }
        win_unlock(w);
    }
    for (int j = 0; j < pool->nslabs; j++) {
        HvWin2Slab *s = pool->slabs[j];
        HvWindow *ow = s->owner;
        if (ow && ow->refcount == 0) {
            for (int k = 0; k < 2; k++)
                if (ow->win2[k] == s) __atomic_store_n(&ow->win2[k], NULL, __ATOMIC_RELEASE);
            slab_lock(s);
            slab_drop_all_locked(s);
            __atomic_store_n(&s->lo, ~0ull, __ATOMIC_RELEASE);
            s->hi = 0;
            s->owner = NULL;
            s->last_used = 0;
            slab_unlock(s);
        } else {
            slab_lock(s);
            slab_drop_all_locked(s);
            slab_unlock(s);
        }
    }
    pool_unlock(pool);
}

void hv_window_drop_cpu(HvCpu *cpu) {
    HvMachine *m = cpu ? cpu->m : NULL;
    HvWindowPool *pool = m ? m->win_pool : NULL;
    if (!pool) return;
    HvWindow *cur = (cpu && cpu->pc_state) ? __atomic_load_n(&cpu->pc_state->win, __ATOMIC_ACQUIRE) : NULL;
    int asid = ((cpu->tcr_el1 >> 22) & 1) ? -1 : (int)(cpu->ttbr0_el1 >> 48);
    uint64_t cur_ttbr0 = cpu->ttbr0_el1;
    pool_lock(pool);
    for (int i = 0; i < pool->nwin; i++) {
        HvWindow *w = pool->win[i];
        int match = (w == cur);
        if (!match && cur_ttbr0 && asid >= 0 && w->ttbr0 && (int)(w->ttbr0 >> 48) == asid) match = 1;
        if (!match) continue;
        int idle = (w->refcount == 0);
        win_lock(w);
        drop_all_locked(w);
        w->swin_ok_gen = 0;
        w->swin_eligible = 0;
        if (idle) {
            reset_win_meta_locked(w);
            __atomic_store_n(&w->ttbr0, 0, __ATOMIC_RELEASE);
        }
        win_unlock(w);
        if (idle) {
            detach_win2_slabs_pool_locked(w);
        } else {
            for (int k = 0; k < 2; k++) {
                HvWin2Slab *s = w->win2[k];
                if (!s) continue;
                slab_lock(s);
                slab_drop_all_locked(s);
                slab_unlock(s);
            }
        }
    }
    pool_unlock(pool);
}

void hv_window_drop_asid(HvCpu *cpu, int asid) {
    HvWindowPool *pool = (cpu && cpu->m) ? cpu->m->win_pool : NULL;
    if (!pool) return;
    if (asid >= 0 && ((cpu->tcr_el1 >> 22) & 1)) asid = -1; /* TCR.A1: ASIDs live in TTBR1 */
    pool_lock(pool);
    for (int i = 0; i < pool->nwin; i++) {
        HvWindow *w = pool->win[i];
        if (asid < 0 || (w->ttbr0 && (int)(w->ttbr0 >> 48) == asid)) {
            int idle = (w->refcount == 0);
            win_lock(w);
            int keep_shared = (asid >= 0 && idle && hv_knob[HV_K_SHAREDKEEP] && w->n &&
                               (w->shared_mask[0] | w->shared_mask[1] | w->shared_mask[2] | w->shared_mask[3]));
            if (keep_shared) {
                /* Process teardown (TLBI ASIDE1): keep verified [6,14 GB) RO shared-cache pages warm in
                   this idle window so the next spawned process inherits them via L2-descriptor check in
                   hv_window_switch instead of re-SIGBUSing 400+ shared-cache pages per fork/exec! */
                drop_except_locked(w, WIN_SHARED_LO, w->shared_mask, WIN_SHARED_CHUNKS);
            } else {
                drop_all_locked(w);
            }
            w->swin_ok_gen = 0;
            w->swin_eligible = 0;
            if (idle) {
                reset_win_meta_locked(w);
                __atomic_store_n(&w->ttbr0, 0, __ATOMIC_RELEASE);
            }
            win_unlock(w);
            if (idle) {
                detach_win2_slabs_pool_locked(w);
            } else {
                for (int k = 0; k < 2; k++) {
                    HvWin2Slab *s = w->win2[k];
                    if (!s) continue;
                    slab_lock(s);
                    slab_drop_all_locked(s);
                    slab_unlock(s);
                }
            }
        }
    }
    pool_unlock(pool);
    if (cpu->m->swin && (asid < 0 || (int)(cpu->ttbr0_el1 >> 48) == asid))
        sync_cpu_swin(cpu, cpu->m->swin, 0);
}

void hv_window_drop_stale_asid(HvCpu *cpu, int asid, uint64_t keep_ttbr0) {
    HvWindowPool *pool = (cpu && cpu->m) ? cpu->m->win_pool : NULL;
    if (!pool) return;
    if (asid < 0 || ((cpu->tcr_el1 >> 22) & 1)) {
        hv_window_drop_all(cpu);
        return;
    }
    pool_lock(pool);
    for (int i = 0; i < pool->nwin; i++) {
        HvWindow *w = pool->win[i];
        uint64_t wt = w->ttbr0;
        if (!wt || ((int)(wt >> 48) == asid && wt != keep_ttbr0)) {
            int idle = (w->refcount == 0);
            win_lock(w);
            drop_all_locked(w);
            if (idle) {
                reset_win_meta_locked(w);
                __atomic_store_n(&w->ttbr0, 0, __ATOMIC_RELEASE);
            }
            win_unlock(w);
            if (idle) {
                detach_win2_slabs_pool_locked(w);
            } else {
                for (int k = 0; k < 2; k++) {
                    HvWin2Slab *s = w->win2[k];
                    if (!s) continue;
                    slab_lock(s);
                    slab_drop_all_locked(s);
                    slab_unlock(s);
                }
            }
        }
    }
    pool_unlock(pool);
}

void hv_window_drop_except(HvCpu *cpu, uint64_t lo, const uint64_t *keep, uint32_t nchunks) {
    HvWindow *w = (cpu && cpu->pc_state) ? __atomic_load_n(&cpu->pc_state->win, __ATOMIC_ACQUIRE) : NULL;
    if (!w) return;
    win_lock(w);
    drop_except_locked(w, lo, keep, nchunks);
    win_unlock(w);
    for (int k = 0; k < 2; k++) {
        HvWin2Slab *s = __atomic_load_n(&w->win2[k], __ATOMIC_ACQUIRE);
        if (!s) continue;
        slab_lock(s);
        if (s->owner == w) slab_drop_all_locked(s);
        slab_unlock(s);
    }
}

static int range_hits_shared_mask(const HvWindow *w, uint64_t va_masked, uint64_t end) {
    uint64_t slo = WIN_SHARED_LO, shi = WIN_SHARED_LO + ((uint64_t)WIN_SHARED_CHUNKS << 25);
    if (va_masked >= shi || end <= slo) return 0;
    uint64_t lo = va_masked > slo ? va_masked : slo;
    uint64_t hi = end < shi ? end : shi;
    uint32_t c0 = (uint32_t)((lo - slo) >> 25);
    uint32_t c1 = (uint32_t)((hi - 1 - slo) >> 25);
    for (uint32_t c = c0; c <= c1; c++)
        if ((__atomic_load_n(&w->shared_mask[c >> 6], __ATOMIC_RELAXED) >> (c & 63)) & 1u) return 1;
    return 0;
}

void hv_window_drop_range_asid(HvCpu *cpu, uint64_t va, uint64_t len, int asid) {
    HvMachine *m = cpu ? cpu->m : NULL;
    HvWindowPool *pool = m ? m->win_pool : NULL;
    if (!pool || !len) return;
    if (asid >= 0 && ((cpu->tcr_el1 >> 22) & 1)) asid = -1;
    uint64_t va_masked = va & 0x00ffffffffffffffull;
    if (m->swin) {
        uint64_t s_end = len >= m->swin->va_hi - va_masked ? m->swin->va_hi : va_masked + len;
        if (va_masked < m->swin->va_hi && s_end > m->swin->va_lo) {
            int hits_l2 = 0;
            uint32_t dropped = sw_drop_range(m->swin, va_masked, len, &hits_l2);
            if ((dropped > 0 || hits_l2) && (asid < 0 || (int)(cpu->ttbr0_el1 >> 48) == asid)) {
                sync_cpu_swin(cpu, m->swin, 0);
                HvWindow *cw = cpu->pc_state ? __atomic_load_n(&cpu->pc_state->win, __ATOMIC_ACQUIRE) : NULL;
                if (cw) cw->swin_ok_gen = 0;
            }
        }
    }
    uint64_t va_hi = pool->va_lo + pool->size;
    int hits_w1 = va_masked < va_hi && (len >= va_hi - va_masked ? va_hi : va_masked + len) > pool->va_lo;
    int hits_hi = pool->nslabs && (va_masked >= (1ull << 36) || len > (1ull << 36) - va_masked);
    if (!hits_w1 && !hits_hi) return;
    uint64_t w1_end = hits_w1 ? (len >= va_hi - va_masked ? va_hi : va_masked + len) : 0;
    if (hits_w1) {
        for (int i = 0; i < pool->nwin; i++) {
            HvWindow *w = pool->win[i];
            uint64_t wt0 = __atomic_load_n(&w->ttbr0, __ATOMIC_ACQUIRE);
            if (!wt0 && !__atomic_load_n(&w->n, __ATOMIC_ACQUIRE)) continue;
            if (asid >= 0 && wt0 && (int)(wt0 >> 48) != asid && !range_hits_shared_mask(w, va_masked, w1_end)) continue;
            win_lock(w);
            uint64_t wt = __atomic_load_n(&w->ttbr0, __ATOMIC_RELAXED);
            if (w->n && (asid < 0 || !wt || (int)(wt >> 48) == asid || range_hits_shared_mask(w, va_masked, w1_end)))
                drop_range_locked(w, va_masked, len);
            win_unlock(w);
        }
    }
    if (hits_hi) {
        for (int j = 0; j < pool->nslabs; j++) {
            HvWin2Slab *s = pool->slabs[j];
            slab_lock(s);
            if (range_overlaps_slab(s, va_masked, len)) {
                HvWindow *ow = s->owner;
                uint64_t wt = ow ? __atomic_load_n(&ow->ttbr0, __ATOMIC_RELAXED) : 0;
                if (asid < 0 || !wt || (int)(wt >> 48) == asid)
                    slab_drop_range_locked(s, va_masked, len);
            }
            slab_unlock(s);
        }
    }
}

void hv_window_drop_range(HvCpu *cpu, uint64_t va, uint64_t len) {
    hv_window_drop_range_asid(cpu, va, len, -1);
}

void hv_window_drop_range_cpu(HvCpu *cpu, uint64_t va, uint64_t len, int asid) {
    if (cpu && cpu->m && cpu->m->swin && len) {
        uint64_t va_m = va & 0x00ffffffffffffffull;
        uint64_t s_end = len >= cpu->m->swin->va_hi - va_m ? cpu->m->swin->va_hi : va_m + len;
        if (va_m < cpu->m->swin->va_hi && s_end > cpu->m->swin->va_lo) {
            int hits_l2 = 0;
            uint32_t dropped = sw_drop_range(cpu->m->swin, va_m, len, &hits_l2);
            if ((dropped > 0 || hits_l2) && (asid < 0 || (int)(cpu->ttbr0_el1 >> 48) == asid)) {
                sync_cpu_swin(cpu, cpu->m->swin, 0);
                HvWindow *cw = cpu->pc_state ? __atomic_load_n(&cpu->pc_state->win, __ATOMIC_ACQUIRE) : NULL;
                if (cw) cw->swin_ok_gen = 0;
            }
        }
    }
    HvWindow *w = (cpu && cpu->pc_state) ? __atomic_load_n(&cpu->pc_state->win, __ATOMIC_ACQUIRE) : NULL;
    if (!w || !len) return;
    if (asid >= 0 && ((cpu->tcr_el1 >> 22) & 1)) asid = -1;
    uint64_t va_masked = va & 0x00ffffffffffffffull;
    int hits_w1 = va_masked < w->va_hi && (len >= w->va_hi - va_masked ? w->va_hi : va_masked + len) > w->va_lo;
    uint64_t w1_end = hits_w1 ? (len >= w->va_hi - va_masked ? w->va_hi : va_masked + len) : 0;
    if (hits_w1) {
        win_lock(w);
        uint64_t wt = __atomic_load_n(&w->ttbr0, __ATOMIC_RELAXED);
        if (w->n && (asid < 0 || !wt || (int)(wt >> 48) == asid || range_hits_shared_mask(w, va_masked, w1_end)))
            drop_range_locked(w, va_masked, len);
        win_unlock(w);
    }
    if (va_masked >= (1ull << 36) || len > (1ull << 36) - va_masked) {
        for (int k = 0; k < 2; k++) {
            HvWin2Slab *s = __atomic_load_n(&w->win2[k], __ATOMIC_ACQUIRE);
            if (!s) continue;
            slab_lock(s);
            if (range_overlaps_slab(s, va_masked, len)) {
                HvWindow *ow = s->owner;
                uint64_t wt = ow ? __atomic_load_n(&ow->ttbr0, __ATOMIC_RELAXED) : 0;
                if (asid < 0 || !wt || (int)(wt >> 48) == asid)
                    slab_drop_range_locked(s, va_masked, len);
            }
            slab_unlock(s);
        }
    }
}

static HvRam *ram_with(HvMachine *m, const uint8_t *host);

static inline void win_note_rw_page(HvMachine *m, const uint8_t *host, uint32_t bit) {
    if (!bit) return;
    HvRam *r = ram_with(m, host);
    if (!r || !r->win_rw_mask) return;
    uint64_t pg = (uint64_t)(host - r->host) >> HV_TLB_PAGE_BITS;
    if (pg < r->npages) __atomic_fetch_or(&r->win_rw_mask[pg], bit, __ATOMIC_RELEASE);
}

void hv_window_protect(HvCpu *cpu, const uint8_t *host_page) {
    HvMachine *m = cpu ? cpu->m : NULL;
    if (!m) return;
    HvWindowPool *pool = m->win_pool;
    if (pool) {
        HvRam *r = ram_with(m, host_page);
        uint64_t pg = (r && r->win_rw_mask) ? ((uint64_t)(host_page - r->host) >> HV_TLB_PAGE_BITS) : 0;
        int has_mask = (r && r->win_rw_mask && pg < r->npages);
        uint32_t mask = has_mask ? __atomic_load_n(&r->win_rw_mask[pg], __ATOMIC_ACQUIRE) : ~0u;
        if (mask || pool->nwin > 16 || pool->nslabs > 16) {
            for (int p = 0; p < pool->nwin; p++) {
                if (p < 16 && !(mask & (1u << p))) continue;
                HvWindow *w = pool->win[p];
                win_lock(w);
                if (w->rw_n) {
                    for (uint32_t k = 0; k < w->n; k++) {
                        uint32_t i = w->live[k];
                        if (w->slot[i].rw && w->slot[i].host == host_page) {
                            uint8_t *hp = win_host_for(w, w->slot[i].va);
                            if (hp) mprotect(hp, WPAGE, PROT_READ);
                            w->slot[i].rw = 0;
                            if (w->rw_n) w->rw_n--;
                        }
                    }
                }
                if (has_mask && p < 16) __atomic_fetch_and(&r->win_rw_mask[pg], ~(1u << p), __ATOMIC_RELEASE);
                win_unlock(w);
            }
            for (int j = 0; j < pool->nslabs; j++) {
                if (j < 16 && !(mask & (1u << (16 + j)))) continue;
                HvWin2Slab *s = pool->slabs[j];
                slab_lock(s);
                if (s->rw_n && s->lo != ~0ull) {
                    for (uint32_t k = 0; k < s->n; k++) {
                        uint32_t i = s->live[k];
                        if (s->slot[i].rw && s->slot[i].host == host_page) {
                            uint64_t va = s->slot[i].va;
                            if (va >= s->lo && va < s->hi) mprotect(s->base + (va - s->lo), WPAGE, PROT_READ);
                            s->slot[i].rw = 0;
                            if (s->rw_n) s->rw_n--;
                        }
                    }
                }
                if (has_mask && j < 16) __atomic_fetch_and(&r->win_rw_mask[pg], ~(1u << (16 + j)), __ATOMIC_RELEASE);
                slab_unlock(s);
            }
        }
    }
    HvKernelWindow *kw = m->kwin;
    if (kw) {
        spin_lock(&kw->lock);
        if (kw->rw_n && kw->lo != ~0ull) {
            for (uint32_t k = 0; k < kw->n; k++) {
                uint32_t i = kw->live[k];
                if (kw->slot[i].rw && kw->slot[i].host == host_page) {
                    uint64_t va = kw->slot[i].va;
                    if (va >= kw->lo && va < kw->hi) mprotect(kw->base + (va - kw->lo), WPAGE, PROT_READ);
                    kw->slot[i].rw = 0;
                    if (kw->rw_n) kw->rw_n--;
                }
            }
        }
        spin_unlock(&kw->lock);
    }
}

static HvRam *ram_with(HvMachine *m, const uint8_t *host) {
    HvRam *mr = m->main_ram;
    if (mr && (uint64_t)(host - mr->host) < mr->size) return mr;
    for (int i = 0; i < m->nram; i++)
        if ((uint64_t)(host - m->ram[i].host) < m->ram[i].size) return &m->ram[i];
    return NULL;
}

/* Map a contiguous run of `run` guest pages [va, va + run*WPAGE) -> [host0, host0 + run*WPAGE)
   with one vm_remap call (and one mprotect if read-only). Caller holds win_lock(w) and verified
   none of the `run` pages are currently in w->slot[]. 0 on success. */
static int map_pages_host(HvMachine *m, uint8_t *dst_ptr, const uint8_t *host0, uint64_t bytes, int rw) {
    vm_address_t dst = (vm_address_t)(uintptr_t)dst_ptr;
    if (!rw) {
        /* 1-syscall RO mapping via cached Mach memory entry (zero mprotect, zero host TLBI IPI). */
        HvRam *ram = ram_with(m, host0);
        if (ram && ram->ro_entry) {
            uint64_t off = (uint64_t)(host0 - ram->host);
            if (off + bytes <= ram->size) {
                kern_return_t kr = vm_map(mach_task_self(), &dst, (vm_size_t)bytes, 0,
                                          VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, (mach_port_t)ram->ro_entry,
                                          (vm_offset_t)off, FALSE, VM_PROT_READ, VM_PROT_READ, VM_INHERIT_NONE);
                if (kr == KERN_SUCCESS) return 0;
                dst = (vm_address_t)(uintptr_t)dst_ptr;
            }
        }
    }
    vm_prot_t cur, max;
    kern_return_t kr = vm_remap(mach_task_self(), &dst, (vm_size_t)bytes, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                                mach_task_self(), (vm_address_t)(uintptr_t)host0, FALSE, &cur, &max, VM_INHERIT_NONE);
    if (kr != KERN_SUCCESS) return (int)kr;
    if (!rw && mprotect(dst_ptr, (size_t)bytes, PROT_READ)) return -1;
    return 0;
}

static int map_run_locked(HvMachine *m, HvWindow *w, uint64_t va, const uint8_t *host0, uint32_t run, int rw) {
    if (w->n + run > MAXPAGES) {
        evict_some_locked(w, EVICT_BATCH);
        if (m->stats_interval) m->stats.win_evicts++;
    }
    uint8_t *dst_ptr = win_host_for(w, va);
    if (!dst_ptr) return -1;
    uint64_t bytes = (uint64_t)run * WPAGE;
    int mr = map_pages_host(m, dst_ptr, host0, bytes, rw);
    if (mr != 0) {
        if (mr < 0) unmap_range(w, va, bytes);
        static int remap_err_logged;
        if (!remap_err_logged) {
            remap_err_logged = 1;
            fprintf(stderr, "henge: window map failed: rc=%d va=%llx run=%u host=%p\n",
                    mr, (unsigned long long)va, run, (const void *)host0);
        }
        return -1;
    }
    uint32_t rw_bit = (rw && w->pool_idx >= 0 && w->pool_idx < 16) ? (1u << w->pool_idx) : 0u;
    for (uint32_t k = 0; k < run; k++) {
        uint64_t vk = va + (uint64_t)k * WPAGE;
        const uint8_t *hk = host0 + (uint64_t)k * WPAGE;
        uint32_t j = hash(vk);
        while (w->slot[j].va) j = (j + 1) & (SLOTS - 1);
        w->slot[j].va = vk;
        w->slot[j].host = hk;
        w->slot[j].rw = (uint8_t)rw;
        if (rw) {
            w->rw_n++;
            win_note_rw_page(m, hk, rw_bit);
        }
        w->slot[j].pos = (uint16_t)w->n;
        w->live[w->n++] = (uint16_t)j;
    }
    return 0;
}

static int slab_map_run_locked(HvMachine *m, HvWin2Slab *s, uint64_t va, const uint8_t *host0, uint32_t run, int rw) {
    if (s->n + run > MAXPAGES) {
        slab_evict_some_locked(s, EVICT_BATCH);
        if (m->stats_interval) m->stats.win_evicts++;
    }
    if (s->lo == ~0ull || va < s->lo || va >= s->hi) return -1;
    uint8_t *dst_ptr = s->base + (va - s->lo);
    uint64_t bytes = (uint64_t)run * WPAGE;
    int mr = map_pages_host(m, dst_ptr, host0, bytes, rw);
    if (mr != 0) {
        if (mr < 0) slab_unmap_range(s, va, bytes);
        return -1;
    }
    uint32_t rw_bit = (rw && s->pool_idx >= 0 && s->pool_idx < 16) ? (1u << (16 + s->pool_idx)) : 0u;
    for (uint32_t k = 0; k < run; k++) {
        uint64_t vk = va + (uint64_t)k * WPAGE;
        const uint8_t *hk = host0 + (uint64_t)k * WPAGE;
        uint32_t j = slab_hash(vk);
        while (s->slot[j].va) j = (j + 1) & (SLOTS - 1);
        s->slot[j].va = vk;
        s->slot[j].host = hk;
        s->slot[j].rw = (uint8_t)rw;
        if (rw) {
            s->rw_n++;
            win_note_rw_page(m, hk, rw_bit);
        }
        s->slot[j].pos = (uint16_t)s->n;
        s->live[s->n++] = (uint16_t)j;
    }
    return 0;
}

static int kw_map_run_locked(HvMachine *m, HvKernelWindow *kw, uint64_t va, const uint8_t *host0, uint32_t run, int rw) {
    if (kw->n + run > MAXPAGES) kw_evict_some_locked(kw, EVICT_BATCH);
    if (kw->lo == ~0ull || va < kw->lo || va >= kw->hi) return -1;
    uint8_t *dst_ptr = kw->base + (va - kw->lo);
    uint64_t bytes = (uint64_t)run * WPAGE;
    int mr = map_pages_host(m, dst_ptr, host0, bytes, rw);
    if (mr != 0) {
        if (mr < 0) kw_unmap_range(kw, va, bytes);
        return -1;
    }
    for (uint32_t k = 0; k < run; k++) {
        uint64_t vk = va + (uint64_t)k * WPAGE;
        const uint8_t *hk = host0 + (uint64_t)k * WPAGE;
        uint32_t j = kw_hash(vk);
        while (kw->slot[j].va) j = (j + 1) & (SLOTS - 1);
        kw->slot[j].va = vk;
        kw->slot[j].host = hk;
        kw->slot[j].rw = (uint8_t)rw;
        if (rw) kw->rw_n++;
        kw->slot[j].pos = (uint16_t)kw->n;
        kw->live[kw->n++] = (uint16_t)j;
    }
    (void)m;
    return 0;
}

static int kwin_signal(HvMachine *m, HvCpu *cpu, HvKernelWindow *kw, uint64_t addr, ucontext_t *uc, uint64_t tlb_path) {
    uint64_t woff = addr - (uint64_t)(uintptr_t)kw->base;
    uint64_t lo = __atomic_load_n(&kw->lo, __ATOMIC_ACQUIRE);
    if (lo == ~0ull) {
        if (m->stats_interval) m->stats.kwin_misses++;
        uc->uc_mcontext->__ss.__pc = tlb_path;
        return 1;
    }
    uint64_t pg_off = woff & ~(WPAGE - 1);
    int in_win = pg_off < kw->size && !m->watch_va && !m->watch_pa;
    uint64_t va = lo + pg_off;
    uint64_t r_hi = lo + kw->size;
    int write = (uc->uc_mcontext->__es.__esr >> 6) & 1; /* WnR */
    int table = (cpu->pstate_extra & HV_PSTATE_PAN) ? 2 : 1;
    HvTlbEntry *e = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
    if (in_win) {
        uint64_t tag0 = e->tag;
        int r0 = hv_tlb_is_r(tag0) && hv_tlb_tag_va(tag0) == va;
        int w0 = hv_tlb_is_rw(tag0) && hv_tlb_tag_va(tag0) == va;
        if (!(write ? w0 : r0)) hv_tlb_refill(cpu, va, (uint32_t)((write ? 1 : 0) | (table << 1)));
    }
    int done = 0;
    uint32_t mapped_pages = 0;
    spin_lock(&kw->lock);
    uint64_t tag = e->tag;
    int r_ok = hv_tlb_is_r(tag) && hv_tlb_tag_va(tag) == va;
    int w_ok = hv_tlb_is_rw(tag) && hv_tlb_tag_va(tag) == va;
    if (in_win && kw->lo == lo && (write ? w_ok : r_ok)) {
        const uint8_t *host0 = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
        HvRam *ram = ram_with(m, host0);
        uint64_t pg0 = ram ? (uint64_t)(host0 - ram->host) >> HV_TLB_PAGE_BITS : 0;
        if (ram) {
            HvAccess acc = write ? HV_ACC_WRITE : HV_ACC_READ;
            HvWalk wk0;
            hv_mmu_walk(cpu, va, acc, 1, &wk0);
            uint64_t pa0 = ram->pa + (uint64_t)(host0 - ram->host);
            /* PAN invariant: map ONLY kernel-only (AP[1]==0, !el0_acc) pages so PAN=0 and PAN=1 share kwin safely. */
            if (!wk0.fsc && !wk0.el0_acc && wk0.block_size >= WPAGE && (wk0.pa & ~(WPAGE - 1)) == pa0) {
                int rw = w_ok && wk0.w && !ram->readonly && !__atomic_load_n(&ram->code_pages[pg0], __ATOMIC_SEQ_CST);
                if (rw || !write) {
                    int existing = kw_find(kw, va);
                    if (existing >= 0 && kw->slot[existing].host == host0) {
                        if (rw && !kw->slot[existing].rw) {
                            if (mprotect(kw->base + pg_off, WPAGE, PROT_READ | PROT_WRITE) == 0 ||
                                map_pages_host(m, kw->base + pg_off, host0, WPAGE, 1) == 0) {
                                kw->slot[existing].rw = 1;
                                kw->rw_n++;
                                done = 1;
                                mapped_pages = 1;
                            }
                        } else if (!write || kw->slot[existing].rw) {
                            done = 1;
                        }
                    } else {
                        if (existing >= 0) kw_erase(kw, (uint32_t)existing);
                        uint32_t run = 1;
                        if (wk0.block_size >= 2 * WPAGE) {
                            /* 2 MB / 32 MB L2 kernel block (physmap / kernel heap / kernel text): zero extra walks! */
                            uint64_t blk_rem = wk0.block_size - (va & (wk0.block_size - 1));
                            uint64_t max_rem = r_hi - va;
                            if (blk_rem > max_rem) blk_rem = max_rem;
                            uint32_t lim = (uint32_t)(blk_rem >> HV_TLB_PAGE_BITS);
                            if (lim > BATCH_MAX) lim = BATCH_MAX;
                            for (uint32_t k = 1; k < lim; k++) {
                                uint64_t va_k = va + (uint64_t)k * WPAGE;
                                if (kw_find(kw, va_k) >= 0) break;
                                uint64_t pa_k = pa0 + (uint64_t)k * WPAGE;
                                if (pa_k < ram->pa || pa_k + WPAGE - ram->pa > ram->size) break;
                                uint64_t pg_k = (pa_k - ram->pa) >> HV_TLB_PAGE_BITS;
                                int rw_k = wk0.w && !ram->readonly &&
                                           !__atomic_load_n(&ram->code_pages[pg_k], __ATOMIC_SEQ_CST);
                                if (rw_k != rw) break;
                                run++;
                            }
                        } else {
                            int ap_table = 0;
                            const uint64_t *l3_host = hv_mmu_el1_l3_table(cpu, va, &ap_table);
                            if (l3_host) {
                                uint32_t l3_idx0 = (uint32_t)((va >> HV_TLB_PAGE_BITS) & 2047u);
                                const uint64_t oa_mask = 0x0000ffffffffffffull;
                                uint64_t l2_rem = L2_REGION_BYTES - (va & (L2_REGION_BYTES - 1));
                                uint64_t max_rem = r_hi - va;
                                if (l2_rem > max_rem) l2_rem = max_rem;
                                uint32_t lim = (uint32_t)(l2_rem >> HV_TLB_PAGE_BITS);
                                if (lim > BATCH_MAX) lim = BATCH_MAX;
                                for (uint32_t k = 1; k < lim; k++) {
                                    uint64_t va_k = va + (uint64_t)k * WPAGE;
                                    if (kw_find(kw, va_k) >= 0) break;
                                    uint64_t desc = __atomic_load_n(&l3_host[l3_idx0 + k], __ATOMIC_RELAXED);
                                    if ((desc & 0x403ull) != 0x403ull) break;
                                    int ap = (int)((desc >> 6) & 3u);
                                    if ((ap & 1) && !(ap_table & 1)) break; /* EL0-accessible: PAN unsafe */
                                    int wk_w = !((ap & 2) || (ap_table & 2));
                                    if (write && !wk_w) break;
                                    uint64_t pa_k = desc & oa_mask & ~(WPAGE - 1);
                                    if (pa_k != pa0 + (uint64_t)k * WPAGE) break;
                                    if (pa_k < ram->pa || pa_k + WPAGE - ram->pa > ram->size) break;
                                    uint64_t pg_k = (pa_k - ram->pa) >> HV_TLB_PAGE_BITS;
                                    int rw_k = wk_w && !ram->readonly &&
                                               !__atomic_load_n(&ram->code_pages[pg_k], __ATOMIC_SEQ_CST);
                                    if (rw_k != rw) break;
                                    run++;
                                }
                            }
                        }
                        if (kw_map_run_locked(m, kw, va, host0, run, rw) == 0) {
                            done = 1;
                            mapped_pages = run;
                        }
                    }
                }
            }
        }
    }
    spin_unlock(&kw->lock);
    if (m->stats_interval) {
        if (done) {
            m->stats.kwin_maps++;
            m->stats.kwin_pages += mapped_pages;
        } else {
            m->stats.kwin_misses++;
        }
    }
    if (!done) uc->uc_mcontext->__ss.__pc = tlb_path;
    return 1;
}

static int sw_map_run_locked(HvMachine *m, HvSharedWindow *sw, uint64_t va, const uint8_t *host0, uint32_t run) {
    if (sw->n + run > MAXPAGES) sw_evict_some_locked(sw, EVICT_BATCH);
    if (va < sw->va_lo || va >= sw->va_hi) return -1;
    uint8_t *dst_ptr = sw->base + (va - sw->va_lo);
    uint64_t bytes = (uint64_t)run * WPAGE;
    int mr = map_pages_host(m, dst_ptr, host0, bytes, 0);
    if (mr != 0) {
        if (mr < 0) sw_unmap_range(sw, va, bytes);
        return -1;
    }
    for (uint32_t k = 0; k < run; k++) {
        uint64_t vk = va + (uint64_t)k * WPAGE;
        const uint8_t *hk = host0 + (uint64_t)k * WPAGE;
        uint32_t j = sw_hash(vk);
        while (sw->slot[j].va) j = (j + 1) & (SLOTS - 1);
        sw->slot[j].va = vk;
        sw->slot[j].host = hk;
        sw->slot[j].pos = (uint16_t)sw->n;
        sw->live[sw->n++] = (uint16_t)j;
    }
    uint32_t ch = (uint32_t)((va - sw->va_lo) >> 25);
    if (ch < WIN_SHARED_CHUNKS) {
        sw->chunk_pages[ch] += (uint16_t)run;
        sw->live_chunks[ch >> 6] |= 1ull << (ch & 63);
    }
    return 0;
}

static int swin_signal(HvMachine *m, HvCpu *cpu, HvSharedWindow *sw, uint64_t addr, ucontext_t *uc, uint64_t tlb_path) {
    int write = (uc->uc_mcontext->__es.__esr >> 6) & 1; /* WnR */
    if (write) {
        if (m->stats_interval) m->stats.swin_misses++;
        uc->uc_mcontext->__ss.__pc = tlb_path;
        return 1;
    }
    uint64_t woff = addr - (uint64_t)(uintptr_t)sw->base;
    uint64_t pg_off = woff & ~(WPAGE - 1);
    int in_win = pg_off < sw->size && !m->watch_va && !m->watch_pa;
    uint64_t va = sw->va_lo + pg_off;
    HvTlbEntry *e = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 0);
    if (in_win) {
        uint64_t tag0 = e->tag;
        if (!(hv_tlb_is_r(tag0) && hv_tlb_tag_va(tag0) == va)) hv_tlb_refill(cpu, va, 0);
    }
    int done = 0;
    uint32_t mapped_pages = 0;
    uint32_t ch = (uint32_t)(pg_off >> 25);
    spin_lock(&sw->lock);
    uint64_t tag = e->tag;
    int r_ok = hv_tlb_is_r(tag) && hv_tlb_tag_va(tag) == va;
    int w_ok = hv_tlb_is_rw(tag) && hv_tlb_tag_va(tag) == va;
    if (in_win && w_ok && ch < WIN_SHARED_CHUNKS) {
        /* Chunk now holds a writable page (e.g. mprotect RW): blacklist it immediately to stop future faults. */
        sw_blacklist_chunk_locked(sw, m, ch);
    } else if (in_win && r_ok && !w_ok && ch < WIN_SHARED_CHUNKS &&
               !((sw->rw_chunks[ch >> 6] >> (ch & 63)) & 1u)) {
        const uint8_t *host0 = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
        HvRam *ram = ram_with(m, host0);
        uint64_t la = 0, ld = 0;
        if (ram && hv_mmu_read_user_l2_desc(cpu, cpu->ttbr0_el1, WIN_SHARED_LO, ch, &la, &ld)) {
            uint64_t tbase = cpu->ttbr0_el1 & 0x0000ffffffffffffull;
            int conf = (int)((sw->confirmed[ch >> 6] >> (ch & 63)) & 1u);
            if (!conf && tbase) {
                if (sw->seed_ttbr0[ch] == 0) {
                    if (!sw->shared_attrs) sw->shared_attrs = la;
                    if (la == sw->shared_attrs) {
                        sw->seed_ttbr0[ch] = tbase;
                        sw->shared_l2[ch] = ld;
                    }
                } else if (sw->seed_ttbr0[ch] != tbase && sw->shared_l2[ch] == ld && sw->shared_attrs == la) {
                    sw->confirmed[ch >> 6] |= 1ull << (ch & 63);
                    conf = 1;
                }
            }
            if (conf && la == sw->shared_attrs && ld == sw->shared_l2[ch]) {
                int existing = sw_find(sw, va);
                if (existing >= 0 && sw->slot[existing].host == host0) {
                    done = 1;
                } else {
                    /* Before activating a brand-new chunk in m->swin, verify every other vCPU currently
                       attached to m->swin shares the exact same (la, ld) for ch, using Dekker ordering
                       against swin_attach_for_ttbr0 (write gen+live_chunks -> SEQ_CST -> inspect cpus). */
                    int peers_ok = 1;
                    int new_chunk = (sw->chunk_pages[ch] == 0);
                    if (new_chunk) {
                        sw->live_chunks[ch >> 6] |= 1ull << (ch & 63);
                        __atomic_store_n(&sw->gen, sw->gen + 1, __ATOMIC_SEQ_CST);
                        for (int i = 0; i < m->ncpus; i++) {
                            HvCpu *other = m->cpus[i];
                            if (!other || other == cpu) continue;
                            uint64_t ob = __atomic_load_n(&other->swin_base, __ATOMIC_SEQ_CST);
                            if (!ob || ob == HV_WINDOW_DUMMY_BASE) continue;
                            uint64_t ot = __atomic_load_n(&other->ttbr0_el1, __ATOMIC_ACQUIRE);
                            if ((ot & 0x0000ffffffffffffull) == tbase) continue;
                            uint64_t ola = 0, old = 0;
                            if (!hv_mmu_read_user_l2_desc(cpu, ot, WIN_SHARED_LO, ch, &ola, &old) ||
                                ola != la || old != ld) {
                                peers_ok = 0;
                                break;
                            }
                        }
                        if (!peers_ok) sw->live_chunks[ch >> 6] &= ~(1ull << (ch & 63));
                    }
                    int ap_table = 0, uxn_table = 0;
                    const uint64_t *l3_host = peers_ok ? hv_mmu_el0_l3_table(cpu, va, &ap_table, &uxn_table) : NULL;
                    if (l3_host) {
                        uint32_t l3_idx0 = (uint32_t)((va >> HV_TLB_PAGE_BITS) & 2047u);
                        uint64_t d0 = __atomic_load_n(&l3_host[l3_idx0], __ATOMIC_RELAXED);
                        int ap0 = (int)((d0 >> 6) & 3u);
                        int ro0 = (ap0 & 2) || (ap_table & 2);
                        int el0_0 = (ap0 & 1) && !(ap_table & 1);
                        const uint64_t oa_mask = 0x0000ffffffffffffull;
                        uint64_t pa0 = d0 & oa_mask & ~(WPAGE - 1);
                        if ((d0 & 0x403ull) == 0x403ull && el0_0 && ro0 &&
                            pa0 == ram->pa + (uint64_t)(host0 - ram->host)) {
                            if (existing >= 0) sw_erase(sw, (uint32_t)existing);
                            uint32_t run = 1;
                            uint64_t l2_end = (va & ~(L2_REGION_BYTES - 1)) + L2_REGION_BYTES;
                            uint64_t run_lim = l2_end < sw->va_hi ? l2_end : sw->va_hi;
                            for (uint32_t k = 1; k < BATCH_MAX; k++) {
                                uint64_t va_k = va + (uint64_t)k * WPAGE;
                                if (va_k >= run_lim) break;
                                if (sw_find(sw, va_k) >= 0) break;
                                uint64_t dk = __atomic_load_n(&l3_host[l3_idx0 + k], __ATOMIC_RELAXED);
                                if ((dk & 0x403ull) != 0x403ull) break;
                                int apk = (int)((dk >> 6) & 3u);
                                if (!((apk & 1) && !(ap_table & 1)) || !((apk & 2) || (ap_table & 2))) break;
                                uint64_t pa_k = dk & oa_mask & ~(WPAGE - 1);
                                if (pa_k != pa0 + (uint64_t)k * WPAGE) break;
                                if (pa_k < ram->pa || pa_k + WPAGE - ram->pa > ram->size) break;
                                run++;
                            }
                            if (sw_map_run_locked(m, sw, va, host0, run) == 0) {
                                done = 1;
                                mapped_pages = run;
                                /* Bounded 64 KB non-contiguous L3 neighbor prefault (now 1-syscall RO vm_map):
                                   XNU demand-paged frames are rarely physically contiguous; pre-mapping up to 3
                                   neighboring valid RO pages in the same 64 KB cluster cuts SIGBUS traps 3-4x. */
                                if (run < 4u && sw->n + 8u < MAXPAGES) {
                                    uint64_t l2_lo = va & ~(L2_REGION_BYTES - 1);
                                    uint64_t cl_lo = va & ~(4ull * WPAGE - 1);
                                    uint64_t cl_hi = cl_lo + 4ull * WPAGE;
                                    if (cl_lo < l2_lo) cl_lo = l2_lo;
                                    if (cl_lo < sw->va_lo) cl_lo = sw->va_lo;
                                    if (cl_hi > run_lim) cl_hi = run_lim;
                                    uint64_t run_end = va + (uint64_t)run * WPAGE;
                                    for (uint64_t va_k = cl_lo; va_k < cl_hi; va_k += WPAGE) {
                                        if (va_k >= va && va_k < run_end) continue;
                                        if (sw_find(sw, va_k) >= 0) continue;
                                        uint32_t idx_k = (uint32_t)((va_k >> HV_TLB_PAGE_BITS) & 2047u);
                                        uint64_t dk = __atomic_load_n(&l3_host[idx_k], __ATOMIC_RELAXED);
                                        if ((dk & 0x403ull) != 0x403ull) continue;
                                        int apk = (int)((dk >> 6) & 3u);
                                        if (!((apk & 1) && !(ap_table & 1)) || !((apk & 2) || (ap_table & 2))) continue;
                                        uint64_t pa_k = dk & oa_mask & ~(WPAGE - 1);
                                        if (pa_k < ram->pa || pa_k + WPAGE - ram->pa > ram->size) continue;
                                        if (sw_map_run_locked(m, sw, va_k, ram->host + (pa_k - ram->pa), 1) == 0)
                                            mapped_pages++;
                                    }
                                }
                            }
                        }
                    }
                    if (!done && new_chunk && sw->chunk_pages[ch] == 0)
                        sw->live_chunks[ch >> 6] &= ~(1ull << (ch & 63));
                }
            } else if (conf && (la != sw->shared_attrs || ld != sw->shared_l2[ch])) {
                /* This process diverges from the shared L2 chunk: detach its swin_base safely. */
                sync_cpu_swin(cpu, sw, 0);
                HvWindow *cw = cpu->pc_state ? __atomic_load_n(&cpu->pc_state->win, __ATOMIC_ACQUIRE) : NULL;
                if (cw) {
                    cw->swin_eligible = 0;
                    cw->swin_ok_gen = 0;
                }
            }
        }
    }
    spin_unlock(&sw->lock);
    if (m->stats_interval) {
        if (done) {
            m->stats.swin_maps++;
            m->stats.swin_pages += mapped_pages;
        } else {
            m->stats.swin_misses++;
        }
    }
    if (!done) uc->uc_mcontext->__ss.__pc = tlb_path;
    return 1;
}

static int slab_signal(HvMachine *m, HvCpu *cpu, HvWindow *w, HvWin2Slab *s, uint64_t addr, ucontext_t *uc, uint64_t tlb_path) {
    uint64_t woff = addr - (uint64_t)(uintptr_t)s->base;
    uint64_t lo = __atomic_load_n(&s->lo, __ATOMIC_ACQUIRE);
    if (lo == ~0ull) {
        sync_cpu_win2(cpu, w);
        if (m->stats_interval) { m->stats.win_misses++; m->stats.win_miss_why[4]++; }
        uc->uc_mcontext->__ss.__pc = tlb_path;
        return 1;
    }
    uint64_t pg_off = woff & ~(WPAGE - 1);
    uint64_t r_lo = lo, r_hi = lo + s->size;
    uint64_t va = lo + pg_off;
    int in_win = pg_off < s->size && !m->watch_va && !m->watch_pa;
    int write = (uc->uc_mcontext->__es.__esr >> 6) & 1; /* WnR */
    int done = 0;
    uint32_t mapped_pages = 0;
    HvTlbEntry *e = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 0);
    if (in_win) {
        uint64_t tag0 = e->tag;
        int r0 = hv_tlb_is_r(tag0) && hv_tlb_tag_va(tag0) == va;
        int w0 = hv_tlb_is_rw(tag0) && hv_tlb_tag_va(tag0) == va;
        if (!(write ? w0 : r0)) hv_tlb_refill(cpu, va, (uint32_t)(write ? 1 : 0));
        /* If a guest store hits a writable JIT/code page (e.g. JSC emitting code into its RWX pool),
           invalidate the page's stale code once via deadlock-free trylock so win1 can upgrade it to RW,
           eliminating 100K/s repeated SIGBUS traps on subsequent 4-byte stores to the same page. */
        if (write) {
            uint64_t tag1 = e->tag;
            int r1 = hv_tlb_is_r(tag1) && hv_tlb_tag_va(tag1) == va;
            int w1 = hv_tlb_is_rw(tag1) && hv_tlb_tag_va(tag1) == va;
            if (r1 && !w1) {
                const uint8_t *h1 = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
                HvRam *r_cp = ram_with(m, h1);
                if (r_cp && !r_cp->readonly) {
                    uint64_t pg1 = (uint64_t)(h1 - r_cp->host) >> HV_TLB_PAGE_BITS;
                    if (__atomic_load_n(&r_cp->code_pages[pg1], __ATOMIC_ACQUIRE)) {
                        HvWalk wk;
                        hv_mmu_walk(cpu, va, HV_ACC_WRITE, 0, &wk);
                        if (!wk.fsc && wk.w && wk.block_size >= WPAGE) {
                            if (hv_invalidate_code_trylock(m, r_cp->pa + (pg1 << HV_TLB_PAGE_BITS)))
                                hv_tlb_refill(cpu, va, 1u);
                        }
                    }
                }
            }
        }
    }
    slab_lock(s);
    uint64_t tag = e->tag;
    int r_ok = hv_tlb_is_r(tag) && hv_tlb_tag_va(tag) == va;
    int w_ok = hv_tlb_is_rw(tag) && hv_tlb_tag_va(tag) == va;
    if (in_win && s->lo == lo && s->owner == w && (write ? w_ok : r_ok)) {
        const uint8_t *host0 = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
        HvRam *ram = ram_with(m, host0);
        uint64_t pg0 = ram ? (uint64_t)(host0 - ram->host) >> HV_TLB_PAGE_BITS : 0;
        int rw = w_ok && ram && !ram->readonly && !__atomic_load_n(&ram->code_pages[pg0], __ATOMIC_SEQ_CST);
        if (ram && (rw || !write)) {
            int existing = slab_find(s, va);
            if (existing >= 0 && s->slot[existing].host == host0) {
                if (rw && !s->slot[existing].rw) {
                    uint8_t *hp = s->base + pg_off;
                    if (mprotect(hp, WPAGE, PROT_READ | PROT_WRITE) == 0 ||
                        map_pages_host(m, hp, host0, WPAGE, 1) == 0) {
                        s->slot[existing].rw = 1;
                        s->rw_n++;
                        if (s->pool_idx >= 0 && s->pool_idx < 16)
                            win_note_rw_page(m, host0, 1u << (16 + s->pool_idx));
                        done = 1;
                        mapped_pages = 1;
                    }
                } else if (!write || s->slot[existing].rw) {
                    done = 1;
                }
            } else {
                int ap_table = 0, uxn_table = 0;
                const uint64_t *l3_host = hv_mmu_el0_l3_table(cpu, va, &ap_table, &uxn_table);
                uint32_t l3_idx0 = (uint32_t)((va >> HV_TLB_PAGE_BITS) & 2047u);
                HvAccess acc = write ? HV_ACC_WRITE : HV_ACC_READ;
                /* win2 strictly maps non-executable (UXN=1) data pages so JSC JIT pages never enter win2. */
                int win2_uxn_ok = 1;
                if (l3_host) {
                    uint64_t d0 = __atomic_load_n(&l3_host[l3_idx0], __ATOMIC_RELAXED);
                    if ((d0 & 0x403ull) != 0x403ull || !(((d0 >> 54) & 1u) | (uint64_t)uxn_table))
                        win2_uxn_ok = 0;
                } else {
                    HvWalk wk0;
                    hv_mmu_walk(cpu, va, acc, 0, &wk0);
                    if (wk0.fsc || wk0.x) win2_uxn_ok = 0;
                }
                if (win2_uxn_ok) {
                    if (existing >= 0) slab_erase(s, (uint32_t)existing);
                    const uint64_t oa_mask = 0x0000ffffffffffffull;
                    uint64_t l2_lo = va & ~(L2_REGION_BYTES - 1);
                    uint64_t l2_end = l2_lo + L2_REGION_BYTES;
                    uint64_t run_lo_lim = l2_lo > r_lo ? l2_lo : r_lo;
                    if (run_lo_lim < WPAGE) run_lo_lim = WPAGE;
                    uint64_t run_lim = l2_end < r_hi ? l2_end : r_hi;
                    uint32_t back = 0;
                    for (uint32_t k = 1; k < BATCH_MAX && va >= run_lo_lim + (uint64_t)k * WPAGE; k++) {
                        uint64_t va_k = va - (uint64_t)k * WPAGE;
                        if (slab_find(s, va_k) >= 0) break;
                        uint64_t pa_k;
                        int wk_w;
                        if (l3_host) {
                            uint64_t desc = __atomic_load_n(&l3_host[l3_idx0 - k], __ATOMIC_RELAXED);
                            if ((desc & 0x403ull) != 0x403ull) break;
                            if (!(((desc >> 54) & 1u) | (uint64_t)uxn_table)) break;
                            int ap = (int)((desc >> 6) & 3u);
                            if (!((ap & 1) && !(ap_table & 1))) break;
                            wk_w = !((ap & 2) || (ap_table & 2));
                            if (write && !wk_w) break;
                            pa_k = desc & oa_mask & ~(WPAGE - 1);
                        } else {
                            HvWalk wk;
                            hv_mmu_walk(cpu, va_k, acc, 0, &wk);
                            if (wk.fsc || wk.block_size < WPAGE || !wk.r || wk.x) break;
                            pa_k = wk.pa & ~(WPAGE - 1);
                            wk_w = wk.w;
                        }
                        if (pa_k < ram->pa || pa_k + WPAGE - ram->pa > ram->size) break;
                        const uint8_t *host_k = ram->host + (pa_k - ram->pa);
                        if (host_k != host0 - (uint64_t)k * WPAGE) break;
                        uint64_t pg_k = (pa_k - ram->pa) >> HV_TLB_PAGE_BITS;
                        int rw_k = wk_w && !ram->readonly && !__atomic_load_n(&ram->code_pages[pg_k], __ATOMIC_SEQ_CST);
                        if (rw_k != rw) break;
                        back++;
                    }
                    uint32_t fwd = 0;
                    for (uint32_t k = 1; back + 1u + fwd < BATCH_MAX; k++) {
                        uint64_t va_k = va + (uint64_t)k * WPAGE;
                        if (va_k >= run_lim) break;
                        if (slab_find(s, va_k) >= 0) break;
                        uint64_t pa_k;
                        int wk_w;
                        if (l3_host) {
                            uint64_t desc = __atomic_load_n(&l3_host[l3_idx0 + k], __ATOMIC_RELAXED);
                            if ((desc & 0x403ull) != 0x403ull) break;
                            if (!(((desc >> 54) & 1u) | (uint64_t)uxn_table)) break;
                            int ap = (int)((desc >> 6) & 3u);
                            if (!((ap & 1) && !(ap_table & 1))) break;
                            wk_w = !((ap & 2) || (ap_table & 2));
                            if (write && !wk_w) break;
                            pa_k = desc & oa_mask & ~(WPAGE - 1);
                        } else {
                            HvWalk wk;
                            hv_mmu_walk(cpu, va_k, acc, 0, &wk);
                            if (wk.fsc || wk.block_size < WPAGE || !wk.r || wk.x) break;
                            pa_k = wk.pa & ~(WPAGE - 1);
                            wk_w = wk.w;
                        }
                        if (pa_k < ram->pa || pa_k + WPAGE - ram->pa > ram->size) break;
                        const uint8_t *host_k = ram->host + (pa_k - ram->pa);
                        if (host_k != host0 + (uint64_t)k * WPAGE) break;
                        uint64_t pg_k = (pa_k - ram->pa) >> HV_TLB_PAGE_BITS;
                        int rw_k = wk_w && !ram->readonly && !__atomic_load_n(&ram->code_pages[pg_k], __ATOMIC_SEQ_CST);
                        if (rw_k != rw) break;
                        fwd++;
                    }
                    uint32_t run = back + 1u + fwd;
                    uint64_t run_va = va - (uint64_t)back * WPAGE;
                    const uint8_t *run_host = host0 - (uint64_t)back * WPAGE;
                    if (slab_map_run_locked(m, s, run_va, run_host, run, rw) == 0) {
                        done = 1;
                        mapped_pages = run;
                        /* Bounded 64 KB non-contiguous L3 neighbor prefault (RO neighbors use 1-syscall vm_map). */
                        if (l3_host && run < 4u && s->n + 8u < MAXPAGES) {
                            uint64_t cl_lo = va & ~(4ull * WPAGE - 1);
                            uint64_t cl_hi = cl_lo + 4ull * WPAGE;
                            if (cl_lo < run_lo_lim) cl_lo = run_lo_lim;
                            if (cl_hi > run_lim) cl_hi = run_lim;
                            uint64_t run_end = run_va + (uint64_t)run * WPAGE;
                            for (uint64_t va_k = cl_lo; va_k < cl_hi; va_k += WPAGE) {
                                if (va_k >= run_va && va_k < run_end) continue;
                                if (slab_find(s, va_k) >= 0) continue;
                                uint32_t idx_k = (uint32_t)((va_k >> HV_TLB_PAGE_BITS) & 2047u);
                                uint64_t dk = __atomic_load_n(&l3_host[idx_k], __ATOMIC_RELAXED);
                                if ((dk & 0x403ull) != 0x403ull) continue;
                                if (!(((dk >> 54) & 1u) | (uint64_t)uxn_table)) continue;
                                int apk = (int)((dk >> 6) & 3u);
                                if (!((apk & 1) && !(ap_table & 1))) continue;
                                int wk_w = !((apk & 2) || (ap_table & 2));
                                uint64_t pa_k = dk & oa_mask & ~(WPAGE - 1);
                                if (pa_k < ram->pa || pa_k + WPAGE - ram->pa > ram->size) continue;
                                uint64_t pg_k = (pa_k - ram->pa) >> HV_TLB_PAGE_BITS;
                                int rw_k = wk_w && !ram->readonly && !__atomic_load_n(&ram->code_pages[pg_k], __ATOMIC_SEQ_CST);
                                if (slab_map_run_locked(m, s, va_k, ram->host + (pa_k - ram->pa), 1, rw_k) == 0)
                                    mapped_pages++;
                            }
                        }
                    }
                }
            }
        }
    }
    int unlatched = 0;
    if (done) {
        s->fail_streak = 0;
    } else if (in_win && s->lo == lo && s->owner == w) {
        /* Circuit breaker: unlatch and blacklist this 2 GB tag after 64 consecutive unmappable
           faults (e.g. UXN=0 JIT/code or write-guarded pages) to prevent 100K/s SIGBUS storms. */
        if (++s->fail_streak >= 64u) {
            uint64_t bad_tag = lo >> s->shift;
            uint32_t bi = __atomic_fetch_add(&w->win2_bad_next, 1, __ATOMIC_RELAXED) & 3u;
            __atomic_store_n(&w->win2_bad_tags[bi], bad_tag, __ATOMIC_RELEASE);
            slab_drop_all_locked(s);
            s->hi = 0;
            __atomic_store_n(&s->lo, ~0ull, __ATOMIC_RELEASE);
            s->fail_streak = 0;
            unlatched = 1;
        }
    }
    slab_unlock(s);
    if (unlatched) sync_cpu_win2(cpu, w);
    if (m->stats_interval) {
        if (done) {
            m->stats.win_maps++;
            m->stats.win_pages += mapped_pages;
            m->stats.win2_maps++;
            m->stats.win2_pages += mapped_pages;
        } else {
            m->stats.win_misses++;
            m->stats.win_miss_why[5]++;
        }
    }
    if (!done) uc->uc_mcontext->__ss.__pc = tlb_path;
    return 1;
}

int hv_window_signal(HvMachine *m, siginfo_t *info, void *ctx) {
    if (!m || (!m->win_pool && !m->kwin && !m->swin)) return 0;
    ucontext_t *uc = ctx;
    uint64_t pc = uc->uc_mcontext->__ss.__pc;
    uint64_t rx = (uint64_t)(uintptr_t)m->jit.base;
    uint64_t tlb_path = 0;
    int found_fault = 0;
    int is_aot_fault = 0;
    if (m->aot && hv_aot_fault_fallback(m->aot, pc, &tlb_path)) {
        found_fault = 1;
        is_aot_fault = 1;
    } else if (!m->jit.base || pc - rx >= (uint64_t)m->jit.capacity * 4) {
        return 0;
    }
    if (!found_fault && m->wft_enabled) {
        uint32_t woff = (uint32_t)((pc - rx) >> 2);
        uint32_t cid = woff >> HV_WFT_CHUNK_SHIFT;
        if (cid < m->wft_nchunks) {
            uint32_t lo_off = woff & (HV_WFT_CHUNK_WORDS - 1u);
            uint32_t len = __atomic_load_n(&m->wft_len[cid], __ATOMIC_ACQUIRE);
            const struct HvWinFaultEnt *ents = m->wft_base + (size_t)cid * HV_WFT_CHUNK_CAP;
            uint32_t lo = 0, hi = len;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                uint32_t f = ents[mid].fault_off;
                if (f == lo_off) {
                    tlb_path = rx + (((uint64_t)cid << HV_WFT_CHUNK_SHIFT) + ents[mid].tlb_off) * 4ull;
                    found_fault = 1;
                    break;
                }
                if (f < lo_off) lo = mid + 1u;
                else hi = mid;
            }
        }
    }
    if (!found_fault) {
        if (pc + 4 - rx >= (uint64_t)m->jit.capacity * 4) return 0;
        uint32_t marker = *(const uint32_t *)(uintptr_t)(pc + 4);
        if ((marker & 0x9f00001fu) != 0x1000001fu) return 0; /* ADR XZR, <the TLB path> */
        int64_t off = (int64_t)((((uint64_t)marker >> 5 & 0x7ffff) << 2) | (marker >> 29 & 3)) << 43 >> 43;
        tlb_path = pc + 4 + (uint64_t)off;
    }

    /* O(1) CPU lookup from x14 (HvCpu * + HV_CPU_BASE, valid in JIT code) verified against m->cpus[cpu->index]. */
    uint64_t cpu_reg = uc->uc_mcontext->__ss.__x[14];
    if (cpu_reg < HV_CPU_BASE || ((cpu_reg - HV_CPU_BASE) & 127u) != 0) return 0;
    HvCpu *cpu = (HvCpu *)(uintptr_t)(cpu_reg - HV_CPU_BASE);
    uint32_t cidx = cpu->index;
    if (cidx >= HV_MAX_CPUS || cidx >= (uint32_t)m->ncpus || m->cpus[cidx] != cpu) return 0;

    /* Alignment faults (e.g. misaligned LDAR/STLR/LDAPR, ARM64 DFSC 0x21) cannot be fixed by mapping the page:
       fall back to cold TLB/emulate even if the host pointer came from a SW-TLB group shortcut. Do not check
       BUS_ADRALN: Darwin delivers PROT_NONE SIGBUS with si_code=1. */
    if ((uc->uc_mcontext->__es.__esr & 0x3fu) == 0x21u) {
        if (m->stats_interval) { m->stats.win_misses++; m->stats.win_miss_why[1]++; }
        if (is_aot_fault) uc->uc_mcontext->__ss.__x[12] = 0;
        uc->uc_mcontext->__ss.__pc = tlb_path;
        return 1;
    }

    uint64_t addr = (uint64_t)(uintptr_t)info->si_addr;
    if (m->kwin && addr - (uint64_t)(uintptr_t)(m->kwin->base - WGUARD) < m->kwin->size + 2 * WGUARD) {
        int r = kwin_signal(m, cpu, m->kwin, addr, uc, tlb_path);
        if (r && is_aot_fault && uc->uc_mcontext->__ss.__pc == tlb_path) uc->uc_mcontext->__ss.__x[12] = 0;
        return r;
    }
    if (m->swin && addr - (uint64_t)(uintptr_t)(m->swin->base - WGUARD) < m->swin->size + 2 * WGUARD) {
        int r = swin_signal(m, cpu, m->swin, addr, uc, tlb_path);
        if (r && is_aot_fault && uc->uc_mcontext->__ss.__pc == tlb_path) uc->uc_mcontext->__ss.__x[12] = 0;
        return r;
    }
    if (m->swin && __atomic_load_n(&cpu->swin_base, __ATOMIC_RELAXED) == HV_WINDOW_DUMMY_BASE &&
        addr >= HV_WINDOW_DUMMY_BASE && addr - HV_WINDOW_DUMMY_BASE < (1ull << 48)) {
        if (m->stats_interval) m->stats.swin_misses++;
        if (is_aot_fault) uc->uc_mcontext->__ss.__x[12] = 0;
        uc->uc_mcontext->__ss.__pc = tlb_path;
        return 1;
    }

    if (!m->win_pool) return 0;
    HvWindow *w = cpu->pc_state ? __atomic_load_n(&cpu->pc_state->win, __ATOMIC_ACQUIRE) : NULL;
    if (!w) {
        if (cpu->win_base != HV_WINDOW_DUMMY_BASE) return 0;
        if (m->stats_interval) { m->stats.win_misses++; m->stats.win_miss_why[0]++; }
        if (is_aot_fault) uc->uc_mcontext->__ss.__x[12] = 0;
        uc->uc_mcontext->__ss.__pc = tlb_path;
        return 1;
    }

    uint64_t wcheck = addr - (uint64_t)(uintptr_t)(w->base - WGUARD);
    if (wcheck >= w->size + 2 * WGUARD) {
        for (int k = 0; k < 2; k++) {
            HvWin2Slab *s = __atomic_load_n(&w->win2[k], __ATOMIC_ACQUIRE);
            if (s && addr - (uint64_t)(uintptr_t)(s->base - WGUARD) < s->size + 2 * WGUARD) {
                int r = slab_signal(m, cpu, w, s, addr, uc, tlb_path);
                if (r && is_aot_fault && uc->uc_mcontext->__ss.__pc == tlb_path) uc->uc_mcontext->__ss.__x[12] = 0;
                return r;
            }
        }
        return 0;
    }
    uint64_t woff = addr - (uint64_t)(uintptr_t)w->base;
    uint64_t r_lo = w->va_lo, r_hi = w->va_hi;
    uint64_t va = w->va_lo + (woff & ~(WPAGE - 1));

    int write = (uc->uc_mcontext->__es.__esr >> 6) & 1; /* WnR */
    int done = 0;
    uint32_t mapped_pages = 0;
    HvTlbEntry *e = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 0);
    int in_win = woff < w->size && va != 0 && va >= r_lo && va < r_hi && !m->watch_va && !m->watch_pa;
    if (in_win) {
        uint64_t tag0 = e->tag;
        int r0 = hv_tlb_is_r(tag0) && hv_tlb_tag_va(tag0) == va;
        int w0 = hv_tlb_is_rw(tag0) && hv_tlb_tag_va(tag0) == va;
        if (!(write ? w0 : r0)) hv_tlb_refill(cpu, va, (uint32_t)(write ? 1 : 0));
        /* If a guest store hits a writable JIT/code page (e.g. JSC emitting code into its RWX pool),
           invalidate the page's stale code once via deadlock-free trylock so win1 can upgrade it to RW,
           eliminating 100K/s repeated SIGBUS traps on subsequent 4-byte stores to the same page. */
        if (write) {
            uint64_t tag1 = e->tag;
            int r1 = hv_tlb_is_r(tag1) && hv_tlb_tag_va(tag1) == va;
            int w1 = hv_tlb_is_rw(tag1) && hv_tlb_tag_va(tag1) == va;
            if (r1 && !w1) {
                const uint8_t *h1 = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
                HvRam *r_cp = ram_with(m, h1);
                if (r_cp && !r_cp->readonly) {
                    uint64_t pg1 = (uint64_t)(h1 - r_cp->host) >> HV_TLB_PAGE_BITS;
                    if (__atomic_load_n(&r_cp->code_pages[pg1], __ATOMIC_ACQUIRE)) {
                        HvWalk wk;
                        hv_mmu_walk(cpu, va, HV_ACC_WRITE, 0, &wk);
                        if (!wk.fsc && wk.w && wk.block_size >= WPAGE) {
                            if (hv_invalidate_code_trylock(m, r_cp->pa + (pg1 << HV_TLB_PAGE_BITS)))
                                hv_tlb_refill(cpu, va, 1u);
                        }
                    }
                }
            }
        }
    }
    win_lock(w);
    uint64_t tag = e->tag;
    int r_ok = hv_tlb_is_r(tag) && hv_tlb_tag_va(tag) == va;
    int w_ok = hv_tlb_is_rw(tag) && hv_tlb_tag_va(tag) == va;
    if (in_win && (write ? w_ok : r_ok)) {
        const uint8_t *host0 = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
        HvRam *ram = ram_with(m, host0);
        uint64_t pg0 = ram ? (uint64_t)(host0 - ram->host) >> HV_TLB_PAGE_BITS : 0;
        /* writable only where the TLB says so and the page holds no translated code (as tlb_fill's write_guard) */
        int rw = w_ok && ram && !ram->readonly && !__atomic_load_n(&ram->code_pages[pg0], __ATOMIC_SEQ_CST);
        if (ram && (rw || !write)) {
            int existing = find(w, va);
            if (existing >= 0 && w->slot[existing].host == host0) {
                if (rw && !w->slot[existing].rw) {
                    uint8_t *hp = win_host_for(w, va);
                    if (hp && (mprotect(hp, WPAGE, PROT_READ | PROT_WRITE) == 0 ||
                               map_pages_host(m, hp, host0, WPAGE, 1) == 0)) {
                        w->slot[existing].rw = 1;
                        w->rw_n++;
                        if (w->pool_idx >= 0 && w->pool_idx < 16)
                            win_note_rw_page(m, host0, 1u << w->pool_idx);
                        done = 1;
                        mapped_pages = 1;
                    }
                } else if (!write || w->slot[existing].rw) {
                    /* Already mapped with sufficient permissions (e.g. sibling thread just faulted it in). */
                    done = 1;
                }
            } else {
                /* Direct L3 table lookup via WalkCache (1 lookup instead of 8-32 full hv_mmu_walk calls). */
                int ap_table = 0, uxn_table = 0;
                const uint64_t *l3_host = hv_mmu_el0_l3_table(cpu, va, &ap_table, &uxn_table);
                uint32_t l3_idx0 = (uint32_t)((va >> HV_TLB_PAGE_BITS) & 2047u);
                HvAccess acc = write ? HV_ACC_WRITE : HV_ACC_READ;
                if (existing >= 0) erase(w, (uint32_t)existing);
                const uint64_t oa_mask = 0x0000ffffffffffffull;
                /* Bidirectional contiguous scan (backward + forward up to BATCH_MAX = 512 KB in ONE vm_remap):
                   catches downward stack growth and mid-buffer faults with zero speculative non-contiguous remaps. */
                uint64_t l2_lo = va & ~(L2_REGION_BYTES - 1);
                uint64_t l2_end = l2_lo + L2_REGION_BYTES;
                uint64_t run_lo_lim = l2_lo > r_lo ? l2_lo : r_lo;
                if (run_lo_lim < WPAGE) run_lo_lim = WPAGE;
                uint64_t run_lim = l2_end < r_hi ? l2_end : r_hi;
                uint32_t back = 0;
                for (uint32_t k = 1; k < BATCH_MAX && va >= run_lo_lim + (uint64_t)k * WPAGE; k++) {
                    uint64_t va_k = va - (uint64_t)k * WPAGE;
                    if (find(w, va_k) >= 0) break;
                    uint64_t pa_k;
                    int wk_w;
                    if (l3_host) {
                        uint64_t desc = __atomic_load_n(&l3_host[l3_idx0 - k], __ATOMIC_RELAXED);
                        if ((desc & 0x403ull) != 0x403ull) break;
                        int ap = (int)((desc >> 6) & 3u);
                        if (!((ap & 1) && !(ap_table & 1))) break;
                        wk_w = !((ap & 2) || (ap_table & 2));
                        if (write && !wk_w) break;
                        pa_k = desc & oa_mask & ~(WPAGE - 1);
                    } else {
                        HvWalk wk;
                        hv_mmu_walk(cpu, va_k, acc, 0, &wk);
                        if (wk.fsc || wk.block_size < WPAGE || !wk.r) break;
                        pa_k = wk.pa & ~(WPAGE - 1);
                        wk_w = wk.w;
                    }
                    if (pa_k < ram->pa || pa_k + WPAGE - ram->pa > ram->size) break;
                    const uint8_t *host_k = ram->host + (pa_k - ram->pa);
                    if (host_k != host0 - (uint64_t)k * WPAGE) break;
                    uint64_t pg_k = (pa_k - ram->pa) >> HV_TLB_PAGE_BITS;
                    int rw_k = wk_w && !ram->readonly && !__atomic_load_n(&ram->code_pages[pg_k], __ATOMIC_SEQ_CST);
                    if (rw_k != rw) break;
                    back++;
                }
                uint32_t fwd = 0;
                for (uint32_t k = 1; back + 1u + fwd < BATCH_MAX; k++) {
                    uint64_t va_k = va + (uint64_t)k * WPAGE;
                    if (va_k >= run_lim) break;
                    if (find(w, va_k) >= 0) break;
                    uint64_t pa_k;
                    int wk_w;
                    if (l3_host) {
                        uint64_t desc = __atomic_load_n(&l3_host[l3_idx0 + k], __ATOMIC_RELAXED);
                        if ((desc & 0x403ull) != 0x403ull) break; /* valid 16 KB L3 leaf with AF=1 */
                        int ap = (int)((desc >> 6) & 3u);
                        int el0_acc = (ap & 1) && !(ap_table & 1);
                        if (!el0_acc) break;
                        wk_w = !((ap & 2) || (ap_table & 2));
                        if (write && !wk_w) break;
                        pa_k = desc & oa_mask & ~(WPAGE - 1);
                    } else {
                        HvWalk wk;
                        hv_mmu_walk(cpu, va_k, acc, 0, &wk);
                        if (wk.fsc || wk.block_size < WPAGE || !wk.r) break;
                        pa_k = wk.pa & ~(WPAGE - 1);
                        wk_w = wk.w;
                    }
                    if (pa_k < ram->pa || pa_k + WPAGE - ram->pa > ram->size) break;
                    const uint8_t *host_k = ram->host + (pa_k - ram->pa);
                    if (host_k != host0 + (uint64_t)k * WPAGE) break;
                    uint64_t pg_k = (pa_k - ram->pa) >> HV_TLB_PAGE_BITS;
                    int rw_k = wk_w && !ram->readonly && !__atomic_load_n(&ram->code_pages[pg_k], __ATOMIC_SEQ_CST);
                    if (rw_k != rw) break;
                    fwd++;
                }
                uint32_t run = back + 1u + fwd;
                uint64_t run_va = va - (uint64_t)back * WPAGE;
                const uint8_t *run_host = host0 - (uint64_t)back * WPAGE;
                if (map_run_locked(m, w, run_va, run_host, run, rw) == 0) {
                    done = 1;
                    mapped_pages = run;
                    /* Bounded L3 neighbor prefault: cap extra non-contiguous vm_remap syscalls to 2 per SIGBUS
                       (within a 64 KB cluster) so iOS/macOS XNU's global vm_map lock isn't hammered by fragmented
                       remaps per fault while preserving full 512 KB coalescing for contiguous physical runs. */
                    if (l3_host && run < 4u && w->n + 16u < MAXPAGES) {
                        uint64_t cl_lo = va & ~(4ull * WPAGE - 1);
                        uint64_t cl_hi = cl_lo + 4ull * WPAGE;
                        if (cl_lo < run_lo_lim) cl_lo = run_lo_lim;
                        if (cl_hi > run_lim) cl_hi = run_lim;
                        uint64_t run_end = run_va + (uint64_t)run * WPAGE;
                        uint64_t va_k = cl_lo;
                        uint32_t extra_remaps = 0;
                        while (va_k < cl_hi && extra_remaps < 2u) {
                            if (va_k >= run_va && va_k < run_end) { va_k = run_end; continue; }
                            if (find(w, va_k) >= 0) { va_k += WPAGE; continue; }
                            uint32_t idx_k = (uint32_t)((va_k >> HV_TLB_PAGE_BITS) & 2047u);
                            uint64_t dk = __atomic_load_n(&l3_host[idx_k], __ATOMIC_RELAXED);
                            if ((dk & 0x403ull) != 0x403ull) { va_k += WPAGE; continue; }
                            int apk = (int)((dk >> 6) & 3u);
                            if (!((apk & 1) && !(ap_table & 1))) { va_k += WPAGE; continue; }
                            int wk_w = !((apk & 2) || (ap_table & 2));
                            uint64_t pa_k = dk & oa_mask & ~(WPAGE - 1);
                            if (pa_k < ram->pa || pa_k + WPAGE - ram->pa > ram->size) { va_k += WPAGE; continue; }
                            uint64_t pg_k = (pa_k - ram->pa) >> HV_TLB_PAGE_BITS;
                            int rw_k = wk_w && !ram->readonly && !__atomic_load_n(&ram->code_pages[pg_k], __ATOMIC_SEQ_CST);
                            const uint8_t *h_start = ram->host + (pa_k - ram->pa);
                            uint32_t sub_run = 1u;
                            while (va_k + (uint64_t)sub_run * WPAGE < cl_hi && w->n + sub_run + 4u < MAXPAGES) {
                                uint64_t vn = va_k + (uint64_t)sub_run * WPAGE;
                                if (vn >= run_va && vn < run_end) break;
                                if (find(w, vn) >= 0) break;
                                uint32_t inx = (uint32_t)((vn >> HV_TLB_PAGE_BITS) & 2047u);
                                uint64_t dn = __atomic_load_n(&l3_host[inx], __ATOMIC_RELAXED);
                                if ((dn & 0x403ull) != 0x403ull) break;
                                int apn = (int)((dn >> 6) & 3u);
                                if (!((apn & 1) && !(ap_table & 1))) break;
                                int wn = !((apn & 2) || (ap_table & 2));
                                uint64_t pan = dn & oa_mask & ~(WPAGE - 1);
                                if (pan < ram->pa || pan + WPAGE - ram->pa > ram->size) break;
                                if (ram->host + (pan - ram->pa) != h_start + (uint64_t)sub_run * WPAGE) break;
                                uint64_t pgn = (pan - ram->pa) >> HV_TLB_PAGE_BITS;
                                int rwn = wn && !ram->readonly && !__atomic_load_n(&ram->code_pages[pgn], __ATOMIC_SEQ_CST);
                                if (rwn != rw_k) break;
                                sub_run++;
                            }
                            if (map_run_locked(m, w, va_k, h_start, sub_run, rw_k) == 0) {
                                mapped_pages += sub_run;
                                extra_remaps++;
                            }
                            va_k += (uint64_t)sub_run * WPAGE;
                        }
                    }
                    if (va >= WIN_SHARED_LO && ((va - WIN_SHARED_LO) >> 25) < WIN_SHARED_CHUNKS) {
                        uint32_t ch = (uint32_t)((va - WIN_SHARED_LO) >> 25);
                        if (!((w->shared_mask[ch >> 6] >> (ch & 63)) & 1u)) {
                            uint64_t la = 0, ld = 0;
                            if (hv_mmu_read_user_l2_desc(cpu, cpu->ttbr0_el1, WIN_SHARED_LO, ch, &la, &ld)) {
                                if (!(w->shared_mask[0] | w->shared_mask[1] | w->shared_mask[2] | w->shared_mask[3]))
                                    w->shared_attrs = la;
                                if (la == w->shared_attrs) {
                                    w->shared_l2[ch] = ld;
                                    w->shared_mask[ch >> 6] |= 1ull << (ch & 63);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    win_unlock(w);
    if (m->stats_interval) {
        if (done) {
            m->stats.win_maps++;
            m->stats.win_pages += mapped_pages;
        } else {
            m->stats.win_misses++;
            m->stats.win_miss_why[(write ? w_ok : r_ok) ? 3 : 2]++;
        }
    }
    if (!done) {
        if (is_aot_fault) uc->uc_mcontext->__ss.__x[12] = 0;
        uc->uc_mcontext->__ss.__pc = tlb_path;
    }
    return 1;
}
