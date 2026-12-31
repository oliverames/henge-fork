/* tools/snap_extract.c — macOS-version-agnostic executable-page extractor for HENGESN1 snapshots.
   Reads any golden.snap, reconstructs sparse guest RAM via libcompression LZ4, walks the guest's
   own ARM64 16 KB stage-1 page tables (TTBR1 kernel + TTBR0 user), and emits a binary .aotpages
   bundle of executable 16 KB pages with FNV-1a 64-bit content hashes for offline AOT compilation. */

#include <compression.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define SNAP_MAGIC "HENGESN1"
#define PAGE 0x4000ull
#define CHUNK_PAGES 256u
#define CHUNK_BYTES ((uint64_t)CHUNK_PAGES * PAGE)
#define TAG(a, b, c, d) ((uint32_t)(a) | (uint32_t)(b) << 8 | (uint32_t)(c) << 16 | (uint32_t)(d) << 24)
#define OA_MASK 0x0000ffffffffffffull

typedef struct {
    char magic[8];
    uint32_t version, header_bytes;
    uint64_t fingerprint;
    char ident[1024];
    uint64_t guest_counter;
    int64_t saved_at;
    int64_t paused_wall_ns;
    uint32_t ncpus, nram;
    uint64_t ram_size;
    char disk[256];
} SnapHeader;

typedef struct {
    uint32_t tag, flags;
    uint64_t len;
} SecHdr;

typedef struct {
    uint64_t pa, size;
    uint32_t chunk_pages, nchunks;
} RamHdr;

typedef struct {
    uint32_t index, stored;
    uint32_t bytes;
    uint32_t raw;
    uint8_t bitmap[CHUNK_PAGES / 8];
} ChunkHdr;

/* Must match CpuState in host/snapshot.c. */
typedef struct {
    uint64_t x[31], sp, pc, nzcv;
    __uint128_t v[32];
    uint64_t fpcr, fpsr;
    uint64_t tpidr_el0, tpidrro_el0, tpidr_el1, elr_el1, spsr_el1, sp_el0, daif, sp_el1, pstate_extra, sctlr_el1;
    uint64_t esr_el1, far_el1, tcr_el1, par_el1;
    uint32_t el0_cnt, spsel, el, off;
    uint64_t ttbr0_el1, ttbr1_el1, mair_el1, amair_el1, vbar_el1, afsr0_el1, afsr1_el1, contextidr_el1;
    uint64_t cpacr_el1, mdscr_el1, csselr_el1, cntkctl_el1, actlr_el1;
    uint64_t cntv_ctl, cntv_cval, cntp_ctl, cntp_cval;
} CpuState;

typedef struct {
    uint64_t va;
    uint64_t pa;
    uint64_t hash64;
    uint32_t flags; /* bit 0: EL1, bit 1: SPX, bit 2: PAN */
    uint32_t pad;
} AotPageRecHdr;

static uint64_t fnv1a_64(const uint8_t *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static int read_exact(int fd, void *buf, size_t n) {
    uint8_t *p = buf;
    while (n) {
        ssize_t r = read(fd, p, n);
        if (r <= 0) return -1;
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

typedef struct {
    uint64_t pa_base;
    uint64_t size;
    uint8_t *host;
} RamMap;

static inline const uint8_t *ram_ptr(const RamMap *rm, uint64_t pa, uint64_t len) {
    if (pa < rm->pa_base || pa - rm->pa_base + len > rm->size) return NULL;
    return rm->host + (pa - rm->pa_base);
}

static int page_is_zero(const uint8_t *p) {
    const uint64_t *q = (const uint64_t *)p;
    for (size_t i = 0; i < PAGE / 8; i++)
        if (q[i]) return 0;
    return 1;
}

typedef struct {
    uint64_t va, pa;
    uint32_t flags;
} PageEntry;

typedef struct {
    PageEntry *ent;
    size_t n, cap;
} PageList;

static void pl_add(PageList *pl, uint64_t va, uint64_t pa, uint32_t flags) {
    if (pl->n == pl->cap) {
        size_t nc = pl->cap ? pl->cap * 2 : 4096;
        PageEntry *ne = realloc(pl->ent, nc * sizeof *ne);
        if (!ne) abort();
        pl->ent = ne;
        pl->cap = nc;
    }
    pl->ent[pl->n++] = (PageEntry){.va = va, .pa = pa, .flags = flags};
}

static int cmp_pe(const void *a, const void *b) {
    const PageEntry *x = a, *y = b;
    if (x->flags != y->flags) return x->flags < y->flags ? -1 : 1;
    if (x->va != y->va) return x->va < y->va ? -1 : 1;
    return 0;
}

/* Walk an ARM64 16 KB granule stage-1 table tree and collect all executable 16 KB pages.
   For EL1 (is_el1=1): collects PXN=0 && !(el0_writable) pages under TTBR1.
   For EL0 (is_el1=0): collects UXN=0 && EL0-readable pages under TTBR0. */
static void walk_level(const RamMap *rm, uint64_t table_pa, int level, int first_level,
                       int inputsize, uint64_t va_prefix, int is_el1,
                       int ap_table, int pxn_table, int uxn_table, int hpd,
                       PageList *out) {
    const int g = 14, stride = 11;
    int shift = g + stride * (3 - level);
    int idx_bits = (level == first_level) ? (inputsize - shift) : stride;
    if (idx_bits <= 0 || idx_bits > 11) return;
    uint64_t nent = 1ull << idx_bits;
    const uint64_t *tbl = (const uint64_t *)ram_ptr(rm, table_pa, nent * 8);
    if (!tbl) return;

    for (uint64_t idx = 0; idx < nent; idx++) {
        uint64_t desc = tbl[idx];
        if (!(desc & 1)) continue;
        uint64_t va = va_prefix | (idx << shift);
        if (level < 3 && (desc & 2)) {
            /* Table descriptor */
            uint64_t next_pa = desc & OA_MASK & ~(PAGE - 1);
            int nap = ap_table, npxn = pxn_table, nuxn = uxn_table;
            if (!hpd) {
                npxn |= (int)((desc >> 59) & 1);
                nuxn |= (int)((desc >> 60) & 1);
                nap |= (int)((desc >> 61) & 3);
            }
            walk_level(rm, next_pa, level + 1, first_level, inputsize, va, is_el1, nap, npxn, nuxn, hpd, out);
            continue;
        }
        if (level == 3 && !(desc & 2)) continue;
        if (level < 2) continue; /* 16 KB granule allows block only at level 2 (32 MiB) */
        if (!(desc & (1u << 10))) continue; /* AF=0 */
        int ap = (int)((desc >> 6) & 3);
        int uxn = (int)((desc >> 54) & 1) | uxn_table;
        int pxn = (int)((desc >> 53) & 1) | pxn_table;
        int el0_acc = (ap & 1) && !(ap_table & 1);
        int ro = (ap & 2) || (ap_table & 2);
        int exec = is_el1 ? (!pxn && !(el0_acc && !ro)) : (!uxn && el0_acc);
        if (!exec) continue;

        uint64_t blk_sz = 1ull << shift;
        uint64_t pa0 = desc & OA_MASK & ~(blk_sz - 1);
        for (uint64_t off = 0; off < blk_sz; off += PAGE) {
            uint64_t pva = va + off;
            uint64_t ppa = pa0 + off;
            const uint8_t *raw = ram_ptr(rm, ppa, PAGE);
            if (!raw || page_is_zero(raw)) continue;
            /* Canonicalize kernel TTBR1 high bits */
            if (is_el1) pva |= ~((1ull << inputsize) - 1);
            /* For kernel pages, record EL1|PAN (flags=9: XNU runs with SPSel=0 after vector entry). */
            pl_add(out, pva, ppa, is_el1 ? 9u : 0u);
        }
    }
}

static void walk_root(const RamMap *rm, uint64_t ttbr, uint64_t tcr, int is_el1, PageList *out) {
    uint64_t base = ttbr & OA_MASK & ~1ull;
    if (!base) return;
    int tg = is_el1 ? (int)((tcr >> 30) & 3) : (int)((tcr >> 14) & 3);
    int g = is_el1 ? (tg == 1 ? 14 : tg == 3 ? 16 : 12) : (tg == 2 ? 14 : tg == 1 ? 16 : 12);
    if (g != 14) return;
    uint32_t tsz = is_el1 ? (uint32_t)((tcr >> 16) & 63) : (uint32_t)(tcr & 63);
    if (tsz < 16) tsz = 16;
    if (tsz > 39) tsz = 39;
    int inputsize = 64 - (int)tsz;
    int hpd = is_el1 ? (int)((tcr >> 42) & 1) : (int)((tcr >> 41) & 1);
    int levels = (inputsize - 14 + 10) / 11;
    int first_level = 4 - levels;
    walk_level(rm, base, first_level, first_level, inputsize, 0, is_el1, 0, 0, 0, hpd, out);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <golden.snap> <out.aotpages> [--max-el1 N] [--max-el0 N] [--manifest <m.txt> <raw.bin>] [--el1-all-variants]\n", argv[0]);
        return 2;
    }
    const char *snap_path = argv[1];
    const char *out_path = argv[2];
    const char *manifest_path = NULL;
    const char *raw_bin_path = NULL;
    int el1_all_variants = 0;
    size_t max_el1 = 0, max_el0 = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--max-el1") && i + 1 < argc) max_el1 = (size_t)atoll(argv[++i]);
        else if (!strcmp(argv[i], "--max-el0") && i + 1 < argc) max_el0 = (size_t)atoll(argv[++i]);
        else if (!strcmp(argv[i], "--manifest") && i + 2 < argc) {
            manifest_path = argv[++i];
            raw_bin_path = argv[++i];
        } else if (!strcmp(argv[i], "--el1-all-variants")) {
            el1_all_variants = 1;
        }
    }

    int fd = open(snap_path, O_RDONLY);
    if (fd < 0) { perror("open snap"); return 1; }
    SnapHeader h;
    if (read_exact(fd, &h, sizeof h) != 0 || memcmp(h.magic, SNAP_MAGIC, 8) != 0) {
        fprintf(stderr, "not a valid HENGESN1 snapshot\n");
        return 1;
    }
    fprintf(stderr, "snap_extract: ncpus=%u nram=%u ram_size=%llu MB ident=\"%s\"\n",
            h.ncpus, h.nram, (unsigned long long)(h.ram_size >> 20), h.ident);

    CpuState cpus[16];
    uint32_t ncpus_seen = 0;
    RamMap rm = {0};
    void *dscratch = malloc(compression_decode_scratch_buffer_size(COMPRESSION_LZ4));
    uint8_t *cbuf = malloc(CHUNK_BYTES);
    uint8_t *stage = malloc(CHUNK_BYTES);

    for (;;) {
        SecHdr sh;
        if (read_exact(fd, &sh, sizeof sh) != 0) break;
        if (sh.tag == TAG('E', 'N', 'D', ' ')) break;
        if (sh.tag == TAG('C', 'P', 'U', ' ')) {
            if (sh.len == sizeof(CpuState) && ncpus_seen < 16) {
                if (read_exact(fd, &cpus[ncpus_seen++], sizeof(CpuState)) != 0) return 1;
            } else {
                lseek(fd, (off_t)sh.len, SEEK_CUR);
            }
        } else if (sh.tag == TAG('R', 'A', 'M', ' ')) {
            RamHdr rh;
            if (read_exact(fd, &rh, sizeof rh) != 0) return 1;
            uint8_t *mem = mmap(NULL, rh.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (mem == MAP_FAILED) { perror("mmap ram"); return 1; }
            uint64_t total_pages = 0;
            for (uint32_t c = 0; c < rh.nchunks; c++) {
                ChunkHdr ch;
                if (read_exact(fd, &ch, sizeof ch) != 0) return 1;
                if (ch.bytes > CHUNK_BYTES) { fprintf(stderr, "corrupt chunk %u\n", c); return 1; }
                if (ch.bytes) {
                    if (read_exact(fd, cbuf, ch.bytes) != 0) return 1;
                    size_t raw = (size_t)ch.stored * PAGE;
                    if (ch.raw) {
                        memcpy(stage, cbuf, raw);
                    } else {
                        size_t got = compression_decode_buffer(stage, raw, cbuf, ch.bytes, dscratch, COMPRESSION_LZ4);
                        if (got != raw) { fprintf(stderr, "lz4 decode mismatch chunk %u\n", c); return 1; }
                    }
                    uint64_t from = (uint64_t)ch.index * CHUNK_BYTES;
                    uint32_t sp = 0;
                    for (uint32_t p = 0; p < CHUNK_PAGES; p++) {
                        if ((ch.bitmap[p / 8] >> (p % 8)) & 1) {
                            memcpy(mem + from + (uint64_t)p * PAGE, stage + (uint64_t)sp * PAGE, PAGE);
                            sp++;
                        }
                    }
                    total_pages += sp;
                }
            }
            if (!rm.host || rh.size > rm.size) {
                rm.pa_base = rh.pa;
                rm.size = rh.size;
                rm.host = mem;
            }
            fprintf(stderr, "snap_extract: loaded RAM pa=%#llx size=%llu MB (%llu non-zero pages)\n",
                    (unsigned long long)rh.pa, (unsigned long long)(rh.size >> 20), (unsigned long long)total_pages);
        } else {
            lseek(fd, (off_t)sh.len, SEEK_CUR);
        }
    }
    close(fd);

    PageList pl = {0};
    if (ncpus_seen > 0) {
        fprintf(stderr, "snap_extract: CPU0 ttbr1=%#llx ttbr0=%#llx tcr=%#llx sctlr=%#llx\n",
                (unsigned long long)cpus[0].ttbr1_el1, (unsigned long long)cpus[0].ttbr0_el1,
                (unsigned long long)cpus[0].tcr_el1, (unsigned long long)cpus[0].sctlr_el1);
        walk_root(&rm, cpus[0].ttbr1_el1, cpus[0].tcr_el1, 1, &pl);
        for (uint32_t i = 0; i < ncpus_seen; i++) {
            if (cpus[i].ttbr0_el1)
                walk_root(&rm, cpus[i].ttbr0_el1, cpus[i].tcr_el1, 0, &pl);
        }
    }

    qsort(pl.ent, pl.n, sizeof *pl.ent, cmp_pe);
    /* Deduplicate by (flags, va) */
    size_t uniq = 0;
    for (size_t i = 0; i < pl.n; i++) {
        if (uniq && pl.ent[i].va == pl.ent[uniq - 1].va && pl.ent[i].flags == pl.ent[uniq - 1].flags)
            continue;
        pl.ent[uniq++] = pl.ent[i];
    }
    size_t nel1 = 0, nel0 = 0, nel0_sc = 0;
    for (size_t i = 0; i < uniq; i++) {
        if (pl.ent[i].flags & 1) nel1++;
        else {
            nel0++;
            if (pl.ent[i].va >= 0x180000000ull && pl.ent[i].va < 0x380000000ull) nel0_sc++;
        }
    }
    fprintf(stderr, "snap_extract: discovered %zu unique executable 16 KB pages: EL1=%zu (%.1f MB), EL0=%zu (%.1f MB, shared-cache=%zu)\n",
            uniq, nel1, nel1 * 16.0 / 1024.0, nel0, nel0 * 16.0 / 1024.0, nel0_sc);

    /* Apply optional caps and write bundle */
    size_t kept_el1 = 0, kept_el0 = 0, out_n = 0;
    for (size_t i = 0; i < uniq; i++) {
        if (pl.ent[i].flags & 1) {
            if (max_el1 && kept_el1 >= max_el1) continue;
            kept_el1++;
        } else {
            if (max_el0 && kept_el0 >= max_el0) continue;
            kept_el0++;
        }
        out_n++;
    }

    FILE *of = fopen(out_path, "wb");
    if (!of) { perror("fopen out"); return 1; }
    FILE *mf = NULL, *rf = NULL;
    if (manifest_path && raw_bin_path) {
        mf = fopen(manifest_path, "w");
        rf = fopen(raw_bin_path, "wb");
        if (!mf || !rf) { perror("fopen manifest/raw"); return 1; }
    }
    uint32_t hdr[4] = {TAG('H', 'V', 'A', 'P'), 1u, (uint32_t)out_n, 0u};
    fwrite(hdr, sizeof hdr, 1, of);
    kept_el1 = kept_el0 = 0;
    uint64_t raw_off = 0;
    for (size_t i = 0; i < uniq; i++) {
        if (pl.ent[i].flags & 1) {
            if (max_el1 && kept_el1 >= max_el1) continue;
            kept_el1++;
        } else {
            if (max_el0 && kept_el0 >= max_el0) continue;
            kept_el0++;
        }
        const uint8_t *raw = ram_ptr(&rm, pl.ent[i].pa, PAGE);
        AotPageRecHdr rec = {
            .va = pl.ent[i].va,
            .pa = pl.ent[i].pa,
            .hash64 = fnv1a_64(raw, PAGE),
            .flags = pl.ent[i].flags,
            .pad = 0,
        };
        fwrite(&rec, sizeof rec, 1, of);
        fwrite(raw, PAGE, 1, of);
        if (mf && rf) {
            fwrite(raw, PAGE, 1, rf);
            if (pl.ent[i].flags & 1) {
                fprintf(mf, "0x%llx el1+pan %s 0x%llx 0x4000\n",
                        (unsigned long long)pl.ent[i].va, raw_bin_path, (unsigned long long)raw_off);
                if (el1_all_variants) {
                    fprintf(mf, "0x%llx el1+spx+pan %s 0x%llx 0x4000\n",
                            (unsigned long long)pl.ent[i].va, raw_bin_path, (unsigned long long)raw_off);
                    fprintf(mf, "0x%llx el1 %s 0x%llx 0x4000\n",
                            (unsigned long long)pl.ent[i].va, raw_bin_path, (unsigned long long)raw_off);
                    fprintf(mf, "0x%llx el1+spx %s 0x%llx 0x4000\n",
                            (unsigned long long)pl.ent[i].va, raw_bin_path, (unsigned long long)raw_off);
                }
            } else {
                fprintf(mf, "0x%llx el0 %s 0x%llx 0x4000\n",
                        (unsigned long long)pl.ent[i].va, raw_bin_path, (unsigned long long)raw_off);
            }
            raw_off += PAGE;
        }
    }
    fclose(of);
    if (mf) fclose(mf);
    if (rf) fclose(rf);
    fprintf(stderr, "snap_extract: wrote %zu pages (EL1=%zu, EL0=%zu) to %s\n", out_n, kept_el1, kept_el0, out_path);
    free(pl.ent);
    free(dscratch);
    free(cbuf);
    free(stage);
    if (rm.host) munmap(rm.host, rm.size);
    return 0;
}
