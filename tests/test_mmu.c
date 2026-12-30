// Stage 1 walker: granules, block sizes, TTBR0/TTBR1, TBI, permissions and
// fault codes, checked directly against hv_mmu_walk.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dispatch.h"
#include "machine.h"
#include "mmu.h"
#include "sysreg.h"
#include "translate.h"
#include "window.h"

#define PT_PA 0x80000000ull
#define PT_SIZE (1u << 21)

static uint8_t *pt;
static uint64_t pt_next;
static int failures, checks;

static uint64_t *host(uint64_t pa) {
    return (uint64_t *)(pt + (pa - PT_PA));
}

static uint64_t alloc_table(void) {
    uint64_t pa = PT_PA + pt_next;
    pt_next += 65536; /* big enough and aligned for any granule */
    memset(host(pa), 0, 65536);
    return pa;
}

/* Install a leaf for va at `leaf_level`, creating tables from the start level. */
static uint64_t *map(uint64_t root, int g, int inputsize, uint64_t va, int leaf_level, uint64_t desc,
                     uint64_t table_bits) {
    int stride = g - 3;
    int levels = (inputsize - g + stride - 1) / stride;
    uint64_t table = root;
    for (int level = 4 - levels;; level++) {
        int shift = g + stride * (3 - level);
        int idx_bits = level == 4 - levels ? inputsize - shift : stride;
        uint64_t *e = &host(table)[(va >> shift) & ((1ull << idx_bits) - 1)];
        if (level == leaf_level) {
            *e = desc;
            return e;
        }
        if (!(*e & 1)) *e = alloc_table() | 3 | table_bits;
        table = *e & 0x0000fffffffff000ull & ~((1ull << g) - 1);
    }
}

#define AF (1ull << 10)
#define PAGE 3ull
#define BLOCK 1ull
#define AP(x) ((uint64_t)(x) << 6)
#define PXN (1ull << 53)
#define UXN (1ull << 54)

static void expect(const char *what, HvCpu *cpu, uint64_t va, HvAccess acc, int el, uint64_t want_pa, uint32_t want_fsc) {
    HvWalk w;
    hv_mmu_walk(cpu, va, acc, el, &w);
    checks++;
    if (w.fsc != want_fsc || (!want_fsc && w.pa != want_pa)) {
        printf("  FAIL %s: va %llx -> pa %llx fsc %02x, expected pa %llx fsc %02x\n", what, (unsigned long long)va,
               (unsigned long long)w.pa, w.fsc, (unsigned long long)want_pa, want_fsc);
        failures++;
    }
}

static HvMachine *win2_sig_m;
static void win2_sig_handler(int sig, siginfo_t *info, void *ctx) {
    if (hv_window_signal(win2_sig_m, info, ctx)) return;
    signal(sig, SIG_DFL);
    raise(sig);
}

int main(void) {
    static HvMachine m;
    static HvCpu cpu;
    hv_machine_init(&m, 1 << 20);
    pt = aligned_alloc(65536, PT_SIZE);
    hv_machine_add_ram(&m, PT_PA, PT_SIZE, pt, 0);
    hv_cpu_reset(&cpu, &m);

    expect("mmu off", &cpu, 0x12345678, HV_ACC_WRITE, 1, 0x12345678, 0);

    /* 16 KB granule, 48-bit TTBR0 (four levels), 39-bit TTBR1 (three levels). */
    uint64_t r0 = alloc_table(), r1 = alloc_table();
    cpu.ttbr0_el1 = r0 | 0x1234ull << 48; /* an ASID must not leak into the table address */
    cpu.ttbr1_el1 = r1;
    cpu.mair_el1 = 0x00ff;
    cpu.tcr_el1 = 16 | 2u << 14 | 25u << 16 | 1u << 30 | 5ull << 32 | 1ull << 37; /* T0SZ 16, TG0 16K, T1SZ 25, TG1 16K, TBI0 */
    cpu.sctlr_el1 |= 1;

    map(r0, 14, 48, 0x100004000, 3, 0x40008000 | PAGE | AF | AP(0), 0);
    expect("16K page", &cpu, 0x100004abc, HV_ACC_READ, 1, 0x40008abc, 0);
    expect("16K page, next page unmapped", &cpu, 0x100008000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(3));
    expect("16K, no level 1 table", &cpu, 0x7f0000000000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(1));
    expect("16K, VA above T0SZ", &cpu, 0x0001000000000000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    expect("TBI0 ignores the top byte", &cpu, 0x5a00000100004010, HV_ACC_READ, 1, 0x40008010, 0);
    cpu.tcr_el1 &= ~(1ull << 37);
    expect("without TBI0 a tag faults", &cpu, 0x5a00000100004010, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    cpu.tcr_el1 |= 1ull << 37;

    map(r0, 14, 48, 0x200000000, 2, 0x82000000 | BLOCK | AF, 0);
    expect("16K: 32 MB block", &cpu, 0x201234560, HV_ACC_WRITE, 1, 0x83234560, 0);
    map(r0, 14, 48, 0x300000000, 3, 0x40010000 | PAGE, 0);
    expect("access flag clear", &cpu, 0x300000000, HV_ACC_READ, 1, 0, HV_FSC_ACCESS(3));

    /* Permissions. */
    map(r0, 14, 48, 0x100010000, 3, 0x40010000 | PAGE | AF | AP(2), 0); /* EL1 RO */
    expect("EL1 RO: read", &cpu, 0x100010000, HV_ACC_READ, 1, 0x40010000, 0);
    expect("EL1 RO: write", &cpu, 0x100010000, HV_ACC_WRITE, 1, 0, HV_FSC_PERMISSION(3));
    expect("EL1 only: EL0 read", &cpu, 0x100004000, HV_ACC_READ, 0, 0, HV_FSC_PERMISSION(3));
    map(r0, 14, 48, 0x100014000, 3, 0x40014000 | PAGE | AF | AP(1), 0); /* EL0 and EL1 RW */
    expect("EL0 RW: EL0 write", &cpu, 0x100014000, HV_ACC_WRITE, 0, 0x40014000, 0);
    expect("EL0 RW: EL1 cannot execute", &cpu, 0x100014000, HV_ACC_EXEC, 1, 0, HV_FSC_PERMISSION(3));
    expect("EL0 RW: EL0 executes", &cpu, 0x100014000, HV_ACC_EXEC, 0, 0x40014000, 0);
    cpu.pstate_extra |= HV_PSTATE_PAN;
    expect("PAN: EL1 read of an EL0 page", &cpu, 0x100014000, HV_ACC_READ, 1, 0, HV_FSC_PERMISSION(3));
    expect("PAN: EL1 page unaffected", &cpu, 0x100004000, HV_ACC_READ, 1, 0x40008000, 0);
    expect("PAN: LDTR uses EL0 rights", &cpu, 0x100014000, HV_ACC_READ, 0, 0x40014000, 0);
    cpu.pstate_extra &= ~(uint64_t)HV_PSTATE_PAN;
    map(r0, 14, 48, 0x100018000, 3, 0x40018000 | PAGE | AF | AP(3) | UXN, 0); /* RO both, EL0 XN */
    expect("UXN: EL0 exec", &cpu, 0x100018000, HV_ACC_EXEC, 0, 0, HV_FSC_PERMISSION(3));
    expect("UXN: EL1 exec", &cpu, 0x100018000, HV_ACC_EXEC, 1, 0x40018000, 0);
    map(r0, 14, 48, 0x10001c000, 3, 0x4001c000 | PAGE | AF | PXN, 0);
    expect("PXN: EL1 exec", &cpu, 0x10001c000, HV_ACC_EXEC, 1, 0, HV_FSC_PERMISSION(3));
    cpu.sctlr_el1 |= 1u << 19;
    expect("WXN: writable is not executable", &cpu, 0x100004000, HV_ACC_EXEC, 1, 0, HV_FSC_PERMISSION(3));
    cpu.sctlr_el1 &= ~(1ull << 19);
    expect("no WXN: executable", &cpu, 0x100004000, HV_ACC_EXEC, 1, 0x40008000, 0);

    /* APTable on a new level 1 table: bit 61 = no EL0, bit 62 = no writes. */
    map(r0, 14, 48, 0x500000000000, 3, 0x40020000 | PAGE | AF | AP(1), 1ull << 61);
    expect("APTable no-EL0", &cpu, 0x500000000000, HV_ACC_READ, 0, 0, HV_FSC_PERMISSION(3));
    map(r0, 14, 48, 0x600000000000, 3, 0x40024000 | PAGE | AF | AP(0), 1ull << 62);
    expect("APTable read-only", &cpu, 0x600000000000, HV_ACC_WRITE, 1, 0, HV_FSC_PERMISSION(3));
    expect("APTable read-only: read", &cpu, 0x600000000000, HV_ACC_READ, 1, 0x40024000, 0);

    /* TTBR1, 39-bit: starts at level 1. */
    map(r1, 14, 39, 0xffffffc012340000, 3, 0x40028000 | PAGE | AF, 0);
    expect("TTBR1 page", &cpu, 0xffffffc012343210, HV_ACC_READ, 1, 0x4002b210, 0);
    expect("TTBR1: hole between ranges", &cpu, 0xffff000012340000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    cpu.tcr_el1 |= 1u << 23;
    expect("EPD1 disables TTBR1 walks", &cpu, 0xffffffc012343210, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    cpu.tcr_el1 &= ~(1ull << 23);

    /* The TLB only takes 16 KB or larger mappings. */
    uint64_t pa;
    hv_tlb_flush(&cpu);
    hv_mmu_access(&cpu, 0x100004000, HV_ACC_READ, 1, &pa);
    checks++;
    /* 0x40008000 is not RAM here, so nothing may be filled */
    if ((*hv_tlb_ent(&cpu, (0x100004000 >> 14) & (HV_TLB_SIZE - 1), 1)).tag != HV_TLB_INVALID) {
        printf("  FAIL TLB filled for non-RAM\n");
        failures++;
    }

    /* 4 KB granule, 39-bit TTBR0 (levels 1-3): pages, 2 MB and 1 GB blocks. */
    pt_next = 2 * 65536;
    uint64_t r4 = alloc_table();
    cpu.ttbr0_el1 = r4;
    cpu.tcr_el1 = 25 | 0u << 14 | 1u << 23 | 5ull << 32;
    map(r4, 12, 39, 0x12345000, 3, 0x40001000 | PAGE | AF, 0);
    expect("4K page", &cpu, 0x12345678, HV_ACC_READ, 1, 0x40001678, 0);
    map(r4, 12, 39, 0x40200000, 2, 0x80400000 | BLOCK | AF, 0);
    expect("4K: 2 MB block", &cpu, 0x40212345, HV_ACC_READ, 1, 0x80412345, 0);
    map(r4, 12, 39, 0x4000000000 - 0x40000000, 1, 0xc0000000 | BLOCK | AF, 0);
    expect("4K: 1 GB block", &cpu, 0x3fc0123456, HV_ACC_READ, 1, 0xc0123456, 0);
    hv_tlb_flush(&cpu);
    hv_mmu_access(&cpu, 0x12345678, HV_ACC_READ, 1, &pa);
    checks++;
    if ((*hv_tlb_ent(&cpu, (0x12345678 >> 14) & (HV_TLB_SIZE - 1), 1)).tag != HV_TLB_INVALID) {
        printf("  FAIL a 4K mapping went into the 16K TLB\n");
        failures++;
    }

    /* 64 KB granule, 42-bit TTBR0 (levels 2-3): pages and 512 MB blocks. */
    uint64_t r6 = alloc_table();
    cpu.ttbr0_el1 = r6;
    cpu.tcr_el1 = 22 | 1u << 14 | 1u << 23 | 5ull << 32;
    map(r6, 16, 42, 0x123450000, 3, 0x40050000 | PAGE | AF, 0);
    expect("64K page", &cpu, 0x12345abcd, HV_ACC_READ, 1, 0x4005abcd, 0);
    map(r6, 16, 42, 0x200000000, 2, 0x60000000 | BLOCK | AF, 0);
    expect("64K: 512 MB block", &cpu, 0x21234abcd, HV_ACC_READ, 1, 0x7234abcd, 0);
    map(r6, 16, 42, 0x300000000, 3, 0x40060000 | BLOCK | AF, 0);
    expect("block descriptor at level 3 is invalid", &cpu, 0x300000000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(3));

    /* TLBI RVAE1IS: 6 pages of 16 KB from the base drop, the ones after stay; also for a kernel range. */
    {
        static const uint64_t bases[2] = {0x100000000ull, 0xfffffe0012340000ull};
        for (int b = 0; b < 2; b++) {
            hv_tlb_flush(&cpu);
            int table = (bases[b] >> 55) & 1 ? 1 : 0;
            for (int k = 0; k < 8; k++) {
                uint64_t va = bases[b] + ((uint64_t)k << 14);
                HvTlbEntry *t = &(*hv_tlb_ent(&cpu, (va >> 14) & (HV_TLB_SIZE - 1), table));
                t->tag = va - HV_TLB_ADJ;
                t->addend = 0;
            }
            cpu.el = 1;
            cpu.x[1] = 5ull << 48 | 2ull << 46 | 0ull << 44 | 2ull << 39 | ((bases[b] >> 14) & 0x1fffffffffull);
            hv_sysreg_sys(&cpu, 0xd5088221u, 0); /* tlbi rvae1is, x1 */
            for (int k = 0; k < 8; k++) {
                uint64_t va = bases[b] + ((uint64_t)k << 14);
                int dropped = (*hv_tlb_ent(&cpu, (va >> 14) & (HV_TLB_SIZE - 1), table)).tag == HV_TLB_INVALID;
                checks++;
                if (dropped != (k < 6)) {
                    printf("  FAIL range TLBI, base %llx page %d: %s\n", (unsigned long long)bases[b], k,
                           dropped ? "dropped" : "kept");
                    failures++;
                }
            }
        }
    }

    /* A big kernel-range TLBI drops the kernel pages in the range and keeps the rest, the processes' entries included
       (it used to flush everything). 512 pages goes page by page, 6144 pages by a scan. */
    {
        static const struct { uint32_t scale, num, pages; } ranges[2] = {{1, 7, 512}, {2, 2, 6144}};
        const uint64_t base = 0xfffffe0040000000ull;
        /* Pages inside the range and pages past it go in separate passes: with a smaller TLB (HV_TLB_BITS) some of them
           share a slot, and a page past the range written last would stand in for a dropped one. */
        for (int rp = 0; rp < 4; rp++) {
            const int r = rp / 2, inside = !(rp & 1);
            hv_tlb_flush(&cpu);
            const int32_t ks[6] = {0, 1, (int32_t)ranges[r].pages / 2, (int32_t)ranges[r].pages - 1, (int32_t)ranges[r].pages, (int32_t)ranges[r].pages + 300};
            for (int k = 0; k < 6; k++) {
                if ((ks[k] < (int32_t)ranges[r].pages) != inside) continue;
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                HvTlbEntry *t = hv_tlb_ent(&cpu, (va >> 14) & (HV_TLB_SIZE - 1), 1);
                t->tag = va - HV_TLB_ADJ;
                t->addend = 0;
            }
            uint64_t uva = 0x100000000ull + ((uint64_t)7000 << 14); /* a process's page, in a slot outside the range's */
            HvTlbEntry *u = hv_tlb_ent(&cpu, (uva >> 14) & (HV_TLB_SIZE - 1), 0);
            u->tag = uva - HV_TLB_ADJ;
            u->addend = 0;
            cpu.el = 1;
            cpu.x[1] = 0ull << 48 | 2ull << 46 | (uint64_t)ranges[r].scale << 44 | (uint64_t)ranges[r].num << 39 | ((base >> 14) & 0x1fffffffffull);
            hv_sysreg_sys(&cpu, 0xd5088221u, 0); /* tlbi rvae1is, x1 */
            for (int k = 0; k < 6; k++) {
                if ((ks[k] < (int32_t)ranges[r].pages) != inside) continue;
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                int dropped = hv_tlb_ent(&cpu, (va >> 14) & (HV_TLB_SIZE - 1), 1)->tag == HV_TLB_INVALID;
                checks++;
                if (dropped != inside) {
                    printf("  FAIL big kernel range %u pages, page %d: %s\n", ranges[r].pages, ks[k], dropped ? "dropped" : "kept");
                    failures++;
                }
            }
            checks++;
            if (hv_tlb_ent(&cpu, (uva >> 14) & (HV_TLB_SIZE - 1), 0)->tag == HV_TLB_INVALID) {
                printf("  FAIL big kernel range %u pages dropped a process's entry\n", ranges[r].pages);
                failures++;
            }
        }
    }

    /* A TLBI by VA and ASID forgets the indirect-branch cache entries of that page
       for that address space, and nothing else. Entries are filled the way the dispatcher does it. */
    {
        hv_cpu_reset(&cpu, &m);
        cpu.tcr_el1 = 0;
        cpu.ttbr0_el1 = 7ull << 48;
        hv_ijc_switch(&cpu);
        uint64_t salt = cpu.ijc_salt[0];
        static const uint64_t vas[3] = {0x100004010ull, 0x100007ffcull, 0x100008010ull}; /* page P twice, then page Q */
        uint64_t *ents[3];
        static HvBlock fake[3];
        for (int i = 0; i < 3; i++) {
            fake[i] = (HvBlock){.va = vas[i], .flags = 0, .code = (uint32_t *)(uintptr_t)0x1234};
            hv_ijc_fill(&cpu, &fake[i]);
            ents[i] = m.percpu[0].ijc + (size_t)hv_ijc_index(vas[i] ^ salt) * 2;
        }
        hv_tlb_flush_va_asid(&cpu, 0x100004000ull, 7);
        int want[3] = {0, 0, 1};
        for (int i = 0; i < 3; i++) {
            checks++;
            if ((ents[i][0] != 0) != want[i]) {
                printf("  FAIL branch cache after TLBI of page P: entry %d %s\n", i, ents[i][0] ? "kept" : "dropped");
                failures++;
            }
        }
        /* Another address space's TLBI of page Q leaves this one's entry alone. */
        hv_tlb_flush_va_asid(&cpu, 0x100008000ull, 9);
        checks++;
        if (!ents[2][0]) {
            printf("  FAIL another ASID's TLBI dropped our entry\n");
            failures++;
        }
        hv_tlb_flush_va_asid(&cpu, 0x100008000ull, -1); /* all address spaces */
        checks++;
        uint64_t now = vas[2] ^ cpu.ijc_salt[0]; /* what a lookup would compare against now */
        if (m.percpu[0].ijc[(size_t)hv_ijc_index(now) * 2] == now) {
            printf("  FAIL an all-ASID TLBI kept the entry\n");
            failures++;
        }
    }

    /* A big range TLBI (128 MB) of one address space: only the cached targets in it go, found through the 32 MB chunks
       that hold any; the address space keeps its id (and so its other targets). */
    {
        hv_cpu_reset(&cpu, &m);
        cpu.tcr_el1 = 0;
        cpu.ttbr0_el1 = 7ull << 48;
        hv_ijc_switch(&cpu);
        uint64_t salt = cpu.ijc_salt[0];
        uint16_t cid = cpu.asid_cid[7];
        static const uint64_t vas[2] = {0x203004010ull, 0x210000020ull}; /* in the range (its 3rd chunk), past it */
        uint64_t *ents[2];
        static HvBlock fake[2];
        for (int i = 0; i < 2; i++) {
            fake[i] = (HvBlock){.va = vas[i], .flags = 0, .code = (uint32_t *)(uintptr_t)0x1234};
            hv_ijc_fill(&cpu, &fake[i]);
            ents[i] = m.percpu[0].ijc + (size_t)hv_ijc_index(vas[i] ^ salt) * 2;
        }
        hv_ijc_drop_range(&cpu, 0x200000000ull, 128ull << 20, 7);
        checks += 3;
        if (ents[0][0] == (vas[0] ^ salt)) printf("  FAIL big range kept a target in it\n"), failures++;
        if (ents[1][0] != (vas[1] ^ salt)) printf("  FAIL big range dropped a target past it\n"), failures++;
        if (cpu.asid_cid[7] != cid) printf("  FAIL big range dropped the whole address space\n"), failures++;
    }

    /* A code change drops the cached branch targets into its page (HV_IJC_PAGES): noted under one VA page when they
       were cached, just that page's; noted under none, none (only the return predictions); under several, all. */
    {
        hv_cpu_reset(&cpu, &m);
        cpu.tcr_el1 = 0;
        cpu.ttbr0_el1 = 7ull << 48;
        hv_ijc_switch(&cpu);
        HvCpu *self = hv_self;
        hv_self = &cpu;
        int knob = hv_knob[HV_K_IJCPAGES];
        hv_knob[HV_K_IJCPAGES] = 1;
        HvRam *r = &m.ram[0];
        const uint64_t P = 0x100004000ull, Q = 0x100008000ull;
        static HvBlock fb[2];
        struct { uint64_t note; int p_kept, q_kept; const char *what; } cases[] = {
            {P | 2, 0, 1, "noted at P"}, {0, 1, 1, "noted nowhere"}, {~0ull, 0, 0, "noted at several"}};
        for (int c = 0; c < 3; c++) {
            uint64_t salt = cpu.ijc_salt[0];
            uint64_t *ents[2];
            for (int i = 0; i < 2; i++) {
                fb[i] = (HvBlock){.va = (i ? Q + 0x20 : P + 0x10), .flags = 0, .code = (uint32_t *)(uintptr_t)0x1234};
                hv_ijc_fill(&cpu, &fb[i]);
                ents[i] = m.percpu[0].ijc + (size_t)hv_ijc_index(fb[i].va ^ salt) * 2;
            }
            r->code_pages[10] = 1;
            r->ijc_va[10] = cases[c].note;
            hv_invalidate_code(&m, r->pa + (10ull << 14));
            for (int i = 0; i < 2; i++) {
                int kept = ents[i][0] == (fb[i].va ^ salt) && cpu.ijc_salt[0] == salt;
                checks++;
                if (kept != (i ? cases[c].q_kept : cases[c].p_kept)) {
                    printf("  FAIL code change %s: the target in %s %s\n", cases[c].what, i ? "Q" : "P", kept ? "kept" : "dropped");
                    failures++;
                }
            }
            checks++;
            if (r->ijc_va[10] != 0) printf("  FAIL code change left the page's note\n"), failures++;
        }
        hv_knob[HV_K_IJCPAGES] = knob;
        hv_self = self;
    }

    /* A code change unchains the exits from other pages chained into its page, and only those: each page's are
       tracked per source segment (HvRam.xhead[sseg] -> HvMachine.seg_xnodes[sseg]), as chain() in dispatch.c makes it. */
    {
        HvRam *r = &m.ram[0];
        uint32_t base = m.nslots + 16, pages[4] = {10, 11, 10, 10}, n0 = m.nxchained;
        for (uint32_t i = 0; i < 4; i++) {
            uint32_t idx = base + i, pg = pages[i];
            m.slots[idx] = 0x1000 + i;
            m.slot_site[idx] = 0;
            m.slot_xpa[idx] = hv_xpa_enc(&m, r, pg, r->pa + ((uint64_t)pg << 14));
            hv_slot_xlist_insert(&m, i & 1u, r, pg, idx);
        }
        r->code_pages[10] = 1;
        hv_invalidate_code(&m, r->pa + (10ull << 14) + 0x40);
        for (uint32_t i = 0; i < 4; i++) {
            int gone = m.slots[base + i] == 0 && m.slot_xpa[base + i] == 0;
            checks++;
            if (gone != (pages[i] == 10)) printf("  FAIL code change %s an exit chained into page %u\n", gone ? "unchained" : "kept", pages[i]), failures++;
        }
        checks += 3;
        if ((r->xhead[0] && r->xhead[0][10]) || (r->xhead[1] && r->xhead[1][10])) printf("  FAIL the changed page's list is not empty\n"), failures++;
        if (!r->xhead[1] || !r->xhead[1][11]) printf("  FAIL the other page's list changed\n"), failures++;
        if (m.nxchained != n0 + 1) printf("  FAIL chained count %u, want %u\n", m.nxchained, n0 + 1), failures++;
        r->code_pages[11] = 1;
        hv_invalidate_code(&m, r->pa + (11ull << 14));
        checks++;
        if (m.slots[base + 1] || (r->xhead[1] && r->xhead[1][11]) || m.nxchained != n0) printf("  FAIL the second page's exit stayed chained\n"), failures++;
    }

    /* Another CPU's big range TLBI (64 user pages of ASID 5: over the 32 done from here by default). With HV_RANGE_DROP it is done from here in one pass:
       the second CPU's TLB slots and stashed entries in the range go, the rest stay, nothing is queued for it.
       Without, it is queued for that CPU to do (as before) and only happens when it does. */
    {
        static HvCpu cpu2;
        hv_cpu_reset_index(&cpu2, &m, 1);
        cpu2.sctlr_el1 = cpu.sctlr_el1, cpu2.tcr_el1 = cpu.tcr_el1, cpu2.mair_el1 = cpu.mair_el1;
        cpu2.ttbr0_el1 = 5ull << 48 | (cpu.ttbr0_el1 & 0x0000fffffffffffeull); /* running ASID 5: its live entries are that one's */
        HvPerCpu *p2 = cpu2.pc_state;
        const uint64_t base = 0x100000000ull;
        const int32_t ks[6] = {0, 1, 32, 63, 64, 100};
        for (int knob = 1; knob >= 0; knob--) {
            hv_knob[HV_K_RANGEDROP] = knob ? 1024 : 0;
            hv_tlb_flush(&cpu2);
            for (int k = 0; k < 6; k++) {
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                HvTlbEntry *t = hv_tlb_ent(&cpu2, (va >> 14) & (HV_TLB_SIZE - 1), 0);
                t->tag = va - HV_TLB_ADJ;
                t->addend = 0;
            }
            /* a stashed (switched-out) address space of ASID 5: one page inside the range, one past it */
            HvTlbStash *st = &p2->stash[0];
            st->ttbr0 = 5ull << 48 | 0x4000;
            st->n = 2;
            st->ent[0] = (HvTlbEntry){.tag = base + (40ull << 14) - HV_TLB_ADJ, .addend = 0};
            st->ent[1] = (HvTlbEntry){.tag = base + (200ull << 14) - HV_TLB_ADJ, .addend = 0};
            p2->nreq = 0, p2->req_flags = 0;
            cpu.el = 1;
            cpu.x[1] = 5ull << 48 | 2ull << 46 | 0ull << 44 | 31ull << 39 | ((base >> 14) & 0x1fffffffffull); /* (31+1) << 1 = 64 pages */
            hv_sysreg_sys(&cpu, 0xd5088221u, 0); /* tlbi rvae1is, x1 */
            int queued = p2->nreq != 0 || p2->req_flags != 0;
            checks++;
            if (queued == knob) {
                printf("  FAIL remote range, HV_RANGE_DROP %d: %s\n", knob ? 1024 : 0, queued ? "queued for the other CPU" : "not queued");
                failures++;
            }
            if (!knob) hv_cpu_process_requests(&cpu2); /* what it does when it next runs */
            for (int k = 0; k < 6; k++) {
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                int dropped = hv_tlb_ent(&cpu2, (va >> 14) & (HV_TLB_SIZE - 1), 0)->tag == HV_TLB_INVALID;
                checks++;
                if (dropped != (ks[k] < 64)) {
                    printf("  FAIL remote range (knob %d), page %d: %s\n", knob, ks[k], dropped ? "dropped" : "kept");
                    failures++;
                }
            }
            if (knob) { /* the stash is the dropping CPU's job only on this path; the target's own TLBI handles it otherwise */
                checks += 2;
                if (st->ent[0].tag != HV_TLB_INVALID) printf("  FAIL remote range kept a stashed page in the range\n"), failures++;
                if (st->ent[1].tag == HV_TLB_INVALID) printf("  FAIL remote range dropped a stashed page past the range\n"), failures++;
            }
            st->ttbr0 = 0, st->n = 0;
        }
        hv_knob[HV_K_RANGEDROP] = 0;
        /* A target in the middle of a page walk (of a page in the range): raced, so it is queued instead. */
        hv_tlb_flush(&cpu2);
        p2->walk_page[(p2->walk_seq >> 1) & 7] = base + (3ull << 14);
        __atomic_store_n(&p2->walk_seq, p2->walk_seq | 1, __ATOMIC_SEQ_CST);
        checks++;
        if (hv_tlbi_drop_remote_range(&cpu2, base, 64, 5) != 0) printf("  FAIL remote range ignored a page walk in progress\n"), failures++;
        __atomic_store_n(&p2->walk_seq, p2->walk_seq + 1, __ATOMIC_SEQ_CST);
    }

    /* HV_WALK_LOG: a drop races only a walk of one of its pages, or a process switch's (any page); a walk of another
       page is let through. Walks under way, set up as walk_begin does (the page logged, then walk_seq odd). */
    {
        static HvCpu cpu3;
        hv_cpu_reset_index(&cpu3, &m, 1);
        HvPerCpu *p3 = cpu3.pc_state;
        const uint64_t P = 0x100004000ull, Q = 0x100008000ull;
        struct { const char *what; uint64_t walked; int knob, range, want; } cases[] = {
            {"a walk of another page", Q, 1, 0, 1},       {"a walk of the page", P + 0x10, 1, 0, 0},
            {"a process switch", ~0ull, 1, 0, 0},         {"a walk of another page, knob off", Q, 0, 0, 0},
            {"a range with the walked page in it", Q, 1, 1, 0}, {"a range without it", Q + (8ull << 14), 1, 1, 1},
            {"a tagged walk of another page", 0x5a00000000000000ull | Q, 1, 0, 1},
            {"a tagged walk of the page", 0x5a00000000000000ull | P, 1, 0, 0},
        };
        for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
            hv_knob[HV_K_WALKLOG] = cases[c].knob;
            uint32_t seq = __atomic_load_n(&p3->walk_seq, __ATOMIC_SEQ_CST) & ~1u;
            uint64_t pg = cases[c].walked == ~0ull ? ~0ull : cases[c].walked & 0x00ffffffffffc000ull;
            p3->walk_page[(seq >> 1) & 7] = pg;
            __atomic_store_n(&p3->walk_seq, seq + 1, __ATOMIC_SEQ_CST);
            int r = cases[c].range ? hv_tlbi_drop_remote_range(&cpu3, P, 2, 5) : hv_tlbi_drop_remote_va(&cpu3, P, 5);
            __atomic_store_n(&p3->walk_seq, seq + 2, __ATOMIC_SEQ_CST);
            checks++;
            if ((r == 1) != cases[c].want) {
                printf("  FAIL remote drop during %s: %s\n", cases[c].what, r == 1 ? "done" : "raced");
                failures++;
            }
        }
        hv_knob[HV_K_WALKLOG] = 1;
    }

    /* HV_SHARED_KEEP: a process switch keeps user entries live in a 32 MB chunk that both address spaces reach through
       the same level 2 entry (xnu's nested shared region), and only there. 16 KB granule, 47-bit user VAs. */
    {
        static HvCpu c4;
        hv_cpu_reset_index(&c4, &m, 2);
        c4.sctlr_el1 = 1, c4.mair_el1 = 0x00ff;
        c4.tcr_el1 = 17 | 2u << 14 | 25u << 16 | 1u << 30 | 1u << 23 | 5ull << 32;
        uint64_t ra = alloc_table(), rb = alloc_table();
        const uint64_t leaf = PT_PA + PT_SIZE - 0x4000; /* RAM, so the TLB takes it */
        const uint64_t shared = 0x180004000ull, other = 0x182004000ull, priv = 0x100008000ull; /* TLB slots 1, 2049, 2 */
        map(ra, 14, 47, shared, 3, leaf | PAGE | AF | AP(1), 0);
        map(ra, 14, 47, other, 3, leaf | PAGE | AF | AP(1), 0);
        map(ra, 14, 47, priv, 3, leaf | PAGE | AF | AP(1), 0);
        map(rb, 14, 47, other, 3, leaf | PAGE | AF | AP(1), 0); /* the same page, through B's own level 3 table */
        map(rb, 14, 47, priv, 3, leaf | PAGE | AF | AP(1), 0);
        /* B's level 2 entry for the shared chunk: a copy of A's, so the same level 3 table */
        uint64_t l2a = host(ra)[0] & 0x0000ffffffffc000ull, l2b = host(rb)[0] & 0x0000ffffffffc000ull;
        host(l2b)[shared >> 25] = host(l2a)[shared >> 25];
        const uint64_t A = 1ull << 48 | ra, B = 2ull << 48 | rb;
        const uint64_t vas[3] = {shared, other, priv};
        for (int knob = 1; knob >= 0; knob--) {
            hv_knob[HV_K_SHAREDKEEP] = knob;
            c4.ttbr0_el1 = A;
            hv_tlb_flush(&c4);
            for (int k = 0; k < 3; k++) hv_mmu_access(&c4, vas[k], HV_ACC_READ, 0, &pa);
            c4.ttbr0_el1 = B;
            hv_tlb_switch_user(&c4, A, B);
            for (int k = 0; k < 3; k++) {
                uint64_t tag = hv_tlb_ent(&c4, (vas[k] >> 14) & (HV_TLB_SIZE - 1), 0)->tag;
                int live = hv_tlb_is_r(tag) && hv_tlb_tag_va(tag) == vas[k];
                checks++;
                if (live != (knob && k == 0)) printf("  FAIL shared keep %d, va %llx: %s\n", knob, (unsigned long long)vas[k], live ? "live" : "dropped"), failures++;
            }
            /* a kept entry is still on the list a later flush goes by */
            hv_tlb_flush_user(&c4);
            checks++;
            if (hv_tlb_ent(&c4, (shared >> 14) & (HV_TLB_SIZE - 1), 0)->tag != HV_TLB_INVALID) printf("  FAIL shared keep %d: a flush left the kept entry\n", knob), failures++;
            for (int i = 0; i < HV_STASHES; i++) c4.pc_state->stash[i].ttbr0 = 0;
        }
        hv_knob[HV_K_SHAREDKEEP] = 0;

        /* HV_SHARED_IJC: shared-region L2 discovery across dummy TTBR0, cross-process IJC hit,
           divergent-L2 isolation, VA TLBI drop, SMC code-page drop, and user reset. */
        {
            uint64_t rc = alloc_table();
            map(rc, 14, 47, shared, 3, leaf | PAGE | AF | AP(1), 0); /* C has its own L2/L3 for shared! */
            const uint64_t C = 3ull << 48 | rc;
            hv_knob[HV_K_SHAREDIJC] = 1;
            c4.ttbr0_el1 = A;
            hv_tlb_flush(&c4);
            hv_ijc_switch(&c4);
            /* ProcA -> dummy -> ProcB discovers shared chunk 0 (0x180000000). */
            hv_tlb_switch_user(&c4, A, 0);
            hv_ijc_switch(&c4);
            checks++;
            if (c4.ijc_shared_salt != 0) printf("  FAIL shared ijc: dummy ttbr0 left shared salt live\n"), failures++;
            hv_tlb_switch_user(&c4, 0, B);
            hv_ijc_switch(&c4);
            checks++;
            if (c4.ijc_shared_salt == 0) printf("  FAIL shared ijc: A->dummy->B did not discover shared L2\n"), failures++;

            HvBlock b_sh = { .va = shared, .pa = leaf, .flags = 0, .code = (uint32_t *)(uintptr_t)0x12340000 };
            HvBlock b_pr = { .va = other,  .pa = leaf, .flags = 0, .code = (uint32_t *)(uintptr_t)0x56780000 };
            hv_ijc_fill(&c4, &b_sh);
            hv_ijc_fill(&c4, &b_pr);
            uint64_t *tab0 = c4.pc_state->ijc;
            uint64_t stag = shared ^ c4.ijc_shared_salt;
            uint64_t *sent = tab0 + (size_t)hv_ijc_index(stag) * 2;
            checks++;
            if (!(sent[0] == stag && sent[1] == (uintptr_t)b_sh.code))
                printf("  FAIL shared ijc: shared block not placed under ijc_shared_salt\n"), failures++;
            uint64_t ptag = other ^ c4.ijc_salt[0];
            uint64_t *pent = tab0 + (size_t)hv_ijc_index(ptag) * 2;
            checks++;
            if (!(pent[0] == ptag && pent[1] == (uintptr_t)b_pr.code))
                printf("  FAIL shared ijc: non-shared block not placed under private ijc_salt[0]\n"), failures++;

            /* Switch B -> dummy -> A: shared salt stays active and hits the exact same entry. */
            uint64_t saved_ssalt = c4.ijc_shared_salt;
            hv_tlb_switch_user(&c4, B, 0);
            hv_ijc_switch(&c4);
            hv_tlb_switch_user(&c4, 0, A);
            hv_ijc_switch(&c4);
            checks++;
            if (c4.ijc_shared_salt != saved_ssalt)
                printf("  FAIL shared ijc: B->dummy->A lost shared salt\n"), failures++;

            /* Switch A -> C (different L2 table for 0x180000000): must disable shared salt! */
            hv_tlb_switch_user(&c4, A, C);
            hv_ijc_switch(&c4);
            checks++;
            if (c4.ijc_shared_salt != 0)
                printf("  FAIL shared ijc: divergent L2 process C got non-zero shared salt!\n"), failures++;

            /* Switch C -> A: re-enables shared salt. */
            hv_tlb_switch_user(&c4, C, A);
            hv_ijc_switch(&c4);
            checks++;
            if (c4.ijc_shared_salt != saved_ssalt)
                printf("  FAIL shared ijc: C->A did not re-enable shared salt\n"), failures++;

            /* TLBI by VA on shared page (even naming another ASID) drops shared IJC entry. */
            hv_ijc_drop_va(&c4, shared, 2);
            checks++;
            if (sent[0] == stag || sent[2] == stag)
                printf("  FAIL shared ijc: hv_ijc_drop_va left shared entry live\n"), failures++;

            /* Re-fill and verify SMC hv_ijc_drop_code_page drops shared IJC entry. */
            hv_ijc_fill(&c4, &b_sh);
            checks++;
            if (!(sent[0] == stag || sent[2] == stag))
                printf("  FAIL shared ijc: refill failed\n"), failures++;
            hv_ijc_drop_code_page(&c4, shared | 2);
            checks++;
            if (sent[0] == stag || sent[2] == stag)
                printf("  FAIL shared ijc: hv_ijc_drop_code_page left shared entry live\n"), failures++;

            /* Full user IJC reset clears shared_ijc_cid and ijc_shared_salt. */
            hv_ijc_reset(&c4, 0);
            checks++;
            if (c4.ijc_shared_salt != 0 || c4.pc_state->shared_ijc_cid != 0)
                printf("  FAIL shared ijc: hv_ijc_reset did not clear shared state\n"), failures++;
        }
    }

    /* L2 walk cache (HV_WALK_CACHE): differential check against uncached walks across
       granules, hierarchical table permissions (HPD=0 vs HPD=1), TTBR switches, and TLBIs. */
    {
        int saved_wc = hv_knob[HV_K_WALKCACHE];
        hv_knob[HV_K_WALKCACHE] = 1;
        hv_cpu_reset(&cpu, &m);
        pt_next = 0;
        uint64_t r0a = alloc_table(), r0b = alloc_table(), r1a = alloc_table();
        cpu.sctlr_el1 |= 1;
        cpu.mair_el1 = 0x00ff;
        cpu.ttbr0_el1 = r0a;
        cpu.ttbr1_el1 = r1a;
        /* 16 KB granule, 48-bit TTBR0, 39-bit TTBR1, HPD0=0, HPD1=0. */
        cpu.tcr_el1 = 16 | 2u << 14 | 25u << 16 | 1u << 30 | 5ull << 32;
        m.stats_interval = 1;

        /* Map two pages in the same 32 MiB L2 region, one with APTable/UXNTable/PXNTable. */
        map(r0a, 14, 48, 0x100004000ull, 3, 0x40004000ull | PAGE | AF | AP(1), 0);
        map(r0a, 14, 48, 0x100008000ull, 3, 0x40008000ull | PAGE | AF | AP(1), 0);
        map(r0a, 14, 48, 0x200004000ull, 3, 0x40014000ull | PAGE | AF | AP(1), (1ull << 59) | (1ull << 60) | (2ull << 61));
        map(r0a, 14, 48, 0x200008000ull, 3, 0x40018000ull | PAGE | AF | AP(1), (1ull << 59) | (1ull << 60) | (2ull << 61));
        map(r1a, 14, 39, 0xffffffc012340000ull, 3, 0x40020000ull | PAGE | AF, 0);
        map(r1a, 14, 39, 0xffffffc012344000ull, 3, 0x40024000ull | PAGE | AF, 0);
        /* Different user root mapping the same VA to a different PA. */
        map(r0b, 14, 48, 0x100004000ull, 3, 0x50004000ull | PAGE | AF | AP(1), 0);

        uint64_t hits0 = m.stats.wc_hits;
        expect("wc prime L2", &cpu, 0x100004000ull, HV_ACC_READ, 0, 0x40004000ull, 0);
        expect("wc hit same L2 region", &cpu, 0x100008000ull, HV_ACC_WRITE, 0, 0x40008000ull, 0);
        checks++;
        if (m.stats.wc_hits <= hits0) {
            printf("  FAIL walk cache did not hit on second page in same L2 region\n");
            failures++;
        }

        /* Hierarchical table permissions must survive in the cached L2 entry (HPD=0). */
        expect("wc table perms prime (read ok)", &cpu, 0x200004000ull, HV_ACC_READ, 0, 0x40014000ull, 0);
        expect("wc table perms cached (APTable RO)", &cpu, 0x200008000ull, HV_ACC_WRITE, 0, 0, HV_FSC_PERMISSION(3));
        expect("wc table perms cached (UXNTable)", &cpu, 0x200008000ull, HV_ACC_EXEC, 0, 0, HV_FSC_PERMISSION(3));
        expect("wc table perms cached (PXNTable)", &cpu, 0x200008000ull, HV_ACC_EXEC, 1, 0, HV_FSC_PERMISSION(3));

        /* Enabling HPD0 must invalidate the cached table-permission bits via TCR change. */
        cpu.tcr_el1 |= 1ull << 41;
        expect("wc HPD0=1 allows write", &cpu, 0x200008000ull, HV_ACC_WRITE, 0, 0x40018000ull, 0);
        expect("wc HPD0=1 allows EL0 exec", &cpu, 0x200008000ull, HV_ACC_EXEC, 0, 0x40018000ull, 0);
        cpu.tcr_el1 &= ~(1ull << 41);

        /* Kernel and prior user address spaces survive user TTBR0 switches (keyed by ttbr_base). */
        expect("wc user prime r0a", &cpu, 0x100004000ull, HV_ACC_READ, 0, 0x40004000ull, 0);
        expect("wc kernel prime", &cpu, 0xffffffc012340000ull, HV_ACC_READ, 1, 0x40020000ull, 0);
        cpu.ttbr0_el1 = r0b;
        hv_tlb_switch_user(&cpu, r0a, r0b);
        expect("wc user switch sees new TTBR0", &cpu, 0x100004000ull, HV_ACC_READ, 0, 0x50004000ull, 0);
        uint64_t khits = m.stats.wc_hits;
        expect("wc kernel survives user switch", &cpu, 0xffffffc012344000ull, HV_ACC_READ, 1, 0x40024000ull, 0);
        checks++;
        if (m.stats.wc_hits <= khits) {
            printf("  FAIL user switch cleared kernel walk cache entry\n");
            failures++;
        }
        /* Switching back to r0a should still hit r0a's cached L2 entry without walking L0..L2 again. */
        cpu.ttbr0_el1 = r0a;
        hv_tlb_switch_user(&cpu, r0b, r0a);
        uint64_t uhits = m.stats.wc_hits;
        expect("wc prior user TTBR0 survives round-trip switch", &cpu, 0x100008000ull, HV_ACC_WRITE, 0, 0x40008000ull, 0);
        checks++;
        if (m.stats.wc_hits <= uhits) {
            printf("  FAIL round-trip TTBR0 switch missed walk cache\n");
            failures++;
        }
        cpu.ttbr0_el1 = r0b;
        hv_tlb_switch_user(&cpu, r0a, r0b);

        /* Repointing an L2 table descriptor + local VA TLBI or remote VA TLBI must see the new L3 table. */
        uint64_t new_l3_a = alloc_table(), new_l3_b = alloc_table();
        host(new_l3_a)[(0x100004000ull >> 14) & 0x7ff] = 0x60004000ull | PAGE | AF | AP(1);
        host(new_l3_b)[(0x100004000ull >> 14) & 0x7ff] = 0x70004000ull | PAGE | AF | AP(1);
        uint64_t *l2_ent = map(r0b, 14, 48, 0x100004000ull, 2, new_l3_a | 3, 0);
        hv_tlb_flush_va_page(&cpu, 0x100004000ull, -1);
        expect("wc local VA TLBI drops L2 entry", &cpu, 0x100004000ull, HV_ACC_READ, 0, 0x60004000ull, 0);
        *l2_ent = new_l3_b | 3;
        hv_tlbi_drop_remote_va(&cpu, 0x100004000ull, -1);
        expect("wc remote VA TLBI bumps wc_gen", &cpu, 0x100004000ull, HV_ACC_READ, 0, 0x70004000ull, 0);

        /* Differential check: cached vs uncached walks match across test VAs. */
        static const uint64_t diff_vas[] = {0x100004000ull, 0x200008000ull, 0xffffffc012340000ull, 0xffffffc012344000ull};
        for (int i = 0; i < 4; i++) {
            HvWalk wc_w, raw_w;
            hv_knob[HV_K_WALKCACHE] = 1;
            hv_mmu_walk(&cpu, diff_vas[i], HV_ACC_READ, i >= 2 ? 1 : 0, &wc_w);
            hv_knob[HV_K_WALKCACHE] = 0;
            hv_mmu_walk(&cpu, diff_vas[i], HV_ACC_READ, i >= 2 ? 1 : 0, &raw_w);
            hv_knob[HV_K_WALKCACHE] = 1;
            checks++;
            if (wc_w.pa != raw_w.pa || wc_w.fsc != raw_w.fsc || wc_w.r != raw_w.r || wc_w.w != raw_w.w || wc_w.x != raw_w.x) {
                printf("  FAIL wc differential mismatch on va %llx\n", (unsigned long long)diff_vas[i]);
                failures++;
            }
        }
        /* User-only switch flush clears user TLB and walk cache while keeping kernel entries valid,
           and hv_tlb_check_kernel detects stale kernel TLB entries. Map to real RAM inside PT_PA so
           tlb_fill and itlb_fill actually install TLB entries. */
        uint64_t kva = 0xffffffc012348000ull, uva = 0x10000c000ull;
        uint64_t *kva_leaf = map(r1a, 14, 39, kva, 3, PT_PA | PAGE | AF, 0);
        map(r0b, 14, 48, uva, 3, (PT_PA + 0x4000) | PAGE | AF | AP(1), 0);
        hv_tlb_refill(&cpu, uva, (1u << 9) | (0u << 1) | (7u << 3));
        hv_tlb_refill(&cpu, kva, (1u << 9) | (1u << 1) | (7u << 3));
        hv_tlb_flush_user_all(&cpu);
        checks++;
        if (hv_tlb_check_kernel(&cpu) != 0) {
            printf("  FAIL hv_tlb_check_kernel reported false positive after hv_tlb_flush_user_all\n");
            failures++;
        }
        /* Alignment-flagged refill rejects misaligned addresses (for ordered/RMW alignment faults)
           and accepts aligned addresses in the last 15 bytes of a page. */
        checks++;
        if (hv_tlb_refill(&cpu, kva + 2, (1u << 10) | (1u << 9) | (1u << 1) | (7u << 3)) == 0) {
            printf("  FAIL aligned refill accepted misaligned address\n");
            failures++;
        }
        checks++;
        if (hv_tlb_refill(&cpu, kva + 0x3ff8, (1u << 10) | (1u << 9) | (1u << 1) | (7u << 3)) != 0) {
            printf("  FAIL aligned refill rejected aligned address in last 15 bytes\n");
            failures++;
        }
        /* Dedicated iTLB (table 3): a data fill on the same slot must not evict an executable page. */
        uint64_t fetch_pa = 0;
        uint32_t fetch_avail = 0;
        cpu.el = 1;
        const uint32_t *fp = hv_mmu_fetch(&cpu, kva, &fetch_pa, &fetch_avail);
        checks++;
        if (!fp || fetch_pa != PT_PA) {
            printf("  FAIL dedicated iTLB initial fetch failed\n");
            failures++;
        }
        hv_tlb_refill(&cpu, kva, (1u << 9) | (1u << 1) | (7u << 3));
        uint64_t walks_before = m.stats.fetch_walks;
        fp = hv_mmu_fetch(&cpu, kva, &fetch_pa, &fetch_avail);
        checks++;
        if (!fp || m.stats.fetch_walks != walks_before) {
            printf("  FAIL data TLB refill evicted dedicated iTLB entry\n");
            failures++;
        }
        /* Repointing kva without flushing must be caught by hv_tlb_check_kernel. */
        *kva_leaf = (PT_PA + 0x8000) | PAGE | AF;
        checks++;
        if (hv_tlb_check_kernel(&cpu) == 0) {
            printf("  FAIL hv_tlb_check_kernel missed stale kernel mapping\n");
            failures++;
        }

        /* 16-byte bit-0 permission encoding: RO tags clear bit 0 (page_va - 16), RW tags set bit 0 (page_va - 15),
           code-page protection strips bit 0 while keeping reads valid, and RO page-end refill matches the fast check. */
        uint64_t ro_va = 0xffffffc01234c000ull;
        map(r1a, 14, 39, ro_va, 3, (PT_PA + 0xc000) | PAGE | AF | AP(2), 0); /* EL1 RO */
        hv_tlb_flush(&cpu);
        checks++;
        if (hv_tlb_refill(&cpu, ro_va + 0x3fef, (1u << 9) | (1u << 1) | (15u << 3)) != 0) {
            printf("  FAIL RO refill rejected 16-byte load at off 0x3fef\n");
            failures++;
        }
        uint64_t ro_tag = hv_tlb_ent(&cpu, (ro_va >> 14) & (HV_TLB_SIZE - 1), 1)->tag;
        checks++;
        if (!hv_tlb_is_r(ro_tag) || hv_tlb_is_rw(ro_tag) || hv_tlb_tag_va(ro_tag) != ro_va) {
            printf("  FAIL RO TLB tag encoding mismatch: %llx\n", (unsigned long long)ro_tag);
            failures++;
        }
        checks++;
        if (hv_tlb_refill(&cpu, ro_va + 0x3ff0, (1u << 9) | (1u << 1) | (15u << 3)) == 0) {
            printf("  FAIL RO refill accepted 16-byte unaligned load at off 0x3ff0 (would livelock fast check)\n");
            failures++;
        }
        checks++;
        if (hv_tlb_refill(&cpu, ro_va + 0x3ff8, (1u << 10) | (1u << 9) | (1u << 1) | (7u << 3)) != 0) {
            printf("  FAIL aligned RO refill rejected aligned load at off 0x3ff8\n");
            failures++;
        }
        /* RW entry protected when its page becomes code: loses bit 0 (writable) while keeping read hit. */
        hv_tlb_refill(&cpu, kva, (1u << 9) | (1u << 1) | (7u << 3) | 1u);
        uint64_t rw_tag = hv_tlb_ent(&cpu, (kva >> 14) & (HV_TLB_SIZE - 1), 1)->tag;
        checks++;
        if (!hv_tlb_is_rw(rw_tag) || hv_tlb_tag_va(rw_tag) != kva) {
            printf("  FAIL RW TLB tag encoding mismatch: %llx\n", (unsigned long long)rw_tag);
            failures++;
        }
        HvRam *pt_ram = hv_ram_lookup(&m, PT_PA + 0x8000);
        uint64_t pt_pg = ((PT_PA + 0x8000) - pt_ram->pa) >> HV_TLB_PAGE_BITS;
        pt_ram->code_pages[pt_pg] = 1;
        hv_tlb_protect_code_page(&cpu, pt_ram, pt_pg);
        uint64_t prot_tag = hv_tlb_ent(&cpu, (kva >> 14) & (HV_TLB_SIZE - 1), 1)->tag;
        checks++;
        if (!hv_tlb_is_r(prot_tag) || hv_tlb_is_rw(prot_tag) || hv_tlb_tag_va(prot_tag) != kva) {
            printf("  FAIL code-protected TLB tag should stay readable but not writable: %llx\n", (unsigned long long)prot_tag);
            failures++;
        }
        /* Stash restore must strip bit 0 when a stashed writable page became a code page while stashed. */
        uint64_t st_va = 0x100010000ull;
        map(r0b, 14, 48, st_va, 3, (PT_PA + 0x10000) | PAGE | AF | AP(1), 0);
        cpu.ttbr0_el1 = (1ull << 48) | r0b;
        hv_tlb_flush(&cpu);
        hv_tlb_refill(&cpu, st_va, (1u << 9) | (0u << 1) | (7u << 3) | 1u);
        uint64_t r0c = (2ull << 48) | r0a;
        cpu.ttbr0_el1 = r0c;
        hv_tlb_switch_user(&cpu, (1ull << 48) | r0b, r0c);
        uint64_t st_pg = ((PT_PA + 0x10000) - pt_ram->pa) >> HV_TLB_PAGE_BITS;
        pt_ram->code_pages[st_pg] = 1;
        cpu.ttbr0_el1 = (1ull << 48) | r0b;
        hv_tlb_switch_user(&cpu, r0c, (1ull << 48) | r0b);
        uint64_t rest_tag = hv_tlb_ent(&cpu, (st_va >> 14) & (HV_TLB_SIZE - 1), 0)->tag;
        checks++;
        if (!hv_tlb_is_r(rest_tag) || hv_tlb_is_rw(rest_tag) || hv_tlb_tag_va(rest_tag) != st_va) {
            printf("  FAIL stash restore left code page writable: %llx\n", (unsigned long long)rest_tag);
            failures++;
        }
        pt_ram->code_pages[pt_pg] = 0;
        pt_ram->code_pages[st_pg] = 0;

        /* Spatial 4-page L3 prefill in hv_tlb_refill: fills empty neighbors in the same 64 KB group,
           never evicts an occupied slot, and keeps code-page neighbors read-only. */
        {
            uint64_t gva = 0x100040000ull; /* 64 KB aligned */
            map(r0b, 14, 48, gva + 0x0000, 3, (PT_PA + 0x20000) | PAGE | AF | AP(1), 0);
            map(r0b, 14, 48, gva + 0x4000, 3, (PT_PA + 0x24000) | PAGE | AF | AP(1), 0);
            map(r0b, 14, 48, gva + 0x8000, 3, (PT_PA + 0x28000) | PAGE | AF | AP(1), 0);
            map(r0b, 14, 48, gva + 0xc000, 3, (PT_PA + 0x2c000) | PAGE | AF | AP(1), 0);
            uint64_t code_pg = ((PT_PA + 0x28000) - pt_ram->pa) >> HV_TLB_PAGE_BITS;
            pt_ram->code_pages[code_pg] = 1;
            cpu.ttbr0_el1 = (1ull << 48) | r0b;
            hv_tlb_flush(&cpu);
            /* Occupy neighbor 3's slot with a sentinel entry to verify prefill never evicts live entries. */
            uint32_t s3 = (uint32_t)((gva + 0xc000) >> 14) & (HV_TLB_SIZE - 1);
            uint64_t sentinel_va = 0x20004c000ull;
            hv_tlb_ent(&cpu, s3, 0)->tag = sentinel_va - HV_TLB_ADJ;
            hv_tlb_ent(&cpu, s3, 0)->addend = 0x1234;
            hv_tlb_refill(&cpu, gva + 0x0000, (1u << 9) | (0u << 1) | (7u << 3) | 1u);
            uint64_t t1 = hv_tlb_ent(&cpu, (uint32_t)((gva + 0x4000) >> 14) & (HV_TLB_SIZE - 1), 0)->tag;
            uint64_t t2 = hv_tlb_ent(&cpu, (uint32_t)((gva + 0x8000) >> 14) & (HV_TLB_SIZE - 1), 0)->tag;
            uint64_t t3 = hv_tlb_ent(&cpu, s3, 0)->tag;
            checks += 3;
            if (!hv_tlb_is_rw(t1) || hv_tlb_tag_va(t1) != gva + 0x4000) {
                printf("  FAIL spatial prefill missed empty RW neighbor 1: %llx\n", (unsigned long long)t1);
                failures++;
            }
            if (!hv_tlb_is_r(t2) || hv_tlb_is_rw(t2) || hv_tlb_tag_va(t2) != gva + 0x8000) {
                printf("  FAIL spatial prefill must mark code-page neighbor 2 RO: %llx\n", (unsigned long long)t2);
                failures++;
            }
            if (hv_tlb_tag_va(t3) != sentinel_va) {
                printf("  FAIL spatial prefill evicted occupied neighbor 3: %llx\n", (unsigned long long)t3);
                failures++;
            }
            pt_ram->code_pages[code_pg] = 0;
        }

        /* sp_tlb[3] coherence: fresh fill, fast promotion from main TLB, remote VA/range TLBI drops,
           code-page protection, user process switch, and RO-page non-retry guard. */
        {
            const uint32_t SPTLB = 1u << 11;
            uint64_t usp_va = 0x100040000ull; /* EL0 RW page mapped above */
            cpu.ttbr0_el1 = (1ull << 48) | r0b;
            cpu.pstate_extra = HV_PSTATE_PAN;
            hv_tlb_flush(&cpu);
            int rc0 = hv_tlb_refill(&cpu, usp_va, SPTLB | (1u << 9) | (0u << 1) | (7u << 3) | 1u);
            int rc2 = hv_tlb_refill(&cpu, kva, SPTLB | (1u << 9) | (2u << 1) | (7u << 3) | 1u);
            checks += 2;
            if (rc0 != 0 || !hv_tlb_is_rw(cpu.sp_tlb[0].tag) || hv_tlb_tag_va(cpu.sp_tlb[0].tag) != usp_va) {
                printf("  FAIL sp_tlb[0] fresh fill: rc=%d tag=%llx\n", rc0, (unsigned long long)cpu.sp_tlb[0].tag);
                failures++;
            }
            if (rc2 != 0 || !hv_tlb_is_rw(cpu.sp_tlb[2].tag) || hv_tlb_tag_va(cpu.sp_tlb[2].tag) != kva) {
                printf("  FAIL sp_tlb[2] fresh fill: rc=%d tag=%llx\n", rc2, (unsigned long long)cpu.sp_tlb[2].tag);
                failures++;
            }
            /* Remote single-VA leaf TLBI on kernel stack must clear sp_tlb[2] while keeping sp_tlb[0]. */
            int rdrop = hv_tlbi_drop_remote_va_leaf(&cpu, kva, -1, 1);
            checks += 2;
            if (rdrop != 1 || cpu.sp_tlb[2].tag != 0) {
                printf("  FAIL remote VA TLBI left sp_tlb[2] live: r=%d tag=%llx\n", rdrop, (unsigned long long)cpu.sp_tlb[2].tag);
                failures++;
            }
            if (hv_tlb_tag_va(cpu.sp_tlb[0].tag) != usp_va) {
                printf("  FAIL kernel remote VA TLBI cleared user sp_tlb[0]\n");
                failures++;
            }
            /* Fast promotion from main TLB: fill main TLB only, then promote into sp_tlb[2] with 0 extra refills. */
            hv_tlb_refill(&cpu, kva, (1u << 9) | (2u << 1) | (7u << 3) | 1u);
            uint64_t refills_before = m.stats.refills;
            int rprom = hv_tlb_refill(&cpu, kva, SPTLB | (1u << 9) | (2u << 1) | (7u << 3));
            checks += 2;
            if (rprom != 0 || hv_tlb_tag_va(cpu.sp_tlb[2].tag) != kva) {
                printf("  FAIL sp_tlb[2] fast promotion: rc=%d tag=%llx\n", rprom, (unsigned long long)cpu.sp_tlb[2].tag);
                failures++;
            }
            if (m.stats.refills != refills_before) {
                printf("  FAIL sp_tlb[2] fast promotion walked page tables unexpectedly\n");
                failures++;
            }
            /* Remote range TLBI: non-overlapping preserves sp_tlb[2], overlapping clears sp_tlb[2]. */
            hv_tlbi_drop_remote_range_leaf(&cpu, kva + 0x8000, 2, -1, 1);
            checks++;
            if (hv_tlb_tag_va(cpu.sp_tlb[2].tag) != kva) {
                printf("  FAIL non-overlapping remote range TLBI cleared sp_tlb[2]\n");
                failures++;
            }
            hv_tlbi_drop_remote_range_leaf(&cpu, kva - 0x4000, 3, -1, 1);
            checks++;
            if (cpu.sp_tlb[2].tag != 0) {
                printf("  FAIL overlapping remote range TLBI left sp_tlb[2] live: %llx\n", (unsigned long long)cpu.sp_tlb[2].tag);
                failures++;
            }
            /* Code-page protection must clear sp_tlb[2]. */
            hv_tlb_refill(&cpu, kva, SPTLB | (1u << 9) | (2u << 1) | (7u << 3) | 1u);
            pt_ram->code_pages[pt_pg] = 1;
            hv_tlb_protect_code_page(&cpu, pt_ram, pt_pg);
            checks++;
            if (cpu.sp_tlb[2].tag != 0) {
                printf("  FAIL hv_tlb_protect_code_page left sp_tlb[2] live: %llx\n", (unsigned long long)cpu.sp_tlb[2].tag);
                failures++;
            }
            pt_ram->code_pages[pt_pg] = 0;
            /* User TTBR0 switch must clear sp_tlb[0] while preserving kernel sp_tlb[2]. */
            hv_tlb_refill(&cpu, kva, SPTLB | (1u << 9) | (2u << 1) | (7u << 3) | 1u);
            hv_tlb_refill(&cpu, usp_va, SPTLB | (1u << 9) | (0u << 1) | (7u << 3) | 1u);
            hv_tlb_switch_user(&cpu, (1ull << 48) | r0b, (2ull << 48) | r0a);
            checks += 2;
            if (cpu.sp_tlb[0].tag != 0) {
                printf("  FAIL hv_tlb_switch_user left user sp_tlb[0] live: %llx\n", (unsigned long long)cpu.sp_tlb[0].tag);
                failures++;
            }
            if (hv_tlb_tag_va(cpu.sp_tlb[2].tag) != kva) {
                printf("  FAIL hv_tlb_switch_user cleared kernel sp_tlb[2]\n");
                failures++;
            }
            /* RO page with HV_REFILL_SPTLB must NOT populate sp_tlb[1] and must return non-zero (no retry loop). */
            cpu.pstate_extra = 0;
            hv_tlb_flush(&cpu);
            int rro = hv_tlb_refill(&cpu, ro_va, SPTLB | (1u << 9) | (1u << 1) | (7u << 3));
            checks++;
            if (rro == 0 || cpu.sp_tlb[1].tag != 0) {
                printf("  FAIL RO sp_tlb refill must reject retry and keep sp_tlb empty: rc=%d tag=%llx\n", rro, (unsigned long long)cpu.sp_tlb[1].tag);
                failures++;
            }
        }

        /* Wave 41b: per-ASID ret_salt[0] preservation across TTBR0 switches + full local/remote invalidation coherence. */
        {
            uint64_t tt_a = (10ull << 48) | r0a;
            uint64_t tt_b = (11ull << 48) | r0b;
            cpu.ttbr0_el1 = tt_a;
            hv_ijc_switch(&cpu);
            uint64_t rs_a0 = cpu.ret_salt[0].v;
            cpu.ttbr0_el1 = tt_b;
            hv_ijc_switch(&cpu);
            uint64_t rs_b0 = cpu.ret_salt[0].v;
            checks += 2;
            if (rs_a0 == rs_b0) {
                printf("  FAIL distinct ASIDs got identical ret_salt[0]: %llx\n", (unsigned long long)rs_a0);
                failures++;
            }
            /* Switching B -> A must restore ASID 10's exact ret_salt[0] (keeping ret_tab[0] and pic_tab[0] warm). */
            cpu.ttbr0_el1 = tt_a;
            hv_ijc_switch(&cpu);
            if (cpu.ret_salt[0].v != rs_a0) {
                printf("  FAIL switching back to ASID 10 changed ret_salt[0]: got %llx want %llx\n",
                       (unsigned long long)cpu.ret_salt[0].v, (unsigned long long)rs_a0);
                failures++;
            }
            /* Remote ASID drop for non-current ASID 11 must invalidate ASID 11 without touching current ASID 10. */
            int rda = hv_tlbi_drop_remote_asid(&cpu, 11);
            checks += 3;
            if (rda != 1 || cpu.ret_salt[0].v != rs_a0) {
                printf("  FAIL remote ASID 11 drop affected current ASID 10: rda=%d rs=%llx\n", rda, (unsigned long long)cpu.ret_salt[0].v);
                failures++;
            }
            cpu.ttbr0_el1 = tt_b;
            hv_ijc_switch(&cpu);
            uint64_t rs_b1 = cpu.ret_salt[0].v;
            if (rs_b1 == rs_b0 || rs_b1 == rs_a0) {
                printf("  FAIL ASID 11 reused old ret_salt[0] after remote ASID drop: %llx\n", (unsigned long long)rs_b1);
                failures++;
            }
            /* Remote VA drop for non-current ASID 10 must clear asid_ret_cid[10] so returning to ASID 10 allocates a fresh salt. */
            uint64_t uva = 0x100000ull;
            hv_uexec_mark(&m, uva);
            int rdv = hv_tlbi_drop_remote_va_leaf(&cpu, uva, 10, 1);
            if (rdv != 1 || cpu.ret_salt[0].v != rs_b1) {
                printf("  FAIL remote VA drop for ASID 10 failed or touched ASID 11: rdv=%d rs=%llx\n", rdv, (unsigned long long)cpu.ret_salt[0].v);
                failures++;
            }
            cpu.ttbr0_el1 = tt_a;
            hv_ijc_switch(&cpu);
            checks += 2;
            if (cpu.ret_salt[0].v == rs_a0 || cpu.ret_salt[0].v == rs_b1) {
                printf("  FAIL ASID 10 reused old ret_salt[0] after remote VA drop: %llx\n", (unsigned long long)cpu.ret_salt[0].v);
                failures++;
            }
            /* Code-page SMC drop must invalidate ALL user ASIDs' ret_salt[0] (both current and non-current). */
            uint64_t rs_a2 = cpu.ret_salt[0].v;
            hv_ijc_drop_code_page(&cpu, uva | 2ull);
            cpu.ttbr0_el1 = tt_b;
            hv_ijc_switch(&cpu);
            if (cpu.ret_salt[0].v == rs_b1 || cpu.ret_salt[0].v == rs_a2) {
                printf("  FAIL ASID 11 reused old ret_salt[0] after hv_ijc_drop_code_page: %llx\n", (unsigned long long)cpu.ret_salt[0].v);
                failures++;
            }

            /* Wave 48/49: range-scoped WalkCache + shared_ttbr0 + data-only remote range ret_salt preservation. */
            cpu.ttbr0_el1 = tt_a;
            hv_ijc_switch(&cpu);
            expect("wc range prime A", &cpu, 0x100004000ull, HV_ACC_READ, 0, 0x40004000ull, 0);
            expect("wc range prime B", &cpu, 0x200004000ull, HV_ACC_READ, 0, 0x40014000ull, 0);
            cpu.pc_state->shared_ttbr0 = tt_a;
            /* Flush 1 MB inside region 0x100000000 (outside [6 GB, 14 GB) shared region). */
            hv_tlb_flush_user_range_asid(&cpu, 0x100000000ull, 1ull << 20, 10);
            checks += 3;
            if (cpu.pc_state->shared_ttbr0 != tt_a) {
                printf("  FAIL non-shared user range flush cleared shared_ttbr0\n");
                failures++;
            }
            uint64_t wc_h0 = m.stats.wc_hits;
            expect("wc untouched L2 survives user range flush", &cpu, 0x200004000ull, HV_ACC_READ, 0, 0x40014000ull, 0);
            if (m.stats.wc_hits <= wc_h0) {
                printf("  FAIL user range flush wiped untouched L2 walk cache entry\n");
                failures++;
            }
            uint64_t wc_m0 = m.stats.wc_misses;
            expect("wc flushed L2 re-walks after user range flush", &cpu, 0x100004000ull, HV_ACC_READ, 0, 0x40004000ull, 0);
            if (m.stats.wc_misses <= wc_m0) {
                printf("  FAIL user range flush left flushed L2 entry in walk cache\n");
                failures++;
            }
            /* Overlapping [6 GB, 14 GB) MUST clear shared_ttbr0. */
            hv_tlb_flush_user_range_asid(&cpu, 0x180000000ull, 1ull << 20, 10);
            checks++;
            if (cpu.pc_state->shared_ttbr0 != 0) {
                printf("  FAIL shared-region user range flush kept stale shared_ttbr0\n");
                failures++;
            }
            /* Remote 64-page data-only range (clear in uexec_bloom) must preserve ret_salt[0].
               Also verify a code page at 6 GB (same low 29 bits) does NOT alias a data range at 448 GB. */
            memset(m.uexec_32m_bloom, 0, sizeof m.uexec_32m_bloom);
            memset(m.uexec_bloom, 0, sizeof m.uexec_bloom);
            hv_uexec_mark(&m, 0x180000000ull); /* 6 GB dyld code page */
            uint64_t rs_keep = cpu.ret_salt[0].v;
            int rdr0 = hv_tlbi_drop_remote_range_leaf(&cpu, 0x7000000000ull, 64, 10, 1);
            checks += 2;
            if (rdr0 != 1 || cpu.ret_salt[0].v != rs_keep) {
                printf("  FAIL data-only remote range drop invalidated ret_salt[0]: rdr0=%d\n", rdr0);
                failures++;
            }
            /* Setting uexec_bloom for a page inside the 64-page range must invalidate ret_salt[0]. */
            hv_uexec_mark(&m, 0x120040000ull);
            int rdr1 = hv_tlbi_drop_remote_range_leaf(&cpu, 0x120000000ull, 64, 10, 1);
            checks += 2;
            if (rdr1 != 1 || cpu.ret_salt[0].v == rs_keep) {
                printf("  FAIL code-bearing remote range drop kept stale ret_salt[0]: rdr1=%d\n", rdr1);
                failures++;
            }

            /* Wave 51: 2-slot wr_slot handles dual (physmap + user) writable aliases in O(1) without whole-TLB scan. */
            uint64_t alias_pa = PT_PA + 0xc000;
            uint64_t alias_pg = (alias_pa - m.ram[0].pa) >> HV_TLB_PAGE_BITS;
            uint64_t alias_u = 0x100024000ull;
            uint64_t alias_k = 0xffffffc012358000ull; /* distinct TLB slot from alias_u */
            map(r0a, 14, 48, alias_u, 3, alias_pa | PAGE | AF | AP(1), 0);
            map(r1a, 14, 39, alias_k, 3, alias_pa | PAGE | AF, 0);
            m.ram[0].wr_slot[alias_pg] = 0;
            hv_tlb_refill(&cpu, alias_u, (1u << 9) | 1u | (0u << 1) | (7u << 3));
            hv_tlb_refill(&cpu, alias_k, (1u << 9) | 1u | (1u << 1) | (7u << 3));
            uint64_t p1_before = m.stats.protect_kind[1], p2_before = m.stats.protect_kind[2];
            hv_tlb_protect_code_page(&cpu, &m.ram[0], alias_pg);
            HvTlbEntry *eu = hv_tlb_ent(&cpu, (uint32_t)(alias_u >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 0);
            HvTlbEntry *ek = hv_tlb_ent(&cpu, (uint32_t)(alias_k >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 1);
            checks += 4;
            if (m.stats.protect_kind[1] != p1_before + 1 || m.stats.protect_kind[2] != p2_before) {
                printf("  FAIL 2-slot wr_slot fell back to whole-TLB scan: p1=%llu p2=%llu\n",
                       (unsigned long long)(m.stats.protect_kind[1] - p1_before),
                       (unsigned long long)(m.stats.protect_kind[2] - p2_before));
                failures++;
            }
            if (hv_tlb_is_rw(eu->tag) || !hv_tlb_is_r(eu->tag)) {
                printf("  FAIL 2-slot wr_slot left user alias RW or invalid: tag=%llx\n", (unsigned long long)eu->tag);
                failures++;
            }
            if (hv_tlb_is_rw(ek->tag) || !hv_tlb_is_r(ek->tag)) {
                printf("  FAIL 2-slot wr_slot left kernel alias RW or invalid: tag=%llx\n", (unsigned long long)ek->tag);
                failures++;
            }

            /* Wave 52: 64 KB spatial prefill on 32 MB L2 blocks (data TLB + iTLB) and coalesced wc_drop_range in hv_tlb_flush_va_range. */
            uint64_t blk_va = 0xffffffc080000000ull; /* 32 MB aligned, maps PT_PA (2 MB RAM) */
            map(r1a, 14, 39, blk_va, 2, PT_PA | BLOCK | AF, 0);
            hv_tlb_flush(&cpu);
            uint64_t pg2 = (0x8000ull) >> HV_TLB_PAGE_BITS;
            m.ram[0].code_pages[pg2] = 1;
            /* Place a live entry in page 3's slot so prefill must not evict it. */
            uint32_t s3 = (uint32_t)((blk_va + 0xc000) >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
            HvTlbEntry *e3 = hv_tlb_ent(&cpu, s3, 1);
            uint64_t sentinel_va = 0xffffffc00000c000ull;
            e3->tag = sentinel_va - HV_TLB_ADJ;
            e3->addend = 0x1234;
            int rblk = hv_tlb_refill(&cpu, blk_va, (1u << 9) | 1u | (1u << 1) | (7u << 3));
            HvTlbEntry *eb0 = hv_tlb_ent(&cpu, (uint32_t)(blk_va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 1);
            HvTlbEntry *eb1 = hv_tlb_ent(&cpu, (uint32_t)((blk_va + 0x4000) >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 1);
            HvTlbEntry *eb2 = hv_tlb_ent(&cpu, (uint32_t)((blk_va + 0x8000) >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 1);
            checks += 5;
            if (rblk != 0 || !hv_tlb_is_rw(eb0->tag) || hv_tlb_tag_va(eb0->tag) != blk_va) {
                printf("  FAIL block refill page 0: rc=%d tag=%llx\n", rblk, (unsigned long long)eb0->tag);
                failures++;
            }
            if (!hv_tlb_is_rw(eb1->tag) || hv_tlb_tag_va(eb1->tag) != blk_va + 0x4000 ||
                (uint8_t *)(uintptr_t)(blk_va + 0x4000 + (uint64_t)eb1->addend) != m.ram[0].host + 0x4000) {
                printf("  FAIL block prefill page 1: tag=%llx\n", (unsigned long long)eb1->tag);
                failures++;
            }
            if (hv_tlb_is_rw(eb2->tag) || !hv_tlb_is_r(eb2->tag) || hv_tlb_tag_va(eb2->tag) != blk_va + 0x8000) {
                printf("  FAIL block prefill code page 2 not RO: tag=%llx\n", (unsigned long long)eb2->tag);
                failures++;
            }
            if (hv_tlb_tag_va(e3->tag) != sentinel_va || e3->addend != 0x1234) {
                printf("  FAIL block prefill evicted live slot 3: tag=%llx\n", (unsigned long long)e3->tag);
                failures++;
            }
            m.ram[0].code_pages[pg2] = 0;
            hv_tlb_flush(&cpu);
            uint64_t a0 = hv_itlb_lookup_or_fill(&cpu, blk_va, 1);
            uint64_t a1 = hv_itlb_lookup_only(&cpu, blk_va + 0x4000, 1);
            uint64_t a3 = hv_itlb_lookup_only(&cpu, blk_va + 0xc000, 1);
            if (!a0 || a1 != a0 || a3 != a0) {
                printf("  FAIL block iTLB prefill: a0=%llx a1=%llx a3=%llx\n",
                       (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a3);
                failures++;
            }
            /* hv_tlb_flush_va_range (leaf=0) drops matching WalkCache entry and preserves untouched L2 entry. */
            cpu.ttbr0_el1 = tt_a;
            expect("wc va_range prime A", &cpu, 0x100004000ull, HV_ACC_READ, 0, 0x40004000ull, 0);
            expect("wc va_range prime B", &cpu, 0x200004000ull, HV_ACC_READ, 0, 0x40014000ull, 0);
            hv_tlb_flush_va_range(&cpu, 0x100000000ull, 8ull << 14, 10, 0);
            uint64_t wc_h1 = m.stats.wc_hits, wc_m1 = m.stats.wc_misses;
            expect("wc va_range preserves B", &cpu, 0x200004000ull, HV_ACC_READ, 0, 0x40014000ull, 0);
            expect("wc va_range drops A", &cpu, 0x100004000ull, HV_ACC_READ, 0, 0x40004000ull, 0);
            checks += 2;
            if (m.stats.wc_hits <= wc_h1 || m.stats.wc_misses <= wc_m1) {
                printf("  FAIL hv_tlb_flush_va_range walk cache selective drop: hits +%llu misses +%llu\n",
                       (unsigned long long)(m.stats.wc_hits - wc_h1), (unsigned long long)(m.stats.wc_misses - wc_m1));
                failures++;
            }
            /* Wave 52: shared_fills deduplication prevents nshared_fills overflow and keeps prefill live after nkernel_fills > HV_KERNEL_FILLS. */
            uint64_t sh_va = 0x180004000ull;
            map(r0a, 14, 48, sh_va, 3, PT_PA | PAGE | AF | AP(1), 0);
            hv_tlb_flush(&cpu);
            for (int rep = 0; rep < 20; rep++) {
                hv_tlb_flush_va_page_leaf(&cpu, sh_va, 10, 1);
                hv_tlb_refill(&cpu, sh_va, (1u << 9) | (0u << 1) | (7u << 3));
            }
            checks += 2;
            if (cpu.nshared_fills != 1) {
                printf("  FAIL shared_fills not deduplicated: nshared_fills=%u\n", cpu.nshared_fills);
                failures++;
            }
            cpu.nkernel_fills = HV_KERNEL_FILLS + 1;
            hv_tlb_flush_va_range(&cpu, blk_va, 4ull << 14, -1, 1);
            hv_tlb_refill(&cpu, blk_va, (1u << 9) | 1u | (1u << 1) | (7u << 3));
            HvTlbEntry *eb1_ov = hv_tlb_ent(&cpu, (uint32_t)((blk_va + 0x4000) >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 1);
            if (!hv_tlb_is_rw(eb1_ov->tag) || hv_tlb_tag_va(eb1_ov->tag) != blk_va + 0x4000) {
                printf("  FAIL kernel spatial prefill disabled when nkernel_fills > HV_KERNEL_FILLS: tag=%llx\n",
                       (unsigned long long)eb1_ov->tag);
                failures++;
            }
        }

        m.stats_interval = 0;
        hv_knob[HV_K_WALKCACHE] = saved_wc;
    }

    /* Wave 76C: deduped user_fills[16384] + HV_STASH_CAP=4096 (no cliff >4096), split wc_gen[2],
       shared_ttbr0 lock-free remote ASID drop + fast TLBI ASIDE1IS, and 8-page (128 KB) L3 prefill. */
    {
        int saved_wc = hv_knob[HV_K_WALKCACHE];
        int saved_sk = hv_knob[HV_K_SHAREDKEEP];
        int saved_wl = hv_knob[HV_K_WALKLOG];
        int saved_ew = hv_knob[HV_K_EL0WINDOW];
        hv_knob[HV_K_WALKCACHE] = 1;
        hv_knob[HV_K_SHAREDKEEP] = 1;
        hv_knob[HV_K_WALKLOG] = 1;
        hv_knob[HV_K_EL0WINDOW] = 0;
        hv_cpu_reset(&cpu, &m);
        pt_next = 0;
        uint64_t r0a = alloc_table(), r0b = alloc_table(), r1a = alloc_table();
        const uint64_t leaf_pa = PT_PA + PT_SIZE - 0x4000;
        const uint64_t sh_va = 0x180004000ull; /* slot 1, shared chunk 0 */
        const uint64_t priv_base = 0x100040000ull; /* 128 KB aligned, slot 16 */
        const uint64_t kva0 = 0xffffffc012340000ull, kva1 = 0xffffffc012344000ull;
        const uint64_t tt_a = (30ull << 48) | r0a;
        const uint64_t tt_b = (31ull << 48) | r0b;

        /* Map shared page in A, share the L2 entry with B, and map kernel pages in r1a. */
        map(r0a, 14, 48, sh_va, 3, leaf_pa | PAGE | AF | AP(1), 0);
        map(r0b, 14, 48, 0x182004000ull, 3, leaf_pa | PAGE | AF | AP(1), 0); /* allocates r0b L1/L2 */
        {
            uint64_t l1a = host(r0a)[0] & 0x0000ffffffffc000ull;
            uint64_t l2a = host(l1a)[0] & 0x0000ffffffffc000ull;
            uint64_t l1b = host(r0b)[0] & 0x0000ffffffffc000ull;
            uint64_t l2b = host(l1b)[0] & 0x0000ffffffffc000ull;
            host(l2b)[sh_va >> 25] = host(l2a)[sh_va >> 25];
        }
        map(r1a, 14, 39, kva0, 3, leaf_pa | PAGE | AF, 0);
        map(r1a, 14, 39, kva1, 3, leaf_pa | PAGE | AF, 0);

        /* Map 5000 private pages in r0a (slots 16..5015 when HV_TLB_SIZE >= 6000). */
        const uint32_t npriv = HV_TLB_SIZE >= 6000 ? 5000u : 64u;
        for (uint32_t i = 0; i < npriv; i++)
            map(r0a, 14, 48, priv_base + ((uint64_t)i << 14), 3, leaf_pa | PAGE | AF | AP(1), 0);

        cpu.sctlr_el1 |= 1;
        cpu.mair_el1 = 0x00ff;
        cpu.tcr_el1 = 16 | 2u << 14 | 25u << 16 | 1u << 30 | 5ull << 32;
        cpu.ttbr0_el1 = tt_a;
        cpu.ttbr1_el1 = r1a;
        m.stats_interval = 1;

        /* (a1) user_fills deduplication: repeated refills of the same private slot keep nuser_fills == 1. */
        hv_tlb_flush(&cpu);
        for (int rep = 0; rep < 20; rep++) {
            hv_tlb_flush_va_page_leaf(&cpu, priv_base, 30, 1);
            hv_mmu_access(&cpu, priv_base, HV_ACC_READ, 0, &pa);
        }
        checks++;
        if (cpu.nuser_fills != 1) {
            printf("  FAIL Wave 76C user_fills not deduplicated: nuser_fills=%u\n", cpu.nuser_fills);
            failures++;
        }

        /* (a2) >4096 unique private refills preserve HV_SHARED_KEEP and stash HV_STASH_CAP (4096) recent entries. */
        if (npriv > HV_STASH_CAP) {
            hv_tlb_flush(&cpu);
            hv_mmu_access(&cpu, sh_va, HV_ACC_READ, 0, &pa);
            for (uint32_t i = 0; i < npriv; i++)
                hv_mmu_access(&cpu, priv_base + ((uint64_t)i << 14), HV_ACC_READ, 0, &pa);
            checks++;
            if (cpu.nuser_fills != npriv || cpu.nshared_fills != 1) {
                printf("  FAIL Wave 76C fill counts: nuser=%u nshared=%u\n", cpu.nuser_fills, cpu.nshared_fills);
                failures++;
            }
            hv_tlb_switch_user(&cpu, tt_a, tt_b);
            uint64_t sh_tag = hv_tlb_ent(&cpu, (uint32_t)(sh_va >> 14) & (HV_TLB_SIZE - 1), 0)->tag;
            uint64_t p0_tag = hv_tlb_ent(&cpu, (uint32_t)(priv_base >> 14) & (HV_TLB_SIZE - 1), 0)->tag;
            uint64_t plast_va = priv_base + ((uint64_t)(npriv - 1) << 14);
            uint64_t plast_tag = hv_tlb_ent(&cpu, (uint32_t)(plast_va >> 14) & (HV_TLB_SIZE - 1), 0)->tag;
            HvTlbStash *found = NULL;
            for (int i = 0; i < HV_STASHES; i++)
                if (cpu.pc_state->stash[i].ttbr0 == tt_a) found = &cpu.pc_state->stash[i];
            checks += 4;
            if (!hv_tlb_is_r(sh_tag) || hv_tlb_tag_va(sh_tag) != sh_va) {
                printf("  FAIL Wave 76C >4096 refills wiped HV_SHARED_KEEP entry\n");
                failures++;
            }
            if (!hv_tlb_is_none(p0_tag) || !hv_tlb_is_none(plast_tag)) {
                printf("  FAIL Wave 76C switch left private entries live in TLB\n");
                failures++;
            }
            if (!found || found->n != HV_STASH_CAP) {
                printf("  FAIL Wave 76C >4096 switch stash: found=%d n=%u want %u\n",
                       found != NULL, found ? found->n : 0u, (unsigned)HV_STASH_CAP);
                failures++;
            }
            if (cpu.nuser_fills != 0) {
                printf("  FAIL Wave 76C nuser_fills not reset on switch: %u\n", cpu.nuser_fills);
                failures++;
            }
            /* Switching back B -> A restores the HV_STASH_CAP most recent private entries (including plast_va). */
            hv_tlb_switch_user(&cpu, tt_b, tt_a);
            p0_tag = hv_tlb_ent(&cpu, (uint32_t)(priv_base >> 14) & (HV_TLB_SIZE - 1), 0)->tag;
            plast_tag = hv_tlb_ent(&cpu, (uint32_t)(plast_va >> 14) & (HV_TLB_SIZE - 1), 0)->tag;
            checks += 3;
            if (!hv_tlb_is_r(plast_tag) || hv_tlb_tag_va(plast_tag) != plast_va) {
                printf("  FAIL Wave 76C stash restore missed most recent entry\n");
                failures++;
            }
            if (!hv_tlb_is_none(p0_tag)) {
                printf("  FAIL Wave 76C stash restore should have dropped oldest entry past HV_STASH_CAP\n");
                failures++;
            }
            if (cpu.nuser_fills != HV_STASH_CAP) {
                printf("  FAIL Wave 76C restored nuser_fills=%u want %u\n", cpu.nuser_fills, (unsigned)HV_STASH_CAP);
                failures++;
            }
            hv_tlb_flush_user(&cpu);
        }

        /* (b) Split wc_gen[2]: remote user TLBIs preserve kernel WalkCache, remote kernel TLBIs preserve user WalkCache. */
        cpu.ttbr0_el1 = tt_a;
        hv_tlb_flush(&cpu);
        expect("w76c wc prime user", &cpu, priv_base, HV_ACC_READ, 0, leaf_pa, 0);
        expect("w76c wc prime kernel", &cpu, kva0, HV_ACC_READ, 1, leaf_pa, 0);
        uint32_t g0_0 = cpu.pc_state->wc_gen[0], g1_0 = cpu.pc_state->wc_gen[1];
        hv_tlbi_drop_remote_va(&cpu, priv_base, 30);
        checks += 3;
        if (cpu.pc_state->wc_gen[0] != g0_0 + 1 || cpu.pc_state->wc_gen[1] != g1_0) {
            printf("  FAIL Wave 76C remote user VA TLBI gen mismatch: g0=%u->%u g1=%u->%u\n",
                   g0_0, cpu.pc_state->wc_gen[0], g1_0, cpu.pc_state->wc_gen[1]);
            failures++;
        }
        uint64_t kh0 = m.stats.wc_hits;
        expect("w76c kernel wc survives remote user VA TLBI", &cpu, kva1, HV_ACC_READ, 1, leaf_pa, 0);
        if (m.stats.wc_hits <= kh0) {
            printf("  FAIL Wave 76C remote user VA TLBI invalidated kernel WalkCache\n");
            failures++;
        }
        uint64_t um0 = m.stats.wc_misses;
        expect("w76c user wc invalidated by remote user VA TLBI", &cpu, priv_base + 0x4000, HV_ACC_READ, 0, leaf_pa, 0);
        if (m.stats.wc_misses <= um0) {
            printf("  FAIL Wave 76C remote user VA TLBI did not invalidate user WalkCache\n");
            failures++;
        }
        /* Remote ASID TLBI bumps only wc_gen[0] and keeps kernel WalkCache warm. */
        g0_0 = cpu.pc_state->wc_gen[0], g1_0 = cpu.pc_state->wc_gen[1];
        hv_tlbi_drop_remote_asid(&cpu, 31);
        kh0 = m.stats.wc_hits;
        expect("w76c kernel wc survives remote ASID TLBI", &cpu, kva1, HV_ACC_READ, 1, leaf_pa, 0);
        checks += 2;
        if (cpu.pc_state->wc_gen[0] != g0_0 + 1 || cpu.pc_state->wc_gen[1] != g1_0) {
            printf("  FAIL Wave 76C remote ASID TLBI bumped kernel wc_gen[1]\n");
            failures++;
        }
        if (m.stats.wc_hits <= kh0) {
            printf("  FAIL Wave 76C remote ASID TLBI invalidated kernel WalkCache\n");
            failures++;
        }
        /* Re-prime user WalkCache, then remote kernel VA TLBI must preserve user WalkCache and drop kernel WalkCache. */
        expect("w76c wc re-prime user", &cpu, priv_base, HV_ACC_READ, 0, leaf_pa, 0);
        g0_0 = cpu.pc_state->wc_gen[0], g1_0 = cpu.pc_state->wc_gen[1];
        hv_tlbi_drop_remote_va(&cpu, kva0, -1);
        uint64_t uh0 = m.stats.wc_hits, km0 = m.stats.wc_misses;
        expect("w76c user wc survives remote kernel VA TLBI", &cpu, priv_base + 0x4000, HV_ACC_READ, 0, leaf_pa, 0);
        expect("w76c kernel wc invalidated by remote kernel VA TLBI", &cpu, kva1, HV_ACC_READ, 1, leaf_pa, 0);
        checks += 3;
        if (cpu.pc_state->wc_gen[0] != g0_0 || cpu.pc_state->wc_gen[1] != g1_0 + 1) {
            printf("  FAIL Wave 76C remote kernel VA TLBI gen mismatch\n");
            failures++;
        }
        if (m.stats.wc_hits <= uh0) {
            printf("  FAIL Wave 76C remote kernel VA TLBI invalidated user WalkCache\n");
            failures++;
        }
        if (m.stats.wc_misses <= km0) {
            printf("  FAIL Wave 76C remote kernel VA TLBI did not invalidate kernel WalkCache\n");
            failures++;
        }
        /* Full hv_tlb_flush bumps both wc_gen[0] and wc_gen[1]. */
        g0_0 = cpu.pc_state->wc_gen[0], g1_0 = cpu.pc_state->wc_gen[1];
        hv_tlb_flush(&cpu);
        checks++;
        if (cpu.pc_state->wc_gen[0] != g0_0 + 1 || cpu.pc_state->wc_gen[1] != g1_0 + 1) {
            printf("  FAIL Wave 76C hv_tlb_flush did not bump both wc_gen[0..1]\n");
            failures++;
        }

        /* (c) shared_ttbr0 remote ASID drop returns 1 (no sync stall) and clears shared_ttbr0;
           TLBI ASIDE1IS runs lock-free through hv_fast_el_helper. */
        cpu.ttbr0_el1 = tt_a;
        hv_tlb_flush(&cpu);
        hv_mmu_access(&cpu, sh_va, HV_ACC_READ, 0, &pa);
        hv_tlb_switch_user(&cpu, tt_a, 0); /* ProcA -> dummy TTBR0: holds shared_ttbr0 = tt_a */
        checks += 2;
        if (cpu.pc_state->shared_ttbr0 != tt_a) {
            printf("  FAIL Wave 76C A->dummy did not record shared_ttbr0\n");
            failures++;
        }
        int r_st = hv_tlbi_drop_remote_asid(&cpu, 30);
        if (r_st != 1 || cpu.pc_state->shared_ttbr0 != 0) {
            printf("  FAIL Wave 76C remote ASID drop on shared_ttbr0: r=%d shared_ttbr0=%llx\n",
                   r_st, (unsigned long long)cpu.pc_state->shared_ttbr0);
            failures++;
        }
        /* Leaving dummy for B must now drop the held shared entry rather than keeping it. */
        hv_tlb_switch_user(&cpu, 0, tt_b);
        checks++;
        if (!hv_tlb_is_none(hv_tlb_ent(&cpu, (uint32_t)(sh_va >> 14) & (HV_TLB_SIZE - 1), 0)->tag)) {
            printf("  FAIL Wave 76C dummy->B kept shared entry after remote ASID drop cleared shared_ttbr0\n");
            failures++;
        }
        /* Test hv_fast_el_helper on TLBI ASIDE1IS (op1=0, crn=8, crm=3, op2=2) across 2 vCPUs. */
        {
            static HvCpu peer;
            hv_cpu_reset_index(&peer, &m, 1);
            peer.sctlr_el1 = cpu.sctlr_el1;
            peer.mair_el1 = cpu.mair_el1;
            peer.tcr_el1 = cpu.tcr_el1;
            peer.ttbr0_el1 = tt_a;
            hv_ijc_switch(&peer);
            hv_mmu_access(&peer, sh_va, HV_ACC_READ, 0, &pa);
            hv_tlb_switch_user(&peer, tt_a, 0); /* peer on dummy TTBR0 with shared_ttbr0 == tt_a */
            cpu.ttbr0_el1 = tt_b;
            cpu.el = 1;
            cpu.helper_ret = 0x12340ull;
            cpu.asid_cid[30] = 77;
            HvHelperInfo hi = {.pc = kva0, .insn = 0xd5088340u, .op = HV_OP_SYS}; /* tlbi aside1is, x0 */
            uint64_t fret = hv_fast_el_helper(&cpu, &hi, 30ull << 48);
            checks += 4;
            if (fret != cpu.helper_ret) {
                printf("  FAIL Wave 76C hv_fast_el_helper TLBI ASIDE1IS fell back: ret=%llx\n", (unsigned long long)fret);
                failures++;
            }
            if (peer.pc_state->shared_ttbr0 != 0) {
                printf("  FAIL Wave 76C fast TLBI ASIDE1IS left peer shared_ttbr0 live\n");
                failures++;
            }
            if (peer.asid_cid[30] != 0 || cpu.asid_cid[30] != 0) {
                printf("  FAIL Wave 76C fast TLBI ASIDE1IS left asid_cid[30] live (local=%u peer=%u)\n",
                       cpu.asid_cid[30], peer.asid_cid[30]);
                failures++;
            }
            /* When peer IS currently running ASID 30, fast path must return 0 (fall back to sync). */
            peer.ttbr0_el1 = tt_a;
            if (hv_fast_el_helper(&cpu, &hi, 30ull << 48) != 0) {
                printf("  FAIL Wave 76C fast TLBI ASIDE1IS did not fall back when peer ran ASID 30\n");
                failures++;
            }
            peer.ttbr0_el1 = 0;
        }

        /* (d) 8-page (128 KB) L3 spatial prefill into empty slots only + 128 KB walks_elsewhere span. */
        {
            const uint64_t g128 = priv_base; /* 128 KB aligned, pages 0..7 mapped in r0a */
            cpu.ttbr0_el1 = tt_a;
            hv_tlb_flush(&cpu);
            uint32_t s5 = (uint32_t)((g128 + (5ull << 14)) >> 14) & (HV_TLB_SIZE - 1);
            const uint64_t sent_va = 0x200054000ull;
            hv_tlb_ent(&cpu, s5, 0)->tag = sent_va - HV_TLB_ADJ;
            hv_tlb_ent(&cpu, s5, 0)->addend = 0x5678;
            hv_tlb_refill(&cpu, g128, (1u << 9) | (0u << 1) | (7u << 3) | 1u);
            for (uint32_t k = 0; k < 8; k++) {
                uint64_t v = g128 + ((uint64_t)k << 14);
                uint64_t tag = hv_tlb_ent(&cpu, (uint32_t)(v >> 14) & (HV_TLB_SIZE - 1), 0)->tag;
                checks++;
                if (k == 5) {
                    if (hv_tlb_tag_va(tag) != sent_va) {
                        printf("  FAIL Wave 76C 8-page prefill evicted occupied slot 5\n");
                        failures++;
                    }
                } else if (!hv_tlb_is_rw(tag) || hv_tlb_tag_va(tag) != v) {
                    printf("  FAIL Wave 76C 8-page prefill missed neighbor %u: tag=%llx\n", k, (unsigned long long)tag);
                    failures++;
                }
            }
            /* Group-walk race check covers full 128 KB (page 7 races, page 8 passes). */
            HvPerCpu *pc0 = cpu.pc_state;
            uint32_t seq = __atomic_load_n(&pc0->walk_seq, __ATOMIC_SEQ_CST) & ~1u;
            pc0->walk_page[(seq >> 1) & 7] = (g128 & 0x00fffffffffe0000ull) | 1ull;
            __atomic_store_n(&pc0->walk_seq, seq + 1, __ATOMIC_SEQ_CST);
            int r7 = hv_tlbi_drop_remote_va(&cpu, g128 + (7ull << 14), 30);
            int r8 = hv_tlbi_drop_remote_va(&cpu, g128 + (8ull << 14), 30);
            __atomic_store_n(&pc0->walk_seq, seq + 2, __ATOMIC_SEQ_CST);
            checks += 2;
            if (r7 != 0 || r8 != 1) {
                printf("  FAIL Wave 76C 128 KB walks_elsewhere span: r7=%d (want 0) r8=%d (want 1)\n", r7, r8);
                failures++;
            }
        }

        m.stats_interval = 0;
        hv_knob[HV_K_WALKCACHE] = saved_wc;
        hv_knob[HV_K_SHAREDKEEP] = saved_sk;
        hv_knob[HV_K_WALKLOG] = saved_wl;
        hv_knob[HV_K_EL0WINDOW] = saved_ew;
    }

    /* Wave 64: dynamic sliding secondary EL0 heap window (HV_WIN2) — latching on >=64 GB UXN=1
       pages, ungrouped + grouped JIT execution, UXN=0 exclusion, TLBI range drop, and TTBR0 switch. */
    {
        int saved_win = hv_knob[HV_K_EL0WINDOW], saved_w2 = hv_knob[HV_K_WIN2];
        int saved_grp = hv_knob[HV_K_GROUPS], saved_cmp = hv_knob[HV_K_COMPACT];
        int saved_w2f = hv_knob[HV_K_WIN2FIRST];
        static HvMachine wm;
        static HvCpu wcpu;
        if (hv_machine_init(&wm, 4 << 20) != 0) {
            printf("  FAIL win2: hv_machine_init failed\n");
            failures++;
        } else {
            hv_knob[HV_K_EL0WINDOW] = 8;
            hv_knob[HV_K_WIN2] = 32;
            hv_knob[HV_K_GROUPS] = 1;
            hv_knob[HV_K_COMPACT] = 1;
            if (hv_window_reserve(&wm, 1) != 0 || hv_window_win2_shift() != 32) {
                printf("  FAIL win2: hv_window_reserve did not enable win2\n");
                failures++;
            } else {
                uint8_t *wmem = aligned_alloc(16384, PT_SIZE);
                uint8_t *saved_pt = pt;
                uint64_t saved_pt_next = pt_next;
                pt = wmem;
                pt_next = 0;
                memset(wmem, 0, PT_SIZE);
                hv_machine_add_ram(&wm, PT_PA, PT_SIZE, wmem, 0);
                hv_cpu_reset(&wcpu, &wm);

                /* Reserve code + data pages inside PT_PA after page tables (offset 1 MB). */
                uint64_t code_pa = PT_PA + (1u << 20);
                uint64_t data_pa = PT_PA + (1u << 20) + 0x4000;
                uint64_t exec_pa = PT_PA + (1u << 20) + 0x40000;
                uint64_t r0 = alloc_table();
                uint64_t r0_other = alloc_table();
                uint64_t code_va = 0x100000000ull; /* 4 GB: primary window */
                uint64_t hi_base = 0x7000000000ull; /* 448 GB: XNU xzone/libpas region */
                uint64_t exec_va = hi_base + 0x40000ull;
                map(r0, 14, 48, code_va, 3, code_pa | PAGE | AF | AP(1), 0);
                for (uint32_t i = 0; i < 10; i++)
                    map(r0, 14, 48, hi_base + (uint64_t)i * 0x4000ull, 3, (data_pa + (uint64_t)i * 0x4000ull) | PAGE | AF | AP(1) | UXN, 0);
                /* Executable (UXN=0) RW page inside the same 4 GB win2 bucket: must NEVER map into win2. */
                map(r0, 14, 48, exec_va, 3, exec_pa | PAGE | AF | AP(1), 0);

                /* EL0 test sequence: ungrouped STR/LDR on [x0], grouped STR/STR/LDR/LDR on [x1]. */
                uint32_t prog[] = {
                    0xf9000002u, /* str x2, [x0] */
                    0xf9400003u, /* ldr x3, [x0] */
                    0xf9000022u, /* str x2, [x1, #0] */
                    0xf9000424u, /* str x4, [x1, #8] */
                    0xf9400025u, /* ldr x5, [x1, #0] */
                    0xf9400426u, /* ldr x6, [x1, #8] */
                    0xd503201fu, /* nop (stop_pc) */
                };
                memcpy(wmem + (code_pa - PT_PA), prog, sizeof prog);

                uint64_t tt_a = (7ull << 48) | r0;
                uint64_t tt_b = (8ull << 48) | r0_other;
                wcpu.sctlr_el1 |= 1;
                wcpu.mair_el1 = 0x00ff;
                wcpu.tcr_el1 = 16 | 2u << 14 | 25u << 16 | 1u << 30 | 5ull << 32;
                wcpu.ttbr0_el1 = tt_a;
                hv_window_switch(&wcpu, 0, tt_a, 1, 0, 0, NULL, 0);
                wm.stats_interval = 1;

                /* Trigger 8 UXN=1 refills in hi_base's 4 GB bucket -> win2 latches. */
                for (uint32_t i = 0; i < 8; i++)
                    hv_tlb_refill(&wcpu, hi_base + (uint64_t)i * 0x4000ull, (1u << 9) | (0u << 1) | (7u << 3) | 1u);
                checks += 3;
                if (wcpu.win2_tag != (hi_base >> 32) || wcpu.win2_base == 0) {
                    printf("  FAIL win2 did not latch after 8 hi refills: tag=%llx base=%llx\n",
                           (unsigned long long)wcpu.win2_tag, (unsigned long long)wcpu.win2_base);
                    failures++;
                }
                if (wm.stats.win2_latches != 1) {
                    printf("  FAIL win2_latches=%llu want 1\n", (unsigned long long)wm.stats.win2_latches);
                    failures++;
                }

                static uint8_t alt_stk[65536];
                stack_t ss = {.ss_sp = alt_stk, .ss_size = sizeof alt_stk, .ss_flags = 0}, old_ss;
                sigaltstack(&ss, &old_ss);
                struct sigaction sa = {.sa_sigaction = win2_sig_handler, .sa_flags = SA_SIGINFO | SA_ONSTACK};
                struct sigaction old_bus, old_segv;
                win2_sig_m = &wm;
                sigaction(SIGBUS, &sa, &old_bus);
                sigaction(SIGSEGV, &sa, &old_segv);

                /* Run EL0 JIT code on UXN=1 pages (ungrouped x0 + grouped x1) -> must fault into win2. */
                wm.stop_pc = code_va + 6 * 4;
                wcpu.el = 0;
                wcpu.pc = code_va;
                wcpu.x[0] = hi_base;
                wcpu.x[1] = hi_base + 0x4000ull;
                wcpu.x[2] = 0x1122334455667788ull;
                wcpu.x[4] = 0xaabbccddeeff0011ull;
                hv_run(&wcpu);
                uint64_t w2m_after_data = wm.stats.win2_maps;
                checks += 3;
                if (wcpu.x[3] != wcpu.x[2] || wcpu.x[5] != wcpu.x[2] || wcpu.x[6] != wcpu.x[4]) {
                    printf("  FAIL win2 JIT read/write mismatch: x3=%llx x5=%llx x6=%llx\n",
                           (unsigned long long)wcpu.x[3], (unsigned long long)wcpu.x[5], (unsigned long long)wcpu.x[6]);
                    failures++;
                }
                if (w2m_after_data == 0) {
                    printf("  FAIL win2 did not map UXN=1 data pages via signal handler\n");
                    failures++;
                }
                /* Verify hv_window_try_drop_fast sees the mapped win2 page and drop_range_asid removes it. */
                if (hv_window_try_drop_fast(&wcpu, hi_base, 16384, 7) != 0) {
                    printf("  FAIL hv_window_try_drop_fast missed mapped win2 page\n");
                    failures++;
                }
                hv_window_drop_range_asid(&wcpu, hi_base, 16384, 7);
                checks++;
                if (hv_window_try_drop_fast(&wcpu, hi_base, 16384, 7) != 1) {
                    printf("  FAIL hv_window_drop_range_asid left win2 page mapped\n");
                    failures++;
                }

                /* Executable (UXN=0) page in the same win2 bucket must NOT map into win2 (falls back to SW TLB). */
                wcpu.pc = code_va;
                wcpu.x[0] = exec_va;
                wcpu.x[1] = exec_va + 0x10ull;
                wcpu.x[2] = 0xdeadbeefcafebabeull;
                wcpu.x[4] = 0x0123456789abcdefull;
                wcpu.x[3] = wcpu.x[5] = wcpu.x[6] = 0;
                hv_run(&wcpu);
                checks += 2;
                if (wcpu.x[3] != wcpu.x[2] || wcpu.x[5] != wcpu.x[2] || wcpu.x[6] != wcpu.x[4]) {
                    printf("  FAIL win2 UXN=0 fallback read/write mismatch\n");
                    failures++;
                }
                if (wm.stats.win2_maps != w2m_after_data) {
                    printf("  FAIL win2 mapped an executable (UXN=0) page!\n");
                    failures++;
                }

                /* Dummy TTBR0 clears cpu->win2_tag; switching back to tt_a restores it on pool hit. */
                hv_window_switch_fast(&wcpu, 0, 0);
                checks += 3;
                if (wcpu.win2_tag != ~0ull || wcpu.win2_base != 0) {
                    printf("  FAIL dummy TTBR0 left win2_tag=%llx live\n", (unsigned long long)wcpu.win2_tag);
                    failures++;
                }
                hv_window_switch_fast(&wcpu, tt_a, 1);
                if (wcpu.win2_tag != (hi_base >> 32) || wcpu.win2_base == 0) {
                    printf("  FAIL pool hit did not restore win2_tag=%llx\n", (unsigned long long)wcpu.win2_tag);
                    failures++;
                }
                /* Switching to unlatched process tt_b must clear cpu->win2_tag. */
                hv_window_switch(&wcpu, tt_a, tt_b, 1, 0, 0, NULL, 0);
                if (wcpu.win2_tag != ~0ull) {
                    printf("  FAIL switch to fresh tt_b leaked win2_tag=%llx\n", (unsigned long long)wcpu.win2_tag);
                    failures++;
                }

                /* Wave 65: hv_tlb_flush_user_switch preserves warm other-ASID windows (tt_a) and
                   drops stale-ASID windows (same ASID, different TTBR0); multi-page try_drop_fast. */
                {
                    wcpu.ttbr0_el1 = tt_b;
                    /* Re-map hi_base+0x4000 in tt_a is still live; switch-flush under tt_b (ASID 8) must keep tt_a (ASID 7) warm. */
                    hv_tlb_flush_user_switch(&wcpu);
                    checks += 3;
                    if (hv_window_try_drop_fast(&wcpu, hi_base + 0x4000ull, 4 * 16384, 7) != 0) {
                        printf("  FAIL hv_tlb_flush_user_switch dropped warm other-ASID window tt_a\n");
                        failures++;
                    }
                    /* Unmapped 4-page range inside primary window must pass try_drop_fast (returns 1). */
                    if (hv_window_try_drop_fast(&wcpu, 0x100400000ull, 4 * 16384, 7) != 1) {
                        printf("  FAIL hv_window_try_drop_fast rejected unmapped 4-page range in win1\n");
                        failures++;
                    }
                    /* Stale ASID reuse: same ASID 7 with a new root must drop tt_a's window. */
                    wcpu.ttbr0_el1 = (7ull << 48) | r0_other;
                    hv_tlb_flush_user_switch(&wcpu);
                    if (hv_window_try_drop_fast(&wcpu, hi_base + 0x4000ull, 16384, 7) != 1) {
                        printf("  FAIL hv_tlb_flush_user_switch did not drop stale-ASID window\n");
                        failures++;
                    }
                    wcpu.ttbr0_el1 = tt_a;
                    hv_window_switch(&wcpu, 0, tt_a, 1, 0, 0, NULL, 0);
                }

                /* Wave 65: 2-way L1d PIC + leaf inlining with MRS TPIDRRO_EL0 + DC ZVA in win2. */
                {
                    uint64_t pcode_pa = PT_PA + (1u << 20) + 0x60000ull;
                    uint64_t pcode_va = 0x100040000ull;
                    map(r0, 14, 48, pcode_va, 3, pcode_pa | PAGE | AF | AP(1), 0);
                    /* Leaf at +0x40: mrs x0, tpidrro_el0; add x0, x0, #1; ret
                       Callee A at +0x50: add x10, x10, #3; ret
                       Callee B at +0x58: add x10, x10, #7; ret
                       Caller at +0x00:
                         bl +0x40 (leaf with MRS TPIDRRO_EL0)
                         blr x11 (bimorphic PIC target A/B)
                         blr x12 (bimorphic PIC target B/A)
                         dc zva, x13 (in win2)
                         nop (stop_pc) */
                    uint32_t pcode[32] = {0};
                    pcode[0] = 0x94000010u; /* bl +0x40 */
                    pcode[1] = 0xd63f0160u; /* blr x11 */
                    pcode[2] = 0xd63f0180u; /* blr x12 */
                    pcode[3] = 0xd50b742du; /* dc zva, x13 */
                    pcode[4] = 0xd503201fu; /* nop */
                    pcode[16] = 0xd53bd060u; /* mrs x0, tpidrro_el0 */
                    pcode[17] = 0x91000400u; /* add x0, x0, #1 */
                    pcode[18] = 0xd65f03c0u; /* ret */
                    pcode[20] = 0x91000d4au; /* add x10, x10, #3 */
                    pcode[21] = 0xd65f03c0u; /* ret */
                    pcode[22] = 0x91001d4au; /* add x10, x10, #7 */
                    pcode[23] = 0xd65f03c0u; /* ret */
                    memcpy(wmem + (pcode_pa - PT_PA), pcode, sizeof pcode);
                    /* Pre-fill target 64-byte line with 0xff to confirm dc zva zeroes it. */
                    memset(wmem + (data_pa - PT_PA) + 0x8000, 0xff, 64);
                    wcpu.sctlr_el1 |= 1ull << 14; /* SCTLR.DZE = 1 for EL0 DC ZVA */
                    wcpu.tpidrro_el0 = 0x42420000ull;
                    wcpu.el = 0;
                    wcpu.x[10] = 0;
                    wm.stop_pc = pcode_va + 4 * 4;
                    /* Run twice with swapped x11/x12 so the same BLR site exercises both PIC ways. */
                    for (int iter = 0; iter < 2; iter++) {
                        wcpu.pc = pcode_va;
                        wcpu.x[11] = pcode_va + (iter == 0 ? 20 * 4 : 22 * 4);
                        wcpu.x[12] = pcode_va + (iter == 0 ? 22 * 4 : 20 * 4);
                        wcpu.x[13] = hi_base + 0x8000ull;
                        hv_run(&wcpu);
                    }
                    checks += 3;
                    if (wcpu.x[0] != 0x42420001ull) {
                        printf("  FAIL leaf-inlined MRS TPIDRRO_EL0 got x0=%llx\n", (unsigned long long)wcpu.x[0]);
                        failures++;
                    }
                    if (wcpu.x[10] != 20) {
                        printf("  FAIL 2-way PIC + BL/RET RSB got x10=%llu want 20\n", (unsigned long long)wcpu.x[10]);
                        failures++;
                    }
                    uint64_t zchk = 0;
                    memcpy(&zchk, wmem + (data_pa - PT_PA) + 0x8000, 8);
                    if (zchk != 0) {
                        printf("  FAIL win2 DC ZVA did not zero target line (%llx)\n", (unsigned long long)zchk);
                        failures++;
                    }

                    /* Wave 66: unconditional backward B loop (inlined with hoisted exit_req check). */
                    uint32_t bcode[8] = {
                        0xb4000080u, /* cbz x0, +16 (exit at insn 4) */
                        0xd1000400u, /* sub x0, x0, #1 */
                        0x91000c21u, /* add x1, x1, #3 */
                        0x17fffffdu, /* b -12 (back to insn 0) */
                        0xd503201fu, /* nop (stop_pc) */
                    };
                    uint64_t bcode_pa = PT_PA + (1u << 20) + 0x64000ull;
                    uint64_t bcode_va = 0x100044000ull;
                    map(r0, 14, 48, bcode_va, 3, bcode_pa | PAGE | AF | AP(1), 0);
                    memcpy(wmem + (bcode_pa - PT_PA), bcode, sizeof bcode);
                    wcpu.pc = bcode_va;
                    wcpu.x[0] = 100;
                    wcpu.x[1] = 0;
                    wm.stop_pc = bcode_va + 4 * 4;
                    hv_run(&wcpu);
                    checks++;
                    if (wcpu.x[0] != 0 || wcpu.x[1] != 300) {
                        printf("  FAIL unconditional backward B loop got x0=%llu x1=%llu want 0, 300\n",
                               (unsigned long long)wcpu.x[0], (unsigned long long)wcpu.x[1]);
                        failures++;
                    }

                    /* Wave 67: multi-object HV_WIN2 (g->has_slot), grouped LDAR/STLR, and computed-goto BR xN. */
                    uint64_t g67_pa = PT_PA + (1u << 20) + 0x68000ull;
                    uint64_t g67_va = 0x100048000ull;
                    map(r0, 14, 48, g67_va, 3, g67_pa | PAGE | AF | AP(1), 0);
                    uint32_t g67_code[16] = {
                        0xf9000004u, /* str x4, [x0, #0]       (group 0 in win2) */
                        0xf9000025u, /* str x5, [x1, #0]       (group 1 in win2, spills group 0 to gaddend) */
                        0xf9400006u, /* ldr x6, [x0, #0]       (reloads group 0 from gaddend) */
                        0xc89ffc26u, /* stlr x6, [x1]          (grouped ordered store in win2) */
                        0xc8dffc27u, /* ldar x7, [x1]          (grouped ordered load in win2) */
                        0xf9400408u, /* ldr x8, [x0, #8]       (group 0) */
                        0xf8637849u, /* ldr x9, [x2, x3, lsl #3] (computed-goto table load) */
                        0xd61f0120u, /* br x9                  (bypasses 2-way PIC -> 2-way IJC) */
                        0xd2800f4au, /* mov x10, #0x7a (target at +32) */
                        0xd503201fu, /* nop (stop_pc at +36) */
                    };
                    memcpy(wmem + (g67_pa - PT_PA), g67_code, sizeof g67_code);
                    uint64_t obj0_va = 0x7000000000ull + 0x100ull;
                    uint64_t obj1_va = 0x7000000000ull + 0x200ull;
                    uint64_t jtab_va = 0x7000000000ull + 0x300ull;
                    uint64_t v_init = 0x55aa112233445566ull;
                    uint64_t jt_ent = g67_va + 8 * 4;
                    memcpy(wmem + (data_pa - PT_PA) + 0x108, &v_init, 8);
                    memcpy(wmem + (data_pa - PT_PA) + 0x308, &jt_ent, 8);
                    wcpu.pc = g67_va;
                    wcpu.x[0] = obj0_va;
                    wcpu.x[1] = obj1_va;
                    wcpu.x[2] = jtab_va;
                    wcpu.x[3] = 1;
                    wcpu.x[4] = 0x123456789abcdef0ull;
                    wcpu.x[5] = 0x0fedcba987654321ull;
                    wcpu.x[6] = wcpu.x[7] = wcpu.x[8] = wcpu.x[10] = 0;
                    wm.stop_pc = g67_va + 9 * 4;
                    hv_run(&wcpu);
                    checks++;
                    if (wcpu.x[6] != 0x123456789abcdef0ull || wcpu.x[7] != 0x123456789abcdef0ull ||
                        wcpu.x[8] != v_init || wcpu.x[10] != 0x7a) {
                        printf("  FAIL Wave 67 multi-obj win2/LDAR/computed-goto got x6=%llx x7=%llx x8=%llx x10=%llx\n",
                               (unsigned long long)wcpu.x[6], (unsigned long long)wcpu.x[7],
                               (unsigned long long)wcpu.x[8], (unsigned long long)wcpu.x[10]);
                        failures++;
                    }
                }

                /* Zero-NEON-save SIMD hv_fast_slow_mem: page-crossing STP/LDP Q and code-page non-code-chunk STR/LDR Q
                   must complete without falling back to hv_mem_emulate (stat_slow_mem == 0) and preserve other Q regs. */
                {
                    hv_knob[HV_K_EL0WINDOW] = 0;
                    hv_flush_blocks(&wm);
                    uint64_t scode_pa = PT_PA + (1u << 20) + 0x80000ull;
                    uint64_t sdata_pa = PT_PA + (1u << 20) + 0x84000ull; /* 2 contiguous pages */
                    uint64_t scode_va = 0x200000000ull;
                    uint64_t sdata_va = 0x200004000ull;
                    map(r0, 14, 48, scode_va, 3, scode_pa | PAGE | AF | AP(1), 0);
                    map(r0, 14, 48, sdata_va, 3, sdata_pa | PAGE | AF | AP(1) | UXN, 0);
                    map(r0, 14, 48, sdata_va + 0x4000, 3, (sdata_pa + 0x4000) | PAGE | AF | AP(1) | UXN, 0);
                    uint32_t sprog[] = {
                        0xad000400u, /* stp q0, q1, [x0] (page-crossing 32B) */
                        0xad400c02u, /* ldp q2, q3, [x0] (page-crossing 32B) */
                        0x3d800020u, /* str q0, [x1] (non-code chunk of code-protected page) */
                        0x3dc00024u, /* ldr q4, [x1] */
                        0xd503201fu, /* nop (stop_pc) */
                    };
                    memcpy(wmem + (scode_pa - PT_PA), sprog, sizeof sprog);
                    wcpu.ttbr0_el1 = tt_a;
                    hv_tlb_flush(&wcpu);
                    wcpu.cpacr_el1 = 3ull << 20; /* FPEN = 11: enable EL0/EL1 FP/SIMD */
                    /* Protect sdata_pa page 0 as a code page with only chunk 0 holding code (chunk 4 is data). */
                    HvRam *wram = hv_ram_lookup(&wm, sdata_pa);
                    uint64_t spg0 = (sdata_pa - wram->pa) >> HV_TLB_PAGE_BITS;
                    wram->code_pages[spg0] = 1;
                    wram->code_sub[spg0] = 1ull;
                    wm.stat_slow_mem = 0;
                    wm.stop_pc = scode_va + 4 * 4;
                    wcpu.el = 0;
                    wcpu.pc = scode_va;
                    wcpu.x[0] = sdata_va + 0x3ff0ull; /* crosses from page 0 into page 1 */
                    wcpu.x[1] = sdata_va + 0x400ull;  /* chunk 4 (not in code_sub) on code-protected page 0 */
                    wcpu.v[0] = ((__uint128_t)0x0123456789abcdefull << 64) | 0xfedcba9876543210ull;
                    wcpu.v[1] = ((__uint128_t)0x1111222233334444ull << 64) | 0x5555666677778888ull;
                    wcpu.v[2] = wcpu.v[3] = wcpu.v[4] = 0;
                    wcpu.v[5] = ((__uint128_t)0xdeadbeefcafebabeull << 64) | 0x0badf00d12345678ull;
                    hv_run(&wcpu);
                    checks += 3;
                    if (wcpu.v[2] != wcpu.v[0] || wcpu.v[3] != wcpu.v[1] || wcpu.v[4] != wcpu.v[0]) {
                        printf("  FAIL SIMD hv_fast_slow_mem load/store data mismatch\n");
                        failures++;
                    }
                    if (wcpu.v[5] != (((__uint128_t)0xdeadbeefcafebabeull << 64) | 0x0badf00d12345678ull)) {
                        printf("  FAIL SIMD hv_fast_slow_mem clobbered unrelated q5\n");
                        failures++;
                    }
                    if (wm.stat_slow_mem != 0) {
                        printf("  FAIL SIMD hv_fast_slow_mem fell back to hv_mem_emulate (%llu times)\n",
                               (unsigned long long)wm.stat_slow_mem);
                        failures++;
                    }
                    wram->code_pages[spg0] = 0;
                    wram->code_sub[spg0] = 0;
                }

                /* Wave 68E: HV_EL1_WINDOW (single global TTBR1 kernel direct RAM window):
                   verifies latching on EL1 refills, grouped/ungrouped kernel loads/stores,
                   PAN safety (AP[1]==1 EL0-accessible kernel VA MUST stay unmapped in kwin and
                   trigger a data abort under PAN=1 while AP[1]==0 succeeds via kwin), and
                   kernel TLBI VAE1 invalidation coherency. */
                {
                    int saved_kw = hv_knob[HV_K_EL1WINDOW];
                    hv_knob[HV_K_EL0WINDOW] = 0;
                    hv_knob[HV_K_EL1WINDOW] = 31; /* 2 GB TTBR1 kernel window */
                    hv_window_pool_free(&wm);
                    hv_flush_blocks(&wm);
                    if (hv_window_reserve(&wm, 1) != 0 || !wm.kwin) {
                        printf("  FAIL Wave 68E kwin: hv_window_reserve failed\n");
                        failures++;
                    } else {
                        hv_window_attach(&wcpu);
                        uint64_t r1 = alloc_table();
                        uint64_t kcode_pa = PT_PA + (1u << 20) + 0x90000ull;
                        uint64_t kdata_pa = PT_PA + (1u << 20) + 0x94000ull;
                        uint64_t kpan_pa  = PT_PA + (1u << 20) + 0x98000ull;
                        uint64_t kvec_pa  = PT_PA + (1u << 20) + 0x9c000ull;
                        uint64_t kcode_va = 0xfffffe0000100000ull;
                        uint64_t kdata_va = 0xfffffe0000104000ull;
                        uint64_t kpan_va  = 0xfffffe0000108000ull;
                        uint64_t kvec_va  = 0xfffffe000010c000ull;
                        /* AP(0) = EL1 RW, EL0 none (!el0_acc -> maps in kwin).
                           AP(1) = EL1 RW, EL0 RW (el0_acc=1 -> MUST stay unmapped in kwin for PAN safety!). */
                        map(r1, 14, 48, kcode_va, 3, kcode_pa | PAGE | AF | AP(0), 0);
                        map(r1, 14, 48, kdata_va, 3, kdata_pa | PAGE | AF | AP(0), 0);
                        map(r1, 14, 48, kpan_va,  3, kpan_pa  | PAGE | AF | AP(1), 0);
                        map(r1, 14, 48, kvec_va,  3, kvec_pa  | PAGE | AF | AP(0), 0);
                        /* Also map 8 extra AP(0) pages in the same 2 GB bucket to trigger kwin latch (cand_cnt >= 8). */
                        for (int p = 0; p < 8; p++) {
                            uint64_t pva = 0xfffffe0000110000ull + (uint64_t)p * 0x4000ull;
                            map(r1, 14, 48, pva, 3, kdata_pa | PAGE | AF | AP(0), 0);
                        }
                        wcpu.ttbr1_el1 = r1;
                        uint64_t saved_tcr = wcpu.tcr_el1;
                        wcpu.tcr_el1 = (wcpu.tcr_el1 & ~(63ull << 16)) | (16ull << 16); /* T1SZ = 16 (48-bit TTBR1) */
                        wcpu.vbar_el1 = kvec_va;
                        wcpu.el = 1;
                        wcpu.spsel = 1;
                        wcpu.pstate_extra = 0;
                        hv_tlb_flush(&wcpu);
                        /* Trigger 8 EL1 refills in 0xfffffe00_00000000 bucket to latch kwin. */
                        for (int p = 0; p < 8; p++)
                            hv_tlb_refill(&wcpu, 0xfffffe0000110000ull + (uint64_t)p * 0x4000ull, (1u << 1));
                        checks++;
                        if (wcpu.kwin_tag != (kdata_va >> 31)) {
                            printf("  FAIL Wave 68E kwin did not latch (kwin_tag=%llx want %llx)\n",
                                   (unsigned long long)wcpu.kwin_tag, (unsigned long long)(kdata_va >> 31));
                            failures++;
                        }
                        /* Run EL1 grouped + ungrouped kernel stores/loads through kwin (PAN=1). */
                        uint32_t kprog[] = {
                            0xf9000002u, /* str x2, [x0, #0]  (grouped kwin store) */
                            0xf9000403u, /* str x3, [x0, #8]  (grouped kwin store) */
                            0xf9400004u, /* ldr x4, [x0, #0]  (grouped kwin load) */
                            0xf9400405u, /* ldr x5, [x0, #8]  (grouped kwin load) */
                            0xd503201fu, /* nop (stop_pc) */
                        };
                        memcpy(wmem + (kcode_pa - PT_PA), kprog, sizeof kprog);
                        wcpu.pstate_extra = HV_PSTATE_PAN;
                        wcpu.pc = kcode_va;
                        wcpu.x[0] = kdata_va;
                        wcpu.x[2] = 0x1122334455667788ull;
                        wcpu.x[3] = 0x99aabbccddeeff00ull;
                        wcpu.x[4] = wcpu.x[5] = 0;
                        wm.stats_interval = 1;
                        wm.stats.kwin_maps = 0;
                        wm.stop_pc = kcode_va + 4 * 4;
                        hv_run(&wcpu);
                        checks += 2;
                        if (wcpu.x[4] != wcpu.x[2] || wcpu.x[5] != wcpu.x[3]) {
                            printf("  FAIL Wave 68E kwin EL1 grouped load/store mismatch (%llx, %llx)\n",
                                   (unsigned long long)wcpu.x[4], (unsigned long long)wcpu.x[5]);
                            failures++;
                        }
                        if (wm.stats.kwin_maps == 0) {
                            printf("  FAIL Wave 68E kwin_maps stayed 0\n");
                            failures++;
                        }
                        /* Remap kdata_va to a fresh zeroed PA and issue TLBI VAE1; kwin MUST drop the old mapping! */
                        uint64_t kdata2_pa = PT_PA + (1u << 20) + 0xa0000ull;
                        uint64_t new_val = 0xfeedfacecafebeefull;
                        memcpy(wmem + (kdata2_pa - PT_PA), &new_val, 8);
                        map(r1, 14, 48, kdata_va, 3, kdata2_pa | PAGE | AF | AP(0), 0);
                        hv_tlb_flush_va_page(&wcpu, kdata_va, -1);
                        uint32_t kread_prog[] = {
                            0xf9400006u, /* ldr x6, [x0] */
                            0xd503201fu, /* nop (stop_pc) */
                        };
                        memcpy(wmem + (kcode_pa - PT_PA) + 0x100, kread_prog, sizeof kread_prog);
                        wcpu.pc = kcode_va + 0x100;
                        wcpu.x[0] = kdata_va;
                        wcpu.x[6] = 0;
                        wm.stop_pc = kcode_va + 0x104;
                        hv_run(&wcpu);
                        checks++;
                        if (wcpu.x[6] != new_val) {
                            printf("  FAIL Wave 68E kwin stale mapping after TLBI VAE1 (got %llx want %llx)\n",
                                   (unsigned long long)wcpu.x[6], (unsigned long long)new_val);
                            failures++;
                        }
                        /* PAN safety test: access kpan_va (AP[1]==1) at EL1 with PAN=0 first (must NOT map into kwin),
                           then access kpan_va with PAN=1 (MUST raise Synchronous Data Abort at VBAR+0x200!). */
                        uint64_t pan_val = 0xabcdef0123456789ull;
                        memcpy(wmem + (kpan_pa - PT_PA), &pan_val, 8);
                        uint32_t kvec_nop = 0xd503201fu;
                        memcpy(wmem + (kvec_pa - PT_PA) + 0x200, &kvec_nop, 4);
                        wcpu.pstate_extra = 0; /* PAN=0: allowed via SW-TLB fallback, NOT mapped in kwin */
                        wcpu.pc = kcode_va + 0x100;
                        wcpu.x[0] = kpan_va;
                        wcpu.x[6] = 0;
                        wm.stop_pc = kcode_va + 0x104;
                        hv_run(&wcpu);
                        checks++;
                        if (wcpu.x[6] != pan_val) {
                            printf("  FAIL Wave 68E PAN=0 AP[1]==1 read got %llx want %llx\n",
                                   (unsigned long long)wcpu.x[6], (unsigned long long)pan_val);
                            failures++;
                        }
                        wcpu.pstate_extra = HV_PSTATE_PAN; /* PAN=1: MUST fault to kvec_va + 0x200! */
                        wcpu.pc = kcode_va + 0x100;
                        wcpu.x[0] = kpan_va;
                        wcpu.x[6] = 0;
                        wm.stop_pc = kvec_va + 0x200;
                        hv_run(&wcpu);
                        checks++;
                        if (wcpu.pc != kvec_va + 0x200 || ((wcpu.esr_el1 >> 26) & 0x3f) != 0x25u) {
                            printf("  FAIL Wave 68E PAN=1 did not fault on AP[1]==1 page (pc=%llx esr=%llx)\n",
                                   (unsigned long long)wcpu.pc, (unsigned long long)wcpu.esr_el1);
                            failures++;
                        }
                        /* Regression: 5 overlapping EL1 groups where the 5th (ADRP out-of-kwin const-VA) drops
                           to SW-TLB (gwin==0) must NOT reuse/clobber group 0's gaddend[0]. */
                        uint64_t kout0_va = 0xfffffe0100100000ull; /* 4 GB above kwin (different 2 GB bucket) */
                        uint64_t kout4_va = 0xfffffe0080100000ull; /* +2 GB from kcode_va via ADRP (different 2 GB bucket) */
                        map(r1, 14, 48, kout0_va, 3, kdata2_pa | PAGE | AF | AP(0), 0);
                        map(r1, 14, 48, kout4_va, 3, kpan_pa   | PAGE | AF | AP(0), 0);
                        *(uint64_t *)(wmem + (kdata2_pa - PT_PA) + 8) = 0x1111222233334444ull;
                        *(uint64_t *)(wmem + (kpan_pa - PT_PA) + 8)   = 0x5555666677778888ull;
                        uint32_t kprog5[] = {
                            0xf940000au, /* ldr x10, [x0, #0]  (group 0 -> slot 0, out-of-kwin SW-TLB) */
                            0xf940002bu, /* ldr x11, [x1, #0]  (group 1 -> slot 1) */
                            0xf940004cu, /* ldr x12, [x2, #0]  (group 2 -> slot 2) */
                            0xf940006du, /* ldr x13, [x3, #0]  (group 3 -> slot 3) */
                            0x90400004u, /* adrp x4, +0x80000000 (kout4_va: const VA outside kwin) */
                            0xf940008eu, /* ldr x14, [x4, #0]  (5th overlapping group: gwin==0, no slot) */
                            0xf940048fu, /* ldr x15, [x4, #8]  */
                            0xf9400470u, /* ldr x16, [x3, #8]  */
                            0xf9400451u, /* ldr x17, [x2, #8]  */
                            0xf9400432u, /* ldr x18, [x1, #8]  */
                            0xf9400413u, /* ldr x19, [x0, #8]  (reads gaddend[0]: must NOT be clobbered by x4) */
                            0xd503201fu, /* nop (stop_pc) */
                        };
                        memcpy(wmem + (kcode_pa - PT_PA) + 0x200, kprog5, sizeof kprog5);
                        hv_flush_blocks(&wm);
                        wcpu.pstate_extra = HV_PSTATE_PAN;
                        wcpu.pc = kcode_va + 0x200;
                        wcpu.x[0] = kout0_va;
                        wcpu.x[1] = kdata_va;
                        wcpu.x[2] = kdata_va;
                        wcpu.x[3] = kdata_va;
                        wcpu.x[10] = wcpu.x[14] = wcpu.x[15] = wcpu.x[19] = 0;
                        wm.stop_pc = kcode_va + 0x200 + 11 * 4;
                        hv_run(&wcpu);
                        checks++;
                        if (wcpu.x[10] != new_val || wcpu.x[19] != 0x1111222233334444ull ||
                            wcpu.x[14] != pan_val || wcpu.x[15] != 0x5555666677778888ull) {
                            printf("  FAIL EL1 5-group gaddend slot clobber: x10=%llx x19=%llx x14=%llx x15=%llx\n",
                                   (unsigned long long)wcpu.x[10], (unsigned long long)wcpu.x[19],
                                   (unsigned long long)wcpu.x[14], (unsigned long long)wcpu.x[15]);
                            failures++;
                        }
                        /* Wave 70D: hv_kwindow_reset_latch must clear kwin so a TTBR1 switch re-latches cleanly. */
                        hv_kwindow_reset_latch(&wcpu);
                        wcpu.tcr_el1 = saved_tcr;
                        checks++;
                        if (wcpu.kwin_tag != ~0ull || wcpu.kwin_base != 0) {
                            printf("  FAIL Wave 70D hv_kwindow_reset_latch did not clear kwin_tag/base\n");
                            failures++;
                        }
                        wm.stats_interval = 0;
                    }
                    hv_knob[HV_K_EL1WINDOW] = saved_kw;
                }

                /* Wave 70A/70B: HV_EL0_WINDOW=2 (2 GB [4,6 GB) per-process pool + global 8 GB RO m->swin [6,14 GB))
                   and HV_EL0_WINDOW=4 (4 GB [4,8 GB)). Verifies:
                   1) Shared L2 chunk across 2 distinct real TTBR0s confirms m->swin and maps RO pages (swin_maps > 0).
                   2) Process C with a private L2 at 6 GB is detached to HV_WINDOW_DUMMY_BASE and reads its OWN page
                      (zero cross-process data leak!), while still running win1 at full speed.
                   3) Writable CoW pages in [6,14 GB) never enter m->swin and read/write cleanly via SW-TLB.
                   4) TLBI VAE1 drops mapped pages from m->swin so remapped RO data is immediately visible. */
                {
                    hv_knob[HV_K_EL0WINDOW] = 2;
                    hv_knob[HV_K_WIN2] = 0;
                    hv_knob[HV_K_EL1WINDOW] = 0;
                    hv_window_pool_free(&wm);
                    hv_flush_blocks(&wm);
                    if (hv_window_reserve(&wm, 1) != 0 || !wm.swin || !wm.win_pool) {
                        printf("  FAIL Wave 70A HV_EL0_WINDOW=2 reserve failed\n");
                        failures++;
                    } else {
                        pt_next = 0; /* reclaim page-table arena below PT_PA + 1 MB */
                        uint64_t sw_va_ro  = 0x180004000ull; /* 6 GB + 16 KB (pure-RO chunk 0) */
                        uint64_t sw_va_rw  = 0x182008000ull; /* 6 GB + 32 MB + 32 KB (writable chunk 1) */
                        uint64_t sw_code_va = 0x100080000ull; /* 4 GB + 512 KB (in 2 GB win1) */
                        uint64_t sw_data_va = 0x100084000ull; /* 4 GB + 528 KB (in 2 GB win1) */
                        uint64_t sw_code_pa = PT_PA + (1u << 20) + 0xa8000ull;
                        uint64_t sw_data_pa = PT_PA + (1u << 20) + 0xac000ull;
                        uint64_t sw_ro_pa   = PT_PA + (1u << 20) + 0xb0000ull;
                        uint64_t sw_ro2_pa  = PT_PA + (1u << 20) + 0xb4000ull;
                        uint64_t sw_rw_pa   = PT_PA + (1u << 20) + 0xb8000ull;
                        uint64_t sw_priv_pa = PT_PA + (1u << 20) + 0xbc000ull;
                        uint64_t v_shared = 0x70a170a270a370a4ull;
                        uint64_t v_shared2 = 0x70b170b270b370b4ull;
                        uint64_t v_priv   = 0xc0ffee00deadbeefull;
                        memcpy(wmem + (sw_ro_pa - PT_PA), &v_shared, 8);
                        memcpy(wmem + (sw_ro2_pa - PT_PA), &v_shared2, 8);
                        memcpy(wmem + (sw_priv_pa - PT_PA), &v_priv, 8);

                        /* Build 3 distinct TTBR0s: A & B share the EXACT same L3 table for chunk 0 at 6 GB;
                           C has a completely separate L3 table mapping sw_va_ro -> sw_priv_pa. */
                        uint64_t rA = alloc_table(), rB = alloc_table(), rC = alloc_table();
                        map(rA, 14, 48, sw_code_va, 3, sw_code_pa | PAGE | AF | AP(1), 0);
                        map(rA, 14, 48, sw_data_va, 3, sw_data_pa | PAGE | AF | AP(1) | UXN, 0);
                        map(rA, 14, 48, sw_va_ro,   3, sw_ro_pa   | PAGE | AF | AP(3) | UXN, 0); /* EL0 RO */
                        map(rA, 14, 48, sw_va_rw,   3, sw_rw_pa   | PAGE | AF | AP(1) | UXN, 0); /* EL0 RW */

                        map(rB, 14, 48, sw_code_va, 3, sw_code_pa | PAGE | AF | AP(1), 0);
                        map(rB, 14, 48, sw_data_va, 3, sw_data_pa | PAGE | AF | AP(1) | UXN, 0);
                        map(rB, 14, 48, sw_va_rw,   3, sw_rw_pa   | PAGE | AF | AP(1) | UXN, 0); /* EL0 RW chunk 1 */
                        /* Link rB's L2 entry for 6 GB directly to rA's L3 table (exactly how XNU shares dyld L2). */
                        map(rB, 14, 48, sw_va_ro,   3, sw_ro_pa   | PAGE | AF | AP(3) | UXN, 0);
                        {
                            /* Copy rA's L2 descriptor for VA 0x180000000 into rB's L2 table so L2 desc PA matches! */
                            uint64_t l1A = ((uint64_t *)(wmem + (rA - PT_PA)))[0] & 0x0000ffffffffc000ull;
                            uint64_t l2A = ((uint64_t *)(wmem + (l1A - PT_PA)))[0] & 0x0000ffffffffc000ull;
                            uint64_t l1B = ((uint64_t *)(wmem + (rB - PT_PA)))[0] & 0x0000ffffffffc000ull;
                            uint64_t l2B = ((uint64_t *)(wmem + (l1B - PT_PA)))[0] & 0x0000ffffffffc000ull;
                            uint32_t l2_idx = (uint32_t)((sw_va_ro >> 25) & 2047u);
                            ((uint64_t *)(wmem + (l2B - PT_PA)))[l2_idx] = ((uint64_t *)(wmem + (l2A - PT_PA)))[l2_idx];
                        }

                        map(rC, 14, 48, sw_code_va, 3, sw_code_pa | PAGE | AF | AP(1), 0);
                        map(rC, 14, 48, sw_data_va, 3, sw_data_pa | PAGE | AF | AP(1) | UXN, 0);
                        map(rC, 14, 48, sw_va_ro,   3, sw_priv_pa | PAGE | AF | AP(3) | UXN, 0); /* private L2! */

                        uint32_t sw_prog[] = {
                            0xf9400002u, /* ldr x2, [x0]     (RO load from 6 GB via swin) */
                            0xf9000023u, /* str x3, [x1]     (RW store to 6 GB+32K -> SW-TLB, never swin) */
                            0xf9400024u, /* ldr x4, [x1]     (RW load from 6 GB+32K -> SW-TLB) */
                            0xf90000a2u, /* str x2, [x5]     (win1 store at 4 GB) */
                            0xd503201fu, /* nop (stop_pc) */
                        };
                        uint32_t sw_ro_only[] = {
                            0xf9400002u, /* ldr x2, [x0] */
                            0xd503201fu, /* nop (stop_pc) */
                        };
                        memcpy(wmem + (sw_code_pa - PT_PA), sw_prog, sizeof sw_prog);
                        memcpy(wmem + (sw_code_pa - PT_PA) + 0x100, sw_ro_only, sizeof sw_ro_only);

                        uint64_t ttA = (10ull << 48) | rA;
                        uint64_t ttB = (11ull << 48) | rB;
                        uint64_t ttC = (12ull << 48) | rC;
                        wcpu.el = 0;
                        wcpu.pstate_extra = 0;
                        wcpu.ttbr0_el1 = ttA;
                        hv_window_attach(&wcpu);
                        hv_tlb_flush(&wcpu);
                        wm.stats_interval = 1;
                        wm.stats.swin_maps = 0;

                        /* Step 1: Process A seeds chunk 0 (1st real TTBR0: misses to SW-TLB, seeds shared_l2[0]). */
                        wcpu.pc = sw_code_va;
                        wcpu.x[0] = sw_va_ro;
                        wcpu.x[1] = sw_va_rw;
                        wcpu.x[3] = 0x1111222233334444ull;
                        wcpu.x[5] = sw_data_va;
                        wcpu.x[2] = wcpu.x[4] = 0;
                        wm.stop_pc = sw_code_va + 4 * 4;
                        hv_run(&wcpu);
                        checks++;
                        if (wcpu.x[2] != v_shared || wcpu.x[4] != wcpu.x[3]) {
                            printf("  FAIL Wave 70A proc A seed got x2=%llx x4=%llx\n",
                                   (unsigned long long)wcpu.x[2], (unsigned long long)wcpu.x[4]);
                            failures++;
                        }

                        /* Step 2: Switch to Process B (shares L2[0] -> confirms pure-RO chunk 0 on 1st refill,
                           sets cpu->swin_mask[0], then 2nd read maps into m->swin with zero SIGBUS on rw chunk 1). */
                        uint64_t old_tt = wcpu.ttbr0_el1;
                        wcpu.ttbr0_el1 = ttB;
                        hv_tlb_switch_user(&wcpu, old_tt, ttB);
                        wcpu.pc = sw_code_va;
                        wcpu.x[0] = sw_va_ro;
                        wcpu.x[1] = sw_va_rw;
                        wcpu.x[3] = 0x5555666677778888ull;
                        wcpu.x[5] = sw_data_va;
                        wcpu.x[2] = wcpu.x[4] = 0;
                        wm.stop_pc = sw_code_va + 4 * 4;
                        hv_run(&wcpu);
                        checks++;
                        if (wcpu.x[2] != v_shared || wcpu.x[4] != wcpu.x[3]) {
                            printf("  FAIL Wave 70A proc B swin got x2=%llx x4=%llx\n",
                                   (unsigned long long)wcpu.x[2], (unsigned long long)wcpu.x[4]);
                            failures++;
                        }
                        /* Now chunk 0 is confirmed in cpu->swin_mask[0]: reading sw_va_ro takes m->swin directly! */
                        wcpu.pc = sw_code_va + 0x100;
                        wcpu.x[0] = sw_va_ro;
                        wcpu.x[2] = 0;
                        wm.stop_pc = sw_code_va + 0x104;
                        hv_run(&wcpu);
                        checks += 2;
                        if (wcpu.x[2] != v_shared) {
                            printf("  FAIL Wave 70A proc B swin mapped read got x2=%llx want %llx\n",
                                   (unsigned long long)wcpu.x[2], (unsigned long long)v_shared);
                            failures++;
                        }
                        if (wm.stats.swin_maps == 0) {
                            printf("  FAIL Wave 70A swin_maps stayed 0 after 2nd TTBR0 confirmed chunk 0\n");
                            failures++;
                        }

                        /* Step 3: Switch to Process C (private L2 at 6 GB): MUST detach swin and read v_priv! */
                        old_tt = wcpu.ttbr0_el1;
                        wcpu.ttbr0_el1 = ttC;
                        hv_tlb_switch_user(&wcpu, old_tt, ttC);
                        wcpu.pc = sw_code_va + 0x100;
                        wcpu.x[0] = sw_va_ro;
                        wcpu.x[2] = 0;
                        wm.stop_pc = sw_code_va + 0x104;
                        hv_run(&wcpu);
                        checks++;
                        if (wcpu.x[2] != v_priv) {
                            printf("  FAIL Wave 70A proc C private L2 leaked shared page (got %llx want %llx)\n",
                                   (unsigned long long)wcpu.x[2], (unsigned long long)v_priv);
                            failures++;
                        }

                        /* Step 4: Switch back to A, remap sw_va_ro -> sw_ro2_pa + TLBI VAE1, verify fresh read. */
                        old_tt = wcpu.ttbr0_el1;
                        wcpu.ttbr0_el1 = ttA;
                        hv_tlb_switch_user(&wcpu, old_tt, ttA);
                        map(rA, 14, 48, sw_va_ro, 3, sw_ro2_pa | PAGE | AF | AP(3) | UXN, 0);
                        hv_tlb_flush_va_page(&wcpu, sw_va_ro, 10);
                        wcpu.pc = sw_code_va + 0x100;
                        wcpu.x[0] = sw_va_ro;
                        wcpu.x[2] = 0;
                        wm.stop_pc = sw_code_va + 0x104;
                        hv_run(&wcpu);
                        checks++;
                        if (wcpu.x[2] != v_shared2) {
                            printf("  FAIL Wave 70A stale m->swin after TLBI VAE1 (got %llx want %llx)\n",
                                   (unsigned long long)wcpu.x[2], (unsigned long long)v_shared2);
                            failures++;
                        }

                        /* Wave 80C: HV_EL0_WINDOW=1 (swin-only: m->swin without m->win_pool). */
                        map(rA, 14, 48, sw_va_ro, 3, sw_ro_pa | PAGE | AF | AP(3) | UXN, 0);
                        hv_knob[HV_K_EL0WINDOW] = 1;
                        hv_knob[HV_K_WIN2] = 0;
                        hv_window_pool_free(&wm);
                        hv_flush_blocks(&wm);
                        if (hv_window_reserve(&wm, 1) != 0 || !wm.swin || wm.win_pool != NULL) {
                            printf("  FAIL Wave 80C HV_EL0_WINDOW=1 reserve failed (swin=%p pool=%p)\n",
                                   (void *)wm.swin, (void *)wm.win_pool);
                            failures++;
                        } else {
                            wcpu.ttbr0_el1 = ttA;
                            hv_window_attach(&wcpu);
                            hv_tlb_flush(&wcpu);
                            wm.stats.swin_maps = 0;
                            wcpu.pc = sw_code_va;
                            wcpu.x[0] = sw_va_ro;
                            wcpu.x[1] = sw_va_rw;
                            wcpu.x[3] = 0xaaaa555512345678ull;
                            wcpu.x[5] = sw_data_va;
                            wcpu.x[2] = wcpu.x[4] = 0;
                            wm.stop_pc = sw_code_va + 4 * 4;
                            hv_run(&wcpu);
                            checks++;
                            if (wcpu.x[2] != v_shared || wcpu.x[4] != wcpu.x[3]) {
                                printf("  FAIL Wave 80C proc A got x2=%llx x4=%llx\n",
                                       (unsigned long long)wcpu.x[2], (unsigned long long)wcpu.x[4]);
                                failures++;
                            }
                            wcpu.ttbr0_el1 = ttB;
                            hv_tlb_switch_user(&wcpu, ttA, ttB);
                            wcpu.pc = sw_code_va;
                            wcpu.x[0] = sw_va_ro;
                            wcpu.x[1] = sw_va_rw;
                            wcpu.x[3] = 0xbbbb666699990000ull;
                            wcpu.x[5] = sw_data_va;
                            wcpu.x[2] = wcpu.x[4] = 0;
                            wm.stop_pc = sw_code_va + 4 * 4;
                            hv_run(&wcpu);
                            wcpu.pc = sw_code_va + 0x100;
                            wcpu.x[0] = sw_va_ro;
                            wcpu.x[2] = 0;
                            wm.stop_pc = sw_code_va + 0x104;
                            hv_run(&wcpu);
                            checks += 2;
                            if (wcpu.x[2] != v_shared || wm.stats.swin_maps == 0) {
                                printf("  FAIL Wave 80C proc B swin-only got x2=%llx maps=%llu\n",
                                       (unsigned long long)wcpu.x[2], (unsigned long long)wm.stats.swin_maps);
                                failures++;
                            }
                            /* Regression: SW-TLB group fallback copy under HV_EL0_WINDOW=1 must reload HV_CPU_SWIN_BASE
                               (not HV_CPU_WIN_BASE == 0) before rejoining a subsequent swin_hot load that reuses pin_win. */
                            {
                                uint64_t grp_va = sw_code_va + 0x200;
                                uint32_t *gmc = (uint32_t *)(wmem + (sw_code_pa - PT_PA) + 0x200);
                                map(rB, 14, 48, sw_data_va + 0x4000, 3, sw_data_pa | PAGE | AF | AP(1) | UXN, 0);
                                int64_t dpage = (int64_t)((sw_va_ro & ~0xfffull) - ((grp_va + 12) & ~0xfffull)) >> 12;
                                uint32_t immlo = (uint32_t)(dpage & 3);
                                uint32_t immhi = (uint32_t)((dpage >> 2) & 0x7ffff);
                                gmc[0] = 0xf94000a6u; /* ldr x6, [x5, #0]  (group start, page-crossing -> fallback copy) */
                                gmc[1] = 0xf9400007u; /* ldr x7, [x0]      (swin_dyn_hot, sets pin_win=1) */
                                gmc[2] = 0xf94004a9u; /* ldr x9, [x5, #8]  (group end on next page) */
                                gmc[3] = 0x90000008u | (immlo << 29) | (immhi << 5); /* adrp x8, sw_va_ro */
                                gmc[4] = 0x91000108u | ((uint32_t)(sw_va_ro & 0xfffu) << 10); /* add x8, x8, #off */
                                gmc[5] = 0xf9400102u; /* ldr x2, [x8]      (swin_hot reusing pin_win) */
                                hv_tlb_flush(&wcpu);
                                wcpu.pc = grp_va;
                                wcpu.x[0] = sw_va_ro;
                                wcpu.x[5] = sw_data_va + 0x3ff8;
                                wcpu.x[2] = wcpu.x[7] = 0;
                                wm.stop_pc = grp_va + 6 * 4;
                                hv_run(&wcpu);
                                checks++;
                                if (wcpu.x[2] != v_shared || wcpu.x[7] != v_shared) {
                                    printf("  FAIL Wave 80C group-fallback+swin_hot got x2=%llx x7=%llx want %llx\n",
                                           (unsigned long long)wcpu.x[2], (unsigned long long)wcpu.x[7],
                                           (unsigned long long)v_shared);
                                    failures++;
                                }
                            }
                            wcpu.ttbr0_el1 = ttC;
                            hv_tlb_switch_user(&wcpu, ttB, ttC);
                            wcpu.pc = sw_code_va + 0x100;
                            wcpu.x[0] = sw_va_ro;
                            wcpu.x[2] = 0;
                            wm.stop_pc = sw_code_va + 0x104;
                            hv_run(&wcpu);
                            checks++;
                            if (wcpu.x[2] != v_priv) {
                                printf("  FAIL Wave 80C proc C private L2 leaked shared page (got %llx want %llx)\n",
                                       (unsigned long long)wcpu.x[2], (unsigned long long)v_priv);
                                failures++;
                            }
                        }
                        wm.stats_interval = 0;
                    }
                    /* Wave 72 regression: OOL_GROUP hitting win2 followed by inline MRS TPIDRRO_EL0 and a win1 load.
                       Previously e->pin_win was unconditionally 1 after a win1-first group even when win_live_after[0]
                       was 0, leaving x7 = win2_base and causing the following win1 load to SIGBUS. */
                    {
                        hv_knob[HV_K_EL0WINDOW] = 8;
                        hv_knob[HV_K_WIN2] = 31;
                        hv_knob[HV_K_GROUPS] = 1;
                        hv_knob[HV_K_COMPACT] = 1;
                        hv_window_pool_free(&wm);
                        hv_flush_blocks(&wm);
                        if (hv_window_reserve(&wm, 1) == 0 && wm.win_pool) {
                            pt_next = 0;
                            uint64_t gcode_va = 0x100080200ull;
                            uint64_t gw1_va   = 0x100084000ull;
                            uint64_t gw2_va   = 0x1200004000ull;
                            uint64_t gcode_pa = PT_PA + (1u << 20) + 0xc0000ull;
                            uint64_t gw1_pa   = PT_PA + (1u << 20) + 0xc4000ull;
                            uint64_t gw2_pa   = PT_PA + (1u << 20) + 0xc8000ull;
                            uint64_t v_w1 = 0x1122334455667788ull;
                            uint64_t v_w2a = 0xaaaaaaaaaaaaaaaaull;
                            uint64_t v_w2b = 0xbbbbbbbbbbbbbbbbull;
                            memcpy(wmem + (gw1_pa - PT_PA), &v_w1, 8);
                            memcpy(wmem + (gw2_pa - PT_PA), &v_w2a, 8);
                            memcpy(wmem + (gw2_pa - PT_PA) + 8, &v_w2b, 8);
                            uint64_t rG = alloc_table();
                            map(rG, 14, 48, gcode_va & ~0x3fffull, 3, gcode_pa | PAGE | AF | AP(1), 0);
                            map(rG, 14, 48, gw1_va, 3, gw1_pa | PAGE | AF | AP(1) | UXN, 0);
                            map(rG, 14, 48, gw2_va, 3, gw2_pa | PAGE | AF | AP(1) | UXN, 0);
                            for (int p = 1; p <= 8; p++)
                                map(rG, 14, 48, gw2_va + (uint64_t)p * 0x4000ull, 3, gw2_pa | PAGE | AF | AP(1) | UXN, 0);
                            uint32_t gprog[] = {
                                0xf9400002u, /* ldr x2, [x0, #0]  (grouped -> misses win1, hits win2 in OOL_GROUP) */
                                0xf9400403u, /* ldr x3, [x0, #8]  (grouped) */
                                0xd53bd064u, /* mrs x4, tpidrro_el0 (breaks win_live_after[0]) */
                                0xf9400025u, /* ldr x5, [x1, #0]  (win1 load: must reload win_base into x7!) */
                                0xd503201fu, /* nop (stop_pc) */
                            };
                            memcpy(wmem + (gcode_pa - PT_PA) + 0x200, gprog, sizeof gprog);
                            wcpu.el = 0;
                            wcpu.pstate_extra = 0;
                            wcpu.ttbr0_el1 = (13ull << 48) | rG;
                            wcpu.tpidrro_el0 = 0xfeedface00000042ull;
                            hv_window_attach(&wcpu);
                            hv_tlb_flush(&wcpu);
                            /* Latch win2 on gw2_va's 2 GB bucket. */
                            for (int p = 0; p < 8; p++)
                                hv_tlb_refill(&wcpu, gw2_va + (uint64_t)p * 0x4000ull, 0);
                            wcpu.pc = gcode_va;
                            wcpu.x[0] = gw2_va;
                            wcpu.x[1] = gw1_va;
                            wcpu.x[2] = wcpu.x[3] = wcpu.x[4] = wcpu.x[5] = 0;
                            wm.stop_pc = gcode_va + 4 * 4;
                            hv_run(&wcpu);
                            checks++;
                            if (wcpu.x[2] != v_w2a || wcpu.x[3] != v_w2b ||
                                wcpu.x[4] != wcpu.tpidrro_el0 || wcpu.x[5] != v_w1) {
                                printf("  FAIL Wave 72 OOL_GROUP win2+MRS+win1 mismatch (%llx, %llx, %llx, %llx)\n",
                                       (unsigned long long)wcpu.x[2], (unsigned long long)wcpu.x[3],
                                       (unsigned long long)wcpu.x[4], (unsigned long long)wcpu.x[5]);
                                failures++;
                            }
                        }
                    }
                    /* Wave 77A: decoupled dual-slot win2a + win2b slabs, adaptive win2b re-latching,
                       and HV_WIN2_FIRST=1 codegen on <64 GB EL0 blocks. */
                    {
                        hv_knob[HV_K_EL0WINDOW] = 2;
                        hv_knob[HV_K_WIN2] = 31;
                        hv_knob[HV_K_WIN2FIRST] = 0;
                        hv_knob[HV_K_GROUPS] = 1;
                        hv_knob[HV_K_COMPACT] = 1;
                        hv_window_pool_free(&wm);
                        hv_flush_blocks(&wm);
                        checks++;
                        if (hv_window_reserve(&wm, 1) != 0 || !wm.win_pool || hv_window_win2_shift() != 31) {
                            printf("  FAIL Wave 77A: hv_window_reserve failed\n");
                            failures++;
                        } else {
                            pt_next = 0;
                            uint64_t r77 = alloc_table();
                            uint64_t code77_va = 0x1000c0000ull; /* <64 GB, inside win1 [4 GB, 6 GB) */
                            uint64_t win1_va   = 0x1000c4000ull; /* win1 grouped */
                            uint64_t win1b_va  = 0x1000c8000ull; /* win1 ungrouped + stack */
                            uint64_t bkt_a     = 0x1000000000ull; /* 64 GB (2 GB bucket A) */
                            uint64_t bkt_b     = 0x1080000000ull; /* 66 GB (2 GB bucket B) */
                            uint64_t bkt_c     = 0x1100000000ull; /* 68 GB (2 GB bucket C) */
                            uint64_t pa_base   = PT_PA + (1u << 20);
                            uint64_t pa_code   = pa_base + 0x00000ull;
                            uint64_t pa_w1     = pa_base + 0x04000ull;
                            uint64_t pa_w1b    = pa_base + 0x08000ull;
                            uint64_t pa_a0     = pa_base + 0x0c000ull;
                            uint64_t pa_a1     = pa_base + 0x10000ull;
                            uint64_t pa_b0     = pa_base + 0x14000ull;
                            uint64_t pa_b1     = pa_base + 0x18000ull;
                            uint64_t pa_c0     = pa_base + 0x1c000ull;
                            uint64_t pa_c1     = pa_base + 0x20000ull;

                            map(r77, 14, 48, code77_va, 3, pa_code | PAGE | AF | AP(1), 0);
                            map(r77, 14, 48, win1_va,   3, pa_w1   | PAGE | AF | AP(1) | UXN, 0);
                            map(r77, 14, 48, win1b_va,  3, pa_w1b  | PAGE | AF | AP(1) | UXN, 0);
                            map(r77, 14, 48, bkt_a,            3, pa_a0 | PAGE | AF | AP(1) | UXN, 0);
                            map(r77, 14, 48, bkt_a + 0x4000ull, 3, pa_a1 | PAGE | AF | AP(1) | UXN, 0);
                            map(r77, 14, 48, bkt_b,            3, pa_b0 | PAGE | AF | AP(1) | UXN, 0);
                            map(r77, 14, 48, bkt_b + 0x4000ull, 3, pa_b1 | PAGE | AF | AP(1) | UXN, 0);
                            map(r77, 14, 48, bkt_c,            3, pa_c0 | PAGE | AF | AP(1) | UXN, 0);
                            map(r77, 14, 48, bkt_c + 0x4000ull, 3, pa_c1 | PAGE | AF | AP(1) | UXN, 0);

                            /* EL0 test program (<64 GB):
                               ungrouped [x0] (win2a), ungrouped [x1] (win2b), ungrouped [x20] (win1),
                               grouped [x8] (win2a), grouped [x9] (win2b), grouped [x10] (win1),
                               stack [sp] (win1). */
                            uint32_t prog77[] = {
                                0xf9000002u, /* str x2,  [x0]      (ungrouped win2a) */
                                0xf9400003u, /* ldr x3,  [x0] */
                                0xf9000024u, /* str x4,  [x1]      (ungrouped win2b) */
                                0xf9400025u, /* ldr x5,  [x1] */
                                0xf9000284u, /* str x4,  [x20]     (ungrouped win1) */
                                0xf9400295u, /* ldr x21, [x20] */
                                0xf9000102u, /* str x2,  [x8, #0]  (grouped win2a) */
                                0xf9000504u, /* str x4,  [x8, #8] */
                                0xf940010bu, /* ldr x11, [x8, #0] */
                                0xf940050cu, /* ldr x12, [x8, #8] */
                                0xf9000124u, /* str x4,  [x9, #0]  (grouped win2b) */
                                0xf9000522u, /* str x2,  [x9, #8] */
                                0xf940012du, /* ldr x13, [x9, #0] */
                                0xf940052eu, /* ldr x14, [x9, #8] */
                                0xf9000142u, /* str x2,  [x10, #0] (grouped win1) */
                                0xf9000544u, /* str x4,  [x10, #8] */
                                0xf9400150u, /* ldr x16, [x10, #0] */
                                0xf9400551u, /* ldr x17, [x10, #8] */
                                0xf90003e2u, /* str x2,  [sp, #0]  (stack win1) */
                                0xf94003f3u, /* ldr x19, [sp, #0] */
                                0xd503201fu, /* nop (stop_pc) */
                            };
                            memcpy(wmem + (pa_code - PT_PA), prog77, sizeof prog77);

                            wcpu.el = 0;
                            wcpu.pstate_extra = 0;
                            wcpu.ttbr0_el1 = (14ull << 48) | r77;
                            hv_window_attach(&wcpu);
                            hv_tlb_flush(&wcpu);
                            wm.stats_interval = 1;
                            uint64_t lat0 = wm.stats.win2_latches;

                            /* (a) Latch win2a (bucket A) and win2b (bucket B) simultaneously. */
                            for (int p = 0; p < 8; p++)
                                hv_window_note_hi_refill(&wcpu, bkt_a + (uint64_t)p * 0x4000ull);
                            checks += 2;
                            if (wcpu.win2_tag != (bkt_a >> 31) || wcpu.win2_base == 0 ||
                                wcpu.win2b_tag != ~0ull || wcpu.win2b_base != 0) {
                                printf("  FAIL Wave 77A win2a latch state: tag=%llx base=%llx tagb=%llx baseb=%llx\n",
                                       (unsigned long long)wcpu.win2_tag, (unsigned long long)wcpu.win2_base,
                                       (unsigned long long)wcpu.win2b_tag, (unsigned long long)wcpu.win2b_base);
                                failures++;
                            }
                            if (wm.stats.win2_latches != lat0 + 1) {
                                printf("  FAIL Wave 77A win2a latches=%llu want %llu\n",
                                       (unsigned long long)wm.stats.win2_latches, (unsigned long long)(lat0 + 1));
                                failures++;
                            }

                            for (int p = 0; p < 8; p++)
                                hv_window_note_hi_refill(&wcpu, bkt_b + (uint64_t)p * 0x4000ull);
                            checks += 2;
                            if (wcpu.win2_tag != (bkt_a >> 31) || wcpu.win2_base == 0 ||
                                wcpu.win2b_tag != (bkt_b >> 31) || wcpu.win2b_base == 0) {
                                printf("  FAIL Wave 77A win2b latch state: tag=%llx base=%llx tagb=%llx baseb=%llx\n",
                                       (unsigned long long)wcpu.win2_tag, (unsigned long long)wcpu.win2_base,
                                       (unsigned long long)wcpu.win2b_tag, (unsigned long long)wcpu.win2b_base);
                                failures++;
                            }
                            if (wm.stats.win2_latches != lat0 + 2) {
                                printf("  FAIL Wave 77A win2b latches=%llu want %llu\n",
                                       (unsigned long long)wm.stats.win2_latches, (unsigned long long)(lat0 + 2));
                                failures++;
                            }

                            /* Run EL0 JIT code reading/writing both win2a and win2b through hardware window faults. */
                            uint64_t maps0 = wm.stats.win2_maps;
                            wcpu.pc = code77_va;
                            wcpu.sp = win1b_va + 0x100ull;
                            wcpu.x[0] = bkt_a;
                            wcpu.x[1] = bkt_b;
                            wcpu.x[2] = 0x1122334455667788ull;
                            wcpu.x[4] = 0x99aabbccddeeff00ull;
                            wcpu.x[8] = bkt_a + 0x4000ull;
                            wcpu.x[9] = bkt_b + 0x4000ull;
                            wcpu.x[10] = win1_va;
                            wcpu.x[20] = win1b_va;
                            wcpu.x[3] = wcpu.x[5] = wcpu.x[11] = wcpu.x[12] = 0;
                            wcpu.x[13] = wcpu.x[14] = wcpu.x[16] = wcpu.x[17] = wcpu.x[19] = wcpu.x[21] = 0;
                            wm.stop_pc = code77_va + 20 * 4;
                            hv_run(&wcpu);
                            checks += 4;
                            if (wcpu.x[3] != wcpu.x[2] || wcpu.x[5] != wcpu.x[4] || wcpu.x[21] != wcpu.x[4] ||
                                wcpu.x[11] != wcpu.x[2] || wcpu.x[12] != wcpu.x[4] ||
                                wcpu.x[13] != wcpu.x[4] || wcpu.x[14] != wcpu.x[2] ||
                                wcpu.x[16] != wcpu.x[2] || wcpu.x[17] != wcpu.x[4] || wcpu.x[19] != wcpu.x[2]) {
                                printf("  FAIL Wave 77A dual win2a+win2b read/write mismatch\n");
                                failures++;
                            }
                            if (wm.stats.win2_maps < maps0 + 2) {
                                printf("  FAIL Wave 77A dual win2a+win2b did not fault both slabs (maps=%llu -> %llu)\n",
                                       (unsigned long long)maps0, (unsigned long long)wm.stats.win2_maps);
                                failures++;
                            }
                            if (hv_window_try_drop_fast(&wcpu, bkt_a, 16384, 14) != 0) {
                                printf("  FAIL Wave 77A try_drop_fast missed mapped win2a page\n");
                                failures++;
                            }
                            if (hv_window_try_drop_fast(&wcpu, bkt_b, 16384, 14) != 0) {
                                printf("  FAIL Wave 77A try_drop_fast missed mapped win2b page\n");
                                failures++;
                            }

                            /* (b) Adaptive re-latching of win2b to bucket C after 64 refills (refcount == 1). */
                            for (int p = 0; p < 63; p++)
                                hv_window_note_hi_refill(&wcpu, bkt_c + (uint64_t)p * 0x4000ull);
                            checks++;
                            if (wcpu.win2b_tag != (bkt_b >> 31)) {
                                printf("  FAIL Wave 77A win2b re-latched prematurely at 63 refills (tag=%llx)\n",
                                       (unsigned long long)wcpu.win2b_tag);
                                failures++;
                            }
                            hv_window_note_hi_refill(&wcpu, bkt_c + 63ull * 0x4000ull);
                            checks += 3;
                            if (wcpu.win2_tag != (bkt_a >> 31) || wcpu.win2b_tag != (bkt_c >> 31) ||
                                wcpu.win2b_base == 0 || wm.stats.win2_latches != lat0 + 3) {
                                printf("  FAIL Wave 77A win2b adaptive re-latch failed: tag=%llx tagb=%llx latches=%llu\n",
                                       (unsigned long long)wcpu.win2_tag, (unsigned long long)wcpu.win2b_tag,
                                       (unsigned long long)wm.stats.win2_latches);
                                failures++;
                            }
                            if (hv_window_try_drop_fast(&wcpu, bkt_b, 16384, 14) != 1) {
                                printf("  FAIL Wave 77A old win2b bucket B page still mapped after re-latch\n");
                                failures++;
                            }
                            /* Verify bucket C works through hardware faults on win2b while bucket A stays live on win2a. */
                            uint64_t maps1 = wm.stats.win2_maps;
                            wcpu.pc = code77_va;
                            wcpu.sp = win1b_va + 0x100ull;
                            wcpu.x[0] = bkt_a;
                            wcpu.x[1] = bkt_c;
                            wcpu.x[2] = 0xfeedface01234567ull;
                            wcpu.x[4] = 0xcafebabe89abcdefull;
                            wcpu.x[8] = bkt_a + 0x4000ull;
                            wcpu.x[9] = bkt_c + 0x4000ull;
                            wcpu.x[10] = win1_va;
                            wcpu.x[20] = win1b_va;
                            wcpu.x[3] = wcpu.x[5] = wcpu.x[11] = wcpu.x[12] = 0;
                            wcpu.x[13] = wcpu.x[14] = wcpu.x[16] = wcpu.x[17] = wcpu.x[19] = wcpu.x[21] = 0;
                            hv_run(&wcpu);
                            if (wcpu.x[3] != wcpu.x[2] || wcpu.x[5] != wcpu.x[4] || wcpu.x[21] != wcpu.x[4] ||
                                wcpu.x[11] != wcpu.x[2] || wcpu.x[12] != wcpu.x[4] ||
                                wcpu.x[13] != wcpu.x[4] || wcpu.x[14] != wcpu.x[2] ||
                                wcpu.x[16] != wcpu.x[2] || wcpu.x[17] != wcpu.x[4] || wcpu.x[19] != wcpu.x[2] ||
                                wm.stats.win2_maps <= maps1 ||
                                hv_window_try_drop_fast(&wcpu, bkt_c, 16384, 14) != 0) {
                                printf("  FAIL Wave 77A post-relatch bucket C access failed\n");
                                failures++;
                            }

                            /* (c) HV_WIN2_FIRST=1 codegen on <64 GB EL0 block accessing win1, win2a, and win2b. */
                            hv_knob[HV_K_WIN2FIRST] = 1;
                            hv_flush_blocks(&wm);
                            hv_window_drop_range_asid(&wcpu, bkt_a, 2 * 16384, 14);
                            hv_window_drop_range_asid(&wcpu, bkt_c, 2 * 16384, 14);
                            hv_window_drop_range_asid(&wcpu, win1_va, 2 * 16384, 14);
                            uint64_t maps2 = wm.stats.win2_maps;
                            wcpu.pc = code77_va;
                            wcpu.sp = win1b_va + 0x100ull;
                            wcpu.x[0] = bkt_a;
                            wcpu.x[1] = bkt_c;
                            wcpu.x[2] = 0x0102030405060708ull;
                            wcpu.x[4] = 0x8070605040302010ull;
                            wcpu.x[8] = bkt_a + 0x4000ull;
                            wcpu.x[9] = bkt_c + 0x4000ull;
                            wcpu.x[10] = win1_va;
                            wcpu.x[20] = win1b_va;
                            wcpu.x[3] = wcpu.x[5] = wcpu.x[11] = wcpu.x[12] = 0;
                            wcpu.x[13] = wcpu.x[14] = wcpu.x[16] = wcpu.x[17] = wcpu.x[19] = wcpu.x[21] = 0;
                            hv_run(&wcpu);
                            checks += 2;
                            if (wcpu.x[3] != wcpu.x[2] || wcpu.x[5] != wcpu.x[4] || wcpu.x[21] != wcpu.x[4] ||
                                wcpu.x[11] != wcpu.x[2] || wcpu.x[12] != wcpu.x[4] ||
                                wcpu.x[13] != wcpu.x[4] || wcpu.x[14] != wcpu.x[2] ||
                                wcpu.x[16] != wcpu.x[2] || wcpu.x[17] != wcpu.x[4] || wcpu.x[19] != wcpu.x[2]) {
                                printf("  FAIL Wave 77A HV_WIN2_FIRST=1 read/write mismatch\n");
                                failures++;
                            }
                            if (wm.stats.win2_maps < maps2 + 2 ||
                                hv_window_try_drop_fast(&wcpu, bkt_a, 16384, 14) != 0 ||
                                hv_window_try_drop_fast(&wcpu, bkt_c, 16384, 14) != 0 ||
                                hv_window_try_drop_fast(&wcpu, win1_va, 16384, 14) != 0) {
                                printf("  FAIL Wave 77A HV_WIN2_FIRST=1 did not map win2a+win2b+win1 via window faults\n");
                                failures++;
                            }
                            hv_knob[HV_K_WIN2FIRST] = 0;

                            /* (d) Wave 78B: intra-block window bounds proof (win_ok_mask) + lower WGUARD.
                               Test proving x0 at [x0, #16], then negative offset [x0, #0], ADD-derived [x1],
                               and MOV-derived [x2, #24], across:
                               (1) in-window win1_va, (2) out-of-window bkt_a (proof cold-exit to next_pc),
                               (3) lower WGUARD boundary (x0 = va_lo = 4 GB, accessing [x0, #0] then [x0, #-16]). */
                            uint64_t code78_va = 0x1000cc000ull;
                            uint64_t lo_va     = 0x100000000ull; /* exact win1 va_lo (4 GB) */
                            uint64_t below_va  = 0x0ffffc000ull; /* 16 KB below va_lo (lands in lower WGUARD) */
                            uint64_t pa_c78    = pa_base + 0x24000ull;
                            uint64_t pa_lo     = pa_base + 0x28000ull;
                            uint64_t pa_below  = pa_base + 0x2c000ull;
                            map(r77, 14, 48, code78_va, 3, pa_c78   | PAGE | AF | AP(1), 0);
                            map(r77, 14, 48, lo_va,     3, pa_lo    | PAGE | AF | AP(1) | UXN, 0);
                            map(r77, 14, 48, below_va,  3, pa_below | PAGE | AF | AP(1) | UXN, 0);
                            uint32_t prog78[] = {
                                0xf9400803u, /* ldr  x3, [x0, #16]  (proves x0 -> off -16) */
                                0xf9400004u, /* ldr  x4, [x0, #0]   (consumed: negative offset -16 from V0) */
                                0x91008001u, /* add  x1, x0, #32    (propagates win_ok to x1 -> off +16) */
                                0xf9400025u, /* ldr  x5, [x1, #0]   (consumed via ADD) */
                                0xaa0003e2u, /* mov  x2, x0         (propagates win_ok to x2 -> off -16) */
                                0xf9400c46u, /* ldr  x6, [x2, #24]  (consumed via MOV) */
                                0xd503201fu, /* nop (stop_pc) */
                            };
                            uint32_t prog78_lo[] = {
                                0xf9400003u, /* ldr  x3, [x0, #0]   (proves x0 at va_lo -> off 0) */
                                0xf85f0004u, /* ldur x4, [x0, #-16] (consumed -> hits lower WGUARD -> SW-TLB) */
                                0xd503201fu, /* nop (stop_pc) */
                            };
                            memcpy(wmem + (pa_c78 - PT_PA), prog78, sizeof prog78);
                            memcpy(wmem + (pa_c78 - PT_PA) + 0x100u, prog78_lo, sizeof prog78_lo);
                            /* Seed distinct 64-bit words in win1_va, bkt_a, lo_va, and below_va+0x3ff0. */
                            uint64_t *p_w1 = (uint64_t *)(wmem + (pa_w1 - PT_PA));
                            uint64_t *p_a0 = (uint64_t *)(wmem + (pa_a0 - PT_PA));
                            p_w1[0] = 0xaaaa000000000001ull;
                            p_w1[2] = 0xaaaa000000000002ull;
                            p_w1[3] = 0xaaaa000000000003ull;
                            p_w1[4] = 0xaaaa000000000004ull;
                            p_a0[0] = 0xbbbb000000000001ull;
                            p_a0[2] = 0xbbbb000000000002ull;
                            p_a0[3] = 0xbbbb000000000003ull;
                            p_a0[4] = 0xbbbb000000000004ull;
                            *(uint64_t *)(wmem + (pa_lo - PT_PA)) = 0xcccc000000000001ull;
                            *(uint64_t *)(wmem + (pa_below - PT_PA) + 0x3ff0u) = 0xdddd000000000002ull;

                            hv_knob[HV_K_GROUPS] = 0; /* exercise individual translate_mem win_ok_mask proofs */
                            hv_flush_blocks(&wm);
                            hv_tlb_flush(&wcpu);
                            wcpu.pc = code78_va;
                            wcpu.x[0] = win1_va;
                            wcpu.x[3] = wcpu.x[4] = wcpu.x[5] = wcpu.x[6] = 0;
                            wm.stop_pc = code78_va + 6 * 4;
                            hv_run(&wcpu);
                            checks++;
                            if (wcpu.x[3] != p_w1[2] || wcpu.x[4] != p_w1[0] ||
                                wcpu.x[5] != p_w1[4] || wcpu.x[6] != p_w1[3]) {
                                printf("  FAIL Wave 78B win_ok_mask in-window mismatch: %llx %llx %llx %llx\n",
                                       (unsigned long long)wcpu.x[3], (unsigned long long)wcpu.x[4],
                                       (unsigned long long)wcpu.x[5], (unsigned long long)wcpu.x[6]);
                                failures++;
                            }
                            /* Out-of-window base on the SAME translated block: cold miss on insn 0 must exit to next_pc. */
                            wcpu.pc = code78_va;
                            wcpu.x[0] = bkt_a;
                            wcpu.x[3] = wcpu.x[4] = wcpu.x[5] = wcpu.x[6] = 0;
                            wm.stop_pc = code78_va + 6 * 4;
                            hv_run(&wcpu);
                            checks++;
                            if (wcpu.x[3] != p_a0[2] || wcpu.x[4] != p_a0[0] ||
                                wcpu.x[5] != p_a0[4] || wcpu.x[6] != p_a0[3]) {
                                printf("  FAIL Wave 78B win_ok_mask out-of-window exit mismatch: %llx %llx %llx %llx\n",
                                       (unsigned long long)wcpu.x[3], (unsigned long long)wcpu.x[4],
                                       (unsigned long long)wcpu.x[5], (unsigned long long)wcpu.x[6]);
                                failures++;
                            }
                            /* Lower WGUARD boundary: [va_lo, #0] proves x0, then [va_lo, #-16] traps lower WGUARD to SW-TLB. */
                            wcpu.pc = code78_va + 0x100u;
                            wcpu.x[0] = lo_va;
                            wcpu.x[3] = wcpu.x[4] = 0;
                            wm.stop_pc = code78_va + 0x100u + 2 * 4;
                            hv_run(&wcpu);
                            checks++;
                            if (wcpu.x[3] != 0xcccc000000000001ull || wcpu.x[4] != 0xdddd000000000002ull) {
                                printf("  FAIL Wave 78B lower WGUARD trap mismatch: x3=%llx x4=%llx\n",
                                       (unsigned long long)wcpu.x[3], (unsigned long long)wcpu.x[4]);
                                failures++;
                            }

                            /* Group fallback copy spanning a WinProof: x1 group [0..2] crosses page boundary -> g->copy_at
                               executes insn 1 (non-grouped CAS creating a WinProof on x0) via SW-TLB and rejoins hot at
                               insn 3. Insn 3 must NOT assume x0 is in win1. */
                            uint32_t prog78_grp[] = {
                                0xf9400027u, /* ldr  x7, [x1, #0]   (group leader on x1) */
                                0xc8e27c09u, /* casa x2, x9, [x0]   (non-group WinProof on x0 inside x1's group span) */
                                0xf9400428u, /* ldr  x8, [x1, #8]   (group end on x1; 16-B span crosses below_va+0x3ff8 -> lo_va) */
                                0xf9400804u, /* ldr  x4, [x0, #16]  (after g->end: must check win1, not reuse insn 1's proof) */
                                0xd503201fu, /* nop (stop_pc) */
                            };
                            memcpy(wmem + (pa_c78 - PT_PA) + 0x400u, prog78_grp, sizeof prog78_grp);
                            *(uint64_t *)(wmem + (pa_below - PT_PA) + 0x3ff8u) = 0xeeee000000000001ull;
                            hv_knob[HV_K_GROUPS] = 1;
                            hv_flush_blocks(&wm);
                            hv_tlb_flush(&wcpu);
                            wcpu.pc = code78_va + 0x400u;
                            wcpu.x[0] = bkt_a;              /* out of win1 (64 GB) */
                            wcpu.x[1] = below_va + 0x3ff8u; /* out of win1 AND crosses page boundary -> forces g->copy_at */
                            wcpu.x[2] = 0;                  /* mismatch value so casa reads p_a0[0] without clobbering it */
                            wcpu.x[9] = 0;
                            wcpu.x[4] = wcpu.x[7] = wcpu.x[8] = 0;
                            wm.stop_pc = code78_va + 0x400u + 4 * 4;
                            hv_run(&wcpu);
                            checks++;
                            if (wcpu.x[7] != 0xeeee000000000001ull || wcpu.x[8] != 0xcccc000000000001ull ||
                                wcpu.x[2] != p_a0[0] || wcpu.x[4] != p_a0[2]) {
                                printf("  FAIL Wave 78B group-copy win_ok_mask escape: x7=%llx x8=%llx x2=%llx x4=%llx\n",
                                       (unsigned long long)wcpu.x[7], (unsigned long long)wcpu.x[8],
                                       (unsigned long long)wcpu.x[2], (unsigned long long)wcpu.x[4]);
                                failures++;
                            }
                            hv_knob[HV_K_GROUPS] = 0;

                            /* (e) Wave 78D: win2 SIGBUS-storm circuit breaker unlatches & blacklists after 64 misses. */
                            uint64_t bkt_d   = 0x1180000000ull; /* 70 GB (2 GB bucket D) */
                            uint64_t pa_d0   = pa_base + 0x30000ull;
                            /* Map bkt_d WITHOUT UXN (executable data page) so slab_signal rejects it on every fault. */
                            map(r77, 14, 48, bkt_d, 3, pa_d0 | PAGE | AF | AP(1), 0);
                            *(uint64_t *)(wmem + (pa_d0 - PT_PA)) = 0x55aa55aa12345678ull;
                            uint32_t prog78_cb[] = {
                                0xf9400003u, /* ldr x3, [x0] */
                                0xd503201fu, /* nop */
                            };
                            memcpy(wmem + (pa_c78 - PT_PA) + 0x200u, prog78_cb, sizeof prog78_cb);
                            for (int p = 0; p < 64; p++)
                                hv_window_note_hi_refill(&wcpu, bkt_d + (uint64_t)p * 0x4000ull);
                            checks++;
                            if (wcpu.win2b_tag != (bkt_d >> 31)) {
                                printf("  FAIL Wave 78D setup: win2b did not latch bkt_d (tag=%llx)\n",
                                       (unsigned long long)wcpu.win2b_tag);
                                failures++;
                            }
                            int cb_val_ok = 1;
                            for (int iter = 0; iter < 70; iter++) {
                                wcpu.pc = code78_va + 0x200u;
                                wcpu.x[0] = bkt_d;
                                wcpu.x[3] = 0;
                                wm.stop_pc = code78_va + 0x200u + 4;
                                hv_run(&wcpu);
                                if (wcpu.x[3] != 0x55aa55aa12345678ull) cb_val_ok = 0;
                            }
                            checks += 2;
                            if (!cb_val_ok || wcpu.win2b_tag != ~0ull) {
                                printf("  FAIL Wave 78D circuit breaker did not unlatch win2b (val_ok=%d tagb=%llx)\n",
                                       cb_val_ok, (unsigned long long)wcpu.win2b_tag);
                                failures++;
                            }
                            for (int p = 0; p < 80; p++)
                                hv_window_note_hi_refill(&wcpu, bkt_d + (uint64_t)p * 0x4000ull);
                            if (wcpu.win2b_tag != ~0ull) {
                                printf("  FAIL Wave 78D blacklisted bkt_d re-latched (tagb=%llx)\n",
                                       (unsigned long long)wcpu.win2b_tag);
                                failures++;
                            }

                            /* (f) Wave 79C: 2-pointer stride-pinned unroll memcpy on win1->win1 and win2a->win2a. */
                            uint32_t prog79_cpy[] = {
                                0xf8408402u, /* ldr  x2, [x0], #8 */
                                0xf8008422u, /* str  x2, [x1], #8 */
                                0xf1002063u, /* subs x3, x3, #8   */
                                0x54ffffa1u, /* b.ne -12 (loop)   */
                                0xd503201fu, /* nop (stop_pc)     */
                            };
                            memcpy(wmem + (pa_c78 - PT_PA) + 0x300u, prog79_cpy, sizeof prog79_cpy);
                            uint64_t *src_w1 = (uint64_t *)(wmem + (pa_w1 - PT_PA) + 0x1000u);
                            uint64_t *dst_w1 = (uint64_t *)(wmem + (pa_w1b - PT_PA) + 0x1000u);
                            uint64_t *src_a  = (uint64_t *)(wmem + (pa_a0 - PT_PA) + 0x1000u);
                            uint64_t *dst_a  = (uint64_t *)(wmem + (pa_a1 - PT_PA) + 0x1000u);
                            for (int q = 0; q < 20; q++) {
                                src_w1[q] = 0x7900000000000000ull | (uint64_t)q;
                                dst_w1[q] = 0;
                                src_a[q]  = 0x79aa000000000000ull | (uint64_t)q;
                                dst_a[q]  = 0;
                            }
                            hv_flush_blocks(&wm);
                            wcpu.pc = code78_va + 0x300u;
                            wcpu.x[0] = win1_va + 0x1000ull;
                            wcpu.x[1] = win1b_va + 0x1000ull;
                            wcpu.x[3] = 20u * 8u;
                            wm.stop_pc = code78_va + 0x300u + 4 * 4;
                            hv_run(&wcpu);
                            int cpy_ok = (wcpu.x[3] == 0 && wcpu.x[0] == win1_va + 0x1000ull + 160ull &&
                                          wcpu.x[1] == win1b_va + 0x1000ull + 160ull);
                            for (int q = 0; q < 20; q++) if (dst_w1[q] != src_w1[q]) cpy_ok = 0;
                            /* Also exercise win2a->win2a cold_win2 path on the same block. */
                            wcpu.pc = code78_va + 0x300u;
                            wcpu.x[0] = bkt_a + 0x1000ull;
                            wcpu.x[1] = bkt_a + 0x4000ull + 0x1000ull;
                            wcpu.x[3] = 20u * 8u;
                            wm.stop_pc = code78_va + 0x300u + 4 * 4;
                            hv_run(&wcpu);
                            if (wcpu.x[3] != 0 || wcpu.x[0] != bkt_a + 0x1000ull + 160ull ||
                                wcpu.x[1] != bkt_a + 0x5000ull + 160ull) cpy_ok = 0;
                            for (int q = 0; q < 20; q++) if (dst_a[q] != src_a[q]) cpy_ok = 0;
                            checks++;
                            if (!cpy_ok) {
                                printf("  FAIL Wave 79C 2-pointer stride-pinned memcpy mismatch\n");
                                failures++;
                            }

                            /* Wave 80A + unroll-group-escape regressions (HV_EL0_WINDOW=0, HV_COMPACT=1):
                               (1) _hv_slow_thunk EL0 page-end recheck at +0x3ff0 must index the same physical TLB
                                   table as core/cpu.h (hv_tlb_phys_table).
                               (2) try_unroll_back_branch must not unroll a loop whose early-exit merge target
                                   reuses a memory group's gaddend slot from iteration 1 (different-page nodes). */
                            {
                                hv_knob[HV_K_EL0WINDOW] = 0;
                                hv_knob[HV_K_WIN2] = 0;
                                hv_knob[HV_K_GROUPS] = 1;
                                hv_knob[HV_K_COMPACT] = 1;
                                hv_window_pool_free(&wm);
                                hv_flush_blocks(&wm);
                                hv_tlb_flush(&wcpu);
                                uint64_t end_val = 0x80a0deadbeef55aaull;
                                memcpy(wmem + (pa_w1 - PT_PA) + 0x3ff0u, &end_val, 8);
                                uint32_t prog80a[] = {
                                    0xf9400002u, /* ldr x2, [x0] (x0 = win1_va + 0x3ff0 -> slow_thunk recheck) */
                                    0xd503201fu, /* nop (stop_pc) */
                                };
                                memcpy(wmem + (pa_c78 - PT_PA) + 0x600u, prog80a, sizeof prog80a);
                                wcpu.pc = code78_va + 0x600u;
                                wcpu.x[0] = win1_va + 0x3ff0ull;
                                wcpu.x[2] = 0;
                                wm.stop_pc = code78_va + 0x604u;
                                hv_run(&wcpu);
                                /* Run a second time with warm EL0 TLB so slow_thunk recheck path executes (0 refills). */
                                wm.stats_interval = 1;
                                wm.stats.refills = 0;
                                wcpu.pc = code78_va + 0x600u;
                                wcpu.x[2] = 0;
                                hv_run(&wcpu);
                                wm.stats_interval = 0;
                                checks++;
                                if (wcpu.x[2] != end_val || wm.stats.refills != 0) {
                                    printf("  FAIL Wave 80A slow_thunk page-end recheck got %llx refills=%llu want %llx/0\n",
                                           (unsigned long long)wcpu.x[2], (unsigned long long)wm.stats.refills,
                                           (unsigned long long)end_val);
                                    failures++;
                                }

                                /* Linked-list search across bkt_a (addend A) -> bkt_b (addend B != A). */
                                uint64_t *n1 = (uint64_t *)(wmem + (pa_a0 - PT_PA));
                                uint64_t *n2 = (uint64_t *)(wmem + (pa_b0 - PT_PA));
                                n1[0] = 1; n1[1] = 0x1111222233334444ull; n1[5] = bkt_b;
                                n2[0] = 2; n2[1] = 0x5555666677778888ull; n2[5] = 0;
                                uint32_t prog80u[] = {
                                    0xb9400109u, /* 0: loop: ldr w9, [x8, #0]  (group 0 start) */
                                    0x6b14013fu, /* 1: cmp w9, w20 */
                                    0x540000a0u, /* 2: b.eq +20 (insn 7: found) */
                                    0xf9401508u, /* 3: ldr x8, [x8, #40] (group 0 member, updates x8) */
                                    0xb5ffff88u, /* 4: cbnz x8, -16 (insn 0: loop) */
                                    0xd2800002u, /* 5: mov x2, #0 */
                                    0x14000002u, /* 6: b +8 (insn 8: done) */
                                    0xf9400502u, /* 7: found: ldr x2, [x8, #8] (group 0 member!) */
                                    0xd503201fu, /* 8: done: nop (stop_pc) */
                                };
                                memcpy(wmem + (pa_c78 - PT_PA) + 0x700u, prog80u, sizeof prog80u);
                                int saved_sb = hv_knob[HV_K_SUPERBLOCKS];
                                hv_knob[HV_K_SUPERBLOCKS] = 1;
                                hv_flush_blocks(&wm);
                                wcpu.pc = code78_va + 0x700u;
                                wcpu.x[8] = bkt_a;
                                wcpu.x[20] = 2;
                                wcpu.x[2] = 0;
                                wm.stop_pc = code78_va + 0x720u;
                                hv_run(&wcpu);
                                hv_knob[HV_K_SUPERBLOCKS] = saved_sb;
                                checks++;
                                if (wcpu.x[2] != n2[1]) {
                                    printf("  FAIL Wave 80 unroll group-escape got %llx want %llx\n",
                                           (unsigned long long)wcpu.x[2], (unsigned long long)n2[1]);
                                    failures++;
                                }

                                /* Wave 81A regression: HV_EXIT_NOGROUP fallback at g->first == 0 and g->first > 0
                                   across a 16 KB page boundary with distinct addends, with HV_PA_TPL=1 active. */
                                {
                                    uint64_t *pa0 = (uint64_t *)(wmem + (pa_a0 - PT_PA) + 0x3ff8u);
                                    uint64_t *pa1 = (uint64_t *)(wmem + (pa_a1 - PT_PA) + 0x0000u);
                                    uint64_t *pa1_b = (uint64_t *)(wmem + (pa_a1 - PT_PA) + 0x0008u);
                                    *pa0 = 0x1122334455667788ull;
                                    *pa1 = 0x99aabbccddeeff00ull;
                                    *pa1_b = 0;
                                    uint32_t prog81a[] = {
                                        0xf9400002u, /* 0: ldr x2, [x0, #0]  (group 0 start at g->first==0) */
                                        0xf9400403u, /* 1: ldr x3, [x0, #8]  (crosses into bkt_a+0x4000) */
                                        0xf9000804u, /* 2: str x4, [x0, #16] (store on 2nd page) */
                                        0x910004a5u, /* 3: add x5, x5, #1 */
                                        0xd503201fu, /* 4: nop (stop_pc) */
                                    };
                                    memcpy(wmem + (pa_c78 - PT_PA) + 0x800u, prog81a, sizeof prog81a);
                                    int saved_tpl = hv_knob[HV_K_PATPL];
                                    hv_knob[HV_K_PATPL] = 1;
                                    hv_flush_blocks(&wm);
                                    wm.stats_interval = 1;
                                    uint64_t ool0 = wm.stats.words_ool;
                                    /* First run same-page so grouped block + PA template are compiled first. */
                                    wcpu.pc = code78_va + 0x800u;
                                    wcpu.x[0] = bkt_a + 0x100u;
                                    wcpu.x[4] = 0xdeadbeefcafebabeull;
                                    wcpu.x[5] = 0;
                                    wm.stop_pc = code78_va + 0x810u;
                                    hv_run(&wcpu);
                                    uint64_t ool_grouped = wm.stats.words_ool - ool0;
                                    /* Second & third runs cross the 16 KB page boundary -> HV_EXIT_NOGROUP. */
                                    for (int rep = 0; rep < 2; rep++) {
                                        wcpu.pc = code78_va + 0x800u;
                                        wcpu.x[0] = bkt_a + 0x3ff8ull;
                                        wcpu.x[2] = wcpu.x[3] = 0;
                                        wcpu.x[4] = 0xfeedface00000000ull + (uint64_t)rep;
                                        hv_run(&wcpu);
                                    }
                                    wm.stats_interval = 0;
                                    hv_knob[HV_K_PATPL] = saved_tpl;
                                    checks += 2;
                                    if (wcpu.x[2] != *pa0 || wcpu.x[3] != *pa1 || *pa1_b != 0xfeedface00000001ull || wcpu.x[5] != 3) {
                                        printf("  FAIL Wave 81A nogroup cross-page got x2=%llx x3=%llx mem=%llx x5=%llu\n",
                                               (unsigned long long)wcpu.x[2], (unsigned long long)wcpu.x[3],
                                               (unsigned long long)*pa1_b, (unsigned long long)wcpu.x[5]);
                                        failures++;
                                    }
                                    if (ool_grouped > 48) {
                                        printf("  FAIL Wave 81A cold bloat too large: ool_grouped=%llu words (expected <= 48)\n",
                                               (unsigned long long)ool_grouped);
                                        failures++;
                                    }
                                }

                                /* Wave 82.1 regressions (HV_EL0_WINDOW=2, HV_WIN2=0, HV_COMPACT=1):
                                   (1) Top 32 KB of [4 GB, 6 GB) (e.g. 0x17fffedd7 macOS stack) must map cleanly
                                       inside the window without overflowing past the mmap reservation (SIGBUS).
                                   (2) Out-of-window OOL_GROUP cold SW-TLB misses (both o->addr == X0 and o->addr == HV_SCR0
                                       when lo != 0) must refill via ISLAND_GREFILL with 0 HV_EXIT_NOGROUP exits. */
                                {
                                    hv_knob[HV_K_EL0WINDOW] = 2;
                                    hv_knob[HV_K_WIN2] = 0;
                                    hv_knob[HV_K_GROUPS] = 1;
                                    hv_knob[HV_K_COMPACT] = 1;
                                    hv_window_pool_free(&wm);
                                    hv_flush_blocks(&wm);
                                    hv_tlb_flush(&wcpu);
                                    if (hv_window_reserve(&wm, 1) != 0 || !wm.win_pool) {
                                        printf("  FAIL Wave 82.1 HV_EL0_WINDOW=2 reserve failed\n");
                                        failures++;
                                    } else {
                                        uint64_t top_pg = 0x17fffc000ull; /* top 16 KB of [4 GB, 6 GB) */
                                        map(r77, 14, 48, top_pg, 3, pa_c1 | PAGE | AF | AP(1) | UXN, 0);
                                        hv_window_attach(&wcpu);
                                        uint8_t *top_mem = wmem + (pa_c1 - PT_PA);
                                        top_mem[0x2dd7u] = 0xa5u;
                                        uint64_t *a0_mem = (uint64_t *)(wmem + (pa_a0 - PT_PA));
                                        uint64_t *b0_mem = (uint64_t *)(wmem + (pa_b0 - PT_PA));
                                        a0_mem[0] = 0x1111222233334444ull;
                                        a0_mem[1] = 0x5555666677778888ull;
                                        b0_mem[2] = 0x9999aaaabbbbccccull;
                                        b0_mem[3] = 0xddddeeeeffff0001ull;
                                        uint32_t prog82[] = {
                                            0x39400002u, /* 0: ldrb w2, [x0]     (top-32KB 0x17fffedd7) */
                                            0x39000403u, /* 1: strb w3, [x0, #1] (top-32KB write) */
                                            0xf9400024u, /* 2: ldr x4, [x1, #0]  (OOL_GROUP lo==0, o->addr==x1, cold bkt_a) */
                                            0xf9400425u, /* 3: ldr x5, [x1, #8] */
                                            0xf9400906u, /* 4: ldr x6, [x8, #16] (OOL_GROUP lo==16, o->addr==HV_SCR0, cold bkt_b) */
                                            0xf9400d07u, /* 5: ldr x7, [x8, #24] */
                                            0xd503201fu, /* 6: nop (stop_pc) */
                                        };
                                        memcpy(wmem + (pa_c78 - PT_PA) + 0x900u, prog82, sizeof prog82);
                                        wm.stats_interval = 1;
                                        uint64_t tr0 = wm.stats.translations;
                                        uint64_t rf0 = wm.stats.refills;
                                        wcpu.pc = code78_va + 0x900u;
                                        wcpu.x[0] = 0x17fffedd7ull;
                                        wcpu.x[1] = bkt_a;
                                        wcpu.x[8] = bkt_b;
                                        wcpu.x[3] = 0x5au;
                                        wcpu.x[4] = wcpu.x[5] = wcpu.x[6] = wcpu.x[7] = 0;
                                        wm.stop_pc = code78_va + 0x918u;
                                        hv_run(&wcpu);
                                        uint64_t tr_used = wm.stats.translations - tr0;
                                        uint64_t rf_used = wm.stats.refills - rf0;
                                        wm.stats_interval = 0;
                                        checks += 2;
                                        if (wcpu.x[2] != 0xa5u || top_mem[0x2dd8u] != 0x5au ||
                                            wcpu.x[4] != a0_mem[0] || wcpu.x[5] != a0_mem[1] ||
                                            wcpu.x[6] != b0_mem[2] || wcpu.x[7] != b0_mem[3]) {
                                            printf("  FAIL Wave 82.1 top-of-window / OOL_GROUP mismatch: x2=%llx m=%x x4=%llx x6=%llx\n",
                                                   (unsigned long long)wcpu.x[2], top_mem[0x2dd8u],
                                                   (unsigned long long)wcpu.x[4], (unsigned long long)wcpu.x[6]);
                                            failures++;
                                        }
                                        if (tr_used != 1 || rf_used < 2) {
                                            printf("  FAIL Wave 82.1 OOL_GROUP nogroup/refill check: tr=%llu rf=%llu (expected tr=1 rf>=2)\n",
                                                   (unsigned long long)tr_used, (unsigned long long)rf_used);
                                            failures++;
                                        }
                                    }
                                }
                                /* Wave 84 regression: HV_EL0_WINDOW=3 attaches swin-only cleanly (no win_pool),
                                   discovers RO shared chunks via hv_swin_note_refill, and handles dynamic/TEST3 loads
                                   and groups without emitting bogus put_win_check(..., 3). */
                                {
                                    int saved_k3 = hv_knob[HV_K_TEST3];
                                    hv_knob[HV_K_EL0WINDOW] = 3;
                                    hv_knob[HV_K_WIN2] = 0;
                                    hv_knob[HV_K_GROUPS] = 1;
                                    hv_knob[HV_K_COMPACT] = 1;
                                    hv_window_pool_free(&wm);
                                    hv_flush_blocks(&wm);
                                    hv_tlb_flush(&wcpu);
                                    checks += 2;
                                    if (hv_window_reserve(&wm, 1) != 0 || !wm.swin || wm.win_pool != NULL ||
                                        hv_window_attach(&wcpu) != 0) {
                                        printf("  FAIL Wave 84 HV_EL0_WINDOW=3 reserve/attach failed\n");
                                        failures++;
                                    } else {
                                        uint32_t prog84[] = {
                                            0xf9400024u, /* 0: ldr x4, [x1, #0]  (dynamic EL0 group) */
                                            0xf9400425u, /* 1: ldr x5, [x1, #8] */
                                            0xd503201fu, /* 2: nop (stop_pc) */
                                        };
                                        memcpy(wmem + (pa_c78 - PT_PA) + 0x980u, prog84, sizeof prog84);
                                        hv_knob[HV_K_TEST3] = 1;
                                        wcpu.pc = code78_va + 0x980u;
                                        wcpu.x[1] = bkt_a;
                                        wcpu.x[4] = wcpu.x[5] = 0;
                                        wm.stop_pc = code78_va + 0x988u;
                                        hv_run(&wcpu);
                                        hv_knob[HV_K_TEST3] = saved_k3;
                                        uint64_t *a0_mem = (uint64_t *)(wmem + (pa_a0 - PT_PA));
                                        if (wcpu.x[4] != a0_mem[0] || wcpu.x[5] != a0_mem[1]) {
                                            printf("  FAIL Wave 84 HV_EL0_WINDOW=3 TEST3 load mismatch: x4=%llx x5=%llx\n",
                                                   (unsigned long long)wcpu.x[4], (unsigned long long)wcpu.x[5]);
                                            failures++;
                                        }
                                    }
                                    /* Wave 84B regression: nuser_fills > HV_USER_FILLS overflow must clear shared_fills
                                       and shared_kept_ttbr0 on hv_tlb_flush_user_switch (never leave stale tracking). */
                                    int saved_sk = hv_knob[HV_K_SHAREDKEEP];
                                    hv_knob[HV_K_SHAREDKEEP] = 1;
                                    hv_knob[HV_K_EL0WINDOW] = 0;
                                    hv_window_pool_free(&wm);
                                    hv_tlb_flush(&wcpu);
                                    wcpu.pc_state->shared_kept_ttbr0 = wcpu.ttbr0_el1;
                                    wcpu.nshared_fills = 1;
                                    wcpu.shared_fills[0] = 0;
                                    wcpu.shared_chunks_used[0] = 1;
                                    wcpu.nuser_fills = HV_USER_FILLS + 1;
                                    hv_tlb_flush_user_switch(&wcpu);
                                    checks++;
                                    if (wcpu.nshared_fills != 0 || wcpu.shared_chunks_used[0] != 0 ||
                                        wcpu.pc_state->shared_kept_ttbr0 != 0) {
                                        printf("  FAIL Wave 84B overflow left stale shared_fills=%u chunks=%llx kept=%llx\n",
                                               wcpu.nshared_fills, (unsigned long long)wcpu.shared_chunks_used[0],
                                               (unsigned long long)wcpu.pc_state->shared_kept_ttbr0);
                                        failures++;
                                    }
                                    hv_knob[HV_K_SHAREDKEEP] = saved_sk;

                                    /* Wave 85B: win2_hot pin_win (x13=win2_base) + WinProof (kind=2) reuse.
                                       3 consecutive loads on non-SP base x1 at a latched win2a bucket must
                                       elide tag/range checks and base reloads on loads 2 & 3 (1 hot insn each),
                                       while an out-of-win2a base (in win1) exits cleanly on cold rejoin and
                                       loads the exact values without misusing win2_base. */
                                    {
                                        hv_knob[HV_K_EL0WINDOW] = 2;
                                        hv_knob[HV_K_WIN2] = 32;
                                        hv_knob[HV_K_WIN2FIRST] = 1;
                                        hv_knob[HV_K_GROUPS] = 0;
                                        hv_window_pool_free(&wm);
                                        hv_flush_blocks(&wm);
                                        hv_tlb_flush(&wcpu);
                                        if (hv_window_reserve(&wm, 1) == 0) {
                                            hv_window_attach(&wcpu);
                                            hv_window_switch(&wcpu, 0, wcpu.ttbr0_el1, 1, 0, 0, NULL, 0);
                                            uint64_t *a0_mem = (uint64_t *)(wmem + (pa_a0 - PT_PA));
                                            a0_mem[0] = 0x1122334455667788ull;
                                            a0_mem[1] = 0x99aabbccddeeff00ull;
                                            a0_mem[2] = 0xdeadbeefcafebabeull;
                                            /* Prime win2a latch on bkt_a (>=64 GB) */
                                            for (int k = 0; k < 32 && wcpu.win2_tag != (bkt_a >> 32); k++)
                                                hv_window_note_hi_refill(&wcpu, bkt_a);
                                            uint32_t prog85[] = {
                                                0xf9400024u, /* ldr x4, [x1, #0]  */
                                                0xf9400425u, /* ldr x5, [x1, #8]  */
                                                0xf9400826u, /* ldr x6, [x1, #16] */
                                                0xd503201fu, /* nop (stop_pc)     */
                                            };
                                            memcpy(wmem + (pa_c78 - PT_PA) + 0x9c0u, prog85, sizeof prog85);
                                            wcpu.pc = code78_va + 0x9c0u;
                                            wcpu.x[1] = bkt_a;
                                            wcpu.x[4] = wcpu.x[5] = wcpu.x[6] = 0;
                                            wm.stop_pc = code78_va + 0x9ccu;
                                            hv_run(&wcpu);
                                            checks++;
                                            if (wcpu.win2_tag != (bkt_a >> 32) || wcpu.x[4] != a0_mem[0] || wcpu.x[5] != a0_mem[1] || wcpu.x[6] != a0_mem[2]) {
                                                printf("  FAIL Wave 85B win2_hot WinProof win2a hit: tag=%llx x4=%llx x5=%llx x6=%llx\n",
                                                       (unsigned long long)wcpu.win2_tag,
                                                       (unsigned long long)wcpu.x[4], (unsigned long long)wcpu.x[5], (unsigned long long)wcpu.x[6]);
                                                failures++;
                                            }
                                            /* Verify WinProof + pin_win elided loads 2 & 3 tag checks: exactly 1 EOR_LSR #32 in hot block */
                                            uint64_t va85 = code78_va + 0x9c0u, pa85 = pa_c78 + 0x9c0u;
                                            HvBlock *b85 = hv_block_find_live(&wm, hv_block_hash(va85, pa85, 0), va85, pa85, 0);
                                            checks++;
                                            if (!b85) {
                                                printf("  FAIL Wave 85B block not found\n");
                                                failures++;
                                            } else {
                                                int eor_lsr_cnt = 0;
                                                size_t max_w = (size_t)((wm.jit.base + wm.jit.used) - b85->code);
                                                if (max_w > 64) max_w = 64;
                                                for (size_t wi = 0; wi < max_w; wi++) {
                                                    if ((b85->code[wi] & 0xffc0fc00u) == (0xca400000u | (32u << 10))) eor_lsr_cnt++;
                                                }
                                                if (eor_lsr_cnt != 1) {
                                                    printf("  FAIL Wave 85B expected 1 win2 EOR_LSR check in hot block, got %d (max_w=%zu)\n", eor_lsr_cnt, max_w);
                                                    failures++;
                                                }
                                            }
                                            /* Verify cold fallback when x1 points into win1 ([4 GB, 6 GB)) instead of win2a */
                                            uint64_t *w1_mem = (uint64_t *)(wmem + (pa_c78 - PT_PA) + 0x2000u);
                                            w1_mem[0] = 0xaaaa111122223333ull;
                                            w1_mem[1] = 0xbbbb444455556666ull;
                                            w1_mem[2] = 0xcccc777788889999ull;
                                            wcpu.pc = code78_va + 0x9c0u;
                                            wcpu.x[1] = code78_va + 0x2000u;
                                            wcpu.x[4] = wcpu.x[5] = wcpu.x[6] = 0;
                                            wm.stop_pc = code78_va + 0x9ccu;
                                            hv_run(&wcpu);
                                            checks++;
                                            if (wcpu.x[4] != w1_mem[0] || wcpu.x[5] != w1_mem[1] || wcpu.x[6] != w1_mem[2]) {
                                                printf("  FAIL Wave 85B win2_hot WinProof win1 fallback: x4=%llx x5=%llx x6=%llx\n",
                                                       (unsigned long long)wcpu.x[4], (unsigned long long)wcpu.x[5], (unsigned long long)wcpu.x[6]);
                                                failures++;
                                            }
                                        }
                                        hv_knob[HV_K_WIN2] = 0;
                                        hv_knob[HV_K_WIN2FIRST] = 0;
                                        hv_knob[HV_K_GROUPS] = 1;
                                    }

                                    /* Wave 85A: flat tseg_edges + per-segment xnodes/xpages eviction invariants:
                                       evicting a source segment clears its xhead/slots and invalidates its outgoing
                                       tseg_edges via seg_epoch; evicting a target segment unchains only live edges
                                       still pointing into it (skipping epoch-stale and re-chained edges). */
                                    {
                                        hv_knob[HV_K_EL0WINDOW] = 0;
                                        hv_window_pool_free(&wm);
                                        hv_flush_blocks(&wm);
                                        if (wm.jit.nseg >= 4 && wm.jit.seg_words >= 4) {
                                            HvRam *rr = &wm.ram[0];
                                            uint32_t s_src = 0, s_dst = 1, s_other = 2;
                                            uint32_t *c_src = wm.jit.base + (size_t)s_src * wm.jit.seg_words;
                                            uint32_t *c_dst = wm.jit.base + (size_t)s_dst * wm.jit.seg_words;
                                            uint32_t *c_oth = wm.jit.base + (size_t)s_other * wm.jit.seg_words;
                                            uint32_t idx_live = 10, idx_rechain = 11, idx_stale = 12;
                                            /* Slot idx_live in s_src -> s_dst (should be unchained when s_dst is evicted) */
                                            wm.slots[idx_live] = (uint64_t)(uintptr_t)c_dst;
                                            wm.slot_site[idx_live] = hv_slot_enc(&wm, c_src);
                                            wm.slot_stub[idx_live] = hv_slot_enc(&wm, c_src + 2);
                                            wm.slot_xpa[idx_live] = hv_xpa_enc(&wm, rr, 10, rr->pa + (10ull << 14));
                                            hv_slot_tlist_insert(&wm, s_src, s_dst, idx_live);
                                            hv_slot_xlist_insert(&wm, s_src, rr, 10, idx_live);
                                            /* Slot idx_rechain in s_src: recorded into s_dst, then re-chained to s_other */
                                            wm.slots[idx_rechain] = (uint64_t)(uintptr_t)c_oth;
                                            wm.slot_site[idx_rechain] = hv_slot_enc(&wm, c_src + 4);
                                            wm.slot_stub[idx_rechain] = hv_slot_enc(&wm, c_src + 6);
                                            hv_slot_tlist_insert(&wm, s_src, s_dst, idx_rechain);
                                            /* Slot idx_stale in s_other: recorded into s_dst, then s_other epoch bumps (simulating s_other evicted + slot reused) */
                                            wm.slots[idx_stale] = (uint64_t)(uintptr_t)c_dst;
                                            wm.slot_site[idx_stale] = hv_slot_enc(&wm, c_oth);
                                            wm.slot_stub[idx_stale] = hv_slot_enc(&wm, c_oth + 2);
                                            hv_slot_tlist_insert(&wm, s_other, s_dst, idx_stale);
                                            wm.jit.seg_epoch[s_other]++;
                                            /* Force hv_evict_blocks to pick s_dst (age it oldest & zero its hits) */
                                            wm.evict_seq = wm.jit.nseg + 10;
                                            for (uint32_t si = 0; si < wm.jit.nseg; si++) wm.seg_age[si] = wm.evict_seq;
                                            wm.seg_age[s_dst] = 0;
                                            wm.seg_tchains[s_dst] = 0;
                                            hv_evict_blocks(&wm);
                                            checks += 3;
                                            if (wm.slots[idx_live] != 0 || wm.slot_xpa[idx_live] != 0) {
                                                printf("  FAIL Wave 85A live incoming edge was not unchained on target evict\n");
                                                failures++;
                                            }
                                            if (wm.slots[idx_rechain] != (uint64_t)(uintptr_t)c_oth) {
                                                printf("  FAIL Wave 85A re-chained edge to s_other was clobbered\n");
                                                failures++;
                                            }
                                            if (wm.slots[idx_stale] != (uint64_t)(uintptr_t)c_dst) {
                                                printf("  FAIL Wave 85A epoch-stale edge clobbered reused slot\n");
                                                failures++;
                                            }
                                            /* Now evict s_src and verify xhead[s_src][10] is cleared in O(pages) */
                                            wm.seg_xpages_len[s_src] = wm.seg_xpages_len[s_src];
                                            wm.evict_seq += 10;
                                            for (uint32_t si = 0; si < wm.jit.nseg; si++) wm.seg_age[si] = wm.evict_seq;
                                            wm.seg_age[s_src] = 0;
                                            hv_evict_blocks(&wm);
                                            checks++;
                                            if ((rr->xhead[s_src] && rr->xhead[s_src][10] != 0) || wm.seg_xnodes_len[s_src] != 0 || wm.seg_xpages_len[s_src] != 0) {
                                                printf("  FAIL Wave 85A source segment evict left stale xhead/xnodes/xpages\n");
                                                failures++;
                                            }
                                        }
                                    }
                                }
                            }

                            hv_knob[HV_K_GROUPS] = 1;
                            wm.stats_interval = 0;
                        }
                    }
                    /* Quick smoke check for HV_EL0_WINDOW=4 ([4 GB, 8 GB)). */
                    hv_knob[HV_K_EL0WINDOW] = 4;
                    hv_window_pool_free(&wm);
                    hv_flush_blocks(&wm);
                    checks++;
                    if (hv_window_reserve(&wm, 1) != 0 || wm.swin != NULL || !wm.win_pool) {
                        printf("  FAIL Wave 70B HV_EL0_WINDOW=4 reserve failed\n");
                        failures++;
                    }
                }

                sigaction(SIGBUS, &old_bus, NULL);
                sigaction(SIGSEGV, &old_segv, NULL);
                sigaltstack(&old_ss, NULL);
                win2_sig_m = NULL;
                hv_window_pool_free(&wm);
                free(wmem);
                pt = saved_pt;
                pt_next = saved_pt_next;
            }
            hv_machine_free(&wm);
        }
        hv_knob[HV_K_EL0WINDOW] = saved_win;
        hv_knob[HV_K_WIN2] = saved_w2;
        hv_knob[HV_K_GROUPS] = saved_grp;
        hv_knob[HV_K_COMPACT] = saved_cmp;
        hv_knob[HV_K_WIN2FIRST] = saved_w2f;
    }

    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
