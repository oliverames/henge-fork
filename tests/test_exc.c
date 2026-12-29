#include "harness.h"
#include "mmu.h"
#include "translate.h"

#include <mach/mach_time.h>
#include <stdlib.h>

DECLARE_PROGRAM(p_svc);
DECLARE_PROGRAM(p_brk_undef);
DECLARE_PROGRAM(p_dabt);
DECLARE_PROGRAM(p_el0);
DECLARE_PROGRAM(p_sysregs);
DECLARE_PROGRAM(p_sysreg_fast);
DECLARE_PROGRAM(p_sysreg_el0);
DECLARE_PROGRAM(p_irq);
DECLARE_PROGRAM(p_fptrap);
DECLARE_PROGRAM(p_psci);
DECLARE_PROGRAM(p_smc);
DECLARE_PROGRAM(p_smc_nomaint);
extern const char exc_programs_begin[], exc_programs_finish[];
extern const char w77_vec_begin[], w77_vec_end[];
extern const char w77_el1_dabt_begin[], w77_el1_dabt_end[];
extern const char w77_el0_dabt_begin[], w77_el0_dabt_end[];
extern const char w77_eret_irq_begin[], w77_eret_irq_end[];

#define ACK_PA 0x20000000ull

static HvMachine m;
static uint8_t *stack;
static int failures, checks;

static void ack_write(void *opaque, uint64_t off, uint64_t val, unsigned size) {
    (void)size;
    ((HvMachine *)opaque)->percpu[0].irq_line = off ? (int)(val & 1) : 0;
}

static void check(const char *prog, const char *what, uint64_t got, uint64_t want) {
    checks++;
    if (got != want) {
        printf("  %s: %s = %llx, expected %llx\n", prog, what, (unsigned long long)got, (unsigned long long)want);
        failures++;
    }
}

static int run(const TestProgram *p, HvCpu *cpu, uint64_t x9) {
    static HvCpu init;
    memset(&init, 0, sizeof init);
    seed_cpu(&init, 5, (uint64_t)(uintptr_t)stack + 32768);
    init.x[9] = x9;
    init.x[19] = ACK_PA;
    int before = failures;
    if (run_jit(&m, p, &init, cpu, NULL)) failures++;
    return failures != before;
}

#define ADDR(sym) ((uint64_t)(uintptr_t)(sym))

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    hv_machine_init(&m, 4 << 20);
    stack = aligned_alloc(16384, 65536);
    hv_machine_add_ram(&m, ADDR(exc_programs_begin), exc_programs_finish - exc_programs_begin,
                       (void *)exc_programs_begin, 1);
    hv_machine_add_ram(&m, ADDR(stack), 65536, stack, 0);
    hv_machine_add_mmio(&m, ACK_PA, 0x1000, &m, NULL, ack_write, "irq ack");
    m.trace = getenv("HV_TRACE") != NULL;
    static HvCpu c;

    static const TestProgram svc = TEST_PROGRAM(p_svc);
    static HvCpu seeded_check;
    seed_cpu(&seeded_check, 5, 0);
    if (!run(&svc, &c, 0)) {
        check("svc", "ESR", c.x[1], 0x56000042);
        check("svc", "ELR", c.x[2], c.x[6]);
        check("svc", "SPSR", c.x[3], 0x800003c5);
        check("svc", "NZCV after ERET", c.x[4], 0x80000000);
        check("svc", "vector", c.x[7], 0x200);
        check("svc", "count", c.x[24], 1);
        int v_ok = 1;
        for (int vi = 0; vi < 32; vi++)
            if (c.v[vi] != seeded_check.v[vi]) v_ok = 0;
        check("svc", "SIMD v0..v31 preserved across zero-NEON SVC/ERET", v_ok, 1);
    }

    static const TestProgram bu = TEST_PROGRAM(p_brk_undef);
    if (!run(&bu, &c, 0)) {
        check("brk", "ESR", c.x[1], 0xf2000007);
        check("brk", "ELR", c.x[2], c.x[3]);
        check("udf", "ESR", c.x[4], 0x02000000);
        check("udf", "ELR", c.x[5], c.x[6]);
    }

    static const TestProgram da = TEST_PROGRAM(p_dabt);
    if (!run(&da, &c, 0)) {
        check("dabt", "load ESR", c.x[1], 0x96000010);
        check("dabt", "load FAR", c.x[2], 0x10000);
        check("dabt", "ELR", c.x[3], c.x[4]);
        check("dabt", "store ESR (WnR)", c.x[5], 0x96000050);
        check("dabt", "store FAR", c.x[6], 0x10010);
        check("dabt", "no writeback on a fault", c.x[10], 0x10000);
    }

    static const TestProgram el0 = TEST_PROGRAM(p_el0);
    uint64_t sp0 = ADDR(stack) + 8192;
    uint64_t sp1 = ADDR(stack) + 32768;
    if (!run(&el0, &c, sp0)) {
        check("el0", "SP at EL0", c.x[10], sp0);
        check("el0", "SVC vector (lower EL)", c.x[13], 0x400);
        check("el0", "MRS SCTLR_EL1 at EL0: ESR", c.x[14], 0x02000000);
        check("el0", "MRS SCTLR_EL1 at EL0: vector", c.x[15], 0x400);
        check("el0", "TPIDR_EL0 write/read", c.x[18], 0x55);
        check("el0", "still at EL0", c.el, 0);
        check("el0", "SP_EL1 banked", c.sp_el1, sp1);
        check("el0", "exceptions", c.x[24], 2);
    }

    static const TestProgram sr = TEST_PROGRAM(p_sysregs);
    static HvCpu seeded;
    seed_cpu(&seeded, 5, 0);
    if (!run(&sr, &c, 0)) {
        check("sysregs", "TPIDR_EL1", c.x[2], seeded.x[1]);
        check("sysregs", "CurrentEL", c.x[3], 4);
        check("sysregs", "DAIF after set", c.x[4], 0x3c0);
        check("sysregs", "DAIF after clr", c.x[5], 0x300);
        check("sysregs", "NZCV", c.x[7], 0x60000000);
        check("sysregs", "CNTVCT advances", c.x[9] > c.x[8], 1);
        check("sysregs", "CNTFRQ", c.x[10], 24000000);
        check("sysregs", "16K granule advertised", (c.x[11] >> 20) & 0xf, 1);
        check("sysregs", "SP_EL0 via SPSel", c.x[12], 0);
        check("sysregs", "SP_EL1 via SPSel", c.x[13], sp1);
        check("sysregs", "MIDR implementer", c.x[14] >> 24, 0x61);
        check("sysregs", "FPCR", c.x[17], 1u << 24);
        check("sysregs", "VBAR", c.x[18], c.vbar_el1);
        check("sysregs", "CNTV_CVAL", c.x[21], 0x123);
        check("sysregs", "CNTV_CTL ISTATUS", c.x[23], 5);
    }
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    check("host", "mach_absolute_time is 24 MHz (timebase 125/3)", (uint64_t)tb.numer * 1000 + tb.denom, 125003);

    static const TestProgram sf = TEST_PROGRAM(p_sysreg_fast);
    m.stats_interval = 1000000;
    uint64_t mrs0 = m.stats.helper[HV_OP_MRS], msr0 = m.stats.helper[HV_OP_MSR];
    uint64_t f2 = m.stats.flush_why[2], f3 = m.stats.flush_why[3];
    if (!run(&sf, &c, 0)) {
        m.stats_interval = 0;
        check("sysreg_fast", "UAO #1", c.x[1], 1u << 23);
        check("sysreg_fast", "UAO #0", c.x[2], 0);
        check("sysreg_fast", "UAO reg", c.x[3], 1u << 23);
        check("sysreg_fast", "CONTEXTIDR_EL1", c.x[4], 0x1234);
        check("sysreg_fast", "ACTLR_EL1", c.x[5], 0x5678);
        check("sysreg_fast", "AMAIR_EL1", c.x[6], 0x9abc);
        check("sysreg_fast", "MDSCR_EL1", c.x[7], 0xdef0);
        check("sysreg_fast", "VBAR_EL1 mask", c.x[9], c.x[8]);
        check("sysreg_fast", "CNTKCTL_EL1", c.x[10], 3);
        check("sysreg_fast", "el0_cnt mirrored", c.el0_cnt, 3);
        check("sysreg_fast", "DCZID_EL0", c.x[11], 4);
        check("sysreg_fast", "OSLSR_EL1", c.x[12], 8);
        check("sysreg_fast", "PAuth key read", c.x[13], 0);
        check("sysreg_fast", "PMU read", c.x[14], 0);
        check("sysreg_fast", "impdef read", c.x[15], 0);
        check("sysreg_fast", "SCTLR PAC inline bits", c.x[18], (c.x[17] | (1ull << 31) | 0x180) & ~0x20ull);
        check("sysreg_fast", "NZCV preserved", c.x[19], 0xa0000000);
        check("sysreg_fast", "SCTLR WXN slow", c.x[20], c.x[18] | (1ull << 19));
        check("sysreg_fast", "TTBR1 changed slow", c.x[21], c.x[16] ^ 0x1000);
        check("sysreg_fast", "0 MRS traps", m.stats.helper[HV_OP_MRS] - mrs0, 0);
        check("sysreg_fast", "only 2 slow MSR traps (WXN + TTBR1)", m.stats.helper[HV_OP_MSR] - msr0, 2);
        check("sysreg_fast", "SCTLR WXN TLB flush", m.stats.flush_why[2] - f2, 1);
        check("sysreg_fast", "TTBR1 changed TLB flush", m.stats.flush_why[3] - f3, 1);
    }
    m.stats_interval = 0;

    static const TestProgram se = TEST_PROGRAM(p_sysreg_el0);
    if (!run(&se, &c, 0)) {
        check("sysreg_el0", "CNTFRQ EL1", c.x[0], 24000000);
        check("sysreg_el0", "DCZID EL0", c.x[1], 4);
        check("sysreg_el0", "CNTFRQ EL0", c.x[2], 24000000);
        check("sysreg_el0", "2 UNDEF traps (PAuth+UAO)", c.x[24], 2);
        check("sysreg_el0", "last ESR UNDEF", c.x[20], 0x02000000);
        check("sysreg_el0", "vector lower EL", c.x[25], 0x400);
    }

    static const TestProgram irq = TEST_PROGRAM(p_irq);
    m.percpu[0].irq_line = 1;
    if (!run(&irq, &c, 0)) {
        check("irq", "masked IRQ not taken across WFI", c.x[1], 0);
        check("irq", "taken after DAIFClr", c.x[2], 1);
        check("irq", "vector", c.x[3], 0x280);
        check("irq", "ELR = next instruction", c.x[4], c.x[5]);
        check("irq", "line acknowledged", m.percpu[0].irq_line, 0);
    }
    m.percpu[0].irq_line = 0;

    static const TestProgram fp = TEST_PROGRAM(p_fptrap);
    if (!run(&fp, &c, 0)) {
        check("fptrap", "ESR", c.x[1], 0x1fe00000);
        check("fptrap", "one trap", c.x[2], 1);
        double d1, d2, d0;
        memcpy(&d1, &seeded.v[1], 8);
        memcpy(&d2, &seeded.v[2], 8);
        d0 = d1 + d2;
        uint64_t want;
        memcpy(&want, &d0, 8);
        check("fptrap", "FADD retried", c.x[3], want);
    }

    static const TestProgram ps = TEST_PROGRAM(p_psci);
    if (!run(&ps, &c, 0)) {
        check("psci", "PSCI_VERSION", c.x[3], 0x10000);
        check("psci", "PSCI_FEATURES(CPU_ON)", c.x[2], 0);
    }

    /* Self-modifying code runs from a writable copy. */
    const TestProgram *smc_progs[2];
    static const TestProgram smc1 = TEST_PROGRAM(p_smc), smc2 = TEST_PROGRAM(p_smc_nomaint);
    smc_progs[0] = &smc1;
    smc_progs[1] = &smc2;
    uint8_t *code = aligned_alloc(16384, 16384);
    hv_machine_add_ram(&m, ADDR(code), 16384, code, 0);
    for (int i = 0; i < 2; i++) {
        const TestProgram *p = smc_progs[i];
        size_t len = (const char *)p->end - (const char *)p->start + 4;
        memcpy(code, p->start, len);
        hv_invalidate_code(&m, ADDR(code));
        TestProgram copy = {p->name, NULL, code, code + ((const char *)p->end - (const char *)p->start)};
        if (!run(&copy, &c, 0)) check(p->name, "1 then 2 after patching", c.x[1], 3);
    }

    /* Inline MRS ISR_EL1: 0 MRS helper traps, exact IRQ/FIQ bits, NZCV preserved. */
    {
        static const uint32_t isr_prog[] = {
            0xd2aa0000u, /* movz x0, #0x5000, lsl #16 (NZCV = 0x50000000: Z=1, V=1) */
            0xd51b4200u, /* msr nzcv, x0 */
            0xd538c101u, /* mrs x1, isr_el1 */
            0xd538c106u, /* mrs x6, isr_el1 (stolen reg) */
            0xd53b4202u, /* mrs x2, nzcv */
            0xd503201fu, /* nop (stop) */
        };
        memcpy(code, isr_prog, sizeof isr_prog);
        hv_invalidate_code(&m, ADDR(code));
        TestProgram tp = {"isr_inline", NULL, code, code + sizeof isr_prog - 4};
        m.stats_interval = 1000000;
        static const int cases[4][3] = {{0, 0, 0}, {1, 0, 0x80}, {0, 1, 0x40}, {3, 2, 0xc0}};
        for (int ci = 0; ci < 4; ci++) {
            m.percpu[0].irq_line = cases[ci][0];
            m.percpu[0].fiq_line = cases[ci][1];
            uint64_t mrs_before = m.stats.helper[HV_OP_MRS];
            if (!run(&tp, &c, 0)) {
                check("isr_inline", "x1 matches expected bits", c.x[1], (uint64_t)cases[ci][2]);
                check("isr_inline", "stolen x6 matches expected bits", c.x[6], (uint64_t)cases[ci][2]);
                check("isr_inline", "NZCV preserved", c.x[2], 0x50000000ull);
                check("isr_inline", "0 MRS helper traps", m.stats.helper[HV_OP_MRS] - mrs_before, 0);
            }
        }
        m.percpu[0].irq_line = 0;
        m.percpu[0].fiq_line = 0;
        m.stats_interval = 0;
    }

    /* Zero-NEON fast MSR TTBR0_EL1 (x0 fast path + x19 fallback): TTBR0 updates, NEON & NZCV preserved. */
    {
        static const uint32_t ttbr0_prog[] = {
            0xd2aa0003u, /* movz x3, #0x5000, lsl #16 (NZCV = 0x50000000) */
            0xd51b4203u, /* msr nzcv, x3 */
            0xd2800220u, /* movz x0, #0x11 */
            0xf2e00020u, /* movk x0, #0x1, lsl #48 (ASID 1, base 0x11) */
            0xd5182000u, /* msr ttbr0_el1, x0 (fast zero-NEON path) */
            0xd5382001u, /* mrs x1, ttbr0_el1 */
            0xd2800453u, /* movz x19, #0x22 */
            0xf2e00053u, /* movk x19, #0x2, lsl #48 (ASID 2, base 0x22) */
            0xd5182013u, /* msr ttbr0_el1, x19 (x19 fallback path) */
            0xd5382002u, /* mrs x2, ttbr0_el1 */
            0xd53b4204u, /* mrs x4, nzcv */
            0xd503201fu, /* nop (stop) */
        };
        memcpy(code, ttbr0_prog, sizeof ttbr0_prog);
        hv_invalidate_code(&m, ADDR(code));
        TestProgram tp = {"fast_ttbr0", NULL, code, code + sizeof ttbr0_prog - 4};
        hv_cpu_reset(&c, &m);
        __uint128_t v0_want = ((__uint128_t)0x0123456789abcdefull << 64) | 0xfedcba9876543210ull;
        __uint128_t v31_want = ((__uint128_t)0xdeadbeefcafebabeull << 64) | 0x1122334455667788ull;
        c.v[0] = v0_want;
        c.v[31] = v31_want;
        c.pc = ADDR(code);
        m.stop_pc = ADDR(code) + sizeof ttbr0_prog - 4;
        hv_run(&c);
        check("fast_ttbr0", "x1 after fast path", c.x[1], (1ull << 48) | 0x11ull);
        check("fast_ttbr0", "x2 after fallback path", c.x[2], (2ull << 48) | 0x22ull);
        check("fast_ttbr0", "NZCV preserved", c.x[4], 0x50000000ull);
        check("fast_ttbr0", "v0 low preserved", (uint64_t)c.v[0], (uint64_t)v0_want);
        check("fast_ttbr0", "v0 high preserved", (uint64_t)(c.v[0] >> 64), (uint64_t)(v0_want >> 64));
        check("fast_ttbr0", "v31 low preserved", (uint64_t)c.v[31], (uint64_t)v31_want);
        check("fast_ttbr0", "v31 high preserved", (uint64_t)(c.v[31] >> 64), (uint64_t)(v31_want >> 64));
        (void)tp;
    }

    /* Inline MRS CNTV_CTL_EL0 (flagless, 0 MRS traps) + zero-NEON fast MSR CNTV_TVAL_EL0. */
    {
        static const uint32_t timer_prog[] = {
            0xd2aa0003u, /* movz x3, #0x5000, lsl #16 (NZCV = 0x50000000) */
            0xd51b4203u, /* msr nzcv, x3 */
            0xd53be320u, /* mrs x0, cntv_ctl_el0 */
            0xd53be326u, /* mrs x6, cntv_ctl_el0 (stolen reg) */
            0xd2802001u, /* movz x1, #0x100 */
            0xd51be301u, /* msr cntv_tval_el0, x1 (fast zero-NEON path when disabled) */
            0xd53b4202u, /* mrs x2, nzcv */
            0xd503201fu, /* nop (stop) */
        };
        memcpy(code, timer_prog, sizeof timer_prog);
        hv_invalidate_code(&m, ADDR(code));
        m.stats_interval = 1000000;
        static const struct { uint64_t ctl, cval, want; } tcases[4] = {
            {0, 0, 0},
            {1, 0, 5},
            {3, 0, 7},
            {1, ~0ull, 1},
        };
        for (int ti = 0; ti < 4; ti++) {
            hv_cpu_reset(&c, &m);
            c.cntv_ctl = tcases[ti].ctl;
            c.cntv_cval = tcases[ti].cval;
            __uint128_t v0_want = ((__uint128_t)0xabcdef0123456789ull << 64) | 0x13579bdf2468ace0ull;
            c.v[0] = v0_want;
            c.pc = ADDR(code);
            m.stop_pc = ADDR(code) + sizeof timer_prog - 4;
            uint64_t mrs_before = m.stats.helper[HV_OP_MRS];
            hv_run(&c);
            check("cntv_ctl_inline", "x0 matches expected ctl", c.x[0], tcases[ti].want);
            check("cntv_ctl_inline", "stolen x6 matches expected ctl", c.x[6], tcases[ti].want);
            check("cntv_ctl_inline", "NZCV preserved", c.x[2], 0x50000000ull);
            check("cntv_ctl_inline", "v0 preserved", (uint64_t)c.v[0], (uint64_t)v0_want);
            check("cntv_ctl_inline", "0 MRS traps", m.stats.helper[HV_OP_MRS] - mrs_before, 0);
        }
        m.stats_interval = 0;
    }

    /* Wave 28: byte-identical hv_phys_write skips SMC invalidation; repeated SMC retranslations prune stale hash nodes. */
    {
        static const uint32_t smc_prog[] = {
            0xd2800020u, /* movz x0, #1 */
            0xd503201fu, /* nop (stop) */
        };
        memcpy(code, smc_prog, sizeof smc_prog);
        hv_invalidate_code(&m, ADDR(code));
        hv_cpu_reset(&c, &m);
        c.pc = ADDR(code);
        m.stop_pc = ADDR(code) + 4;
        hv_run(&c);
        check("smc_prune", "initial x0 == 1", c.x[0], 1);

        HvRam *ram = hv_ram_lookup(&m, ADDR(code));
        uint64_t pg = (ADDR(code) - ram->pa) >> HV_TLB_PAGE_BITS;
        uint32_t s0 = (uint32_t)((ADDR(code) & ((1u << HV_TLB_PAGE_BITS) - 1u)) >> 11);
        uint32_t gen0 = ram->sub_gen[(pg << 3) | s0];
        uint64_t smc0 = m.stats.flush_smc;
        /* Byte-identical write must not invalidate the slice or page. */
        uint32_t same_insn = smc_prog[0];
        hv_phys_write(&m, ADDR(code), &same_insn, 4);
        check("smc_prune", "noop write keeps sub_gen", ram->sub_gen[(pg << 3) | s0], gen0);
        check("smc_prune", "noop write keeps flush_smc", m.stats.flush_smc, smc0);

        /* 10 real SMC mutations must update executed value and prune stale entries in m->hash[h]. */
        for (uint32_t v = 2; v <= 11; v++) {
            uint32_t insn = 0xd2800000u | (v << 5); /* movz x0, #v */
            hv_phys_write(&m, ADDR(code), &insn, 4);
            c.pc = ADDR(code);
            hv_run(&c);
            check("smc_prune", "mutated x0 matches", c.x[0], v);
        }
        check("smc_prune", "sub_gen bumped 10 times", ram->sub_gen[(pg << 3) | s0] - gen0, 10);
        uint32_t h = hv_block_hash(ADDR(code), ADDR(code), HV_BLOCK_EL1 | HV_BLOCK_SPX | HV_BLOCK_FPOFF);
        int stale_in_bucket = 0;
        for (HvBlock *b = m.hash[h]; b; b = b->next)
            if (b->va == ADDR(code) && b->pa == ADDR(code) && !hv_block_is_live(b)) stale_in_bucket++;
        check("smc_prune", "zero stale blocks left in hash bucket", stale_in_bucket, 0);

        /* Wave 71B: 2 KB sub-page SMC on slice s0 must NOT invalidate a hot block in slice s1 on the SAME 16 KB page. */
        uint32_t s1 = (s0 + 1u) & 7u;
        uint64_t pg_base = ram->pa + (pg << HV_TLB_PAGE_BITS);
        uint64_t s1_pa = pg_base + ((uint64_t)s1 << 11);
        uint32_t s1_prog[] = {
            0xd2800540u, /* movz x0, #42 */
            0xd503201fu, /* nop (stop) */
        };
        hv_phys_write(&m, s1_pa, s1_prog, sizeof s1_prog);
        c.pc = s1_pa;
        m.stop_pc = s1_pa + 4;
        hv_run(&c);
        check("sub_smc", "slice 1 initial x0 == 42", c.x[0], 42);
        uint32_t s1_gen0 = ram->sub_gen[(pg << 3) | s1];
        uint64_t tr0 = m.stats.translations;
        uint32_t patch_s0 = 0xd2800fe0u; /* movz x0, #127 into slice s0 */
        hv_phys_write(&m, ADDR(code), &patch_s0, 4);
        check("sub_smc", "slice 0 write keeps slice 1 sub_gen", ram->sub_gen[(pg << 3) | s1], s1_gen0);
        c.pc = s1_pa;
        c.x[0] = 0;
        hv_run(&c);
        check("sub_smc", "slice 1 still returns 42 without retranslation", c.x[0], 42);
        check("sub_smc", "slice 1 caused 0 new translations", m.stats.translations, tr0);
        c.pc = ADDR(code);
        m.stop_pc = ADDR(code) + 4;
        hv_run(&c);
        check("sub_smc", "slice 0 picked up patched 127", c.x[0], 127);
    }

    /* Wave 29: direct in-block backward branch (self-loop) runs with zero chain slots and exact sum. */
    {
        static const uint32_t loop_prog[] = {
            0x8b010000u, /* add x0, x0, x1 */
            0xd1000421u, /* sub x1, x1, #1 */
            0xb5ffffc1u, /* cbnz x1, -8 (back to insn 0) */
            0xd503201fu, /* nop (stop) */
        };
        memcpy(code, loop_prog, sizeof loop_prog);
        hv_invalidate_code(&m, ADDR(code));
        int prev_sb = hv_knob[HV_K_SUPERBLOCKS];
        int prev_hoist = hv_knob[HV_K_HOIST];
        hv_knob[HV_K_SUPERBLOCKS] = 1;
        hv_knob[HV_K_HOIST] = 1;
        hv_flush_blocks(&m);
        hv_cpu_reset(&c, &m);
        c.x[0] = 0;
        c.x[1] = 100;
        c.pc = ADDR(code);
        m.stop_pc = ADDR(code) + 12;
        uint32_t slots0 = m.nslots;
        uint64_t chained0 = m.stats.chained;
        hv_run(&c);
        check("inline_back_branch", "sum 1..100 == 5050", c.x[0], 5050);
        check("inline_back_branch", "x1 == 0", c.x[1], 0);
        check("inline_back_branch", "only fall-through slot allocated (0 for back-edge)", m.nslots - slots0, 1);
        check("inline_back_branch", "zero runtime chains for back-edge", m.stats.chained - chained0, 0);
        hv_knob[HV_K_SUPERBLOCKS] = prev_sb;
        hv_knob[HV_K_HOIST] = prev_hoist;
    }

    /* Wave 31: code_blocks refcount unprotects code_pages[pg] when blocks are flushed/evicted. */
    {
        HvRam *cram = hv_ram_lookup(&m, ADDR(code));
        uint64_t cpg = (ADDR(code) - cram->pa) >> HV_TLB_PAGE_BITS;
        check("code_blocks", "code_pages set while block live", cram->code_pages[cpg], 1);
        check("code_blocks", "code_blocks > 0 while block live", cram->code_blocks[cpg] > 0, 1);
        hv_flush_blocks(&m);
        check("code_blocks", "code_pages cleared on flush", cram->code_pages[cpg], 0);
        check("code_blocks", "code_blocks == 0 on flush", cram->code_blocks[cpg], 0);
    }

    /* Wave 33: zero-NEON hv_fast_slow_mem handles page-crossing GPR LDP/STP/LDR/STR and non-SMC code-page writes. */
    {
        static const uint32_t cross_prog[] = {
            0xa9002c09u, /* stp x9, x11, [x0]          (page boundary 0x3ff8..0x4007) */
            0xa9403c0cu, /* ldp x12, x15, [x0]         (page boundary, tests non-saved x12 + stolen x15) */
            0xf8008c2eu, /* str x14, [x1, #8]!         (pre-index writeback crossing 0x7ffc..0x8003) */
            0xf8408433u, /* ldr x19, [x1], #8          (post-index writeback on x1 -> x19) */
            0xf9000054u, /* str x20, [x2]              (non-SMC store to code_pages[pg]==1 at +512) */
            0xf9400055u, /* ldr x21, [x2]              (read back non-SMC code-page store) */
            0xd503201fu, /* nop (stop) */
        };
        memcpy(code, cross_prog, sizeof cross_prog);
        hv_invalidate_code(&m, ADDR(code));
        hv_cpu_reset(&c, &m);
        seed_cpu(&c, 9, ADDR(stack) + 32768);
        HvCpu vref = c;
        c.x[0] = ADDR(stack) + 16384 - 8;
        c.x[1] = ADDR(stack) + 32768 - 12;
        c.x[2] = ADDR(code) + 512;
        c.x[9] = 0x0123456789abcdefull;
        c.x[11] = 0xfedcba9876543210ull;
        c.x[14] = 0xdeadbeefcafebabeull;
        c.x[20] = 0x55aa33cc77ee1199ull;
        c.pc = ADDR(code);
        m.stop_pc = ADDR(code) + 24;
        uint64_t slow0 = m.stat_slow_mem;
        uint64_t smc0 = m.stats.flush_smc;
        hv_run(&c);
        check("fast_slow_mem", "cross-page ldp x12", c.x[12], 0x0123456789abcdefull);
        check("fast_slow_mem", "cross-page ldp stolen x15", c.x[15], 0xfedcba9876543210ull);
        check("fast_slow_mem", "cross-page pre/post ldr x19", c.x[19], 0xdeadbeefcafebabeull);
        check("fast_slow_mem", "cross-page pre+post wb x1", c.x[1], ADDR(stack) + 32768 + 4);
        check("fast_slow_mem", "non-SMC code-page store readback x21", c.x[21], 0x55aa33cc77ee1199ull);
        check("fast_slow_mem", "zero full hv_mem_emulate calls", m.stat_slow_mem - slow0, 0);
        check("fast_slow_mem", "zero SMC flushes on non-code subpage", m.stats.flush_smc - smc0, 0);
        int v_ok = 1;
        for (int vi = 0; vi < 32; vi++)
            if (c.v[vi] != vref.v[vi]) v_ok = 0;
        check("fast_slow_mem", "SIMD v0..v31 preserved untouched", v_ok, 1);

        /* Actual SMC store to live code sub-page must fall back and invalidate. */
        static const uint32_t smc_hit[] = {
            0xb9000040u, /* str w0, [x2] (overwrites live code at offset +8) */
            0xd503201fu, /* nop (stop) */
            0xd503201fu, /* target word */
        };
        memcpy(code, smc_hit, sizeof smc_hit);
        hv_invalidate_code(&m, ADDR(code));
        hv_cpu_reset(&c, &m);
        c.x[0] = 0x12345678u;
        c.x[2] = ADDR(code) + 8;
        c.pc = ADDR(code);
        m.stop_pc = ADDR(code) + 4;
        smc0 = m.stats.flush_smc;
        hv_run(&c);
        check("fast_slow_mem", "real SMC falls back and increments flush_smc", m.stats.flush_smc - smc0, 1);
    }

    /* Wave 35: internal forward diamond branches inside superblocks inline directly with zero slots/translations. */
    {
        static const uint32_t diamond_prog[] = {
            0x36000061u, /* loop: tbz w1, #0, skip_odd (+12) */
            0x8b010000u, /* add x0, x0, x1 */
            0x910004c6u, /* add x6, x6, #1 (stolen reg mutated in diamond body) */
            0xb4000046u, /* skip_odd: cbz x6, skip_stolen (+8, stolen reg branch) */
            0x91000442u, /* add x2, x2, #1 */
            0xd1000421u, /* skip_stolen: sub x1, x1, #1 */
            0xb5ffff41u, /* cbnz x1, loop (-24) */
            0xd503201fu, /* nop (stop) */
        };
        memcpy(code, diamond_prog, sizeof diamond_prog);
        hv_invalidate_code(&m, ADDR(code));
        int prev_sb = hv_knob[HV_K_SUPERBLOCKS];
        int prev_hoist = hv_knob[HV_K_HOIST];
        hv_knob[HV_K_SUPERBLOCKS] = 1;
        hv_knob[HV_K_HOIST] = 1;
        hv_flush_blocks(&m);
        hv_cpu_reset(&c, &m);
        c.x[0] = 0;
        c.x[1] = 10;
        c.x[2] = 0;
        c.x[6] = 0;
        c.pc = ADDR(code);
        m.stop_pc = ADDR(code) + 28;
        uint32_t slots0 = m.nslots;
        uint64_t tr0 = m.stats.translations;
        uint64_t ch0 = m.stats.chained;
        hv_run(&c);
        check("inline_fwd_diamond", "odd sum 9+7+5+3+1 == 25", c.x[0], 25);
        check("inline_fwd_diamond", "stolen x6 == 5", c.x[6], 5);
        check("inline_fwd_diamond", "x2 == 9", c.x[2], 9);
        check("inline_fwd_diamond", "single superblock translated (no merge duplicate)", m.stats.translations - tr0, 1);
        check("inline_fwd_diamond", "only trailing fall-through slot allocated", m.nslots - slots0, 1);
        check("inline_fwd_diamond", "zero runtime chains", m.stats.chained - ch0, 0);

        /* Wave 37: full if/else diamond (conditional branch + unconditional forward B to merge) in one superblock. */
        static const uint32_t ifelse_prog[] = {
            0x36000061u, /* loop: tbz w1, #0, else_blk (+12) */
            0x8b010000u, /* add x0, x0, x1 */
            0x14000002u, /* b merge_blk (+8) */
            0x8b010042u, /* else_blk: add x2, x2, x1 */
            0xd1000421u, /* merge_blk: sub x1, x1, #1 */
            0xb5ffff61u, /* cbnz x1, loop (-20) */
            0xd503201fu, /* nop (stop) */
        };
        memcpy(code, ifelse_prog, sizeof ifelse_prog);
        hv_invalidate_code(&m, ADDR(code));
        hv_flush_blocks(&m);
        hv_cpu_reset(&c, &m);
        c.x[0] = 0;
        c.x[1] = 10;
        c.x[2] = 0;
        c.pc = ADDR(code);
        m.stop_pc = ADDR(code) + 24;
        slots0 = m.nslots;
        tr0 = m.stats.translations;
        ch0 = m.stats.chained;
        hv_run(&c);
        check("inline_ifelse", "odd sum 9+7+5+3+1 == 25", c.x[0], 25);
        check("inline_ifelse", "even sum 10+8+6+4+2 == 30", c.x[2], 30);
        check("inline_ifelse", "single superblock translated for if/else+loop", m.stats.translations - tr0, 1);
        check("inline_ifelse", "only trailing fall-through slot allocated", m.nslots - slots0, 1);
        check("inline_ifelse", "zero runtime chains", m.stats.chained - ch0, 0);

        /* Wave 42a: dataflow meet preserves HV_GROUPS + pinned host base across forward conditional diamonds. */
        static const uint32_t grp_diamond[] = {
            0xf9400043u, /* loop: ldr x3, [x2, #0]  (group 0 role 1) */
            0x36000041u, /* tbz w1, #0, merge (+8) */
            0x91000463u, /* add x3, x3, #1          (preserves x2 and x15!) */
            0xf9000443u, /* merge: str x3, [x2, #8] (group 0 role 2 via pinned x15!) */
            0xf9400444u, /* ldr x4, [x2, #8]        (group 0 role 2) */
            0x8b040000u, /* add x0, x0, x4 */
            0xd1000421u, /* sub x1, x1, #1 */
            0xb5ffff21u, /* cbnz x1, loop (-28) */
            0xd503201fu, /* nop (stop) */
        };
        memcpy(code, grp_diamond, sizeof grp_diamond);
        hv_invalidate_code(&m, ADDR(code));
        int prev_grp = hv_knob[HV_K_GROUPS];
        hv_knob[HV_K_GROUPS] = 1;
        hv_flush_blocks(&m);
        hv_cpu_reset(&c, &m);
        for (int g = 0; g < 4; g++) c.gaddend[g] = 0xdeadbeef0000ull;
        uint64_t *slot_mem = (uint64_t *)(stack + 4096);
        slot_mem[0] = 10;
        slot_mem[1] = 0;
        c.x[0] = 0;
        c.x[1] = 6;
        c.x[2] = ADDR(slot_mem);
        c.pc = ADDR(code);
        m.stop_pc = ADDR(code) + 32;
        hv_run(&c);
        /* Iter x1=6(even):10, 5(odd):11, 4(even):10, 3(odd):11, 2(even):10, 1(odd):11 => sum = 63 */
        check("group_diamond_meet", "sum across conditional diamond == 63", c.x[0], 63);
        check("group_diamond_meet", "final stored slot_mem[1] == 11", slot_mem[1], 11);

        /* Also verify a merge where one branch arm clobbers x15 (via a second memory op) still
           reloads a valid cpu->gaddend[slot] rather than stale/uninitialized gaddend. */
        uint32_t grp_diamond_clobber[] = {
            0xf9400043u, /* ldr  x3, [x2]        (role 1, group 0) */
            0x36000061u, /* tbz  w1, #0, +12     (skip arm to ldr x4, [x2, #8]) */
            0xf94000a6u, /* ldr  x6, [x5]        (different base -> clobbers x15) */
            0x91000463u, /* add  x3, x3, #1 */
            0xf9000443u, /* str  x3, [x2, #8]    (merge + role 2: must use valid gaddend[0]!) */
            0x8b030000u, /* add  x0, x0, x3 */
            0xd1000421u, /* sub  x1, x1, #1 */
            0xb5ffff21u, /* cbnz x1, -28 */
            0xd503201fu, /* nop (stop) */
        };
        memcpy(code, grp_diamond_clobber, sizeof grp_diamond_clobber);
        hv_invalidate_code(&m, ADDR(code));
        hv_flush_blocks(&m);
        hv_cpu_reset(&c, &m);
        for (int g = 0; g < 4; g++) c.gaddend[g] = 0xdeadbeef0000ull;
        uint64_t *other_mem = (uint64_t *)(stack + 4224);
        other_mem[0] = 0x55;
        slot_mem[0] = 10;
        slot_mem[1] = 0;
        c.x[0] = 0;
        c.x[1] = 4;
        c.x[2] = ADDR(slot_mem);
        c.x[5] = ADDR(other_mem);
        c.pc = ADDR(code);
        m.stop_pc = ADDR(code) + 32;
        hv_run(&c);
        check("group_diamond_clobber", "sum with poisoned gaddend == 42", c.x[0], 42);
        check("group_diamond_clobber", "final stored slot_mem[1] == 11", slot_mem[1], 11);
        hv_knob[HV_K_GROUPS] = prev_grp;

        hv_knob[HV_K_SUPERBLOCKS] = prev_sb;
        hv_knob[HV_K_HOIST] = prev_hoist;
    }

    /* Wave 43a: PA-keyed relocatable block template cache (HV_PA_TPL).
       Map one physical 16 KB code page + one callee page at two 16 KB-slid VAs with bit 14
       flipped (0x100000000 and 0x100014000, delta = 0x14000) and verify ADRP, ADR, LDR literal,
       cross-page BL+RET (RET_TAB hi bit 14 + xcheck + xkey), slow_stub faulting ELR, SVC
       HvHelperInfo.pc, template hit count, and SMC page_gen invalidation. */
    {
        uint8_t *tmem = aligned_alloc(16384, 16384 * 8);
        memset(tmem, 0, 16384 * 8);
        uint64_t tpa = ADDR(tmem);
        hv_machine_add_ram(&m, tpa, 16384 * 8, tmem, 0);
        uint64_t pt_l0 = tpa + 16384 * 0;
        uint64_t pt_l1 = tpa + 16384 * 1;
        uint64_t pt_l2 = tpa + 16384 * 2;
        uint64_t pt_l3 = tpa + 16384 * 3;
        uint64_t vec_pa = tpa + 16384 * 4;
        uint64_t pg1_pa = tpa + 16384 * 5;
        uint64_t pg2_pa = tpa + 16384 * 6;
        uint64_t dat_pa = tpa + 16384 * 7;

        /* 16 KB granule, 48-bit TTBR0 (L0[0]->L1[0]->L2[128]->L3 for 0x100000000..0x101ffffff). */
        uint64_t *l0 = (uint64_t *)(tmem + 16384 * 0);
        uint64_t *l1 = (uint64_t *)(tmem + 16384 * 1);
        uint64_t *l2 = (uint64_t *)(tmem + 16384 * 2);
        uint64_t *l3 = (uint64_t *)(tmem + 16384 * 3);
        l0[0] = pt_l1 | 3ull;
        l1[0] = pt_l2 | 3ull;
        l2[128] = pt_l3 | 3ull;
        const uint64_t pg_attr = 3ull | (1ull << 10); /* PAGE | AF, EL1 RWX */
        const uint64_t va_vec = 0x100040000ull;
        const uint64_t va_dat = 0x100044000ull;
        const uint64_t va1 = 0x100000000ull;          /* bit 14 = 0; callee at 0x100004000 */
        const uint64_t va2 = 0x100014000ull;          /* bit 14 = 1; callee at 0x100018000 */
        const uint64_t va3 = 0x100028000ull;          /* post-SMC VA */
        l3[(va_vec - va1) >> 14] = vec_pa | pg_attr;
        l3[(va_dat - va1) >> 14] = dat_pa | pg_attr;
        l3[(va1 - va1) >> 14] = pg1_pa | pg_attr;
        l3[(va1 + 0x4000 - va1) >> 14] = pg2_pa | pg_attr;
        l3[(va2 - va1) >> 14] = pg1_pa | pg_attr;
        l3[(va2 + 0x4000 - va1) >> 14] = pg2_pa | pg_attr;
        l3[(va3 - va1) >> 14] = pg1_pa | pg_attr;
        l3[(va3 + 0x4000 - va1) >> 14] = pg2_pa | pg_attr;

        /* Vector at va_vec + 0x200 (Current EL with SPx, sync):
           If EC == SVC (0x15): x21 = ELR_EL1; eret
           Else (data abort):   x20 = ELR_EL1; ELR_EL1 += 4; eret */
        uint32_t *vcode = (uint32_t *)(tmem + 16384 * 4 + 0x200);
        vcode[0] = 0xd538520au; /* mrs x10, esr_el1 */
        vcode[1] = 0xd35afd4au; /* lsr x10, x10, #26 */
        vcode[2] = 0xf100555fu; /* cmp x10, #0x15 */
        vcode[3] = 0x54000081u; /* b.ne +16 (vcode[7]) */
        vcode[4] = 0xd5384035u; /* mrs x21, elr_el1 */
        vcode[5] = 0xd69f03e0u; /* eret */
        vcode[6] = 0xd503201fu; /* nop */
        vcode[7] = 0xd5384034u; /* mrs x20, elr_el1 */
        vcode[8] = 0x9100128au; /* add x10, x20, #4 */
        vcode[9] = 0xd518402au; /* msr elr_el1, x10 */
        vcode[10] = 0xd69f03e0u; /* eret */

        /* Callee on pg2_pa: add x0, x0, #7; ret */
        uint32_t *p2 = (uint32_t *)(tmem + 16384 * 6);
        p2[0] = 0x91001c00u; /* add x0, x0, #7 */
        p2[1] = 0xd65f03c0u; /* ret */

        /* Caller on pg1_pa (blocks separated by BL, SVC, fault, and exit via WFI):
           0x00: adrp x3, #0             -> va
           0x04: adr  x4, #0x100         -> va + 0x104
           0x08: ldr  x5, [pc, #0xf8]    -> *(va + 0x100) == 0x1122334455667788 (HV_MEM_LITERAL const_tlb)
           0x0c: ldr  x13, [x3, #0x100]  -> *(va + 0x100) == 0x1122334455667788 (ADRP+LDR const_tlb)
           0x10: bl   +0x3ff0            -> cross-page call to pg2_pa (x0 += 7), ret at va+0x14
           0x14: ldr  x11, [x12]         -> unmapped VA 0x100080000 -> data abort, x20 = va+0x14
           0x18: svc  #0                 -> x21 = va+0x1c (SVC ELR is next PC)
           0x1c: add  x0, x0, #100
           0x20: wfi                     -> exits hv_run (m.tick == NULL) */
        uint32_t *p1 = (uint32_t *)(tmem + 16384 * 5);
        p1[0] = 0x90000003u; /* adrp x3, #0 */
        p1[1] = 0x10000804u; /* adr  x4, #0x100 */
        p1[2] = 0x580007c5u; /* ldr  x5, #0xf8 (pc=va+8 -> va+0x100) */
        p1[3] = 0xf940806du; /* ldr  x13, [x3, #0x100] (imm12=0x20 -> 0x100) */
        p1[4] = 0x94000ffcu; /* bl   +0x3ff0 (pc=va+0x10 -> va+0x4000) */
        p1[5] = 0xf940018bu; /* ldr  x11, [x12] */
        p1[6] = 0xd4000001u; /* svc  #0 */
        p1[7] = 0x91019000u; /* add  x0, x0, #100 */
        p1[8] = 0xd503207fu; /* wfi */
        uint64_t lit64 = 0x1122334455667788ull;
        memcpy(tmem + 16384 * 5 + 0x100, &lit64, 8);

        int prev_tpl = hv_knob[HV_K_PATPL];
        hv_knob[HV_K_PATPL] = 1;
        m.stop_pc = ~0ull;
        m.stop_pc2 = ~0ull;
        m.stats_interval = 1;
        hv_flush_blocks(&m);

        uint64_t tcr16k = 16ull | (2ull << 14) | (25ull << 16) | (1ull << 30) | (5ull << 32);
        /* Run 1 at va1: populates PA templates. */
        hv_cpu_reset(&c, &m);
        c.ttbr0_el1 = pt_l0;
        c.tcr_el1 = tcr16k;
        c.mair_el1 = 0xff;
        c.vbar_el1 = va_vec;
        c.sctlr_el1 |= 1;
        c.sp = va_dat + 4096;
        c.x[0] = 10;
        c.x[12] = 0x100080000ull; /* unmapped */
        c.pc = va1;
        uint64_t hits0 = m.stats.tpl_hits;
        hv_run(&c);
        check("pa_tpl_va1", "x0 == 117", c.x[0], 117);
        check("pa_tpl_va1", "ADRP x3 == va1", c.x[3], va1);
        check("pa_tpl_va1", "ADR x4 == va1+0x104", c.x[4], va1 + 0x104);
        check("pa_tpl_va1", "LDR lit x5", c.x[5], lit64);
        check("pa_tpl_va1", "ADRP+LDR x13", c.x[13], lit64);
        check("pa_tpl_va1", "fault ELR x20 == va1+0x14", c.x[20], va1 + 0x14);
        check("pa_tpl_va1", "SVC ELR x21 == va1+0x1c", c.x[21], va1 + 0x1c);
        check("pa_tpl_va1", "LR x30 == va1+0x14", c.x[30], va1 + 0x14);
        check("pa_tpl_va1", "cold run had 0 template hits", m.stats.tpl_hits - hits0, 0);

        /* Run 2 at va2 (bit 14 flipped): MUST hit PA templates and relocate every VA! */
        hv_cpu_reset(&c, &m);
        c.ttbr0_el1 = pt_l0;
        c.tcr_el1 = tcr16k;
        c.mair_el1 = 0xff;
        c.vbar_el1 = va_vec;
        c.sctlr_el1 |= 1;
        c.sp = va_dat + 4096;
        c.x[0] = 20;
        c.x[12] = 0x100080000ull;
        c.pc = va2;
        uint64_t hits1 = m.stats.tpl_hits;
        hv_run(&c);
        check("pa_tpl_va2", "x0 == 127", c.x[0], 127);
        check("pa_tpl_va2", "ADRP x3 == va2", c.x[3], va2);
        check("pa_tpl_va2", "ADR x4 == va2+0x104", c.x[4], va2 + 0x104);
        check("pa_tpl_va2", "LDR lit x5", c.x[5], lit64);
        check("pa_tpl_va2", "ADRP+LDR x13", c.x[13], lit64);
        check("pa_tpl_va2", "fault ELR x20 == va2+0x14", c.x[20], va2 + 0x14);
        check("pa_tpl_va2", "SVC ELR x21 == va2+0x1c", c.x[21], va2 + 0x1c);
        check("pa_tpl_va2", "LR x30 == va2+0x14", c.x[30], va2 + 0x14);
        check("pa_tpl_va2", "relocated run hit PA templates", (m.stats.tpl_hits - hits1) >= 2, 1);
        check("pa_tpl_va2", "same-page batch cloned follower block", m.stats.tpl_batch >= 1, 1);

        /* Run 3 after SMC on pg1_pa: page_gen bump must invalidate stale template. */
        p1[7] = 0x91032000u; /* add x0, x0, #200 (was #100) */
        hv_invalidate_code(&m, pg1_pa);
        hv_cpu_reset(&c, &m);
        c.ttbr0_el1 = pt_l0;
        c.tcr_el1 = tcr16k;
        c.mair_el1 = 0xff;
        c.vbar_el1 = va_vec;
        c.sctlr_el1 |= 1;
        c.sp = va_dat + 4096;
        c.x[0] = 20;
        c.x[12] = 0x100080000ull;
        c.pc = va3;
        hv_run(&c);
        check("pa_tpl_smc", "x0 == 227 after SMC invalidation", c.x[0], 227);
        check("pa_tpl_smc", "ADRP x3 == va3", c.x[3], va3);

        /* Regression test (Wave 44 backward-loop val_kind leak):
           ADRP + ADD before a self-loop that steps [x0], #8 across a 16 KB page boundary
           (va1+0x3ff0 -> va1+0x4008). Without clearing val_kind at backward loop headers,
           has_cva hardcodes va1's TLB slot and livelocks forever on va1+0x4000. */
        {
            uint64_t *d0 = (uint64_t *)(void *)(tmem + 16384 * 5 + 0x3ff0);
            uint64_t *d1 = (uint64_t *)(void *)(tmem + 16384 * 6 + 0x0000);
            d0[0] = 11;
            d0[1] = 22;
            d1[0] = 33;
            d1[1] = 44;
            uint32_t *lp = (uint32_t *)(void *)(tmem + 16384 * 5 + 0x200);
            lp[0] = 0x90000000u; /* adrp x0, va1 (page 0) */
            lp[1] = 0x91400c00u; /* add  x0, x0, #0x3000 */
            lp[2] = 0x913fc000u; /* add  x0, x0, #0xff0 */
            lp[3] = 0xd2800081u; /* mov  x1, #4 */
            lp[4] = 0xd2800003u; /* mov  x3, #0 */
            lp[5] = 0xf8408402u; /* loop: ldr x2, [x0], #8 */
            lp[6] = 0x8b020063u; /* add  x3, x3, x2 */
            lp[7] = 0xf1000421u; /* subs x1, x1, #1 */
            lp[8] = 0x54ffffa1u; /* b.ne -12 (lp[5]) */
            lp[9] = 0xd503207fu; /* wfi */
            hv_invalidate_code(&m, pg1_pa);
            int saved_sb = hv_knob[HV_K_SUPERBLOCKS];
            for (int sb = 0; sb <= 1; sb++) {
                hv_knob[HV_K_SUPERBLOCKS] = sb;
                hv_flush_blocks(&m);
                hv_cpu_reset(&c, &m);
                c.ttbr0_el1 = pt_l0;
                c.tcr_el1 = tcr16k;
                c.mair_el1 = 0xff;
                c.vbar_el1 = va_vec;
                c.sctlr_el1 |= 1;
                c.sp = va_dat + 4096;
                c.pc = va1 + 0x200;
                hv_run(&c);
                check(sb ? "cva_loop_sb1" : "cva_loop_sb0", "cross-page sum == 110", c.x[3], 110);
                check(sb ? "cva_loop_sb1" : "cva_loop_sb0", "x0 == va1+0x4010", c.x[0], va1 + 0x4010);
            }
            hv_knob[HV_K_SUPERBLOCKS] = saved_sb;
        }
        /* Regression: pin_grp2 (host x7) with !fits offset and stolen rt (x15) must not let
           rc_alloc clobber x7 (core/translate.c avoid mask); plus same-page leaf BL inlining. */
        {
            uint32_t *lp = (uint32_t *)(void *)(tmem + 16384 * 5 + 0x300);
            /* Group 0 on sp (lo=0x54, hi=0x838, unaligned gimm=0x7dc -> !fits); Group 1 on x10 stays pinned in x15. */
            lp[0] = 0xb90057e9u; /* str  w9,  [sp, #0x54]  (group 0, role 1, lo=0x54) */
            lp[1] = 0xf940014bu; /* ldr  x11, [x10]        (group 1, role 1 -> pin_grp = 1 in x15) */
            lp[2] = 0xf940054cu; /* ldr  x12, [x10, #8]    (group 1, role 2 -> keeps pin_grp = 1) */
            lp[3] = 0xf9041befu; /* str  x15, [sp, #0x830] (group 0, role 2 -> pin_grp2 in x7, gimm=0x7dc !fits, rt=x15 stolen) */
            lp[4] = 0x94000004u; /* bl   +0x10 (lp[8] same-page leaf callee) */
            lp[5] = 0xd503207fu; /* wfi */
            lp[6] = 0xd503201fu; /* nop */
            lp[7] = 0xd503201fu; /* nop */
            /* Same-page leaf callee at va1+0x320 (lp[8]): */
            lp[8] = 0x91003400u; /* add  x0, x0, #13 */
            lp[9] = 0xf9400041u; /* ldr  x1, [x2] */
            lp[10] = 0xd65f03c0u; /* ret */
            hv_invalidate_code(&m, pg1_pa);
            hv_flush_blocks(&m);
            uint64_t *dat = (uint64_t *)(void *)(tmem + 16384 * 7);
            dat[0] = 0x1111222233334444ull;
            dat[1] = 0x5555666677778888ull;
            dat[2] = 0xabcdef0123456789ull;
            /* Run 1: normal execution (pin_grp2 !fits stolen x15 store + inlined leaf BL) */
            hv_cpu_reset(&c, &m);
            c.ttbr0_el1 = pt_l0;
            c.tcr_el1 = tcr16k;
            c.mair_el1 = 0xff;
            c.vbar_el1 = va_vec;
            c.sctlr_el1 |= 1;
            c.sp = va_dat + 0x100;
            c.x[0] = 29;
            c.x[2] = va_dat + 16;
            c.x[9] = 0x12345678u;
            c.x[10] = va_dat;
            c.x[15] = 0x3f8000003d506372ull;
            c.pc = va1 + 0x300;
            hv_run(&c);
            uint64_t stored_x15 = 0;
            memcpy(&stored_x15, tmem + 16384 * 7 + 0x100 + 0x830, 8);
            check("pin_grp2_stolen", "stored x15 at [sp+0x830]", stored_x15, 0x3f8000003d506372ull);
            check("leaf_bl_inline", "x0 == 42", c.x[0], 42);
            check("leaf_bl_inline", "x1 == dat[2]", c.x[1], 0xabcdef0123456789ull);
            check("leaf_bl_inline", "x30 == va1+0x314", c.x[30], va1 + 0x314);
            /* Run 2: faulting load inside inlined leaf must report exact callee ELR and caller LR */
            hv_cpu_reset(&c, &m);
            c.ttbr0_el1 = pt_l0;
            c.tcr_el1 = tcr16k;
            c.mair_el1 = 0xff;
            c.vbar_el1 = va_vec;
            c.sctlr_el1 |= 1;
            c.sp = va_dat + 0x100;
            c.x[0] = 29;
            c.x[2] = va1 + 0x80000; /* unmapped */
            c.x[10] = va_dat;
            c.x[15] = 0xfeedfacecafebeefull;
            c.pc = va1 + 0x300;
            hv_run(&c);
            check("leaf_bl_fault", "fault ELR x20 == va1+0x324", c.x[20], va1 + 0x324);
            check("leaf_bl_fault", "caller LR x30 == va1+0x314", c.x[30], va1 + 0x314);

            /* Regression (5f2112a): role==1 unaligned LDP of stolen x15 (!fits -> host=6, pinned=1 in x15)
               followed by role==2 member of same group must NOT let rc_alloc clobber pinned x15;
               plus pre-first-load alias grouping (mov x19, x10 before first load from x10). */
            uint32_t *lp2 = (uint32_t *)(void *)(tmem + 16384 * 5 + 0x400);
            lp2[0] = 0xaa0a03f3u; /* mov  x19, x10              (pre-first-load alias of x10) */
            lp2[1] = 0xa941094fu; /* ldp  x15, x2, [x10, #0x10] (role 1, stolen x15, lo=4 -> gimm=0xc !fits!) */
            lp2[2] = 0xb8404271u; /* ldur w17, [x19, #0x4]      (role 2 via alias x19, lo=4, reads pinned x15!) */
            lp2[3] = 0xd503207fu; /* wfi */
            hv_invalidate_code(&m, pg1_pa);
            hv_flush_blocks(&m);
            uint32_t *dat32 = (uint32_t *)(void *)(tmem + 16384 * 7);
            dat32[1] = 0x13579bdfu;
            dat[2] = 0x1122334455667788ull;
            dat[3] = 0x99aabbccddeeff00ull;
            hv_cpu_reset(&c, &m);
            c.ttbr0_el1 = pt_l0;
            c.tcr_el1 = tcr16k;
            c.mair_el1 = 0xff;
            c.vbar_el1 = va_vec;
            c.sctlr_el1 |= 1;
            c.sp = va_dat + 0x100;
            c.x[10] = va_dat;
            c.pc = va1 + 0x400;
            hv_run(&c);
            check("pin_grp1_unaligned_ldp", "x15 == dat[2]", c.x[15], 0x1122334455667788ull);
            check("pin_grp1_unaligned_ldp", "x2 == dat[3]", c.x[2], 0x99aabbccddeeff00ull);
            check("pin_grp1_unaligned_ldp", "x17 == dat32[1] via alias x19", c.x[17], 0x13579bdfu);

            /* Wave 62: superblock continuation past inlined same-page leaf BL (with diamond skip and
               post-BL grouping) + grouped LDAPUR/STLUR + direct HV_ADDR_BASE LDAR/STLR. */
            uint32_t *lp3 = (uint32_t *)(void *)(tmem + 16384 * 5 + 0x500);
            lp3[0] = 0xb4000043u; /* cbz   x3, +8 (lp3[2]: diamond skip over leaf BL) */
            lp3[1] = 0x94000009u; /* bl    +0x24 (lp3[10]: same-page leaf callee ending in RETAA) */
            lp3[2] = 0xf9400144u; /* ldr   x4, [x10]       (post-BL group role 1) */
            lp3[3] = 0xd9408145u; /* ldapur x5, [x10, #8]  (post-BL grouped LDAPUR) */
            lp3[4] = 0xd9010145u; /* stlur  x5, [x10, #16] (post-BL grouped STLUR) */
            lp3[5] = 0xc89ffd45u; /* stlr   x5, [x10]      (direct HV_ADDR_BASE STLR) */
            lp3[6] = 0xc8dffd46u; /* ldar   x6, [x10]      (direct HV_ADDR_BASE LDAR) */
            lp3[7] = 0xd503207fu; /* wfi */
            lp3[8] = 0xd503201fu; /* nop */
            lp3[9] = 0xd503201fu; /* nop */
            lp3[10] = 0x91005400u; /* add  x0, x0, #21 */
            lp3[11] = 0xd65f0bffu; /* retaa */
            hv_invalidate_code(&m, pg1_pa);
            hv_flush_blocks(&m);
            dat[0] = 0x1111111122222222ull;
            dat[1] = 0x3333333344444444ull;
            dat[2] = 0;
            hv_cpu_reset(&c, &m);
            c.ttbr0_el1 = pt_l0;
            c.tcr_el1 = tcr16k;
            c.mair_el1 = 0xff;
            c.vbar_el1 = va_vec;
            c.sctlr_el1 |= 1;
            c.sp = va_dat + 0x100;
            c.x[0] = 100;
            c.x[3] = 1; /* take leaf BL */
            c.x[10] = va_dat;
            c.pc = va1 + 0x500;
            hv_run(&c);
            check("sb_leaf_bl_cont", "x0 == 121", c.x[0], 121);
            check("sb_leaf_bl_cont", "x30 == va1+0x508", c.x[30], va1 + 0x508);
            check("sb_leaf_bl_cont", "x4 == old dat[0]", c.x[4], 0x1111111122222222ull);
            check("sb_leaf_bl_cont", "grouped ldapur x5 == dat[1]", c.x[5], 0x3333333344444444ull);
            check("sb_leaf_bl_cont", "grouped stlur dat[2] == dat[1]", dat[2], 0x3333333344444444ull);
            check("sb_leaf_bl_cont", "direct stlr/ldar x6 == dat[1]", c.x[6], 0x3333333344444444ull);
            /* Diamond skip path (x3 == 0): must skip leaf BL cleanly and still run post-BL group */
            dat[0] = 0xaaaa0000bbbb1111ull;
            dat[1] = 0xcccc2222dddd3333ull;
            dat[2] = 0;
            hv_cpu_reset(&c, &m);
            c.ttbr0_el1 = pt_l0;
            c.tcr_el1 = tcr16k;
            c.mair_el1 = 0xff;
            c.vbar_el1 = va_vec;
            c.sctlr_el1 |= 1;
            c.sp = va_dat + 0x100;
            c.x[0] = 100;
            c.x[3] = 0; /* skip leaf BL */
            c.x[10] = va_dat;
            c.x[30] = 0x1234;
            c.pc = va1 + 0x500;
            hv_run(&c);
            check("sb_leaf_bl_skip", "x0 unchanged == 100", c.x[0], 100);
            check("sb_leaf_bl_skip", "x30 unchanged == 0x1234", c.x[30], 0x1234);
            check("sb_leaf_bl_skip", "grouped stlur dat[2]", dat[2], 0xcccc2222dddd3333ull);
        }

        m.stats_interval = 0;
        hv_knob[HV_K_PATPL] = prev_tpl;
    }

    /* Wave 77B: Zero-NEON fast guest DABT from hv_tlb_refill (EL1 + EL0, read translation + write permission)
       and inline zero-NEON IRQ delivery on ERET (EL1 0x280 + EL0 0x480), both with TTBR1 VBAR_EL1. */
    {
        uint8_t *wmem = aligned_alloc(16384, 16384 * 11);
        memset(wmem, 0, 16384 * 11);
        uint64_t wpa = ADDR(wmem);
        hv_machine_add_ram(&m, wpa, 16384 * 11, wmem, 0);
        uint64_t kl1_pa = wpa + 16384 * 0;
        uint64_t kl2_pa = wpa + 16384 * 1;
        uint64_t kl3_pa = wpa + 16384 * 2;
        uint64_t ul1_pa = wpa + 16384 * 3;
        uint64_t ul2_pa = wpa + 16384 * 4;
        uint64_t ul3_pa = wpa + 16384 * 5;
        uint64_t kvec_pa = wpa + 16384 * 6;
        uint64_t kcode_pa = wpa + 16384 * 7;
        uint64_t kdat_pa = wpa + 16384 * 8;
        uint64_t ucode_pa = wpa + 16384 * 9;
        uint64_t udat_pa = wpa + 16384 * 10;

        uint64_t *kl1 = (uint64_t *)(void *)(wmem + 16384 * 0);
        uint64_t *kl2 = (uint64_t *)(void *)(wmem + 16384 * 1);
        uint64_t *kl3 = (uint64_t *)(void *)(wmem + 16384 * 2);
        uint64_t *ul1 = (uint64_t *)(void *)(wmem + 16384 * 3);
        uint64_t *ul2 = (uint64_t *)(void *)(wmem + 16384 * 4);
        uint64_t *ul3 = (uint64_t *)(void *)(wmem + 16384 * 5);
        kl1[0] = kl2_pa | 3ull;
        kl2[0] = kl3_pa | 3ull;
        ul1[0] = ul2_pa | 3ull;
        ul2[0] = ul3_pa | 3ull;

        const uint64_t pg_el1_rwx = 3ull | (1ull << 10);              /* AP=00 (EL1 RW), PXN=0 */
        const uint64_t pg_el1_ro  = 3ull | (1ull << 10) | (2ull << 6); /* AP=10 (EL1 RO) */
        const uint64_t pg_el0_rw  = 3ull | (1ull << 10) | (1ull << 6); /* AP=01 (EL0/EL1 RW) */
        const uint64_t pg_el0_rx  = 3ull | (1ull << 10) | (3ull << 6); /* AP=11 (EL0/EL1 RO), UXN=0 */

        const uint64_t va_kvec   = 0xffffff8000000000ull;
        const uint64_t va_kcode  = 0xffffff8000004000ull;
        const uint64_t va_kdat   = 0xffffff8000008000ull;
        const uint64_t va_kro    = 0xffffff800000c000ull;
        const uint64_t va_kack   = 0xffffff8000010000ull;
        const uint64_t va_kunmap = 0xffffff8000080000ull;
        const uint64_t va_ucode  = 0x0000000000004000ull;
        const uint64_t va_udat   = 0x0000000000008000ull;
        const uint64_t va_uro    = 0x000000000000c000ull;
        const uint64_t va_uunmap = 0x0000000000080000ull;

        kl3[0] = kvec_pa | pg_el1_rwx;
        kl3[1] = kcode_pa | pg_el1_rwx;
        kl3[2] = kdat_pa | pg_el1_rwx;
        kl3[3] = kdat_pa | pg_el1_ro;
        kl3[4] = ACK_PA | pg_el1_rwx;
        ul3[1] = ucode_pa | pg_el0_rx;
        ul3[2] = udat_pa | pg_el0_rw;
        ul3[3] = udat_pa | pg_el0_rx;

        memcpy(wmem + 16384 * 6, w77_vec_begin, (size_t)(w77_vec_end - w77_vec_begin));
        memcpy(wmem + 16384 * 7, w77_el1_dabt_begin, (size_t)(w77_el1_dabt_end - w77_el1_dabt_begin));
        memcpy(wmem + 16384 * 7 + 0x100, w77_eret_irq_begin, (size_t)(w77_eret_irq_end - w77_eret_irq_begin));
        /* Target stub at va_kcode + 0x200 and va_ucode + 0x100: svc #0x99 */
        uint32_t svc99 = 0xd4001321u; /* svc #0x99 */
        memcpy(wmem + 16384 * 7 + 0x200, &svc99, 4);
        memcpy(wmem + 16384 * 9, w77_el0_dabt_begin, (size_t)(w77_el0_dabt_end - w77_el0_dabt_begin));
        memcpy(wmem + 16384 * 9 + 0x100, &svc99, 4);

        /* 16 KB granule, 39-bit TTBR0 (T0SZ=25, TG0=2) and 39-bit TTBR1 (T1SZ=25, TG1=1). */
        const uint64_t tcr_w77 = 25ull | (2ull << 14) | (25ull << 16) | (1ull << 30) | (5ull << 32);
        const uint64_t sp1_val = va_kdat + 0x3000;
        const uint64_t sp0_val = va_udat + 0x2000;
        uint64_t *logbuf = (uint64_t *)(void *)(wmem + 16384 * 8);

        m.stop_pc = ~0ull;
        m.stop_pc2 = ~0ull;
        m.stats_interval = 1000000;
        hv_flush_blocks(&m);

        /* Pass 0 warms up vectors 0x200 and 0x400 in m->hash; Pass 1 verifies zero-NEON hv_fast_dabt! */
        for (int pass = 0; pass < 2; pass++) {
            memset(logbuf, 0, 512);
            hv_cpu_reset(&c, &m);
            seed_cpu(&c, 11 + (uint64_t)pass, sp1_val);
            HvCpu vref = c;
            c.ttbr0_el1 = ul1_pa;
            c.ttbr1_el1 = kl1_pa;
            c.tcr_el1 = tcr_w77;
            c.mair_el1 = 0xff;
            c.vbar_el1 = va_kvec;
            c.sctlr_el1 = (c.sctlr_el1 | 1ull) & ~(1ull << 23); /* MMU on, SPAN=0 -> exception sets PAN */
            c.cpacr_el1 = 3ull << 20;
            c.sp = sp1_val;
            c.sp_el1 = sp1_val;
            c.x[0] = va_kunmap;
            c.x[1] = va_kro;
            c.x[2] = va_ucode;
            c.x[3] = sp0_val;
            c.x[4] = va_uunmap;
            c.x[5] = va_uro;
            c.x[19] = va_kack;
            c.x[24] = 0;
            c.x[28] = va_kdat;
            c.pc = va_kcode;
            uint64_t slow0 = m.stat_slow_mem;
            uint64_t fr0 = m.stats.fast_resumes;
            hv_run(&c);
            if (pass == 1) {
                check("fast_dabt", "4 DABT exceptions logged", c.x[24], 4);
                check("fast_dabt", "zero hv_mem_emulate calls on warm vectors", m.stat_slow_mem - slow0, 0);
                check("fast_dabt", "fast_resumes >= 4", (m.stats.fast_resumes - fr0) >= 4, 1);
                /* Record 0: EL1 read translation fault */
                check("fast_dabt_el1_rd", "vector 0x200", logbuf[0], 0x200);
                check("fast_dabt_el1_rd", "ESR DFSC=0x07 WnR=0", logbuf[1], 0x96000007ull);
                check("fast_dabt_el1_rd", "FAR", logbuf[2], va_kunmap);
                check("fast_dabt_el1_rd", "ELR", logbuf[3], va_kcode + 12);
                check("fast_dabt_el1_rd", "SPSR (NZCV=0x9, DAIF=0x3c0, EL1h, PAN=0)", logbuf[4], 0x900003c5ull);
                check("fast_dabt_el1_rd", "SP_EL1", logbuf[5], sp1_val);
                check("fast_dabt_el1_rd", "PAN set on entry", logbuf[7], HV_PSTATE_PAN);
                /* Record 1: EL1 write permission fault */
                check("fast_dabt_el1_wr", "vector 0x200", logbuf[8], 0x200);
                check("fast_dabt_el1_wr", "ESR DFSC=0x0f WnR=1", logbuf[9], 0x9600004full);
                check("fast_dabt_el1_wr", "FAR", logbuf[10], va_kro);
                check("fast_dabt_el1_wr", "ELR", logbuf[11], va_kcode + 20);
                check("fast_dabt_el1_wr", "PAN set on entry", logbuf[15], HV_PSTATE_PAN);
                /* Record 2: EL0 read translation fault */
                check("fast_dabt_el0_rd", "vector 0x400", logbuf[16], 0x400);
                check("fast_dabt_el0_rd", "ESR DABT_LOWER DFSC=0x07", logbuf[17], 0x92000007ull);
                check("fast_dabt_el0_rd", "FAR", logbuf[18], va_uunmap);
                check("fast_dabt_el0_rd", "ELR", logbuf[19], va_ucode + 0);
                check("fast_dabt_el0_rd", "SPSR (NZCV=0xa, DAIF=0, EL0t)", logbuf[20], 0xa0000000ull);
                check("fast_dabt_el0_rd", "SP banked to SP_EL1", logbuf[21], sp1_val);
                check("fast_dabt_el0_rd", "SP_EL0 preserved", logbuf[22], sp0_val);
                check("fast_dabt_el0_rd", "PAN set on entry", logbuf[23], HV_PSTATE_PAN);
                /* Record 3: EL0 write permission fault */
                check("fast_dabt_el0_wr", "vector 0x400", logbuf[24], 0x400);
                check("fast_dabt_el0_wr", "ESR DABT_LOWER DFSC=0x0f WnR=1", logbuf[25], 0x9200004full);
                check("fast_dabt_el0_wr", "FAR", logbuf[26], va_uro);
                check("fast_dabt_el0_wr", "ELR", logbuf[27], va_ucode + 4);
                check("fast_dabt_el0_wr", "SP banked to SP_EL1", logbuf[29], sp1_val);
                check("fast_dabt_el0_wr", "SP_EL0 preserved", logbuf[30], sp0_val);
                check("fast_dabt_el0_wr", "PAN set on entry", logbuf[31], HV_PSTATE_PAN);
                int v_ok = 1;
                for (int vi = 0; vi < 32; vi++)
                    if (c.v[vi] != vref.v[vi]) v_ok = 0;
                check("fast_dabt", "SIMD v0..v31 preserved bit-for-bit", v_ok, 1);
            }
        }

        /* Inline zero-NEON IRQ delivery on ERET: EL1h (0x280) and EL0t (0x480). */
        for (int is_el0 = 0; is_el0 <= 1; is_el0++) {
            const char *tag = is_el0 ? "eret_irq_el0" : "eret_irq_el1";
            uint64_t target_pc = is_el0 ? (va_ucode + 0x100) : (va_kcode + 0x200);
            uint64_t target_spsr = is_el0 ? 0x60000000ull : 0x60000005ull; /* NZCV=0x6, DAIF=0, EL0t / EL1h */
            for (int pass = 0; pass < 2; pass++) {
                memset(logbuf, 0, 256);
                m.percpu[0].irq_line = 0;
                hv_cpu_reset(&c, &m);
                seed_cpu(&c, 21 + (uint64_t)(is_el0 * 2 + pass), sp1_val);
                HvCpu vref = c;
                c.ttbr0_el1 = ul1_pa;
                c.ttbr1_el1 = kl1_pa;
                c.tcr_el1 = tcr_w77;
                c.mair_el1 = 0xff;
                c.vbar_el1 = va_kvec;
                c.sctlr_el1 = (c.sctlr_el1 | 1ull) & ~(1ull << 23); /* SPAN=0 */
                c.cpacr_el1 = 3ull << 20;
                c.sp = sp1_val;
                c.sp_el1 = sp1_val;
                c.x[3] = sp0_val;
                c.x[19] = va_kack;
                c.x[21] = target_pc;
                c.x[22] = target_spsr;
                c.x[24] = 0;
                c.x[28] = va_kdat;
                c.pc = va_kcode + 0x100;
                uint64_t fr2_0 = m.stats.fr_fail[2];
                uint64_t fr0 = m.stats.fast_resumes;
                uint64_t irq0 = m.stats.interrupts;
                hv_run(&c);
                if (pass == 1) {
                    check(tag, "1 IRQ delivered", c.x[24], 1);
                    check(tag, "interrupts counter +1", m.stats.interrupts - irq0, 1);
                    check(tag, "zero fr_fail[2] (delivered inline)", m.stats.fr_fail[2] - fr2_0, 0);
                    check(tag, "fast_resumes >= 2", (m.stats.fast_resumes - fr0) >= 2, 1);
                    check(tag, "vector offset", logbuf[0], is_el0 ? 0x480 : 0x280);
                    check(tag, "ELR == ERET target", logbuf[3], target_pc);
                    check(tag, "SPSR matches restored PSTATE", logbuf[4], target_spsr);
                    check(tag, "SP banked to SP_EL1", logbuf[5], sp1_val);
                    check(tag, "SP_EL0 preserved", logbuf[6], sp0_val);
                    check(tag, "PAN set on IRQ entry", logbuf[7], HV_PSTATE_PAN);
                    check(tag, "IRQ line cleared", m.percpu[0].irq_line, 0);
                    int v_ok = 1;
                    for (int vi = 0; vi < 32; vi++)
                        if (c.v[vi] != vref.v[vi]) v_ok = 0;
                    check(tag, "SIMD v0..v31 preserved bit-for-bit", v_ok, 1);
                }
            }
        }
        m.percpu[0].irq_line = 0;
        m.stats_interval = 0;
    }
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
