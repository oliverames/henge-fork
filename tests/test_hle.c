#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cpu.h"
#include "hle.h"
#include "machine.h"
#include "mmu.h"

int main(void) {
    static HvMachine m;
    memset(&m, 0, sizeof m);
    HvCpu *cpu = NULL;
    posix_memalign((void **)&cpu, 4096, sizeof *cpu);
    memset(cpu, 0, sizeof *cpu);
    uint8_t *ram = NULL;
    posix_memalign((void **)&ram, 16384, 1 << 20);
    memset(ram, 0, 1 << 20);

    hv_machine_init(&m, 4 << 20);
    hv_machine_add_ram(&m, 0x40000000ull, 1 << 20, ram, 0);
    cpu->m = &m;
    cpu->index = 0;
    cpu->pc_state = &m.percpu[0];
    m.cpus[0] = cpu;
    m.ncpus = 1;
    cpu->el = 0;
    cpu->sctlr_el1 = 0; /* flat MMU off for unit tests */
    hv_tlb_flush(cpu);

    uint64_t base = 0x40000000ull;

    /* 1. Multi-page memset + memcmp + strlen */
    cpu->x[0] = base + 0x3f00; /* crosses 16 KB page boundary */
    cpu->x[1] = 0xAB;
    cpu->x[2] = 0x4500;
    cpu->x[30] = 0x12345678ull;
    assert(hv_hle_exec(cpu, HV_HLE_MEMSET) == 1);
    assert(cpu->x[0] == base + 0x3f00);
    assert(cpu->pc == 0x12345678ull);
    for (size_t i = 0; i < 0x4500; i++) assert(ram[0x3f00 + i] == 0xAB);

    /* 2. Forward & backward overlapping memmove across 16 KB page boundaries */
    uint8_t ref[1 << 16];
    for (size_t i = 0; i < sizeof ref; i++) {
        ram[0x10000 + i] = (uint8_t)((i * 37 + 13) & 0xff);
        ref[i] = ram[0x10000 + i];
    }
    /* Backward overlap: dst > src, crossing multiple 16 KB pages */
    cpu->x[0] = base + 0x10000 + 0x3210;
    cpu->x[1] = base + 0x10000 + 0x0100;
    cpu->x[2] = 0x9abc;
    cpu->x[30] = 0x99990000ull;
    assert(hv_hle_exec(cpu, HV_HLE_MEMMOVE) == 1);
    memmove(ref + 0x3210, ref + 0x0100, 0x9abc);
    assert(memcmp(ram + 0x10000, ref, sizeof ref) == 0);

    /* Forward overlap: dst < src, crossing multiple 16 KB pages */
    cpu->x[0] = base + 0x10000 + 0x0080;
    cpu->x[1] = base + 0x10000 + 0x4010;
    cpu->x[2] = 0x8900;
    assert(hv_hle_exec(cpu, HV_HLE_MEMMOVE) == 1);
    memmove(ref + 0x0080, ref + 0x4010, 0x8900);
    assert(memcmp(ram + 0x10000, ref, sizeof ref) == 0);

    /* 3. memcmp equal & unequal across page boundary */
    memcpy(ram + 0x40000, ram + 0x10000, 0x6000);
    cpu->x[0] = base + 0x40000;
    cpu->x[1] = base + 0x10000;
    cpu->x[2] = 0x6000;
    assert(hv_hle_exec(cpu, HV_HLE_MEMCMP) == 1);
    assert(cpu->x[0] == 0);
    ram[0x40000 + 0x4123] ^= 1;
    cpu->x[0] = base + 0x40000;
    cpu->x[1] = base + 0x10000;
    cpu->x[2] = 0x6000;
    assert(hv_hle_exec(cpu, HV_HLE_MEMCMP) == 1);
    assert((int64_t)cpu->x[0] != 0);

    /* 4. strlen crossing 16 KB page boundary */
    memset(ram + 0x53f00, 'A', 0x500);
    ram[0x53f00 + 0x500] = 0;
    cpu->x[0] = base + 0x53f00;
    assert(hv_hle_exec(cpu, HV_HLE_STRLEN) == 1);
    assert(cpu->x[0] == 0x500);

    /* 5a. Code-page write: succeeds natively AND triggers Dekker-safe SMC invalidation! */
    uint64_t code_pg = 0x60000 >> HV_TLB_PAGE_BITS;
    m.ram[0].code_pages[code_pg] = 1;
    m.ram[0].code_sub[code_pg] = 1ull;
    uint32_t wseq0 = m.ram[0].write_seq[code_pg];
    ram[0x5fff0] = 0x55;
    ram[0x60000] = 0x77;
    cpu->x[0] = base + 0x5fff0;
    cpu->x[1] = 0xFF;
    cpu->x[2] = 0x40;
    cpu->x[30] = 0x42424242ull;
    assert(hv_hle_exec(cpu, HV_HLE_MEMSET) == 1);
    assert(ram[0x5fff0] == 0xFF && ram[0x60000] == 0xFF && ram[0x6002f] == 0xFF);
    assert(m.ram[0].write_seq[code_pg] > wseq0);
    assert(m.ram[0].code_sub[code_pg] == 0 && m.ram[0].code_pages[code_pg] == 0);
    assert(cpu->pc == 0x42424242ull);

    /* 5b. Watchpoint active: MUST refuse and leave memory untouched! */
    m.watch_va = base + 0x60000;
    ram[0x5fff0] = 0x55;
    ram[0x60000] = 0x77;
    cpu->x[0] = base + 0x5fff0;
    cpu->x[1] = 0xAA;
    cpu->x[2] = 0x40;
    cpu->pc = 0x43434343ull;
    assert(hv_hle_exec(cpu, HV_HLE_MEMSET) == 0);
    assert(ram[0x5fff0] == 0x55 && ram[0x60000] == 0x77);
    assert(cpu->pc == 0x43434343ull);
    m.watch_va = 0;

    /* 6. EL1 kernel HLE: bzero_phys, fillPage, memcmp_zero_ptr_aligned */
    cpu->el = 1;
    hv_tlb_flush(cpu);
    memset(ram + 0x70000, 0xCC, 0x8000);
    cpu->x[0] = base + 0x70000;
    cpu->x[1] = 0x8000;
    cpu->x[30] = 0xfffffe0011223344ull;
    assert(hv_hle_exec(cpu, HV_HLE_BZERO_PHYS) == 1);
    assert(cpu->x[0] == base + 0x78000 && cpu->x[1] == 0 && cpu->nzcv == 0x60000000ull);
    assert(cpu->pc == 0xfffffe0011223344ull);
    for (size_t i = 0; i < 0x8000; i++) assert(ram[0x70000 + i] == 0);

    /* memcmp_zero_ptr_aligned: all-zero vs 1 non-zero byte at end of 2nd page */
    cpu->x[0] = base + 0x70000;
    cpu->x[1] = 0x8000;
    assert(hv_hle_exec(cpu, HV_HLE_MEMCMP_ZERO) == 1);
    assert(cpu->x[0] == 0);
    ram[0x77fff] = 0x01;
    cpu->x[0] = base + 0x70000;
    cpu->x[1] = 0x8000;
    assert(hv_hle_exec(cpu, HV_HLE_MEMCMP_ZERO) == 1);
    assert(cpu->x[0] == 1);

    /* fillPage: 32-bit pattern across 2 pages */
    cpu->x[0] = base + 0x70000;
    cpu->x[1] = 0x8000;
    cpu->x[2] = 0xdeadbeefu;
    assert(hv_hle_exec(cpu, HV_HLE_FILL_PAGE) == 1);
    assert(cpu->x[0] == base + 0x78000 && cpu->x[1] == 0);
    for (size_t i = 0; i < 0x8000; i += 4) {
        uint32_t w;
        memcpy(&w, ram + 0x70000 + i, 4);
        assert(w == 0xdeadbeefu);
    }
    cpu->el = 0;

    /* 7. Hash registration & exact byte matching */
    hv_hle_reset();
    uint32_t sample_fn[16] = {0xd503201f, 0xaa0003e3, 0xb40000a2, 0x38001461};
    uint64_t h = hv_hle_hash64(sample_fn, sizeof sample_fn);
    assert(hv_hle_register(h, sizeof sample_fn, HV_HLE_MEMSET, "test_memset") == 0);
    assert(hv_hle_match_bytes((const uint8_t *)sample_fn, sizeof sample_fn) == HV_HLE_MEMSET);
    sample_fn[3] ^= 1;
    assert(hv_hle_match_bytes((const uint8_t *)sample_fn, sizeof sample_fn) == HV_HLE_NONE);

    HvHleStats st;
    hv_hle_get_stats(&st);
    printf("test_hle: ALL PASSED (memset/memmove/memcmp/strlen/code-protect/hash)\n");
    free(ram);
    free(cpu);
    return 0;
}
