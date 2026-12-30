#include "spike_harness.h"

#include <inttypes.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aot.h"
#include "cpu.h"
#include "machine.h"

/* Exact 1-page guest payload emitted by build_spike.sh (at HV_SPIKE_CODE_VA):
   Computes sum_{i=1..100000} (i * 2) = 10,000,100,000? No: deterministic loop
   touching stack RAM + stolen x12 + ALU + conditional back-edge, ending in RET to STOP_PC:
     0x00: stp  x29, x30, [sp, #-16]!
     0x04: movz x0, #0
     0x08: movz x1, #10000
     0x0c: movz x12, #200          // stolen reg
     0x10: add  x0, x0, x12        // loop: x0 += 200 (10,000 times -> 2,000,000 = 0x1e8480)
     0x14: subs x1, x1, #1
     0x18: b.ne -8                 // back to 0x10
     0x1c: str  x0, [sp, #0]
     0x20: ldr  x2, [sp, #0]
     0x24: ldp  x29, x30, [sp], #16
     0x28: ret
*/
static void fill_spike_guest_page(uint32_t *page) {
    for (uint32_t i = 0; i < HV_AOT_PAGE_INSNS; i++) page[i] = 0xd503201fu; /* nop */
    page[0]  = 0xa9bf7bfdu; /* stp  x29, x30, [sp, #-16]! */
    page[1]  = 0xd2800000u; /* movz x0, #0 */
    page[2]  = 0xd284e201u; /* movz x1, #10000 */
    page[3]  = 0xd280190cu; /* movz x12, #200 */
    page[4]  = 0x8b0c0000u; /* add  x0, x0, x12 */
    page[5]  = 0xf1000421u; /* subs x1, x1, #1 */
    page[6]  = 0x54ffffc1u; /* b.ne -8 (to page[4]) */
    page[7]  = 0xf90003e0u; /* str  x0, [sp, #0] */
    page[8]  = 0xf94003e2u; /* ldr  x2, [sp, #0] */
    page[9]  = 0xa8c17bfdu; /* ldp  x29, x30, [sp], #16 */
    page[10] = 0xd65f03c0u; /* ret */
}

static uint64_t current_phys_footprint_kb(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) return 0;
    return (uint64_t)(info.phys_footprint / 1024ull);
}

int hv_aot_spike_run_ios(const char *framework_binary_path, char *report_buf, size_t report_len) {
    uint64_t rss_before = current_phys_footprint_kb();

    HvAotRuntime rt;
    hv_aot_init(&rt);
    if (hv_aot_load_dylib(&rt, framework_binary_path) < 0) {
        if (report_buf && report_len)
            snprintf(report_buf, report_len, "FAIL: dlopen/register failed for %s", framework_binary_path);
        return 1;
    }
    uint64_t rss_after_load = current_phys_footprint_kb();
    const HvAotModule *mod = rt.modules[0];

    /* Verify __TEXT is strictly PROT_READ | PROT_EXEC (immutable, non-writable). */
    vm_address_t region = (vm_address_t)(uintptr_t)mod->text_base;
    vm_size_t rsize = 0;
    vm_region_basic_info_data_64_t vinfo;
    mach_msg_type_number_t vcount = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t obj = MACH_PORT_NULL;
    kern_return_t kr = vm_region_64(mach_task_self(), &region, &rsize, VM_REGION_BASIC_INFO_64,
                                    (vm_region_info_t)&vinfo, &vcount, &obj);
    if (obj != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), obj);
    int rx_ok = (kr == KERN_SUCCESS && vinfo.protection == (VM_PROT_READ | VM_PROT_EXECUTE));

    /* Set up zero-JIT machine + guest RAM. */
    HvMachine *m = calloc(1, sizeof *m);
    HvCpu *cpu = calloc(1, sizeof *cpu);
    uint32_t *code = aligned_alloc(HV_AOT_PAGE_SIZE, HV_AOT_PAGE_SIZE);
    uint8_t *stack = aligned_alloc(HV_AOT_PAGE_SIZE, 32768u);
    if (!m || !cpu || !code || !stack) {
        free(m); free(cpu); free(code); free(stack);
        hv_aot_free(&rt);
        return 2;
    }

    fill_spike_guest_page(code);
    memset(stack, 0, 32768u);
    hv_aot_machine_init_no_jit(m);
    hv_machine_add_ram(m, HV_SPIKE_CODE_VA, HV_AOT_PAGE_SIZE, code, 0);
    hv_machine_add_ram(m, HV_SPIKE_DATA_VA, 32768u, stack, 0);

    hv_cpu_reset(cpu, m);
    cpu->cpacr_el1 = 3u << 20;
    cpu->el = 0;
    cpu->spsel = 0;
    cpu->sp = HV_SPIKE_DATA_VA + 16384u;
    cpu->x[30] = HV_SPIKE_STOP_PC;
    cpu->pc = HV_SPIKE_CODE_VA;
    m->stop_pc = HV_SPIKE_STOP_PC;

    int rc = hv_aot_run(&rt, cpu);
    int exec_ok = (rc == HV_EXIT_HALT &&
                   cpu->x[0] == HV_SPIKE_EXPECTED_X0 &&
                   cpu->x[2] == HV_SPIKE_EXPECTED_X0 &&
                   cpu->sp == HV_SPIKE_DATA_VA + 16384u);

    /* Verify SMC hash-mismatch rejection. */
    code[1] ^= 1u;
    hv_invalidate_code(m, HV_SPIKE_CODE_VA);
    hv_aot_invalidate_page(&rt, m, HV_SPIKE_CODE_VA);
    void *rejected = hv_aot_lookup(&rt, m, HV_SPIKE_CODE_VA, HV_SPIKE_CODE_VA, 0);
    int smc_ok = (rejected == NULL && rt.stats.hash_mismatches >= 1u);

    uint64_t rss_after_exec = current_phys_footprint_kb();
    int pass = rx_ok && exec_ok && smc_ok && (m->jit.base == NULL && m->jit.capacity == 0);

    if (report_buf && report_len) {
        snprintf(report_buf, report_len,
                 "%s | text=%.2f MB prot=0x%x | jit=%p | x0=0x%" PRIx64 " (want 0x%" PRIx64 ") | "
                 "smc=%s | rss_kb: pre=%" PRIu64 " load=%" PRIu64 " exec=%" PRIu64,
                 pass ? "PASS" : "FAIL",
                 (double)mod->text_size / (1024.0 * 1024.0),
                 vinfo.protection, (void *)m->jit.base,
                 cpu->x[0], HV_SPIKE_EXPECTED_X0,
                 smc_ok ? "rejected" : "FAIL",
                 rss_before, rss_after_load, rss_after_exec);
    }

    hv_aot_free(&rt);
    hv_aot_machine_free_no_jit(m);
    free(m);
    free(cpu);
    free(code);
    free(stack);
    return pass ? 0 : 3;
}
