#ifndef HENGEVM_INTERP_H
#define HENGEVM_INTERP_H

#include <stdint.h>

#include "cpu.h"

/* Zero-JIT A64 architectural interpreter operating directly on HvCpu/HvMachine.
 *
 * Floating-point state invariant:
 *   Both hv_interp_step() and hv_interp_run() expect cpu->fpcr and cpu->fpsr
 *   to hold the guest's current FPCR/FPSR values on entry, and write updated
 *   guest FPCR/FPSR back to cpu->fpcr/cpu->fpsr before returning (while
 *   preserving the host thread's FPCR/FPSR across the call). If invoked from
 *   code that previously called hv_fp_enter(cpu), call hv_fp_leave(cpu) first
 *   and hv_fp_enter(cpu) afterward.
 */

/* Execute a single guest instruction at cpu->pc.
 * Returns 0 (HV_EXIT_NONE) if execution should continue normally, or a
 * nonzero HV_EXIT_* status (e.g. HV_EXIT_EXCEPTION, HV_EXIT_WFI,
 * HV_EXIT_HALT, HV_EXIT_UNSUPPORTED). */
int hv_interp_step(HvCpu *cpu);

/* Run guest instructions in a tight zero-JIT loop starting at cpu->pc until
 * one of the following occurs:
 *   - max_insns > 0 and max_insns instructions have been executed
 *   - cpu->halted or cpu->off becomes nonzero
 *   - cpu->pc matches m->stop_pc or m->stop_pc2 (without stop_hook)
 *   - stop_check != NULL and stop_check(cpu, cpu->pc) returns nonzero
 *     (e.g. an AOT/compiled entry is available for cpu->pc)
 *   - cpu->exit_req is nonzero or an unmasked IRQ/FIQ is pending
 *   - WFI or an instruction-fetch fault loop occurs
 * Sets cpu->exit_reason to the reason execution stopped and returns the
 * number of guest instructions executed. */
uint64_t hv_interp_run(HvCpu *cpu, uint64_t max_insns, int (*stop_check)(HvCpu *, uint64_t pc));

#endif
