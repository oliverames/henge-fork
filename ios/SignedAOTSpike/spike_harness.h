#ifndef HENGEVM_IOS_AOT_SPIKE_HARNESS_H
#define HENGEVM_IOS_AOT_SPIKE_HARNESS_H

#include <stddef.h>
#include <stdint.h>

/* Built-in 1-page guest payload constants (must match build_spike.sh). */
#define HV_SPIKE_CODE_VA  0x100000000ull
#define HV_SPIKE_DATA_VA  0x100020000ull
#define HV_SPIKE_STOP_PC  0x1000ff000ull
#define HV_SPIKE_EXPECTED_X0 0x00000000001e8480ull /* 2,000,000 iterations sum check */

/* Load and execute a signed iOS AOT framework binary (e.g.
   "<bundle>/Frameworks/HengeAOTSpike.framework/HengeAOTSpike") with ZERO JIT,
   ZERO debugger, and ZERO MAP_JIT. Verifies R-X protection, RSS footprint,
   exact register/RAM output, and SMC hash-mismatch rejection.
   Returns 0 on full pass, non-zero on failure. */
int hv_aot_spike_run_ios(const char *framework_binary_path, char *report_buf, size_t report_len);

#endif
