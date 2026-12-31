#ifndef HENGEVM_WINDOW_H
#define HENGEVM_WINDOW_H

#include <signal.h>
#include <stdint.h>

#include "cpu.h"

/* HV_EL0_WINDOW=mode: guest user memory mapped straight into this process via a machine-wide
   ASID-pinned persistent window pool (see window.c).
   Modes: 8 = [4 GB, 12 GB), 16 = [4 GB, 20 GB), 12 = [0, 12 GB), 30..40 = [0, 2^mode). */

struct HvMachine;
struct HvPerCpu;

#ifndef HV_PRESERVE_MOST
#if defined(__clang__) && defined(__aarch64__) && defined(__APPLE__)
#define HV_PRESERVE_MOST __attribute__((preserve_most))
#else
#define HV_PRESERVE_MOST
#endif
#endif

int hv_window_enabled(void);                  /* mode, or 0 */
static inline int hv_window_has_primary(int mode) { return mode >= 2 && mode != 3; }
static inline int hv_window_has_swin(int mode) { return mode == 1 || mode == 2 || mode == 3; }
int hv_window_win2_shift(void);               /* secondary heap window log2 size (30..36), or 0 */
int hv_kwindow_shift(void);                   /* HV_EL1_WINDOW log2 size (30..36), or 0 */
uint64_t hv_kwindow_latched_tag(const struct HvMachine *m); /* latched kwin tag (lo >> shift), or ~0ull */
int hv_swin_chunk_confirmed(const struct HvMachine *m, uint64_t va); /* 1 iff va lies in a pure-RO confirmed swin chunk */
HV_PRESERVE_MOST void hv_window_note_hi_refill(HvCpu *cpu, uint64_t va); /* latch win2 on hot >=64GB UXN=1 heap */
HV_PRESERVE_MOST void hv_kwindow_note_refill(HvCpu *cpu, uint64_t va);   /* latch global TTBR1 kernel window */
HV_PRESERVE_MOST void hv_swin_note_refill(HvCpu *cpu, uint64_t va, int writable); /* discover pure-RO shared-dyld chunks */
/* Up front, before any code is translated: reserve the machine-wide pool, or disable the knob. */
int hv_window_reserve(struct HvMachine *m, int ncpus);
void hv_window_pool_free(struct HvMachine *m); /* release the entire pool on machine teardown */
int hv_window_attach(HvCpu *cpu);             /* attach cpu to a pool window (lazy-inits pool in tests); 0 on success or when off */
void hv_window_detach(HvCpu *cpu);
void hv_window_free_percpu(struct HvPerCpu *pc); /* clear per-CPU pointer on machine teardown */
/* Process switch: hit an ASID-pinned pool window, detach on dummy TTBR0, or claim LRU idle window. */
void hv_window_switch(HvCpu *cpu, uint64_t old_ttbr0, uint64_t new_ttbr0, int new_is_real,
                      uint64_t keep_src_ttbr0, uint64_t keep_lo, const uint64_t *keep_mask, uint32_t nchunks);
/* Fast zero-syscall window helpers for hv_fast_el_helper (no NEON save/restore).
   Return 1 if handled without syscalls, 0 if caller must fall back to full helper. */
int hv_window_switch_fast(HvCpu *cpu, uint64_t new_ttbr0, int new_is_real);
int hv_window_try_drop_fast(HvCpu *cpu, uint64_t va, uint64_t len, int asid);
int hv_kwindow_try_drop_fast(HvCpu *cpu, uint64_t va, uint64_t len);
int hv_window_has_stale_asid_fast(HvCpu *cpu, int asid, uint64_t keep_ttbr0);
void hv_window_drop_all(HvCpu *cpu);
void hv_window_drop_cpu(HvCpu *cpu); /* local TLBI VMALLE1: drop only this CPU's attached window + matching ASID */
void hv_kwindow_drop_all(HvCpu *cpu);
void hv_kwindow_reset_latch(HvCpu *cpu);
void hv_kwindow_drop_range(HvCpu *cpu, uint64_t va, uint64_t len);
void hv_window_drop_asid(HvCpu *cpu, int asid); /* asid < 0: all windows */
void hv_window_drop_stale_asid(HvCpu *cpu, int asid, uint64_t keep_ttbr0);
/* Every page but those in the 32 MB chunks set in keep (bit c: lo + c * 32 MB), as a process switch keeps them. */
void hv_window_drop_except(HvCpu *cpu, uint64_t lo, const uint64_t *keep, uint32_t nchunks);
void hv_window_drop_range(HvCpu *cpu, uint64_t va, uint64_t len); /* all windows in pool */
void hv_window_drop_range_asid(HvCpu *cpu, uint64_t va, uint64_t len, int asid); /* matching ASID windows in pool */
void hv_window_drop_range_cpu(HvCpu *cpu, uint64_t va, uint64_t len, int asid);  /* only cpu's attached window */
void hv_window_protect(HvCpu *cpu, const uint8_t *host_page);     /* page became code: read-only in every pool window */
/* A host fault: 1 if it was an access through a window (handled: the context now retries it, or goes to the
   access's TLB path), 0 if not. From the SIGBUS/SIGSEGV handler. */
int hv_window_signal(struct HvMachine *m, siginfo_t *info, void *ctx);

#endif
