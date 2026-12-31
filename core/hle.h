#ifndef HENGEVM_HLE_H
#define HENGEVM_HLE_H

#include <stdint.h>

#include "cpu.h"

/* Swing 3: Verified Native Bulk-Memory High-Level Emulation (HLE).
   Intercepts pure leaf bulk-memory routines ONLY when their exact machine-code bytes
   match a verified content hash on a read-only guest page. Executes host native memory
   operations 16 KB page-at-a-time over guest RAM while respecting permissions, code-page
   write protection, MMIO, watchpoints, and alignment. On any edge case (TLB miss, RO/code
   page, unmapped fault, overlap corner, or hash mismatch), returns 0 so the caller falls
   back untouched to normal execution (AOT, interpreter, or JIT). */

typedef enum HvHleKind {
    HV_HLE_NONE = 0,
    HV_HLE_MEMSET,        /* void *memset(void *dst, int c, size_t n) */
    HV_HLE_BZERO,         /* void bzero(void *dst, size_t n) */
    HV_HLE_MEMMOVE,       /* void *memmove(void *dst, const void *src, size_t n) */
    HV_HLE_MEMCPY,        /* void *memcpy(void *dst, const void *src, size_t n) */
    HV_HLE_MEMCMP,        /* int memcmp(const void *a, const void *b, size_t n) */
    HV_HLE_STRLEN,        /* size_t strlen(const char *s) */
    HV_HLE_PMAP_ZERO_PAGE,/* void pmap_zero_page(ppnum_t pn) or bzero_phys(pa, 16384) */
    HV_HLE_PMAP_COPY_PAGE,/* void pmap_copy_page(ppnum_t src, ppnum_t dst) */
    HV_HLE_BZERO_PHYS,    /* void bzero_phys(void *dst, size_t n) (XNU 64B dc zva loop) */
    HV_HLE_FILL_PAGE,     /* void fillPage(void *dst, size_t n, uint32_t pat) (XNU 128B stnp loop) */
    HV_HLE_MEMCMP_ZERO,   /* int memcmp_zero_ptr_aligned(const void *ptr, size_t n) (0=zero, 1=nonzero) */
    HV_HLE_KIND_COUNT
} HvHleKind;

typedef struct HvHleSig {
    uint64_t code_hash64; /* FNV-1a 64-bit hash of first `sig_bytes` instructions at function entry */
    uint32_t sig_bytes;   /* exact byte length hashed (e.g. 64..256 bytes, capped at page end) */
    HvHleKind kind;
    const char *name;
} HvHleSig;

/* FNV-1a 64-bit hash helper shared by HLE registration and verification. */
uint64_t hv_hle_hash64(const void *data, size_t len);

/* Register a verified function signature (e.g., extracted from the guest's libsystem_platform or XNU).
   Returns 0 on success, -1 if table full. */
int hv_hle_register(uint64_t code_hash64, uint32_t sig_bytes, HvHleKind kind, const char *name);

/* Reset all registered HLE signatures (for tests). */
void hv_hle_reset(void);

/* Check whether the guest code at (code_ptr, avail_bytes) matches a registered HLE signature. */
HvHleKind hv_hle_match_bytes(const uint8_t *code_ptr, size_t avail_bytes);

/* Execute a matched leaf bulk-memory HLE routine on `cpu` (using x0..x2 arguments, setting x0
   return value and advancing cpu->pc = cpu->x[30] on success).
   Returns 1 if fully handled natively, 0 to fall back untouched to normal guest execution. */
int hv_hle_exec(HvCpu *cpu, HvHleKind kind);

/* Statistics counters for verification. */
typedef struct HvHleStats {
    uint64_t hits[16];
    uint64_t fallbacks[16];
    uint64_t bytes_moved;
} HvHleStats;

void hv_hle_get_stats(HvHleStats *out);
extern HvHleStats hv_hle_g_stats;

#endif
