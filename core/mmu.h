#ifndef HENGEVM_MMU_H
#define HENGEVM_MMU_H

#include <stdint.h>
#include <stdio.h>

#include "cpu.h"

struct HvRam;

typedef enum { HV_ACC_READ = 0, HV_ACC_WRITE = 1, HV_ACC_EXEC = 2 } HvAccess;

/* Result of a stage 1 translation for the EL1&0 regime. */
typedef struct HvWalk {
    uint64_t pa;
    uint32_t fsc;        /* 0 on success, otherwise the abort's fault status code */
    int s1ptw;           /* the fault happened reading a table */
    uint64_t block_size; /* size of the mapping that was found */
    uint8_t r, w, x;     /* permissions at the EL that was asked about */
    uint8_t attr;        /* MAIR attribute byte */
    uint8_t el0_acc;     /* 1 if EL0 has read/write access (AP[1]==1 && !APTable[0]); used for PAN-safe HV_EL1_WINDOW */
} HvWalk;

/* Fault status codes (ESR ISS DFSC/IFSC). */
#define HV_FSC_ADDR_SIZE(l)   (0x00 + (l))
#define HV_FSC_TRANSLATION(l) (0x04 + (l))
#define HV_FSC_ACCESS(l)      (0x08 + (l))
#define HV_FSC_PERMISSION(l)  (0x0c + (l))
#define HV_FSC_EXTERNAL       0x10
#define HV_FSC_ALIGNMENT      0x21

/* el is the EL whose permissions apply (0 for LDTR/STTR at EL1). */
void hv_mmu_walk(HvCpu *cpu, uint64_t va, HvAccess acc, int el, HvWalk *out);
/* Return the host 16 KB L3 table (2048 descriptors, 32 MiB) and hierarchical ap_table/uxn_table for EL0 VA `va`, or NULL. */
const uint64_t *hv_mmu_el0_l3_table(HvCpu *cpu, uint64_t va, int *ap_table_out, int *uxn_table_out);
/* Return the host 16 KB L3 table (2048 descriptors, 32 MiB) and hierarchical ap_table for EL1 VA `va`, or NULL. */
const uint64_t *hv_mmu_el1_l3_table(HvCpu *cpu, uint64_t va, int *ap_table_out);

void hv_tlb_flush(HvCpu *cpu);
void hv_tlb_flush_local(HvCpu *cpu); /* CPU-local TLBI VMALLE1: preserves other processes' pool windows */
void hv_tlb_flush_va(HvCpu *cpu, uint64_t va);
void hv_tlb_flush_user(HvCpu *cpu);
void hv_tlb_flush_user_all(HvCpu *cpu);
void hv_tlb_flush_user_switch(HvCpu *cpu);
int hv_tlb_check_kernel(HvCpu *cpu);
void hv_kva_hist_dump(FILE *f); /* HV_KVA_HIST, see mmu.c */
/* A big range of kernel VAs: its kernel entries and cached branch targets, not every process's entries. */
void hv_tlb_flush_kernel_range(HvCpu *cpu, uint64_t va, uint64_t len);
void hv_tlb_flush_user_range(HvCpu *cpu, uint64_t va, uint64_t len);
void hv_tlb_flush_user_range_asid(HvCpu *cpu, uint64_t va, uint64_t len, int asid);
void hv_tlb_switch_user(HvCpu *cpu, uint64_t old_ttbr0, uint64_t new_ttbr0); /* a process switch */
void hv_tlb_stash_drop(HvCpu *cpu, int asid); /* asid -1: all */
/* Empty the indirect-branch cache for all user (0) or for kernel (1) VAs. */
void hv_ijc_reset(HvCpu *cpu, int kernel);
/* Empty whole tables of it (a bit per block flags value), so nothing in them points at code any more. From the CPU's own
   thread, or with every CPU stopped. */
struct HvPerCpu;
void hv_ijc_empty(struct HvPerCpu *p, uint32_t tables);
void hv_ijc_drop_code_range(HvCpu *cpu, const void *lo, const void *hi);
/* The indirect-branch cache slot of a tag (VA ^ salt); translated code computes the same. */
/* The cache is two-way: a tag's set is two entries, this one (way 0, the one
   filled last) and the next. */
static inline uint32_t hv_ijc_index(uint64_t tag) {
    return (uint32_t)(((tag ^ tag >> 16 ^ tag >> 46) >> 2) & ((1u << (HV_IJC_BITS - 1)) - 1)) << 1;
}
static inline uint32_t hv_ijc_key(uint64_t va, uint64_t salt) {
    return (uint32_t)(((va >> 14) * 0x9e3779b97f4a7c15ull ^ (salt >> 48) * 0xc2b2ae3d27d4eb4full) >> 44);
}
/* Forget one address space's cached user targets. */
void hv_ijc_drop_asid(HvCpu *cpu, uint16_t asid);
/* TTBR0 changed: use the new address space's user entries. */
void hv_ijc_switch(HvCpu *cpu);
void hv_tlb_flush_va_asid(HvCpu *cpu, uint64_t va, int asid); /* asid -1: every address space */
void hv_tlb_flush_va_page(HvCpu *cpu, uint64_t va, int asid);
void hv_tlb_flush_va_page_leaf(HvCpu *cpu, uint64_t va, int asid, int leaf);
void hv_tlb_flush_va_range(HvCpu *cpu, uint64_t va, uint64_t len, int asid, int leaf);
void hv_tlb_flush_asid(HvCpu *cpu, uint16_t asid);
int hv_tlb_check_all(HvCpu *cpu); /* one page: stashes lose only its entries */
void hv_ijc_drop_va(HvCpu *cpu, uint64_t va, int asid);
#if defined(__clang__) && defined(__aarch64__) && defined(__APPLE__)
#define HV_PRESERVE_MOST __attribute__((preserve_most))
#else
#define HV_PRESERVE_MOST
#endif

/* Translated code's TLB miss: walk and fill without the full helper (see mmu.c). */
HV_PRESERVE_MOST int hv_tlb_refill(HvCpu *cpu, uint64_t va, uint32_t flags);
/* Zero-NEON fast path for page-crossing, page-end, and non-SMC code-page GPR loads/stores (0 = handled, 1 = fallback). */
int hv_fast_slow_mem(HvCpu *cpu);
struct HvBlock;
void hv_ijc_fill(HvCpu *cpu, struct HvBlock *b);
int hv_ijc_fill_checked(HvCpu *cpu, struct HvBlock *b); /* only if the TLB still maps it (0: not cached) */
void *hv_ijc_resolve(HvCpu *cpu, uint64_t va, uint32_t flags);
HV_PRESERVE_MOST void *hv_ijc_resolve_asm(HvCpu *cpu, uint64_t va, uint32_t flags); /* bit 0 set if caller must run ISB */
HV_PRESERVE_MOST void *hv_xjump_refill(HvCpu *cpu, uint32_t slot_idx);              /* refill iTLB on cross-page exec_tag miss */
/* Zero-NEON fast MSR/SYS/SVC/ERET handler (see mmu.c): 0 = fall back to hv_helper, 2 = exit to dispatcher, >=4 = resume code (bit 0 = ISB). */
HV_PRESERVE_MOST uint64_t hv_fast_el_helper(HvCpu *cpu, const void *info, uint64_t xt);
/* Zero-NEON fast guest Data Abort directly from hv_tlb_refill (see mmu.c): 0 = fall back to hv_helper, >=4 = resume vector (bit 0 = ISB). */
HV_PRESERVE_MOST uint64_t hv_fast_dabt(HvCpu *cpu, const void *info, uint64_t va, uint32_t fault_code);
/* Another CPU's TLBI of one page: drop target's entries for it from here. 1 if
   that is enough (no page walk of target's raced it), 0 if target must do it
   itself and be waited for. Its branch cache is still target's own business. */
/* asid -1: all. 1: done; 0: raced the target's own page walk or cache fill
   (try again); -1: the target has to do it itself. */
int hv_tlbi_drop_remote_va(HvCpu *target, uint64_t va, int asid);       /* just the cached branch targets in the page */
int hv_tlbi_drop_remote_va_leaf(HvCpu *target, uint64_t va, int asid, int leaf);
/* Lock-free remote TLBI ASIDE1IS when target is running a different ASID: 1 done, 0 raced (retry), -1 target must do it. */
int hv_tlbi_drop_remote_asid(HvCpu *target, uint16_t asid);
/* The same for npages pages from va in one go (big range TLBIs; HV_RANGE_DROP sets how big). */
int hv_tlbi_drop_remote_range(HvCpu *target, uint64_t va, uint64_t npages, int asid);
int hv_tlbi_drop_remote_range_leaf(HvCpu *target, uint64_t va, uint64_t npages, int asid, int leaf);
void hv_ijc_drop_range(HvCpu *cpu, uint64_t va, uint64_t len, int asid);
void hv_ucode_add(HvCpu *cpu, uint64_t va); /* a user target was cached in this page (current address space) */
void hv_tlb_protect_code(HvCpu *cpu, const uint8_t *host_page);
void hv_tlb_protect_code_page(HvCpu *cpu, struct HvRam *ram, uint64_t pg); /* the same, filtered by the CPU's write bloom */

/* Translates for a C access of `len` bytes that stays inside one 16 KB page,
   filling the TLB when the page is ordinary RAM. Returns 0 and sets *pa, or the
   fault status code. */
uint32_t hv_mmu_access(HvCpu *cpu, uint64_t va, HvAccess acc, int el, uint64_t *pa);

/* For cross-page chaining: look up va in table 3 (iTLB), or walk+fill it (plus empty 64 KB
   neighbors) inside walk_begin_group..walk_end. Returns host addend, or 0 if not executable RAM. */
uint64_t hv_itlb_lookup_only(HvCpu *cpu, uint64_t va, int el);
uint64_t hv_itlb_lookup_or_walk(HvCpu *cpu, uint64_t va, int el);
uint64_t hv_itlb_lookup_or_fill(HvCpu *cpu, uint64_t va, int el);

/* For the dispatcher: host pointer to the guest instructions at va and how many
   can be read before the page ends. On a fault, the instruction abort is taken
   and NULL is returned. */
const uint32_t *hv_mmu_fetch(HvCpu *cpu, uint64_t va, uint64_t *pa, uint32_t *avail);

/* Read user L2 descriptor for chunk c of [va_lo, va_lo + 256*32MB) under ttbr0 (16 KB granule). Returns 1 if valid table desc. */
int hv_mmu_read_user_l2_desc(HvCpu *cpu, uint64_t ttbr0, uint64_t va_lo, uint32_t chunk, uint64_t *attrs, uint64_t *desc);
/* Compare ttbr0's L2 descriptors against expected_l2[] for bits set in expected_mask[]; writes matching bits to keep[4]. */
int hv_mmu_match_shared_l2(HvCpu *cpu, uint64_t ttbr0, uint64_t va_lo, uint64_t expected_attrs,
                           const uint64_t expected_mask[4], const uint64_t expected_l2[256], uint64_t keep[4]);

#endif
