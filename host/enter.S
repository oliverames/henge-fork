// Entering and leaving translated code.
//
// hv_enter(HvCpu *cpu, void *block) saves the host's callee-saved registers,
// loads the guest registers, and jumps to the block. Blocks have no prologue:
// x0 and x1 are already guest values, so a chained block can jump straight in.
// The block leaves through cpu->exit_routine, which is hv_exit below: by then
// the block has stored guest x0, x1 and pc into the HvCpu.
//
// Host x12, x13 and x15 are free scratch: guest x12, x13, x14 and x15 live in
// the HvCpu (x14 = &cpu->x[0], x12/x13/x15 = scratch), so the translator never
// spills them and hv_exit does not save them.
//
// hv_helper_entry is how a block calls C without leaving: the block stores
// guest x0, x1 and x30, puts a HvHelperInfo pointer in x0 and does `blr` to it.
// Everything else is saved here, hv_helper(cpu, info) runs on the host stack,
// and either every guest register is reloaded and the block resumes (it then
// reloads x0 itself), or the helper asked to leave and we go out through hv_exit.

#define CPU_NZCV 0x108
#define CPU_V 0x200
#define CPU_FPCR 0x1e0
#define CPU_FPSR 0x1e8
#define CPU_HELPER_RET 0x1d8
#define CPU_HELPER_FROM 0x5e8
#define CPU_SP 0xf8
#define CPU_HOST_SP 0x4a0
#define CPU_PC 0x100
#define CPU_EXIT 0x110
#define CPU_EXIT_REQ 0x600
#define CPU_LAST_STUB 0x468
#define CPU_REFILL_RET 0x4c8
#define CPU_IJC_SALT 0x1c0
#define CPU_IJC_SHARED_SALT 0x198
#define CPU_IJC_TAB 0x4d0
#define CPU_MISS_SITE 0x478
#ifndef HV_IJC_BITS
#define HV_IJC_BITS 18
#endif
#define IJC_BITS HV_IJC_BITS
#ifndef HV_TLB_BITS
#define HV_TLB_BITS 14
#endif
#define CPU_BASE_PAGES ((1 << HV_TLB_BITS) * 4 * 16 / 4096)
#define CPU_INFO 0x5a8
#define CPU_JOIN 0x5b8
#define CPU_SLOT_INFO 0x5c0
#define CPU_SLOTS 0x5c8
#define CPU_WIN_BASE 0x190
#define CPU_AOT_SLIDE 0x830

    .text
    .p2align 2
    .globl _hv_enter
    .globl _hv_exit
.globl _hv_exit_saved
    .globl _hv_helper_entry
    .globl _hv_helper_thunk
    .globl _hv_chain_thunk
    .globl _hv_ijc_thunk
    .globl _hv_xjump_thunk
    .globl _hv_slow_thunk
    .globl _hv_exit_thunk
    .globl _hv_chain_slot_thunk
    .globl _hv_xjump_slot_thunk
    .globl _hv_ijc_miss_thunk
    .globl _hv_ret_miss_thunk
    .globl _hv_pic_miss_thunk
    .globl _hv_refill_thunk
    .globl _hv_fp_enter
    .globl _hv_fp_leave
    .globl _hv_get_qreg
    .globl _hv_set_qreg

// Not x12, x13, x14, x15, x18: guest x12..x15 and x18 live in the HvCpu (x14 = base, x12/x13/x15 = scratch).
.macro SAVE_X2_X29
    stp x2, x3, [x14, #16]
    stp x4, x5, [x14, #32]
    stp x6, x7, [x14, #48]
    stp x8, x9, [x14, #64]
    stp x10, x11, [x14, #80]
    str x13, [x14, #104]
    stp x16, x17, [x14, #128]
    stp x19, x20, [x14, #152]
    stp x21, x22, [x14, #168]
    stp x23, x24, [x14, #184]
    str x26, [x14, #208]
    stp x27, x28, [x14, #216]
    str x29, [x14, #232]
.endm

// Save only q0..q31 (when CPU_NZCV was already saved into [x14, #CPU_NZCV]).
.macro SAVE_FP_ONLY
    stp q0, q1, [x14, #512]
    stp q2, q3, [x14, #544]
    stp q4, q5, [x14, #576]
    stp q6, q7, [x14, #608]
    stp q8, q9, [x14, #640]
    stp q10, q11, [x14, #672]
    stp q12, q13, [x14, #704]
    stp q14, q15, [x14, #736]
    stp q16, q17, [x14, #768]
    stp q18, q19, [x14, #800]
    stp q20, q21, [x14, #832]
    stp q22, q23, [x14, #864]
    stp q24, q25, [x14, #896]
    stp q26, q27, [x14, #928]
    stp q28, q29, [x14, #960]
    stp q30, q31, [x14, #992]
.endm

// Uses x0 as a temporary, so x0 must already be saved.
.macro SAVE_FLAGS_FP
    mrs x0, nzcv
    str x0, [x14, #CPU_NZCV]
    SAVE_FP_ONLY
.endm

// Uses x0 and x1 as temporaries. FPCR and FPSR are not here: reading or writing
// them stalls the pipeline, so the guest's values simply stay in the host
// registers for as long as hv_run runs (see hv_fp_enter/hv_fp_leave).
.macro LOAD_FLAGS_FP
    ldp q0, q1, [x14, #512]
    ldp q2, q3, [x14, #544]
    ldp q4, q5, [x14, #576]
    ldp q6, q7, [x14, #608]
    ldp q8, q9, [x14, #640]
    ldp q10, q11, [x14, #672]
    ldp q12, q13, [x14, #704]
    ldp q14, q15, [x14, #736]
    ldp q16, q17, [x14, #768]
    ldp q18, q19, [x14, #800]
    ldp q20, q21, [x14, #832]
    ldp q22, q23, [x14, #864]
    ldp q24, q25, [x14, #896]
    ldp q26, q27, [x14, #928]
    ldp q28, q29, [x14, #960]
    ldp q30, q31, [x14, #992]
    ldr x0, [x14, #CPU_NZCV]
    msr nzcv, x0
.endm

.macro LOAD_X1_X30
    ldr x1, [x14, #8]
    ldp x2, x3, [x14, #16]
    ldp x4, x5, [x14, #32]
    ldp x6, x7, [x14, #48]
    ldp x8, x9, [x14, #64]
    ldp x10, x11, [x14, #80]
    ldr x13, [x14, #104]
    ldp x16, x17, [x14, #128]
    ldp x19, x20, [x14, #152]
    ldp x21, x22, [x14, #168]
    ldp x23, x24, [x14, #184]
    ldr x26, [x14, #208]
    ldp x27, x28, [x14, #216]
    ldp x29, x30, [x14, #232]
.endm

// Around a call to C from translated code that keeps every guest register live: only what C may
// clobber (it uses no SIMD: see read_desc in core/mmu.c). Under Apple Clang arm64 preserve_most,
// C preserves x9..x15 and x19..x29, so BEFORE_C/AFTER_C skip x9..x11 (x12..x15 are stolen).
// x12, x13 and x15 are free.
.macro BEFORE_C_NO_X30
    stp x0, x1, [x14, #0]
    stp x2, x3, [x14, #16]
    stp x4, x5, [x14, #32]
    stp x6, x7, [x14, #48]
#if defined(__clang__) && defined(__aarch64__) && defined(__APPLE__)
    str x8, [x14, #64]
#else
    stp x8, x9, [x14, #64]
    stp x10, x11, [x14, #80]
    str x13, [x14, #104]
#endif
    stp x16, x17, [x14, #128]
    mrs x0, nzcv
    str x0, [x14, #CPU_NZCV]
    mov x0, sp
    str x0, [x14, #CPU_SP]
    ldr x0, [x14, #CPU_HOST_SP]
    mov sp, x0
    sub x0, x14, #CPU_BASE_PAGES, lsl #12
.endm
.macro BEFORE_C
    str x30, [x14, #240]
    BEFORE_C_NO_X30
.endm
.macro AFTER_C_NO_X30             // C's answer is in x0; it is in x12 after this
#if !(defined(__clang__) && defined(__aarch64__) && defined(__APPLE__))
    ldr x14, [sp, #160]
#endif
    mov x12, x0
    ldr x0, [x14, #CPU_SP]
    mov sp, x0
    ldr x0, [x14, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x14, #0]
    ldp x2, x3, [x14, #16]
    ldp x4, x5, [x14, #32]
    ldp x6, x7, [x14, #48]
#if defined(__clang__) && defined(__aarch64__) && defined(__APPLE__)
    ldr x8, [x14, #64]
#else
    ldp x8, x9, [x14, #64]
    ldp x10, x11, [x14, #80]
    ldr x13, [x14, #104]
#endif
    ldp x16, x17, [x14, #128]
.endm
.macro AFTER_C
    AFTER_C_NO_X30
    ldr x30, [x14, #240]
.endm
// Save/restore the remaining guest GPRs not saved by BEFORE_C (leaving CPU_NZCV, CPU_SP, and q0..q31 intact).
.macro SAVE_GPRS_AFTER_BEFORE_C
#if defined(__clang__) && defined(__aarch64__) && defined(__APPLE__)
    str x9, [x14, #72]
    stp x10, x11, [x14, #80]
    str x13, [x14, #104]
#endif
    stp x19, x20, [x14, #152]
    stp x21, x22, [x14, #168]
    stp x23, x24, [x14, #184]
    str x26, [x14, #208]
    stp x27, x28, [x14, #216]
    str x29, [x14, #232]
.endm
.macro LOAD_GPRS_AFTER_BEFORE_C
#if defined(__clang__) && defined(__aarch64__) && defined(__APPLE__)
    ldr x9, [x14, #72]
    ldp x10, x11, [x14, #80]
    ldr x13, [x14, #104]
#endif
    ldp x19, x20, [x14, #152]
    ldp x21, x22, [x14, #168]
    ldp x23, x24, [x14, #184]
    ldr x26, [x14, #208]
    ldp x27, x28, [x14, #216]
    ldr x29, [x14, #232]
.endm
// Save the remaining guest registers not saved by BEFORE_C (leaving CPU_NZCV and CPU_SP intact).
.macro SAVE_REST_AFTER_BEFORE_C
    SAVE_GPRS_AFTER_BEFORE_C
    SAVE_FP_ONLY
.endm

_hv_enter:
    stp x29, x30, [sp, #-176]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    str x1, [sp, #160]

    add x14, x0, #CPU_BASE_PAGES, lsl #12
    LOAD_FLAGS_FP
    LOAD_X1_X30
    ldr x15, [sp, #160]
    str x14, [sp, #160]
    // From here the SP register holds the guest's SP (a guest address: nothing
    // may push onto it). The host's is kept in the HvCpu until the block leaves.
    mov x0, sp
    str x0, [x14, #CPU_HOST_SP]
    ldr x0, [x14, #CPU_SP]
    mov sp, x0
    ldr x0, [x14, #0]
    ldr x25, [x14, #CPU_WIN_BASE]
    // Only run ISB when entering a block published by another CPU since our last ISB (bit 0 set by dispatcher).
    tbz x15, #0, 1f
    bic x15, x15, #1
    isb
1:  br x15

_hv_exit:
    // x0, x1 and pc are already in the HvCpu. Back to the host's stack first.
    mov x0, sp
    str x0, [x14, #CPU_SP]
    ldr x0, [x14, #CPU_HOST_SP]
    mov sp, x0
    SAVE_X2_X29
    str x30, [x14, #240]
    SAVE_FLAGS_FP
_hv_exit_saved:
Lrestore_host:
    ldp d14, d15, [sp, #144]
    ldp d12, d13, [sp, #128]
    ldp d10, d11, [sp, #112]
    ldp d8, d9, [sp, #96]
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #176
    ret

_hv_helper_entry:
    // Guest x0, x1 and x30 are saved; x0 = HvHelperInfo *, x30 = resume address.
    str x30, [x14, #CPU_HELPER_RET]
    mov x1, x0
    SAVE_X2_X29
    // The guest's SP into the HvCpu (C reads and changes it: exceptions, SPSel), the host's stack back.
    mov x2, sp
    str x2, [x14, #CPU_SP]
    ldr x2, [x14, #CPU_HOST_SP]
    mov sp, x2
    SAVE_FLAGS_FP
    sub x0, x14, #CPU_BASE_PAGES, lsl #12
Lcall_hv_helper:
    bl _hv_helper
    cbnz w0, Lrestore_host
    ldr x14, [sp, #160]
    LOAD_FLAGS_FP
    LOAD_X1_X30
    ldr x0, [x14, #CPU_SP]
    mov sp, x0
    // Back into the block, or (after an SVC or ERET) to the start of the next
    // one; fast_resume sets bit 0 only when another CPU published new JIT code.
    ldr x15, [x14, #CPU_HELPER_RET]
    ldr x25, [x14, #CPU_WIN_BASE]
    ldr x0, [x14]
    tbz x15, #0, 1f
    bic x15, x15, #1
    isb
1:  ret x15

// Shared tails of translated code, so each call site is a few words (the
// stub's data follows its blr; blocks reach these through HvCpu, not BL, since
// the JIT region may be further away than a BL goes).
//
// hv_helper_thunk: a helper call. The site did `str x30, [x14, #x30]`, `adr x12, info`
// and `blr`; x12 is its HvHelperInfo, x30 where the block resumes (`ldr x0, [x14]` there
// reloads guest x0). Everything that goes back to the block goes by RET, popping what
// the BLR pushed on the CPU's own stack of return addresses.
_hv_helper_thunk:
    // A memory access whose op word names refill flags (bits 18..8): try the
    // light TLB refill (hv_tlb_refill) with x25 = the address before the helper.
    ldr w15, [x12, #12]
    ubfx w15, w15, #8, #11
    cbz w15, 3f
    str x30, [x14, #CPU_REFILL_RET]
    stp x25, x12, [x14, #0x128]     // spill[2]=va, spill[3]=info: free in a slow path, its registers are back
    BEFORE_C_NO_X30
    mov x1, x25
    ldr w2, [x12, #12]
    tbz w2, #7, Lht_sptlb_done
    orr w15, w15, #(1 << 11)
Lht_sptlb_done:
    mov w2, w15
    bl _hv_tlb_refill
    cbnz x0, Lht_refill_fail
    AFTER_C_NO_X30
    ldr x30, [x14, #CPU_REFILL_RET]
    ldr x12, [x14, #0x130]
    // Filled: back to the start of the access, (op >> 19) words before where the helper would resume.
    ldr w15, [x12, #12]
    lsr w15, w15, #19
    sub x12, x30, x15, lsl #2
    ldr x30, [x14, #240]
    ret x12
Lht_refill_fail:
#if !(defined(__clang__) && defined(__aarch64__) && defined(__APPLE__))
    ldr x14, [sp, #160]
#endif
    ldr x1, [x14, #CPU_REFILL_RET]
    str x1, [x14, #CPU_HELPER_RET]
    cmp x0, #2
    b.eq Lht_fast_mem
    tbnz x0, #8, Lht_fast_dabt
Lht_dabt_fallback:
    SAVE_REST_AFTER_BEFORE_C
    sub x0, x14, #CPU_BASE_PAGES, lsl #12
    ldr x1, [x14, #0x130]
    b Lcall_hv_helper
Lht_fast_dabt:
    mov w3, w0
    sub x0, x14, #CPU_BASE_PAGES, lsl #12
    ldp x2, x1, [x14, #0x128]
    bl _hv_fast_dabt
#if !(defined(__clang__) && defined(__aarch64__) && defined(__APPLE__))
    ldr x14, [sp, #160]
#endif
    cbz x0, Lht_dabt_fallback
    AFTER_C
    tbz x12, #0, Lht_dabt_go
    bic x12, x12, #1
    isb
Lht_dabt_go:
    ret x12
Lht_op_mem:
    str x30, [x14, #CPU_HELPER_RET]
    str x12, [x14, #0x130]
    BEFORE_C_NO_X30
Lht_fast_mem:
    // Zero-NEON fast path for page-crossing, page-end, non-SMC code-page, and windowed cold_acc accesses.
    SAVE_GPRS_AFTER_BEFORE_C
    ldr x1, [x14, #0x130]
    ldr w2, [x1, #8]
    str w2, [x14, #CPU_INFO + 8]
    sub x0, x14, #CPU_BASE_PAGES, lsl #12
    bl _hv_fast_slow_mem
    ldr x14, [sp, #160]
    cbnz x0, Lht_fast_mem_fail
    LOAD_GPRS_AFTER_BEFORE_C
    AFTER_C
    ldr x12, [x14, #CPU_HELPER_RET]
    ret x12
Lht_fast_mem_fail:
    SAVE_FP_ONLY
    sub x0, x14, #CPU_BASE_PAGES, lsl #12
    ldr x1, [x14, #0x130]
    b Lcall_hv_helper
3:  // Zero-NEON fast path for MEM (1), MRS (2), MSR (3), SYS (4), SVC (5), and ERET (6) without touching NZCV.
    ldr w15, [x12, #12]
    and w15, w15, #0xff
    sub w15, w15, #1
    cbz w15, Lht_op_mem
    sub w15, w15, #1
    cbz w15, Lfast_el
    sub w15, w15, #1
    lsr w15, w15, #2
    cbz w15, Lfast_el
    stp x0, x1, [x14]
    mov x0, x12
    b _hv_helper_entry
Lfast_el:
    str x30, [x14, #CPU_HELPER_RET]
    str x12, [x14, #0x130]
    BEFORE_C_NO_X30
    mov x1, x12
    mov x2, x25
    bl _hv_fast_el_helper
    cbz x0, Lfast_el_fallback
    lsr x1, x0, #2
    cbz x1, Lfast_el_exit
    AFTER_C
    tbz x12, #0, 1f
    bic x12, x12, #1
    isb
1:  ret x12
Lfast_el_exit:
#if !(defined(__clang__) && defined(__aarch64__) && defined(__APPLE__))
    ldr x14, [sp, #160]
#endif
    SAVE_REST_AFTER_BEFORE_C
    b Lrestore_host
Lfast_el_fallback:
#if !(defined(__clang__) && defined(__aarch64__) && defined(__APPLE__))
    ldr x14, [sp, #160]
#endif
    SAVE_REST_AFTER_BEFORE_C
    sub x0, x14, #CPU_BASE_PAGES, lsl #12
    ldr x1, [x14, #0x130]
    b Lcall_hv_helper

// hv_chain_thunk: a chainable exit's slow side. The site did `str x30, [x14, #x30]`
// and `blr`; x30 points at {slot address, target VA}. Follows the slot when
// chained beyond the stub's B (out of range), else leaves for the dispatcher,
// naming the slot (last_stub) unless an exit was asked for.
_hv_chain_thunk:
    mov x25, x30
    ldr x30, [x14, #240]
    ldr w15, [x14, #CPU_EXIT_REQ]
    cbnz w15, 1f
    ldr x12, [x25]
    ldr x15, [x12]
    cbz x15, 2f
    ret x15
2:  str x12, [x14, #CPU_LAST_STUB]
1:  stp x0, x1, [x14]
    ldr x0, [x25, #8]
    str x0, [x14, #CPU_PC]
    ldr x1, [x14, #CPU_EXIT]
    br x1

// hv_ijc_thunk: an indirect-branch cache miss, before the dispatcher. x25 = the
// target VA, x30 = the site's flags word (guest x30 already saved). Jumps to
// the target block if hv_ijc_resolve found it; else returns after the word,
// with x25 still the VA. Saves only what C may clobber, as the refill does.
_hv_ijc_thunk:
    str x30, [x14, #CPU_REFILL_RET]
    str x25, [x14, #0x130]  // spill[3]: free at a block's end, where these lookups are
    BEFORE_C_NO_X30
    mov x1, x25
    ldr w2, [x30]
    bl _hv_ijc_resolve_asm
    AFTER_C
    ldr x25, [x14, #0x130]
    cbz x12, 1f
    tbz x12, #0, 2f
    bic x12, x12, #1
    isb                           // a block found in the hash may be one another CPU just wrote
2:  b Lbr_x12_aot_safe
1:  ldr x15, [x14, #CPU_REFILL_RET]
    add x15, x15, #4
    ret x15

// hv_xjump_thunk: a direct branch to another page that is not chained, looked
// up in the indirect-branch cache here instead of in the block (one copy of the
// lookup for all of them). x25 = the site's data: .word flags (bit 31: check
// exit_req first), .word 0, .quad the target VA. x30 is still the guest's. A
// cache miss tries hv_ijc_resolve, then leaves for the dispatcher.
_hv_xjump_thunk:
    ldr w15, [x25]
    tbz w15, #31, 2f
    ldr w12, [x14, #CPU_EXIT_REQ]
    cbnz w12, 3f
2:  str x25, [x14, #CPU_REFILL_RET]
    ldr x25, [x25, #8]            // hoist target VA load in parallel with salt/tab lookups
    and x12, x15, #1
    add x12, x14, x12, lsl #3
    ldr x12, [x12, #CPU_IJC_SALT]
    and x15, x15, #15
    add x15, x14, x15, lsl #3
    ldr x15, [x15, #CPU_IJC_TAB]  // this flags value's table
    eor x25, x25, x12             // the tag
    eor x12, x25, x25, lsr #16
    eor x12, x12, x25, lsr #46
    ubfx x12, x12, #2, #(IJC_BITS - 1)
    add x12, x15, x12, lsl #5     // the set: two entries
    ldr x15, [x12]
    eor x15, x15, x25
    cbnz x15, 6f
    ldr x12, [x12, #8]
    b Lbr_x12_aot_safe
6:  ldp x15, x12, [x12, #16]
    eor x15, x15, x25
    cbnz x15, 7f
    b Lbr_x12_aot_safe
7:  // EL0 shared-region IJC fallback before calling C (only when target VA is in [6 GB, 14 GB))
    ldr x25, [x14, #CPU_REFILL_RET]
    ldr w15, [x25]
    tbnz w15, #0, 1f
    ldr x25, [x25, #8]
    lsr x12, x25, #31
    sub x12, x12, #3
    lsr x12, x12, #2
    cbnz x12, 1f
    ldr x12, [x14, #CPU_IJC_SHARED_SALT]
    cbz x12, 1f
    and x15, x15, #15
    add x15, x14, x15, lsl #3
    ldr x15, [x15, #CPU_IJC_TAB]
    eor x25, x25, x12
    eor x12, x25, x25, lsr #16
    eor x12, x12, x25, lsr #46
    ubfx x12, x12, #2, #(IJC_BITS - 1)
    add x12, x15, x12, lsl #5
    ldr x15, [x12]
    eor x15, x15, x25
    cbnz x15, 8f
    ldr x12, [x12, #8]
    b Lbr_x12_aot_safe
8:  ldp x15, x12, [x12, #16]
    eor x15, x15, x25
    cbnz x15, 1f
    b Lbr_x12_aot_safe
1:  // a miss: as hv_ijc_thunk, then leave if the block is not made yet
    ldr x25, [x14, #CPU_REFILL_RET]
    BEFORE_C
    ldr x1, [x25, #8]
    ldr w2, [x25]
    and w2, w2, #0x7fffffff
    bl _hv_ijc_resolve_asm
    AFTER_C
    ldr x25, [x14, #CPU_REFILL_RET]
    cbz x12, 3f
    tbz x12, #0, 4f
    bic x12, x12, #1
    isb                           // as in hv_ijc_thunk
4:  b Lbr_x12_aot_safe
3:  stp x0, x1, [x14]             // leave with pc = the target (and the guest's x30: hv_exit saves it)
    ldr x0, [x25, #8]
    str x0, [x14, #CPU_PC]
    str xzr, [x14, #CPU_MISS_SITE]
    ldr x1, [x14, #CPU_EXIT]
    br x1

// ---- what blocks reach through an island (see put_island in core/translate.c) ----

// hv_slow_thunk: a load or store whose TLB check failed. x12 = the address, x15 = what the site says
// (slow_stub): .word insn, .word op, .quad pc >> 2 | distance << 46.
_hv_slow_thunk:
    ldr w25, [x15, #4]
    stp x0, x1, [x14]
    tbz w25, #19, 3f
    // The fast check refuses a page's last 15/16 bytes. Exactly: is the last byte in the page too?
    ubfx x0, x12, #14, #HV_TLB_BITS
    sub x0, x14, x0, lsl #4
    ubfx w1, w25, #9, #2
    sub x0, x0, x1, lsl #(HV_TLB_BITS + 4)
    ldur x1, [x0, #-16]           // tag
    tbz w25, #8, 1f
    tbz x1, #0, 2f                // write: RO / code-protected / empty fails recheck
1:  orr x1, x1, #1                // normalize RO tag (page_va - 16) -> page_va - 15 (no-op for RW)
    sub x1, x12, x1
    ubfx x25, x25, #11, #6
    add x1, x1, x25
    sub x1, x1, #15
    lsr x1, x1, #14
    cbnz x1, 2f
    ldur x25, [x0, #-8]           // it is: put addend in x25 and go on after the check
    ldr w0, [x15, #12]
    lsr w0, w0, #14
    sub x0, x15, x0, lsl #2
    ldr w1, [x15, #4]
    ubfx x1, x1, #20, #5
    sub x15, x0, x1, lsl #2
    ldp x0, x1, [x14]
    br x15
2:  ldr w25, [x15, #4]
3:  // Not there. What the helper needs, where it can keep it while the block's own place may go.
    ldr w0, [x15]
    str w0, [x14, #CPU_INFO + 8]
    str w25, [x14, #CPU_INFO + 12]
    ldur x0, [x15, #8]
    sbfiz x1, x0, #2, #46
    str x1, [x14, #CPU_INFO]
    lsr x0, x0, #46
    sub x0, x15, x0, lsl #2
    str x0, [x14, #CPU_JOIN]
    ldp x0, x1, [x14]
    tbz w25, #17, 4f
    str x12, [x14, #0x118]        // spill[0]: free in slow_stub; keep addr live for cold_full retry
    BEFORE_C
    mov x1, x12
    ubfx w2, w25, #8, #11
    tbz w25, #7, Lslow_refill_call
    orr w2, w2, #(1 << 11)
Lslow_refill_call:
    bl _hv_tlb_refill
    cbz x0, Lslow_refill_ok
    cmp x0, #2
    b.eq Lslow_fast_mem
    b Lslow_refill_fail
Lslow_refill_ok:
    AFTER_C
    ldr x12, [x14, #0x118]
    ldr w25, [x14, #CPU_INFO + 12] // filled: the access again, from the start of its translation
    ldr x15, [x14, #CPU_JOIN]
    lsr w25, w25, #25
    sub x15, x15, x25, lsl #2
    br x15
Lslow_fast_mem:
    // Page-crossing, page-end, or non-SMC code-page GPR access: save remaining GPRs only (zero NEON save/restore).
    SAVE_GPRS_AFTER_BEFORE_C
    sub x0, x14, #CPU_BASE_PAGES, lsl #12
    bl _hv_fast_slow_mem
    ldr x14, [sp, #160]
    cbnz x0, Lslow_fast_mem_fail
    LOAD_GPRS_AFTER_BEFORE_C
    AFTER_C
    ldr x15, [x14, #CPU_JOIN]
    br x15
Lslow_fast_mem_fail:
    SAVE_FP_ONLY
    sub x0, x14, #CPU_BASE_PAGES, lsl #12
    add x1, x14, #CPU_INFO
    bl Lslow_call_helper
    b Lslow_after_helper
Lslow_refill_fail:
#if !(defined(__clang__) && defined(__aarch64__) && defined(__APPLE__))
    ldr x14, [sp, #160]
#endif
    tbnz x0, #8, Lslow_fast_dabt
Lslow_dabt_fallback:
    // Refill failed: BEFORE_C already saved x0..x8, x16, x17, x30, NZCV, SP and switched to host SP.
    SAVE_REST_AFTER_BEFORE_C
    sub x0, x14, #CPU_BASE_PAGES, lsl #12
    add x1, x14, #CPU_INFO
    bl Lslow_call_helper
    b Lslow_after_helper
Lslow_fast_dabt:
    mov w3, w0
    sub x0, x14, #CPU_BASE_PAGES, lsl #12
    add x1, x14, #CPU_INFO
    ldr x2, [x14, #0x118]
    bl _hv_fast_dabt
#if !(defined(__clang__) && defined(__aarch64__) && defined(__APPLE__))
    ldr x14, [sp, #160]
#endif
    cbz x0, Lslow_dabt_fallback
    AFTER_C
    tbz x12, #0, Lslow_dabt_go
    bic x12, x12, #1
    isb
Lslow_dabt_go:
    br x12
Lslow_call_helper:
    str x30, [x14, #CPU_HELPER_RET]
    b Lcall_hv_helper
4:  str x30, [x14, #240]
    stp x0, x1, [x14]
    add x0, x14, #CPU_INFO        // x0, x1 and x30 are in the HvCpu
    bl _hv_helper_entry
Lslow_after_helper:
    ldr x0, [x14]
    ldr x15, [x14, #CPU_JOIN]
    br x15

// hv_exit_thunk: leave for the dispatcher with pc = x15.
_hv_exit_thunk:
    stp x0, x1, [x14]
    str x15, [x14, #CPU_PC]
    ldr x1, [x14, #CPU_EXIT]
    br x1

// hv_chain_slot_thunk: exit x25 is not chained, or to a block out of a B's reach (as hv_chain_thunk).
_hv_chain_slot_thunk:
    ldr w15, [x14, #CPU_EXIT_REQ]
    ldr x12, [x14, #CPU_SLOTS]
    add x12, x12, x25, lsl #3
    cbnz w15, 1f
    ldr x15, [x12]
    cbz x15, 2f
    br x15
2:  str x12, [x14, #CPU_LAST_STUB]
1:  ldr x15, [x14, #CPU_SLOT_INFO]
    add x15, x15, x25, lsl #4
    ldr x15, [x15, #8]
    b _hv_exit_thunk

// hv_xjump_slot_thunk: exit x25 missed its iTLB exec_tag check. Refill iTLB (and jump
// straight to the chained block if the page mapping still matches) so subsequent calls
// take the direct B instead of looping through the IJC forever.
_hv_xjump_slot_thunk:
    str x25, [x14, #0x130]        // spill[3]: free at a block's end
    BEFORE_C
    mov w1, w25
    bl _hv_xjump_refill
    AFTER_C
    cbz x12, 1f
    tbz x12, #0, 2f
    bic x12, x12, #1
    isb
2:  b Lbr_x12_aot_safe
1:  ldr x25, [x14, #0x130]
    ldr x15, [x14, #CPU_SLOT_INFO]
    add x15, x15, x25, lsl #4
    ldr x15, [x15, #8]
    str xzr, [x14, #CPU_MISS_SITE]
    b _hv_exit_thunk

// hv_ret_miss_thunk: to the guest VA in x15 through the branch cache of a block with flags x25.
// Probes EL0 shared-region IJC first when active (95%+ of user targets), then per-ASID IJC.
_hv_ret_miss_thunk:
    ldr w12, [x14, #CPU_EXIT_REQ]
    cbnz w12, _hv_exit_thunk
    str x25, [x14, #0x128]        // spill[2]: flags
    str x15, [x14, #0x130]        // spill[3]: target VA
    tbnz x25, #0, Lret_priv
    lsr x12, x15, #31             // shared IJC covers [6 GB, 14 GB) only; skip 4 MiB probe for JSC JIT (>= 64 GB)
    sub x12, x12, #3
    lsr x12, x12, #2
    cbnz x12, Lret_priv
    ldr x12, [x14, #CPU_IJC_SHARED_SALT]
    cbz x12, Lret_priv
    eor x15, x15, x12             // tag = VA ^ ijc_shared_salt
    add x25, x14, x25, lsl #3
    ldr x25, [x25, #CPU_IJC_TAB]
    eor x12, x15, x15, lsr #16
    eor x12, x12, x15, lsr #46
    ubfx x12, x12, #2, #(IJC_BITS - 1)
    add x12, x25, x12, lsl #5
    ldr x25, [x12]
    eor x25, x25, x15
    cbnz x25, Lret_sw1
    ldr x12, [x12, #8]
    b Lbr_x12_aot_safe
Lret_sw1:
    ldp x25, x12, [x12, #16]
    eor x25, x25, x15
    cbnz x25, Lret_priv_reload
    b Lbr_x12_aot_safe
Lret_priv_reload:
    ldr x25, [x14, #0x128]
    ldr x15, [x14, #0x130]
Lret_priv:
    and x12, x25, #1
    add x12, x14, x12, lsl #3
    ldr x12, [x12, #CPU_IJC_SALT]
    eor x15, x15, x12             // the tag
    add x25, x14, x25, lsl #3
    ldr x25, [x25, #CPU_IJC_TAB]
    eor x12, x15, x15, lsr #16
    eor x12, x12, x15, lsr #46
    ubfx x12, x12, #2, #(IJC_BITS - 1)
    add x12, x25, x12, lsl #5     // the set: two entries
    ldr x25, [x12]
    eor x25, x25, x15
    cbnz x25, Lret_pw1
    ldr x12, [x12, #8]
    b Lbr_x12_aot_safe
Lret_pw1:
    ldp x25, x12, [x12, #16]
    eor x25, x25, x15
    cbnz x25, Lret_miss
    b Lbr_x12_aot_safe
Lret_miss:
    ldr x25, [x14, #0x128]        // flags (spill[3] already holds target VA)
    b Lijc_call_c

// hv_ijc_miss_thunk: tag x15 is not in the branch cache of a block with flags x25.
// Bit 4 of x25 (16) means the caller probed CPU_IJC_SHARED_SALT first (dyld shared-cache EL0 block).
_hv_ijc_miss_thunk:
    tbnz x25, #4, Lijc_from_shared
    and x12, x25, #1
    add x12, x14, x12, lsl #3
    ldr x12, [x12, #CPU_IJC_SALT]
    eor x15, x15, x12             // the VA
    str x15, [x14, #0x130]        // spill[3] = target VA
    tbnz x25, #0, Lijc_call_c
    lsr x12, x15, #31             // skip shared IJC probe when target VA is outside [6 GB, 14 GB)
    sub x12, x12, #3
    lsr x12, x12, #2
    cbnz x12, Lijc_call_c
    ldr x12, [x14, #CPU_IJC_SHARED_SALT]
    cbz x12, Lijc_call_c
    str x25, [x14, #0x128]        // spill[2] = flags
    eor x15, x15, x12             // tag = VA ^ ijc_shared_salt
    add x25, x14, x25, lsl #3
    ldr x25, [x25, #CPU_IJC_TAB]
    b Lijc_probe_alt
Lijc_from_shared:
    bic x25, x25, #16             // clear shared-first marker -> real EL0 flags (bit 0 == 0)
    ldr x12, [x14, #CPU_IJC_SHARED_SALT]
    eor x15, x15, x12             // recover exact VA (works even when ijc_shared_salt == 0)
    str x15, [x14, #0x130]        // spill[3] = target VA
    str x25, [x14, #0x128]        // spill[2] = flags
    ldr x12, [x14, #CPU_IJC_SALT] // EL0 private ASID salt
    eor x15, x15, x12             // tag = VA ^ ijc_salt[0]
    add x25, x14, x25, lsl #3
    ldr x25, [x25, #CPU_IJC_TAB]
Lijc_probe_alt:
    eor x12, x15, x15, lsr #16
    eor x12, x12, x15, lsr #46
    ubfx x12, x12, #2, #(IJC_BITS - 1)
    add x12, x25, x12, lsl #5
    ldr x25, [x12]
    eor x25, x25, x15
    cbnz x25, Lijc_sw1
    ldr x12, [x12, #8]
    b Lbr_x12_aot_safe
Lijc_sw1:
    ldp x25, x12, [x12, #16]
    eor x25, x25, x15
    cbnz x25, Lijc_smiss
    b Lbr_x12_aot_safe
Lijc_smiss:
    ldr x25, [x14, #0x128]
Lijc_call_c:
    BEFORE_C
    ldr x1, [x14, #0x130]
    mov w2, w25
    bl _hv_ijc_resolve_asm
    AFTER_C
    cbz x12, 1f
    tbz x12, #0, 2f
    bic x12, x12, #1
    isb                           // a block found in the hash may be one another CPU just wrote
2:  b Lbr_x12_aot_safe
1:  ldr x15, [x14, #0x130]
    str xzr, [x14, #CPU_MISS_SITE]
    b _hv_exit_thunk

// hv_pic_miss_thunk: flagless compact PIC miss -> 2-way IJC lookup (EL0 shared salt first) -> PIC refill.
// Entry: x12 = target guest VA, x25 = pic_off (16-byte aligned) | flags (bits 3:0), spill[0] = pic_tag.
_hv_pic_miss_thunk:
    and x15, x25, #15             // flags (0..15), flagless
    bic x25, x25, #15             // pic_off (0x1000..0x4ff0), flagless
    str x25, [x14, #0x120]        // spill[1] = pic_off
    str x15, [x14, #0x128]        // spill[2] = flags
    str x12, [x14, #0x130]        // spill[3] = target VA
    tbnz x15, #0, Lpic_priv
    lsr x25, x12, #31             // shared IJC covers [6 GB, 14 GB) only; skip 4 MiB probe for JSC JIT (>= 64 GB)
    sub x25, x25, #3
    lsr x25, x25, #2
    cbnz x25, Lpic_priv
    ldr x25, [x14, #CPU_IJC_SHARED_SALT]
    cbz x25, Lpic_priv
    eor x15, x12, x25             // x15 = VA ^ ijc_shared_salt
    ldr x25, [x14, #0x128]        // flags
    add x25, x14, x25, lsl #3
    ldr x25, [x25, #CPU_IJC_TAB]
    eor x12, x15, x15, lsr #16
    eor x12, x12, x15, lsr #46
    ubfx x12, x12, #2, #(IJC_BITS - 1)
    add x12, x25, x12, lsl #5     // &set[0]
    ldr x25, [x12]
    eor x25, x25, x15
    cbnz x25, Lpic_sw1
    ldr x12, [x12, #8]
    b Lpic_hit
Lpic_sw1:
    ldp x25, x12, [x12, #16]
    eor x25, x25, x15
    cbz x25, Lpic_hit
    ldr x12, [x14, #0x130]        // restore target VA
    ldr x15, [x14, #0x128]        // restore flags
Lpic_priv:
    and x25, x15, #1              // bank (0 user, 1 kernel)
    add x25, x14, x25, lsl #3
    ldr x25, [x25, #CPU_IJC_SALT]
    eor x15, x12, x25             // x15 = ijc_tag = VA ^ ijc_salt[bank]
    ldr x25, [x14, #0x128]        // flags
    add x25, x14, x25, lsl #3
    ldr x25, [x25, #CPU_IJC_TAB]
    eor x12, x15, x15, lsr #16
    eor x12, x12, x15, lsr #46
    ubfx x12, x12, #2, #(IJC_BITS - 1)
    add x12, x25, x12, lsl #5     // &set[0], kept intact across Way-0 miss
    ldr x25, [x12]
    eor x25, x25, x15
    cbnz x25, Lpic_pw1
    ldr x12, [x12, #8]
    b Lpic_hit
Lpic_pw1:
    ldp x25, x12, [x12, #16]
    eor x25, x25, x15
    cbnz x25, Lpic_miss
Lpic_hit:
    str x12, [x14, #0x130]        // spill[3] = new target
    ldr x15, [x14, #0x128]        // flags (bit 0 == 0 -> EL0 4-way 64B set, bit 0 == 1 -> EL1 2-way 32B set)
    ldr x25, [x14, #0x120]        // spill[1] = pic_off
    add x25, x14, x25             // &pic_tab[set][0]
    tbnz x15, #0, Lpic_fill2
    ldp x15, x12, [x25, #32]      // old Way 2 -> Way 3
    stp x15, x12, [x25, #48]
    ldp x15, x12, [x25, #16]      // old Way 1 -> Way 2
    stp x15, x12, [x25, #32]
Lpic_fill2:
    ldp x15, x12, [x25]           // old Way 0 -> Way 1
    stp x15, x12, [x25, #16]
    ldr x15, [x14, #0x118]        // spill[0] = new pic_tag (captured before IJC lookup)
    ldr x12, [x14, #0x130]        // restore new target
    stp x15, x12, [x25]           // install new Way 0
Lbr_x12_aot_safe:
    asr x15, x12, #44
    lsl x15, x15, #14
    str x15, [x14, #CPU_AOT_SLIDE]
    ubfx x12, x12, #0, #44
    ldr x25, [x14, #CPU_WIN_BASE]
    br x12
Lpic_miss:
    ldr x25, [x14, #0x128]        // flags (spill[3] already holds target VA)
    BEFORE_C
    ldr x1, [x14, #0x130]
    mov w2, w25
    bl _hv_ijc_resolve_asm
    AFTER_C
    cbz x12, 1f
    tbz x12, #0, Lpic_hit
    bic x12, x12, #1
    isb
    b Lpic_hit
1:  ldr x15, [x14, #0x130]
    str xzr, [x14, #CPU_MISS_SITE]
    b _hv_exit_thunk

// hv_refill_thunk: light TLB refill for a group check miss.
// x12 = guest address, x25 = pointer to {.word rflags; b retry_hot; b copy_at}.
_hv_refill_thunk:
    str x25, [x14, #CPU_REFILL_RET]
    ldr w25, [x25]
    BEFORE_C
    mov x1, x12
    mov w2, w25
    bl _hv_tlb_refill
    AFTER_C
    ldr x15, [x14, #CPU_REFILL_RET]
    cbz x12, 1f
    add x15, x15, #8
    br x15
1:  add x15, x15, #4
    br x15

// hv_fp_enter(cpu): the guest's FPCR and FPSR into the host registers.
_hv_fp_enter:
    add x0, x0, #CPU_BASE_PAGES, lsl #12
    ldr x1, [x0, #CPU_FPCR]
    msr fpcr, x1
    ldr x1, [x0, #CPU_FPSR]
    msr fpsr, x1
    ret

// hv_fp_leave(cpu): and back into the HvCpu.
_hv_fp_leave:
    add x0, x0, #CPU_BASE_PAGES, lsl #12
    mrs x1, fpcr
    str x1, [x0, #CPU_FPCR]
    mrs x1, fpsr
    str x1, [x0, #CPU_FPSR]
    ret

// hv_get_qreg(int reg, void *dst): read one live host q[reg] into *dst without touching other SIMD regs.
_hv_get_qreg:
    and w0, w0, #31
    adr x2, Lget_q_tbl
    add x2, x2, x0, lsl #3
    br x2
Lget_q_tbl:
    str q0, [x1]
    ret
    str q1, [x1]
    ret
    str q2, [x1]
    ret
    str q3, [x1]
    ret
    str q4, [x1]
    ret
    str q5, [x1]
    ret
    str q6, [x1]
    ret
    str q7, [x1]
    ret
    str q8, [x1]
    ret
    str q9, [x1]
    ret
    str q10, [x1]
    ret
    str q11, [x1]
    ret
    str q12, [x1]
    ret
    str q13, [x1]
    ret
    str q14, [x1]
    ret
    str q15, [x1]
    ret
    str q16, [x1]
    ret
    str q17, [x1]
    ret
    str q18, [x1]
    ret
    str q19, [x1]
    ret
    str q20, [x1]
    ret
    str q21, [x1]
    ret
    str q22, [x1]
    ret
    str q23, [x1]
    ret
    str q24, [x1]
    ret
    str q25, [x1]
    ret
    str q26, [x1]
    ret
    str q27, [x1]
    ret
    str q28, [x1]
    ret
    str q29, [x1]
    ret
    str q30, [x1]
    ret
    str q31, [x1]
    ret

// hv_set_qreg(int reg, const void *src): write one live host q[reg] from *src without touching other SIMD regs.
_hv_set_qreg:
    and w0, w0, #31
    adr x2, Lset_q_tbl
    add x2, x2, x0, lsl #3
    br x2
Lset_q_tbl:
    ldr q0, [x1]
    ret
    ldr q1, [x1]
    ret
    ldr q2, [x1]
    ret
    ldr q3, [x1]
    ret
    ldr q4, [x1]
    ret
    ldr q5, [x1]
    ret
    ldr q6, [x1]
    ret
    ldr q7, [x1]
    ret
    ldr q8, [x1]
    ret
    ldr q9, [x1]
    ret
    ldr q10, [x1]
    ret
    ldr q11, [x1]
    ret
    ldr q12, [x1]
    ret
    ldr q13, [x1]
    ret
    ldr q14, [x1]
    ret
    ldr q15, [x1]
    ret
    ldr q16, [x1]
    ret
    ldr q17, [x1]
    ret
    ldr q18, [x1]
    ret
    ldr q19, [x1]
    ret
    ldr q20, [x1]
    ret
    ldr q21, [x1]
    ret
    ldr q22, [x1]
    ret
    ldr q23, [x1]
    ret
    ldr q24, [x1]
    ret
    ldr q25, [x1]
    ret
    ldr q26, [x1]
    ret
    ldr q27, [x1]
    ret
    ldr q28, [x1]
    ret
    ldr q29, [x1]
    ret
    ldr q30, [x1]
    ret
    ldr q31, [x1]
    ret
