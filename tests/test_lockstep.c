#include <mach/mach_time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cpu.h"
#include "dispatch.h"
#include "exception.h"
#include "interp.h"
#include "machine.h"
#include "mmu.h"

/* ---- Embedded A64 test programs (compiled with Apple Clang arm64 assembler) ---- */

__asm__(
    ".arch armv8.5-a+fp16+crypto+sha3+dotprod+rcpc+fp16fml+pauth\n"
    ".text\n"
    ".p2align 14\n"
    ".globl _lockstep_code_begin\n"
    "_lockstep_code_begin:\n"

    /* 1. ALU: imm, shifted, extended, SP, carry, logical, mov wide */
    ".p2align 2\n"
    ".globl _prog_alu_start\n"
    ".globl _prog_alu_end\n"
    "_prog_alu_start:\n"
    "    add x1, x2, #0x123\n"
    "    add x3, x4, #0x456, lsl #12\n"
    "    sub w5, w6, #0x789\n"
    "    adds x7, x8, #0xfff\n"
    "    subs w9, w10, #0x100\n"
    "    add sp, sp, #64\n"
    "    sub sp, sp, #64\n"
    "    add x11, sp, #16\n"
    "    add x12, sp, w1, uxtw #2\n"
    "    sub x13, sp, x2, sxtx #3\n"
    "    adds x14, x15, w16, sxtw #1\n"
    "    subs w17, w18, w19, uxtb #4\n"
    "    add x20, x21, x22, lsl #7\n"
    "    sub x23, x24, x25, lsr #13\n"
    "    adds w26, w27, w28, asr #5\n"
    "    adc x1, x2, x3\n"
    "    adcs x4, x5, x6\n"
    "    sbc w7, w8, w9\n"
    "    sbcs x10, x11, x12\n"
    "    and x13, x14, #0xff00ff00ff00ff00\n"
    "    orr w15, w16, #0x0f0f0f0f\n"
    "    eor x17, x18, #0xaaaaaaaaaaaaaaaa\n"
    "    ands x19, x20, #0x00ff00ff00ff00ff\n"
    "    and sp, x21, #0xfffffffffffffff0\n"
    "    mov sp, x11\n"
    "    sub sp, sp, #16\n"
    "    and x22, x23, x24, ror #9\n"
    "    bic w25, w26, w27, lsl #3\n"
    "    orr x28, x29, x30, lsr #11\n"
    "    orn w1, w2, w3, asr #4\n"
    "    eor x4, x5, x6, ror #27\n"
    "    eon w7, w8, w9, ror #15\n"
    "    ands x10, x11, x12, lsl #1\n"
    "    bics w13, w14, w15, lsr #2\n"
    "    movz x16, #0xbeef, lsl #16\n"
    "    movk x16, #0xdead, lsl #48\n"
    "    movn w17, #0x1234, lsl #16\n"
    "    movn x18, #0x5678, lsl #32\n"
    "    movk w18, #0x9abc\n"
    "_prog_alu_end:\n"
    "    nop\n"

    /* 2. Flags, NZCV edge cases, CSEL/CCMP/FlagM */
    ".p2align 2\n"
    ".globl _prog_flags_start\n"
    ".globl _prog_flags_end\n"
    "_prog_flags_start:\n"
    "    mov x1, #0x8000000000000000\n"
    "    subs x2, x1, #1\n"          /* V=1, C=1, N=0, Z=0 */
    "    mrs x20, nzcv\n"
    "    subs x3, x1, #0\n"          /* V=0, C=1, N=1, Z=0 */
    "    mrs x21, nzcv\n"
    "    mov x4, #0x7fffffffffffffff\n"
    "    adds x5, x4, #1\n"          /* V=1, C=0, N=1, Z=0 */
    "    mrs x22, nzcv\n"
    "    mov x6, #-1\n"
    "    adds x7, x6, #1\n"          /* V=0, C=1, N=0, Z=1 */
    "    mrs x23, nzcv\n"
    "    mov w8, #0x80000000\n"
    "    subs w9, w8, #1\n"          /* 32-bit V=1 */
    "    mrs x24, nzcv\n"
    "    csel x10, x1, x4, vs\n"
    "    csinc x11, x2, x3, vc\n"
    "    csinv x12, x5, x6, eq\n"
    "    csneg x13, x7, x8, ne\n"
    "    cset w14, gt\n"
    "    csetm x15, le\n"
    "    ccmp x10, x11, #5, vs\n"
    "    mrs x25, nzcv\n"
    "    ccmn w12, #17, #0xa, eq\n"
    "    mrs x26, nzcv\n"
    "    ccmp x13, #31, #0xf, al\n"
    "    cfinv\n"
    "    mrs x27, nzcv\n"
    "    rmif x10, #13, #0xd\n"
    "    mrs x28, nzcv\n"
    "    mov w16, #0x180\n"
    "    setf8 w16\n"
    "    mrs x29, nzcv\n"
    "    mov w17, #0x10000\n"
    "    setf16 w17\n"
    "    mrs x30, nzcv\n"
    "_prog_flags_end:\n"
    "    nop\n"

    /* 3. Shifts, bitfields, bit manipulation, CRC32 */
    ".p2align 2\n"
    ".globl _prog_bits_start\n"
    ".globl _prog_bits_end\n"
    "_prog_bits_start:\n"
    "    ubfx x1, x2, #5, #17\n"
    "    sbfiz x3, x4, #12, #9\n"
    "    bfi x5, x6, #20, #11\n"
    "    bfxil w7, w8, #3, #13\n"
    "    sbfm x9, x10, #63, #63\n"
    "    ubfm w11, w12, #0, #31\n"
    "    extr x13, x14, x15, #23\n"
    "    extr w16, w17, w18, #7\n"
    "    extr x19, x20, x21, #0\n"
    "    lslv x1, x2, x3\n"
    "    lsrv w4, w5, w6\n"
    "    asrv x7, x8, x9\n"
    "    rorv w10, w11, w12\n"
    "    rorv x13, x14, x15\n"
    "    rbit x16, x17\n"
    "    rbit w18, w19\n"
    "    rev x20, x21\n"
    "    rev w22, w23\n"
    "    rev16 x24, x25\n"
    "    rev16 w26, w27\n"
    "    rev32 x28, x29\n"
    "    clz x1, xzr\n"
    "    clz w2, wzr\n"
    "    clz x3, x16\n"
    "    cls x4, xzr\n"
    "    mov x5, #-1\n"
    "    cls x6, x5\n"
    "    cls w7, w18\n"
    "    crc32b w8, w9, w10\n"
    "    crc32h w8, w8, w11\n"
    "    crc32w w8, w8, w12\n"
    "    crc32x w8, w8, x13\n"
    "    crc32cb w14, w15, w16\n"
    "    crc32ch w14, w14, w17\n"
    "    crc32cw w14, w14, w18\n"
    "    crc32cx w14, w14, x19\n"
    "_prog_bits_end:\n"
    "    nop\n"

    /* 4. Multiply / Divide (including div-by-zero & INT_MIN / -1) */
    ".p2align 2\n"
    ".globl _prog_muldiv_start\n"
    ".globl _prog_muldiv_end\n"
    "_prog_muldiv_start:\n"
    "    mul x1, x2, x3\n"
    "    madd x4, x5, x6, x7\n"
    "    msub x8, x9, x10, x11\n"
    "    madd w12, w13, w14, w15\n"
    "    msub w16, w17, w18, w19\n"
    "    smaddl x20, w1, w2, x3\n"
    "    smsubl x21, w4, w5, x6\n"
    "    umaddl x22, w7, w8, x9\n"
    "    umsubl x23, w10, w11, x12\n"
    "    smulh x24, x13, x14\n"
    "    umulh x25, x15, x16\n"
    "    udiv x1, x2, x3\n"
    "    sdiv x4, x5, x6\n"
    "    udiv w7, w8, w9\n"
    "    sdiv w10, w11, w12\n"
    "    udiv x13, x14, xzr\n"
    "    sdiv x15, x16, xzr\n"
    "    mov x17, #0x8000000000000000\n"
    "    mov x18, #-1\n"
    "    sdiv x19, x17, x18\n"
    "    mov w26, #0x80000000\n"
    "    mov w27, #-1\n"
    "    sdiv w28, w26, w27\n"
    "_prog_muldiv_end:\n"
    "    nop\n"

    /* 5. Branches, calls, returns, ADR/ADRP, all conds, cross-page */
    ".p2align 2\n"
    ".globl _prog_branches_start\n"
    ".globl _prog_branches_end\n"
    "_prog_branches_start:\n"
    "    mov x1, #0\n"
    "    adr x2, _prog_branches_start\n"
    "    adrp x3, _prog_branches_start@PAGE\n"
    "    mov x4, #5\n"
    "    cmp x4, #5\n"
    "    b.eq 1f\n"
    "    orr x1, x1, #1\n"
    "1:  b.ne 2f\n"
    "    orr x1, x1, #2\n"
    "2:  cbz x4, 3f\n"
    "    orr x1, x1, #4\n"
    "3:  cbnz xzr, 4f\n"
    "    orr x1, x1, #8\n"
    "4:  tbz x4, #0, 5f\n"
    "    orr x1, x1, #16\n"
    "5:  tbnz x4, #2, 6f\n"
    "    orr x1, x1, #32\n"
    "6:  bl 10f\n"
    "    adr x5, 11f\n"
    "    blr x5\n"
    "    adr x6, 12f\n"
    "    br x6\n"
    "    orr x1, x1, #0x8000\n"
    "10: add x1, x1, #100\n"
    "    ret\n"
    "11: add x1, x1, #200\n"
    "    ret x30\n"
    "12: mov x7, #10\n"
    "13: add x1, x1, x7\n"
    "    subs x7, x7, #1\n"
    "    b.gt 13b\n"
    "_prog_branches_end:\n"
    "    nop\n"

    /* 6. Loads/stores: single, pairs, pre/post, sign-ext, reg-off, page-end/cross, literal, DC ZVA */
    /* x0 = 64 KB data buffer (16 KB aligned) */
    ".p2align 2\n"
    ".globl _prog_mem_start\n"
    ".globl _prog_mem_end\n"
    "_prog_mem_start:\n"
    "    str x1, [x0]\n"
    "    str w2, [x0, #8]\n"
    "    strh w3, [x0, #12]\n"
    "    strb w4, [x0, #14]\n"
    "    ldr x5, [x0]\n"
    "    ldr w6, [x0, #8]\n"
    "    ldrh w7, [x0, #12]\n"
    "    ldrb w8, [x0, #14]\n"
    "    ldrsb x9, [x0, #14]\n"
    "    ldrsb w10, [x0, #14]\n"
    "    ldrsh x11, [x0, #12]\n"
    "    ldrsh w12, [x0, #12]\n"
    "    ldrsw x13, [x0, #8]\n"
    "    stur x14, [x0, #19]\n"
    "    ldur x15, [x0, #19]\n"
    "    add x16, x0, #256\n"
    "    str x17, [x16, #-16]!\n"
    "    ldr x18, [x16], #32\n"
    "    /* Base overwritten by a load (no writeback) */\n"
    "    str x5, [x16]\n"
    "    mov x19, x16\n"
    "    ldr x19, [x19]\n"
    "    /* Register offset */\n"
    "    mov w20, #7\n"
    "    str x21, [x0, w20, uxtw #3]\n"
    "    ldr x22, [x0, w20, uxtw #3]\n"
    "    mov x23, #-2\n"
    "    add x24, x0, #128\n"
    "    ldr w25, [x24, w23, sxtw #2]\n"
    "    ldr x26, [x24, x23, sxtx #3]\n"
    "    /* Pairs: STP/LDP/STNP/LDNP/LDPSW, pre/post/offset */\n"
    "    stp x1, x2, [x0, #192]\n"
    "    ldp x27, x28, [x0, #192]\n"
    "    stp w3, w4, [x0, #208]\n"
    "    ldpsw x29, x30, [x0, #208]\n"
    "    stnp x5, x6, [x0, #224]\n"
    "    ldnp x7, x8, [x0, #224]\n"
    "    stp x9, x10, [sp, #-32]!\n"
    "    ldp x11, x12, [sp], #32\n"
    "    /* 16 KB page-end and page-crossing accesses */\n"
    "    add x24, x0, #3, lsl #12\n"
    "    add x24, x24, #4032\n"
    "    str x1, [x24, #56]\n"
    "    ldr x2, [x24, #56]\n"
    "    stur x3, [x24, #60]\n"
    "    ldur x4, [x24, #60]\n"
    "    stp x5, x6, [x24, #56]\n"
    "    ldp x7, x8, [x24, #56]\n"
    "    /* Literal loads & prefetches */\n"
    "    ldr x9, 1f\n"
    "    ldrsw x10, 2f\n"
    "    ldr q0, 3f\n"
    "    prfm pldl1keep, [x0]\n"
    "    prfum pldl1keep, [x0, #8]\n"
    "    prfm pldl1keep, 1f\n"
    "    /* DC ZVA */\n"
    "    add x24, x0, #1050\n"
    "    dc zva, x24\n"
    "    b 4f\n"
    "    .p2align 4\n"
    "3:  .quad 0x0123456789abcdef, 0xfedcba9876543210\n"
    "1:  .quad 0x1122334455667788\n"
    "2:  .word 0x80000005, 0\n"
    "4:\n"
    "_prog_mem_end:\n"
    "    nop\n"

    /* 7. SIMD memory & vector structure loads/stores */
    ".p2align 2\n"
    ".globl _prog_simd_mem_start\n"
    ".globl _prog_simd_mem_end\n"
    "_prog_simd_mem_start:\n"
    "    str q1, [x0]\n"
    "    ldr q2, [x0]\n"
    "    str d3, [x0, #16]\n"
    "    ldr s4, [x0, #16]\n"
    "    ldr h5, [x0, #18]\n"
    "    ldr b6, [x0, #19]\n"
    "    stp q7, q8, [x0, #32]\n"
    "    ldp q9, q10, [x0, #32]\n"
    "    stp d11, d12, [sp, #-16]!\n"
    "    ldp s13, s14, [sp], #16\n"
    "    mov x1, x0\n"
    "    st1 {v15.16b}, [x1], #16\n"
    "    st2 {v16.4s, v17.4s}, [x1], #32\n"
    "    st3 {v18.8b, v19.8b, v20.8b}, [x1]\n"
    "    add x1, x1, #24\n"
    "    st4 {v21.4h, v22.4h, v23.4h, v24.4h}, [x1], #32\n"
    "    ld1 {v25.16b, v26.16b}, [x0]\n"
    "    ld2 {v27.4s, v28.4s}, [x0]\n"
    "    ld3 {v29.8h, v30.8h, v31.8h}, [x0]\n"
    "    ld1 {v0.s}[3], [x0]\n"
    "    st1 {v1.d}[1], [x1], #8\n"
    "    ld1r {v2.4s}, [x0]\n"
    "    ld2r {v3.8b, v4.8b}, [x0], #2\n"
    "    ld4r {v5.2d, v6.2d, v7.2d, v8.2d}, [x0]\n"
    "_prog_simd_mem_end:\n"
    "    nop\n"

    /* 8. Atomics, exclusives, ordered memory */
    ".p2align 2\n"
    ".globl _prog_atomics_start\n"
    ".globl _prog_atomics_end\n"
    "_prog_atomics_start:\n"
    "    add x1, x0, #128\n"
    "    str x2, [x1]\n"
    "1:  ldxr x3, [x1]\n"
    "    add x3, x3, #11\n"
    "    stxr w4, x3, [x1]\n"
    "    cbnz w4, 1b\n"
    "2:  ldaxr w5, [x1]\n"
    "    eor w5, w5, #0xff\n"
    "    stlxr w6, w5, [x1]\n"
    "    cbnz w6, 2b\n"
    "3:  ldxp x7, x8, [x0]\n"
    "    add x7, x7, #1\n"
    "    stxp w9, x7, x8, [x0]\n"
    "    cbnz w9, 3b\n"
    "    ldxrb w10, [x1]\n"
    "    clrex\n"
    "    stxrb w11, w10, [x1]\n"
    "    /* LSE atomics */\n"
    "    mov x12, #7\n"
    "    ldadd x12, x13, [x1]\n"
    "    ldaddal x12, x14, [x1]\n"
    "    ldclr x15, x16, [x1]\n"
    "    ldeor x17, x18, [x1]\n"
    "    ldset x19, x20, [x1]\n"
    "    ldsmax x21, x22, [x1]\n"
    "    ldsmin x23, x24, [x1]\n"
    "    ldumax x25, x26, [x1]\n"
    "    ldumin x27, x28, [x1]\n"
    "    swp x29, x30, [x1]\n"
    "    ldaddb w12, w2, [x1]\n"
    "    ldsminh w13, w3, [x1]\n"
    "    ldr x4, [x1]\n"
    "    mov x5, x4\n"
    "    cas x5, x6, [x1]\n"          /* match */
    "    mov x7, #1\n"
    "    casal x7, x8, [x1]\n"        /* mismatch */
    "    add x9, x0, #256\n"
    "    stp x10, x11, [x9]\n"
    "    mov x12, x10\n"
    "    mov x13, x11\n"
    "    casp x12, x13, x14, x15, [x9]\n"
    "    casp x10, x11, x16, x17, [x9]\n"
    "    ldar x18, [x1]\n"
    "    stlr x19, [x9]\n"
    "    ldapr x20, [x1]\n"
    "    stlur x21, [x9, #8]\n"
    "    ldapur w22, [x9, #8]\n"
    "    ldapursb x23, [x9, #9]\n"
    "    dmb ish\n"
    "    dsb sy\n"
    "    isb\n"
    "_prog_atomics_end:\n"
    "    nop\n"

    /* 9. Scalar FP + FPCR/FPSR + Rounding modes + Fixed-point + FJCVTZS */
    ".p2align 2\n"
    ".globl _prog_fp_scalar_start\n"
    ".globl _prog_fp_scalar_end\n"
    "_prog_fp_scalar_start:\n"
    "    fmov d0, #1.5\n"
    "    fmov d1, #-2.25\n"
    "    fmov s2, #3.5\n"
    "    fmov h3, #1.25\n"
    "    fadd d4, d0, d1\n"
    "    fsub d5, d0, d1\n"
    "    fmul d6, d4, d0\n"
    "    fdiv d7, d6, d1\n"
    "    fsqrt d8, d0\n"
    "    fabs d9, d1\n"
    "    fneg d10, d0\n"
    "    fmadd d11, d0, d1, d4\n"
    "    fmsub d12, d0, d1, d4\n"
    "    fnmadd d13, d0, d1, d4\n"
    "    fnmsub d14, d0, d1, d4\n"
    "    fmax d15, d0, d1\n"
    "    fmin d16, d0, d1\n"
    "    fmaxnm s17, s2, s2\n"
    "    fminnm h18, h3, h3\n"
    "    fcvt s19, d7\n"
    "    fcvt h20, s19\n"
    "    fcvt d21, h20\n"
    "    scvtf d22, x1\n"
    "    ucvtf s23, w2\n"
    "    scvtf d24, x3, #12\n"
    "    ucvtf s25, w4, #5\n"
    "    fcvtzs x5, d7\n"
    "    fcvtzu w6, s19\n"
    "    fcvtzs x7, d11, #8\n"
    "    fcvtzu w8, s23, #4\n"
    "    fcvtns x9, d7\n"
    "    fcvtms x10, d7\n"
    "    fcvtps x11, d7\n"
    "    fcvtas x12, d7\n"
    "    fjcvtzs w13, d0\n"
    "    mrs x14, nzcv\n"
    "    fmov x15, d7\n"
    "    fmov d26, x16\n"
    "    fmov v26.d[1], x17\n"
    "    fmov x18, v26.d[1]\n"
    "    fcmp d0, d1\n"
    "    fcsel d27, d0, d1, gt\n"
    "    fccmp d1, d0, #0x5, lt\n"
    "    fccmpe d0, d1, #0x9, gt\n"
    "    fcmp d0, #0.0\n"
    "    frintn d28, d7\n"
    "    frintp d29, d7\n"
    "    frintm d30, d7\n"
    "    frintz d31, d7\n"
    "    frint32z d28, d7\n"
    "    frint64x d29, d7\n"
    "    /* Test FPCR RMode change (round towards +inf: RMode=1 -> bit 22) */\n"
    "    mov x19, #0x00400000\n"
    "    msr fpcr, x19\n"
    "    fdiv d30, d0, d1\n"
    "    mrs x20, fpcr\n"
    "    mrs x21, fpsr\n"
    "    msr fpcr, xzr\n"
    "_prog_fp_scalar_end:\n"
    "    nop\n"

    /* 10. AdvSIMD Vector + Indexed + Shifts + FP16 + Crypto */
    ".p2align 2\n"
    ".globl _prog_simd_vec_start\n"
    ".globl _prog_simd_vec_end\n"
    "_prog_simd_vec_start:\n"
    "    movi v0.16b, #0x5a\n"
    "    mvni v1.4s, #0xab, lsl #8\n"
    "    orr v0.4s, #0x12, lsl #16\n"
    "    bic v1.8h, #0x34, lsl #8\n"
    "    movi v2.2d, #0xff00ff00ff00ff00\n"
    "    fmov v3.4s, #1.5\n"
    "    fmov v4.2d, #-2.5\n"
    "    dup v5.4s, w1\n"
    "    dup v6.8h, v5.h[2]\n"
    "    dup d7, v4.d[1]\n"
    "    ins v5.s[3], w2\n"
    "    ins v6.h[5], v5.h[1]\n"
    "    umov w3, v6.h[5]\n"
    "    smov x4, v5.b[7]\n"
    "    ext v8.16b, v9.16b, v10.16b, #7\n"
    "    tbl v11.16b, {v12.16b, v13.16b}, v14.16b\n"
    "    tbx v11.16b, {v12.16b, v13.16b, v14.16b}, v15.16b\n"
    "    uzp1 v16.4s, v17.4s, v18.4s\n"
    "    zip2 v19.8h, v20.8h, v21.8h\n"
    "    trn1 v22.16b, v23.16b, v24.16b\n"
    "    add v0.4s, v1.4s, v2.4s\n"
    "    sqadd v3.8h, v4.8h, v5.8h\n"
    "    uqsub v6.16b, v7.16b, v8.16b\n"
    "    mla v9.4s, v10.4s, v11.4s\n"
    "    pmull v12.8h, v13.8b, v14.8b\n"
    "    pmull2 v15.1q, v16.2d, v17.2d\n"
    "    cnt v18.16b, v19.16b\n"
    "    rbit v20.16b, v21.16b\n"
    "    rev32 v22.16b, v23.16b\n"
    "    bsl v24.16b, v25.16b, v26.16b\n"
    "    addv s27, v28.4s\n"
    "    smaxv h29, v30.8h\n"
    "    addp d31, v0.2d\n"
    "    shl v1.4s, v2.4s, #5\n"
    "    sshr v3.2d, v4.2d, #13\n"
    "    ushr v5.8h, v6.8h, #3\n"
    "    srshr v7.4s, v8.4s, #7\n"
    "    sqshl v9.8h, v10.8h, #6\n"
    "    sqshrn v11.4h, v12.4s, #5\n"
    "    sshll v13.4s, v14.4h, #4\n"
    "    scvtf v15.4s, v16.4s, #6\n"
    "    fcvtzs v17.4s, v15.4s, #4\n"
    "    /* Indexed + DotProd + FCMA + FHM + RDM */\n"
    "    mul v18.4s, v19.4s, v20.s[2]\n"
    "    mla v21.8h, v22.8h, v10.h[5]\n"
    "    fmov v23.4s, #1.25\n"
    "    fmov v24.4s, #2.5\n"
    "    fmla v23.4s, v24.4s, v23.s[3]\n"
    "    sdot v25.4s, v26.16b, v27.4b[2]\n"
    "    udot v28.4s, v29.16b, v30.16b\n"
    "    fcmla v23.4s, v24.4s, v23.s[1], #90\n"
    "    fcadd v24.4s, v23.4s, v24.4s, #270\n"
    "    sqrdmlah v18.4s, v19.4s, v20.s[1]\n"
    "    /* Crypto: AES, SHA1, SHA256, SHA512, SHA3 */\n"
    "    aese v0.16b, v1.16b\n"
    "    aesmc v0.16b, v0.16b\n"
    "    aesd v2.16b, v3.16b\n"
    "    aesimc v2.16b, v2.16b\n"
    "    sha1c q4, s5, v6.4s\n"
    "    sha1h s5, s6\n"
    "    sha256h q7, q8, v9.4s\n"
    "    sha256su0 v10.4s, v11.4s\n"
    "    sha512h q12, q13, v14.2d\n"
    "    sha512su0 v15.2d, v16.2d\n"
    "    rax1 v17.2d, v18.2d, v19.2d\n"
    "    eor3 v20.16b, v21.16b, v22.16b, v23.16b\n"
    "    bcax v24.16b, v25.16b, v26.16b, v27.16b\n"
    "    xar v28.2d, v29.2d, v30.2d, #19\n"
    "_prog_simd_vec_end:\n"
    "    nop\n"

    /* 11. Exceptions, SVC, BRK, UDF, FP-trap, EL0<->EL1, Sysregs, Data Abort */
    ".p2align 11\n"
    "Lexc_vbar:\n"
    "    /* 0x000: EL1t sync */\n"
    "    b Lexc_sync\n"
    "    .space 0x200 - 4\n"
    "    /* 0x200: EL1h sync */\n"
    "    b Lexc_sync\n"
    "    .space 0x200 - 4\n"
    "    /* 0x400: EL0 A64 sync */\n"
    "    b Lexc_sync_el0\n"
    "    .space 0x400 - 4\n"
    "Lexc_sync:\n"
    "    mrs x20, esr_el1\n"
    "    mrs x21, elr_el1\n"
    "    mrs x22, far_el1\n"
    "    add x24, x24, #1\n"
    "    /* For non-SVC (EC != 0x15), skip faulting insn by +4 */\n"
    "    lsr x23, x20, #26\n"
    "    cmp x23, #0x15\n"
    "    b.eq 1f\n"
    "    add x21, x21, #4\n"
    "    msr elr_el1, x21\n"
    "    /* If FP trap (EC == 0x07), enable FP so next insn succeeds */\n"
    "    cmp x23, #0x07\n"
    "    b.ne 1f\n"
    "    mov x25, #(3 << 20)\n"
    "    msr cpacr_el1, x25\n"
    "    sub x21, x21, #4\n"
    "    msr elr_el1, x21\n"
    "1:  eret\n"
    "Lexc_sync_el0:\n"
    "    mrs x26, esr_el1\n"
    "    mrs x27, spsr_el1\n"
    "    add x24, x24, #1\n"
    "    /* Return to EL1h at x28 (test completion continuation) */\n"
    "    msr elr_el1, x28\n"
    "    mov x25, #0x3c5\n"
    "    msr spsr_el1, x25\n"
    "    eret\n"

    ".p2align 2\n"
    ".globl _prog_exc_start\n"
    ".globl _prog_exc_end\n"
    "_prog_exc_start:\n"
    "    adr x1, Lexc_vbar\n"
    "    msr vbar_el1, x1\n"
    "    mov x24, #0\n"
    "    /* Sysreg read/write */\n"
    "    mov x2, #0x1234\n"
    "    msr tpidr_el1, x2\n"
    "    mrs x3, tpidr_el1\n"
    "    msr tpidr_el0, x2\n"
    "    mrs x4, tpidr_el0\n"
    "    msr daifset, #0xf\n"
    "    mrs x5, daif\n"
    "    msr daifclr, #0x3\n"
    "    mrs x6, daif\n"
    "    msr dit, #1\n"
    "    mrs x7, dit\n"
    "    msr ssbs, #1\n"
    "    mrs x8, ssbs\n"
    "    /* SVC at EL1 */\n"
    "    svc #0x42\n"
    "    mov x9, x20\n"
    "    /* BRK at EL1 */\n"
    "    brk #0x7\n"
    "    mov x10, x20\n"
    "    /* UDF at EL1 */\n"
    "    .long 0x00000000\n"
    "    mov x11, x20\n"
    "    /* Data abort on unmapped address + no writeback check */\n"
    "    mov x12, #0x10000\n"
    "    ldr x13, [x12], #8\n"
    "    mov x14, x20\n"
    "    mov x15, x22\n"
    "    /* FP trap when CPACR_EL1.FPEN = 0 */\n"
    "    msr cpacr_el1, xzr\n"
    "    fmov d0, #2.0\n"
    "    /* Drop to EL0 via ERET, execute EL0 code, SVC back to EL1 */\n"
    "    adr x28, Lel0_done\n"
    "    adr x16, Lel0_entry\n"
    "    msr elr_el1, x16\n"
    "    msr spsr_el1, xzr\n"          /* EL0t, flags 0 */
    "    eret\n"
    "Lel0_entry:\n"
    "    mov x17, #0x77\n"
    "    msr tpidr_el0, x17\n"
    "    mrs x18, tpidr_el0\n"
    "    svc #0x99\n"
    "Lel0_done:\n"
    "_prog_exc_end:\n"
    "    nop\n"

    /* 12. PAC instructions matching Henge semantics */
    ".p2align 2\n"
    ".globl _prog_pac_start\n"
    ".globl _prog_pac_end\n"
    "_prog_pac_start:\n"
    "    paciasp\n"
    "    autiasp\n"
    "    pacibsp\n"
    "    autibsp\n"
    "    pacia x1, x2\n"
    "    autia x1, x2\n"
    "    pacda x3, x4\n"
    "    autda x3, x4\n"
    "    /* Put non-canonical bits in bits 54..48 and strip with XPACI/XPACD/XPACLRI */\n"
    "    movz x5, #0x0055, lsl #48\n"
    "    movk x5, #0x1234\n"
    "    xpaci x5\n"
    "    movz x6, #0xffaa, lsl #48\n"
    "    movk x6, #0x5678\n"
    "    xpacd x6\n"
    "    mov x7, x30\n"
    "    movz x30, #0x0077, lsl #48\n"
    "    movk x30, #0x9999\n"
    "    xpaclri\n"
    "    mov x8, x30\n"
    "    mov x30, x7\n"
    "    pacga x9, x1, x2\n"
    "    bl 1f\n"
    "    b 2f\n"
    "1:  pacibsp\n"
    "    add x10, x10, #1\n"
    "    retab\n"
    "2:  bl 3f\n"
    "    b 4f\n"
    "3:  paciasp\n"
    "    add x10, x10, #2\n"
    "    retaa\n"
    "4:\n"
    "_prog_pac_end:\n"
    "    nop\n"

    /* 13. MMIO test program (x0 = MMIO base PA) */
    ".p2align 2\n"
    ".globl _prog_mmio_start\n"
    ".globl _prog_mmio_end\n"
    "_prog_mmio_start:\n"
    "    str w1, [x0]\n"
    "    ldr w2, [x0, #4]\n"
    "    strb w3, [x0, #3]\n"
    "    ldrh w4, [x0, #6]\n"
    "    stp x5, x6, [x0, #16]\n"
    "    ldr x7, [x0, #8]\n"
    "    ldp w8, w9, [x0, #32]\n"
    "_prog_mmio_end:\n"
    "    nop\n"

    /* 14. WFI test */
    ".p2align 2\n"
    ".globl _prog_wfi_start\n"
    ".globl _prog_wfi_end\n"
    "_prog_wfi_start:\n"
    "    add x1, x1, #7\n"
    "    wfi\n"
    "    add x1, x1, #13\n"
    "_prog_wfi_end:\n"
    "    nop\n"

    /* 15. Tight integer + memory loop for MIPS benchmark (x0 = 64 KB buffer, x1 = iteration count) */
    ".p2align 2\n"
    ".globl _prog_bench_start\n"
    ".globl _prog_bench_end\n"
    "_prog_bench_start:\n"
    "    mov x2, #0\n"
    "    mov x3, #0\n"
    "    mov x4, #0x3ff8\n"
    "1:  and x5, x3, x4\n"
    "    ldr x6, [x0, x5]\n"
    "    add x2, x2, x6\n"
    "    eor x6, x6, x2, lsr #3\n"
    "    str x6, [x0, x5]\n"
    "    add x3, x3, #8\n"
    "    subs x1, x1, #1\n"
    "    b.ne 1b\n"
    "_prog_bench_end:\n"
    "    nop\n"

    /* 16. Edge-case SIMD/FP16/indexed/saturating-QC/vec-imm */
    ".p2align 2\n"
    ".globl _prog_simd_edge_start\n"
    ".globl _prog_simd_edge_end\n"
    "_prog_simd_edge_start:\n"
    "    movi v0.4s, #0x12, msl #8\n"
    "    mvni v1.4s, #0x34, msl #16\n"
    "    fmov v2.8h, #1.5\n"
    "    fmov v3.8h, #-0.5\n"
    "    fmov v4.4s, #2.0\n"
    "    fmlal v4.4s, v2.4h, v3.h[3]\n"
    "    fmlsl2 v4.4s, v2.4h, v3.h[6]\n"
    "    fcmla v2.8h, v3.8h, v2.h[2], #180\n"
    "    fcmla v2.4h, v3.4h, v2.h[1], #270\n"
    "    fadd v5.8h, v2.8h, v3.8h\n"
    "    fmulx v6.4s, v4.4s, v4.4s\n"
    "    frecpe v7.4s, v4.4s\n"
    "    frsqrte v8.4s, v4.4s\n"
    "    /* Force saturation to verify FPSR.QC (bit 27) matches hardware */\n"
    "    movi v9.4s, #0x7f, lsl #24\n"
    "    sqadd v10.4s, v9.4s, v9.4s\n"
    "    sqshl s11, s9, #4\n"
    "    sqrshrn h12, s9, #1\n"
    "    fcvtzu v13.2d, v4.2d, #5\n"
    "    ucvtf v14.2d, v13.2d, #3\n"
    "    mrs x15, fpsr\n"
    "_prog_simd_edge_end:\n"
    "    nop\n"

    /* 17. Edge-case memory/PAC/HVC: LDTR/STTR, LDRAA/LDRAB, BRAAZ/BLRABZ, PSCI HVC */
    ".p2align 2\n"
    ".globl _prog_mem_pac_edge_start\n"
    ".globl _prog_mem_pac_edge_end\n"
    "_prog_mem_pac_edge_start:\n"
    "    sttr x1, [x0, #16]\n"
    "    ldtr x2, [x0, #16]\n"
    "    ldtrsw x3, [x0, #16]\n"
    "    add x4, x0, #64\n"
    "    str x5, [x4, #16]\n"
    "    ldraa x6, [x4, #16]\n"
    "    ldrab x7, [x4, #16]!\n"
    "    /* PSCI_VERSION (0x84000000) & VMAPPLE_PAC_NOP (0xc10000f0) */\n"
    "    mov x8, x0\n"
    "    movz x0, #0x8400, lsl #16\n"
    "    hvc #0\n"
    "    mov x9, x0\n"
    "    movz x0, #0xc100, lsl #16\n"
    "    movk x0, #0x00f0\n"
    "    hvc #0\n"
    "    mov x10, x0\n"
    "    mov x0, x8\n"
    "    /* BRAAZ / BLRABZ */\n"
    "    adr x11, 1f\n"
    "    blrabz x11\n"
    "    adr x12, 2f\n"
    "    braaz x12\n"
    "    add x13, x13, #99\n"
    "1:  add x13, x13, #17\n"
    "    ret\n"
    "2:\n"
    "_prog_mem_pac_edge_end:\n"
    "    nop\n"

    ".p2align 14\n"
    ".globl _lockstep_code_finish\n"
    "_lockstep_code_finish:\n"
);

extern const char lockstep_code_begin[], lockstep_code_finish[];

#define DECL_PROG(name) extern const char prog_##name##_start[], prog_##name##_end[]
DECL_PROG(alu);
DECL_PROG(flags);
DECL_PROG(bits);
DECL_PROG(muldiv);
DECL_PROG(branches);
DECL_PROG(mem);
DECL_PROG(simd_mem);
DECL_PROG(atomics);
DECL_PROG(fp_scalar);
DECL_PROG(simd_vec);
DECL_PROG(exc);
DECL_PROG(pac);
DECL_PROG(mmio);
DECL_PROG(wfi);
DECL_PROG(bench);
DECL_PROG(simd_edge);
DECL_PROG(mem_pac_edge);

/* ---- Deterministic fake MMIO device ---- */

typedef struct FakeMmio {
    uint8_t regs[256];
    uint32_t ops;
} FakeMmio;

static uint64_t fake_mmio_read(void *opaque, uint64_t off, unsigned size) {
    FakeMmio *d = (FakeMmio *)opaque;
    d->ops++;
    if (off + size > sizeof d->regs) return 0;
    uint64_t v = 0;
    memcpy(&v, d->regs + off, size);
    return v;
}

static void fake_mmio_write(void *opaque, uint64_t off, uint64_t val, unsigned size) {
    FakeMmio *d = (FakeMmio *)opaque;
    d->ops++;
    if (off + size > sizeof d->regs) return;
    memcpy(d->regs + off, &val, size);
}

/* ---- Deterministic seeding and strict bit-for-bit state comparison ---- */

static void seed_state(HvCpu *cpu, uint64_t seed, uint64_t sp, uint64_t data_va) {
    uint64_t s = seed * 0x9e3779b97f4a7c15ull + 1ull;
    for (int i = 0; i < 31; i++) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        cpu->x[i] = s;
    }
    cpu->x[0] = data_va;
    for (int i = 0; i < 32; i++) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        uint64_t hi = s;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        cpu->v[i] = ((__uint128_t)hi << 64) | s;
    }
    cpu->sp = sp;
    cpu->sp_el0 = sp - 8192;
    cpu->sp_el1 = sp;
    cpu->nzcv = (seed & 1) ? 0xa0000000ull : 0ull;
    cpu->fpcr = 0;
    cpu->fpsr = 0;
    cpu->cpacr_el1 = 3u << 20;
}

static void seed_ram(uint8_t *buf, size_t len, uint64_t seed) {
    uint64_t s = seed * 0xbf58476d1ce4e5b9ull + 0x94d049bb133111ebull;
    uint64_t *p = (uint64_t *)buf;
    for (size_t i = 0; i < len / 8; i++) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        p[i] = s * 0x2545f4914f6cdd1dull;
    }
}

static int compare_full_state(const char *name, const HvCpu *jit, const HvCpu *interp,
                              const uint8_t *jit_data, const uint8_t *interp_data, size_t data_len,
                              const uint8_t *jit_stack, const uint8_t *interp_stack, size_t stack_len) {
    int diffs = 0;
    for (int i = 0; i < 31; i++) {
        if (jit->x[i] != interp->x[i]) {
            printf("  [DIFF] %s: x%d jit=%016llx interp=%016llx\n", name, i,
                   (unsigned long long)jit->x[i], (unsigned long long)interp->x[i]);
            diffs++;
        }
    }
    if (jit->sp != interp->sp) {
        printf("  [DIFF] %s: sp jit=%016llx interp=%016llx\n", name,
               (unsigned long long)jit->sp, (unsigned long long)interp->sp);
        diffs++;
    }
    if (jit->pc != interp->pc) {
        printf("  [DIFF] %s: pc jit=%016llx interp=%016llx\n", name,
               (unsigned long long)jit->pc, (unsigned long long)interp->pc);
        diffs++;
    }
    if (((jit->nzcv ^ interp->nzcv) & 0xf0000000ull) != 0) {
        printf("  [DIFF] %s: nzcv jit=%08llx interp=%08llx\n", name,
               (unsigned long long)jit->nzcv, (unsigned long long)interp->nzcv);
        diffs++;
    }
    for (int i = 0; i < 32; i++) {
        if (jit->v[i] != interp->v[i]) {
            printf("  [DIFF] %s: v%d jit=%016llx_%016llx interp=%016llx_%016llx\n", name, i,
                   (unsigned long long)(jit->v[i] >> 64), (unsigned long long)jit->v[i],
                   (unsigned long long)(interp->v[i] >> 64), (unsigned long long)interp->v[i]);
            diffs++;
        }
    }
    if (jit->fpcr != interp->fpcr) {
        printf("  [DIFF] %s: fpcr jit=%016llx interp=%016llx\n", name,
               (unsigned long long)jit->fpcr, (unsigned long long)interp->fpcr);
        diffs++;
    }
    if (jit->fpsr != interp->fpsr) {
        printf("  [DIFF] %s: fpsr jit=%016llx interp=%016llx\n", name,
               (unsigned long long)jit->fpsr, (unsigned long long)interp->fpsr);
        diffs++;
    }
    if (jit->el != interp->el || jit->spsel != interp->spsel || jit->daif != interp->daif ||
        jit->pstate_extra != interp->pstate_extra) {
        printf("  [DIFF] %s: pstate jit=(el=%u spsel=%u daif=%llx ext=%llx) interp=(el=%u spsel=%u daif=%llx ext=%llx)\n",
               name, jit->el, jit->spsel, (unsigned long long)jit->daif, (unsigned long long)jit->pstate_extra,
               interp->el, interp->spsel, (unsigned long long)interp->daif, (unsigned long long)interp->pstate_extra);
        diffs++;
    }
    if (jit->esr_el1 != interp->esr_el1 || jit->far_el1 != interp->far_el1 ||
        jit->elr_el1 != interp->elr_el1 || jit->spsr_el1 != interp->spsr_el1) {
        printf("  [DIFF] %s: exc regs jit=(esr=%llx far=%llx elr=%llx spsr=%llx) interp=(esr=%llx far=%llx elr=%llx spsr=%llx)\n",
               name, (unsigned long long)jit->esr_el1, (unsigned long long)jit->far_el1,
               (unsigned long long)jit->elr_el1, (unsigned long long)jit->spsr_el1,
               (unsigned long long)interp->esr_el1, (unsigned long long)interp->far_el1,
               (unsigned long long)interp->elr_el1, (unsigned long long)interp->spsr_el1);
        diffs++;
    }
    if (jit->tpidr_el0 != interp->tpidr_el0 || jit->tpidr_el1 != interp->tpidr_el1 ||
        jit->par_el1 != interp->par_el1) {
        printf("  [DIFF] %s: sysregs jit=(tp0=%llx tp1=%llx par=%llx) interp=(tp0=%llx tp1=%llx par=%llx)\n",
               name, (unsigned long long)jit->tpidr_el0, (unsigned long long)jit->tpidr_el1,
               (unsigned long long)jit->par_el1, (unsigned long long)interp->tpidr_el0,
               (unsigned long long)interp->tpidr_el1, (unsigned long long)interp->par_el1);
        diffs++;
    }
    if (jit_data && interp_data && memcmp(jit_data, interp_data, data_len) != 0) {
        for (size_t i = 0; i < data_len; i++) {
            if (jit_data[i] != interp_data[i]) {
                printf("  [DIFF] %s: data RAM byte +0x%zx jit=%02x interp=%02x\n",
                       name, i, jit_data[i], interp_data[i]);
                break;
            }
        }
        diffs++;
    }
    if (jit_stack && interp_stack && memcmp(jit_stack, interp_stack, stack_len) != 0) {
        for (size_t i = 0; i < stack_len; i++) {
            if (jit_stack[i] != interp_stack[i]) {
                printf("  [DIFF] %s: stack RAM byte +0x%zx jit=%02x interp=%02x\n",
                       name, i, jit_stack[i], interp_stack[i]);
                break;
            }
        }
        diffs++;
    }
    return diffs;
}

typedef struct LockstepCase {
    const char *name;
    const void *start;
    const void *end;
    int el0;
    int use_mmio;
} LockstepCase;

static int passed_tests = 0;
static int failed_tests = 0;

static void record_result(const char *label, int ok) {
    if (ok) {
        passed_tests++;
        printf("  PASS  %s\n", label);
    } else {
        failed_tests++;
        printf("  FAIL  %s\n", label);
    }
}

static void init_cpu_from_seed(HvCpu *cpu, HvMachine *m, const HvCpu *seed, uint64_t start_pc, int el0) {
    hv_cpu_reset(cpu, m);
    memcpy(cpu->x, seed->x, sizeof cpu->x);
    memcpy(cpu->v, seed->v, sizeof cpu->v);
    cpu->sp = seed->sp;
    cpu->sp_el0 = seed->sp_el0;
    cpu->sp_el1 = seed->sp_el1;
    cpu->nzcv = seed->nzcv;
    cpu->fpcr = seed->fpcr;
    cpu->fpsr = seed->fpsr;
    cpu->cpacr_el1 = seed->cpacr_el1;
    cpu->pc = start_pc;
    if (el0) {
        cpu->el = 0;
        cpu->spsel = 0;
    }
}

/* ---- MMU 16 KB stage-1 lockstep test ---- */

static void run_mmu_lockstep_test(HvMachine *m_jit, HvMachine *m_int,
                                  uint8_t *jit_data, uint8_t *int_data,
                                  uint8_t *jit_stack, uint8_t *int_stack) {
    /* Map 3x 16 KB pages at VA 0x40000000 (code RX), 0x40004000 (data RW), 0x40008000 (RO data)
       and 0x4000c000 (stack RW) using 16 KB granule (T0SZ=28 -> 36-bit VA -> L1/L2/L3). */
    const uint64_t PT_PA = 0x50000000ull;
    const uint64_t CODE_PA = 0x50010000ull;
    const uint64_t DATA_PA = 0x50014000ull;
    const uint64_t RO_PA   = 0x50018000ull;
    const uint64_t STK_PA  = 0x5001c000ull;

    const uint64_t CODE_VA = 0x40000000ull;
    const uint64_t RO_VA   = 0x40008000ull;
    const uint64_t STK_VA  = 0x4000c000ull;

    uint8_t *jit_mem = aligned_alloc(16384, 128 * 1024);
    uint8_t *int_mem = aligned_alloc(16384, 128 * 1024);
    memset(jit_mem, 0, 128 * 1024);
    memset(int_mem, 0, 128 * 1024);

    /* Build small A64 program in CODE_PA:
       - store/load DATA_VA
       - read RO_VA
       - AT S1E1R on DATA_VA, read PAR_EL1
       - write RO_VA -> Permission Fault -> handler at CODE_VA + 0x200 skips insn and records ESR/FAR */
    uint32_t *code = (uint32_t *)(jit_mem + 0x10000);
    /* Entry at offset 0x000: */
    int n = 0;
    code[n++] = 0xd2880001u; /* movz x1, #0x4000 */
    code[n++] = 0xf2a80001u; /* movk x1, #0x4000, lsl #16 -> x1 = 0x40004000 (DATA_VA) */
    code[n++] = 0xd28002a2u; /* movz x2, #0x15 */
    code[n++] = 0xf9000022u; /* str x2, [x1] */
    code[n++] = 0xf9400023u; /* ldr x3, [x1] */
    code[n++] = 0xd5087801u; /* at s1e1r, x1 */
    code[n++] = 0xd5387404u; /* mrs x4, par_el1 */
    code[n++] = 0xd2900005u; /* movz x5, #0x8000 */
    code[n++] = 0xf2a80005u; /* movk x5, #0x4000, lsl #16 -> x5 = 0x40008000 (RO_VA) */
    code[n++] = 0xf94000a6u; /* ldr x6, [x5] */
    code[n++] = 0xf90000a2u; /* str x2, [x5] -> RO permission fault! */
    code[n++] = 0x91000467u; /* add x7, x3, #1 (stop_pc = CODE_VA + n*4) */
    uint64_t stop_va = CODE_VA + (uint64_t)n * 4ull;
    code[n++] = 0xd503201fu; /* nop */

    /* Vector table at offset 0x800 (2 KB aligned): EL1h sync at 0x800 + 0x200 = 0xa00 */
    uint32_t *vh = (uint32_t *)(jit_mem + 0x10000 + 0xa00);
    int v = 0;
    vh[v++] = 0xd538520au; /* mrs x10, esr_el1 */
    vh[v++] = 0xd538600bu; /* mrs x11, far_el1 */
    vh[v++] = 0xd538402cu; /* mrs x12, elr_el1 */
    vh[v++] = 0x9100118cu; /* add x12, x12, #4 */
    vh[v++] = 0xd518402cu; /* msr elr_el1, x12 */
    vh[v++] = 0xd69f03e0u; /* eret */

    /* Seed RO page */
    uint64_t ro_val = 0xfeedfacecafebeefull;
    memcpy(jit_mem + 0x18000, &ro_val, 8);

    /* Build 16 KB page tables (T0SZ = 28 -> 36-bit VA: L2 at PT_PA, L3 at PT_PA + 0x4000).
       With 16 KB granule (g=14, stride=11):
       - L3 covers 2048 * 16 KB = 32 MB (bits 24:14)
       - L2 covers 2048 * 32 MB = 64 GB (bits 35:25) -> 36-bit VA starts at L2!
       VA 0x40000000 -> L2 index = 0x40000000 >> 25 = 32. */
    uint64_t *l2 = (uint64_t *)(jit_mem + 0x0000);
    uint64_t *l3 = (uint64_t *)(jit_mem + 0x4000);
    l2[32] = (PT_PA + 0x4000ull) | 3ull; /* valid table descriptor */
    /* AF=1 (bit 10), SH=IS (3<<8), AttrIdx=0, page (3) */
    uint64_t base_attr = (1ull << 10) | (3ull << 8) | 3ull;
    l3[0] = CODE_PA | base_attr | (2ull << 6); /* AP=10 (EL1 RO, exec) */
    l3[1] = DATA_PA | base_attr | (0ull << 6) | (1ull << 53); /* AP=00 (EL1 RW), PXN=1 */
    l3[2] = RO_PA   | base_attr | (2ull << 6) | (1ull << 53); /* AP=10 (EL1 RO), PXN=1 */
    l3[3] = STK_PA  | base_attr | (0ull << 6) | (1ull << 53); /* AP=00 (EL1 RW), PXN=1 */

    memcpy(int_mem, jit_mem, 128 * 1024);

    hv_machine_add_ram(m_jit, PT_PA, 128 * 1024, jit_mem, 0);
    hv_machine_add_ram(m_int, PT_PA, 128 * 1024, int_mem, 0);

    static HvCpu c_jit, c_int;
    hv_cpu_reset(&c_jit, m_jit);
    hv_cpu_reset(&c_int, m_int);

    uint64_t tcr = 28ull | (2ull << 14) | (1ull << 23); /* T0SZ=28, TG0=16K (10b), EPD1=1 */
    uint64_t sctlr = 0x10007414519dull | 1ull;          /* M=1 */
    HvCpu *pair[2] = {&c_jit, &c_int};
    for (int k = 0; k < 2; k++) {
        pair[k]->ttbr0_el1 = PT_PA;
        pair[k]->tcr_el1 = tcr;
        pair[k]->mair_el1 = 0xffull;
        pair[k]->sctlr_el1 = sctlr;
        pair[k]->vbar_el1 = CODE_VA + 0x800;
        pair[k]->sp = STK_VA + 0x3000;
        pair[k]->pc = CODE_VA;
        pair[k]->cpacr_el1 = 3u << 20;
    }
    m_jit->stop_pc = stop_va;
    m_int->stop_pc = stop_va;

    int r_jit = hv_run(&c_jit);
    uint64_t steps = hv_interp_run(&c_int, 10000, NULL);
    int ok = (r_jit == HV_EXIT_HALT && c_int.exit_reason == HV_EXIT_HALT && steps > 0);
    if (!ok) {
        printf("  [ERR] mmu_16k: jit_rc=%d int_reason=%u steps=%llu\n",
               r_jit, c_int.exit_reason, (unsigned long long)steps);
    }
    if (ok) {
        int diffs = compare_full_state("mmu_16k", &c_jit, &c_int,
                                       jit_mem + 0x14000, int_mem + 0x14000, 16384,
                                       jit_mem + 0x1c000, int_mem + 0x1c000, 16384);
        /* Also verify we actually got the expected RO fault and values */
        if (c_int.x[3] != 0x15 || c_int.x[6] != ro_val || c_int.x[11] != RO_VA || (c_int.x[10] >> 26) != 0x25) {
            printf("  [ERR] mmu_16k: unexpected values x3=%llx x6=%llx far=%llx esr=%llx\n",
                   (unsigned long long)c_int.x[3], (unsigned long long)c_int.x[6],
                   (unsigned long long)c_int.x[11], (unsigned long long)c_int.x[10]);
            diffs++;
        }
        ok = (diffs == 0);
    }
    record_result("mmu_16k (stage-1 16KB VA + AT + RO fault)", ok);

    /* Self-modifying code (SMC) lockstep test: write a new ADD instruction into RAM and jump to it. */
    {
        const uint64_t SMC_PA = 0x60000000ull;
        uint8_t *j_smc = aligned_alloc(16384, 16384);
        uint8_t *i_smc = aligned_alloc(16384, 16384);
        memset(j_smc, 0, 16384);
        uint32_t *w = (uint32_t *)j_smc;
        /* Emit:
           0: movz x1, #10
           4: bl +24 (calls patchable stub at +28)
           8: movz w2, #0x0421        (low 16 of: add x1, x1, #100 -> 0x91019021)
          12: movk w2, #0x9101, lsl #16 (0x91019021 -> imm12=100=0x64 -> 0x91019021!)
          16: str w2, [x0, #28]       (overwrite stub's `add x1, x1, #1` with `add x1, x1, #100`)
          20: bl +8 (calls patched stub at +28)
          24: b +12 (stop at +36)
          28: add x1, x1, #1          (0x91000421)
          32: ret                     (0xd65f03c0)
          36: nop                     (stop_pc) */
        w[0] = 0xd2800141u; /* movz x1, #10 */
        w[1] = 0x94000007u; /* bl +28 -> offset 32 (w[8]) */
        w[2] = 0x52920422u; /* movz w2, #0x9021 */
        w[3] = 0x72b22022u; /* movk w2, #0x9101, lsl #16 -> w2 = 0x91019021 (add x1, x1, #100) */
        w[4] = 0xb9002002u; /* str w2, [x0, #32] */
        w[5] = 0xd5033fdfu; /* isb (architectural synchronization after self-modifying store) */
        w[6] = 0x94000002u; /* bl +8 -> offset 32 (w[8]) */
        w[7] = 0x14000003u; /* b +12 -> offset 40 (w[10]) */
        w[8] = 0x91000421u; /* add x1, x1, #1 */
        w[9] = 0xd65f03c0u; /* ret */
        w[10] = 0xd503201fu; /* nop */
        memcpy(i_smc, j_smc, 16384);

        hv_machine_add_ram(m_jit, SMC_PA, 16384, j_smc, 0);
        hv_machine_add_ram(m_int, SMC_PA, 16384, i_smc, 0);

        hv_cpu_reset(&c_jit, m_jit);
        hv_cpu_reset(&c_int, m_int);
        c_jit.x[0] = c_int.x[0] = SMC_PA;
        c_jit.pc = c_int.pc = SMC_PA;
        c_jit.cpacr_el1 = c_int.cpacr_el1 = 3u << 20;
        m_jit->stop_pc = m_int->stop_pc = SMC_PA + 40;

        int rj = hv_run(&c_jit);
        uint64_t si = hv_interp_run(&c_int, 1000, NULL);
        int smc_ok = (rj == HV_EXIT_HALT && c_int.exit_reason == HV_EXIT_HALT && si > 0 &&
                      c_jit.x[1] == 111 && c_int.x[1] == 111 &&
                      compare_full_state("smc", &c_jit, &c_int, j_smc, i_smc, 16384, NULL, NULL, 0) == 0);
        if (!smc_ok) {
            printf("  [ERR] smc: rj=%d int_reason=%u si=%llu jit_x1=%llu int_x1=%llu jit_pc=%llx int_pc=%llx\n",
                   rj, c_int.exit_reason, (unsigned long long)si,
                   (unsigned long long)c_jit.x[1], (unsigned long long)c_int.x[1],
                   (unsigned long long)c_jit.pc, (unsigned long long)c_int.pc);
        }
        record_result("smc (self-modifying code live patch + re-exec)", smc_ok);
        free(j_smc);
        free(i_smc);
    }

    /* 4 KB granule stage-1 MMU lockstep test (non-16KB page, exercises chunk i-cache + slow path). */
    {
        const uint64_t PT4_PA = 0x70000000ull;
        const uint64_t VA4 = 0x10000000ull;
        uint8_t *jm4 = aligned_alloc(16384, 65536);
        uint8_t *im4 = aligned_alloc(16384, 65536);
        memset(jm4, 0, 65536);
        /* T0SZ=25 (39-bit VA, 4K granule: L1 at +0, L2 at +0x1000, L3 at +0x2000; code at +0x4000, data at +0x5000). */
        uint64_t *l1 = (uint64_t *)(jm4 + 0x0000);
        uint64_t *l2 = (uint64_t *)(jm4 + 0x1000);
        uint64_t *l3 = (uint64_t *)(jm4 + 0x2000);
        l1[0] = (PT4_PA + 0x1000ull) | 3ull;
        /* VA4 = 0x10000000 -> L2 index = (0x10000000 >> 21) & 511 = 128 */
        l2[128] = (PT4_PA + 0x2000ull) | 3ull;
        uint64_t attr4 = (1ull << 10) | (3ull << 8) | 3ull;
        l3[0] = (PT4_PA + 0x4000ull) | attr4; /* code 4K page at VA4 */
        l3[1] = (PT4_PA + 0x5000ull) | attr4; /* data 4K page at VA4 + 0x1000 */
        uint32_t *c4 = (uint32_t *)(jm4 + 0x4000);
        c4[0] = 0xd2820001u; /* movz x1, #0x1000 */
        c4[1] = 0xf2a20001u; /* movk x1, #0x1000, lsl #16 -> x1 = 0x10001000 */
        c4[2] = 0xd2801542u; /* movz x2, #0xaa */
        c4[3] = 0xf9000022u; /* str x2, [x1] */
        c4[4] = 0xf9400023u; /* ldr x3, [x1] */
        c4[5] = 0x91000463u; /* add x3, x3, #1 */
        c4[6] = 0xd503201fu; /* nop (stop_pc) */
        memcpy(im4, jm4, 65536);

        hv_machine_add_ram(m_jit, PT4_PA, 65536, jm4, 0);
        hv_machine_add_ram(m_int, PT4_PA, 65536, im4, 0);

        hv_cpu_reset(&c_jit, m_jit);
        hv_cpu_reset(&c_int, m_int);
        uint64_t tcr4 = 25ull | (0ull << 14) | (1ull << 23); /* T0SZ=25, TG0=4K (00b), EPD1=1 */
        uint64_t sctlr4 = 0x10007414519dull | 1ull;
        c_jit.ttbr0_el1 = c_int.ttbr0_el1 = PT4_PA;
        c_jit.tcr_el1 = c_int.tcr_el1 = tcr4;
        c_jit.mair_el1 = c_int.mair_el1 = 0xffull;
        c_jit.sctlr_el1 = c_int.sctlr_el1 = sctlr4;
        c_jit.pc = c_int.pc = VA4;
        c_jit.cpacr_el1 = c_int.cpacr_el1 = 3u << 20;
        m_jit->stop_pc = m_int->stop_pc = VA4 + 24;

        int rj = hv_run(&c_jit);
        uint64_t si = hv_interp_run(&c_int, 1000, NULL);
        int ok4 = (rj == HV_EXIT_HALT && c_int.exit_reason == HV_EXIT_HALT && si == 6 &&
                   c_jit.x[3] == 0xab && c_int.x[3] == 0xab &&
                   compare_full_state("mmu_4k", &c_jit, &c_int, jm4 + 0x5000, im4 + 0x5000, 4096, NULL, NULL, 0) == 0);
        record_result("mmu_4k (stage-1 4KB granule VA)", ok4);
        free(jm4);
        free(im4);
    }

    (void)jit_data;
    (void)int_data;
    (void)jit_stack;
    (void)int_stack;
    free(jit_mem);
    free(int_mem);
}

/* ---- Control flow / API tests for hv_interp_step & hv_interp_run ---- */

static uint64_t g_aot_handoff_pc = 0;
static int stop_at_aot_entry(HvCpu *cpu, uint64_t pc) {
    (void)cpu;
    return pc == g_aot_handoff_pc;
}

static void run_api_tests(HvMachine *m_int, uint8_t *int_data, uint8_t *int_stack) {
    static HvCpu seed, c_run, c_step;
    uint64_t sp = (uint64_t)(uintptr_t)int_stack + 32768;
    uint64_t data_va = (uint64_t)(uintptr_t)int_data;

    /* 1. Single-step hv_interp_step lockstep vs hv_interp_run on prog_branches */
    seed_state(&seed, 101, sp, data_va);
    init_cpu_from_seed(&c_run, m_int, &seed, (uint64_t)(uintptr_t)prog_branches_start, 0);
    m_int->stop_pc = (uint64_t)(uintptr_t)prog_branches_end;
    uint64_t run_insns = hv_interp_run(&c_run, 100000, NULL);

    init_cpu_from_seed(&c_step, m_int, &seed, (uint64_t)(uintptr_t)prog_branches_start, 0);
    uint64_t step_insns = 0;
    while (c_step.pc != (uint64_t)(uintptr_t)prog_branches_end && step_insns < 100000) {
        int rc = hv_interp_step(&c_step);
        step_insns++;
        if (rc != 0) break;
    }
    int ok1 = (run_insns == step_insns &&
               compare_full_state("step_vs_run", &c_run, &c_step, NULL, NULL, 0, NULL, NULL, 0) == 0);
    record_result("api: hv_interp_step exact match vs hv_interp_run", ok1);

    /* 2. max_insns truncation + resume */
    init_cpu_from_seed(&c_step, m_int, &seed, (uint64_t)(uintptr_t)prog_branches_start, 0);
    m_int->stop_pc = (uint64_t)(uintptr_t)prog_branches_end;
    uint64_t n1 = hv_interp_run(&c_step, 10, NULL);
    int mid_ok = (n1 == 10 && c_step.exit_reason == HV_EXIT_BRANCH);
    uint64_t n2 = hv_interp_run(&c_step, 100000, NULL);
    int ok2 = mid_ok && (n1 + n2 == run_insns) && (c_step.exit_reason == HV_EXIT_HALT) &&
              compare_full_state("max_insns_resume", &c_run, &c_step, NULL, NULL, 0, NULL, NULL, 0) == 0;
    record_result("api: hv_interp_run max_insns + resume", ok2);

    /* 3. stop_check (AOT-entry handoff) */
    g_aot_handoff_pc = (uint64_t)(uintptr_t)prog_alu_start + 16;
    init_cpu_from_seed(&c_step, m_int, &seed, (uint64_t)(uintptr_t)prog_alu_start, 0);
    m_int->stop_pc = (uint64_t)(uintptr_t)prog_alu_end;
    uint64_t n_aot = hv_interp_run(&c_step, 10000, stop_at_aot_entry);
    int ok3 = (n_aot == 4 && c_step.pc == g_aot_handoff_pc && c_step.exit_reason == HV_EXIT_BRANCH);
    record_result("api: hv_interp_run stop_check (AOT handoff)", ok3);

    /* 4. exit_req immediate stop */
    init_cpu_from_seed(&c_step, m_int, &seed, (uint64_t)(uintptr_t)prog_alu_start, 0);
    c_step.exit_req = 1;
    uint64_t n_req = hv_interp_run(&c_step, 10000, NULL);
    int ok4 = (n_req == 0 && c_step.pc == (uint64_t)(uintptr_t)prog_alu_start && c_step.exit_reason == HV_EXIT_BRANCH);
    record_result("api: hv_interp_run exit_req immediate stop", ok4);

    /* 5. WFI stop */
    init_cpu_from_seed(&c_step, m_int, &seed, (uint64_t)(uintptr_t)prog_wfi_start, 0);
    m_int->stop_pc = (uint64_t)(uintptr_t)prog_wfi_end;
    uint64_t n_wfi = hv_interp_run(&c_step, 10000, NULL);
    int ok5 = (n_wfi == 2 && c_step.exit_reason == HV_EXIT_WFI &&
               c_step.pc == (uint64_t)(uintptr_t)prog_wfi_start + 8 &&
               c_step.x[1] == seed.x[1] + 7);
    record_result("api: hv_interp_run WFI exit", ok5);
}

/* ---- Interpreter MIPS benchmark ---- */

static void run_mips_benchmark(HvMachine *m_jit, HvMachine *m_int,
                               uint8_t *jit_data, uint8_t *int_data,
                               uint64_t data_pa, uint64_t stack_pa) {
    const uint64_t iters = 2000000ull; /* 2M iters * 8 insns/iter = 16M guest insns */
    static HvCpu c_jit, c_int, seed;

    seed_ram(jit_data, 65536, 777);
    memcpy(int_data, jit_data, 65536);

    seed_state(&seed, 777, stack_pa + 32768, data_pa);
    seed.x[1] = iters;
    init_cpu_from_seed(&c_int, m_int, &seed, (uint64_t)(uintptr_t)prog_bench_start, 0);
    m_int->stop_pc = (uint64_t)(uintptr_t)prog_bench_end;

    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);

    uint64_t t0 = mach_absolute_time();
    uint64_t insns = hv_interp_run(&c_int, 0, NULL);
    uint64_t t1 = mach_absolute_time();

    double sec_int = (double)(t1 - t0) * ((double)tb.numer / (double)tb.denom) / 1e9;
    double mips_int = ((double)insns / 1e6) / sec_int;

    init_cpu_from_seed(&c_jit, m_jit, &seed, (uint64_t)(uintptr_t)prog_bench_start, 0);
    m_jit->stop_pc = (uint64_t)(uintptr_t)prog_bench_end;

    uint64_t tj0 = mach_absolute_time();
    int r_jit = hv_run(&c_jit);
    uint64_t tj1 = mach_absolute_time();
    double sec_jit = (double)(tj1 - tj0) * ((double)tb.numer / (double)tb.denom) / 1e9;
    double mips_jit = ((double)insns / 1e6) / sec_jit;

    int eq = (r_jit == HV_EXIT_HALT && c_int.exit_reason == HV_EXIT_HALT &&
              compare_full_state("bench_16m", &c_jit, &c_int, jit_data, int_data, 65536, NULL, NULL, 0) == 0);
    record_result("bench: 16M-insn int+mem loop lockstep match", eq);
    printf("\nBenchmark (tight integer+memory loop, %llu guest insns):\n", (unsigned long long)insns);
    printf("  Interpreter: %.2f MIPS  (%.3f s)\n", mips_int, sec_int);
    printf("  Henge JIT:   %.2f MIPS  (%.3f s)\n", mips_jit, sec_jit);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);

    static HvMachine m_jit, m_int;
    if (hv_machine_init(&m_jit, 8 << 20) != 0 || hv_machine_init(&m_int, 8 << 20) != 0) {
        fprintf(stderr, "hv_machine_init failed\n");
        return 1;
    }

    uint64_t code_pa = (uint64_t)(uintptr_t)lockstep_code_begin;
    uint64_t code_sz = (uint64_t)(lockstep_code_finish - lockstep_code_begin);
    hv_machine_add_ram(&m_jit, code_pa, code_sz, (void *)lockstep_code_begin, 1);
    hv_machine_add_ram(&m_int, code_pa, code_sz, (void *)lockstep_code_begin, 1);

    /* Use identical guest PA/VA for data and stack in both machines (separate backing host buffers!). */
    const uint64_t DATA_PA = 0x20000000ull;
    const uint64_t STACK_PA = 0x20020000ull;
    const uint64_t MMIO_PA = 0x30000000ull;

    uint8_t *jit_data = aligned_alloc(16384, 65536);
    uint8_t *int_data = aligned_alloc(16384, 65536);
    uint8_t *jit_stack = aligned_alloc(16384, 65536);
    uint8_t *int_stack = aligned_alloc(16384, 65536);

    hv_machine_add_ram(&m_jit, DATA_PA, 65536, jit_data, 0);
    hv_machine_add_ram(&m_int, DATA_PA, 65536, int_data, 0);
    hv_machine_add_ram(&m_jit, STACK_PA, 65536, jit_stack, 0);
    hv_machine_add_ram(&m_int, STACK_PA, 65536, int_stack, 0);

    static FakeMmio mmio_jit, mmio_int;
    hv_machine_add_mmio(&m_jit, MMIO_PA, 4096, &mmio_jit, fake_mmio_read, fake_mmio_write, "fake_mmio");
    hv_machine_add_mmio(&m_int, MMIO_PA, 4096, &mmio_int, fake_mmio_read, fake_mmio_write, "fake_mmio");

    static const LockstepCase cases[] = {
        {"alu",       prog_alu_start,       prog_alu_end,       0, 0},
        {"alu_el0",   prog_alu_start,       prog_alu_end,       1, 0},
        {"flags",     prog_flags_start,     prog_flags_end,     0, 0},
        {"bits",      prog_bits_start,      prog_bits_end,      0, 0},
        {"muldiv",    prog_muldiv_start,    prog_muldiv_end,    0, 0},
        {"branches",  prog_branches_start,  prog_branches_end,  0, 0},
        {"mem",       prog_mem_start,       prog_mem_end,       0, 0},
        {"mem_el0",   prog_mem_start,       prog_mem_end,       1, 0},
        {"simd_mem",  prog_simd_mem_start,  prog_simd_mem_end,  0, 0},
        {"atomics",   prog_atomics_start,   prog_atomics_end,   0, 0},
        {"fp_scalar",    prog_fp_scalar_start,    prog_fp_scalar_end,    0, 0},
        {"simd_vec",     prog_simd_vec_start,     prog_simd_vec_end,     0, 0},
        {"simd_edge",    prog_simd_edge_start,    prog_simd_edge_end,    0, 0},
        {"exc_sysreg",   prog_exc_start,          prog_exc_end,          0, 0},
        {"pac",          prog_pac_start,          prog_pac_end,          0, 0},
        {"mem_pac_edge", prog_mem_pac_edge_start, prog_mem_pac_edge_end, 0, 0},
        {"mmio",         prog_mmio_start,         prog_mmio_end,         0, 1},
    };

    printf("=== Differential Lockstep Suite (Henge Reference JIT vs Zero-JIT Interpreter) ===\n");
    size_t ncases = sizeof cases / sizeof cases[0];
    for (size_t i = 0; i < ncases; i++) {
        const LockstepCase *tc = &cases[i];
        /* Run 2 seeds per case (NZCV=0 and NZCV=0xa0000000), and test both hv_interp_run and hv_interp_step on seed 0. */
        for (int seed_i = 0; seed_i < 2; seed_i++) {
            static HvCpu seed, c_jit, c_int;
            uint64_t seed_val = (uint64_t)(i * 17 + (size_t)seed_i + 1);
            seed_ram(jit_data, 65536, seed_val);
            memcpy(int_data, jit_data, 65536);
            seed_ram(jit_stack, 65536, seed_val + 999);
            memcpy(int_stack, jit_stack, 65536);
            memset(&mmio_jit, 0, sizeof mmio_jit);
            memset(&mmio_int, 0, sizeof mmio_int);
            seed_ram(mmio_jit.regs, sizeof mmio_jit.regs, seed_val + 333);
            memcpy(mmio_int.regs, mmio_jit.regs, sizeof mmio_int.regs);

            uint64_t x0_arg = tc->use_mmio ? MMIO_PA : DATA_PA;
            seed_state(&seed, seed_val, STACK_PA + 32768, x0_arg);
            /* For EL0 tests involving DC ZVA, enable SCTLR_EL1.DZE (bit 14). */
            uint64_t start_pc = (uint64_t)(uintptr_t)tc->start;
            uint64_t end_pc = (uint64_t)(uintptr_t)tc->end;

            init_cpu_from_seed(&c_jit, &m_jit, &seed, start_pc, tc->el0);
            init_cpu_from_seed(&c_int, &m_int, &seed, start_pc, tc->el0);
            if (tc->el0) {
                c_jit.sctlr_el1 |= (1ull << 14);
                c_int.sctlr_el1 |= (1ull << 14);
            }

            m_jit.stop_pc = end_pc;
            m_int.stop_pc = end_pc;

            int r_jit = hv_run(&c_jit);
            uint64_t steps = 0;
            int r_int_ok = 1;
            if (seed_i == 0) {
                steps = hv_interp_run(&c_int, 200000, NULL);
                r_int_ok = (c_int.exit_reason == HV_EXIT_HALT);
            } else {
                while (c_int.pc != end_pc && steps < 200000) {
                    int rc = hv_interp_step(&c_int);
                    steps++;
                    if (rc != 0 && rc != HV_EXIT_EXCEPTION) {
                        r_int_ok = 0;
                        break;
                    }
                }
                if (c_int.pc != end_pc) r_int_ok = 0;
            }

            char label[96];
            snprintf(label, sizeof label, "%-11s seed %d (%s)", tc->name, seed_i, seed_i == 0 ? "run" : "step");
            int ok = (r_jit == HV_EXIT_HALT && r_int_ok);
            if (!ok) {
                printf("  [ERR] %s: jit_rc=%d jit_pc=%llx int_ok=%d int_reason=%u int_pc=%llx steps=%llu\n",
                       label, r_jit, (unsigned long long)c_jit.pc, r_int_ok, c_int.exit_reason,
                       (unsigned long long)c_int.pc, (unsigned long long)steps);
            } else {
                int diffs = compare_full_state(label, &c_jit, &c_int,
                                               jit_data, int_data, 65536,
                                               jit_stack, int_stack, 65536);
                if (tc->use_mmio && (mmio_jit.ops != mmio_int.ops ||
                                     memcmp(mmio_jit.regs, mmio_int.regs, sizeof mmio_jit.regs) != 0)) {
                    printf("  [DIFF] %s: MMIO state mismatch (ops %u vs %u)\n", label, mmio_jit.ops, mmio_int.ops);
                    diffs++;
                }
                ok = (diffs == 0);
            }
            record_result(label, ok);
        }
    }

    run_mmu_lockstep_test(&m_jit, &m_int, jit_data, int_data, jit_stack, int_stack);
    run_api_tests(&m_int, int_data, int_stack);
    run_mips_benchmark(&m_jit, &m_int, jit_data, int_data, DATA_PA, STACK_PA);

    printf("\nSummary: %d passed, %d failed\n", passed_tests, failed_tests);
    free(jit_data);
    free(int_data);
    free(jit_stack);
    free(int_stack);
    hv_machine_free(&m_jit);
    hv_machine_free(&m_int);
    return failed_tests != 0;
}
