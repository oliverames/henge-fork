/* Standalone verification, SMC hash-mismatch, expansion-ratio, and speed benchmark
   suite for Henge's zero-JIT, zero-patching offline AOT compiler & runtime loader. */

#include <inttypes.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "aot.h"
#include "cpu.h"
#include "dispatch.h"
#include "machine.h"

/* ---- Compact ARM64 guest assembler helpers ---- */

#define CODE_BASE   0x100000000ull
#define DATA_BASE   0x100020000ull
#define DATA_SIZE   (128u * 1024u) /* 128 KB: [0x100020000, 0x100040000) */
#define STACK_TOP   (DATA_BASE + DATA_SIZE - 4096u)
#define HI_RAM_BASE 0x10000000000ull /* 1 TB: >= 64 GB (outside win1 --win-bits=36!) */
#define HI_RAM_SIZE (32u * 1024u)
#define STOP_PC     0x1000ff000ull   /* external stop PC outside AOT module */
#define NUM_PAGES   4u
#define CODE_BYTES  (NUM_PAGES * HV_AOT_PAGE_SIZE)

/* Encodings for guest test generation */
static inline uint32_t g_nop(void) { return 0xd503201fu; }
static inline uint32_t g_ret(void) { return 0xd65f03c0u; }
static inline uint32_t g_br(int rn) { return 0xd61f0000u | ((uint32_t)rn << 5); }
static inline uint32_t g_blr(int rn) { return 0xd63f0000u | ((uint32_t)rn << 5); }
static inline uint32_t g_b(int64_t off_words) { return 0x14000000u | ((uint32_t)off_words & 0x3ffffffu); }
static inline uint32_t g_bl(int64_t off_words) { return 0x94000000u | ((uint32_t)off_words & 0x3ffffffu); }
static inline uint32_t g_bcond(uint32_t cond, int64_t off_words) {
    return 0x54000000u | (((uint32_t)off_words & 0x7ffffu) << 5) | (cond & 0xfu);
}
static inline uint32_t g_cbz(int rt, int64_t off_words) {
    return 0xb4000000u | (((uint32_t)off_words & 0x7ffffu) << 5) | (uint32_t)rt;
}
static inline uint32_t g_cbnz(int rt, int64_t off_words) {
    return 0xb5000000u | (((uint32_t)off_words & 0x7ffffu) << 5) | (uint32_t)rt;
}
static inline uint32_t g_tbz(int rt, uint32_t bit, int64_t off_words) {
    return 0x36000000u | ((bit >> 5) << 31) | ((bit & 31u) << 19) | (((uint32_t)off_words & 0x3fffu) << 5) | (uint32_t)rt;
}
static inline uint32_t g_tbnz(int rt, uint32_t bit, int64_t off_words) {
    return 0x37000000u | ((bit >> 5) << 31) | ((bit & 31u) << 19) | (((uint32_t)off_words & 0x3fffu) << 5) | (uint32_t)rt;
}
static inline uint32_t g_movz(int rd, uint16_t imm, uint32_t hw) {
    return 0xd2800000u | (hw << 21) | ((uint32_t)imm << 5) | (uint32_t)rd;
}
static inline uint32_t g_movk(int rd, uint16_t imm, uint32_t hw) {
    return 0xf2800000u | (hw << 21) | ((uint32_t)imm << 5) | (uint32_t)rd;
}
static inline uint32_t g_mov_reg(int rd, int rm) { return 0xaa0003e0u | ((uint32_t)rm << 16) | (uint32_t)rd; }
static inline uint32_t g_add_imm(int rd, int rn, uint32_t imm12) {
    return 0x91000000u | ((imm12 & 0xfffu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t g_sub_imm(int rd, int rn, uint32_t imm12) {
    return 0xd1000000u | ((imm12 & 0xfffu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t g_subs_imm(int rd, int rn, uint32_t imm12) {
    return 0xf1000000u | ((imm12 & 0xfffu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t g_adds_reg(int rd, int rn, int rm) {
    return 0xab000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t g_add_reg(int rd, int rn, int rm) {
    return 0x8b000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t g_sub_reg(int rd, int rn, int rm) {
    return 0xcb000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t g_eor_reg(int rd, int rn, int rm) {
    return 0xca000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t g_eor_lsr(int rd, int rn, int rm, uint32_t sh) {
    return 0xca400000u | ((uint32_t)rm << 16) | ((sh & 63u) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t g_madd(int rd, int rn, int rm, int ra) {
    return 0x9b000000u | ((uint32_t)rm << 16) | ((uint32_t)ra << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t g_csel(int rd, int rn, int rm, uint32_t cond) {
    return 0x9a800000u | ((uint32_t)rm << 16) | ((cond & 0xfu) << 12) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t g_adr(int rd, int64_t byte_off) {
    uint64_t u = (uint64_t)byte_off;
    return 0x10000000u | ((uint32_t)(u & 3u) << 29) | ((uint32_t)((u >> 2) & 0x7ffffu) << 5) | (uint32_t)rd;
}
static inline uint32_t g_adrp(int rd, int64_t page_off) {
    uint64_t u = (uint64_t)page_off;
    return 0x90000000u | ((uint32_t)(u & 3u) << 29) | ((uint32_t)((u >> 2) & 0x7ffffu) << 5) | (uint32_t)rd;
}
static inline uint32_t g_ldr_x(int rt, int rn, uint32_t off_bytes) {
    return 0xf9400000u | ((off_bytes / 8u) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_str_x(int rt, int rn, uint32_t off_bytes) {
    return 0xf9000000u | ((off_bytes / 8u) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_ldr_x_post(int rt, int rn, int32_t imm9) {
    return 0xf8400400u | (((uint32_t)imm9 & 0x1ffu) << 12) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_str_x_post(int rt, int rn, int32_t imm9) {
    return 0xf8000400u | (((uint32_t)imm9 & 0x1ffu) << 12) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_ldr_x_reg(int rt, int rn, int rm, int scale) {
    return 0xf8606800u | ((uint32_t)rm << 16) | ((scale ? 1u : 0u) << 12) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_str_x_reg(int rt, int rn, int rm, int scale) {
    return 0xf8206800u | ((uint32_t)rm << 16) | ((scale ? 1u : 0u) << 12) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_ldrb(int rt, int rn, uint32_t off) {
    return 0x39400000u | ((off & 0xfffu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_strb(int rt, int rn, uint32_t off) {
    return 0x39000000u | ((off & 0xfffu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_ldrsb_x(int rt, int rn, uint32_t off) {
    return 0x39800000u | ((off & 0xfffu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_ldrh(int rt, int rn, uint32_t off) {
    return 0x79400000u | (((off / 2u) & 0xfffu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_strh(int rt, int rn, uint32_t off) {
    return 0x79000000u | (((off / 2u) & 0xfffu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_ldrsw(int rt, int rn, uint32_t off) {
    return 0xb9800000u | (((off / 4u) & 0xfffu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_str_w(int rt, int rn, uint32_t off) {
    return 0xb9000000u | (((off / 4u) & 0xfffu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_stp_x_pre(int t1, int t2, int rn, int32_t off_bytes) {
    return 0xa9800000u | (((uint32_t)(off_bytes / 8) & 0x7fu) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)rn << 5) | (uint32_t)t1;
}
static inline uint32_t g_ldp_x_post(int t1, int t2, int rn, int32_t off_bytes) {
    return 0xa8c00000u | (((uint32_t)(off_bytes / 8) & 0x7fu) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)rn << 5) | (uint32_t)t1;
}
static inline uint32_t g_stp_x(int t1, int t2, int rn, int32_t off_bytes) {
    return 0xa9000000u | (((uint32_t)(off_bytes / 8) & 0x7fu) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)rn << 5) | (uint32_t)t1;
}
static inline uint32_t g_ldp_x(int t1, int t2, int rn, int32_t off_bytes) {
    return 0xa9400000u | (((uint32_t)(off_bytes / 8) & 0x7fu) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)rn << 5) | (uint32_t)t1;
}
static inline uint32_t g_ldar_x(int rt, int rn) { return 0xc8dffc00u | ((uint32_t)rn << 5) | (uint32_t)rt; }
static inline uint32_t g_stlr_x(int rt, int rn) { return 0xc89ffc00u | ((uint32_t)rn << 5) | (uint32_t)rt; }
static inline uint32_t g_ldaddal_x(int rs, int rt, int rn) {
    return 0xf8e00000u | ((uint32_t)rs << 16) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_casal_x(int rs, int rt, int rn) {
    return 0xc8e0fc00u | ((uint32_t)rs << 16) | ((uint32_t)rn << 5) | (uint32_t)rt;
}
static inline uint32_t g_ldr_q(int qt, int rn, uint32_t off_bytes) {
    return 0x3dc00000u | ((off_bytes / 16u) << 10) | ((uint32_t)rn << 5) | (uint32_t)qt;
}
static inline uint32_t g_str_q(int qt, int rn, uint32_t off_bytes) {
    return 0x3d800000u | ((off_bytes / 16u) << 10) | ((uint32_t)rn << 5) | (uint32_t)qt;
}
static inline uint32_t g_stp_q(int q1, int q2, int rn, int32_t off_bytes) {
    return 0xad000000u | (((uint32_t)(off_bytes / 16) & 0x7fu) << 15) | ((uint32_t)q2 << 10) | ((uint32_t)rn << 5) | (uint32_t)q1;
}
static inline uint32_t g_ldp_q(int q1, int q2, int rn, int32_t off_bytes) {
    return 0xad400000u | (((uint32_t)(off_bytes / 16) & 0x7fu) << 15) | ((uint32_t)q2 << 10) | ((uint32_t)rn << 5) | (uint32_t)q1;
}
static inline uint32_t g_add_4s(int vd, int vn, int vm) {
    return 0x4ea08400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t g_mul_4s(int vd, int vn, int vm) {
    return 0x4ea09c00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t g_eor_16b(int vd, int vn, int vm) {
    return 0x6e201c00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t g_fadd_2d(int vd, int vn, int vm) {
    return 0x4e60d400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t g_fmul_2d(int vd, int vn, int vm) {
    return 0x6e60dc00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd;
}
static inline uint32_t g_fmadd_d(int dd, int dn, int dm, int da) {
    return 0x1f400000u | ((uint32_t)dm << 16) | ((uint32_t)da << 10) | ((uint32_t)dn << 5) | (uint32_t)dd;
}

typedef struct CodeBuilder {
    uint32_t *buf;     /* CODE_BYTES / 4 words */
    uint32_t pos;      /* current word offset from CODE_BASE */
} CodeBuilder;

static void cb_seek_page(CodeBuilder *cb, uint32_t page, uint32_t word_in_page) {
    cb->pos = page * HV_AOT_PAGE_INSNS + word_in_page;
}

static uint64_t cb_va(const CodeBuilder *cb) {
    return CODE_BASE + (uint64_t)cb->pos * 4ull;
}

static void cb_emit(CodeBuilder *cb, uint32_t w) {
    cb->buf[cb->pos++] = w;
}

static void cb_mov64(CodeBuilder *cb, int rd, uint64_t val) {
    cb_emit(cb, g_movz(rd, (uint16_t)(val & 0xffffu), 0));
    if ((val >> 16) & 0xffffu) cb_emit(cb, g_movk(rd, (uint16_t)((val >> 16) & 0xffffu), 1));
    if ((val >> 32) & 0xffffu) cb_emit(cb, g_movk(rd, (uint16_t)((val >> 32) & 0xffffu), 2));
    if ((val >> 48) & 0xffffu) cb_emit(cb, g_movk(rd, (uint16_t)((val >> 48) & 0xffffu), 3));
}

typedef struct GuestEntryPoints {
    uint64_t arith_stolen_loop;
    uint64_t cross_page_calls;
    uint64_t mem_torture;
    uint64_t simd_fp;
    uint64_t indirect_dispatch;
    uint64_t bench_alu_branch;
    uint64_t bench_mem_stream;
    uint64_t bench_indirect;
} GuestEntryPoints;

/* Build a realistic 4-page ARM64 guest binary image exercising every feature. */
static void build_guest_image(uint32_t *code_buf, GuestEntryPoints *ep) {
    for (uint32_t i = 0; i < CODE_BYTES / 4u; i++) code_buf[i] = g_nop();
    CodeBuilder cb = { .buf = code_buf, .pos = 0 };

    /* ---- Callees placed across Pages 1, 2, 3 ---- */
    cb_seek_page(&cb, 1, 0);
    uint64_t fn_p1_add = cb_va(&cb);
    cb_emit(&cb, g_add_reg(0, 0, 1));
    cb_emit(&cb, g_eor_lsr(0, 0, 0, 7));
    cb_emit(&cb, g_add_imm(0, 0, 13));
    cb_emit(&cb, g_ret());

    cb_seek_page(&cb, 2, 0);
    uint64_t fn_p2_mix = cb_va(&cb);
    cb_emit(&cb, g_stp_x_pre(29, 30, 31, -32));
    cb_emit(&cb, g_mov_reg(29, 31)); /* note: mov from sp uses add, use g_add_imm(29,31,0) */
    cb.pos--;
    cb_emit(&cb, g_add_imm(29, 31, 0));
    cb_emit(&cb, g_str_x(19, 29, 16));
    cb_emit(&cb, g_mov_reg(19, 0));
    cb_emit(&cb, g_bl(((int64_t)fn_p1_add - (int64_t)cb_va(&cb)) / 4));
    cb_emit(&cb, g_add_reg(0, 0, 19));
    cb_emit(&cb, g_ldr_x(19, 29, 16));
    cb_emit(&cb, g_ldp_x_post(29, 30, 31, 32));
    cb_emit(&cb, g_ret());

    cb_seek_page(&cb, 3, 0);
    uint64_t fn_p3_leaf = cb_va(&cb);
    cb_emit(&cb, g_madd(0, 0, 1, 2));
    cb_emit(&cb, g_eor_reg(0, 0, 12)); /* touches stolen x12 */
    cb_emit(&cb, g_add_imm(12, 12, 5));
    cb_emit(&cb, g_ret());

    cb_seek_page(&cb, 3, 32);
    uint64_t fn_p3_xor = cb_va(&cb);
    cb_emit(&cb, g_eor_reg(0, 0, 1));
    cb_emit(&cb, g_add_imm(0, 0, 0x77));
    cb_emit(&cb, g_ret());

    /* ---- Page 0: Test 1 (arith_stolen_loop) ---- */
    cb_seek_page(&cb, 0, 0);
    ep->arith_stolen_loop = cb_va(&cb);
    cb_emit(&cb, g_movz(12, 0x1234, 0));       /* stolen x12 */
    cb_emit(&cb, g_movk(12, 0x5678, 1));
    cb_emit(&cb, g_movz(13, 0x9abc, 0));       /* stolen x13 */
    cb_emit(&cb, g_movz(14, 0xdef0, 0));       /* stolen x14 */
    cb_emit(&cb, g_movz(15, 0x4242, 0));       /* stolen x15 */
    cb_emit(&cb, g_movz(18, 0x1337, 0));       /* stolen x18 */
    cb_emit(&cb, g_movz(5, 256, 0));           /* loop counter */
    cb_emit(&cb, g_adr(6, 16));                /* ADR test */
    cb_emit(&cb, g_adrp(7, 1));                /* ADRP test (+1 page) */
    uint32_t t1_loop = cb.pos;
    cb_emit(&cb, g_adds_reg(12, 12, 13));      /* stolen + stolen -> stolen, sets NZCV */
    cb_emit(&cb, g_madd(14, 14, 15, 12));      /* 4 stolen regs in one MADD! */
    cb_emit(&cb, g_eor_reg(18, 18, 14));
    cb_emit(&cb, g_add_reg(0, 0, 18));
    cb_emit(&cb, g_tbz(5, 0, 3));              /* forward TBZ */
    cb_emit(&cb, g_add_imm(1, 1, 7));
    cb_emit(&cb, g_b(2));                      /* forward B */
    cb_emit(&cb, g_sub_reg(1, 1, 15));
    cb_emit(&cb, g_tbnz(5, 1, 2));             /* forward TBNZ */
    cb_emit(&cb, g_add_imm(1, 1, 11));
    cb_emit(&cb, g_cbz(5, 2));                 /* forward CBZ */
    cb_emit(&cb, g_sub_imm(1, 1, 1));
    cb_emit(&cb, g_csel(2, 0, 1, 0));          /* CSEL eq */
    cb_emit(&cb, g_subs_imm(5, 5, 1));
    cb_emit(&cb, g_bcond(1, (int64_t)t1_loop - (int64_t)cb.pos)); /* b.ne backward */
    cb_emit(&cb, g_add_reg(0, 0, 6));
    cb_emit(&cb, g_add_reg(0, 0, 7));
    cb_emit(&cb, g_ret());

    /* ---- Page 0: Test 2 (cross_page_calls) ---- */
    cb_seek_page(&cb, 0, 128);
    ep->cross_page_calls = cb_va(&cb);
    cb_emit(&cb, g_stp_x_pre(29, 30, 31, -32));
    cb_emit(&cb, g_add_imm(29, 31, 0));
    cb_emit(&cb, g_movz(20, 40, 0));
    cb_emit(&cb, g_movz(12, 99, 0));
    uint32_t t2_loop = cb.pos;
    cb_emit(&cb, g_bl(((int64_t)fn_p2_mix - (int64_t)cb_va(&cb)) / 4));  /* Page 0 -> Page 2 -> Page 1 -> Page 0 */
    cb_emit(&cb, g_bl(((int64_t)fn_p3_leaf - (int64_t)cb_va(&cb)) / 4)); /* Page 0 -> Page 3 -> Page 0 */
    cb_emit(&cb, g_subs_imm(20, 20, 1));
    cb_emit(&cb, g_cbnz(20, (int64_t)t2_loop - (int64_t)cb.pos));
    cb_emit(&cb, g_ldp_x_post(29, 30, 31, 32));
    cb_emit(&cb, g_ret());

    /* ---- Page 1: Test 3 (mem_torture) ---- */
    cb_seek_page(&cb, 1, 64);
    ep->mem_torture = cb_va(&cb);
    cb_emit(&cb, g_stp_x_pre(29, 30, 31, -48));
    cb_emit(&cb, g_add_imm(29, 31, 0));
    cb_mov64(&cb, 19, DATA_BASE);
    /* Write 64 qwords with post-index store, read back with offset, reg-index, pair, byte/half/word/signed */
    cb_emit(&cb, g_mov_reg(20, 19));
    cb_emit(&cb, g_movz(21, 64, 0));
    cb_emit(&cb, g_movz(22, 0x101, 0));
    uint32_t m_fill = cb.pos;
    cb_emit(&cb, g_str_x_post(22, 20, 8));
    cb_emit(&cb, g_add_imm(22, 22, 0x37));
    cb_emit(&cb, g_eor_lsr(22, 22, 21, 1));
    cb_emit(&cb, g_subs_imm(21, 21, 1));
    cb_emit(&cb, g_bcond(1, (int64_t)m_fill - (int64_t)cb.pos));

    /* Consecutive loads off proven base x19 (exercises win1 base proof 1-2 word hot path!) */
    cb_emit(&cb, g_ldr_x(0, 19, 0));
    cb_emit(&cb, g_ldr_x(1, 19, 8));
    cb_emit(&cb, g_ldr_x(2, 19, 16));
    cb_emit(&cb, g_ldr_x(3, 19, 24));
    cb_emit(&cb, g_mov_reg(20, 19));
    cb_emit(&cb, g_ldr_x_post(27, 20, 8));
    cb_emit(&cb, g_add_reg(3, 3, 27));
    cb_emit(&cb, g_ldp_x(4, 5, 19, 32));
    cb_emit(&cb, g_stp_x(2, 3, 19, 256));
    /* Stolen register load/store & pair */
    cb_emit(&cb, g_movz(12, 0xaa55, 0));
    cb_emit(&cb, g_movz(18, 0x55aa, 0));
    cb_emit(&cb, g_str_x(12, 19, 272));
    cb_emit(&cb, g_str_x(18, 19, 280));
    cb_emit(&cb, g_ldr_x(15, 19, 272));
    cb_emit(&cb, g_ldp_x(14, 13, 19, 272));
    /* Byte, signed byte, halfword, word, signed word */
    cb_emit(&cb, g_movz(6, 0xfe, 0));
    cb_emit(&cb, g_strb(6, 19, 600));
    cb_emit(&cb, g_ldrb(7, 19, 600));
    cb_emit(&cb, g_ldrsb_x(8, 19, 600));
    cb_emit(&cb, g_movz(6, 0x9234, 0));
    cb_emit(&cb, g_strh(6, 19, 602));
    cb_emit(&cb, g_ldrh(9, 19, 602));
    cb_emit(&cb, g_movz(6, 0xdead, 0));
    cb_emit(&cb, g_movk(6, 0x8000, 1));
    cb_emit(&cb, g_str_w(6, 19, 604));
    cb_emit(&cb, g_ldrsw(10, 19, 604));
    /* Register-offset load/store */
    cb_emit(&cb, g_movz(11, 7, 0));
    cb_emit(&cb, g_ldr_x_reg(6, 19, 11, 1));
    cb_emit(&cb, g_str_x_reg(6, 19, 11, 1));
    /* Ordered & atomic: STLR, LDAR, LDADDAL, CASAL */
    cb_emit(&cb, g_add_imm(20, 19, 640));
    cb_emit(&cb, g_movz(21, 100, 0));
    cb_emit(&cb, g_stlr_x(21, 20));
    cb_emit(&cb, g_ldar_x(22, 20));
    cb_emit(&cb, g_movz(23, 25, 0));
    cb_emit(&cb, g_ldaddal_x(23, 24, 20));
    cb_emit(&cb, g_movz(25, 125, 0));
    cb_emit(&cb, g_movz(26, 777, 0));
    cb_emit(&cb, g_casal_x(25, 26, 20));
    /* 16 KB page-crossing 16-byte STP/LDP at DATA_BASE + 0x3ff8 (8-byte aligned for MMU-off Device mem)! */
    cb_mov64(&cb, 20, DATA_BASE + 0x3ff8u);
    cb_mov64(&cb, 21, 0x0123456789abcdefull);
    cb_mov64(&cb, 22, 0x13579bdf2468ace0ull);
    cb_emit(&cb, g_stp_x(21, 22, 20, 0));
    cb_emit(&cb, g_ldp_x(27, 28, 20, 0));
    cb_emit(&cb, g_eor_reg(22, 27, 28));
    /* Out-of-window (>= 64 GB, at HI_RAM_BASE = 1 TB) store & load (exercises win1 cold fallback!) */
    cb_mov64(&cb, 23, HI_RAM_BASE + 64u);
    cb_mov64(&cb, 24, 0xfedcba9876543210ull);
    cb_emit(&cb, g_str_x(24, 23, 0));
    cb_emit(&cb, g_ldr_x(25, 23, 0));
    cb_emit(&cb, g_eor_reg(0, 22, 25));
    cb_emit(&cb, g_add_reg(0, 0, 8));
    cb_emit(&cb, g_add_reg(0, 0, 10));
    cb_emit(&cb, g_ldp_x_post(29, 30, 31, 48));
    cb_emit(&cb, g_ret());

    /* ---- Page 2: Test 4 (simd_fp) ---- */
    cb_seek_page(&cb, 2, 64);
    ep->simd_fp = cb_va(&cb);
    cb_mov64(&cb, 19, DATA_BASE + 4096u);
    cb_emit(&cb, g_stp_q(0, 1, 19, 0));
    cb_emit(&cb, g_stp_q(2, 3, 19, 32));
    cb_emit(&cb, g_ldp_q(4, 5, 19, 0));
    cb_emit(&cb, g_movz(20, 32, 0));
    uint32_t fp_loop = cb.pos;
    cb_emit(&cb, g_add_4s(4, 4, 5));
    cb_emit(&cb, g_mul_4s(6, 4, 2));
    cb_emit(&cb, g_eor_16b(7, 6, 3));
    cb_emit(&cb, g_fadd_2d(8, 8, 9));
    cb_emit(&cb, g_fmul_2d(10, 10, 11));
    cb_emit(&cb, g_fmadd_d(12, 8, 9, 10));
    cb_emit(&cb, g_subs_imm(20, 20, 1));
    cb_emit(&cb, g_bcond(1, (int64_t)fp_loop - (int64_t)cb.pos));
    cb_emit(&cb, g_str_q(4, 19, 64));
    cb_emit(&cb, g_str_q(7, 19, 80));
    cb_emit(&cb, g_str_q(12, 19, 96));
    cb_emit(&cb, g_ldr_q(15, 19, 64));
    cb_emit(&cb, g_ldr_q(16, 19, 80));
    cb_emit(&cb, g_ret());

    /* ---- Page 3: Test 5 (indirect_dispatch) ---- */
    cb_seek_page(&cb, 3, 64);
    ep->indirect_dispatch = cb_va(&cb);
    cb_emit(&cb, g_stp_x_pre(29, 30, 31, -48));
    cb_emit(&cb, g_add_imm(29, 31, 0));
    cb_mov64(&cb, 19, DATA_BASE + 8192u); /* 4-entry function pointer table in guest RAM */
    cb_mov64(&cb, 20, fn_p1_add);  cb_emit(&cb, g_str_x(20, 19, 0));
    cb_mov64(&cb, 20, fn_p2_mix);  cb_emit(&cb, g_str_x(20, 19, 8));
    cb_mov64(&cb, 20, fn_p3_leaf); cb_emit(&cb, g_str_x(20, 19, 16));
    cb_mov64(&cb, 20, fn_p3_xor);  cb_emit(&cb, g_str_x(20, 19, 24));
    cb_emit(&cb, g_movz(21, 64, 0));
    cb_emit(&cb, g_movz(12, 7, 0));
    uint32_t ind_loop = cb.pos;
    cb_emit(&cb, 0x92400400u | (21u << 5) | 22u); /* and x22, x21, #3 */
    cb_emit(&cb, g_ldr_x_reg(23, 19, 22, 1));     /* x23 = table[i & 3] */
    cb_emit(&cb, g_blr(23));                      /* indirect BLR -> RET! */
    cb_emit(&cb, g_subs_imm(21, 21, 1));
    cb_emit(&cb, g_bcond(1, (int64_t)ind_loop - (int64_t)cb.pos));
    /* Also test tail BR to fn_p1_add */
    cb_mov64(&cb, 23, fn_p1_add);
    cb_emit(&cb, g_ldp_x_post(29, 30, 31, 48));
    cb_emit(&cb, g_br(23));

    /* ---- Page 3: Benchmark 1 (bench_alu_branch: 2,000,000 iters + cross-page BL/RET) ---- */
    cb_seek_page(&cb, 3, 256);
    ep->bench_alu_branch = cb_va(&cb);
    cb_emit(&cb, g_stp_x_pre(29, 30, 31, -32));
    cb_emit(&cb, g_add_imm(29, 31, 0));
    cb_mov64(&cb, 20, 2000000ull);
    cb_emit(&cb, g_movz(0, 1, 0));
    cb_emit(&cb, g_movz(1, 3, 0));
    uint32_t b1_loop = cb.pos;
    cb_emit(&cb, g_add_reg(0, 0, 1));
    cb_emit(&cb, g_eor_lsr(0, 0, 0, 5));
    cb_emit(&cb, g_tbz(20, 0, 2));
    cb_emit(&cb, g_add_imm(1, 1, 7));
    cb_emit(&cb, g_bl(((int64_t)fn_p1_add - (int64_t)cb_va(&cb)) / 4));
    cb_emit(&cb, g_subs_imm(20, 20, 1));
    cb_emit(&cb, g_bcond(1, (int64_t)b1_loop - (int64_t)cb.pos));
    cb_emit(&cb, g_ldp_x_post(29, 30, 31, 32));
    cb_emit(&cb, g_ret());

    /* ---- Page 3: Benchmark 2 (bench_mem_stream: 200,000 iters x 8 loads + 4 stores on proven base) ---- */
    cb_seek_page(&cb, 3, 384);
    ep->bench_mem_stream = cb_va(&cb);
    cb_mov64(&cb, 19, DATA_BASE + 16384u);
    cb_mov64(&cb, 20, 200000ull);
    cb_emit(&cb, g_movz(0, 0, 0));
    uint32_t b2_loop = cb.pos;
    /* 8 consecutive loads + 4 stores off x19 -> exercises win1 1-2 word hot path vs swtlb vs JIT! */
    cb_emit(&cb, g_ldr_x(1, 19, 0));
    cb_emit(&cb, g_ldr_x(2, 19, 8));
    cb_emit(&cb, g_ldr_x(3, 19, 16));
    cb_emit(&cb, g_ldr_x(4, 19, 24));
    cb_emit(&cb, g_ldr_x(5, 19, 32));
    cb_emit(&cb, g_ldr_x(6, 19, 40));
    cb_emit(&cb, g_ldr_x(7, 19, 48));
    cb_emit(&cb, g_ldr_x(8, 19, 56));
    cb_emit(&cb, g_add_reg(1, 1, 2));
    cb_emit(&cb, g_add_reg(3, 3, 4));
    cb_emit(&cb, g_add_reg(5, 5, 6));
    cb_emit(&cb, g_add_reg(7, 7, 8));
    cb_emit(&cb, g_add_reg(0, 0, 1));
    cb_emit(&cb, g_add_reg(0, 0, 3));
    cb_emit(&cb, g_str_x(1, 19, 64));
    cb_emit(&cb, g_str_x(3, 19, 72));
    cb_emit(&cb, g_str_x(5, 19, 80));
    cb_emit(&cb, g_str_x(7, 19, 88));
    cb_emit(&cb, g_subs_imm(20, 20, 1));
    cb_emit(&cb, g_bcond(1, (int64_t)b2_loop - (int64_t)cb.pos));
    cb_emit(&cb, g_ret());

    /* ---- Page 3: Benchmark 3 (bench_indirect: 200,000 iters of BLR + RET) ---- */
    cb_seek_page(&cb, 3, 512);
    ep->bench_indirect = cb_va(&cb);
    cb_emit(&cb, g_stp_x_pre(29, 30, 31, -32));
    cb_emit(&cb, g_add_imm(29, 31, 0));
    cb_mov64(&cb, 19, DATA_BASE + 8192u);
    cb_mov64(&cb, 20, fn_p1_add); cb_emit(&cb, g_str_x(20, 19, 0));
    cb_mov64(&cb, 20, fn_p3_xor); cb_emit(&cb, g_str_x(20, 19, 8));
    cb_mov64(&cb, 21, 200000ull);
    cb_emit(&cb, g_movz(0, 1, 0));
    cb_emit(&cb, g_movz(1, 5, 0));
    uint32_t b3_loop = cb.pos;
    cb_emit(&cb, 0x92400000u | (21u << 5) | 22u); /* and x22, x21, #1 */
    cb_emit(&cb, g_ldr_x_reg(23, 19, 22, 1));
    cb_emit(&cb, g_blr(23));
    cb_emit(&cb, g_subs_imm(21, 21, 1));
    cb_emit(&cb, g_bcond(1, (int64_t)b3_loop - (int64_t)cb.pos));
    cb_emit(&cb, g_ldp_x_post(29, 30, 31, 32));
    cb_emit(&cb, g_ret());
}

/* ---- Helpers for seeding, comparing, timing, and invoking build/henge_aot ---- */

static double now_ms(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1e6;
}

static void seed_state(HvCpu *cpu, uint64_t seed) {
    uint64_t s = seed * 0x9e3779b97f4a7c15ull + 1ull;
    for (int i = 0; i < 31; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        cpu->x[i] = s;
    }
    for (int i = 0; i < 32; i++) {
        /* Well-formed finite double-precision SIMD values so FP tests are deterministic. */
        double a = 1.0 + (double)((i + seed) % 17) * 0.25;
        double b = 0.5 + (double)((i * 3 + seed) % 13) * 0.125;
        uint64_t ua, ub;
        memcpy(&ua, &a, 8);
        memcpy(&ub, &b, 8);
        cpu->v[i] = ((__uint128_t)ub << 64) | ua;
    }
    cpu->x[30] = STOP_PC;
    cpu->sp = STACK_TOP;
    cpu->nzcv = 0;
    cpu->fpcr = 0;
    cpu->fpsr = 0;
}

static void seed_ram(uint8_t *data, size_t len, uint8_t *hi, size_t hi_len) {
    for (size_t i = 0; i < len; i += 8) {
        uint64_t v = 0x1122334455667788ull ^ (uint64_t)i * 0x9e3779b97f4a7c15ull;
        memcpy(data + i, &v, 8);
    }
    for (size_t i = 0; i < hi_len; i += 8) {
        uint64_t v = 0xaabbccddeeff0011ull ^ (uint64_t)i;
        memcpy(hi + i, &v, 8);
    }
}

static int compare_state(const char *label, const HvCpu *ref, const HvCpu *got,
                         const uint8_t *ref_data, const uint8_t *got_data, size_t data_len,
                         const uint8_t *ref_hi, const uint8_t *got_hi, size_t hi_len) {
    int diffs = 0;
    for (int i = 0; i < 31; i++) {
        if (ref->x[i] != got->x[i]) {
            printf("  MISMATCH %s: x%d ref=%016" PRIx64 " got=%016" PRIx64 "\n",
                   label, i, ref->x[i], got->x[i]);
            diffs++;
        }
    }
    if (ref->sp != got->sp) {
        printf("  MISMATCH %s: sp ref=%016" PRIx64 " got=%016" PRIx64 "\n", label, ref->sp, got->sp);
        diffs++;
    }
    if (ref->pc != got->pc) {
        printf("  MISMATCH %s: pc ref=%016" PRIx64 " got=%016" PRIx64 "\n", label, ref->pc, got->pc);
        diffs++;
    }
    if ((ref->nzcv ^ got->nzcv) & 0xf0000000u) {
        printf("  MISMATCH %s: nzcv ref=%08" PRIx64 " got=%08" PRIx64 "\n", label, ref->nzcv, got->nzcv);
        diffs++;
    }
    for (int i = 0; i < 32; i++) {
        if (ref->v[i] != got->v[i]) {
            printf("  MISMATCH %s: q%d ref=%016llx%016llx got=%016llx%016llx\n",
                   label, i, (unsigned long long)(ref->v[i] >> 64), (unsigned long long)ref->v[i],
                   (unsigned long long)(got->v[i] >> 64), (unsigned long long)got->v[i]);
            diffs++;
        }
    }
    if (ref->fpcr != got->fpcr || ref->fpsr != got->fpsr) {
        printf("  MISMATCH %s: fpcr/fpsr ref=%llx/%llx got=%llx/%llx\n", label,
               (unsigned long long)ref->fpcr, (unsigned long long)ref->fpsr,
               (unsigned long long)got->fpcr, (unsigned long long)got->fpsr);
        diffs++;
    }
    if (memcmp(ref_data, got_data, data_len) != 0) {
        for (size_t i = 0; i < data_len; i++) {
            if (ref_data[i] != got_data[i]) {
                printf("  MISMATCH %s: data[0x%zx] ref=%02x got=%02x\n", label, i, ref_data[i], got_data[i]);
                break;
            }
        }
        diffs++;
    }
    if (memcmp(ref_hi, got_hi, hi_len) != 0) {
        for (size_t i = 0; i < hi_len; i++) {
            if (ref_hi[i] != got_hi[i]) {
                printf("  MISMATCH %s: hi_ram[0x%zx] ref=%02x got=%02x\n", label, i, ref_hi[i], got_hi[i]);
                break;
            }
        }
        diffs++;
    }
    return diffs;
}

static int run_tool(char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        execvp(argv[0], argv);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}

static int verify_rx_only(const void *addr, const char *label) {
    vm_address_t region = (vm_address_t)(uintptr_t)addr;
    vm_size_t size = 0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t obj = MACH_PORT_NULL;
    kern_return_t kr = vm_region_64(mach_task_self(), &region, &size, VM_REGION_BASIC_INFO_64,
                                    (vm_region_info_t)&info, &count, &obj);
    if (obj != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), obj);
    if (kr != KERN_SUCCESS) {
        printf("  FAIL %s: vm_region_64 failed (%d)\n", label, kr);
        return 1;
    }
    int ok = (info.protection == (VM_PROT_READ | VM_PROT_EXECUTE));
    printf("  [%s] __TEXT protection=0x%x (want R-X=0x%x): %s\n",
           label, info.protection, VM_PROT_READ | VM_PROT_EXECUTE, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

static void setup_el0_cpu(HvCpu *cpu, HvMachine *m, const HvCpu *init, uint64_t entry_pc) {
    hv_cpu_reset(cpu, m);
    memcpy(cpu->x, init->x, sizeof cpu->x);
    memcpy(cpu->v, init->v, sizeof cpu->v);
    cpu->sp = init->sp;
    cpu->nzcv = init->nzcv;
    cpu->fpcr = init->fpcr;
    cpu->fpsr = init->fpsr;
    cpu->cpacr_el1 = 3u << 20;
    cpu->el = 0;
    cpu->spsel = 0;
    cpu->pc = entry_pc;
    m->stop_pc = STOP_PC;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int failed = 0;

    /* 1. Generate 4-page ARM64 guest binary image and write to build/test_aot_guest.bin */
    uint32_t *guest_code = aligned_alloc(HV_AOT_PAGE_SIZE, CODE_BYTES);
    uint8_t *ref_data = aligned_alloc(HV_AOT_PAGE_SIZE, DATA_SIZE);
    uint8_t *aot_data = aligned_alloc(HV_AOT_PAGE_SIZE, DATA_SIZE);
    uint8_t *ref_hi   = aligned_alloc(HV_AOT_PAGE_SIZE, HI_RAM_SIZE);
    uint8_t *aot_hi   = aligned_alloc(HV_AOT_PAGE_SIZE, HI_RAM_SIZE);
    if (!guest_code || !ref_data || !aot_data || !ref_hi || !aot_hi) {
        printf("aligned_alloc failed\n");
        return 1;
    }

    GuestEntryPoints ep;
    build_guest_image(guest_code, &ep);

    const char *bin_path   = "build/test_aot_guest.bin";
    const char *swtlb_path = "build/test_aot_swtlb.dylib";
    const char *win1_path  = "build/test_aot_win1.dylib";
    FILE *bf = fopen(bin_path, "wb");
    if (!bf || fwrite(guest_code, 1, CODE_BYTES, bf) != CODE_BYTES) {
        printf("failed to write %s\n", bin_path);
        return 1;
    }
    fclose(bf);

    /* 2. Compile guest image offline via build/henge_aot into signed RO .dylibs (swtlb & win1) */
    printf("=== Compiling 4-page guest image via build/henge_aot ===\n");
    char *cmd_swtlb[] = {
        "./build/henge_aot", "--input", (char *)bin_path, "--va", "0x100000000",
        "--flags", "el0", "--mem=swtlb", "--out-dylib", (char *)swtlb_path, "--stats", NULL
    };
    if (run_tool(cmd_swtlb) != 0) { printf("FAIL: henge_aot --mem=swtlb failed\n"); return 1; }

    char *cmd_win1[] = {
        "./build/henge_aot", "--input", (char *)bin_path, "--va", "0x100000000",
        "--flags", "el0", "--mem=win1", "--win-bits", "36", "--win2-shift", "36",
        "--out-dylib", (char *)win1_path, "--stats", NULL
    };
    if (run_tool(cmd_win1) != 0) { printf("FAIL: henge_aot --mem=win1 failed\n"); return 1; }

    /* 3. Set up Reference JIT machine vs Zero-JIT AOT machines */
    static HvMachine m_jit, m_swtlb, m_win1;
    if (hv_machine_init(&m_jit, 4u << 20) != 0) { printf("hv_machine_init failed\n"); return 1; }
    hv_machine_add_ram(&m_jit, CODE_BASE, CODE_BYTES, guest_code, 0);
    hv_machine_add_ram(&m_jit, DATA_BASE, DATA_SIZE, ref_data, 0);
    hv_machine_add_ram(&m_jit, HI_RAM_BASE, HI_RAM_SIZE, ref_hi, 0);

    if (hv_aot_machine_init_no_jit(&m_swtlb) != 0) { printf("no-jit init failed\n"); return 1; }
    hv_machine_add_ram(&m_swtlb, CODE_BASE, CODE_BYTES, guest_code, 0);
    hv_machine_add_ram(&m_swtlb, DATA_BASE, DATA_SIZE, aot_data, 0);
    hv_machine_add_ram(&m_swtlb, HI_RAM_BASE, HI_RAM_SIZE, aot_hi, 0);

    if (hv_aot_machine_init_no_jit(&m_win1) != 0) { printf("no-jit win1 init failed\n"); return 1; }
    hv_machine_add_ram(&m_win1, CODE_BASE, CODE_BYTES, guest_code, 0);
    hv_machine_add_ram(&m_win1, DATA_BASE, DATA_SIZE, aot_data, 0);
    hv_machine_add_ram(&m_win1, HI_RAM_BASE, HI_RAM_SIZE, aot_hi, 0);

    if (m_swtlb.jit.base != NULL || m_swtlb.jit.capacity != 0 ||
        m_win1.jit.base != NULL || m_win1.jit.capacity != 0) {
        printf("FAIL: AOT machine allocated a JIT region!\n");
        return 1;
    }

    static HvAotRuntime rt_swtlb, rt_win1;
    hv_aot_init(&rt_swtlb);
    hv_aot_init(&rt_win1);
    if (hv_aot_load_dylib(&rt_swtlb, swtlb_path) < 0) { printf("FAIL: load swtlb dylib\n"); return 1; }
    if (hv_aot_load_dylib(&rt_win1, win1_path) < 0) { printf("FAIL: load win1 dylib\n"); return 1; }

    printf("\n=== Verifying immutable R-X Mach-O mapping & zero JIT ===\n");
    failed += verify_rx_only(rt_swtlb.modules[0]->text_base, "AOT-SWTLB");
    failed += verify_rx_only(rt_win1.modules[0]->text_base,  "AOT-WIN1");
    printf("  [Zero-JIT] m_swtlb.jit.base=%p cap=%zu, m_win1.jit.base=%p cap=%zu: ok\n",
           (void *)m_swtlb.jit.base, m_swtlb.jit.capacity, (void *)m_win1.jit.base, m_win1.jit.capacity);

    /* Open Swing 1 hardware window for rt_win1 covering [CODE_BASE, CODE_BASE + 1 MB) */
    if (hv_aot_window_open(&rt_win1, CODE_BASE, 1u << 20) != 0) {
        printf("FAIL: hv_aot_window_open failed\n");
        return 1;
    }
    if (hv_aot_install_signal_handler(&rt_win1, &m_win1) != 0) {
        printf("FAIL: hv_aot_install_signal_handler failed\n");
        return 1;
    }

    /* 4. Bit-for-bit Correctness Suite: Reference JIT vs AOT-SWTLB vs AOT-WIN1 */
    struct { const char *name; uint64_t pc; } tests[] = {
        { "arith_stolen_loop", ep.arith_stolen_loop },
        { "cross_page_calls",  ep.cross_page_calls  },
        { "mem_torture",       ep.mem_torture       },
        { "simd_fp",           ep.simd_fp           },
        { "indirect_dispatch", ep.indirect_dispatch },
    };
    size_t ntests = sizeof tests / sizeof tests[0];

    printf("\n=== Correctness Suite (Bit-for-Bit Regs + SIMD + RAM vs Reference JIT) ===\n");
    for (size_t i = 0; i < ntests; i++) {
        static HvCpu init, cpu_ref, cpu_sw, cpu_w1;
        memset(&init, 0, sizeof init);
        seed_state(&init, (uint64_t)(i + 1) * 17u);

        /* Run Reference JIT */
        seed_ram(ref_data, DATA_SIZE, ref_hi, HI_RAM_SIZE);
        setup_el0_cpu(&cpu_ref, &m_jit, &init, tests[i].pc);
        int r_ref = hv_run(&cpu_ref);
        if (r_ref != HV_EXIT_HALT) {
            printf("  %-20s REF-JIT FAILED (reason=%d pc=%llx elr=%llx esr=%llx far=%llx)\n",
                   tests[i].name, r_ref, (unsigned long long)cpu_ref.pc,
                   (unsigned long long)cpu_ref.elr_el1, (unsigned long long)cpu_ref.esr_el1,
                   (unsigned long long)cpu_ref.far_el1);
            failed++;
            continue;
        }

        /* Run Zero-JIT AOT-SWTLB */
        seed_ram(aot_data, DATA_SIZE, aot_hi, HI_RAM_SIZE);
        setup_el0_cpu(&cpu_sw, &m_swtlb, &init, tests[i].pc);
        int r_sw = hv_aot_run(&rt_swtlb, &cpu_sw);
        int diff_sw = (r_sw != HV_EXIT_HALT) ? 1 :
            compare_state("SWTLB", &cpu_ref, &cpu_sw, ref_data, aot_data, DATA_SIZE, ref_hi, aot_hi, HI_RAM_SIZE);

        /* Run Zero-JIT AOT-WIN1 (with demand-mapped hardware window + SIGBUS cold fallback) */
        seed_ram(aot_data, DATA_SIZE, aot_hi, HI_RAM_SIZE);
        setup_el0_cpu(&cpu_w1, &m_win1, &init, tests[i].pc);
        hv_aot_window_attach_cpu(&rt_win1, &cpu_w1);
        int r_w1 = hv_aot_run(&rt_win1, &cpu_w1);
        int diff_w1 = (r_w1 != HV_EXIT_HALT) ? 1 :
            compare_state("WIN1", &cpu_ref, &cpu_w1, ref_data, aot_data, DATA_SIZE, ref_hi, aot_hi, HI_RAM_SIZE);

        printf("  %-20s SWTLB: %-4s (rc=%d) | WIN1: %-4s (rc=%d)\n",
               tests[i].name, diff_sw ? "FAIL" : "ok", r_sw, diff_w1 ? "FAIL" : "ok", r_w1);
        if (diff_sw || diff_w1) failed++;
    }

    /* 4b. Verify WIN1 SIGBUS -> 2-word cold stub fallback when detached (HV_AOT_DUMMY_WIN_BASE) */
    {
        static HvCpu init, cpu_ref, cpu_fb;
        memset(&init, 0, sizeof init);
        seed_state(&init, 555u);
        seed_ram(ref_data, DATA_SIZE, ref_hi, HI_RAM_SIZE);
        setup_el0_cpu(&cpu_ref, &m_jit, &init, ep.cross_page_calls);
        int r_ref = hv_run(&cpu_ref);

        uint64_t fb_before = rt_win1.stats.win_fallbacks;
        seed_ram(aot_data, DATA_SIZE, aot_hi, HI_RAM_SIZE);
        setup_el0_cpu(&cpu_fb, &m_win1, &init, ep.cross_page_calls);
        hv_aot_window_attach_cpu(NULL, &cpu_fb); /* forces HV_AOT_DUMMY_WIN_BASE -> SIGBUS -> 2-word cold stub! */
        int r_fb = hv_aot_run(&rt_win1, &cpu_fb);
        int diff_fb = (r_ref != HV_EXIT_HALT || r_fb != HV_EXIT_HALT) ? 1 :
            compare_state("WIN1-SIGBUS-FB", &cpu_ref, &cpu_fb, ref_data, aot_data, DATA_SIZE, ref_hi, aot_hi, HI_RAM_SIZE);
        int ok = (!diff_fb && rt_win1.stats.win_fallbacks > fb_before);
        printf("  %-20s SIGBUS->cold_stub fallback (fallbacks=%" PRIu64 "): %s\n",
               "win1_detached_fb", rt_win1.stats.win_fallbacks - fb_before, ok ? "ok" : "FAIL");
        if (!ok) failed++;
    }

    /* 4c. Verify cold WIN2 hardware window hit AND cold WIN2 SIGBUS fallback on HI_RAM_BASE (>= 64 GB) */
    {
        static HvCpu init, cpu_ref, cpu_w2, cpu_w2fb;
        memset(&init, 0, sizeof init);
        seed_state(&init, 777u);
        seed_ram(ref_data, DATA_SIZE, ref_hi, HI_RAM_SIZE);
        setup_el0_cpu(&cpu_ref, &m_jit, &init, ep.mem_torture);
        int r_ref = hv_run(&cpu_ref);

        seed_ram(aot_data, DATA_SIZE, aot_hi, HI_RAM_SIZE);
        setup_el0_cpu(&cpu_w2, &m_win1, &init, ep.mem_torture);
        hv_aot_window_attach_cpu(&rt_win1, &cpu_w2);
        cpu_w2.win2_tag = HI_RAM_BASE >> 36;
        cpu_w2.win2_base = (uint64_t)(uintptr_t)aot_hi - HI_RAM_BASE;
        uint64_t sm_before = rt_win1.stats.slow_mem_calls;
        int r_w2 = hv_aot_run(&rt_win1, &cpu_w2);
        int diff_w2 = (r_ref != HV_EXIT_HALT || r_w2 != HV_EXIT_HALT) ? 1 :
            compare_state("WIN2-HIT", &cpu_ref, &cpu_w2, ref_data, aot_data, DATA_SIZE, ref_hi, aot_hi, HI_RAM_SIZE);
        printf("  %-20s cold WIN2 direct hit (slow_mem=%" PRIu64 "): %s\n",
               "win2_direct_hit", rt_win1.stats.slow_mem_calls - sm_before, diff_w2 ? "FAIL" : "ok");
        if (diff_w2) failed++;

        uint64_t fb_before = rt_win1.stats.win_fallbacks;
        seed_ram(aot_data, DATA_SIZE, aot_hi, HI_RAM_SIZE);
        setup_el0_cpu(&cpu_w2fb, &m_win1, &init, ep.mem_torture);
        hv_aot_window_attach_cpu(&rt_win1, &cpu_w2fb);
        cpu_w2fb.win2_tag = HI_RAM_BASE >> 36;
        cpu_w2fb.win2_base = 0x0080000000000000ull; /* forces cold WIN2 SIGBUS -> hv_aot_fault_fallback -> cold stub! */
        int r_w2fb = hv_aot_run(&rt_win1, &cpu_w2fb);
        int diff_w2fb = (r_ref != HV_EXIT_HALT || r_w2fb != HV_EXIT_HALT) ? 1 :
            compare_state("WIN2-SIGBUS-FB", &cpu_ref, &cpu_w2fb, ref_data, aot_data, DATA_SIZE, ref_hi, aot_hi, HI_RAM_SIZE);
        int ok_fb = (!diff_w2fb && rt_win1.stats.win_fallbacks > fb_before);
        printf("  %-20s cold WIN2 SIGBUS->cold_stub (fallbacks=%" PRIu64 "): %s\n",
               "win2_sigbus_fb", rt_win1.stats.win_fallbacks - fb_before, ok_fb ? "ok" : "FAIL");
        if (!ok_fb) failed++;
    }

    /* 5. SMC / Hash-Mismatch Rejection & O(1) Verification Cache Test */
    printf("\n=== SMC / Hash-Mismatch Rejection & Hash Cache Test ===\n");
    {
        uint64_t hc_before = rt_swtlb.stats.hash_checks;
        uint64_t hit_before = rt_swtlb.stats.hash_cache_hits;
        void *e1 = hv_aot_lookup(&rt_swtlb, &m_swtlb, ep.arith_stolen_loop, ep.arith_stolen_loop, 0);
        void *e2 = hv_aot_lookup(&rt_swtlb, &m_swtlb, ep.arith_stolen_loop, ep.arith_stolen_loop, 0);
        int cache_ok = (e1 != NULL && e1 == e2 &&
                        rt_swtlb.stats.hash_checks == hc_before &&
                        rt_swtlb.stats.hash_cache_hits == hit_before + 2u);
        printf("  O(1) cached hash lookup (0 re-hashes, +2 cache hits): %s\n", cache_ok ? "ok" : "FAIL");
        if (!cache_ok) failed++;

        /* Mutate 1 instruction in guest Page 0 and invalidate page */
        uint32_t saved_word = guest_code[0];
        guest_code[0] ^= 0x00000001u;
        hv_invalidate_code(&m_swtlb, CODE_BASE);
        hv_aot_invalidate_page(&rt_swtlb, &m_swtlb, CODE_BASE);

        uint64_t mm_before = rt_swtlb.stats.hash_mismatches;
        void *e_bad = hv_aot_lookup(&rt_swtlb, &m_swtlb, ep.arith_stolen_loop, ep.arith_stolen_loop, 0);
        static HvCpu init, cpu_smc;
        memset(&init, 0, sizeof init);
        seed_state(&init, 77);
        setup_el0_cpu(&cpu_smc, &m_swtlb, &init, ep.arith_stolen_loop);
        int r_smc = hv_aot_run(&rt_swtlb, &cpu_smc);

        int smc_ok = (e_bad == NULL &&
                      rt_swtlb.stats.hash_mismatches > mm_before &&
                      r_smc == HV_EXIT_UNSUPPORTED);
        printf("  Modified page rejected (lookup=NULL, hv_aot_run=UNSUPPORTED, mismatches=%" PRIu64 "): %s\n",
               rt_swtlb.stats.hash_mismatches, smc_ok ? "ok" : "FAIL");
        if (!smc_ok) failed++;

        /* Restore original instruction and verify recovery */
        guest_code[0] = saved_word;
        hv_invalidate_code(&m_swtlb, CODE_BASE);
        hv_aot_invalidate_page(&rt_swtlb, &m_swtlb, CODE_BASE);
        void *e_restored = hv_aot_lookup(&rt_swtlb, &m_swtlb, ep.arith_stolen_loop, ep.arith_stolen_loop, 0);
        int rest_ok = (e_restored != NULL && e_restored == e1);
        printf("  Restored page accepted again: %s\n", rest_ok ? "ok" : "FAIL");
        if (!rest_ok) failed++;
    }

    /* 5b. ASLR-Independent --pic Verification (compiled at CODE_BASE, executed at CODE_BASE + 0x200000!) */
    {
        printf("\n=== ASLR-Independent --pic Verification (slide +0x200000) ===\n");
        const char *pic_dylib = "build/test_aot_pic.dylib";
        char *pic_argv[] = {
            "./build/henge_aot", "--input", "build/test_aot_guest.bin",
            "--va", "0x100000000", "--flags", "el0", "--mem", "swtlb", "--pic",
            "--out-dylib", (char *)pic_dylib, "--stats", NULL
        };
        if (run_tool(pic_argv) != 0) { fprintf(stderr, "henge_aot --pic failed\n"); return 1; }

        const uint64_t SLIDE = 0x200000ull;
        const uint64_t SLID_BASE = CODE_BASE + SLIDE;
        static HvMachine m_pjit, m_ppic;
        hv_machine_init(&m_pjit, 4u << 20);
        hv_machine_add_ram(&m_pjit, SLID_BASE, CODE_BYTES, guest_code, 0);
        hv_machine_add_ram(&m_pjit, DATA_BASE, DATA_SIZE, ref_data, 0);
        hv_machine_add_ram(&m_pjit, HI_RAM_BASE, HI_RAM_SIZE, ref_hi, 0);
        m_pjit.stop_pc = STOP_PC;

        hv_aot_machine_init_no_jit(&m_ppic);
        hv_machine_add_ram(&m_ppic, SLID_BASE, CODE_BYTES, guest_code, 0);
        hv_machine_add_ram(&m_ppic, DATA_BASE, DATA_SIZE, aot_data, 0);
        hv_machine_add_ram(&m_ppic, HI_RAM_BASE, HI_RAM_SIZE, aot_hi, 0);
        m_ppic.stop_pc = STOP_PC;

        HvAotRuntime rt_pic;
        hv_aot_init(&rt_pic);
        if (hv_aot_load_dylib(&rt_pic, pic_dylib) < 0) {
            fprintf(stderr, "hv_aot_load_dylib(%s) failed\n", pic_dylib);
            return 1;
        }

        struct { const char *name; uint64_t pc; } pic_cases[] = {
            { "pic_arith_slid",     ep.arith_stolen_loop + SLIDE },
            { "pic_cross_page_bl",  ep.cross_page_calls  + SLIDE },
            { "pic_mem_torture",    ep.mem_torture       + SLIDE },
            { "pic_simd_fp",        ep.simd_fp           + SLIDE },
        };
        for (size_t i = 0; i < sizeof pic_cases / sizeof pic_cases[0]; i++) {
            static HvCpu init, c_j, c_p;
            memset(&init, 0, sizeof init);
            seed_state(&init, 500u + i);
            seed_ram(ref_data, DATA_SIZE, ref_hi, HI_RAM_SIZE);
            setup_el0_cpu(&c_j, &m_pjit, &init, pic_cases[i].pc);
            int rj = hv_run(&c_j);
            seed_ram(aot_data, DATA_SIZE, aot_hi, HI_RAM_SIZE);
            setup_el0_cpu(&c_p, &m_ppic, &init, pic_cases[i].pc);
            int rp = hv_aot_run(&rt_pic, &c_p);
            int ok = (rj == HV_EXIT_HALT && rp == HV_EXIT_HALT &&
                      compare_state(pic_cases[i].name, &c_j, &c_p, ref_data, aot_data, DATA_SIZE, ref_hi, aot_hi, HI_RAM_SIZE) == 0);
            printf("  %-20s SLID +0x200000: %s (rc=%d, hits=%" PRIu64 ")\n",
                   pic_cases[i].name, ok ? "ok" : "FAIL", rp, rt_pic.stats.hits);
            if (!ok) failed++;
        }
        hv_aot_free(&rt_pic);
        hv_aot_machine_free_no_jit(&m_ppic);
        hv_machine_free(&m_pjit);
    }

    /* 6. Code Expansion Ratio & Execution Speed vs Reference JIT */
    printf("\n=== Code Expansion Ratio (Hot / Cold / Total Words per Real Guest Insn) ===\n");
    uint32_t real_insns = 0;
    for (uint32_t i = 0; i < CODE_BYTES / 4u; i++)
        if (guest_code[i] != g_nop()) real_insns++;
    const HvAotModule *ms = rt_swtlb.modules[0];
    const HvAotModule *mw = rt_win1.modules[0];
    printf("  AOT-SWTLB: %u real insns | hot %.2f w/i (%u w) | cold %.2f w/i (%u w) | total %.2f w/i\n",
           real_insns, (double)ms->total_hot_words / real_insns, ms->total_hot_words,
           (double)ms->total_cold_words / real_insns, ms->total_cold_words,
           (double)(ms->total_hot_words + ms->total_cold_words) / real_insns);
    printf("  AOT-WIN1 : %u real insns | hot %.2f w/i (%u w) | cold %.2f w/i (%u w) | total %.2f w/i\n",
           real_insns, (double)mw->total_hot_words / real_insns, mw->total_hot_words,
           (double)mw->total_cold_words / real_insns, mw->total_cold_words,
           (double)(mw->total_hot_words + mw->total_cold_words) / real_insns);
    printf("  WIN1 window stats: faults=%" PRIu64 " maps=%" PRIu64 " fallbacks=%" PRIu64
           " | slow_mem=%" PRIu64 " (emulates=%" PRIu64 ")\n",
           rt_win1.stats.win_faults, rt_win1.stats.win_maps, rt_win1.stats.win_fallbacks,
           rt_win1.stats.slow_mem_calls, rt_win1.stats.slow_mem_emulates);

    printf("\n=== Speed Benchmarks (Reference JIT vs Zero-JIT AOT-SWTLB vs Zero-JIT AOT-WIN1) ===\n");
    struct { const char *name; uint64_t pc; } benches[] = {
        { "bench_alu_branch (2M iters)",  ep.bench_alu_branch },
        { "bench_mem_stream (200K x 12)", ep.bench_mem_stream },
        { "bench_indirect   (200K BLR)",  ep.bench_indirect   },
    };
    for (size_t i = 0; i < sizeof benches / sizeof benches[0]; i++) {
        static HvCpu init, c_jit, c_sw, c_w1;
        memset(&init, 0, sizeof init);
        seed_state(&init, 1000u + i);

        /* Warmup 1 run each, then measure 3 runs and take best */
        double best_jit = 1e9, best_sw = 1e9, best_w1 = 1e9;
        for (int run = 0; run < 4; run++) {
            seed_ram(ref_data, DATA_SIZE, ref_hi, HI_RAM_SIZE);
            setup_el0_cpu(&c_jit, &m_jit, &init, benches[i].pc);
            double t0 = now_ms();
            int rj = hv_run(&c_jit);
            double dj = now_ms() - t0;
            if (rj != HV_EXIT_HALT) { printf("  %s JIT failed\n", benches[i].name); failed++; }
            if (run > 0 && dj < best_jit) best_jit = dj;

            seed_ram(aot_data, DATA_SIZE, aot_hi, HI_RAM_SIZE);
            setup_el0_cpu(&c_sw, &m_swtlb, &init, benches[i].pc);
            t0 = now_ms();
            int rs = hv_aot_run(&rt_swtlb, &c_sw);
            double ds = now_ms() - t0;
            if (rs != HV_EXIT_HALT) { printf("  %s SWTLB failed\n", benches[i].name); failed++; }
            if (run > 0 && ds < best_sw) best_sw = ds;

            seed_ram(aot_data, DATA_SIZE, aot_hi, HI_RAM_SIZE);
            setup_el0_cpu(&c_w1, &m_win1, &init, benches[i].pc);
            hv_aot_window_attach_cpu(&rt_win1, &c_w1);
            t0 = now_ms();
            int rw = hv_aot_run(&rt_win1, &c_w1);
            double dw = now_ms() - t0;
            if (rw != HV_EXIT_HALT) { printf("  %s WIN1 failed\n", benches[i].name); failed++; }
            if (run > 0 && dw < best_w1) best_w1 = dw;

            if (run == 0) {
                if (compare_state(benches[i].name, &c_jit, &c_sw, ref_data, aot_data, DATA_SIZE, ref_hi, aot_hi, HI_RAM_SIZE) != 0)
                    failed++;
                if (compare_state(benches[i].name, &c_jit, &c_w1, ref_data, aot_data, DATA_SIZE, ref_hi, aot_hi, HI_RAM_SIZE) != 0)
                    failed++;
            }
        }
        printf("  %-30s | JIT: %6.2f ms | SWTLB: %6.2f ms (%.2fx) | WIN1: %6.2f ms (%.2fx)\n",
               benches[i].name, best_jit,
               best_sw, best_jit / (best_sw > 0.001 ? best_sw : 0.001),
               best_w1, best_jit / (best_w1 > 0.001 ? best_w1 : 0.001));
    }

    hv_aot_uninstall_signal_handler();
    hv_aot_free(&rt_swtlb);
    hv_aot_free(&rt_win1);
    hv_aot_machine_free_no_jit(&m_swtlb);
    hv_aot_machine_free_no_jit(&m_win1);
    hv_machine_free(&m_jit);
    free(guest_code);
    free(ref_data);
    free(aot_data);
    free(ref_hi);
    free(aot_hi);

    printf("\n=== test_aot: %s (failures=%d) ===\n", failed ? "FAIL" : "PASS", failed);
    return failed ? 1 : 0;
}
