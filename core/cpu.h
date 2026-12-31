#ifndef HENGEVM_CPU_H
#define HENGEVM_CPU_H

#include <stddef.h>
#include <stdint.h>

struct HvMachine;

enum HvHaltReason {
    HV_HALT_NONE, HV_HALT_SHUTDOWN, HV_HALT_RESET, HV_HALT_HOST, HV_HALT_PANIC,
    HV_HALT_SAVE /* stopped to be saved (instant resume): it can run on, or be saved and resumed later */
};

/* An exit's target, as hv_xjump_thunk reads it. */
typedef struct HvExitInfo {
    uint32_t flags, zero;
    uint64_t target;
} HvExitInfo;

/* One software TLB entry (16 bytes). host = guest VA + addend.
   Data tables (0 EL0, 1 EL1, 2 EL1+PAN) encode read/write permission in bit 0 of tag:
   - RW: page_va - HV_TLB_ADJ (bit 0 == 1)
   - RO or code-protected: page_va - (HV_TLB_ADJ + 1) (bit 0 == 0)
   - Empty: hv_tlb_none(code) (bit 0 == 0; no address hashing to that slot is near it)
   Translated loads check "same page, and the access ends in it" with one subtract and shift:
   VA - tag must be below 16 KB (a load in the last 15/16 bytes takes the exact recheck).
   Translated stores also test bit 0 (tbz tag, #0, slow) so RO/code-protected/empty entries miss.
   Table 3 (dedicated iTLB) stores hv_exec_key(page_va | el, addend) in tag. */
typedef struct HvTlbEntry {
    uint64_t tag;
    int64_t addend;
} HvTlbEntry;

/* exec_tag is the page's VA and its addend in one word: a block chained across pages checks
   the mapping is what it was with one comparison. Given the addend it gives the VA back. */
static inline uint64_t hv_exec_key(uint64_t page_va, int64_t addend) {
    return page_va ^ ((uint64_t)addend >> 20 | (uint64_t)addend << 44);
}

#define HV_TLB_PAGE_BITS 14
#define HV_TLB_ADJ 15
#define HV_TLB_INVALID 0x8080808080808080ull /* what memset(0x80) leaves: the tags of an empty entry, but for four slots */
/* The guest can form any 64-bit address, those just past an empty tag too. The ones past HV_TLB_INVALID look in slots
   0x201..0x203 (a group's check starts up to 4 KB lower), so there the empty tag is this one, whose addresses look in
   slots 0x3f..0x41. Neither can be a real data tag: those end in 0x3ff0 or 0x3ff1. */
#define HV_TLB_INVALID2 0x1010101010101010ull
/* 16384 entries per EL: 256 MB of 16 KB pages (xnu's working set overflowed 64 MB). A build can pick another size
   (-DHV_TLB_BITS=12) to weigh the table's cache footprint against more refills: each table is 16 << bits bytes. */
#ifndef HV_TLB_BITS
#define HV_TLB_BITS 14
#endif
_Static_assert(HV_TLB_BITS >= 8 && HV_TLB_BITS <= 14, "a table's offset is added as a multiple of 4 KB (put_tlb_slot), and the HvCpu has room for 14 bits");
#define HV_TLB_SIZE (1u << HV_TLB_BITS)
#define HV_TLB_ENTRIES (HV_TLB_SIZE * 4u)
#define HV_CPU_BASE (HV_TLB_ENTRIES * 16u) /* x14 = (uint8_t *)cpu + HV_CPU_BASE; TLB sits at small negative offsets */
#define HV_IJC_TABLES 16
#ifndef HV_RET_BITS
#define HV_RET_BITS 13 /* entries in a return table */
#endif
_Static_assert(HV_RET_BITS >= 8 && HV_RET_BITS <= 14, "return table size");
#define HV_RET_TAB_BYTES ((1u << HV_RET_BITS) * 16)
#define HV_PIC_EL0_BITS 8 /* 256 sets x 4 ways x 16 B = 16 KB (64 B/set in 1 L1d cache line) */
#define HV_PIC_EL1_BITS 8 /* 256 sets x 2 ways x 16 B =  8 KB (32 B/set) */
#define HV_PIC_EL0_SETS (1u << HV_PIC_EL0_BITS)
#define HV_PIC_EL1_SETS (1u << HV_PIC_EL1_BITS)
#define HV_PIC_EL0_BYTES (HV_PIC_EL0_SETS * 64u)
#define HV_PIC_EL1_BYTES (HV_PIC_EL1_SETS * 32u)
#define HV_PIC_TOTAL_ENTRIES (HV_PIC_EL0_SETS * 4u + HV_PIC_EL1_SETS * 2u)
#define HV_CPU_PIC_TAB 0x1000 /* 4 KB past x14 */
#define HV_CPU_RET_TAB (HV_CPU_PIC_TAB + HV_PIC_EL0_BYTES + HV_PIC_EL1_BYTES) /* 28 KB past x14, multiple of 4 KB */

/* Guest CPU state. While a translated block runs, host x14 points at &cpu->x[0]
   (offset HV_CPU_BASE inside HvCpu), so the software TLB sits at negative
   offsets from x14 (reaching tag+addend in one LDP)
   and the hot fields sit at small positive offsets. Guest x0..x11, x16..x17,
   x19..x30 (including JSC's x28 notCellMaskRegister) live in the same host registers;
   guest x12, x13, x14, x15, x18 and SP stay here (x14 = &cpu->x[0], x12/x13/x15 = scratch). */
typedef struct HvCpu {
    /* Four TLB tables before x14: entry `code` lives at tlb[HV_TLB_ENTRIES - 1 - code],
       byte address x14 - (code + 1) * 16. */
    HvTlbEntry tlb[HV_TLB_ENTRIES] __attribute__((aligned(128)));
    /* Fixed layout: translated code and host/enter.S address below by offset from x14. */
    uint64_t x[31];          /* 0x000 */
    uint64_t sp;             /* 0x0f8: the guest SP for the current EL and SPSel */
    uint64_t pc;             /* 0x100 */
    uint64_t nzcv;           /* 0x108: N, Z, C, V in bits 31..28 */
    uint64_t exit_routine;   /* 0x110: host address blocks branch to when they leave */
    uint64_t spill[4];       /* 0x118: host scratch registers saved around a rewrite */
    uint32_t exit_reason;    /* 0x138 */
    uint32_t exit_insn;      /* 0x13c */
    /* 0x140..0x1ff: hot LDP-reachable fields (<= 0x1f8) packed on 2 L1d cache lines before v[32]. */
    uint64_t win2_tag;       /* 0x140: HV_WIN2: latched secondary VA >> win2_shift, or ~0ull when off */
    uint64_t win2_base;      /* 0x148: HV_WIN2: (uintptr_t)w->base2 - w->win2_lo, or 0 */
    uint64_t kwin_tag;       /* 0x150: HV_EL1_WINDOW: latched kernel TTBR1 VA >> kwin_shift, or ~0ull when off */
    uint64_t kwin_base;      /* 0x158: HV_EL1_WINDOW: (uintptr_t)kwin->base - kwin->lo, or 0 */
    HvTlbEntry sp_tlb[3];    /* 0x160: 1-entry L1d-hot stack TLB per data table (0 EL0, 1 EL1, 2 EL1+PAN); 16-B aligned */
    uint64_t win_base;       /* 0x190: HV_EL0_WINDOW: host address of guest user VA 0 (window.c), or 0 */
    uint64_t ijc_shared_salt;/* 0x198: shared dyld-region EL0 IJC salt, or 0 when inactive */
    uint64_t gaddend[4];     /* 0x1a0: host addends of grouped accesses (translate_mem) */
    uint64_t ijc_salt[2];    /* 0x1c0: tags are VA ^ salt, [0] user (EL0), [1] kernel */
    uint64_t helper_routine; /* 0x1d0: hv_helper_entry */
    uint64_t helper_ret;     /* 0x1d8: where hv_helper_entry returns into the block */
    uint64_t fpcr;           /* 0x1e0 */
    uint64_t fpsr;           /* 0x1e8 */
    uint64_t win2b_tag;      /* 0x1f0: HV_WIN2: second latched secondary VA >> win2_shift, or ~0ull when off */
    uint64_t win2b_base;     /* 0x1f8: HV_WIN2: (uintptr_t)slab1->base - slab1->lo, or 0 */
    __uint128_t v[32];       /* 0x200..0x3ff: 128-B aligned; STP/LDP q30,q31 at 0x3e0 <= 0x3f0 max imm7 */
    /* System registers translated code reads and writes directly. */
    uint64_t tpidr_el0;      /* 0x400 */
    uint64_t tpidrro_el0;    /* 0x408 */
    uint64_t tpidr_el1;      /* 0x410 */
    uint64_t elr_el1;        /* 0x418 */
    uint64_t spsr_el1;       /* 0x420 */
    uint64_t sp_el0;         /* 0x428: banked SP_EL0 while SPSel is 1 */
    uint64_t daif;           /* 0x430: D, A, I, F in bits 9..6, as in SPSR */
    uint64_t sp_el1;         /* 0x438: banked SP_EL1 while SPSel is 0 */
    uint64_t pstate_extra;   /* 0x440: PAN (bit 22), UAO (23), SSBS (12), DIT (24), TCO (25) */
    uint64_t sctlr_el1;      /* 0x448 */
    uint64_t esr_el1;        /* 0x450 */
    uint64_t far_el1;        /* 0x458 */
    uint32_t exit_req_pad;   /* 0x460: unused padding */
    uint32_t el0_cnt;        /* 0x464: CNTKCTL_EL1 bits 1..0 (EL0VCTEN, EL0PCTEN), for translated counter reads */
    uint64_t last_stub;      /* 0x468: slot of the unchained exit just taken, or 0 */
    uint64_t ijc;            /* 0x470: indirect-branch cache, HV_IJC_TABLES tables of {tag, entry} */
    uint64_t miss_site;      /* 0x478: --stats: guest PC of the branch whose cache lookup just missed */
    uint64_t excl_addr;      /* 0x480: exclusive monitor: guest VA, or ~0 when clear */
    uint32_t excl_size;      /* 0x488: bytes the LDXR read */
    uint32_t spsel;          /* 0x48c: SPSel (translated MSR SPSel writes it) */
    uint64_t excl_val[2];    /* 0x490: what it read (a pair's two halves) */
    uint64_t host_sp;        /* 0x4a0: the host's stack while blocks run: they keep the guest SP in the SP register */
    uint64_t lines_ptr;      /* 0x4a8: &pc_state->irq_line (irq, then fiq: one 8-byte load sees both) */
    uint64_t helper_thunk;   /* 0x4b0: hv_helper_thunk */
    uint64_t chain_thunk;    /* 0x4b8: hv_chain_thunk */
    uint64_t ijc_thunk;      /* 0x4c0: hv_ijc_thunk */
    uint64_t refill_ret;     /* 0x4c8: where it goes back to */
    uint64_t ijc_tab[16];    /* 0x4d0..0x54f: each flags value's branch-cache table */
    uint64_t xjump_thunk;    /* 0x550: hv_xjump_thunk */
    uint64_t tcr_el1;        /* 0x558 */
    uint64_t par_el1;        /* 0x560 */
    uint64_t cntvoff;        /* 0x568 */
    uint64_t cntv_ctl;       /* 0x570: virtual timer control (ENABLE/IMASK), read inline by MRS CNTV_CTL_EL0 */
    uint64_t pic_miss_thunk; /* 0x578: hv_pic_miss_thunk */
    /* 0x580..0x5d8: reached from the short branches at the head of each JIT chunk (put_island). */
    uint64_t slow_thunk;       /* 0x580: hv_slow_thunk */
    uint64_t exit_thunk;       /* 0x588: hv_exit_thunk */
    uint64_t chain_slot_thunk; /* 0x590: hv_chain_slot_thunk */
    uint64_t xjump_slot_thunk; /* 0x598: hv_xjump_slot_thunk */
    uint64_t ijc_miss_thunk;   /* 0x5a0: hv_ijc_miss_thunk */
    uint64_t helper_info[2];   /* 0x5a8: the HvHelperInfo of the access hv_slow_thunk is doing */
    uint64_t helper_join;      /* 0x5b8: and where the block goes on after it */
    uint64_t slot_info;        /* 0x5c0: HvMachine.slot_info */
    uint64_t slots;            /* 0x5c8: HvMachine.slots */
    uint64_t ret_miss_thunk;   /* 0x5d0: hv_ret_miss_thunk */
    uint64_t refill_thunk;     /* 0x5d8: hv_refill_thunk */
    uint64_t swin_base;        /* 0x5e0: HV_EL0_WINDOW=2: global RO shared-dyld [6,14GB) base - 6GB, or 0 */
    uint64_t helper_came_from; /* 0x5e8: where hv_helper_entry was called from */
    uint64_t commpage_tb;      /* 0x5f0: Darwin commpage timebase offset pointer (0xfffffc088) */
    char exit_req_pad_pre[0x600 - 0x5f8];
    uint32_t exit_req;         /* 0x600: set (by another thread too) to make chained blocks leave; isolated 128 B line */
    char exit_req_pad_post[0x680 - 0x604];
    /* 0x680..0x6df: 12 inline-accessible sysregs fitting cleanly between exit_req (0x600) and ret_salt (0x700). */
    uint64_t ttbr0_el1;      /* 0x680 */
    uint64_t ttbr1_el1;      /* 0x688 */
    uint64_t contextidr_el1; /* 0x690 */
    uint64_t vbar_el1;       /* 0x698 */
    uint64_t mair_el1;       /* 0x6a0 */
    uint64_t cpacr_el1;      /* 0x6a8 */
    uint64_t cntkctl_el1;    /* 0x6b0 */
    uint64_t actlr_el1;      /* 0x6b8 */
    uint64_t mdscr_el1;      /* 0x6c0 */
    uint64_t amair_el1;      /* 0x6c8 */
    uint64_t mpidr;          /* 0x6d0 */
    uint64_t cntv_cval;      /* 0x6d8 */
    char ret_salt_pad_pre[0x700 - 0x6e0];
    /* 0x700 (user) and 0x780 (kernel): separate 128 B cache lines so remote ret_salt bumps never bounce win_base/sysregs. */
    struct { uint64_t v; uint64_t pad[15]; } ret_salt[2];
    /* Per-site L1d 2-way indirect-branch PIC (0x1000..0x6fff): 512 sets EL0 (flags 0) + 256 sets EL1+SPX+PAN (flags 7).
       Tags are VA ^ ret_salt[bank].v; empty entries hold {0, 0}. */
    uint64_t swin_mask[4]; /* 0x800..0x81f: 256-bit mask of active pure-RO confirmed shared-dyld [6,14GB) chunks */
    uint64_t mem_va2g[2];  /* 0x820..0x82f: HV_MEM_RANGE_STATS dynamic 2 GB VA bucket counters [0]=EL0, [1]=EL1 */
    uint64_t aot_slide;    /* 0x830..0x837: runtime_pva - compiled_pva for --pic AOT modules */
    char ret_pad[HV_CPU_PIC_TAB - 0x838];
    uint64_t pic_tab[HV_PIC_TOTAL_ENTRIES][2];
    /* Each flags value's return table: {tag, host address} of the code after a call, by the
       return address's low bits (see put_call). At a multiple of 4 KB from x28, as the
       translated code adds it with one ADD. */
    uint8_t ret_tab[HV_IJC_TABLES][HV_RET_TAB_BYTES];

    /* The rest is only touched by C. */
    struct HvMachine *m;
    uint32_t el;
    uint8_t last_tlbi_user_only;

    /* The exclusive monitor is excl_addr, excl_size and excl_val above: STXR is a
       compare-and-swap against the value the LDXR saw, the way QEMU does it, so
       another CPU's store in between makes it fail. */

    uint64_t afsr0_el1, afsr1_el1;
    uint64_t csselr_el1;
    uint64_t sctlr_seen;     /* MMU/FP state the current TLB contents were filled under */
    uint64_t timer_due;      /* host time this CPU's timer next fires (the dispatcher's last tick said), 0: none */
    /* TLB slots (table << HV_TLB_BITS | index) filled with user addresses since the
       last user flush, so a context switch clears those instead of scanning all
       three tables. More than HV_USER_FILLS means: scan. */
#define HV_USER_FILLS 16384
    uint16_t user_fills[HV_USER_FILLS];
    uint32_t nuser_fills;
    uint64_t user_fill_seen[HV_TLB_ENTRIES / 64]; /* 1-bit-per-slot dedup bitmap for user_fills */
#define HV_SHARED_FILLS 16384
    uint16_t shared_fills[HV_SHARED_FILLS]; /* user fills in [0x180000000, +8GB) kept O(1) across process switches */
    uint32_t nshared_fills;
    uint64_t shared_chunks_used[4];         /* 256-bit mask of 32 MB shared chunks holding live entries */
    uint64_t shared_fill_seen[HV_TLB_ENTRIES / 64]; /* 1-bit-per-slot dedup bitmap for shared_fills */
    /* The same for kernel entries, so a whole-TLB flush (macOS 27 asks for hundreds a second) clears
       what was filled since the last one instead of all four tables (2 MB). More than HV_KERNEL_FILLS: all. */
#define HV_KERNEL_FILLS 4096
    uint16_t kernel_fills[HV_KERNEL_FILLS];
    uint32_t nkernel_fills;
    /* ASIDs given a user id since the user half was last started over: that drop clears just these. */
#define HV_ASID_LOG 512
    uint16_t asid_log[HV_ASID_LOG];
    uint32_t nasid_log;
    /* Indirect-branch cache salts live in bits 63..48, which no user VA sets and
       every kernel VA has all ones in, so each salt value names a distinct set
       of tags. User salts are per ASID (asid_cid[ASID], 0 = none yet), so a
       process switch keeps every process's entries; dropping one means giving
       its ASID a fresh id. Ids only grow until they run out, then the tables
       are cleared. */
    uint16_t asid_cid[65536];
    uint16_t asid_ret_cid[65536]; /* per-ASID user ret_salt[0] tag so process switches keep ret_tab[0] and pic_tab[0] warm */
    uint16_t cid_asid[65536]; /* --stats: the ASID a user id was given to (to tell live tags from dead ones) */
    /* The translation table base asid_cid[ASID] was given under: an ASID back with another table (xnu gives one hardware
       ASID to more than one address space, and may follow a switch between them with a whole-TLB flush rather than one
       by ASID) gets a fresh id, as the TLB stashes are keyed by the whole TTBR0. */
    uint64_t asid_base[65536];
    uint32_t next_cid, next_ret_cid, kernel_gen;
    uint64_t ttbr0_changed_at; /* --stats: host time of the last TTBR0 change */

    /* Generic timer: physical (virtual ctl/cval live above for inline MRS). Counter is host time at 24 MHz. */
    uint64_t cntp_ctl, cntp_cval;

    uint32_t index;          /* which CPU: m->percpu[index] holds its caches and interrupt lines */
    struct HvPerCpu *pc_state;
    uint64_t icount;         /* blocks entered, for tests and stats */
    _Atomic int halted;      /* HvHaltReason; published across CPU and UI threads */
    int off;                 /* PSCI: powered off (a secondary not started yet, or CPU_OFF) until CPU_ON */
    int parked_off;          /* off, and its thread is waiting (so CPU_ON may reset it) */
} HvCpu;

#define HV_CPU_X(n)        ((n) * 8)
#define HV_CPU_SP          0x0f8
#define HV_CPU_PC          0x100
#define HV_CPU_NZCV        0x108
#define HV_CPU_EXIT        0x110
#define HV_CPU_SPILL(n)    (0x118 + (n) * 8)
#define HV_CPU_REASON      0x138
#define HV_CPU_WIN2_TAG    0x140
#define HV_CPU_WIN2_BASE   0x148
#define HV_CPU_KWIN_TAG    0x150
#define HV_CPU_KWIN_BASE   0x158
#define HV_CPU_SP_TLB      0x160
#define HV_CPU_WIN_BASE    0x190
#define HV_CPU_IJC_SHARED_SALT 0x198
#define HV_CPU_GADDEND     0x1a0
#define HV_CPU_IJC_SALT    0x1c0
#define HV_CPU_HELPER      0x1d0
#define HV_CPU_HELPER_RET  0x1d8
#define HV_CPU_FPCR        0x1e0
#define HV_CPU_FPSR        0x1e8
#define HV_CPU_WIN2B_TAG   0x1f0
#define HV_CPU_WIN2B_BASE  0x1f8
#define HV_CPU_V           0x200
#define HV_CPU_TPIDR_EL0   0x400
#define HV_CPU_TPIDRRO_EL0 0x408
#define HV_CPU_TPIDR_EL1   0x410
#define HV_CPU_ELR_EL1     0x418
#define HV_CPU_SPSR_EL1    0x420
#define HV_CPU_SP_EL0      0x428
#define HV_CPU_DAIF        0x430
#define HV_CPU_SP_EL1      0x438
#define HV_CPU_PSTATE_EXTRA 0x440
#define HV_CPU_SCTLR_EL1   0x448
#define HV_CPU_ESR_EL1     0x450
#define HV_CPU_FAR_EL1     0x458
#define HV_CPU_EL0_CNT     0x464
#define HV_CPU_LAST_STUB   0x468
#define HV_CPU_IJC         0x470
#define HV_CPU_MISS_SITE   0x478
#define HV_CPU_EXCL_ADDR   0x480
#define HV_CPU_EXCL_SIZE   0x488
#define HV_CPU_SPSEL       0x48c
#define HV_CPU_EXCL_VAL    0x490
#define HV_CPU_HOST_SP     0x4a0
#define HV_CPU_LINES_PTR   0x4a8
#define HV_CPU_HELPER_THUNK 0x4b0
#define HV_CPU_CHAIN_THUNK 0x4b8
#define HV_CPU_IJC_THUNK   0x4c0
#define HV_CPU_REFILL_RET  0x4c8
#define HV_CPU_IJC_TAB     0x4d0
#define HV_CPU_XJUMP_THUNK 0x550
#define HV_CPU_TCR_EL1     0x558
#define HV_CPU_PAR_EL1     0x560
#define HV_CPU_CNTVOFF     0x568
#define HV_CPU_CNTV_CTL    0x570
#define HV_CPU_PIC_MISS    0x578
#define HV_CPU_SLOW_THUNK  0x580
#define HV_CPU_EXIT_THUNK  0x588
#define HV_CPU_CHAIN_SLOT  0x590
#define HV_CPU_XJUMP_SLOT  0x598
#define HV_CPU_IJC_MISS    0x5a0
#define HV_CPU_RET_MISS    0x5d0
#define HV_CPU_REFILL_THUNK 0x5d8
#define HV_CPU_SWIN_BASE   0x5e0
#define HV_CPU_HELPER_FROM 0x5e8
#define HV_CPU_COMMPAGE_TB 0x5f0
#define HV_CPU_EXIT_REQ    0x600
#define HV_CPU_TTBR0_EL1   0x680
#define HV_CPU_TTBR1_EL1   0x688
#define HV_CPU_CONTEXTIDR_EL1 0x690
#define HV_CPU_VBAR_EL1    0x698
#define HV_CPU_MAIR_EL1    0x6a0
#define HV_CPU_CPACR_EL1   0x6a8
#define HV_CPU_CNTKCTL_EL1 0x6b0
#define HV_CPU_ACTLR_EL1   0x6b8
#define HV_CPU_MDSCR_EL1   0x6c0
#define HV_CPU_AMAIR_EL1   0x6c8
#define HV_CPU_MPIDR       0x6d0
#define HV_CPU_CNTV_CVAL   0x6d8
#define HV_CPU_RET_SALT0   0x700
#define HV_CPU_RET_SALT1   0x780
#define HV_CPU_SWIN_MASK   0x800
#define HV_CPU_MEM_VA2G0   0x820
#define HV_CPU_MEM_VA2G1   0x828
#define HV_CPU_AOT_SLIDE   0x830
#define HV_CPU_RET_SALT(b) ((b) ? HV_CPU_RET_SALT1 : HV_CPU_RET_SALT0)

/* Indirect-branch cache: one table per block-flags value, 64K entries of 16 bytes,
   indexed by ((va ^ va >> 16) >> 2) so code at the same offset in different pages spreads out. */
#ifndef HV_IJC_BITS
#define HV_IJC_BITS 18
#endif
#define HV_UCODE_BITS 18
#define HV_IJC_TABLE_BYTES ((1u << HV_IJC_BITS) * 16)
#define HV_CPU_TLB_EL      16 /* between a slot's tables */

_Static_assert(offsetof(HvCpu, tlb) == 0, "HvCpu layout");
_Static_assert(offsetof(HvCpu, x) == HV_CPU_BASE, "HvCpu layout");
_Static_assert(offsetof(HvCpu, sp) - HV_CPU_BASE == HV_CPU_SP, "HvCpu layout");
_Static_assert(offsetof(HvCpu, pc) - HV_CPU_BASE == HV_CPU_PC, "HvCpu layout");
_Static_assert(offsetof(HvCpu, nzcv) - HV_CPU_BASE == HV_CPU_NZCV, "HvCpu layout");
_Static_assert(offsetof(HvCpu, exit_routine) - HV_CPU_BASE == HV_CPU_EXIT, "HvCpu layout");
_Static_assert(offsetof(HvCpu, spill) - HV_CPU_BASE == HV_CPU_SPILL(0), "HvCpu layout");
_Static_assert(offsetof(HvCpu, exit_reason) - HV_CPU_BASE == HV_CPU_REASON, "HvCpu layout");
_Static_assert(offsetof(HvCpu, v) - HV_CPU_BASE == HV_CPU_V, "HvCpu layout");
_Static_assert(offsetof(HvCpu, fpcr) - HV_CPU_BASE == HV_CPU_FPCR, "HvCpu layout");
_Static_assert(offsetof(HvCpu, fpsr) - HV_CPU_BASE == HV_CPU_FPSR, "HvCpu layout");
_Static_assert(offsetof(HvCpu, helper_routine) - HV_CPU_BASE == HV_CPU_HELPER, "HvCpu layout");
_Static_assert(offsetof(HvCpu, helper_ret) - HV_CPU_BASE == HV_CPU_HELPER_RET, "HvCpu layout");
_Static_assert(offsetof(HvCpu, slow_thunk) - HV_CPU_BASE == HV_CPU_SLOW_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, exit_thunk) - HV_CPU_BASE == HV_CPU_EXIT_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, chain_slot_thunk) - HV_CPU_BASE == HV_CPU_CHAIN_SLOT, "HvCpu layout");
_Static_assert(offsetof(HvCpu, xjump_slot_thunk) - HV_CPU_BASE == HV_CPU_XJUMP_SLOT, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ijc_miss_thunk) - HV_CPU_BASE == HV_CPU_IJC_MISS, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ret_miss_thunk) - HV_CPU_BASE == HV_CPU_RET_MISS, "HvCpu layout");
_Static_assert(offsetof(HvCpu, refill_thunk) - HV_CPU_BASE == HV_CPU_REFILL_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, swin_base) - HV_CPU_BASE == HV_CPU_SWIN_BASE, "HvCpu layout");
_Static_assert(offsetof(HvCpu, sp_tlb) - HV_CPU_BASE == HV_CPU_SP_TLB, "HvCpu layout");
_Static_assert((HV_CPU_SP_TLB & 15) == 0, "sp_tlb 16-byte alignment");
_Static_assert(offsetof(HvCpu, kwin_tag) - HV_CPU_BASE == HV_CPU_KWIN_TAG, "HvCpu layout");
_Static_assert(offsetof(HvCpu, kwin_base) - HV_CPU_BASE == HV_CPU_KWIN_BASE, "HvCpu layout");
_Static_assert(offsetof(HvCpu, commpage_tb) - HV_CPU_BASE == HV_CPU_COMMPAGE_TB, "HvCpu layout");
_Static_assert(offsetof(HvCpu, pic_miss_thunk) - HV_CPU_BASE == HV_CPU_PIC_MISS, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ijc_shared_salt) - HV_CPU_BASE == HV_CPU_IJC_SHARED_SALT, "HvCpu layout");
_Static_assert(offsetof(HvCpu, helper_info) - HV_CPU_BASE == 0x5a8 && offsetof(HvCpu, helper_join) - HV_CPU_BASE == 0x5b8 &&
               offsetof(HvCpu, slot_info) - HV_CPU_BASE == 0x5c0 && offsetof(HvCpu, slots) - HV_CPU_BASE == 0x5c8, "HvCpu layout"); /* host/enter.S */
_Static_assert(offsetof(HvCpu, ret_salt[0].v) - HV_CPU_BASE == HV_CPU_RET_SALT0, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ret_salt[1].v) - HV_CPU_BASE == HV_CPU_RET_SALT1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, swin_mask) - HV_CPU_BASE == HV_CPU_SWIN_MASK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, mem_va2g[0]) - HV_CPU_BASE == HV_CPU_MEM_VA2G0, "HvCpu layout");
_Static_assert(offsetof(HvCpu, mem_va2g[1]) - HV_CPU_BASE == HV_CPU_MEM_VA2G1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, tcr_el1) - HV_CPU_BASE == HV_CPU_TCR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, cntvoff) - HV_CPU_BASE == HV_CPU_CNTVOFF, "HvCpu layout");
_Static_assert(offsetof(HvCpu, helper_came_from) - HV_CPU_BASE == HV_CPU_HELPER_FROM, "HvCpu layout");
_Static_assert(HV_CPU_WIN2_TAG <= 0x1f0 && HV_CPU_WIN2_BASE == HV_CPU_WIN2_TAG + 8, "win2 LDP_X reach");
_Static_assert(HV_CPU_WIN2B_TAG <= 0x1f0 && HV_CPU_WIN2B_BASE == HV_CPU_WIN2B_TAG + 8, "win2b LDP_X reach");
_Static_assert(HV_CPU_KWIN_TAG <= 0x1f0 && HV_CPU_KWIN_BASE == HV_CPU_KWIN_TAG + 8, "kwin LDP_X reach");
_Static_assert(HV_CPU_SP_TLB + 32 <= 0x1f0, "sp_tlb LDP_X reach");
_Static_assert(offsetof(HvCpu, win2_tag) - HV_CPU_BASE == HV_CPU_WIN2_TAG, "HvCpu layout");
_Static_assert(offsetof(HvCpu, win2_base) - HV_CPU_BASE == HV_CPU_WIN2_BASE, "HvCpu layout");
_Static_assert(offsetof(HvCpu, win2b_tag) - HV_CPU_BASE == HV_CPU_WIN2B_TAG, "HvCpu layout");
_Static_assert(offsetof(HvCpu, win2b_base) - HV_CPU_BASE == HV_CPU_WIN2B_BASE, "HvCpu layout");
_Static_assert(offsetof(HvCpu, win_base) - HV_CPU_BASE == HV_CPU_WIN_BASE, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ttbr0_el1) - HV_CPU_BASE == HV_CPU_TTBR0_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ttbr1_el1) - HV_CPU_BASE == HV_CPU_TTBR1_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, contextidr_el1) - HV_CPU_BASE == HV_CPU_CONTEXTIDR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, vbar_el1) - HV_CPU_BASE == HV_CPU_VBAR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, mair_el1) - HV_CPU_BASE == HV_CPU_MAIR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, cpacr_el1) - HV_CPU_BASE == HV_CPU_CPACR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, cntkctl_el1) - HV_CPU_BASE == HV_CPU_CNTKCTL_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, actlr_el1) - HV_CPU_BASE == HV_CPU_ACTLR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, mdscr_el1) - HV_CPU_BASE == HV_CPU_MDSCR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, amair_el1) - HV_CPU_BASE == HV_CPU_AMAIR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, mpidr) - HV_CPU_BASE == HV_CPU_MPIDR, "HvCpu layout");
_Static_assert(offsetof(HvCpu, cntv_cval) - HV_CPU_BASE == HV_CPU_CNTV_CVAL, "HvCpu layout");
_Static_assert(offsetof(HvCpu, par_el1) - HV_CPU_BASE == HV_CPU_PAR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, pic_tab) - HV_CPU_BASE == HV_CPU_PIC_TAB, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ret_tab) - HV_CPU_BASE == HV_CPU_RET_TAB, "HvCpu layout");
_Static_assert(offsetof(HvCpu, gaddend) - HV_CPU_BASE == HV_CPU_GADDEND, "HvCpu layout");
_Static_assert(offsetof(HvCpu, xjump_thunk) - HV_CPU_BASE == HV_CPU_XJUMP_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, tpidr_el0) - HV_CPU_BASE == HV_CPU_TPIDR_EL0, "HvCpu layout");
_Static_assert(offsetof(HvCpu, daif) - HV_CPU_BASE == HV_CPU_DAIF, "HvCpu layout");
_Static_assert(offsetof(HvCpu, far_el1) - HV_CPU_BASE == HV_CPU_FAR_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, exit_req) - HV_CPU_BASE == HV_CPU_EXIT_REQ, "HvCpu layout");
_Static_assert(offsetof(HvCpu, cntv_ctl) - HV_CPU_BASE == HV_CPU_CNTV_CTL, "HvCpu layout");
_Static_assert(offsetof(HvCpu, last_stub) - HV_CPU_BASE == HV_CPU_LAST_STUB, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ijc_salt) - HV_CPU_BASE == HV_CPU_IJC_SALT, "HvCpu layout");
_Static_assert(offsetof(HvCpu, excl_addr) - HV_CPU_BASE == HV_CPU_EXCL_ADDR, "HvCpu layout");
_Static_assert(offsetof(HvCpu, el0_cnt) - HV_CPU_BASE == HV_CPU_EL0_CNT, "HvCpu layout");
_Static_assert(offsetof(HvCpu, excl_size) - HV_CPU_BASE == HV_CPU_EXCL_SIZE, "HvCpu layout");
_Static_assert(offsetof(HvCpu, excl_val) - HV_CPU_BASE == HV_CPU_EXCL_VAL, "HvCpu layout");
_Static_assert(offsetof(HvCpu, host_sp) - HV_CPU_BASE == HV_CPU_HOST_SP, "HvCpu layout");
_Static_assert(offsetof(HvCpu, lines_ptr) - HV_CPU_BASE == HV_CPU_LINES_PTR, "HvCpu layout");
_Static_assert(offsetof(HvCpu, helper_thunk) - HV_CPU_BASE == HV_CPU_HELPER_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, chain_thunk) - HV_CPU_BASE == HV_CPU_CHAIN_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ijc_thunk) - HV_CPU_BASE == HV_CPU_IJC_THUNK, "HvCpu layout");
_Static_assert(offsetof(HvCpu, spsel) - HV_CPU_BASE == HV_CPU_SPSEL, "HvCpu layout");
_Static_assert(offsetof(HvCpu, sp_el1) - HV_CPU_BASE == HV_CPU_SP_EL1, "HvCpu layout");
_Static_assert(offsetof(HvCpu, ijc_tab) - HV_CPU_BASE == HV_CPU_IJC_TAB, "HvCpu layout");
_Static_assert(offsetof(HvCpu, aot_slide) - HV_CPU_BASE == HV_CPU_AOT_SLIDE, "HvCpu layout");
_Static_assert(offsetof(HvTlbEntry, tag) == 0 && offsetof(HvTlbEntry, addend) == 8, "HvTlbEntry layout");
_Static_assert(HV_IJC_TABLES == 16, "ijc_tab has one pointer per table");
_Static_assert(sizeof(HvTlbEntry) == 16, "TLB entries are indexed with lsl #4");

/* Why the last block returned to the dispatcher. */
enum {
    HV_EXIT_NONE = 0,
    HV_EXIT_BRANCH,      /* reached the end of a block; pc holds the next guest PC */
    HV_EXIT_SYSREG,      /* a system register write changed state blocks depend on */
    HV_EXIT_EXCEPTION,   /* an exception was taken; pc is the vector */
    HV_EXIT_WFI,
    HV_EXIT_UNDEF,
    HV_EXIT_UNSUPPORTED, /* the translator cannot handle this instruction yet */
    HV_EXIT_HALT,        /* PSCI off, or a test asked to stop */
    HV_EXIT_FLUSH,       /* translated code was invalidated (IC, self-modifying code) */
    HV_EXIT_FAULT_LOOP,  /* fetching the exception vector itself faulted: the guest is dead */
    HV_EXIT_NOGROUP,     /* rare page-crossing/faulting memory group: run once via HV_BLOCK_NOGROUP */
};

/* PSTATE bits as laid out in SPSR. */
#define HV_PSTATE_M_EL1H 0x5u
#define HV_PSTATE_DAIF   (0xfu << 6)
#define HV_PSTATE_I      (1u << 7)
#define HV_PSTATE_F      (1u << 6)
/* What a guest can set in FPCR: AHP, DN, FZ, RMode, Stride, FZ16, Len. The trap enables (bits 8..12 and 15) read as
   zero, which the architecture allows: the register is live while blocks run, so a trap would be the host's. */
#define HV_FPCR_BITS     0x07ff0000ull
#define HV_PSTATE_PAN    (1u << 22)

/* Which TLB table accesses at this EL use (EL0 for LDTR/STTR). */
static inline int hv_tlb_table(const HvCpu *cpu, int el) {
    return el == 0 ? 0 : (cpu->pstate_extra & HV_PSTATE_PAN) ? 2 : 1;
}

/* Where slot `slot` of TLB table `table` is in cpu->tlb. The old layout keeps a slot's four tables side by side, so a
   lookup's 128-byte cache line holds one useful entry; table-major (HV_TLBT) keeps each table's entries together, so
   the line holds those of four neighbouring pages. Changed only during a stop-the-world flush, which empties every TLB
   (dispatch.c), and translated code is emitted for the layout in force (put_tlb_slot). */
extern int hv_tlb_tmajor;
/* Keep table 0 (EL0, ~67% of Speedometer 3.0 JIT samples) at physical slot 0 right below HV_HOST_CPU
   so EL0 SW-TLB lookups skip `sub T, base, #0x80000` (eliminating 1.28% JIT samples + 1 cycle latency). */
static inline int hv_tlb_phys_table(int table) {
    return table;
}
static inline uint32_t hv_tlb_code(uint32_t slot, int table) {
    return hv_tlb_tmajor ? (uint32_t)hv_tlb_phys_table(table) << HV_TLB_BITS | slot : slot << 2 | (uint32_t)table;
}
static inline int hv_tlb_table_of(uint32_t code) {
    return hv_tlb_tmajor ? hv_tlb_phys_table((int)(code >> HV_TLB_BITS)) : (int)(code & 3u);
}
static inline HvTlbEntry *hv_tlb_at(HvCpu *cpu, uint32_t code) {
    return &cpu->tlb[HV_TLB_ENTRIES - 1u - code];
}
static inline uint32_t hv_tlb_index_of(const HvCpu *cpu, const HvTlbEntry *e) {
    return HV_TLB_ENTRIES - 1u - (uint32_t)(e - &cpu->tlb[0]);
}
static inline HvTlbEntry *hv_tlb_ent(HvCpu *cpu, uint32_t slot, int table) { return hv_tlb_at(cpu, hv_tlb_code(slot, table)); }
/* The tag of an empty entry at tlb[code]. */
static inline uint64_t hv_tlb_none(uint32_t code) {
    uint32_t slot = hv_tlb_tmajor ? code & (HV_TLB_SIZE - 1) : code >> 2;
    return (slot & ~3u) == (0x200u & (HV_TLB_SIZE - 1)) ? HV_TLB_INVALID2 : HV_TLB_INVALID;
}
/* Is this the tag of an empty entry? */
static inline int hv_tlb_is_none(uint64_t tag) { return tag == HV_TLB_INVALID || tag == HV_TLB_INVALID2; }
/* Data-entry (tables 0..2) helpers: RW = page_va - 15 (bit 0 == 1), RO = page_va - 16 (bit 0 == 0). */
static inline uint64_t hv_tlb_tag_va(uint64_t tag) {
    return (tag + HV_TLB_ADJ + 1) & ~((1ull << HV_TLB_PAGE_BITS) - 1);
}
static inline int hv_tlb_is_r(uint64_t tag) { return !hv_tlb_is_none(tag); }
static inline int hv_tlb_is_rw(uint64_t tag) { return !hv_tlb_is_none(tag) && (tag & 1); }

#endif
