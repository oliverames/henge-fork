# Henge Performance Ideas Ledger (iPhone Duo / macOS 27.2)

Living ledger of every optimization and architectural idea investigated across internal codebase audits, cross-emulator studies, and Chickadee measurements (`iPhone19,4`, A20 Pro, iOS 27.4, 4 vCPUs, 8 GB RAM, 1,536 MB JIT, macOS 27.2 `26B123`).

Operating condition: **100% Hot, fixed macOS 27.2 build**. Baseline: settled Hot `win0` (`HV_EL0_WINDOW=0, HV_SHARED_KEEP=1`) = **4.40 ± 0.41** (`105.6 s`, `POST SPAWN_50 = 3.87 ms/spawn`, Speedometer `IPC 1.45–2.00`, `P-IPC 1.76–2.65`, `E-IPC 0.99–1.22`, `P-core 55–69%` cycles). Earlier cooler/Warm scores (`5.29`, `5.04`) are historical context only, not Hot baselines.

Tracked in [oliverames/henge-fork#39](https://github.com/oliverames/henge-fork/issues/39). No rejected idea is deleted; every entry records its status and evidence.

---

## A. Build into the new execution core

| # | Idea | Status | Basis / Evidence |
|---|---|---|---|
| A1 | **Windows-first MMU (relocated per-ASID window + global RO `swin` + lazy 32 GB `win2`, zero `win1` pool, largest-first VA placement)** | Designing (Swing 1) | Inline memory checks are **61% of emitted inline code** (`1.89` of `3.09` words/insn; `35% × 5.4`), and 25.7% of translated-code samples are SW-TLB lookups. Per-process `win1` pool caused 5× `SPAWN_50` regression (`16.3–26.6 ms` vs `3.87–4.53 ms`, `38K vm_remap/s`). `win2=35` failed to reserve in Wave 85 Arm 2 because `swin`/`guard`/`win1` fragmented the 40 GB VA hole at `0x7000000000`. |
| A2 | **ARM64 CMODX-safe fault-driven backpatching (`NOP → B cold_tlb`)** | Designing (Swing 1) | Dolphin/Ryujinx/Dynarmic fastmem pattern adapted for ARMv8 SMP `CMODX`. Permanently heals single-site `SIGBUS` fallback storms (`2,034 ns`/fault; `81–163K/s` in Waves 72–76, `316–795/s` in `win3`) after 3 fallbacks without blacklisting an entire 2 GB slab or stopping vCPUs. |
| A3 | **XNU fixed-kernel `pmap_*` hash-verified mirroring** | Designing / Feasibility check | Fixed macOS 27.2 build means XNU `pmap_enter`/`remove`/`protect`/`switch` bytes never change. Mirroring mapping updates into host windows as XNU makes them could eliminate most of the `348–434K/s` light refills and window faults; architectural TLBI remains the correctness fallback. |
| A4 | **Persistent AOT cache & Signed System Code (guest-ordered, single-copy kernel + shared-cache text)** | Designing (Swing 2 / Product) | Immutable `dyld_shared_cache` accounts for **95.5% of user light fills** (actual executed-instruction share to be measured directly in coverage test). Existing RAM-only `HvTplCache` saves 7–13% translation CPU. Because Oliver's macOS 27.2 (`26B123`) build is fixed, kernel and hot shared-cache pages can be translated once on the Mac from a golden snapshot and shipped as signed read-only Mach-O/framework code (loaded with no debugger/JIT/VPN, validated per page by hash, with indirect data-table chaining/invalidation and `nxnative`-style signed image loading). |
| A4b | **Golden-state InstantResume (`host/snapshot.c`)** | Evaluating now | Boot once, settle, save a golden snapshot (CPUs, RAM, devices, display) + matched APFS disk clone, and resume directly instead of rebooting. Eliminates 3-minute boot + settle storms both for daily use and for fast benchmarking (each save resumed once against its exact matching disk). |
| A4c | **No-JIT mode (signed system code + interpreter for JSC/unknown code)** | Designing / Feasibility check | Enables running Oliver's Mac on iPhone with zero StikJIT, pairing file, or VPN by executing signed kernel/shared-cache code natively and interpreting JSC/unknown code; full speed remains available when JIT is attached for JSC. Needs no-JIT Speedometer floor estimate before committing. |
| A5 | **Two-tier JIT (compact unchained Tier-0 + hot Tier-1) & 3-domain code cache (EL1 / shared / ephemeral JSC)** | Designing | Cold 1-shot blocks churn the 1,536 MB ring (`18–36K` translations/s, 5–7 evictions per Speedometer run, 16–37% retranslation rate). Keeping cold blocks unchained in a small Tier-0 ring and isolating ephemeral JSC code from immutable EL1 and shared-cache code prevents eviction thrash and keeps inter-block jumps within ±128 MB. |
| A6 | **Direct cross-page chaining in verified RO shared-cache chunks & ASID-shared RO blocks/IJC** | Designing | Light branch-cache fills hit `226K/s` (`161K/s` shared-IJC, `173K/s` dead salt). Skipping the 6-word iTLB check on direct branches between confirmed RO `[6, 14 GB)` chunks shrinks branch words (`0.51` w/i) and eliminates per-ASID dead-salt churn. |
| A7 | **Call-continuation blocks (only without code duplication)** | Designing | Rosetta-style paired `BL` + fall-through return target keeps hardware RSB predictions intact and avoids allocating a separate chain slot/block for `pc+4`, strictly constrained so hot code is never duplicated. |
| A8 | **Loop-invariant address hoisting (LICM) + unused-register scratch harvesting** | Designing | Hoists loop-invariant base pointers (`sp`, `x29`, `x19..x27`) once per loop preheader into harvested dead GPRs so inner `[Rb, #imm]` accesses become 1 native load/store; pairs with wider `WinProof` reuse. |
| A9 | **Precise SMC invalidation (no full `ret_tab`/`pic_tab` wipes)** | Designing | Speedometer triggers `300–543/s` SMC events (`hv_ijc_drop_code_page`), each calling `clear_all_asid_ret` + `ret_new`, wiping return predictions across all ASIDs. Filtering to the modified page preserves ~99.9% of return predictions. |
| A10 | **Deferred cross-ASID TLBI** | Designing | `tlbi acks` consume `2.4–7.9%` of 1 CPU on 4 vCPUs (higher under contention). Stamping a lock-free pending invalidation for remote vCPUs currently running a different ASID avoids IPI + `__ulock_wait` until their next `TTBR0` switch. |
| A11 | **Native leaf bulk-memory HLE (`memmove`, `memset`, `memcmp`, `strlen`, `bzero`, `pmap_zero_page`, `pmap_copy_page`)** | Profiling (Swing 3) | Matched strictly by exact guest function bytes in verified RO text, executing page-by-page (16 KB) over guest RAM with full fallback on fault/code-page/watchpoint. Settled `COPY_320MB` measured `10–34 ms` (`9.4–32 GB/s`) vs `8 ms` (`40 GB/s`) on M2 Pro; `SPAWN_50` is `3.87–4.53 ms` vs `1.92 ms` on M2 Pro. |

---

## B. Test separately (useful with either core)

| # | Idea | Status | Basis / Evidence |
|---|---|---|---|
| B1 | **Host-side P/E core QoS steering** | Queued (post-diagnostics) | `RUSAGE_INFO_V6` during settled Hot `diag-win0-A` showed only **55–69% of cycles on P-cores** (`P-IPC 1.76–2.65` vs `E-IPC 0.99–1.22`), with `56–165%` of 400% vCPU idle. Steering the 2 active foreground vCPUs (`WebContent` / main thread) to P-cores and background/idle vCPUs to E-cores must be judged strictly on Hot Speedometer score and `ri_energy_nj`. |
| B2 | **Background Tier-1 compilation & RCU eviction on E-cores** | Queued (pairs with A5) | On A20 Pro (2P+4E) with 4 vCPUs, 2 E-cores sit mostly idle. Dual-mapped StikJIT (`rw_diff`) allows off-thread writes; must be judged on Hot score and energy (extra threads count as costs unless Hot score improves). |
| B3 | **Content-verified `IC IVAU` lazy SMC (`CTR_EL0.DIC=0`)** | Experimental / High risk | Could eliminate write-protection traps on JSC JIT pages, but real Apple Silicon sets `DIC=1` so macOS 27.2 userland compliance must be audited with a hash-mismatch checker before trusting. |
| B4 | **Idle timer coalescing & VSync gating** | Caution / Queued | Must NOT starve `requestAnimationFrame`: Speedometer 3.0's `asyncTime` waits directly on `rAF` + `setTimeout(0)` + `MessageChannel`, so naive 2–5 Hz VSync gating would directly lower Speedometer scores. Safe only for truly idle desktop. |
| B5 | **Native `libcompression` / CommonCrypto HLE & Metal/VideoToolbox zero-copy** | Lower priority (app UX) | Helps real-app responsiveness (app launch, video decode, rendering) rather than Speedometer 3.0; GPU path is already native Metal (`MTLBinaryArchive` active, 60 FPS live Safari, 0 IOSurface errors). |
| B6 | **Separate host processes / iOS app extensions for per-guest-process address spaces** | Short feasibility check | iOS's ~64 GB usable high-VA cap (`0x7000000000–0x8000000000`) is per host process. Hosting guest address spaces in separate app extensions could multiply window VA and isolate faults, but must pass a strict feasibility gate on JIT/signed-code access, shared guest RAM (`mach_vm_remap` / IOSurface / shared file), Jetsam footprint, and cross-process TLBI/signal hand-off cost. Drop immediately if any gate fails. |

---

## C. Only if the old core is kept (parked during rewrite design)

| # | Idea | Status | Basis / Evidence |
|---|---|---|---|
| C1 | **Fix `HV_SWITCH_FLUSH=5` post-switch `HvTlbStash` + `WalkCache` wipe** | Parked (old-core only) | `tlb_flush_user_slots_impl(cpu, 1)` wipes restored `user_fills[]` and `wc_ent[0]` on local `TLBI VMALLE1` right after `tlb_switch_user_impl` restores them (`903/s` in `w85-arm1`). |
| C2 | **`wr_slot` overflow reset + RO L3 neighbor prefill** | Parked (old-core only) | Sticky `0xffffu` `wr_slot` overflow causes `410–474/s` full 49,152-entry TLB scans on code-page protection. |
| C3 | **Compact 16 KB `ret_tab` (`HV_RET_BITS=10`)** | Parked (old-core only) | Frees 112 KB/vCPU L1d/L2 pressure from `ret_tab` (currently `HV_RET_BITS=13`, 128 KB/table). |
| C4 | **QEMU-style 8-entry L1d victim TLB in `hv_refill_thunk` & XOR-folded / 12–13-bit SW-TLB** | Parked (old-core only) | Attacks direct-mapped SW-TLB aliasing and L1d footprint if SW-TLB remains the primary memory path. |

---

## D. Ruled out (with reasons)

| # | Idea | Status | Reason / Evidence |
|---|---|---|---|
| D1 | **Android-style Native Code Execution (NCE) for EL0** | Ruled out | Blocked on stock iOS 27 + TXM: (1) `PROT_EXEC` forbidden outside StikJIT RX region; (2) host iOS `dyld_shared_cache` collides with guest `[6, 14 GB)` at `0x180000000+`; (3) Henge binary sits near guest 4 GB; (4) guest `SVC #0x80` traps into host iOS XNU; (5) ~4–9K process switches/s with no stage-2 / `TTBR0` control. |
| D2 | **`Hypervisor.framework` on iOS** | Ruled out | Not shipped in iPhoneOS 27 SDK; Apple DTS documents it as macOS-only. |
| D3 | **Identity-mapped `[448, 512 GB]` Gigacage heap (`0x7000000000–0x8000000000`)** | Ruled out | Host process VA ends at `0x8000000000`, and `0x1000000000–0x7000000000` (384 GB) is kernel-reserved `prot 0/0 tag 31`. Guest 8 GB RAM and 1.5 GB JIT RW view (`0x7A00000000`) must live inside `0x7000000000–0x8000000000`, so a bit-38 check would collide with Henge's own RAM and JIT memory. |
| D4 | **Guest ADT `cluster-type = "P"/"E"` hints (`host/dt_fixup.c`)** | Ruled out | `vmapple` XNU (`ARM64_BOARD_CONFIG_VMAPPLE`) compiles with `MAX_CPU_CLUSTERS = 1` (`__ARM_AMP__` compiled out); guest kernel ignores heterogeneous cluster hints. |
| D5 | **Direct in-place `LDR`/`STR → B` fastmem backpatching on SMP** | Ruled out | Violates ARMv8 `CMODX` (`CONSTRAINED UNPREDICTABLE` without STW); use CMODX-safe `NOP → B` prefix (A2) instead. |
| D6 | **Mach `EXC_BAD_ACCESS` exception port for fastmem** | Ruled out | Measured **5,210 ns/fault vs 2,034 ns/fault** for POSIX `SIGBUS` (2.56× slower, §3.7 of `performance-iphone-duo.md`). |
| D7 | **Native ARM64 PAC instructions** | Ruled out | PAC already averages only `0.1–0.2` inline words/insn (`1–4%` of instructions); negligible ceiling. |
| D8 | **Move cold stubs out of hot instruction stream** | Already done | `chunk_take` in `core/translate.c` already grows hot code upward and cold stubs downward from opposite ends of each 1 MB chunk. |
| D9 | **Host `HV_EL0_WINDOW=3` (const-VA RO `swin` only)** | Dropped as win | Settled Hot `diag-win3-B1` scored **4.14 ± 0.53** (`107.6 s`, `1.88` memory words/insn) vs settled Hot `diag-win0-A` **4.40 ± 0.41** (`105.6 s`, `1.89` memory words/insn); earlier `3.14` vs `3.01` lead was settle noise. |
| D10 | **Thermal cooling, warm-start tactics, thermal-governor hacks, macOS build changes, or Safari/display downgrades** | Ruled out (constraint) | Fixed operating condition: 100% Hot Chickadee running unmodified macOS 27.2 (`26B123`) and standard Safari. |
| D11 | **Direct guest `LDXR`/`STXR` → host `LDAXR`/`STLXR`** | Ruled out | Any SW-TLB load/spill/interrupt clears Apple Silicon's exclusive monitor (livelock); existing `excl_val` + LSE `CASAL` is optimal. |
| D12 | **Linux-only primitives (`userfaultfd`, `mremap`, `io_uring`, `MPK`, `KSM`)** | Ruled out | Unavailable on iOS XNU. |
| D13 | **Unfixed legacy bugs tracked separately (`HV_SP_TLB=1` EL1 panic, `HV_EL1_WINDOW=33` `c_decompress_page` panic)** | Parked / Open bugs | Wave 84 Arm 2 (`HV_SP_TLB=1`) hit early-boot EL1 panic (`pc fffffe003103eea8 insn e7ffdeff`); Arm 4a (`HV_EL1_WINDOW=33`) hit Desktop `c_decompress_page` panic (isolated via clean Arm 4c with `HV_EL1_WINDOW=0`). Not pursued unless needed for the new core. |
