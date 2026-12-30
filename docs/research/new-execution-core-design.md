# Oliver's Mac: Clean-Slate Zero-JIT Execution Core Design

## 1. Product Goal & Portable Mac UX Targets
Oliver's Mac is a personal signed iOS app (`one .ipa + disk/snapshot`) for iPhone Duo (`Chickadee`, `iPhone19,4`, A20 Pro, iOS 27.4) running macOS 27.2 (`26B123`) on an external monitor with keyboard and mouse — **zero pairing, zero VPN, zero debugger, zero JIT region**, sustained Hot and charging for hours.

| Metric | Today (Measured) | Target (Portable Mac / Neo Bar) | Notes |
|---|---|---|---|
| App tap -> usable desktop | Cold boot ~45–60 s; **InstantResume 1.08–1.20 s** (`2.36–2.51 s` SSH, Mac-only) | **< 3.0 s** from golden snapshot | PCIe BAR restore bug fixed (`hv_pcie_rebuild_bars`); phone timing pending `"phone is free"` |
| Typing & pointer latency | Pointer moves currently trigger full-screen 4K Metal redraws (`pvg_metal.m`); mouse limits in `docs/mouse-on-iphone.md` | **< 16 ms** (1 frame @ 60 Hz) | Overlay `CALayer` cursor eliminates full-screen GPU pass on mouse move |
| App launches (cold / warm) | Mac-only JIT: Terminal `0.74s`/`0.42s`, Mail `0.34s`/`0.35s`, Safari `0.34s`/`0.41s` | **< 1.0 s** cold, **< 0.5 s** warm on Chickadee | 99.85% of app-launch execution is static RO code (AOT-eligible) |
| Window drag & scroll FPS (1440p / 4K) | 60 FPS on 1080p Safari; 4K scaled HiDPI (`6016×3384`) inflated drawables to 163–244 MB | **60 FPS** at 1440p & native 4K | Drawable clamping + 8-vsync display-link hysteresis landed in `devices/pvg_metal.m` |
| 30 / 60 min sustained Hot + memory | Chickadee 8 GB + 1.5 GB JIT: `4.72 GiB` phys, `3.47 GiB` before Jetsam | **Flat throughput at 30/60 min**, `> 3.5 GiB` Jetsam headroom | Dropping 1.5 GB StikJIT frees ~1.5 GB RAM + 4 GB high-VA; `CmdDiscard` volatile saves 100–400 MB |
| Speedometer 3.0 (Hot, 4 vCPU, 8 GB) | Chickadee old JIT `win0`: **`4.40 ± 0.41`** (`105.6 s`); MacBook Neo ref: **`48.6–50.4`** | **20–40+ (pushing toward Neo)** | Requires cutting hot code + MMU overhead + EL1/runtime cost together |

---

## 2. Empirical Measurements Driving the Architecture

### 2.1 Why `win3` Emitted `1.88` vs `win0`'s `1.89` Memory Words (Code Ground Truth)
In `core/translate.c:3050`:
```c
if (win == 1 && win_bits == 3 && !swin_hot) win = 0;
```
`swin_hot` is true **only** for compile-time constant-VA loads inside confirmed-RO `[6 GB, 14 GB)` (`< 2%` of all memory instructions). The remaining ~98% of loads and stores fell straight back to the full 5.4–5.6 word inline SW-TLB sequence, which is why `diag-win3-B1` scored `4.14 ± 0.53` vs `diag-win0-A` `4.40 ± 0.41` (no gain; `win3` dropped). Conversely, Mode 2 (`HV_EL0_WINDOW=2`) inflated cold code ~3× (`8.4–9.3` vs `2.7–3.0` words/insn) because every memory instruction emitted a ~60-word private cascading cold fallback (`cold_win2b` -> `cold_win1` -> `cold_swin` -> `cold_win2` -> `cold_full` SW-TLB) and eagerly attached/flushed `win1` on short-lived processes (`SPAWN_50` regressed 5×).

### 2.2 Real Guest Execution Coverage (`golden.snap`, `HV_PROF_ALL=1`)
| Workload | Shared Cache `[6–14 GB)` | Kernel (`EL1`) | Low Binaries `[4–6 GB)` | Other Non-SMC | JSC JIT / SMC | **Total Static RO** |
|---|---:|---:|---:|---:|---:|---:|
| **Desktop apps** (Terminal/Mail/Safari/Finder, 114,389 samples) | **56.73%** | **33.57%** | **9.55%** | 0.04% | **0.12%** | **99.85%** |
| **Speedometer 3.0** (123,229 samples) | **62.11%** | **23.26%** | **4.91%** | 2.03% | **7.69%** | **92.31%** |

**Exact 16 KB Guest Page Counts Required for Signed AOT Coverage:**
| Region | 90% Coverage | 95% Coverage | 99% Coverage | 100% Observed | Full Snapshot (`snap_extract`) |
|---|---:|---:|---:|---:|---:|
| **Kernel (`EL1`) — Desktop** | 20 pg (`0.31 MB`) | 28 pg (`0.44 MB`) | **50 pg (`0.78 MB`)** | 148 pg (`2.31 MB`) | **2,608 pg (`40.8 MB`)** |
| **Kernel (`EL1`) — Speedometer** | 16 pg (`0.25 MB`) | 25 pg (`0.39 MB`) | **55 pg (`0.86 MB`)** | 143 pg (`2.23 MB`) | 2,608 pg (`40.8 MB`) |
| **Shared Cache — Desktop** | 250 pg (`3.91 MB`) | 551 pg (`8.61 MB`) | **1,729 pg (`27.02 MB`)** | 2,377 pg (`37.14 MB`) | — |
| **Shared Cache — Speedometer** | 871 pg (`13.61 MB`) | 1,367 pg (`21.36 MB`) | **2,633 pg (`41.14 MB`)** | 3,398 pg (`53.09 MB`) | — |
| **Low Binaries `[4–6 GB)` — SP3** | 99 pg (`1.55 MB`) | 155 pg (`2.42 MB`) | **299 pg (`4.67 MB`)** | 359 pg (`5.61 MB`) | — |

**Key takeaway:** ~`48 MB` of guest code (~`120–160 MB` of compact signed ARM64 AOT code) covers **99%+ of Desktop AND 92% of Speedometer 3.0** (and **~99.5% of Speedometer** if JSC runs in AOT-compiled WebKit LLInt!).

### 2.3 Dynamic Memory Access Distribution (`HV_MEM_RANGE_STATS=1`, Speedometer 3.0, ~1.0B accesses/s)
- **Privilege split:** EL0 = **`70–83%`**, EL1 = **`17–30%`**.
- **EL0 breakdown (`667–862M` accesses/s):**
  - **`[4–6 GB)` (stacks, binary globals, low heap): `55.9% – 74.0%`**
  - **`[6–14 GB)` (dyld shared cache): `10.2% – 22.3%`**
  - **`[448–480 GB)` (Gigacage lower): `3.2% – 12.9%`**
  - **`[480–512 GB)` (Gigacage upper): `7.2% – 15.3%`**
  - **All other ranges (`0–4G`, `14–64G`, `64–448G`, `>=512G`): `< 0.2%`**
- **Critical insight:** **`[4–6 GB)` + `[6–14 GB)` = `80% – 88%` of ALL dynamic EL0 memory accesses in just `10 GB` of VA!**

### 2.4 Speedometer 3.0 `Sync` vs `Async` Split (Mac-only, `sp3_report.json`)
- **Sync: `2,659.7 ms (64.1%)`**, **Async: `1,490.6 ms (35.9%)`** (total `4,150.3 ms`, score `5.67 ± 0.49`).
- Sync DOM/JS execution is the majority bottleneck (64.1%); Async layout/paint/rAF is 35.9% (highest on `NewsSite-Nuxt` 86% Async and `NewsSite-Next` 65% Async).

### 2.5 Golden-State InstantResume & Slide Stability
- Fixed critical PCIe BAR restore bug in `host/snapshot.c` (`hv_pcie_rebuild_bars(b->pcie)` after `load_devices()`): previously `nactive_bars == 0` broke all PCI MMIO and caused a 1M/s IRQ storm on INTID 70.
- Verified across 2 independent APFS-cloned resumes (`HV_SNAPSHOT_ALLOW_CLONE=1`):
  - **Restore time:** `1.08–1.20 s` for 8 GB RAM (`2.8 GB` compressed LZ4 snapshot, `2.36–2.51 s` to live SSH, display & `HTTP/2 200` network recovered immediately).
  - **Slide stability:** `libsystem_kernel.dylib __TEXT = 0x184dbb000–0x184dfa000`, `getpid = 0x184dbc164` — **100% bit-identical across Base, Resume 1, and Resume 2**.

---

## 3. Clean-Slate Execution Core Architecture

### 3.1 Execution Modes & "iPhone Rules" Mode (`HV_IPHONE_RULES=1` / `HV_NO_JIT=1`)
- **Old JIT core remains default** on Mac/CI for lockstep correctness comparison and regression testing.
- **`HV_IPHONE_RULES=1` (Zero-JIT Mode):** skips `hv_jit_init` completely (zero `MAP_JIT`, zero RWX memory, zero 1.5 GB JIT allocation, freeing ~1.5 GB RAM and 4 GB high-VA on Chickadee). Every guest instruction executes via **Signed RO AOT Mach-O modules (`core/aot.c`)** or the **146 MIPS zero-JIT interpreter (`core/interp.c` + `core/interp_simd.S`)**.

### 3.2 Swing 1: Direct Hardware-Window Memory Path (`core/window.c` + AOT `--mem=win1`)
- **Target:** Cut memory inline words/insn from `1.89` (61% of hot code) to **`<= 0.8`** (`1–2` host words per hot EL0 access), eliminate the 60-word private cold fallback bloat, and cover **80–88%+** of dynamic EL0 accesses inside Chickadee's 64 GB high-VA space (`0x7000000000–0x8000000000`).
- **VA Layout (Zero-JIT Chickadee = ~52 GB free high-VA after 8 GB RAM + 4 GB Metal headroom):**
  1. **Largest-first VA bin-packing** (already landed in `core/window.c`): reserve big `win2` slabs first (e.g., 1×32 GB or 2×8 GB for Gigacage `[448–512 GB)`), then 1×8 GB global RO `swin` (`[6–14 GB)`), then lazy-promoted 2 GB `[4–6 GB)` `win1` slots (ONLY for long-lived hot processes with high refill counts — never eagerly attached to short-lived `/bin/true` spawns, keeping `SPAWN_50` near native!).
- **Hot Code Sequence (No Inline SW-TLB Fallback):**
  - Keep `x13` pinned to active window base (`cpu->win_base` for `[4–6 GB)` stack/low data, or `cpu->win2_base` for heap).
  - First access on an unproven base: `ubfx x12, xN, #31, #33; sub x12, x12, #2; cbnz x12, cold_stub; ldr xT, [xN, x13]` (3–4 words; **0 SW-TLB memory loads**).
  - Subsequent accesses on a proven base (`sp`, `x29`, or any base within ±16 KB guarded by symmetric 32 KB `WGUARD`): **1 single host instruction (`ldr xT, [xN, x13]`)**!
  - Cold fallback: **2-word shared stub** (`bl __aot_slow_mem`) calling into `hv_mem_emulate` / SW-TLB helper — eliminating the 3× cold-code expansion of old Mode 2!
- **Correctness & Coherence:**
  - **Permissions / CoW / SMC:** RO and `code_pages[pg] != 0` pages map `PROT_READ` only; writes fault (`SIGBUS`) -> cold fallback -> `hv_mem_emulate` triggers CoW/SMC invalidation.
  - **4 KB / 16 KB / MMIO / Watchpoints:** Unmapped or non-16 KB pages fault to cold fallback; `watch_va`/`watch_pa` bypasses windowing.
  - **TLBI & Process Switches:** `HvWindow` slots are keyed by `ttbr0` and stay warm across context switches; TLBI drops only the affected VA range (`mmap(PROT_NONE, MAP_FIXED)`).
  - **Fixed-Kernel `pmap_*` Mirroring (Phase 2 optimization):** Match XNU `pmap_enter_options_internal` / `pmap_remove_options` / `pmap_protect_options` by verified content hash in the AOT kernel and proactively update host window mappings, cutting `SIGBUS` page-fault traps by an order of magnitude while keeping architectural TLBI + `SIGBUS` as the 100% sound fallback.
- **Swing 1 Go/No-Go Gate:** Memory words/insn `<= 0.8` (from `1.89`), total host instructions `-20%+`, and Hot Speedometer + `SPAWN_50` improve cleanly beyond run-to-run spread across two alternating pairs.

### 3.3 Swing 2: Offline macOS-Agnostic Signed AOT (`tools/snap_extract` + `tools/henge_aot` + `core/aot.c`)
- **Version-agnostic input:** `tools/snap_extract` reads ANY `HENGESN1` snapshot (walking guest `TTBR1`/`TTBR0` page tables) + profile/dyld-cache inputs -> `.aotpages` bundle. Upgrading macOS on a clone requires only re-running the extractor + AOT compiler.
- **One-to-one guest-ordered layout (Rosetta 2 principle):** Every guest instruction inside a 16 KB page is translated once in original guest order -> zero superblock tail duplication, dense I-cache locality.
- **Zero code patching at runtime:**
  - Intra-page and cross-page direct branches (`B`, `BL`, `B.cond`, `CBZ`, `TBZ`) inside the same immutable RO AOT module resolve statically to PC-relative ARM64 branches (zero chain slots, zero `exec_tag` checks).
  - `exit_req` checks emitted ONLY on backward branches (loop back-edges) and indirect branches — zero checks on forward branches.
  - Indirect branches (`BR`/`BLR`/`RET`) and cross-module edges dispatch purely through data tables (`ret_tab`, `ijc`, and per-module `HvAotImports` bound once at `dlopen` time).
  - Every 16 KB AOT page carries `(guest_va, fnv1a_64_hash, flags)`. Before first entry to a physical page, `core/aot.c` verifies the 16 KB RAM content hash once and caches the result against `(ram_page, page_gen)`. Any mismatch (reboot with new slide, modified code, unknown binary) seamlessly falls back to `core/interp.c`.

### 3.4 Zero-JIT Interpreter & Runtime-Generated Code (`core/interp.c` + `core/interp_simd.S`)
- **Built and verified:** `core/interp.c` + `8,792` static RO canonicalized SIMD/FP/Crypto thunks (`core/interp_simd.S`, 104 KB, zero W^X) passed **43/43 differential lockstep tests** against Henge's JIT at **145.99 MIPS** on M2 Pro.
- **WebKit/JSC with zero JIT:** Two complementary paths to benchmark directly:
  1. `JSC_useJIT=0` (WebKit's LLInt lives inside the dyld shared cache -> 100% signed AOT execution, zero interpreter fallback!).
  2. Default `JSC_useJIT=1` with the 7.69% JSC JIT pages running in `core/interp.c` (or captured-AOT for hot JSC stubs if needed).

### 3.5 Swing 3: Verified Native Bulk-Memory HLE (`core/hle.c`)
- **Built and verified:** `test_hle` passed for multi-page overlapping `memmove`/`memcpy`, `memset`, `bzero`, `memcmp`, `strlen`, code-page write protection refusal, and exact byte-hash matching.
- Golden-snapshot `libsystem_platform` entry VAs captured (`_platform_memmove 0x189dc9d60`, `_platform_memset 0x189dc9a90`, `_platform_bzero 0x189dc9a30`, `_platform_memcmp 0x189dc7170`, `_platform_strlen 0x189dc6b40`) for byte-hash extraction & AOT call-site hooking.

### 3.6 External Display (1440p / 4K) & Ruled-Out Dead Ends
- Full audit in `docs/research/display-1440p-4k-audit.md`; Fixes #1 (physical-pixel `drawableSize` clamp) and #5 (8-vsync `CAMetalDisplayLink` hysteresis) already applied in `devices/pvg_metal.m`. Next display wins: overlay `CALayer` cursor + `op == 0x3f` `MTLPurgeableStateVolatile`.
- **Ruled out:** App-extension multi-process isolation (Jetsam caps + 77.7K/s EL1 SVC/copyin/out IPC), identity-mapped `[448–512 GB]` heap (collides with 8 GB RAM in 64 GB VA), Hypervisor.framework on iOS, native EL0 execution (NCE).

---

## 4. Time Budget, Expected Gains & Falsification Tests

| Time Bucket (Settled Hot `4.40` Baseline) | Current Share | New Core Attack | Target Reduction |
|---|---:|---|---:|
| EL0 translated code (memory checks + expansion) | ~50% | Swing 1 hw windows (80–88% EL0) + 1:1 guest-ordered AOT | **2.5–3.5×** |
| EL1 kernel translated code | ~20% | Signed AOT kernel (55 hot pages = 99%) + direct cross-page `B`/`BL` + `bzero`/pmap HLE | **2.0–2.5×** |
| Henge C runtime + SW-TLB refills + translation + evictions | ~25% | Zero runtime translation/eviction (100% AOT) + hw windows cut refills + bulk-mem HLE | **3–5×** |
| Host OS / display / off-CPU / P-core placement | ~5% + async | 4K cursor CALayer + display-link hysteresis + QoS P-core pinning | Removes async/thermal tax |

**Cheapest Falsification Tests (Executed / Queued):**
1. **Zero-JIT interpreter correctness:** Lockstep checker (`test_lockstep`) — **PASSED 43/43 (146 MIPS)**.
2. **Signed RO AOT correctness & expansion:** `test_aot` (signed `.dylib`, zero `MAP_JIT`) — **in verification**.
3. **Golden-state InstantResume + slide stability:** 2 independent clones — **PASSED (`1.08–1.20 s`, identical slides)**.
4. **Signed framework loading on Chickadee with no debugger (1-page, then 200–500 MB):** `ios/SignedAOTSpike` — **ready for `"phone is free"`**.
5. **Swing 1 go/no-go:** Real macOS 27.2 Speedometer + `SPAWN_50` on Mac & Chickadee comparing `--mem=win1` vs `--mem=swtlb` vs old JIT.
