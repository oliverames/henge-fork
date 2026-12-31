# Oliver's Mac: Zero-JIT Signed-AOT Execution Core Runbook

> **Living runbook** — re-read this file after any context compaction so the goal, architecture, invariants, and dated progress log stay intact across a long build.

## 0. Final Summary (2026-12-31 07:40 ET, branch `exp/new-core-swing1`)

> **Repository rule:** New-engine work lives on `origin` (`oliverames/henge-fork`, branch `exp/new-core-swing1`) only. Never merge into `main`, and never push, PR, or open issues to `upstream` (`Leviidev/Henge`); `upstream` push URL is set to `DISABLED`. macOS binaries, snapshots, disk images, and generated AOT bundles stay local and off GitHub.

### Results Table (Speedometer 3.0, 4 vCPUs, 8 GB RAM)

| Platform / Mode | Build / Bundle | Speedometer 3.0 | Steady-State / Peak | Sync / Async | Exec Split (AOT / JIT / Interp) | Notes |
|---|---|---|---|---|---|---|
| **Mac — Reference JIT (`win0`, JSC JIT ON)** | `golden.snap`, `--no-pvg` | **`5.80 ± 0.75`** | — | `2,736.5 / 1,455.7 ms` | `0% / 100% / 0%` | `PRE_SPAWN_50 8.84 ms`, `COPY_320MB 41.50 ms` |
| **Mac — Reference JIT (`win1=34`, JSC JIT ON)** | `golden.snap`, `--no-pvg` | **`6.47 ± 1.08`** | peak `7.96` | — | `0% / 100% / 0%` | `37` evictions (`1,007 ms`) |
| **Mac — Reference JIT (`win0`, JSC JIT OFF)** | `golden.snap`, `--no-pvg` | **`2.89 ± 0.12`** | — | `8,462.2 / 2,268.0 ms` | `0% / 100% / 0%` | `0` JS JIT regions (`vmmap`), no-JIT cost `2.01x` |
| **Mac — Boost (`win1=34`, JSC JIT ON)** | `ed7ec89` + `aot-win1-x28` (`59,405` pg) | **`7.66 ± 1.01`** | ss **`8.29`** (`8.35` iters 3–9) / peak **`8.71`** | `2,277.9 / 1,119.8 ms` (`x28`: `1,977.8 ms` Sync, peak `8.75`) | **`90.8–91.9% / 8.1–9.2% / 0.0%`** | `0` hash mismatches, `SVC/ERET 204K/s`, `SETTLED=0` (14h-old `golden.snap`) |
| **Mac — Tap and go (Zero-JIT, `win1=34`, JSC JIT OFF)** | `ed7ec89` + `aot-win1-x28` (`59,405` pg, `HV_IPHONE_RULES=1`) | **`4.61 ± 0.20`** | ss **`4.72`** / peak **`4.96`** | `5,032.3 / 1,498.4 ms` | **`99.7% / 0.0% / 0.3%`** | `0` bytes JIT, `0` JS JIT regions, **`+59.5%`** over Ref JIT (JSC JIT OFF), `SETTLED=0` |
| **Chickadee — Reference JIT (`win0`, Hot, settled)** | Wave 84/prior (`chk2_ref_win0`) | **`4.48`** (prior `4.40 ± 0.41`) | — | — | `0% / 100% / 0%` | `s% 15%`, `IPC 2.21`, `energy 1.53 W` |
| **Chickadee — Boost (`win1=8`, Hot, old pre-`fca6362` build)** | `build 101` + `ios-aot-fw-g4` (`13,236` pg) | **`2.67`** | — | — | `65.5–68.7% / 31.3–34.5% / 0.0%` | Old 16-bit PIC slide bug (`pic 294K/s`), `pool 82–85%` (`36.7K/s` maps + `78.6K/s` `w1n` fallbacks, `s% 110%`), `16.5K` mismatches; `ed7ec89` not yet run on phone |
| **Chickadee — Tap and go (Zero-JIT, Hot)** | `build 101` + `ios-aot-fw-g4` | **No score yet** | — | — | — | Timed out at `540 s` because `spotlightknowledged.updater` took `312–372%` CPU (`chk3_tap_clean`); `ed7ec89` + `golden5` not yet run |
| **MacBook Neo reference** | Native | **`~48.6–50.4`** | — | — | Native | `SPAWN_50 ~1.7 ms`, `JSC_20M ~29 ms` |

### What Works, What Is Broken, and Known Bugs
- **What works:**
  - Full Zero-JIT signed-AOT execution core (`core/aot.c`, `core/interp.c`, `core/hle.c`, `tools/henge_aot.c`), passing `test_aot` (`0` failures; `bench_mem_stream 0.21 ms` = `1.29x` Ref JIT), `test_hle`, `test_lockstep` (`43/43`), and `test_exc` (`275/275`). Zero NEON / zero libc verified via `objdump` on both macOS and iOS `aot.o`.
  - Swing A1 same-base consecutive `win1` + `cold_swtlb` coalescing (`995116b`), Big Swing B1 Zero-NEON `_hv_aot_helper_thunk` + GPR-only HLE + Zero-NEON `Laot_sm_fast_mem` group drain + `_hv_exit_saved` (`ed7ec89`), 20-bit signed `--pic` slide (`fca6362`), and 15% unplugged low-battery auto-suspend guard (`ddc4f73`).
  - InstantResume 8 GB save/restore works on both Mac (`1.1–1.2 s`) and Chickadee (`1.75–2.1 s`). Chickadee currently has a fresh `golden5` snapshot (`resume.hsnap`, `3.19 GB`, Spotlight/Siri disabled, exact slides `SC_SHIFT=-0x1ea8000`, `KERN_SHIFT=-0x168000` from `cpu0 vbar_el1=0xfffffe00221d8000` and `CHICK_MEMMOVE_VA=0x187f21d60`), and Henge is closed cleanly.
- **Overnight Chickadee restart root cause (2026-12-31 03:35:48 AM):**
  - **Battery exhaustion** (`LowBatteryLog-2026-12-31-033548.ips`, `Capacity: 1`, `Voltage: 3127 mV`, `Foreground: com.oliverames.henge`, `FBSystemApp-PreventIdleSleep heldFor: 04:57:56`). Zero kernel panics, zero thermal shutdowns, zero Jetsam kills of Henge. Guarded in `ddc4f73` (`SessionView.swift` auto-suspends when unplugged battery `<= 15%`) and `trap EXIT` stop in `run_chickadee_arm.sh`.
- **What is broken / known bugs:**
  1. **Phone 3-way on `e144c70` not yet completed:** `ios-aot-fw-g5` build was cancelled for wrap-up; `Henge.app` on Chickadee (`e144c70`) currently has no AOT frameworks embedded.
  2. **`run_chickadee_arm.sh` reverse SSH proxy (`ssh -R 8765` over Tailscale):** Stalled Safari on `chk5_ref_win0` (`16%` CPU, SSH timeout after `148 s`). Fix: run `sp3_proxy.py` + `~/.sp3_cache` locally inside the guest (zero Tailscale tunnel) or use direct `browserbench.org` with Safari DOM/screenshot extraction.
  3. **`defaults write .../com.apple.Safari` TCC error over SSH:** Fails with `Could not write domain` (harmless because `defaults write -g LDMGlobalEnabled -bool true` succeeds and disables JSC JIT; remove the container plist writes to keep logs clean).
  4. **Mac-to-phone window pool gap (`HV_EL0_WINDOW=8`):** Fits only `5 x 8 GB [4, 12 GB)` windows on Chickadee (`61–85%` pool hit vs `99%` on Mac), driving `36K–82K` `vm_remap`/s and `110%` host kernel CPU on the old build. Needs measurement on `e144c70` (`win_rw_mask` + 20-bit PIC + Swing A1 + Zero-NEON helper) and comparison against `HV_EL0_WINDOW=2` / `swin` or `HV_EL0_WINDOW=0`.
  5. **Swing A2 (`--el0-cross-page-l2`) parked (not committed):** Skipping `pte == 0` demand-paged shared-cache pages in `aot_verify_l2_chunk` risks jumping into unverified overlay pages; re-enable only with strict `n_unmapped == 0` verification and lock-free `l2_missing_idx` retry.
  6. **System-scale corruption soak test not yet run** (checksum large tree + C build + Python test suite comparing Tap-and-go / Boost vs Reference JIT).

### Exact Commands to Rebuild Signed Bundles and Rerun Benchmarks

```bash
# 1. Build Mac host tools + unit/lockstep tests
cd /Users/oliverames/Developer/Projects/henge/henge
make -j10 build/hengevm build/henge_aot build/test_aot build/test_hle build/test_lockstep build/test_exc
./build/test_aot && ./build/test_hle && ./build/test_lockstep && ./build/test_exc

# 2. Rebuild signed iOS AOT frameworks for Chickadee golden5 (exact slides: SC=-0x1ea8000, KERN=-0x168000)
python3 ~/Claude/henge-mac-work/make_chickadee_aot.py \
  --sdk iphoneos --sc-shift -0x1ea8000 --kern-shift -0x168000 \
  --max-sc 16500 --max-pic 2400 --win-bits 8 \
  --out-dir ~/Claude/henge-mac-work/ios-aot-fw-g5

# 3. Build iOS static libs + Henge.app with embedded signed AOT frameworks, and install in place on Chickadee
make -j10 ios-lib
SLOT=/Users/oliverames/Developer/Projects/personal-plugins/plugins/apple-development/skills/apple-dev/build-slots/scripts/slot-run.sh
DEV=00008160-00100CA20260000A
HV_EMBED_AOT_DIR=$HOME/Claude/henge-mac-work/ios-aot-fw-g5 \
"$SLOT" henge-ios xcodebuild -project ios/Henge.xcodeproj -scheme Henge -configuration Release \
  -destination "platform=iOS,id=$DEV" -derivedDataPath build/ios-dd \
  DEVELOPMENT_TEAM=84M4ZF255G CODE_SIGN_STYLE=Automatic "CODE_SIGN_IDENTITY=Apple Development" \
  HENGE_BUNDLE_IDENTIFIER=com.oliverames.henge HENGE_ENTITLEMENTS=Henge/Henge.dev.entitlements \
  -allowProvisioningUpdates build
xcrun devicectl device install app --device "$DEV" build/ios-dd/Build/Products/Release-iphoneos/Henge.app

# 4. Run Chickadee 3-way (fix sp3_proxy.py to run locally inside guest first!)
SCRATCH=/Users/oliverames/.gemini/antigravity/brain/2ed59acc-672a-411f-9c71-337146bad174/scratch
"$SCRATCH/run_chickadee_arm.sh" chk5_ref_win0 ref 0
"$SCRATCH/run_chickadee_arm.sh" chk5_boost_g5 boost 0
"$SCRATCH/run_chickadee_arm.sh" chk5_tap_g5 tap 1

# 5. Rerun Mac Boost & Tap-and-go benchmarks on aot-win1-x28
AOT_LIST=$(ls ~/Claude/henge-mac-work/aot-win1-x28/*.dylib | paste -sd: -)
"$SCRATCH/run_mac_sp3.sh" boost_x28b_sp3 0 360 HV_AOT="$AOT_LIST" HV_EL0_WINDOW=34 HV_SHARED_KEEP=1 HV_QOS=ui HV_THERMAL_GOVERNOR=0
"$SCRATCH/run_mac_sp3.sh" tap_x28b_sp3 1 360 HV_IPHONE_RULES=1 HV_AOT="$AOT_LIST" HV_EL0_WINDOW=34 HV_SHARED_KEEP=1 HV_QOS=ui HV_THERMAL_GOVERNOR=0
```

### Next Steps (In Order)
1. **IPSW-based position-independent (`--pic`) workflow (do not build yet; target UX):** Deliver the same download, install, prepare, and launch flow Henge already has, on the new engine, with no pre-configured golden snapshot:
   - On the phone: download the macOS IPSW and install as today (JIT or interpreter, since nothing is prepared yet).
   - On a Mac, once: one command takes the same IPSW, extracts the kernel and dyld shared cache from it, builds position-independent signed bundles (`--pic`, so no golden snapshot or fixed slides are needed), and embeds them in the app.
   - The hot-page list per macOS build is addresses only, so it can live in the repository; Apple's code and built bundles stay local and off GitHub.
   - Open questions to test first: whether iOS will `dlopen` a signed framework from outside the app bundle (avoiding reinstalling the app), how slow macOS install is in the interpreter with zero JIT, and how much `--pic` costs compared to fixed slides.
2. **Fix `run_chickadee_arm.sh` / `run_ios_arm.sh` proxy delivery** (copy `sp3_proxy.py` + `~/.sp3_cache` directly into Chickadee's guest `/tmp/` so Safari hits local `127.0.0.1:8765` with zero `ssh -R` Tailscale stall, and drop the TCC-blocked container `defaults write` lines). *(Sanitized `tools/aot-pipeline/run_ios_arm.sh` already uses local guest proxy.)*
3. **Finish building `ios-aot-fw-g5`** (`19,945` Swing A1 pages matched to `SC_SHIFT=-0x1ea8000`, `KERN_SHIFT=-0x168000`, dedicated `HengeAOTLLInt.framework`), embed into `Henge.app` (`e144c70`), and install in place on Chickadee (preserving `golden5` `resume.hsnap`).
4. **Run the settled, Hot 3-way on Chickadee from `golden5`** (Reference JIT `win0`, Boost, Tap and go with verified `0` JS JIT regions) and record exact JSON scores, Sync/Async, thermal state, `ri_energy_nj`/W, IPC, window pool hit rate, `SIGBUS`/`vm_remap` rates, kernel `s%`, and AOT/JIT/interp split. Also check `/Users/oliverames/Claude/2026-12-30-henge-steering/inbox.md` after each run.
5. **Close the Mac-to-phone gap using those measurements** (e.g., if `HV_EL0_WINDOW=8` still thrashes `5 x 8 GB` windows with high `s%`, test `HV_EL0_WINDOW=2` / `swin` or `HV_EL0_WINDOW=4` + AOT coverage gaps; test unplugged zero-debugger Tap-and-go icon launch).
6. **Run the system-scale corruption soak test** (large file-tree SHA-256, C compile, Python test suite diffed between Reference JIT and Tap-and-go/Boost) before landing further fast paths (strict `n_unmapped == 0` L2 cross-page `B`/`BL`, EL1 kernel `kwin`/HLE).

### Inventory of `~/Claude/henge-mac-work` (644 GB logical / APFS clones — nothing deleted)
- **KEEP (needed to continue):**
  - `golden.snap` (`2.8 GB`) + `vm-pvg-frozen/` (`64 GB` APFS clone): Mac golden snapshot + matching disk template.
  - `aot-win1-x28/` (`10 GB`): current best Mac Swing A1 dylib set (`7.66` Boost / `4.61` Tap-and-go).
  - `captured_v3/` (`1.3 GB`), `captured_delta/` (`348 MB`), `aot-v5/` (`8.8 GB`, manifests `sc_v5_*.manifest`, `pic_v5_*.manifest`), `aot-v4/kern_v4.manifest`, `llint_11pg.manifest`, `hot_sample_pages.json`, `aot-build/hle_rules.txt`, `aot-build/hle_rules_kern.txt`: source binary captures, manifests, and HLE signatures needed by `make_chickadee_aot.py`.
  - `make_chickadee_aot.py`: iOS signed AOT framework builder (updated for dedicated `HengeAOTLLInt` + multi-shard PIC).
  - `sp3_boost_x28b_sp3.json`, `sp3_tap_x28b_sp3.json`, `sp3_ref_jit_on.json`, `sp3_ref_jit_off.json`, `prof_boost_x25_real.sample.txt`: verified Mac benchmark JSONs & 1,000 Hz profile.
- **CAN DELETE (stale/intermediate — safe to remove when reclaiming space):**
  - `vm-run-zerojit_win1_v7_sp3/`, `vm-run-mac_v6_tap/`, `vm-run-mac_v6_boost/`, `vm-run/`, `vm-pvg-frozen2/`, `vm-hvf/`, `vm-golden-frozen/`, `vm-golden/` (stale APFS VM clones).
  - `aot-win1-x26/` (`11 GB`), `aot-win1/` (`11 GB`), `aot-win1-v7/` (`9.6 GB`), `aot-v5/*.dylib` (old pre-Swing-A1 Mac dylibs — keep `aot-v5/*.manifest`!), `aot-build/*.dylib` (`~2 GB` old Mac dylibs — keep `hle_rules*.txt`!).
  - `ios-aot-fw/` (`1.3 GB`), `ios-aot-fw-v4/` (`2.2 GB`), `ios-aot-fw-g4/` (`2.2 GB`), `ios-aot-fw-g5/` (`3.6 GB`, partial cancelled build), `ios-aot-manifests/`, `aot-v7-manifests/`, `captured/` (`1.1 GB`, superseded by `captured_v3/`).
  - Older `sp3_*.json`, `*.log`, `cmd_*.txt`, `aot_llint_*.dylib`.

---

## 1. Product Goal & Bar
- **Product:** A personal iOS app for Oliver's iPhone Duo (`Chickadee`, `iPhone19,4`, A20 Pro, iOS 27.4) that *is* his Mac (`macOS 27.2`, build `26B123`). Plug into any monitor + keyboard + mouse, tap the app, and macOS resumes from a saved state (or boots if none exists). Simple controls for sleep, hibernate, and shut down. Lives in **one signed `.ipa` + its disk/snapshot**.
- **Zero-JIT Constraint:** **No pairing, no VPN, no debugger, no JIT region.** Every instruction executed on the phone is either **code-signed AOT ARM64 code** (compiled offline on MacBook Pro and embedded as signed frameworks/dylibs) or a **fast interpreter** for unknown/ephemeral code (or captured/pre-translated code).
- **Performance Bar:** MacBook Neo-level performance (~48–50 Speedometer 3.0, crisp native-feeling desktop, sustained Hot and charging for hours).
- **Fixed Rules:**
  1. **Never** write to, move, or boot from `backups/2026-11-13-macos-27.2-post-onboarding-ssh-tailscale`. Always work on APFS `cp -c` clones under `~/Claude/henge-mac-work/`.
  2. **Never** push Oliver's data, credentials, disk images, snapshots, or Apple's code/AOT translations to GitHub, CI, or any outside service. Only source code/tools/docs we write go to `oliverames/henge-fork`.
  3. **Phone rule:** Hands off Chickadee until Oliver says `"phone is free"`.
  4. **Mac rule:** Never run GPU/Metal random-input fuzz tests (`test_graphics_bounds` / fuzzers) on Oliver's Macs.

## 2. Reference Numbers (Settled, Hot, 4 vCPUs, 8 GB RAM)
- **Chickadee settled Hot baseline (`win0`, `HV_EL0_WINDOW=0, HV_SHARED_KEEP=1`):**
  - Speedometer 3.0: **`4.40 ± 0.41`** (`105.6 s`), `IPC 1.45–1.53` (`P-IPC 1.76–1.88`, `P-core 55–69%`), `3.09` inline words/insn (`memory 1.89 = 61%`).
  - Microbenchmarks: `JSC_20M 4–5 ms`, `CHASE_4M 20 ms`, `CHASE_32M 35 ms`, `COPY_320MB 13 ms`, `GETPID_100K 11.8 ms`, `SPAWN_50 3.87–6.75 ms`.
- **MacBook Neo reference:** Speedometer 3.0 ~`48.6–50.4`, `SPAWN_50 ~1.7 ms`, `JSC_20M ~29 ms`.
- **Native M2 Pro reference:** `JSC_20M 6–7 ms`, `CHASE_4M 16 ms`, `CHASE_32M 78 ms`, `COPY_320MB 8 ms`, `GETPID_100K 4.8 ms`, `SPAWN_50 1.92 ms`.

## 3. Target Architecture (Zero-JIT Signed AOT + Direct Memory + InstantResume)

### Pillar 1: Golden-State InstantResume (`host/snapshot.c`)
- Boot once on MacBook Pro with deterministic hardened guest (no `SoftwareUpdate` / `STExtractionService` cryptex staging; fix `dt_fixup` early-boot race so `ignition` never fails Full Security).
- Settle, save 8 GB `golden.snap` (`HENGESN1` LZ4 sparse), and verify identical kernel slide (`kslide`) and dyld shared-cache base across resumes.
- On Chickadee: tap app -> restore `golden.snap` -> desktop in seconds, with fixed kernel & shared-cache slides matching the signed AOT image.

### Pillar 2: Offline AOT Compiler & Signed Mach-O Image (`tools/henge-aot` + `core/aot.c`)
- **Zero code patching at runtime:** All AOT code is immutable `PROT_READ | PROT_EXEC` Mach-O (`__TEXT,__text` in signed iOS framework(s), loaded via `dlopen` / linked dylibs, no StikJIT, no debugger, no `MAP_JIT`).
- **One-to-one guest-ordered layout (Rosetta 2 principle):**
  - Translate each guest instruction once, in original guest order, inside each 16 KB page, eliminating duplicated superblock tails and preserving instruction locality.
  - **Intra-page branches (`B`, `BL`, `B.cond`, `CBZ`, `TBZ`):** Direct PC-relative ARM64 branches inside the same AOT page (zero dispatch overhead, zero exit checks on forward branches; single hoisted `exit_req` check on back-edges only).
  - **Cross-page branches inside the same RO AOT image (kernel or shared cache):** Direct PC-relative ARM64 `B`/`BL` across pages when both pages live in the same immutable signed Mach-O (zero runtime table lookup, zero `exec_tag` check, zero code patching!).
  - **Paired call/return:** Native host `BL` / `RET` or paired RSB return trampoline so Apple Silicon's hardware return stack predicts returns at ~100%.
  - **Validation & slide safety:** Every AOT page entry records `(guest_va, content_sha256_or_xxh64, flags)`. Before first execution of a guest physical page, verify its 16 KB content hash once (cached per `HvRam` physical page generation). On any hash mismatch (e.g. modified page, reboot with different slide, unknown binary, JSC JIT code), seamlessly fall back to the fast zero-JIT interpreter.
  - **Indirect calls / returns / cross-image edges:** Data-table lookup (`ret_tab` / `ijc` / `aot_page_map`) — pure data writes, zero code patching!

### Pillar 3: Fast Zero-JIT Interpreter + Runtime-Generated Code Strategy (`core/interp.c`)
- **iPhone-rules mode (`HV_IPHONE_RULES=1`):** Completely disables `hv_jit_init` / RWX mapping on Mac so every single guest instruction runs via signed AOT + interpreter, enforcing Chickadee's 64 GB high-VA cap and 4 vCPUs / 8 GB RAM.
- **Fast threaded ARM64 interpreter (`core/interp.c`):** Computed-goto / tail-call threaded decoder running directly on `HvCpu` register state and fast SW-TLB, used for:
  - Cold/unknown guest code (e.g., third-party binaries not yet in AOT image)
  - Modified/SMC pages
  - Fallback during boot before AOT pages are verified
- **Making JSC / WebKit fast with zero JIT:**
  1. Pre-translate WebKit/JavaScriptCore's **LLInt** (Low-Level Interpreter) and **Yarr** regex engine in the dyld shared cache as signed AOT code!
  2. Investigate disabling JSC JIT (`JSC_useJIT=0`) vs capturing hot JSC/Wasm tiers vs accelerating LLInt in AOT — measure Speedometer 3.0 directly under both!
  3. Capture hot runtime-generated code patterns if needed (nxnative-style captured AOT or guest-side tuning).

### Pillar 4: Swing 1 Direct Hardware-Window Memory Path (`core/window.c` + `core/aot.c`)
- **Why old `win3` failed to cut code size:** `core/translate.c:3050` restricted Mode 3 to compile-time const-VA confirmed-RO `[6, 14 GB)` loads (`<2%` of accesses), leaving `memory` at `1.88` vs `1.89` inline words/insn. Old Mode 2 bloated cold code `3×` (`8.4–9.3` w/i) because every memory site emitted a ~60-word private cascading cold fallback.
- **New Swing 1 Design (No Inline SW-TLB Fallback, 1–2 Host Words Hot):**
  - Drop per-process `win1` pool bloat (which hurt `SPAWN_50` `5×`).
  - **Largest-first VA allocation inside Chickadee's 64 GB high-VA space (`0x7000000000–0x8000000000`):** Reserve windows before or coordinated with 8 GB guest RAM (zero 1.5 GB JIT RW view needed in zero-JIT mode — **that frees 1.5 GB of RAM AND 4 GB of high-VA on Chickadee!**).
  - **Hot load/store:** Pinned window base register + range/tag check (elided via base proof for consecutive accesses) + native `[addr, win_base]` load/store -> **1–2 host words** hot, **2-word shared cold stub** (`BL shared_slow_mem_thunk`) instead of 60-word inline fallback!
  - **Zero-fault coherence (Fixed Kernel Cooperating Guest / `pmap_*` Mirroring):** Mirror guest XNU `pmap_enter`/`pmap_remove`/`pmap_protect`/`pmap_switch` or intercept at verified kernel symbols so host Mach VM mappings stay warm across switches with minimal `SIGBUS` traps.

### Pillar 5: Verified Native HLE for Hot Leaf Routines (`core/hle.c`)
- Match verified read-only guest functions by exact content hash (`libsystem_platform` `memmove`/`memset`/`memcmp`/`strlen`/`bzero`, XNU `bzero`/`bcopy`/`pmap_zero_page`/`pmap_copy_page`).
- Execute host ARM64 native routine 16 KB page at a time over guest RAM (preserving faults, page crossings, RO/code-page protection, and watchpoints), falling back cleanly on any edge case.

### Pillar 6: Lockstep Differential Checker (`tests/lockstep.c` / `HV_LOCKSTEP=1`)
- Run identical guest code (unit sequences, real extracted macOS 27.2 functions, and early boot) on both the reference JIT engine and the new AOT/interpreter core, comparing `x0..x30`, `sp`, `pc`, `nzcv`, `v0..v31`, and memory writes at every block boundary and stopping at the first mismatch.

## 4. Additional Requirements & Verification Priorities
1. **External Display (1440p & 4K):** Measure `devices/pvg_metal.m` / `host/pvg_mac.m` at `2560×1440` and `3840×2160`: frame time, buffer copies per frame, and memory footprint; determine whether CPU or GPU limits desktop responsiveness at those resolutions and fix whichever limits it.
2. **macOS-Version-Agnostic AOT Pipeline:** `tools/henge-aot` takes the guest macOS disk/snapshot/extracted binaries as an input (never hard-coded to macOS 27.2 offsets or slides), so upgrading macOS on a clone is just rerunning the tool. Change one thing at a time (core first on 27.2, macOS version separately on a clone).
3. **First Phone Checks (once Oliver says `"phone is free"`):**
   1. Signed AOT framework loaded & executed with nothing attached (small, then 200–500 MB) — install, launch, RSS, and execution check.
   2. New core's address-space reservations on Chickadee (without 1.5 GB JIT RW view).
   3. Page-fault and `vm_remap` / `mprotect` cost for the Swing 1 memory design.
   4. Snapshot save & resume at 8 GB on Chickadee.
   5. One settled Hot baseline run on the old engine.

## 5. Architecture Decisions & Ruled-Out Dead Ends
- **Dropped:** App-extension multi-process isolation (Jetsam caps + `77.7K/s` EL1 SVC/copyin/out IPC).
- **Dropped:** Identity-mapped `[448–512 GB]` heap (conflicts with 8 GB RAM inside Chickadee's 64 GB `0x7000000000–0x8000000000` ceiling).
- **Dropped:** `build/hengevm-ref` (Hypervisor.framework) as desktop reference — it is an early-boot 1-vCPU diagnostic stub (`ISV=0: not handled` in AVPBooter).
- **Bug Found (2026-12-30):** `host/dt_fixup.c` background scanner races with macOS 27.2 `ignition` Cryptex grafting; patching the ADT before `ignition` finishes causes `missing personalized manifest in full security: 2` -> `recovery-boot-mode=ignition-failure` reboot loop! `HV_NO_DT_FIXUP=1` eliminates it immediately.

## 5. Dated Progress Log
- **2026-12-30 16:00–17:05:** Completed Wave 85 (`346b01e`), Ideas Ledger (`ff39b09`), Chickadee settled Hot baselines (`win0` `4.40 ± 0.41`, `win3` `4.14 ± 0.53` dropped, `RUSAGE_INFO_V6` IPC/energy counters working). Cleanly released Chickadee (`CHICKADEE_RELEASED`).
- **2026-12-30 17:10–17:22:** Branch `exp/new-core-swing1`. Verified backup `SHA256.txt`. Identified `dt_fixup.c` early-boot `ignition-failure` root cause; added `HV_NO_DT_FIXUP=1` and proved 3/3 clean reboots with hardened SoftwareUpdate.
- **2026-12-30 17:22–17:48:** Fixed `host/snapshot.c` PCIe BAR restore bug (`hv_pcie_rebuild_bars`, eliminating 1M/s IRQ storm on INTID 70) + `HV_SNAPSHOT_ALLOW_CLONE=1`. Captured 8 GB `golden.snap` (`--no-pvg` / `pvg_metal.m`, 2.8 GB LZ4, restore in `1.06–1.20 s`), verified bit-identical shared-cache slides across resumes. Measured execution coverage (`99.85%` static RO on Desktop, `92.31%` on Speedometer 3.0; 99% covered by 55 kernel + 2,633 shared-cache + 299 binary pages), Speedometer Sync/Async split (`64.1%` / `35.9%`), dynamic VA range share (`[4–6 GB)` + `[6–14 GB)` = `80–88%` of all EL0 accesses in just `10 GB` VA!), and `JSC_useJIT=0` LLInt-only floor (`4.30 ± 0.53` vs `5.67 ± 0.49` = **75.8% retained with 100% static RO code**!). Audited 1440p/4K display (`docs/research/display-1440p-4k-audit.md`) and landed Fixes #1 and #5 in `devices/pvg_metal.m`.
- **2026-12-30 17:48–17:56:** Built and verified complete Zero-JIT execution stack:
  - `core/interp.{h,c}`, `core/interp_simd.S`, `tests/test_lockstep.c`: **43/43 differential lockstep tests PASS**, `151.3 MIPS` zero-JIT interpreter.
  - `core/hle.{h,c}`, `tests/test_hle.c`: **ALL PASS** verified bulk-memory native HLE.
  - `core/aot.{h,c}`, `tools/henge_aot.c`, `tests/test_aot.c`: **PASS (0 failures)** immutable `R-X` Mach-O AOT compiler + runtime verifier; `--mem=win1` achieves **`2.40` hot w/i (`1.80` on memory stream)** and **`1.00–1.05x`** reference JIT speed with **0 bytes of JIT allocated**.
  - `ios/SignedAOTSpike/`: built & verified `HengeAOTSpikeSmall.framework` (81 KB) and `HengeAOTSpike.framework` (200 MB) iOS arm64 signed frameworks (`LC_CODE_SIGNATURE`, `codesign --verify --strict` valid).
  - **MILESTONE — Zero-JIT Real macOS 27.2 Resume:** Resumed 8 GB `golden.snap` under `HV_IPHONE_RULES=1` (0 bytes RWX/MAP_JIT allocated!), reached live SSH in `10 s`, executed `uname -a; uptime` at `348.25M` insns/s across 4 vCPUs, and shut down cleanly!
- **2026-12-30 18:00–19:58:** Built and verified full AOT compiler/runtime optimizations (`HV_AOT_CAPTURE`, multi-hash `(va, flags)` coexistence, per-page shared IJC stubs, inline `DC ZVA`/`CNTVCT_EL0`/`LDXR`/`STXR`/`DAIFSet`/`DAIFClr`/`SPSel`/`PAN`/`SCTLR`/`TTBR0`, single-pass coalesced HLE for `memmove`/`memset`/`bzero`/`memcmp`, `--no-el0-cross-page` fixing `arm64`/`arm64e` multi-hash aliasing, ASLR-independent `--pic` keyed by `(content_hash64, flags)` passing bit-exact `+0x200000` slid lockstep tests, and iOS Zero-JIT bundled `HengeAOT*.framework` auto-discovery in `henge-vm.c` / `HomeView.swift` / `Autopilot.swift`).
  - **Verified Mac-only microbenchmarks (Zero-JIT `HV_IPHONE_RULES=1`, 0 bytes JIT):** `SSH_READY` in `1 s` (from `golden.snap`), `JSC_20M_LLINT = 710–725 ms` (vs Reference JIT `1,295 ms` = `1.79×` faster), `COPY_320MB = 27.59–35.74 ms` (vs Reference JIT `41.50 ms`), `SPAWN_50 = 22.09–24.57 ms` (vs Reference JIT `8.84 ms` — needs root-cause), `undefined = 0`, `helper` cut `20×` (`1,829K/s -> 89K/s`), `slow_mem emul` cut `15×` (`1,528K/s -> 102K/s`).
  - **Discovery:** `launchctl setenv JSC_useJIT 0` alone did NOT propagate into sandboxed `com.apple.WebKit.WebContent`, so earlier Safari runs still generated JSC JIT code (`smc ~1,200/s`). Setting `WebKitPreferences.javaScriptJITEnabled = false` + `LDMGlobalEnabled = true` + killing `com.apple.WebKit.WebContent` verified 0 JSC JIT regions in `vmmap`.
  - **Hybrid AOT v5 (`46,945` pages + JIT, with `HV_AOT_CAPTURE` active and WebContent JSC JIT still on):** Speedometer 3.0 = `4.89 ± 0.49` (`117 s`, Sync `64.0%` / Async `36.0%`), capturing `1,421` remaining shared-cache pages (`aot_sc_v5_patch.dylib`).
- **2026-12-30 20:05–20:20:** **MILESTONE — First Complete 100% Zero-JIT Speedometer 3.0 Run (`HV_IPHONE_RULES=1`, 0 bytes JIT):**
  - **Paired Reference JIT Mac Baselines** (`4 vCPUs, 8 GB RAM, --no-pvg, golden.snap`, host `sp3_proxy.py` via `ssh -R`):
    - Reference JIT + Safari JSC JIT ON (`smc 753–833/s`): **`5.80 ± 0.75`** (`96 s`, Sync `2,736.5 ms [65.3%]` / Async `1,455.7 ms [34.7%]`, `SPAWN_50 8.84 ms`, `COPY_320MB 41.50 ms`, `JSC_20M_LLINT 1,295 ms`).
    - Reference JIT + Safari JSC JIT OFF (`smc 0–3/s`, 0 JS JIT regions in `vmmap`): **`2.89 ± 0.12`** (`167 s`, Sync `8,462.2 ms [78.9%]` / Async `2,268.0 ms [21.1%]`, `IPC 3.02–3.14`). Exact no-JIT cost = `2.01×`.
  - **100% Zero-JIT Signed AOT (`HV_IPHONE_RULES=1`, 0 bytes RWX/MAP_JIT, `48,366` pages = `aot_kern_v5` + `aot_sc_v5_{0..22}` + `aot_sc_v5_patch`, Safari JSC JIT OFF):**
    - **Speedometer 3.0:** **`2.32 ± 0.14`** (`218 s`, values `[1.97, 2.05, 2.36, 2.51, 2.45, 2.33, 2.52, 2.12, 2.45, 2.47]`, Sync `9,796.8 ms [76.4%]` / Async `3,025.9 ms [23.6%]`, `0` translated blocks, `0` failed GPU draws out of `616,857`) — **80.3% of Reference JIT (JSC JIT OFF)** with zero JIT, zero Swing 1 windowing, and zero `[4–6 GB)` AOT yet.
    - **Telemetry (`--stats 5` + `HV_AOT_DEBUG=1`):**
      - During Speedometer 3.0 (`t = 50–70 s`): **`aot_time = 88.4–93.1%`**, **`interp_time = 6.9–11.6%`** (`15–28M` insns/s), **`hash_mismatches = 0`**, `IPC = 2.61–3.52`, **`slow_mem = 1,008–1,373K/s` (`refill 506–528K/s`, `emul 503–881K/s`!)**, `dispatch = 945–1,481K/s` (`hits 539–871K/s`).
      - **`SPAWN_50` root cause (`20–24 ms` vs `8.84 ms` Ref JIT):** During `SPAWN_300` (`t = 20–35 s`), **`interp_time = 20.9–31.2%`** (`64–86M` insns/s, `600K–1,273K` interp calls/s) and **`100%` of top dispatch misses are `[4–6 GB)` ASLR binaries** (`/usr/lib/dyld` at `0x100110000–0x100270000`, `python3`, `WebContent`, `Safari`), bouncing `1.2–2.0M/s` between interpreter and signed AOT.
  - **Root-caused `--pic` `sshd` failure:** `find_target_in_module` (`tools/henge_aot.c:267`) did not disable cross-page direct branches in `pic_mode`, hard-wiring branches across independent ASLR binaries when a shard had unique capture VAs.
- **2026-12-30 20:20–21:25:** **MILESTONE — Zero-JIT Signed AOT Swing 1 (`win1`) Beats Reference JIT by +27.3% (`+46%` Peak, `1.51×` Faster Sync!):**
  - Fixed ASLR `--pic` live `sshd` failure (`core/dispatch.c:fast_resume` was inserting `--pic` entries into `ijc_tab`, leaving `cpu->aot_slide = 0` after `ERET`; `tools/henge_aot.c` now forbids cross-page direct branches in `pic_mode`). All 31 modules (`59,405` signed pages) load cleanly (`SSH_READY 6 s`, `aot_time = 99.8–99.9%`, `interp_time = 0.1–0.2%`, `PRE_SPAWN_50` cut from `24.06 ms -> 10.76 ms`).
  - Added **Zero-NEON `HV_PRESERVE_MOST` fast paths** (`core/aot.c`, verified zero NEON instructions via `objdump`, `test_aot` 0 failures): `PRE_SPAWN_50 = 9.80 ms` (within `1.11×` of Reference JIT `8.84 ms`!), `swtlb` Speedometer 3.0 = `2.34 ± 0.12` (`211 s`, `Sync 9,976.8 ms`).
  - Built & fixed **Swing 1 (`--mem win1 --win-bits 34`, `HV_EL0_WINDOW=34 HV_SHARED_KEEP=1`)**:
    1. Shared-cache hot code dropped from **`3.45 w/i` -> `2.03–2.19 w/i`** (PIC `4.25 -> 2.54–2.97 w/i`).
    2. Routed `rmw` (`CAS`/`LDADD`) and `vec_kind` (`LD1`/`ST1`) to inline SW-TLB in `win1` mode (`11c23a8`), cutting `slow_mem` **10×** (`1,848K/s -> 100–171K/s`) and `slow_mem emul` **23×** (`1,712K/s -> 37–82K/s`, `page end = 0`, `PRE_COPY_320MB = 18.57 ms` = `2.23×` faster than Reference JIT).
    3. Fixed `hv_tlb_flush_local` / `hv_window_drop_cpu` (`1d10024`) so CPU-local `TLBI VMALLE1` (`crm=7`) drops only the issuing CPU's attached window instead of nuking all 16 pool windows (`SSH_READY 89 s -> 9 s`, `el0 window faults/s 65K/s -> 8–19K/s`, host kernel CPU `148% -> 23–33%`).
  - **Headline Mac Result (`zerojit_win1_v3_sp3`, 100% Zero-JIT `HV_IPHONE_RULES=1`, 0 bytes JIT, Safari JSC JIT OFF):**
    - **Speedometer 3.0: `3.68 ± 0.30`** (`171 s`, steady-state iterations 2–9: `[3.77, 3.83, 3.85, 4.01, 3.76, 4.22, 3.40, 3.93]`, **peak `4.22`**) vs **Reference JIT (JSC JIT OFF) `2.89 ± 0.12`** (**`+27.3%` mean, `+46.0%` peak!**) and **Zero-JIT `swtlb` `2.34 ± 0.12`** (**`+57.3%`!**).
    - **Sync / Async:** **`Sync = 5,618.0 ms (70.4%)`** vs Reference JIT **`8,462.2 ms`** (**`1.51×` faster Sync execution with zero JIT!**); `Async = 2,366.5 ms (29.6%)`.
    - `TodoMVC-jQuery 1,177.9 ms` (vs `1,955.6 ms` `swtlb` = `1.66×`), `TodoMVC-React-Redux 761.4 ms` (vs `1,454.6 ms` = `1.91×`), `React-Stockcharts-SVG 748.1 ms` (vs `1,405.0 ms` = `1.88×`).
- **2026-12-30 21:25–22:50:** **MILESTONE — Zero-JIT `win1` Hits `3.88` (0% `NO_ENTRY`, 0% Interp) & Boost Mode Beats Reference JIT (`6.18`, Peak `7.62`, `90–93%` Signed AOT)!**
  - Eliminated EL0 `win1` `HV_AOT_NO_ENTRY` (`46.3% -> 0.0%`), added `-mgeneral-regs-only` on `core/aot.c`, packed-slide `--pic` inline IJC + dual-salt `ijc_shared_salt` probing, PVG Display Fix #3 (`MTLPurgeableStateVolatile`), and Boost mode AOT<->JIT interop (`2b44924`, `4e54754`, `de77b82`).
  - **Paired 3-Way Mac Comparison (4 vCPUs, 8 GB RAM, `--no-pvg`, `golden.snap`, host `sp3_proxy.py`):**
    - **Tap and go (Zero-JIT, `win1` v5, Safari JSC JIT OFF):** **`3.88 ± 0.24`** (`149 s`, ss `4.02`, peak `4.21`, Sync `5,633 / 1,753 ms`, `PRE_COPY_320MB 19.30 ms`, `99.9% AOT / 0.0% JIT / 0.1% interp`).
    - **Boost (`win1` AOT + JIT for JSC/unknown, Safari JSC JIT ON):** **`6.18 ± 0.92`** (`115 s`, last 4 avg **`7.20`**, peak **`7.62`**, Sync `2,779 / 1,448 ms`, `PRE_COPY_320MB 18.18 ms`, **`89.2–92.9% AOT / 7.1–10.8% JIT / 0.0% interp`**, `shared-IJC 643–958K/s`, only `4` evictions / `74 ms` total!).
    - **Reference JIT (`win0`, Safari JSC JIT ON):** **`5.80 ± 0.75`** (`96 s`, Sync `2,737 / 1,456 ms`, `PRE_SPAWN_50 8.84 ms`, `PRE_COPY_320MB 41.50 ms`, `100% JIT`).
    - **Reference JIT (`win1=34`, Safari JSC JIT ON):** **`6.47 ± 1.08`** (`107 s`, peak `7.96`, `37` evictions / `1,007 ms`, `100% JIT`).
  - **15s 1,000 Hz `sample` X-Ray Profile of Tap and go (`21,953` active samples across 4 vCPUs):**
    - `aot_sc_win1_*` **`53.8%`** (`HOT 73.7%`, `COLD 26.3%` — COLD = `47.5–53.1%` cross-page IJC + `12%` `exit_req` + `32–46%` `cold_swtlb`; HOT = `24%` scratch ALU + `22%` `[x14]` loads led by stolen `x13` `7.3%`, `x12` `3.9%`, `exit_req` `3.4%`, redundant `win_base` `2.4%`!),
    - `SIGBUS Window + vm_map/mmap/mprotect` **`16.3%`** (`11–23K/s` faults at only `2.1–2.4 pg/fault` + `110/s` `fffffe0020427a54` local `TLBI VMALLE1` wiping `win1`),
    - `aot_kern_v5` (EL1 `swtlb`) **`14.6%`** (led by `0xfffffe002234c000` SIMD zero-page scan + `0xfffffe0022344000` syscall/exception trap frame saves),
    - `AOT dispatch/IJC` **`5.0%`**, `SlowMem/TLB` **`4.9%`**, `Helper/Sysreg/Switch` **`2.8%`**, `Other` **`1.6%`**, `HLE` **`0.6%`**, `PIC` **`0.5%`**, `Interpreter` **`0.0%`** (4 samples!).
- **2026-12-30 22:50–2026-12-31 06:50:** **MILESTONE — Boost Hits `7.61` (Steady-State `8.20`, Peak `8.75`, Sync `<2.0 s`!) and Zero-JIT Tap-and-Go Hits `4.55` (Peak `4.82`, `+57.4%` Over Reference JIT)!**
  - **`fca6362` (`x26b`):** Expanded `--pic` packed IJC slide to 20-bit signed (`±8 GB`), re-enabled inline `cold_swtlb` on `SP`-relative EL0 `win1` accesses, added direct `ret_tab` fast return on `HV_AOT_OP_HLE` (`55M` calls/run), and added lock-free `win_rw_mask` bitmap + ASID pre-filters in `core/window.c`.
    - **Boost (`boost_x26b_sp3`):** **`7.12 ± 1.12`** (`103 s`, steady-state `7.90`, peak `8.27`, Sync `2,436.6 ms` / Async `1,241.1 ms`).
    - **Tap and go (`tap_x26b_sp3`, 0 JIT):** **`4.11 ± 0.36`** (`134 s`, steady-state `4.32`, peak `4.46`).
  - **Swing A1 (`x28`, Same-Base Consecutive `win1` + `cold_swtlb` Memory Coalescing in `tools/henge_aot.c`):** Coalesces `2..8` consecutive EL0 `win1` `HV_MEM_SINGLE`/`HV_MEM_PAIR` accesses off the same base register (`span <= 64 B`) into 1 range check + 1 base add + `1.00` hot word per access + single shared cold SW-TLB group fast path. `test_aot` `bench_mem_stream` sped up `2.4×` (`0.48 -> 0.21 ms`, `1.29×` faster than Reference JIT with 0 JIT), breaking `2.0 w/i` on LLInt (`1.90 w/i`) and shared cache (`1.94–2.12 w/i`).
    - **Boost (`boost_x28_sp3`, `SETTLED=0`):** **`7.61 ± 0.81`** (`89 s`, steady-state iters 3–9 mean **`8.20`**, **peak `8.75`**!), **`Sync = 1,977.8 ms`** (`1.38×` faster than Reference JIT `win0` `2,736.5 ms`), `Async = 1,143.6 ms`, `Total = 3,121.4 ms`, `0` hash mismatches (`91.9%` AOT / `8.1%` JIT / `0.0%` interp).
    - **Tap and go (`tap_x28_sp3`, `HV_IPHONE_RULES=1`, 0 bytes JIT, `SETTLED=0`):** **`4.55 ± 0.26`** (`122 s`, steady-state iters 2–9 mean **`4.70`**, **peak `4.82`**!), **`Sync = 5,069.2 ms`** (`1.67×` faster than Reference JIT JSC-JIT-OFF `8,462.2 ms`), `Async = 1,514.2 ms`, `0` hash mismatches (`99.7%` AOT / `0.0%` JIT / `0.3%` interp).
  - **Boost `x25` 1,000 Hz `sample` X-Ray (`21,732` active samples):** AOT EL0 `39.3%`, Window/SIGBUS `20.6%` (`_sigtramp` + `__mmap` + `hv_window_drop_range_asid`), AOT EL1 Kernel `14.8%`, SlowMem/TLB/MMU `8.8%`, Dispatch/IJC `4.5%`, Helper/Sysreg `5.1%`, JIT (JSC) `3.2%`.
- **Next (in order):**
  1. **Zero-NEON `_hv_aot_helper_thunk` + Zero-NEON `Laot_sm_fast_mem` group drain (`core/aot.c`, `core/hle.c`):** Attack the **`798–878K/s` helper calls** (saving/restoring 1,024 B of Q0..Q31 on every `SVC`, `ERET`, `TLBI`, `MSR TTBR0`, and `55M` HLE calls!) and **`311–437K/s` `slow_mem emul`** — ZERO dylib rebuild needed!
  2. **Fresh settled `golden2.snap` + quieted background daemons** so benchmarks settle in `<15 s` and stop dragging `iter[0]` down by `-30%`.
  3. **Safe Cross-Page Direct `B`/`BL` + Hot-Before-Cold Section Split** (`tools/henge_aot.c` + `core/aot.c`): Cut `dispatch_sc` (`291–480K/s`) `5–10×` cleanly without demand-paged overlay hazards.
  4. **Expand Swing A1 Coalescing + EL1 Kernel Attack (`14.8%`):** Pre/post-index `SP` prologue/epilogue coalescing, verified XNU EL1 HLE (`bcopy`/`copyin`/`copyout`/`bzero`), and safe EL1 `kwin`.
  5. **Chickadee Priority Phone Checks #1–#5** as soon as Chickadee reconnects (`xcrun devicectl list devices`).
