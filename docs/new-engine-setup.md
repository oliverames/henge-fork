# Signed-AOT Engine Setup Guide

This guide walks through preparing your own macOS VM image for the signed-AOT engine on `exp/new-core-swing1` (both **Tap and go** zero-JIT mode and **Boost** hybrid mode) from a fresh macOS install to a running iPhone app and reproducible 3-way benchmarks.

No macOS binaries, disk images, snapshots, or compiled AOT frameworks are included in this repository. Keep all VM images, snapshots, extracted pages, manifests, and generated `HengeAOT*.framework` bundles outside git (`.gitignore` excludes them).

## Goal (Next Architecture Milestone)

Reach the same download, install, prepare, and launch path Henge already provides, on the new engine, without needing a pre-configured golden snapshot:

- **On the phone:** download the macOS IPSW and install as today (using JIT or the interpreter, since nothing is prepared yet).
- **On a Mac, once:** run a single command that takes the same IPSW, extracts the kernel and dyld shared cache from it, builds position-independent signed bundles (`--pic`, so no golden snapshot or fixed KASLR/dyld slides are required), and embeds them in the app.
- **In the repository:** store only the per-macOS-build hot-page address lists (addresses only; Apple's code and built bundles never go into git).
- **Open questions to test before building:**
  1. Whether iOS will `dlopen` a signed framework stored outside the app bundle (which would avoid reinstalling the app).
  2. How slow macOS installation is in the interpreter with no JIT.
  3. How much `--pic` costs in runtime performance compared to fixed-slide bundles.

The steps below document the current working golden-snapshot workflow until that IPSW/`--pic` path is built.

## Prerequisites

- Apple Silicon Mac with Xcode installed and a working Henge checkout on `exp/new-core-swing1`.
- Your own macOS guest VM directory containing `AVPBooter.vmapple2.bin`, `disk.img`, `auxiliary.bin`, and its matching `ECID`. Never modify your original backup; always work on APFS copy-on-write clones (`cp -c -R`).
- SSH enabled in the macOS guest with key-based login for your guest user (plus passwordless `sudo` if automating shutdown/hardening).
- For iPhone testing: an Apple Developer Team ID (`DEVELOPMENT_TEAM`), your app bundle ID (`BUNDLE_ID`), and `xcrun devicectl` paired with your iPhone (`DEVICE_UDID`).

## Step 1: Build the Mac Host Tools

Build the Mac VM host (`hengevm`), offline AOT compiler (`henge_aot`), and snapshot page extractor (`snap_extract`):

```zsh
make -j$(sysctl -n hw.ncpu) build/hengevm build/henge_aot
cc -O2 -Wall -Wextra -o build/snap_extract tools/snap_extract.c -Icore
```

Verify the core unit tests pass:

```zsh
make test-aot test-hle test-lockstep test-exc
```

## Step 2: Harden and Settle the macOS Guest

Boot an APFS clone of your macOS VM with SSH forwarded (or over Tailscale) and run [`tools/aot-pipeline/prepare_guest.sh`](../tools/aot-pipeline/prepare_guest.sh) inside the guest to disable background daemons (`SoftwareUpdate`, Spotlight indexing, Siri, photo/media analysis), keep the display awake, and configure Safari's JIT mode:

```zsh
scp tools/aot-pipeline/prepare_guest.sh "$GUEST_USER@$GUEST_HOST:~/prepare_guest.sh"
ssh "$GUEST_USER@$GUEST_HOST" 'chmod +x ~/prepare_guest.sh && ~/prepare_guest.sh --jit-off'
```

Notes:
- Pass `--jit-off` for **Tap and go** (sets `defaults write -g LDMGlobalEnabled -bool true`) or `--jit-on` for **Boost** / **Reference JIT**.
- Reboot once after disabling `SoftwareUpdate` and Spotlight so `auxiliary.bin` stays out of RecoveryOS and background indexing stays quiet.

## Step 3: Capture a Golden Snapshot and Slides

Freeze a settled guest desktop into a golden snapshot whose kernel (`vbar_el1`) and dyld shared-cache slides remain fixed across resumes.

On the Mac host:

```zsh
export WORK_DIR=/path/to/work
export SOURCE_VM_DIR=/path/to/clean-vm-clone
export GUEST_USER=youruser
export SSH_KEY=~/.ssh/your_guest_key
export ECID=your_guest_ecid

tools/aot-pipeline/capture_golden.sh
```

This writes `$WORK_DIR/golden.snap`, freezes `$WORK_DIR/vm-golden/`, and prints `cpu0 vbar_el1` (kernel slide) and the shared-cache base.

On an iPhone:
1. Copy `AVPBooter.vmapple2.bin`, `disk.img`, and `auxiliary.bin` into the app's `Documents/` container (never pass `--remove-existing-content true` to `devicectl device copy to`).
2. Boot once with InstantResume enabled, verify `prepare_guest.sh` has run and the guest is settled, then issue `suspend` via `Documents/henge-autopilot.txt`.
3. Pull `Documents/henge.log` and record the `cpu0 vbar_el1=0x...` line from the save log plus the guest's shared-cache base address (`vmmap $(pgrep -x launchd) | grep 'dyld shared cache'`).

## Step 4: Capture Hot Guest Code Pages and Manifests

1. Resume the golden snapshot with `HV_PAGE_CAPTURE=<dir>` (or `HV_AOT_DUMP_HOT=<path>`) while running Safari / Speedometer 3.0 and representative desktop apps (Finder, Terminal, Mail) to capture executed EL0 shared-cache pages, ASLR PIC pages, and EL1 kernel pages.
2. Extract raw 16 KB pages directly from a snapshot if needed using `build/snap_extract`.
3. Build manifests (`<guest_va_hex> <page_file_path> <sha256_hex>`) separated into:
   - `sc_*.manifest`: EL0 dyld shared-cache pages (fixed slide)
   - `pic_*.manifest`: EL0 ASLR executable pages (Safari, WebKit, launchd, etc.)
   - `kern.manifest`: EL1 kernel text pages (fixed slide)
   - `llint.manifest` (optional): JSC LLInt pages (for direct `BR x17` bytecode dispatch)
4. Optional: generate `hle_rules.txt` (EL0 `memmove`/`memset`/`bzero`/`memcmp`/`strlen`) and `kern_hle_rules.txt` (EL1 `bzero`/`bcopy`) by content-hashing exact function bytes from the extracted pages.
5. Optional: capture a hot-page frequency ranking JSON (`hot_sample_pages.json` with `{"sc": [[va_hex, count], ...], "pic": [[va_hex, count], ...]}`) so iOS bundles prioritize the hottest pages within iOS's memory/bundle budget.

## Step 5: Compute Slide Shifts and Build Signed AOT Frameworks

If the target golden snapshot (for example on an iPhone) booted with different KASLR/dyld slides than the Mac capture snapshot, compute the signed deltas:

- `SC_SHIFT = target_sc_base - source_sc_base`
- `KERN_SHIFT = target_vbar_el1 - source_vbar_el1`

Compile the signed `HengeAOT*.framework` bundles with [`tools/aot-pipeline/build_aot_bundles.py`](../tools/aot-pipeline/build_aot_bundles.py):

```zsh
python3 tools/aot-pipeline/build_aot_bundles.py \
  --henge-aot ./build/henge_aot \
  --sc-manifests "$WORK_DIR/manifests/sc_*.manifest" \
  --pic-manifests "$WORK_DIR/manifests/pic_*.manifest" \
  --kern-manifest "$WORK_DIR/manifests/kern.manifest" \
  --llint-manifest "$WORK_DIR/manifests/llint.manifest" \
  --llint-range "0x<llint_lo>:0x<llint_hi>" \
  --hle-rules "$WORK_DIR/hle_rules.txt" \
  --kern-hle-rules "$WORK_DIR/kern_hle_rules.txt" \
  --hot-json "$WORK_DIR/hot_sample_pages.json" \
  --sc-shift "$SC_SHIFT" \
  --kern-shift "$KERN_SHIFT" \
  --max-sc 16500 \
  --max-pic 2400 \
  --win-bits 8 \
  --sdk iphoneos \
  --bundle-prefix "$BUNDLE_ID" \
  --out-dir "$WORK_DIR/ios-aot-frameworks"
```

For Mac testing, use `--sdk macosx --win-bits 34 --sc-shift 0 --kern-shift 0`.

## Step 6: Build, Sign, Embed, and Install the iPhone App

Run [`tools/aot-pipeline/build_install_ios.sh`](../tools/aot-pipeline/build_install_ios.sh):

```zsh
export DEVELOPMENT_TEAM=YOURTEAMID
export BUNDLE_ID=com.example.henge
export AOT_FW_DIR="$WORK_DIR/ios-aot-frameworks"
export DEVICE_UDID=YOUR-DEVICE-UDID

tools/aot-pipeline/build_install_ios.sh
```

Xcode copies every `HengeAOT*.framework` from `HV_EMBED_AOT_DIR` into `Henge.app/Frameworks/` and signs each framework with your signing identity so iOS loads the translated ARM64 code with zero JIT and nothing attached.

## Step 7: Run 3-Way Benchmarks (Reference JIT, Boost, Tap and go)

### On macOS

```zsh
export WORK_DIR=/path/to/work
export GOLDEN_VM_DIR="$WORK_DIR/vm-golden"
export GOLDEN_SNAP="$WORK_DIR/golden.snap"
export GUEST_USER=youruser
export SSH_KEY=~/.ssh/your_guest_key
export ECID=your_guest_ecid

# 1. Reference JIT (JSC JIT on)
tools/aot-pipeline/run_mac_sp3.sh ref_win0 0 600 HV_NO_AOT=1 HV_EL0_WINDOW=0

# 2. Boost (signed AOT + JIT for JSC/unknown code)
tools/aot-pipeline/run_mac_sp3.sh boost 0 600 HV_BOOST=1 HV_EL0_WINDOW=34 HV_AOT_DIR="$WORK_DIR/mac-aot-frameworks"

# 3. Tap and go (zero JIT, JSC JIT off)
tools/aot-pipeline/run_mac_sp3.sh tap_and_go 1 600 HV_NO_JIT=1 HV_IPHONE_RULES=1 HV_EL0_WINDOW=34 HV_AOT_DIR="$WORK_DIR/mac-aot-frameworks"
```

### On iPhone (Settled, Hot, Same Golden InstantResume Snapshot)

```zsh
export DEVICE_UDID=YOUR-DEVICE-UDID
export BUNDLE_ID=com.example.henge
export GUEST_HOST=your-guest-ip-or-tailscale-host
export GUEST_USER=youruser
export OUT_DIR=/tmp/henge-ios-3way

# 1. Reference JIT
tools/aot-pipeline/run_ios_arm.sh ios_ref_win0 ref 0

# 2. Boost
tools/aot-pipeline/run_ios_arm.sh ios_boost boost 0

# 3. Tap and go (zero JIT)
tools/aot-pipeline/run_ios_arm.sh ios_tap tap 1
```

Each script enforces the strict settle gate (`total_cpu < 40%` and background indexing/Siri daemons `< 5%` for 3 consecutive checks), verifies WebContent's `JS JIT` mapping via `vmmap`, captures Speedometer 3.0 Sync/Async JSON and engine telemetry, and re-suspends cleanly so slides remain unchanged between arms.
