#!/usr/bin/env bash
# Build & verify signed iOS arm64 zero-JIT AOT frameworks:
#   1. HengeAOTSpikeSmall.framework  (1-page real AOT payload)
#   2. HengeAOTSpike.framework       (200 MB real-scale signed iOS framework)
# Also verifies core/aot.c + spike_harness.c compile cleanly for iphoneos arm64.
#
# Usage:
#   ./ios/SignedAOTSpike/build_spike.sh [--size-mb 200] [--out-dir build/ios-spike]
#   CODESIGN_IDENTITY="Apple Development: ..." ./ios/SignedAOTSpike/build_spike.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/build/ios-spike}"
SIZE_MB="${SPIKE_SIZE_MB:-200}"
SIGN_ID="${CODESIGN_IDENTITY:--}"
MIN_IOS="${MIN_IOS:-17.0}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --size-mb) SIZE_MB="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --sign-id) SIGN_ID="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--size-mb 200] [--out-dir build/ios-spike] [--sign-id -]"
            exit 0 ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

mkdir -p "$OUT_DIR"

IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
IOS_CC=(xcrun --sdk iphoneos clang -arch arm64 "-miphoneos-version-min=$MIN_IOS" -isysroot "$IOS_SDK")

echo "=== iOS Signed AOT Framework Spike ==="
echo "  SDK:     $IOS_SDK"
echo "  Out dir: $OUT_DIR"
echo "  Scale:   ${SIZE_MB} MB"
echo "  Sign ID: $SIGN_ID"

# 1. Ensure host build/henge_aot exists
if [[ ! -x "$ROOT/build/henge_aot" ]]; then
    echo "--- Building host build/henge_aot ---"
    make -C "$ROOT" build/classify.o build/operands.o build/memop.o build/dispatch.o build/mmu.o \
        build/exception.o build/sysreg.o build/machine.o build/window.o build/translate.o \
        build/jit_region.o build/enter.o build/disk.o build/legacy_vmm.o build/legacy_vmm_policy.o
    clang -std=c11 -Wall -Wextra -Werror -O3 -g -I"$ROOT/core" -I"$ROOT/host" -I"$ROOT/devices" \
        "$ROOT/tools/henge_aot.c" \
        "$ROOT/build/classify.o" "$ROOT/build/operands.o" "$ROOT/build/memop.o" \
        "$ROOT/build/dispatch.o" "$ROOT/build/mmu.o" "$ROOT/build/exception.o" \
        "$ROOT/build/sysreg.o" "$ROOT/build/machine.o" "$ROOT/build/window.o" \
        "$ROOT/build/translate.o" "$ROOT/build/jit_region.o" "$ROOT/build/enter.o" \
        "$ROOT/build/disk.o" "$ROOT/build/legacy_vmm.o" "$ROOT/build/legacy_vmm_policy.o" \
        -o "$ROOT/build/henge_aot"
fi

# 2. Generate the exact 1-page (16 KB) ARM64 guest payload matching spike_harness.c
GUEST_BIN="$OUT_DIR/spike_guest.bin"
python3 - "$GUEST_BIN" <<'PY'
import struct, sys
insns = [0xd503201f] * 4096
insns[0]  = 0xa9bf7bfd  # stp  x29, x30, [sp, #-16]!
insns[1]  = 0xd2800000  # movz x0, #0
insns[2]  = 0xd284e201  # movz x1, #10000
insns[3]  = 0xd280190c  # movz x12, #200
insns[4]  = 0x8b0c0000  # add  x0, x0, x12
insns[5]  = 0xf1000421  # subs x1, x1, #1
insns[6]  = 0x54ffffc1  # b.ne -8
insns[7]  = 0xf90003e0  # str  x0, [sp, #0]
insns[8]  = 0xf94003e2  # ldr  x2, [sp, #0]
insns[9]  = 0xa8c17bfd  # ldp  x29, x30, [sp], #16
insns[10] = 0xd65f03c0  # ret
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<4096I", *insns))
PY

# Helper to write a valid iOS framework Info.plist
write_plist() {
    local plist="$1" name="$2" bundle_id="$3"
    cat > "$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key><string>en</string>
    <key>CFBundleExecutable</key><string>${name}</string>
    <key>CFBundleIdentifier</key><string>${bundle_id}</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>CFBundleName</key><string>${name}</string>
    <key>CFBundlePackageType</key><string>FMWK</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>MinimumOSVersion</key><string>${MIN_IOS}</string>
    <key>CFBundleSupportedPlatforms</key><array><string>iPhoneOS</string></array>
</dict>
</plist>
EOF
}

# 3. Compile 1-page guest payload -> ARM64 AOT assembly
SMALL_ASM="$OUT_DIR/spike_small.S"
"$ROOT/build/henge_aot" --input "$GUEST_BIN" --va 0x100000000 --flags el0 --mem=swtlb \
    --out-asm "$SMALL_ASM" --stats

# 4. Build Small (1-page) signed iOS arm64 framework
SMALL_FW="$OUT_DIR/HengeAOTSpikeSmall.framework"
rm -rf "$SMALL_FW"
mkdir -p "$SMALL_FW"
write_plist "$SMALL_FW/Info.plist" "HengeAOTSpikeSmall" "com.amesvt.henge.aot-spike-small"
"${IOS_CC[@]}" -dynamiclib \
    -install_name "@rpath/HengeAOTSpikeSmall.framework/HengeAOTSpikeSmall" \
    "$SMALL_ASM" -o "$SMALL_FW/HengeAOTSpikeSmall"
codesign --force --sign "$SIGN_ID" "$SMALL_FW"

# 5. Build Scalable (200 MB) signed iOS arm64 framework:
#    Real 1-page AOT module at start of __TEXT,__text + SIZE_MB x 1 MB labeled R-X ARM64 atoms
#    (using .incbin so assembly takes ~2 s and each 1 MB atom stays well below ld64's branch-island limit).
SCALE_CHUNK="$OUT_DIR/spike_1mb.bin"
python3 - "$SCALE_CHUNK" <<'PY'
import struct, sys
# 1 MB = 262144 instructions = 65535 x 4-insn blocks + 4-insn epilogue (valid ARM64 pure instructions)
unit = struct.pack("<4I", 0x91000400, 0xca400c00, 0xd1000400, 0xd503201f) # add/eor/sub/nop
tail = struct.pack("<4I", 0xd503201f, 0xd503201f, 0xd503201f, 0xd65f03c0) # nop x3, ret
with open(sys.argv[1], "wb") as f:
    f.write(unit * 65535 + tail)
PY

SCALE_ASM="$OUT_DIR/spike_scale.S"
{
    echo "// Real-scale (${SIZE_MB} MB) immutable R-X ARM64 payload (${SIZE_MB} x 1 MB labeled atoms)"
    echo "    .section __TEXT,__text,regular,pure_instructions"
    echo "    .subsections_via_symbols"
    echo "    .p2align 4"
    for ((i = 0; i < SIZE_MB; i++)); do
        echo "    .globl _hv_aot_spike_chunk_${i}"
        echo "_hv_aot_spike_chunk_${i}:"
        echo "    .incbin \"${SCALE_CHUNK}\""
    done
} > "$SCALE_ASM"

BIG_FW="$OUT_DIR/HengeAOTSpike.framework"
rm -rf "$BIG_FW"
mkdir -p "$BIG_FW"
write_plist "$BIG_FW/Info.plist" "HengeAOTSpike" "com.amesvt.henge.aot-spike"
"${IOS_CC[@]}" -c "$SMALL_ASM" -o "$OUT_DIR/spike_small.o"
"${IOS_CC[@]}" -c "$SCALE_ASM" -o "$OUT_DIR/spike_scale.o"
"${IOS_CC[@]}" -dynamiclib \
    -install_name "@rpath/HengeAOTSpike.framework/HengeAOTSpike" \
    "$OUT_DIR/spike_small.o" "$OUT_DIR/spike_scale.o" \
    -o "$BIG_FW/HengeAOTSpike"
codesign --force --sign "$SIGN_ID" "$BIG_FW"

# 6. Verify core/aot.c and spike_harness.c compile cleanly for iphoneos arm64
echo "--- Verifying iOS arm64 compilation of core/aot.c & spike_harness.c ---"
"${IOS_CC[@]}" -std=c11 -Wall -Wextra -Werror -O3 -I"$ROOT/core" -I"$ROOT/host" -I"$ROOT/devices" \
    -c "$ROOT/core/aot.c" -o "$OUT_DIR/aot_ios.o"
"${IOS_CC[@]}" -std=c11 -Wall -Wextra -Werror -O3 -I"$ROOT/core" -I"$ROOT/host" -I"$ROOT/devices" \
    -I"$ROOT/ios/SignedAOTSpike" \
    -c "$ROOT/ios/SignedAOTSpike/spike_harness.c" -o "$OUT_DIR/spike_harness_ios.o"
echo "  aot_ios.o + spike_harness_ios.o: ok"

# 7. Verify both iOS arm64 frameworks with file, otool -l, and codesign --verify
for fw in "$SMALL_FW" "$BIG_FW"; do
    name="$(basename "$fw" .framework)"
    bin="$fw/$name"
    echo ""
    echo "=== Verifying $name.framework ==="
    ls -lh "$bin"
    file "$bin"
    otool -l "$bin" | awk '
        /cmd LC_SEGMENT_64/ { in_seg=1; seg="" }
        in_seg && /segname/ { seg=$2 }
        in_seg && (seg=="__TEXT" || seg=="__DATA_CONST" || seg=="__DATA") && (/segname|vmsize|filesize|maxprot|initprot/) { print "  " $0 }
        /cmd LC_BUILD_VERSION/ { bv=4 }
        bv > 0 { print "  " $0; bv-- }
        /cmd LC_CODE_SIGNATURE/ { cs=3 }
        cs > 0 { print "  " $0; cs-- }
    '
    codesign --verify --deep --strict --verbose=2 "$fw"
done

echo ""
echo "=== iOS Signed AOT Framework Spike: ALL CHECKS PASSED ==="
