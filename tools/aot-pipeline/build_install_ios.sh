#!/bin/zsh
set -euo pipefail

# Build libhenge-ios.a, embed and code-sign HengeAOT*.framework bundles into Henge.app,
# and optionally install onto a connected iPhone via xcrun devicectl.
#
# Required environment variables:
#   DEVELOPMENT_TEAM   Apple Developer Team ID
#   BUNDLE_ID          App bundle identifier (e.g. com.example.henge)
#
# Optional environment variables:
#   AOT_FW_DIR         Directory containing HengeAOT*.framework bundles to embed and sign
#   DEVICE_UDID        Target iOS device UDID; if set, installs Henge.app via devicectl
#   DERIVED_DATA       Xcode DerivedData directory (default: /tmp/henge-ios-derived)
#   CONFIGURATION      Build configuration (default: Release)
#   BUILD_IOS_LIB      Set to 0 to skip `make ios-lib` (default: 1)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${HENGE_REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

: "${DEVELOPMENT_TEAM:?DEVELOPMENT_TEAM env var is required}"
: "${BUNDLE_ID:?BUNDLE_ID env var is required}"
AOT_FW_DIR="${AOT_FW_DIR:-}"
DEVICE_UDID="${DEVICE_UDID:-}"
DERIVED_DATA="${DERIVED_DATA:-/tmp/henge-ios-derived}"
CONFIGURATION="${CONFIGURATION:-Release}"
BUILD_IOS_LIB="${BUILD_IOS_LIB:-1}"

if [[ "$BUILD_IOS_LIB" == "1" ]]; then
  echo "=== Building libhenge-ios.a ==="
  make -C "$REPO_DIR" -j"$(sysctl -n hw.ncpu)" ios-lib
fi

XCODE_ARGS=(
  -project "$REPO_DIR/ios/Henge.xcodeproj"
  -scheme Henge
  -configuration "$CONFIGURATION"
  -destination "generic/platform=iOS"
  -derivedDataPath "$DERIVED_DATA"
  -allowProvisioningUpdates
  "DEVELOPMENT_TEAM=$DEVELOPMENT_TEAM"
  "PRODUCT_BUNDLE_IDENTIFIER=$BUNDLE_ID"
)

if [[ -n "$AOT_FW_DIR" ]]; then
  if [[ ! -d "$AOT_FW_DIR" ]]; then
    echo "ERROR: AOT_FW_DIR does not exist: $AOT_FW_DIR" >&2
    exit 1
  fi
  echo "=== Embedding signed AOT frameworks from $AOT_FW_DIR ==="
  XCODE_ARGS+=("HV_EMBED_AOT_DIR=$AOT_FW_DIR")
fi

echo "=== Building Henge.app ($CONFIGURATION) ==="
xcodebuild "${XCODE_ARGS[@]}" build

APP_PATH="$DERIVED_DATA/Build/Products/${CONFIGURATION}-iphoneos/Henge.app"
if [[ ! -d "$APP_PATH" ]]; then
  echo "ERROR: Built app not found at $APP_PATH" >&2
  exit 1
fi

fw_count=$(find "$APP_PATH/Frameworks" -maxdepth 1 -name 'HengeAOT*.framework' 2>/dev/null | wc -l | tr -d ' ')
echo "Built: $APP_PATH (embedded AOT frameworks: $fw_count)"

if [[ -n "$DEVICE_UDID" ]]; then
  echo "=== Installing Henge.app to device $DEVICE_UDID ==="
  xcrun devicectl device install app --device "$DEVICE_UDID" "$APP_PATH"
  echo "Install complete."
fi
