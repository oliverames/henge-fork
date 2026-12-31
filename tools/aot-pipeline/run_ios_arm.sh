#!/bin/zsh
set -euo pipefail

# Run one settled, Hot Speedometer 3.0 arm on a connected iPhone from InstantResume
# (`Documents/resume.hsnap`), capture screenshot + telemetry (rusage, thermal, window, AOT/JIT/interp),
# and re-suspend cleanly so slides stay frozen for the next arm.
#
# Usage:
#   run_ios_arm.sh <arm_name> <mode:tap|boost|ref> <jit_off:0|1> [extra HV_* env lines...]
#
# Required environment variables:
#   DEVICE_UDID   Target iOS device UDID
#   BUNDLE_ID     Installed Henge app bundle ID (e.g. com.example.henge)
#   GUEST_HOST    SSH hostname or IP of the macOS guest (e.g. Tailscale IP)
#   GUEST_USER    macOS username inside the guest
#
# Optional environment variables:
#   SSH_KEY       Path to SSH private key (uses default ssh config if unset)
#   OUT_DIR       Output directory for logs, screenshots, and JSON (default: /tmp/henge-ios-3way)
#   USE_PROXY     Set to 1 to run local sp3_proxy.py inside the guest for full JSON capture (default: 1)
#                 Set to 0 to hit https://browserbench.org/Speedometer3.0/?startAutomatically directly.

ARM="${1:?arm_name required}"
MODE="${2:?mode required: tap|boost|ref}"
JIT_OFF="${3:?jit_off required: 0|1}"
shift 3 || true

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

: "${DEVICE_UDID:?DEVICE_UDID env var is required}"
: "${BUNDLE_ID:?BUNDLE_ID env var is required}"
: "${GUEST_HOST:?GUEST_HOST env var is required}"
: "${GUEST_USER:?GUEST_USER env var is required}"

OUT_DIR="${OUT_DIR:-/tmp/henge-ios-3way}"
USE_PROXY="${USE_PROXY:-1}"
mkdir -p "$OUT_DIR"
OUT_JSON="$OUT_DIR/sp3_${ARM}.json"

SSH_OPTS=(-o ConnectTimeout=8 -o BatchMode=yes -o ServerAliveInterval=10)
if [[ -n "${SSH_KEY:-}" ]]; then
  SSH_OPTS+=(-i "$SSH_KEY")
fi

SUSPENDED=0

stop_app() {
  local pid
  pid=$(xcrun devicectl device info processes --device "$DEVICE_UDID" 2>/dev/null \
    | awk -v pat="/Henge.app/Henge" '$0 ~ pat {print $1; exit}')
  if [[ -n "${pid:-}" ]]; then
    xcrun devicectl device process signal --device "$DEVICE_UDID" --pid "$pid" --signal SIGTERM >/dev/null 2>&1 || true
    sleep 2
  fi
}

push_doc() {
  local src="$1" dst="$2"
  xcrun devicectl device copy to --device "$DEVICE_UDID" \
    --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --source "$src" --destination "$dst" >/dev/null
}

pull_doc() {
  local src="$1" dst="$2"
  xcrun devicectl device copy from --device "$DEVICE_UDID" \
    --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --source "$src" --destination "$dst" >/dev/null
}

cleanup() {
  set +e
  if [[ "$SUSPENDED" -eq 0 ]]; then
    echo "[$ARM] Cleanup: stopping Henge on device..."
    stop_app
  fi
}
trap cleanup EXIT

if [[ "$MODE" == "tap" ]]; then
  LAUNCH_ENV='{"HENGE_AUTOPILOT":"1","HV_NO_JIT":"1"}'
  cat > "$OUT_DIR/${ARM}-env.txt" <<'EOF'
HV_STATS=10
HV_EL0_WINDOW=8
HV_SHARED_KEEP=1
HV_QOS=ui
HV_THERMAL_GOVERNOR=0
HV_NO_DT_FIXUP=1
HV_NO_JIT=1
HV_IPHONE_RULES=1
HV_SUPERBLOCKS=0
HV_WFI_SPIN=0
EOF
elif [[ "$MODE" == "boost" ]]; then
  LAUNCH_ENV='{"HENGE_AUTOPILOT":"1","HV_BOOST":"1"}'
  cat > "$OUT_DIR/${ARM}-env.txt" <<'EOF'
HV_STATS=10
HV_EL0_WINDOW=8
HV_SHARED_KEEP=1
HV_QOS=ui
HV_THERMAL_GOVERNOR=0
HV_NO_DT_FIXUP=1
HV_BOOST=1
HV_SUPERBLOCKS=0
HV_WFI_SPIN=0
EOF
else
  LAUNCH_ENV='{"HENGE_AUTOPILOT":"1","HV_NO_AOT":"1"}'
  cat > "$OUT_DIR/${ARM}-env.txt" <<'EOF'
HV_STATS=10
HV_EL0_WINDOW=0
HV_SHARED_KEEP=1
HV_QOS=ui
HV_THERMAL_GOVERNOR=0
HV_NO_DT_FIXUP=1
HV_NO_AOT=1
HV_SUPERBLOCKS=0
HV_WFI_SPIN=0
EOF
fi
for extra in "$@"; do
  echo "$extra" >> "$OUT_DIR/${ARM}-env.txt"
done

rm -f "$OUT_JSON" "$OUT_DIR/${ARM}-bench.txt"
push_doc "$OUT_DIR/${ARM}-env.txt" Documents/henge-env.txt
printf 'cpus 4\ninstantresume on\nmac\n' > "$OUT_DIR/${ARM}-autopilot.txt"
push_doc "$OUT_DIR/${ARM}-autopilot.txt" Documents/henge-autopilot.txt

echo "=== [$ARM] Launching mode=$MODE jit_off=$JIT_OFF ==="
t0=$(date +%s)
xcrun devicectl device process launch --device "$DEVICE_UDID" --terminate-existing -e "$LAUNCH_ENV" "$BUNDLE_ID"

deadline=$(( t0 + 180 ))
ssh_ok=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  if ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" 'echo READY' >/dev/null 2>&1; then
    ssh_ok=1
    break
  fi
  sleep 3
done
if [ "$ssh_ok" -ne 1 ]; then
  echo "[$ARM] ERROR: SSH timeout after 180s!"
  pull_doc Documents/henge.log "$OUT_DIR/${ARM}-henge.log" || true
  tail -n 35 "$OUT_DIR/${ARM}-henge.log" || true
  exit 1
fi
echo "[$ARM] SSH READY in $(( $(date +%s) - t0 ))s"

# Toggle Safari JSC JIT via LDMGlobalEnabled (no TCC failure over SSH)
if [[ "$JIT_OFF" == "1" ]]; then
  ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" '
    defaults write -g LDMGlobalEnabled -bool true
    killall -9 Safari com.apple.WebKit.WebContent com.apple.WebKit.Networking 2>/dev/null || true
    echo "GUEST_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ) LDM=$(defaults read -g LDMGlobalEnabled)"
  '
else
  ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" '
    defaults write -g LDMGlobalEnabled -bool false
    killall -9 Safari com.apple.WebKit.WebContent com.apple.WebKit.Networking 2>/dev/null || true
    echo "GUEST_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ) LDM=$(defaults read -g LDMGlobalEnabled)"
  '
fi

# Copy guest_bench.sh (and optionally local sp3_proxy.py so proxy traffic stays local inside guest)
scp "${SSH_OPTS[@]}" "$SCRIPT_DIR/guest_bench.sh" "${GUEST_USER}@${GUEST_HOST}:~/guest_bench.sh" >/dev/null
SP3_URL_ARG="https://browserbench.org/Speedometer3.0/?startAutomatically"
if [[ "$USE_PROXY" == "1" ]]; then
  scp "${SSH_OPTS[@]}" "$SCRIPT_DIR/sp3_proxy.py" "${GUEST_USER}@${GUEST_HOST}:~/sp3_proxy.py" >/dev/null
  ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" '
    pkill -f sp3_proxy.py 2>/dev/null || true
    rm -f /tmp/sp3_report.json
    nohup python3 ~/sp3_proxy.py 8765 /tmp/sp3_report.json ~/.sp3_cache </dev/null >/tmp/sp3_proxy.log 2>&1 &
    sleep 1
  '
  SP3_URL_ARG="http://127.0.0.1:8765/?startAutomatically"
fi

JSC_PREFIX=""
[[ "$JIT_OFF" == "1" ]] && JSC_PREFIX="JSC_useJIT=0 "
ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" \
  "chmod +x ~/guest_bench.sh && SP3_URL_OVERRIDE='${SP3_URL_ARG}' ${JSC_PREFIX}~/guest_bench.sh" \
  > "$OUT_DIR/${ARM}-bench.txt" 2>&1 &
BENCH_PID=$!

snapped=0
jit_checked=0
deadline=$(( $(date +%s) + 840 ))
while kill -0 "$BENCH_PID" 2>/dev/null && [ "$(date +%s)" -lt "$deadline" ]; do
  if [ "$jit_checked" -eq 0 ] && [ -f "$OUT_DIR/${ARM}-bench.txt" ] && grep -q 'SP3_URL.*#running' "$OUT_DIR/${ARM}-bench.txt"; then
    sleep 5
    ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" '
      p=$(pgrep -x com.apple.WebKit.WebContent | head -n 1 || true)
      if [ -n "$p" ]; then
        echo "WEBC_PID=$p JS_JIT=$(vmmap -summary "$p" 2>/dev/null | grep -i "JS JIT" | tr -s " " || echo NONE)"
      fi
    ' || true
    jit_checked=1
  fi
  if [ "$snapped" -eq 0 ] && [ -f "$OUT_DIR/${ARM}-bench.txt" ] && grep -q 'SP3_READY_FOR_SNAP' "$OUT_DIR/${ARM}-bench.txt"; then
    echo "[$ARM] Speedometer 3.0 done! Snapping Safari summary..."
    printf 'snap %s\n' "$ARM" >> "$OUT_DIR/${ARM}-autopilot.txt"
    push_doc "$OUT_DIR/${ARM}-autopilot.txt" Documents/henge-autopilot.txt
    sleep 5
    pull_doc "Documents/${ARM}.jpg" "$OUT_DIR/${ARM}.jpg" || true
    ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" 'touch /tmp/sp3_snap_done' >/dev/null 2>&1 || true
    snapped=1
  fi
  sleep 3
done
bench_rc=0
wait "$BENCH_PID" || bench_rc=$?
cat "$OUT_DIR/${ARM}-bench.txt"

if [[ "$USE_PROXY" == "1" ]]; then
  if scp "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}:/tmp/sp3_report.json" "$OUT_JSON" >/dev/null 2>&1; then
    python3 - "$OUT_JSON" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
sc = d.get("Score", {})
vals = [round(v, 2) for v in sc.get("values", [])]
print(f"SP3_JSON_SCORE: {sc.get('mean', 0):.2f} +/- {sc.get('delta', 0):.2f} (values: {vals})")
sync_sum = async_sum = 0.0
suites = []
for k, v in d.items():
    if "/" not in k and k not in ("Score", "Total") and not k.startswith("Iteration-"):
        if isinstance(v, dict) and "mean" in v:
            suites.append((v["mean"], k))
    elif k.endswith("/Sync") and isinstance(v, dict):
        sync_sum += v.get("mean", 0.0)
    elif k.endswith("/Async") and isinstance(v, dict):
        async_sum += v.get("mean", 0.0)
tot = sync_sum + async_sum
if tot > 0:
    print(f"SP3_JSON_SYNC_ASYNC: Sync={sync_sum:.1f} ms ({100*sync_sum/tot:.1f}%), Async={async_sum:.1f} ms ({100*async_sum/tot:.1f}%), Total={tot:.1f} ms")
suites.sort(reverse=True)
print("SP3_JSON_TOP5:", [(k, round(m, 1)) for m, k in suites[:5]])
PY
  else
    echo "[$ARM] WARNING: /tmp/sp3_report.json not pulled from guest."
  fi
  ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" 'pkill -f sp3_proxy.py 2>/dev/null || true' >/dev/null 2>&1 || true
fi

# Re-suspend cleanly so the next arm resumes in seconds from the same frozen slides
echo "[$ARM] Re-suspending device cleanly..."
printf 'suspend\nexit\n' >> "$OUT_DIR/${ARM}-autopilot.txt"
push_doc "$OUT_DIR/${ARM}-autopilot.txt" Documents/henge-autopilot.txt
s_dead=$(( $(date +%s) + 100 ))
while [ "$(date +%s)" -lt "$s_dead" ]; do
  sleep 4
  pull_doc Documents/henge.log "$OUT_DIR/${ARM}-henge.log" || true
  if grep -v '\[prev\]' "$OUT_DIR/${ARM}-henge.log" 2>/dev/null | grep -q '\[autopilot\] suspend OK'; then
    SUSPENDED=1
    break
  fi
done
sleep 2
stop_app
pull_doc Documents/henge.log "$OUT_DIR/${ARM}-henge.log" || true

echo "=== [$ARM] ENGINE TELEMETRY SUMMARY (bench_rc=$bench_rc) ==="
grep -v '\[prev\]' "$OUT_DIR/${ARM}-henge.log" \
  | grep -E "booting|window pool|HV_AOT:.*loaded|resumed in|thermal |battery |host rusage|el0 window|aot:|aot_vs_interp|hle:|evictions|suspend OK" \
  | tail -n 45
exit "$bench_rc"
