#!/bin/zsh
set -euo pipefail

# Run one settled Speedometer 3.0 + microbenchmark arm on macOS hengevm from a golden snapshot.
# Clones the matching VM directory with APFS copy-on-write (`cp -c`) so the golden disk stays untouched.
#
# Usage:
#   run_mac_sp3.sh <arm_name> <jit_off:0|1> [timeout_s] [extra env vars...]
#
# Required environment variables:
#   WORK_DIR        Scratch directory for clones, logs, and JSON outputs
#   GOLDEN_VM_DIR   Frozen VM directory matching GOLDEN_SNAP (AVPBooter.vmapple2.bin, disk.img, auxiliary.bin)
#   GOLDEN_SNAP     Path to golden .snap file
#   GUEST_USER      macOS username inside the guest
#   SSH_KEY         SSH private key accepted by the guest
#   ECID            Guest ECID matching auxiliary.bin
#
# Optional environment variables:
#   HENGE_REPO      Path to Henge repository (default: two levels above this script)
#   CPUS            Guest vCPU count (default: 4)
#   RAM_MB          Guest RAM in MiB (default: 8192)
#   SSH_PORT        Host port forwarded to guest port 22 (default: 2222)
#   PROXY_PORT      Local Speedometer proxy port (default: 8765)

ARM="${1:?arm_name required}"
JIT_OFF="${2:-1}"
TIMEOUT_S="${3:-600}"
shift 3 || true

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="${HENGE_REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
PROXY="$SCRIPT_DIR/sp3_proxy.py"

: "${WORK_DIR:?WORK_DIR env var is required}"
: "${GOLDEN_VM_DIR:?GOLDEN_VM_DIR env var is required}"
: "${GOLDEN_SNAP:?GOLDEN_SNAP env var is required}"
: "${GUEST_USER:?GUEST_USER env var is required}"
: "${SSH_KEY:?SSH_KEY env var is required}"
: "${ECID:?ECID env var is required}"

CPUS="${CPUS:-4}"
RAM_MB="${RAM_MB:-8192}"
SSH_PORT="${SSH_PORT:-2222}"
PROXY_PORT="${PROXY_PORT:-8765}"

mkdir -p "$WORK_DIR"
CLONE="$WORK_DIR/vm-run-$ARM"
CMD="$WORK_DIR/cmd-$ARM.txt"
LOG="$WORK_DIR/${ARM}.log"
OUT_JSON="$WORK_DIR/sp3_${ARM}.json"
REPORT_TMP="$WORK_DIR/sp3_report_${ARM}.json"

SSH_OPTS=(
  -4 -p "$SSH_PORT" -i "$SSH_KEY"
  -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
  -o ConnectTimeout=5 -o ServerAliveInterval=10
)

cleanup() {
  set +e
  [[ -n "${TUN_PID:-}" ]] && kill "$TUN_PID" 2>/dev/null || true
  [[ -n "${VM_PID:-}" ]] && kill -TERM "$VM_PID" 2>/dev/null || true
  [[ -n "${PROXY_PID:-}" ]] && kill "$PROXY_PID" 2>/dev/null || true
  sleep 1
  [[ -n "${VM_PID:-}" ]] && kill -9 "$VM_PID" 2>/dev/null || true
  rm -rf "$CLONE" "$CMD" "$REPORT_TMP"
}
trap cleanup EXIT

rm -f "$REPORT_TMP" "$OUT_JSON" "$LOG" "$CMD"
rm -rf "$CLONE"
cp -c -R "$GOLDEN_VM_DIR" "$CLONE"
: > "$CMD"

python3 "$PROXY" "$PROXY_PORT" "$REPORT_TMP" > "$WORK_DIR/${ARM}_proxy.log" 2>&1 &
PROXY_PID=$!
sleep 1

echo "=== Starting $ARM (JIT_OFF=$JIT_OFF, TIMEOUT=$TIMEOUT_S) ==="
env HV_SNAPSHOT_ALLOW_CLONE=1 HV_NO_DT_FIXUP=1 HV_NET_FWD="${SSH_PORT}:22" HV_INPUT_FILE="$CMD" "$@" \
  "$REPO/build/hengevm" --no-pvg --stats 10 --cpus "$CPUS" --ram "$RAM_MB" \
  --rom "$CLONE/AVPBooter.vmapple2.bin" --disk "$CLONE/disk.img" --aux "$CLONE/auxiliary.bin" \
  --ecid "$ECID" --resume "$GOLDEN_SNAP" > "$LOG" 2>&1 &
VM_PID=$!

# Wait for SSH (deadline 90s)
t0=$(date +%s)
sleep 4
echo "linkflap" >> "$CMD"
ssh_ok=0
for i in $(seq 1 40); do
  if ! kill -0 "$VM_PID" 2>/dev/null; then
    echo "ERROR: hengevm exited early during resume!"
    tail -n 40 "$LOG"
    exit 1
  fi
  if ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" "echo SSH_OK" 2>/dev/null | grep -q SSH_OK; then
    ssh_ok=1
    break
  fi
  if (( i == 10 || i == 20 )); then
    echo "linkflap" >> "$CMD"
  fi
  sleep 2
done
if (( ssh_ok == 0 )); then
  echo "ERROR: SSH timeout after $(($(date +%s)-t0))s"
  tail -n 40 "$LOG"
  exit 1
fi
echo "SSH_READY in $(($(date +%s)-t0))s"

# Configure Safari JSC JIT setting via LDMGlobalEnabled
if [[ "$JIT_OFF" == "1" ]]; then
  ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" '
    defaults write -g LDMGlobalEnabled -bool true
    killall -9 Safari com.apple.WebKit.WebContent com.apple.WebKit.Networking 2>/dev/null || true
  '
else
  ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" '
    defaults write -g LDMGlobalEnabled -bool false
    killall -9 Safari com.apple.WebKit.WebContent com.apple.WebKit.Networking 2>/dev/null || true
  '
fi

# Strict settle gate: 3 consecutive samples with total CPU < 40% and noisy daemons < 5%
consec=0
settled=0
for i in $(seq 1 40); do
  cpu_pct=$(ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" "ps -A -o %cpu= | awk '{s+=\$1} END {printf \"%.0f\", s}'" 2>/dev/null || echo 999)
  noisy_pct=$(ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" "ps -axo %cpu=,comm= | awk 'BEGIN{IGNORECASE=1; s=0} /spotlightknowledged|corespotlightd|mds_stores|\/mds\$|siri|assistantd|suggestd|mediaanalysisd|photoanalysisd|softwareupdated|mobileassetd|duetexpertd/ {s+=\$1} END {printf \"%.0f\", s}'" 2>/dev/null || echo 999)
  echo "  settle[$i]: guest_cpu=${cpu_pct}% noisy_cpu=${noisy_pct}% consec=${consec}"
  if [[ "$cpu_pct" =~ ^[0-9]+$ ]] && [[ "$noisy_pct" =~ ^[0-9]+$ ]] && (( cpu_pct < 40 && noisy_pct < 5 )); then
    (( consec++ )) || true
    if (( consec >= 3 )); then
      settled=1
      break
    fi
  else
    consec=0
  fi
  sleep 3
done
if (( settled != 1 )); then
  echo "SETTLE_FAILED: guest did not settle cleanly. Aborting arm."
  exit 2
fi

# Quick PRE microbench: SPAWN_50 + COPY_320MB
ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" '
python3 - << "PY"
import subprocess, time
t0 = time.perf_counter()
for _ in range(50):
    subprocess.run(["/usr/bin/true"], check=True)
t1 = time.perf_counter()
print(f"PRE_SPAWN_50: {(t1-t0)*1000/50:.2f} ms")
src = bytearray(32 * 1024 * 1024)
dst = bytearray(32 * 1024 * 1024)
t0 = time.perf_counter()
for _ in range(10):
    dst[:] = src
t1 = time.perf_counter()
print(f"PRE_COPY_320MB: {(t1-t0)*1000:.2f} ms")
PY
'

# Open reverse tunnel to host sp3_proxy.py
ssh "${SSH_OPTS[@]}" -N -R "${PROXY_PORT}:127.0.0.1:${PROXY_PORT}" "${GUEST_USER}@127.0.0.1" &
TUN_PID=$!
sleep 2

sp3_t0=$(date +%s)
echo "SP3_START ts=$sp3_t0"
for try in 1 2 3; do
  if ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" "open -a Safari \"http://127.0.0.1:${PROXY_PORT}/?startAutomatically\""; then
    break
  fi
  sleep 3
done

checked_vmmap=0
while true; do
  now=$(date +%s)
  elapsed=$((now - sp3_t0))
  if [[ -s "$REPORT_TMP" ]]; then
    cp "$REPORT_TMP" "$OUT_JSON"
    echo "SP3_DONE in ${elapsed}s"
    break
  fi
  if ! kill -0 "$VM_PID" 2>/dev/null; then
    echo "ERROR: hengevm died at ${elapsed}s!"
    tail -n 50 "$LOG"
    exit 1
  fi
  if (( checked_vmmap == 0 && elapsed >= 25 )); then
    checked_vmmap=1
    wc_pid=$(ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" "pgrep -f com.apple.WebKit.WebContent | head -n 1" 2>/dev/null || true)
    if [[ -n "$wc_pid" ]]; then
      jit_cnt=$(ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" "vmmap -summary $wc_pid 2>/dev/null | grep -i 'JS JIT' || true" 2>/dev/null || true)
      echo "  WebContent pid=$wc_pid JS_JIT_check: ${jit_cnt:-NONE (0 JIT regions)}"
    fi
  fi
  if (( elapsed % 30 == 0 && elapsed > 0 )); then
    echo "  [t=${elapsed}s] still running..."
    tail -n 6 "$LOG" | grep -E "aot:|aot_vs_interp:|stats|smc" || true
  fi
  if (( elapsed >= TIMEOUT_S )); then
    echo "TIMEOUT after ${elapsed}s"
    tail -n 40 "$LOG"
    exit 1
  fi
  sleep 2
done

python3 - "$OUT_JSON" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
if "Score" in d:
    s = d["Score"]
    print(f"SCORE: {s['mean']:.2f} +/- {s['delta']:.2f} (values: {[round(v,2) for v in s.get('values',[])]})")
syncs, asyncs, suites = [], [], []
for k, v in d.items():
    if not isinstance(v, dict) or "mean" not in v:
        continue
    if k.endswith("/Sync"):
        syncs.append(v["mean"])
    elif k.endswith("/Async"):
        asyncs.append(v["mean"])
    elif "/" not in k and k != "Score" and not k.startswith("Iteration-"):
        suites.append((v["mean"], k))
if syncs or asyncs:
    ts, ta = sum(syncs), sum(asyncs)
    tot = ts + ta
    print(f"SYNC/ASYNC: Sync={ts:.1f} ms ({100*ts/tot:.1f}%), Async={ta:.1f} ms ({100*ta/tot:.1f}%), Total={tot:.1f} ms")
suites.sort(reverse=True)
print("TOP_5_SUITES:", [(k, round(m, 1)) for m, k in suites[:5]])
PY

ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" "sudo shutdown -h now" 2>/dev/null || true
sleep 2
