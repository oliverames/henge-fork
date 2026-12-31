#!/bin/zsh
set -euo pipefail
# Boot a macOS guest on a fresh APFS clone (never modifying BACKUP_DIR), harden it via
# prepare_guest.sh, wait for strict settle, and save a golden snapshot + slide log.
#
# Required environment variables:
#   BACKUP_DIR   Read-only directory containing AVPBooter.vmapple2.bin, disk.img, auxiliary.bin
#   WORK_DIR     Working directory for the APFS clone, snapshot, and log
#   ECID         Guest ECID matching auxiliary.bin
# Optional:
#   HENGE_REPO   Repo root (default: two levels above this script)
#   GUEST_USER   Guest login user (default: $USER)
#   SSH_KEY      Path to SSH private key
#   SSH_PORT     Host forwarded SSH port (default: 2222)
#   CPUS         vCPU count (default: 4)
#   RAM_MB       Guest RAM in MiB (default: 8192)
#   SNAP_NAME    Output snapshot filename inside WORK_DIR (default: golden.snap)
#   CAPTURE_DIR  If set, pass HV_AOT_CAPTURE=<CAPTURE_DIR> during boot/settle

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
HENGE_REPO="${HENGE_REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
BACKUP_DIR="${BACKUP_DIR:?Set BACKUP_DIR to a read-only macOS VM backup directory}"
WORK_DIR="${WORK_DIR:?Set WORK_DIR to a writable scratch directory}"
ECID="${ECID:?Set ECID to the guest machine ECID}"
GUEST_USER="${GUEST_USER:-$USER}"
SSH_KEY="${SSH_KEY:-}"
SSH_PORT="${SSH_PORT:-2222}"
CPUS="${CPUS:-4}"
RAM_MB="${RAM_MB:-8192}"
SNAP_NAME="${SNAP_NAME:-golden.snap}"
CAPTURE_DIR="${CAPTURE_DIR:-}"

CLONE="$WORK_DIR/vm-golden"
CMD="$WORK_DIR/cmd-golden.txt"
LOG="$WORK_DIR/golden_capture.log"
SNAP="$WORK_DIR/$SNAP_NAME"

mkdir -p "$WORK_DIR"
rm -rf "$CLONE" "$CMD" "$SNAP" "$LOG"
cp -c -R "$BACKUP_DIR" "$CLONE"
: > "$CMD"

VM_PID=""
cleanup() {
  set +e
  [[ -n "$VM_PID" ]] && kill -TERM "$VM_PID" 2>/dev/null || true
}
trap cleanup EXIT

EXTRA_ENV=()
if [[ -n "$CAPTURE_DIR" ]]; then
  mkdir -p "$CAPTURE_DIR"
  EXTRA_ENV+=(HV_AOT_CAPTURE="$CAPTURE_DIR")
fi

echo "=== Booting APFS clone ($CLONE) to capture $SNAP ==="
env HV_SNAPSHOT_ALLOW_CLONE=1 HV_NO_DT_FIXUP=1 HV_NET_FWD="${SSH_PORT}:22" HV_INPUT_FILE="$CMD" "${EXTRA_ENV[@]}" \
  "$HENGE_REPO/build/hengevm" --no-pvg --cpus "$CPUS" --ram "$RAM_MB" \
  --rom "$CLONE/AVPBooter.vmapple2.bin" --disk "$CLONE/disk.img" --aux "$CLONE/auxiliary.bin" \
  --ecid "$ECID" > "$LOG" 2>&1 &
VM_PID=$!

SSH_OPTS=(-4 -p "$SSH_PORT" -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5 -o ServerAliveInterval=10)
[[ -n "$SSH_KEY" ]] && SSH_OPTS+=(-i "$SSH_KEY")

t0=$(date +%s)
ssh_ok=0
for i in $(seq 1 90); do
  if ! kill -0 "$VM_PID" 2>/dev/null; then
    echo "ERROR: hengevm exited early during boot"
    tail -n 40 "$LOG"
    exit 1
  fi
  if ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" "echo SSH_OK" 2>/dev/null | grep -q SSH_OK; then
    ssh_ok=1
    break
  fi
  (( i % 10 == 0 )) && echo "linkflap" >> "$CMD"
  sleep 3
done
[[ $ssh_ok -eq 1 ]] || { echo "ERROR: SSH timeout"; tail -n 40 "$LOG"; exit 1; }
echo "SSH ready in $(( $(date +%s) - t0 ))s"

GUEST_HOST=127.0.0.1 GUEST_USER="$GUEST_USER" SSH_PORT="$SSH_PORT" SSH_KEY="$SSH_KEY" HARDEN=1 \
  "$SCRIPT_DIR/prepare_guest.sh"

echo "=== Waiting for guest settle (<30% total CPU, <5% noisy daemons, 3x5s) ==="
consec=0
for i in $(seq 1 60); do
  read cpu_busy noisy_cpu top3 <<< $(ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" '
    c=$(ps -axo %cpu= | awk "{s+=\$1} END {printf \"%.0f\", s}")
    n=$(ps -axo %cpu=,comm= | awk "BEGIN{IGNORECASE=1; s=0} /spotlightknowledged|corespotlightd|mds_stores|\/mds$|siri|assistantd|suggestd|mediaanalysisd|photoanalysisd|softwareupdated|mobileassetd|duetexpertd|XProtectRemediator/ {s+=$1} END {printf \"%.0f\", s}")
    t=$(ps -axo %cpu=,comm= | sort -rn | awk "NR<=3{printf \"%s(%.0f%%) \", \$2, \$1}")
    echo "$c $n $t"
  ')
  echo "  settle[$i]: total=${cpu_busy}% noisy=${noisy_cpu}% consec=$consec | top: $top3"
  if (( cpu_busy < 30 && noisy_cpu < 5 )); then
    consec=$((consec + 1))
    (( consec >= 3 )) && break
  else
    consec=0
  fi
  sleep 5
done

ssh "${SSH_OPTS[@]}" "${GUEST_USER}@127.0.0.1" "sync; sleep 1" 2>/dev/null || true
echo "saveexit $SNAP" >> "$CMD"
wait "$VM_PID" || true
VM_PID=""
ls -lh "$SNAP"
grep -E "snapshot: saved|vbar_el1" "$LOG" | tail -n 5 || true
