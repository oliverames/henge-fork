#!/bin/zsh
set -euo pipefail

# Guest-side Speedometer 3.0 + microbenchmark runner with strict settle gate.
# Run inside the macOS guest over SSH.
#
# Optional environment variables:
#   SP3_URL_OVERRIDE   URL to open in Safari (default: https://browserbench.org/Speedometer3.0/?startAutomatically)
#   SETTLE_CPU_MAX     Max total guest CPU % for settle check (default: 40)
#   SETTLE_NOISY_MAX   Max background indexing/Siri daemon CPU % (default: 5)
#   SP3_TIMEOUT_S      Max seconds to wait for Safari #summary (default: 540)

JSC=/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc
SETTLE_CPU_MAX="${SETTLE_CPU_MAX:-40}"
SETTLE_NOISY_MAX="${SETTLE_NOISY_MAX:-5}"
SP3_TIMEOUT_S="${SP3_TIMEOUT_S:-540}"

run_jsc() {
  local label=$1
  $JSC -e '
    function hotFP() { let s = 0; for (let i = 0; i < 20000000; i++) s += i; return s; }
    function hotInt() { let s = 0; for (let i = 0; i < 20000000; i++) s = (s + i) | 0; return s; }
    hotFP(); hotInt();
    let fp = [], ints = [];
    for (let k = 0; k < 5; k++) { let t0 = Date.now(); hotFP(); fp.push(Date.now() - t0); }
    for (let k = 0; k < 5; k++) { let t0 = Date.now(); hotInt(); ints.push(Date.now() - t0); }
    print("'"$label"' JSC_20M_FP_MS=" + fp.join(",") + " JSC_20M_INT_MS=" + ints.join(","));
  '
}

run_spawn() {
  local label=$1
  python3 -c '
import subprocess, time
t0 = time.monotonic()
for _ in range(50):
    subprocess.run(["/usr/bin/true"], check=True)
dt = (time.monotonic() - t0) * 1000.0 / 50.0
print(f"'"$label"' SPAWN_50={dt:.2f} ms/spawn")
'
}

run_micro() {
  $JSC -e '
    function chase(bytes, steps) {
      const n = bytes >>> 2;
      const a = new Uint32Array(n);
      let p = 0;
      const stride = 4099;
      for (let i = 0; i < n; i++) {
        let nxt = (p + stride) % n;
        a[p] = nxt;
        p = nxt;
      }
      let cur = 0;
      let t0 = Date.now();
      for (let i = 0; i < steps; i++) cur = a[cur];
      return {ms: Date.now() - t0, sink: cur};
    }
    const c4 = chase(4 * 1024 * 1024, 2000000);
    const c32 = chase(32 * 1024 * 1024, 2000000);
    const bufA = new Uint8Array(16 * 1024 * 1024);
    const bufB = new Uint8Array(16 * 1024 * 1024);
    let t0 = Date.now();
    for (let k = 0; k < 20; k++) bufB.set(bufA);
    let copyMs = Date.now() - t0;
    print(`MICRO CHASE_4M_2M=${c4.ms}ms CHASE_32M_2M=${c32.ms}ms COPY_320MB=${copyMs}ms (${(320/(copyMs/1000)).toFixed(0)}MB/s) sink=${c4.sink^c32.sink}`);
  '
  python3 -c '
import os, time
t0 = time.monotonic()
for _ in range(100000):
    os.getpid()
dt = (time.monotonic() - t0) * 1000.0
print(f"MICRO GETPID_100K={dt:.1f}ms ({dt*10:.2f} us/call)")
'
}

run_dd() {
  local w_out r_out
  rm -f /tmp/dd_bench.bin
  w_out=$(dd if=/dev/zero of=/tmp/dd_bench.bin bs=1m count=32 2>&1 | tail -n 1)
  r_out=$(dd if=/tmp/dd_bench.bin of=/dev/null bs=1m count=32 2>&1 | tail -n 1)
  rm -f /tmp/dd_bench.bin
  echo "DD_WRITE: $w_out"
  echo "DD_READ:  $r_out"
}

echo "=== GUEST_BENCH_START $(date -u +%Y-%m-%dT%H:%M:%SZ) ncpu=$(sysctl -n hw.ncpu) ram=$(sysctl -n hw.memsize) ==="
nohup caffeinate -u -d -i -t 3600 </dev/null >/dev/null 2>&1 &
defaults -currentHost write com.apple.screensaver idleTime 0 2>/dev/null || true
killall Safari 2>/dev/null || true
rm -rf ~/Library/Saved\ Application\ State/com.apple.Safari.savedState 2>/dev/null || true

# Strict settle gate: 3 consecutive 5s samples with total CPU and noisy daemons below limits.
# Never run Speedometer on timeout.
consec=0
settled=0
for i in $(seq 1 48); do
  cpu_busy=$(ps -axo %cpu= | awk '{s+=$1} END {printf "%.0f", s}')
  noisy_cpu=$(ps -axo %cpu=,comm= | awk 'BEGIN{IGNORECASE=1; s=0} /spotlightknowledged|corespotlightd|mds_stores|\/mds$|siri|assistantd|suggestd|mediaanalysisd|photoanalysisd|softwareupdated|mobileassetd|duetexpertd|XProtectRemediator/ {s+=$1} END {printf "%.0f", s}')
  top3=$(ps -axo %cpu=,comm= | sort -rn | awk 'NR<=3{printf "%s(%.0f%%) ", $2, $1}')
  echo "SETTLE t=$((i*5))s total_cpu=${cpu_busy}% noisy_cpu=${noisy_cpu}% consec=${consec} $(uptime) | top: ${top3}"
  if [ "$cpu_busy" -lt "$SETTLE_CPU_MAX" ] && [ "$noisy_cpu" -lt "$SETTLE_NOISY_MAX" ]; then
    consec=$((consec + 1))
    if [ "$consec" -ge 3 ]; then
      settled=1
      echo "SETTLE_OK t=$((i*5))s total_cpu=${cpu_busy}% noisy_cpu=${noisy_cpu}% $(uptime)"
      break
    fi
  else
    consec=0
  fi
  sleep 5
done

if [ "$settled" -ne 1 ]; then
  echo "SETTLE_FAILED: guest did not stay <${SETTLE_CPU_MAX}% total CPU and <${SETTLE_NOISY_MAX}% noisy daemons for 3 consecutive samples within 240s. Aborting arm."
  exit 2
fi

run_jsc PRE
run_spawn PRE
run_micro
run_dd

SP3_URL="${SP3_URL_OVERRIDE:-https://browserbench.org/Speedometer3.0/?startAutomatically}"
echo "SP3_LAUNCH_URL=$SP3_URL"

osascript -e "
tell application \"Safari\"
  activate
  close every window
  make new document with properties {URL:\"$SP3_URL\"}
end tell
" 2>/dev/null || open -a Safari "$SP3_URL"
sleep 3
osascript -e 'tell application "Safari" to activate' 2>/dev/null || true

SP3_TIMEOUT_S="$SP3_TIMEOUT_S" python3 <<'PY'
import os, subprocess, sys, time
t_open = time.monotonic()
t_run = None
deadline = t_open + float(os.environ.get("SP3_TIMEOUT_S", "540"))
last_url = ""
next_ps = t_open + 10.0
while time.monotonic() < deadline:
    now = time.monotonic()
    p = subprocess.run(
        ["osascript", "-e", 'tell application "Safari" to get URL of front document'],
        capture_output=True, text=True
    )
    url = p.stdout.strip()
    if not url:
        p2 = subprocess.run(
            ["osascript", "-e", 'tell application "Safari" to get URL of current tab of front window'],
            capture_output=True, text=True
        )
        url = p2.stdout.strip()
    if url != last_url:
        print(f"SP3_URL t={now-t_open:.1f}s url={url}", flush=True)
        last_url = url
    if "#running" in url and t_run is None:
        t_run = now
    if "#summary" in url or "#details" in url:
        dur = now - (t_run if t_run is not None else t_open)
        print(f"SP3_DONE duration={dur:.1f}s total={now-t_open:.1f}s url={url}", flush=True)
        sys.exit(0)
    if now >= next_ps:
        ps = subprocess.run(["ps", "-axo", "%cpu=,comm="], capture_output=True, text=True)
        rows = []
        tot = 0.0
        for line in ps.stdout.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                try:
                    c = float(parts[0])
                except ValueError:
                    continue
                tot += c
                if c >= 1.0:
                    name = parts[1].rsplit("/", 1)[-1]
                    rows.append((c, name))
        rows.sort(reverse=True)
        top5 = " ".join(f"{n}({c:.0f}%)" for c, n in rows[:5])
        print(f"SP3_TOP t={now-t_open:.0f}s tot={tot:.0f}% | {top5}", flush=True)
        next_ps = now + 10.0
    time.sleep(2)
print("SP3_DONE=TIMEOUT", flush=True)
sys.exit(1)
PY
sp3_rc=$?
if [ $sp3_rc -ne 0 ]; then
  killall Safari 2>/dev/null || true
  exit $sp3_rc
fi

echo "=== SP3_READY_FOR_SNAP ==="
rm -f /tmp/sp3_snap_done
for i in $(seq 1 30); do
  [ -f /tmp/sp3_snap_done ] && break
  sleep 1
done

killall Safari 2>/dev/null || true
sleep 1
run_jsc POST
run_spawn POST
echo "=== GUEST_BENCH_END $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
