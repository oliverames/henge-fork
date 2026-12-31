#!/bin/zsh
set -euo pipefail
# Harden and settle a guest macOS install before capturing a golden snapshot,
# or toggle Safari JSC JIT on/off for Boost vs Tap-and-go runs.
#
# Environment variables:
#   GUEST_HOST   Guest IP or hostname (default: 127.0.0.1)
#   GUEST_USER   Guest login user (default: $USER)
#   SSH_PORT     SSH port (default: 22)
#   SSH_KEY      Optional path to SSH private key
#   JIT_OFF      0 (Safari JSC JIT on) or 1 (Lockdown/JIT off); omit to skip Safari toggle
#   HARDEN       1 (default) to disable SoftwareUpdate, Spotlight, Siri, and noisy daemons

GUEST_HOST="${GUEST_HOST:-127.0.0.1}"
GUEST_USER="${GUEST_USER:-$USER}"
SSH_PORT="${SSH_PORT:-22}"
SSH_KEY="${SSH_KEY:-}"
HARDEN="${HARDEN:-1}"
JIT_OFF="${JIT_OFF:-}"

SSH_OPTS=(-4 -p "$SSH_PORT" -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10 -o ServerAliveInterval=10)
[[ -n "$SSH_KEY" ]] && SSH_OPTS+=(-i "$SSH_KEY")

if [[ "$HARDEN" == "1" ]]; then
  echo "=== Hardening guest ($GUEST_HOST:$SSH_PORT): SoftwareUpdate, Spotlight, Siri, background daemons ==="
  ssh "${SSH_OPTS[@]}" "root@${GUEST_HOST}" '
    # Disable SoftwareUpdate automatic downloads/Splat/Cryptex staging (prevents auxiliary.bin recovery flags)
    defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticCheckEnabled -bool false
    defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticDownload -bool false
    defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticallyInstallMacOSUpdates -bool false
    defaults write /Library/Preferences/com.apple.SoftwareUpdate ConfigDataInstall -bool false
    defaults write /Library/Preferences/com.apple.SoftwareUpdate CriticalUpdateInstall -bool false
    defaults write /Library/Preferences/com.apple.SoftwareUpdate AutomaticallyInstallSystemAndSecurityUpdates -bool false

    # Disable Spotlight indexing
    mdutil -a -i off >/dev/null 2>&1 || true

    # Disable noisy indexing, Siri, telemetry, and media analysis daemons
    for svc in \
      com.apple.spotlightknowledged \
      com.apple.spotlightknowledged.updater \
      com.apple.corespotlightd \
      com.apple.metadata.mds \
      com.apple.metadata.mds.index \
      com.apple.metadata.mds.scan \
      com.apple.assistantd \
      com.apple.siriactionsd \
      com.apple.siriknowledged \
      com.apple.Siri.agent \
      com.apple.siriinferenced \
      com.apple.suggestd \
      com.apple.parsecd \
      com.apple.mediaanalysisd \
      com.apple.photoanalysisd \
      com.apple.duetexpertd \
      com.apple.triald \
      com.apple.triald.system \
      com.apple.softwareupdated \
      com.apple.mobileassetd \
      com.apple.biomed \
      com.apple.biomesyncd \
      com.apple.intelligenceplatformd \
      com.apple.generativeexperiencesd; do
      launchctl disable "system/$svc" 2>/dev/null || true
      launchctl disable "gui/501/$svc" 2>/dev/null || true
      launchctl bootout "system/$svc" 2>/dev/null || true
      launchctl bootout "gui/501/$svc" 2>/dev/null || true
    done

    pkill -9 -f "spotlightknowledged|corespotlightd|assistantd|siriactionsd|siriknowledged|suggestd|mediaanalysisd|photoanalysisd|duetexpertd|triald|STExtractionService|Siri" 2>/dev/null || true
    sntp -sS time.apple.com 2>/dev/null || true
    echo "GUEST_HARDEN_OK"
  '

  ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" '
    defaults -currentHost write com.apple.screensaver idleTime 0 2>/dev/null || true
    echo "GUEST_USER_PREFS_OK"
  '
fi

if [[ -n "$JIT_OFF" ]]; then
  echo "=== Setting Safari JSC JIT mode (JIT_OFF=$JIT_OFF) ==="
  if [[ "$JIT_OFF" == "1" ]]; then
    ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" '
      defaults write -g LDMGlobalEnabled -bool true
      killall -9 Safari com.apple.WebKit.WebContent com.apple.WebKit.Networking 2>/dev/null || true
      echo "LDMGlobalEnabled=$(defaults read -g LDMGlobalEnabled)"
    '
  else
    ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" '
      defaults write -g LDMGlobalEnabled -bool false
      killall -9 Safari com.apple.WebKit.WebContent com.apple.WebKit.Networking 2>/dev/null || true
      echo "LDMGlobalEnabled=$(defaults read -g LDMGlobalEnabled)"
    '
  fi
fi

echo "=== Guest OS & shared-cache slide info ==="
ssh "${SSH_OPTS[@]}" "${GUEST_USER}@${GUEST_HOST}" '
  sysctl kern.osversion kern.osrelease hw.ncpu hw.memsize
  python3 -c "
import ctypes
libc = ctypes.CDLL(\"/usr/lib/system/libsystem_platform.dylib\")
sym = ctypes.cast(libc._platform_memmove, ctypes.c_void_p).value
print(f\"PLATFORM_MEMMOVE_VA={hex(sym)}\")
"
'
