#!/usr/bin/env bash
# probe_readonly.sh — Zero-write hardware/SMU/IT8613E compatibility check for Beelink GTR9 Pro.
# Safe to run on any BIOS revision: performs NO TDP writes and NO PWM writes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
source "${SCRIPT_DIR}/hw_guard.sh"

RYZENADJ="${RYZENADJ:-/home/ubuntu/ai/thermal/RyzenAdj/build/ryzenadj}"
IT87_KO="${IT87_KO:-/home/ubuntu/ai/thermal/it87/it87.ko}"

echo "============================================================"
echo " [1] Hardware Identity Guard (Read-Only)"
echo "============================================================"
check_gtr9_pro_hw
echo "  bios_date=$(cat /sys/class/dmi/id/bios_date 2>/dev/null || echo UNKNOWN) smc_fw=$(cat /sys/class/drm/card0/device/fw_version/smc_fw_version 2>/dev/null || echo UNKNOWN)"

echo ""
echo "============================================================"
echo " [2] RyzenAdj Read-Only Info (-i, NO writes)"
echo "============================================================"
"$RYZENADJ" -i

echo ""
echo "============================================================"
echo " [3] IT8613E Super I/O Read-Only Probe (NO PWM writes)"
echo "============================================================"
modprobe hwmon-vid 2>/dev/null || true
lsmod | grep -qw it87 || insmod "$IT87_KO"
dmesg | grep -i it87 | tail -n 5 || true
for d in /sys/class/hwmon/hwmon*; do
  if [ "$(cat "$d/name" 2>/dev/null || true)" = "it8613" ]; then
    echo "--- $d (name=it8613) ---"
    for f in "$d"/fan*_input "$d"/temp*_input "$d"/pwm2* "$d"/pwm3*; do
      [ -r "$f" ] && printf "  %-28s = %s\n" "$(basename "$f")" "$(cat "$f" 2>/dev/null)"
    done
  fi
done
