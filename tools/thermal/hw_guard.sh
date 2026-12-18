#!/usr/bin/env bash
# hw_guard.sh — Strict hardware identity gate for Beelink GTR9 Pro (Strix Halo) thermal/TDP scripts.
#
# CRITICAL SAFETY RULE:
#   SMU mailbox writes (RyzenAdj) and Super I/O fan PWM writes (IT8613E pwm2/pwm3) are
#   board-specific. Running them on a different Strix Halo system (e.g., Bosgame M5,
#   Framework Desktop, GMKtec EVO-X2, Sixunited AXB35) can fail silently, corrupt EC state,
#   or stall cooling fans. This guard MUST pass before any write operation.

check_gtr9_pro_hw() {
  local vendor board bios fam model pci0
  vendor=$(tr -d '\r\n' < /sys/class/dmi/id/board_vendor 2>/dev/null || echo "UNKNOWN")
  board=$(tr -d '\r\n' < /sys/class/dmi/id/board_name 2>/dev/null || echo "UNKNOWN")
  bios=$(tr -d '\r\n' < /sys/class/dmi/id/bios_version 2>/dev/null || echo "UNKNOWN")
  fam=$(awk -F: '/^cpu family/{gsub(/ /,"",$2); print $2; exit}' /proc/cpuinfo 2>/dev/null || echo "0")
  model=$(awk -F: '/^model\t|^model :/{gsub(/ /,"",$2); print $2; exit}' /proc/cpuinfo 2>/dev/null || echo "0")
  pci0=$(lspci -nn -s 00:00.0 2>/dev/null | grep -oE '\[1022:1507\]' || true)

  echo "[HW-GUARD] host=$(hostname) vendor='${vendor}' board='${board}' bios='${bios}' cpu=Fam${fam}/Mod${model} root='${pci0:-MISSING}'"

  if [ "$vendor" != "AZW" ] || [ "$board" != "GTR Pro" ]; then
    echo "[HW-GUARD] REFUSED: Expected Beelink GTR9 Pro (AZW / GTR Pro), got '${vendor} / ${board}'." >&2
    echo "[HW-GUARD] Other Strix Halo boards use different EC/SuperIO chips; refusing unsafe writes." >&2
    return 1
  fi
  if [ "$fam" != "26" ] || [ "$model" != "112" ] || [ -z "$pci0" ]; then
    echo "[HW-GUARD] REFUSED: Expected AMD Strix Halo (Fam26/Mod112, PCI 1022:1507)." >&2
    return 1
  fi
  return 0
}

find_it8613_hwmon() {
  local d name freq
  for d in /sys/class/hwmon/hwmon*; do
    name=$(cat "$d/name" 2>/dev/null || true)
    [ "$name" = "it8613" ] || continue
    [ -r "$d/fan2_input" ] && [ -w "$d/pwm2" ] && [ -w "$d/pwm3" ] && [ -w "$d/pwm2_enable" ] && [ -w "$d/pwm3_enable" ] || continue
    freq=$(cat "$d/pwm2_freq" 2>/dev/null || echo "0")
    if [ "$freq" != "23437" ]; then
      echo "[HW-GUARD] WARN: it8613 at $d has unexpected pwm2_freq=${freq} (expected 23437)" >&2
    fi
    echo "$d"
    return 0
  done
  return 1
}

# IT8613E quirk on GTR9 Pro:
# Switching directly from pwm_enable=1 (manual) -> pwm_enable=2 (SmartGuardian auto)
# while temp1 is inside the [30C, 35C] hysteresis band leaves the previous manual duty
# latched in the PWM register. Always reset duty to BIOS auto_start (70) BEFORE enable=2.
restore_it8613_auto() {
  local hw=$1
  [ -n "$hw" ] && [ -d "$hw" ] || return 0
  local start_pwm
  start_pwm=$(cat "$hw/pwm2_auto_start" 2>/dev/null || echo 70)
  [ "$start_pwm" -ge 50 ] && [ "$start_pwm" -le 120 ] 2>/dev/null || start_pwm=70
  echo 1 > "$hw/pwm2_enable" 2>/dev/null || true
  echo 1 > "$hw/pwm3_enable" 2>/dev/null || true
  echo "$start_pwm" > "$hw/pwm2" 2>/dev/null || true
  echo "$start_pwm" > "$hw/pwm3" 2>/dev/null || true
  echo 2 > "$hw/pwm2_enable" 2>/dev/null || true
  echo 2 > "$hw/pwm3_enable" 2>/dev/null || true
}
