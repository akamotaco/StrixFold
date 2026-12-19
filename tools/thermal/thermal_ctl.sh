#!/usr/bin/env bash
# thermal_ctl.sh — Hardware-gated 2-node Beelink GTR9 Pro thermal/TDP/fan controller.
#
# CRITICAL SAFETY RULE:
#   Enabling any active thermal/fan mode (boost-140w / summer-120w / summer-140w) is
#   STRICTLY restricted to verified Beelink GTR9 Pro (AZW / GTR Pro, Strix Halo) hardware.
#   On any other machine, enabling thermal control fails immediately with an ERROR.
#
# Usage:
#   thermal_ctl.sh                                  (interactive menu)
#   thermal_ctl.sh off [--if-installed]             (quiet stock 120W BIOS auto fan)
#   thermal_ctl.sh on | boost-140w                  (quiet idle <-> 140W prefill boost + balanced fan)
#   thermal_ctl.sh summer-120w                      (quiet idle <-> 120W cool + aggressive summer fan)
#   thermal_ctl.sh summer-140w                      (quiet idle <-> 140W boost + aggressive summer fan)
#   thermal_ctl.sh status                           (live 2-node thermal telemetry & daemon status)
#   thermal_ctl.sh brief                            (single-line summary for llm.sh header)
#   thermal_ctl.sh check                            (verify GTR9 Pro hardware on both nodes)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
source "${SCRIPT_DIR}/hw_guard.sh"

NODE0_SSH="${NODE0_SSH:-node0-lan}"
MODE_FILE="/var/lib/strixfold-thermal/mode"
STATUS_FILE="/run/strixfold-thermal/status.json"
INSTALL_SCRIPT="${SCRIPT_DIR}/install_thermal.sh"

c_green='\033[1;32m'
c_yellow='\033[1;33m'
c_red='\033[1;31m'
c_cyan='\033[1;36m'
c_reset='\033[0m'

info() { echo -e "${c_cyan}[INFO]${c_reset} $*"; }
ok()   { echo -e "${c_green}[ OK ]${c_reset} $*"; }
warn() { echo -e "${c_yellow}[WARN]${c_reset} $*"; }
err()  { echo -e "${c_red}[ERR ]${c_reset} $*" >&2; }

normalize_mode() {
  case "${1:-}" in
    off|quiet|120w|default|stock|disable|disabled|0) echo "off" ;;
    on|boost|boost-140w|140w|perf|performance|1)     echo "boost-140w" ;;
    summer|summer-120w|cool|2)                       echo "summer-120w" ;;
    summer-140w|summer-boost|max|3)                  echo "summer-140w" ;;
    *) return 1 ;;
  esac
}

mode_label() {
  case "${1:-off}" in
    off)         echo "OFF (120W 정숙 · BIOS 자동 팬)" ;;
    boost-140w)  echo "ON: boost-140w (유휴 정숙 ↔ 부하 시 140W + 능동 팬)" ;;
    summer-120w) echo "ON: summer-120w (유휴 정숙 ↔ 부하/고온 시 120W + 여름 강력 팬)" ;;
    summer-140w) echo "ON: summer-140w (유휴 정숙 ↔ 부하 시 140W + 여름 강력 팬)" ;;
    *)           echo "${1:-unknown}" ;;
  esac
}

verify_both_gtr9_pro() {
  local quiet="${1:-0}"
  if [ "$quiet" -eq 1 ]; then
    check_gtr9_pro_hw >/dev/null 2>&1 || return 1
    ssh -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" "bash -s" >/dev/null 2>&1 \
      < <(cat "${SCRIPT_DIR}/hw_guard.sh"; echo "check_gtr9_pro_hw") || return 1
    return 0
  fi

  if ! check_gtr9_pro_hw; then
    err "동적 TDP/팬 제어는 Beelink GTR9 Pro (AZW / GTR Pro) 전용입니다!"
    err "node1이 GTR9 Pro가 아니므로 안전상 차단합니다."
    return 1
  fi
  if ! ssh -n -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" "true" 2>/dev/null; then
    err "node0 (${NODE0_SSH}) SSH 연결 실패 — 양쪽 노드 하드웨어 검증 없이는 실행하지 않습니다."
    return 1
  fi
  if ! ssh -o BatchMode=yes -o ConnectTimeout=5 "$NODE0_SSH" "bash -s" \
    < <(cat "${SCRIPT_DIR}/hw_guard.sh"; echo "check_gtr9_pro_hw"); then
    err "동적 TDP/팬 제어는 Beelink GTR9 Pro (AZW / GTR Pro) 전용입니다!"
    err "node0이 GTR9 Pro가 아니므로 안전상 차단합니다."
    return 1
  fi
  return 0
}

check_daemon_ready() {
  local ok1=0 ok0=0
  systemctl is-active --quiet strixfold-thermal.service 2>/dev/null && [ -w "$MODE_FILE" ] && ok1=1
  ssh -n -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" \
    "systemctl is-active --quiet strixfold-thermal.service 2>/dev/null && [ -w '$MODE_FILE' ]" 2>/dev/null && ok0=1
  if [ "$ok1" -eq 1 ] && [ "$ok0" -eq 1 ]; then
    return 0
  fi
  return 1
}

format_node_status() {
  local label=$1 raw_json=$2
  python3 - "$label" "$raw_json" <<'PY'
import json, sys
label, raw = sys.argv[1], sys.argv[2].strip()
if not raw:
    print(f"  {label}: 상태 파일 없음 (데몬 미설치 또는 중지)")
    sys.exit(0)
try:
    d = json.loads(raw)
except Exception:
    print(f"  {label}: 상태 파싱 실패")
    sys.exit(0)
rpm = f"{d.get('fan_rpm', -1)} RPM" if d.get('fan_rpm', -1) >= 0 else "N/A"
fan = f"{d.get('fan_mode','?')}" + (f"(pwm={d.get('fan_pwm')})" if d.get('fan_mode') == 'MANUAL' else "")
thr = " [THERMAL-CAP→120W]" if d.get("thermal_throttled") else ""
print(
    f"  {label} ({d.get('bios','?')}): mode={d.get('mode','?')} state={d.get('state','?')} | "
    f"cap={d.get('tdp_w','?')}W/{d.get('tctl_c','?')}C{thr} | "
    f"now={d.get('power_w','?')}W busy={d.get('gpu_busy','?')}% T={d.get('temp_c','?')}C "
    f"fan={fan} ({rpm}) clk={d.get('sclk','?')}"
)
PY
}

cmd_brief() {
  if ! check_gtr9_pro_hw >/dev/null 2>&1; then
    echo "미지원 HW (GTR9 Pro 전용)"
    return 0
  fi
  if ! systemctl is-active --quiet strixfold-thermal.service 2>/dev/null; then
    echo "OFF / 데몬 미설치 (설치: tools/thermal/install_thermal.sh)"
    return 0
  fi
  local m1 m0 s1 s0 r0
  m1=$(tr -d '[:space:]' < "$MODE_FILE" 2>/dev/null || echo "off")
  s1=$(cat "$STATUS_FILE" 2>/dev/null || true)
  if [ -n "${THERMAL_NODE0_MODE+x}" ] || [ -n "${THERMAL_NODE0_STATUS+x}" ]; then
    m0="${THERMAL_NODE0_MODE:-?}"
    s0="${THERMAL_NODE0_STATUS:-}"
  else
    r0=$(ssh -n -o BatchMode=yes -o ConnectTimeout=2 "$NODE0_SSH" \
      "printf '%s\n' \"\$(tr -d '[:space:]' < '$MODE_FILE' 2>/dev/null || echo '?')\"; cat '$STATUS_FILE' 2>/dev/null || true" 2>/dev/null || true)
    m0=$(printf '%s\n' "$r0" | head -n 1)
    m0="${m0:-?}"
    s0=$(printf '%s\n' "$r0" | tail -n +2)
  fi
  python3 - "$m1" "$m0" "$s1" "$s0" <<'PY'
import json, sys
m1, m0, s1, s0 = sys.argv[1:5]
def parse(s):
    try: return json.loads(s)
    except Exception: return {}
d1, d0 = parse(s1), parse(s0)
if m1 == "off" and m0 in ("off", "?"):
    t1 = f"{d1.get('temp_c','?')}°C/{d1.get('fan_rpm','?')}RPM" if d1 else ""
    t0 = f"{d0.get('temp_c','?')}°C/{d0.get('fan_rpm','?')}RPM" if d0 else ""
    extra = f" [n0:{t0} | n1:{t1}]" if (t1 or t0) else ""
    print(f"OFF (120W 정숙){extra}")
else:
    tag = m1 if m1 == m0 else f"n1:{m1}/n0:{m0}"
    b0 = f"n0:{d0.get('state','?')} {d0.get('power_w','?')}W {d0.get('temp_c','?')}°C {d0.get('fan_rpm','?')}RPM" if d0 else "n0:?"
    b1 = f"n1:{d1.get('state','?')} {d1.get('power_w','?')}W {d1.get('temp_c','?')}°C {d1.get('fan_rpm','?')}RPM" if d1 else "n1:?"
    print(f"ON ({tag}) [{b0} | {b1}]")
PY
}

cmd_status() {
  echo "============================================================"
  echo " StrixFold 전력/팬 동적 제어 상태 (Beelink GTR9 Pro 전용)"
  echo "============================================================"
  verify_both_gtr9_pro || exit 1
  local a1 a0
  a1=$(systemctl is-active strixfold-thermal.service 2>/dev/null || echo "inactive")
  a0=$(ssh -n -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" "systemctl is-active strixfold-thermal.service 2>/dev/null || echo inactive" 2>/dev/null || echo "unreachable")
  echo "  데몬 상태: node1=${a1} | node0=${a0}"
  if [ "$a1" != "active" ] || [ "$a0" != "active" ]; then
    warn "데몬이 아직 설치/활성화되지 않았습니다. 1회 설치:"
    warn "  ${INSTALL_SCRIPT}"
  fi
  local s1 s0
  s1=$(cat "$STATUS_FILE" 2>/dev/null || true)
  s0=$(ssh -n -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" "cat '$STATUS_FILE' 2>/dev/null || true" 2>/dev/null || true)
  format_node_status "node0" "$s0"
  format_node_status "node1" "$s1"
  echo "============================================================"
}

cmd_set() {
  local raw_mode="${1:-}"
  local if_installed=0
  [ "${2:-}" = "--if-installed" ] && if_installed=1

  local mode
  if ! mode=$(normalize_mode "$raw_mode"); then
    err "알 수 없는 열 제어 모드: '${raw_mode}' (사용 가능: off | boost-140w | summer-120w | summer-140w)"
    exit 2
  fi

  if [ "$mode" = "off" ] && [ "$if_installed" -eq 1 ]; then
    # Graceful quiet reset for llm.sh start (default off) & llm.sh stop on any machine
    if verify_both_gtr9_pro 1 && check_daemon_ready; then
      printf '%s\n' "off" > "$MODE_FILE"
      ssh -n -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" "printf '%s\n' 'off' > '$MODE_FILE'"
    fi
    return 0
  fi

  # Strict Beelink GTR9 Pro hardware gate on BOTH nodes (hard error if mismatch)
  verify_both_gtr9_pro || exit 1

  if ! check_daemon_ready; then
    err "strixfold-thermal.service 데몬이 양쪽 노드에 설치/활성화되어 있지 않습니다."
    err "먼저 1회 설치를 실행하세요:"
    err "  ${INSTALL_SCRIPT}"
    exit 1
  fi

  printf '%s\n' "$mode" > "$MODE_FILE"
  ssh -n -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" "printf '%s\n' '$mode' > '$MODE_FILE'"
  sleep 0.7
  ok "양쪽 노드 전력/팬 모드 적용: $(mode_label "$mode")"
  local s1 s0
  s1=$(cat "$STATUS_FILE" 2>/dev/null || true)
  s0=$(ssh -n -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" "cat '$STATUS_FILE' 2>/dev/null || true" 2>/dev/null || true)
  format_node_status "node0" "$s0"
  format_node_status "node1" "$s1"
}

interactive_menu() {
  verify_both_gtr9_pro || exit 1
  echo ""
  echo "============================================================"
  echo "  Beelink GTR9 Pro 동적 전력/팬 제어 (양쪽 노드 동기)"
  echo "  현재: $(cmd_brief)"
  echo "============================================================"
  echo "  1) OFF          — 기본 정숙 (120W + BIOS 자동 팬)"
  echo "  2) boost-140w   — 유휴 정숙 ↔ 부하 시 140W 부스트 + 균형 능동 팬"
  echo "  3) summer-120w  — 유휴 정숙 ↔ 부하/고온 시 120W + 여름 강력 팬"
  echo "  4) summer-140w  — 유휴 정숙 ↔ 부하 시 140W 부스트 + 여름 강력 팬"
  echo "  5) 상세 상태 확인 (status)"
  echo "  0) 돌아가기"
  echo "============================================================"
  read -r -p "모드 선택 [0-5]: " ch || return 0
  case "${ch:-}" in
    1) cmd_set off ;;
    2) cmd_set boost-140w ;;
    3) cmd_set summer-120w ;;
    4) cmd_set summer-140w ;;
    5) cmd_status ;;
    0|"") return 0 ;;
    *) warn "0~5 중에서 선택해 주세요." ;;
  esac
}

cmd_preflight() {
  verify_both_gtr9_pro || exit 1
  if ! check_daemon_ready; then
    err "strixfold-thermal.service 데몬이 양쪽 노드에 설치/활성화되어 있지 않습니다."
    err "먼저 1회 설치를 실행하세요:"
    err "  ${INSTALL_SCRIPT}"
    exit 1
  fi
  return 0
}

case "${1:-menu}" in
  menu|"")   interactive_menu ;;
  check)     verify_both_gtr9_pro && ok "양쪽 노드 모두 Beelink GTR9 Pro (AZW / GTR Pro) 확인됨" ;;
  preflight) cmd_preflight ;;
  status)    cmd_status ;;
  brief)     cmd_brief ;;
  set)       shift; cmd_set "${1:-}" "${2:-}" ;;
  off|quiet|120w|on|boost|boost-140w|140w|summer|summer-120w|summer-140w|summer-boost)
             cmd_set "$1" "${2:-}" ;;
  *)
    echo "사용법: $0 [off | boost-140w | summer-120w | summer-140w | status | brief | check | preflight]"
    exit 2
    ;;
esac
