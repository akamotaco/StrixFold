#!/usr/bin/env bash
# cluster_power.sh — StrixFold 2노드(node0 + node1) 동시 안전 종료 / 재부팅 스크립트
#
# 동작 순서:
#   1) 확인 프롬프트 + 양쪽 노드 sudo 권한 사전 검증 (한쪽만 꺼지는 반쪽 종료 방지)
#   2) 실행 중인 LLM 서버가 있으면 llm.sh stop으로 안전 종료 (sf-disk 캐시 플러시 & GPU 락 해제)
#   3) 양쪽 노드 디스크 sync
#   4) node0에 2초 후 종료/재부팅 예약(SSH 정상 반환) → 즉시 node1 종료/재부팅 (양 노드 거의 동시 종료)
#
# 사용법:
#   ~/cluster_power.sh                 (대화형: 동시 종료 / 동시 재부팅 선택)
#   ~/cluster_power.sh off [-y]        (양쪽 노드 동시 안전 종료)
#   ~/cluster_power.sh reboot [-y]     (양쪽 노드 동시 안전 재부팅)
#   ~/cluster_power.sh off --dry-run   (실제 종료 없이 흐름·연결만 점검)
set -euo pipefail

NODE0_SSH="node0-lan"
SCRIPT_REAL_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
LLM_SCRIPT="${SCRIPT_REAL_DIR}/llm.sh"

c_green='\033[1;32m'
c_yellow='\033[1;33m'
c_red='\033[1;31m'
c_cyan='\033[1;36m'
c_reset='\033[0m'

info() { echo -e "${c_cyan}[INFO]${c_reset} $*"; }
ok()   { echo -e "${c_green}[ OK ]${c_reset} $*"; }
warn() { echo -e "${c_yellow}[WARN]${c_reset} $*"; }
err()  { echo -e "${c_red}[ERR ]${c_reset} $*" >&2; }

PW1=""
PW0=""
cleanup_secrets() {
  PW1=""
  PW0=""
  unset PW1 PW0 2>/dev/null || true
}
trap cleanup_secrets EXIT

ACTION=""
ASSUME_YES=0
DRY_RUN=0

for arg in "$@"; do
  case "$arg" in
    off|poweroff|shutdown|halt) ACTION="poweroff" ;;
    reboot|restart)             ACTION="reboot" ;;
    -y|--yes)                   ASSUME_YES=1 ;;
    --dry-run|-n)               DRY_RUN=1 ;;
    -h|--help|help)
      awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
      exit 0
      ;;
    *)
      err "알 수 없는 옵션: $arg (사용법: $0 [off|reboot] [-y] [--dry-run])"
      exit 2
      ;;
  esac
done

if [ -z "$ACTION" ]; then
  echo "============================================================"
  echo "  StrixFold 2노드(node0 + node1) 전원 제어"
  echo "============================================================"
  echo "  1) 양쪽 노드 동시 안전 종료 (Power Off)  [기본]"
  echo "  2) 양쪽 노드 동시 안전 재부팅 (Reboot)"
  echo "  0) 취소"
  echo "============================================================"
  read -r -p "번호를 선택하세요 [0-2, 기본 1]: " ch || exit 0
  ch="${ch:-1}"
  case "$ch" in
    1) ACTION="poweroff" ;;
    2) ACTION="reboot" ;;
    0|q|c) info "취소했습니다."; exit 0 ;;
    *) err "0~2 중에서 선택해 주세요."; exit 1 ;;
  esac
fi

LABEL="종료(Power Off)"
[ "$ACTION" = "reboot" ] && LABEL="재부팅(Reboot)"

NODE0_IP=$(ssh -G "$NODE0_SSH" 2>/dev/null | awk '/^hostname / {print $2; exit}')
echo ""
warn "대상 장비: node0 (${NODE0_SSH} = ${NODE0_IP:-?}) + node1 ($(hostname))"
warn "실행 작업: LLM 안전 종료 후 양쪽 노드 동시 ${LABEL}"
[ "$DRY_RUN" -eq 1 ] && info "[DRY-RUN 모드] 실제로 서버를 끄거나 전원을 내리지 않습니다."

if [ "$ASSUME_YES" -ne 1 ]; then
  read -r -p "정말 양쪽 노드를 모두 ${LABEL} 하시겠습니까? [y/N]: " yn || exit 0
  case "${yn:-}" in
    y|Y|yes|YES) ;;
    *) info "취소했습니다."; exit 0 ;;
  esac
fi

# 1) node0 SSH 도달성 확인
NODE0_OK=0
if ssh -o BatchMode=yes -o ConnectTimeout=4 "$NODE0_SSH" "true" 2>/dev/null; then
  NODE0_OK=1
  ok "node0 (${NODE0_SSH}) SSH 연결 정상"
else
  warn "node0 (${NODE0_SSH})에 SSH 연결할 수 없습니다 (이미 꺼져 있거나 네트워크/IP 문제)."
  if [ "$DRY_RUN" -eq 1 ]; then
    info "[DRY-RUN] node0 미도달로 종료"
    exit 0
  fi
  read -r -p "node1만 단독으로 ${LABEL} 진행할까요? [y/N]: " yn1 || exit 0
  case "${yn1:-}" in
    y|Y|yes|YES) ;;
    *) info "취소했습니다."; exit 0 ;;
  esac
fi

# 2) 양쪽 노드 sudo 사전 검증 (실제 종료 전 100% 확인)
NEED_PW1=1
NEED_PW0=0
if sudo -n true 2>/dev/null; then
  NEED_PW1=0
  ok "node1 sudo NOPASSWD 확인"
fi
if [ "$NODE0_OK" -eq 1 ]; then
  if ssh -o BatchMode=yes -o ConnectTimeout=4 "$NODE0_SSH" "sudo -n true" 2>/dev/null; then
    NEED_PW0=0
    ok "node0 sudo NOPASSWD 확인"
  else
    NEED_PW0=1
  fi
fi

if [ "$DRY_RUN" -eq 0 ]; then
  if [ "$NEED_PW1" -eq 1 ] || [ "$NEED_PW0" -eq 1 ]; then
    read -r -s -p "[sudo] 비밀번호 입력 (node0·node1 공용): " PW1
    echo ""
    if [ "$NEED_PW1" -eq 1 ]; then
      if ! printf '%s\n' "$PW1" | sudo -S -v 2>/dev/null; then
        err "node1 sudo 인증 실패 — 작업을 중단합니다."
        exit 1
      fi
      ok "node1 sudo 인증 완료"
    fi
    if [ "$NEED_PW0" -eq 1 ]; then
      if printf '%s\n' "$PW1" | ssh -o BatchMode=yes -o ConnectTimeout=5 "$NODE0_SSH" "sudo -S -v" 2>/dev/null; then
        PW0="$PW1"
        ok "node0 sudo 인증 완료 (동일 비밀번호)"
      else
        warn "node0 비밀번호가 node1과 다릅니다. node0 비밀번호를 별도로 입력해 주세요."
        read -r -s -p "[sudo] node0 비밀번호 입력: " PW0
        echo ""
        if ! printf '%s\n' "$PW0" | ssh -o BatchMode=yes -o ConnectTimeout=5 "$NODE0_SSH" "sudo -S -v" 2>/dev/null; then
          err "node0 sudo 인증 실패 — 양쪽 노드 모두 유지하고 작업을 중단합니다."
          exit 1
        fi
        ok "node0 sudo 인증 완료"
      fi
    fi
  fi
fi

# 3) 실행 중인 LLM 서버 안전 종료 (sf-disk 캐시 플러시 & GPU 락 해제)
LLM_RUNNING=0
if pgrep -f 'tf-dsv41-lanes' >/dev/null 2>&1; then
  LLM_RUNNING=1
elif [ "$NODE0_OK" -eq 1 ] && ssh -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" "pgrep -f 'tensorfold-native serve' >/dev/null 2>&1" 2>/dev/null; then
  LLM_RUNNING=1
fi

if [ "$LLM_RUNNING" -eq 1 ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    info "[DRY-RUN] 실행 중인 LLM 클러스터 감지 → '${LLM_SCRIPT} stop' 호출 예정"
  else
    info "실행 중인 LLM 클러스터 안전 종료 중 (캐시 플러시 & GPU 락 해제)..."
    if [ -x "$LLM_SCRIPT" ]; then
      "$LLM_SCRIPT" stop || warn "llm.sh stop이 비정상 코드를 반환했으나 전원 종료를 계속 진행합니다."
    else
      warn "${LLM_SCRIPT} 없음 — systemd 종료 절차로 넘어갑니다."
    fi
  fi
else
  info "실행 중인 LLM 서버 없음 (바로 전원 제어 진행)"
fi

if [ "$DRY_RUN" -eq 1 ]; then
  ok "[DRY-RUN] 완료! 실제 실행 시: sync → node0 2초 후 ${ACTION} 예약 → node1 즉시 ${ACTION}"
  exit 0
fi

# 4) 양쪽 노드 동시 종료 / 재부팅 실행
if [ "$NODE0_OK" -eq 1 ]; then
  info "node0 디스크 sync 및 ${LABEL} 예약 중 (2초 후 실행)..."
  remote_cmd="sync; systemd-run --on-active=2s --unit=strixfold-cluster-${ACTION} /usr/bin/systemctl ${ACTION} >/dev/null 2>&1 || (nohup bash -c 'sleep 2; /usr/bin/systemctl ${ACTION}' >/dev/null 2>&1 &)"
  if [ "$NEED_PW0" -eq 1 ]; then
    printf '%s\n' "$PW0" | ssh -o BatchMode=yes -o ConnectTimeout=8 "$NODE0_SSH" "sudo -S bash -c $(printf '%q' "$remote_cmd")" 2>/dev/null
  else
    ssh -o BatchMode=yes -o ConnectTimeout=8 "$NODE0_SSH" "sudo -n bash -c $(printf '%q' "$remote_cmd")"
  fi
  ok "node0 ${LABEL} 예약 완료 (2초 후)"
fi

info "node1 디스크 sync 및 ${LABEL} 실행 중..."
sync
if [ "$NEED_PW1" -eq 1 ]; then
  printf '%s\n' "$PW1" | sudo -S /usr/bin/systemctl "$ACTION" 2>/dev/null
else
  sudo -n /usr/bin/systemctl "$ACTION"
fi
