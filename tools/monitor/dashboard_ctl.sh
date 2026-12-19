#!/usr/bin/env bash
# StrixFold 2-Node Web Monitoring Dashboard Controller (node1 systemd --user service)
# Usage: dashboard_ctl.sh [start|stop|restart|status|install|uninstall|logs]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
SERVER_PY="${SCRIPT_DIR}/dashboard_server.py"
UNIT_NAME="strixfold-dashboard.service"
UNIT_DIR="${HOME}/.config/systemd/user"
UNIT_FILE="${UNIT_DIR}/${UNIT_NAME}"
PORT="${STRIXFOLD_DASH_PORT:-8899}"
HOST="${STRIXFOLD_DASH_HOST:-0.0.0.0}"
RELAY_URL="${STRIXFOLD_RELAY_URL:-https://ai.tuever.net:8443/health}"

detect_lan_ip() {
  ip -4 -o addr show | awk '$2 != "lo" && $4 !~ /^10\.42\./ && $4 !~ /^10\.40\./ && $4 !~ /^192\.168\.240\./ {sub(/\/.*/, "", $4); print $4; exit}'
}

write_unit() {
  mkdir -p "$UNIT_DIR"
  cat > "$UNIT_FILE" <<EOF
[Unit]
Description=StrixFold 2-Node Real-Time Monitoring Dashboard
After=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 ${SERVER_PY} --host ${HOST} --port ${PORT} --relay-url ${RELAY_URL}
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
}

show_url() {
  local ip
  ip=$(detect_lan_ip)
  ip="${ip:-127.0.0.1}"
  echo "  웹 대시보드 URL : http://${ip}:${PORT}"
  echo "  로컬 접속 URL   : http://127.0.0.1:${PORT}"
}

cmd_install() {
  write_unit
  systemctl --user enable --now "$UNIT_NAME"
  systemctl --user restart "$UNIT_NAME"
  sleep 2
  if systemctl --user is-active --quiet "$UNIT_NAME" && curl -sS --max-time 2 "http://127.0.0.1:${PORT}/health" | grep -q '"ok":true'; then
    echo "[ OK ] ${UNIT_NAME} 상시 서비스 등록 및 기동 완료!"
    show_url
  else
    echo "[ERR ] ${UNIT_NAME} 기동 실패:"
    journalctl --user -u "$UNIT_NAME" -n 20 --no-pager || true
    return 1
  fi
}

cmd_start() {
  if [ ! -f "$UNIT_FILE" ]; then
    cmd_install
    return $?
  fi
  systemctl --user start "$UNIT_NAME"
  sleep 2
  if systemctl --user is-active --quiet "$UNIT_NAME" && curl -sS --max-time 2 "http://127.0.0.1:${PORT}/health" | grep -q '"ok":true'; then
    echo "[ OK ] 모니터링 대시보드 시작 완료"
    show_url
  else
    echo "[ERR ] 대시보드 시작 실패:"
    journalctl --user -u "$UNIT_NAME" -n 20 --no-pager || true
    return 1
  fi
}

cmd_stop() {
  if systemctl --user is-active --quiet "$UNIT_NAME" 2>/dev/null; then
    systemctl --user stop "$UNIT_NAME"
    echo "[ OK ] 모니터링 대시보드 중지 완료"
  else
    echo "[INFO] 모니터링 대시보드가 이미 중지 상태입니다."
  fi
}

cmd_restart() {
  write_unit
  systemctl --user restart "$UNIT_NAME"
  sleep 1
  cmd_status
}

cmd_uninstall() {
  systemctl --user disable --now "$UNIT_NAME" 2>/dev/null || true
  rm -f "$UNIT_FILE"
  systemctl --user daemon-reload
  echo "[ OK ] ${UNIT_NAME} 등록 해제 완료"
}

cmd_status() {
  echo "============================================================"
  echo "  StrixFold 모니터링 대시보드 상태"
  echo "============================================================"
  if systemctl --user is-active --quiet "$UNIT_NAME" 2>/dev/null; then
    echo "  서비스 상태     : [ OK ] 실행 중 (${UNIT_NAME})"
    show_url
    if curl -sS --max-time 2 "http://127.0.0.1:${PORT}/health" | grep -q '"ok":true'; then
      echo "  HTTP 헬스체크   : [ OK ] 정상 응답"
    else
      echo "  HTTP 헬스체크   : [WARN] 응답 지연/실패"
    fi
  else
    echo "  서비스 상태     : [중지] (시작: ~/llm.sh dashboard start)"
  fi
  echo "============================================================"
}

cmd_logs() {
  journalctl --user -u "$UNIT_NAME" -n 40 --no-pager
}

case "${1:-status}" in
  install)   cmd_install ;;
  start)     cmd_start ;;
  stop)      cmd_stop ;;
  restart)   cmd_restart ;;
  status)    cmd_status ;;
  uninstall) cmd_uninstall ;;
  logs)      cmd_logs ;;
  *)
    echo "사용법: $0 [start|stop|restart|status|install|uninstall|logs]"
    exit 2
    ;;
esac
