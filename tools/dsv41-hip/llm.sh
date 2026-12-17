#!/usr/bin/env bash
# llm.sh — 초보자용 StrixFold 2노드 DeepSeek-V4.1-Flash-1214 클러스터 원클릭 제어 스크립트
#
# 사용법:
#   ~/ai/scripts/llm.sh                      (대화형 메뉴 실행)
#   ~/ai/scripts/llm.sh start [unbound|stock|unbound-16k]
#   ~/ai/scripts/llm.sh stop                 (안전 종료)
#   ~/ai/scripts/llm.sh status               (USB4 · 메모리 · GPU · HTTPS 상태 확인)
#   ~/ai/scripts/llm.sh test                 (HTTPS + API Key + 실시간 스트리밍 응답 테스트)
#   ~/ai/scripts/llm.sh info                 (접속 URL, API Key, CA 인증서, pi models.json 안내)
set -euo pipefail

NODE0_SSH="node0-lan"
NODE0_LAN_IP="192.168.1.157"
HTTP_PORT="8080"
HTTPS_PORT="8443"
HTTP_BASE="http://${NODE0_LAN_IP}:${HTTP_PORT}"
HTTPS_BASE="https://${NODE0_LAN_IP}:${HTTPS_PORT}"
CONF_DIR="${HOME}/tfp/run/conf"
FIRST_LIGHT="${HOME}/tfp/deploy/current/tools/dsv41-hip/first_light.sh"
STATE_DIR="${HOME}/.config/strixfold"
KEY_FILE="${STATE_DIR}/api_key"
ACTIVE_FILE="${STATE_DIR}/active_conf"
CA_CERT="/home/ubuntu/ai/serving/ca.crt"
PI_MODELS="/home/ubuntu/ai/serving/pi-agent/models.json"

CONF_UNBOUND="${CONF_DIR}/fitq1214-dspark-524k-1mcache-vision-unbound.conf"
CONF_STOCK="${CONF_DIR}/fitq1214-dspark-524k-1mcache-vision.conf"
CONF_UNBOUND_16K="${CONF_DIR}/fitq1214-dspark-unbound.conf"

mkdir -p "$STATE_DIR"

c_green='\033[1;32m'
c_yellow='\033[1;33m'
c_red='\033[1;31m'
c_cyan='\033[1;36m'
c_reset='\033[0m'

info()  { echo -e "${c_cyan}[INFO]${c_reset} $*"; }
ok()    { echo -e "${c_green}[ OK ]${c_reset} $*"; }
warn()  { echo -e "${c_yellow}[WARN]${c_reset} $*"; }
err()   { echo -e "${c_red}[ERR ]${c_reset} $*" >&2; }

wait_node0() {
  local tries=0
  while ! ssh -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" "true" 2>/dev/null; do
    tries=$((tries + 1))
    if [ "$tries" -ge 10 ]; then
      err "node0 ($NODE0_LAN_IP) SSH 연결 실패. node0 전원이 켜져 있는지 확인하세요."
      return 1
    fi
    warn "node0 부팅/네트워크 대기 중... (${tries}/10)"
    sleep 3
  done
  return 0
}

check_mem_host() {
  local label=$1 cmd=$2
  local line avail cma noncma
  line=$(eval "$cmd")
  read -r avail cma <<< "$line"
  noncma=$((avail - cma))
  if [ "$noncma" -lt 0 ]; then noncma=0; fi
  local avail_g cma_g noncma_g
  avail_g=$(awk "BEGIN{printf \"%.2f\", $avail/1048576}")
  cma_g=$(awk "BEGIN{printf \"%.2f\", $cma/1048576}")
  noncma_g=$(awk "BEGIN{printf \"%.2f\", $noncma/1048576}")
  echo "  ${label}: 실가용 ${noncma_g} GiB (MemAvailable ${avail_g} GiB, CmaFree ${cma_g} GiB)"
  if [ "$cma" -gt 524288 ]; then
    warn "${label}에서 CmaFree=${cma_g} GiB 감지! (kho=off 미적용 가능성)"
  fi
  echo "$noncma"
}

check_running() {
  local p1 p0
  p1=$(pgrep -x 'tf-dsv41-lanes' 2>/dev/null || true)
  p0=$(ssh -o ConnectTimeout=3 "$NODE0_SSH" "pgrep -x 'tensorfold-nati' 2>/dev/null || true" 2>/dev/null || true)
  if [ -n "$p1" ] || [ -n "$p0" ]; then
    return 0
  fi
  return 1
}

ensure_https_proxy() {
  ssh "$NODE0_SSH" "systemctl --user is-active --quiet strixfold-https-proxy.service || systemctl --user start strixfold-https-proxy.service"
}

cmd_status() {
  echo "============================================================"
  echo " StrixFold 2노드 클러스터 상태"
  echo "============================================================"
  if ! wait_node0; then exit 1; fi

  echo "[1] 실행 중인 LLM 서버:"
  if check_running; then
    local mode_label="알 수 없음"
    if [ -f "$ACTIVE_FILE" ]; then
      mode_label=$(basename "$(cat "$ACTIVE_FILE")")
    fi
    ok "실행 중 (설정: ${mode_label})"
  else
    echo "  중지됨 (유휴 상태)"
  fi

  echo "[2] API Key 프록시 (node0 HTTP:${HTTP_PORT} / HTTPS:${HTTPS_PORT}):"
  if ssh "$NODE0_SSH" "systemctl --user is-active --quiet strixfold-https-proxy.service"; then
    local hc
    hc=$(curl -sS --max-time 3 -o /dev/null -w "%{http_code}" "${HTTP_BASE}/health" 2>/dev/null || echo "000")
    if [ "$hc" = "200" ]; then
      ok "프록시 활성 (${HTTP_BASE}/v1 및 ${HTTPS_BASE}/v1 — 백엔드 정상 응답)"
    else
      ok "프록시 활성 (${HTTP_BASE}/v1 및 ${HTTPS_BASE}/v1 — LLM 백엔드 대기 중, HTTP ${hc})"
    fi
  else
    warn "프록시 중지됨 (start 시 자동 기동됨)"
  fi

  echo "[3] USB4 고속 직결 링크 (thunderbolt0 / thunderbolt1):"
  local p0_ok="FAIL" p1_ok="FAIL"
  ping -c1 -W1 10.40.0.1 >/dev/null 2>&1 && p0_ok="OK (10.40.0.1)"
  ping -c1 -W1 10.40.1.1 >/dev/null 2>&1 && p1_ok="OK (10.40.1.1)"
  echo "  thunderbolt0: ${p0_ok} | thunderbolt1: ${p1_ok}"
  echo -n "  node1 H2H: "; [ -f /run/gtr9-usb4-h2h.applied ] && echo "적용됨" || echo "미적용 (재부팅 직후라면 확인 필요)"
  echo -n "  node0 H2H: "; ssh "$NODE0_SSH" "[ -f /run/gtr9-usb4-h2h.applied ] && echo 적용됨 || echo 미적용"

  echo "[4] 노드별 메모리 · GPU GTT:"
  awk '/^MemAvailable:/ {a=$2} /^CmaFree:/ {c=$2} END {printf "  node1: 실가용 %6.2f GiB (CmaFree %.2f GiB)\n", (a-c)/1048576, c/1048576}' /proc/meminfo
  cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | awk '{printf "  node1 GTT: %6.2f GiB\n", $1/1073741824}'
  ssh "$NODE0_SSH" "awk '/^MemAvailable:/ {a=\$2} /^CmaFree:/ {c=\$2} END {printf \"  node0: 실가용 %6.2f GiB (CmaFree %.2f GiB)\\n\", (a-c)/1048576, c/1048576}' /proc/meminfo; cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | awk '{printf \"  node0 GTT: %6.2f GiB\\n\", \$1/1073741824}'"
  echo "============================================================"
}

cmd_info() {
  local api_key="(키 파일 없음: ${KEY_FILE})"
  [ -f "$KEY_FILE" ] && api_key=$(cat "$KEY_FILE")
  echo "============================================================"
  echo " StrixFold API & pi agent 접속 정보"
  echo "============================================================"
  echo "  LAN HTTP Base URL (권장, 인증서 불필요)"
  echo "    - OpenAI 호환      : ${HTTP_BASE}/v1"
  echo "    - Anthropic 호환   : ${HTTP_BASE}"
  echo "  HTTPS Base URL (선택, ca.crt 필요)"
  echo "    - OpenAI 호환      : ${HTTPS_BASE}/v1"
  echo "    - Root CA 인증서   : ${CA_CERT}"
  echo "  API Key              : ${api_key}"
  echo "  pi agent models.json : ${PI_MODELS}"
  echo "  (로컬 설치 경로)     : ${HOME}/.pi/agent/models.json"
  echo ""
  echo "  [모델 ID 안내]"
  echo "   - 비검열 모드 (Unbound v2) : dsv41-fitq-unbound"
  echo "   - 원본 모드   (Stock)      : dsv41-fitq"
  echo ""
  echo "  [pi agent 실행 (집 LAN — 인증서 설정 불필요)]"
  echo "   1) models.json → ~/.pi/agent/models.json 배치"
  echo "   2) 바로 'pi' 실행 후 /model 에서 선택"
  echo "============================================================"
}

cmd_start() {
  local mode="${1:-unbound}"
  local conf=""
  local model_id=""
  local desc=""

  case "$mode" in
    unbound|u|1)
      conf="$CONF_UNBOUND"
      model_id="dsv41-fitq-unbound"
      desc="비검열 모드 (Unbound v2, 524K/1M + Vision 4장 + sf-disk 64 GiB)"
      ;;
    stock|s|orig|2)
      conf="$CONF_STOCK"
      model_id="dsv41-fitq"
      desc="원본 모드 (Stock, 524K/1M + Vision 4장 + sf-disk 64 GiB)"
      ;;
    unbound-16k|16k|fast|3)
      conf="$CONF_UNBOUND_16K"
      model_id="dsv41-fitq-unbound"
      desc="빠른 테스트 모드 (Unbound v2, 16K 텍스트 전용)"
      ;;
    *)
      err "알 수 없는 모드: $mode (사용 가능: unbound | stock | unbound-16k)"
      exit 2
      ;;
  esac

  [ -f "$conf" ] || { err "설정 파일이 없습니다: $conf"; exit 1; }
  [ -x "$FIRST_LIGHT" ] || { err "first_light.sh가 없습니다: $FIRST_LIGHT"; exit 1; }

  info "시작 모드: ${desc}"
  wait_node0

  if check_running; then
    warn "이미 클러스터가 실행 중입니다!"
    cmd_status
    echo "모드를 바꾸려면 먼저 '~/ai/scripts/llm.sh stop' 을 실행하세요."
    exit 1
  fi

  # 1. USB4 링크 확인
  info "USB4 직결 링크 확인 중..."
  if ! ping -c1 -W2 10.40.0.1 >/dev/null 2>&1; then
    err "thunderbolt0 (10.40.0.1) 응답 없음! USB4 케이블 연결 및 'sudo gtr9-usb4-h2h apply'를 확인하세요."
    exit 1
  fi
  if ! ping -c1 -W2 10.40.1.1 >/dev/null 2>&1; then
    warn "thunderbolt1 (10.40.1.1) 미응답 — 단일 링크 상태일 수 있습니다 (케이블 확인 권장)."
  else
    ok "USB4 듀얼 링크(10.40.0.1 / 10.40.1.1) 정상"
  fi

  # 2. H2H 상태 확인 (미적용 시 경고)
  if [ ! -f /run/gtr9-usb4-h2h.applied ] || ! ssh "$NODE0_SSH" "[ -f /run/gtr9-usb4-h2h.applied ]"; then
    warn "일부 노드에 USB4 H2H가 아직 적용되지 않았습니다."
    warn "최대 대역폭을 위해 필요 시 양 노드에서 'sudo gtr9-usb4-h2h apply'를 실행하세요. (기동은 계속 진행)"
  fi

  # 3. OOM 방지: 양 노드 실가용 RAM 체크
  info "양 노드 실가용 메모리 확인 중 (OOM 방지)..."
  local m1 m0
  m1=$(awk '/^MemAvailable:/ {a=$2} /^CmaFree:/ {c=$2} END {print int((a-c)/1048576)}' /proc/meminfo)
  m0=$(ssh "$NODE0_SSH" "awk '/^MemAvailable:/ {a=\$2} /^CmaFree:/ {c=\$2} END {print int((a-c)/1048576)}' /proc/meminfo")
  echo "  node0 실가용: ${m0} GiB | node1 실가용: ${m1} GiB"
  if [ "$m0" -lt 114 ] || [ "$m1" -lt 114 ]; then
    err "실가용 메모리가 부족합니다 (최소 114 GiB 이상 필요). 다른 메모리 점유 프로세스를 종료하세요."
    exit 1
  fi
  ok "메모리 여유 충분 (OOM 안전)"

  # 4. 설정 파일 node0 동기화 및 HTTPS 프록시 기동 보장
  ssh "$NODE0_SSH" "mkdir -p ~/tfp/run/conf"
  scp -q "$conf" "${NODE0_SSH}:~/tfp/run/conf/$(basename "$conf")"
  ensure_https_proxy
  ok "node0 HTTPS 프록시 대기 완료 (${HTTPS_BASE})"

  # 5. 2노드 클러스터 기동 (~90~110초 소요)
  info "2노드 클러스터 기동 중... (가중치 로딩 약 90~110초 소요, 잠시만 기다려 주세요)"
  echo "$conf" > "$ACTIVE_FILE"
  TF_SERVE_CONF="$conf" "$FIRST_LIGHT" up

  # 6. HTTPS + API Key 자동 검증
  local api_key
  api_key=$(cat "$KEY_FILE")
  local models_out
  models_out=$(curl -sS --cacert "$CA_CERT" -H "Authorization: Bearer ${api_key}" "${HTTPS_BASE}/v1/models")
  if echo "$models_out" | grep -q "$model_id"; then
    ok "HTTPS + API Key 검증 성공! (활성 모델: ${model_id})"
  else
    warn "HTTPS /v1/models 응답 확인 필요: $models_out"
  fi
  echo ""
  cmd_info
}

cmd_stop() {
  wait_node0
  local conf="$CONF_UNBOUND"
  if [ -f "$ACTIVE_FILE" ] && [ -f "$(cat "$ACTIVE_FILE")" ]; then
    conf=$(cat "$ACTIVE_FILE")
  fi
  info "클러스터 안전 종료 중..."
  TF_SERVE_CONF="$conf" "$FIRST_LIGHT" down || true
  rm -f "$ACTIVE_FILE"
  ok "클러스터 종료 완료 (HTTPS 프록시는 대기 상태로 유지)"
  cmd_status
}

cmd_test() {
  [ -f "$KEY_FILE" ] || { err "API 키 파일 없음: $KEY_FILE"; exit 1; }
  local api_key
  api_key=$(cat "$KEY_FILE")

  info "1) 무인증 요청 차단 확인 (401 기대)..."
  local code_unauth
  code_unauth=$(curl -sS --cacert "$CA_CERT" -o /dev/null -w "%{http_code}" "${HTTPS_BASE}/v1/models")
  if [ "$code_unauth" = "401" ]; then
    ok "무인증 차단 정상 (HTTP 401)"
  else
    err "무인증 차단 실패! HTTP ${code_unauth}"
    exit 1
  fi

  info "2) 인증 후 /v1/models 조회..."
  local mjson model_id
  mjson=$(curl -sS --cacert "$CA_CERT" -H "Authorization: Bearer ${api_key}" "${HTTPS_BASE}/v1/models")
  model_id=$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["data"][0]["id"])' "$mjson" 2>/dev/null || true)
  if [ -z "$model_id" ]; then
    err "모델 목록 조회 실패 (서버가 켜져 있는지 확인하세요): $mjson"
    exit 1
  fi
  ok "활성 모델 확인: ${model_id}"

  info "3) HTTPS 스트리밍 채팅 응답 테스트..."
  curl -sS -N --cacert "$CA_CERT" \
    -H "Authorization: Bearer ${api_key}" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${model_id}\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":64,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in Korean in one short sentence.\"}]}" \
    "${HTTPS_BASE}/v1/chat/completions" | python3 -c '
import sys, json
txt = []
usage = None
for line in sys.stdin:
    line = line.strip()
    if not line.startswith("data: "): continue
    data = line[6:]
    if data == "[DONE]": break
    obj = json.loads(data)
    if obj.get("usage"): usage = obj["usage"]
    for ch in obj.get("choices", []):
        d = ch.get("delta", {})
        if d.get("content"): txt.append(d["content"])
print("  응답:", "".join(txt).strip())
if usage: print("  토큰:", usage)
'
  ok "실시간 HTTPS 스트리밍 테스트 통과!"
}

interactive_menu() {
  echo ""
  echo "============================================================"
  echo "  StrixFold DeepSeek-V4.1-Flash-1214 제어 메뉴"
  echo "============================================================"
  echo "  1) 시작 - 비검열 모드 (Unbound v2, 524K + Vision + sf-disk) [추천]"
  echo "  2) 시작 - 원본 모드   (Stock,      524K + Vision + sf-disk)"
  echo "  3) 시작 - 빠른 테스트 (Unbound v2, 16K 텍스트 전용)"
  echo "  4) 상태 확인 (USB4 · 메모리 · GPU · HTTPS)"
  echo "  5) 안전 종료"
  echo "  6) HTTPS + API Key 실시간 연결 테스트"
  echo "  7) 접속 정보 & pi agent 설정 보기"
  echo "  0) 나가기"
  echo "============================================================"
  read -r -p "번호 선택 [1]: " choice
  choice="${choice:-1}"
  case "$choice" in
    1) cmd_start unbound ;;
    2) cmd_start stock ;;
    3) cmd_start unbound-16k ;;
    4) cmd_status ;;
    5) cmd_stop ;;
    6) cmd_test ;;
    7) cmd_info ;;
    0) exit 0 ;;
    *) err "잘못된 입력: $choice"; exit 1 ;;
  esac
}

case "${1:-menu}" in
  menu)   interactive_menu ;;
  start)  cmd_start "${2:-unbound}" ;;
  stop)   cmd_stop ;;
  status) cmd_status ;;
  test)   cmd_test ;;
  info)   cmd_info ;;
  *)
    echo "사용법: $0 [start [unbound|stock|unbound-16k] | stop | status | test | info]"
    exit 2
    ;;
esac
