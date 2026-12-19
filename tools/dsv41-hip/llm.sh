#!/usr/bin/env bash
# llm.sh — 초보자용 StrixFold 2노드 DeepSeek-V4.1-Flash-1214 클러스터 원클릭 제어 스크립트
#
# 사용법:
#   ~/llm.sh                                                        (대화형 제어판 — searxng.sh 스타일)
#   ~/llm.sh start [524k|1m|wide|16k] [--unbound] [--thermal=MODE]  (프로필 + 선택적 --unbound / --thermal)
#   ~/llm.sh start [stock|unbound] [524k|1m|wide|16k]               (기존 순서도 호환)
#   ~/llm.sh stop                                                   (안전 종료)
#   ~/llm.sh status                                                 (USB4 · 메모리 · GPU · HTTPS · 전력/팬 상태)
#   ~/llm.sh test                                                   (HTTPS + API Key + 실시간 스트리밍 응답 테스트)
#   ~/llm.sh info                                                   (접속 URL, API Key, CA 인증서, pi models.json 안내)
#   ~/llm.sh ip [wired|lan|<IP>|status]                             (node0 IP / 유선 Standalone 전환)
#   ~/llm.sh thermal [off|boost-140w|summer-120w|summer-140w|status](GTR9 Pro 전용 전력/팬 동적 제어)
#   ~/llm.sh dashboard [start|stop|restart|status|logs]             (실시간 웹 모니터링 대시보드 :8899)
#   ~/llm.sh poweroff | reboot [-y]                                 (양쪽 노드 동시 안전 종료 / 재부팅)
set -euo pipefail

NODE0_SSH="node0-lan"
STATE_DIR="${HOME}/.config/strixfold"
NODE0_IP_FILE="${STATE_DIR}/node0_ip"
SCRIPT_REAL_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
SET_NODE0_IP_SCRIPT="${SCRIPT_REAL_DIR}/set_node0_ip.sh"
CLUSTER_POWER_SCRIPT="${SCRIPT_REAL_DIR}/cluster_power.sh"
THERMAL_CTL_SCRIPT="${SCRIPT_REAL_DIR}/../thermal/thermal_ctl.sh"
DASHBOARD_CTL_SCRIPT="${SCRIPT_REAL_DIR}/../monitor/dashboard_ctl.sh"
HTTP_PORT="8080"
HTTPS_PORT="8443"

refresh_node0_urls() {
  if [ -s "$NODE0_IP_FILE" ]; then
    NODE0_LAN_IP=$(tr -d '[:space:]' < "$NODE0_IP_FILE")
  else
    NODE0_LAN_IP=$(ssh -G "$NODE0_SSH" 2>/dev/null | awk '/^hostname / {print $2; exit}')
  fi
  NODE0_LAN_IP="${NODE0_LAN_IP:-192.168.1.157}"
  HTTP_BASE="http://${NODE0_LAN_IP}:${HTTP_PORT}"
  HTTPS_BASE="https://${NODE0_LAN_IP}:${HTTPS_PORT}"
}
refresh_node0_urls

CONF_DIR="${HOME}/tfp/run/conf"
FIRST_LIGHT="${HOME}/tfp/deploy/current/tools/dsv41-hip/first_light.sh"
KEY_FILE="${STATE_DIR}/api_key"
ACTIVE_FILE="${STATE_DIR}/active_conf"
CA_CERT="/home/ubuntu/ai/serving/ca.crt"
PI_MODELS="/home/ubuntu/ai/serving/pi-agent/models.json"

CONF_UNBOUND="${CONF_DIR}/fitq1214-dspark-524k-1mcache-vision-unbound.conf"
CONF_STOCK="${CONF_DIR}/fitq1214-dspark-524k-1mcache-vision.conf"
CONF_UNBOUND_16K="${CONF_DIR}/fitq1214-dspark-unbound.conf"
CONF_STOCK_16K="${CONF_DIR}/fitq1214-dspark.conf"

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
  while ! ssh -n -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" "true" 2>/dev/null; do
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
  p0=$(ssh -n -o ConnectTimeout=3 "$NODE0_SSH" "pgrep -x 'tensorfold-nati' 2>/dev/null || true" 2>/dev/null || true)
  if [ -n "$p1" ] || [ -n "$p0" ]; then
    return 0
  fi
  return 1
}

ensure_https_proxy() {
  ssh "$NODE0_SSH" "systemctl --user is-active --quiet strixfold-https-proxy.service || systemctl --user start strixfold-https-proxy.service"
}

detect_transport() {
  if ls /sys/class/infiniband/usb4_rdma* >/dev/null 2>&1; then
    echo "rdma"
  elif ip link show thunderbolt0 >/dev/null 2>&1; then
    echo "tcp"
  else
    echo "none"
  fi
}

find_rdma_pair() {
  local peer_desc local_desc
  peer_desc=$(ssh "$NODE0_SSH" 'for d in /sys/class/infiniband/usb4_rdma*; do [ -e "$d" ] && echo "$(basename "$d") $(cat "$d/node_desc")"; done' 2>/dev/null || true)
  local_desc=$(for d in /sys/class/infiniband/usb4_rdma*; do [ -e "$d" ] && echo "$(basename "$d") $(cat "$d/node_desc")"; done 2>/dev/null || true)
  python3 - "$peer_desc" "$local_desc" <<'PY'
import sys, re
def parse(txt):
    out = []
    for line in txt.splitlines():
        m = re.match(r'(\S+)\s+tbv\s+l=(\S+)\s+r=(\S+)\s+lane=(\d+)', line.strip())
        if m:
            out.append((m.group(1), m.group(2), m.group(3), int(m.group(4))))
    return out
peer, loc = parse(sys.argv[1]), parse(sys.argv[2])
for pd, pl, pr, plane in peer:
    if plane != 0:
        continue
    for ld, ll, lr, llane in loc:
        if llane == 0 and pl == lr and pr == ll:
            print(f"{pd} {ld}")
            sys.exit(0)
if peer and loc:
    print(f"{peer[0][0]} {loc[0][0]}")
PY
}

show_usb4_speeds() {
  local cmd='cnt=0; ok40=0; out=""
  for d in /sys/bus/thunderbolt/devices/*-*; do
    [ -f "$d/rx_speed" ] || continue
    cnt=$((cnt + 1))
    rx=$(cat "$d/rx_speed" 2>/dev/null || echo "?")
    rxl=$(cat "$d/rx_lanes" 2>/dev/null || echo "?")
    tx=$(cat "$d/tx_speed" 2>/dev/null || echo "?")
    txl=$(cat "$d/tx_lanes" 2>/dev/null || echo "?")
    if [ "$rx" = "20.0 Gb/s" ] && [ "$rxl" = "2" ] && [ "$tx" = "20.0 Gb/s" ] && [ "$txl" = "2" ]; then
      ok40=$((ok40 + 1))
      out="${out}$(basename "$d")(40G) "
    else
      out="${out}$(basename "$d")(WARN:${rx}x${rxl}/${tx}x${txl}) "
    fi
  done
  printf "%d|%d|%s\n" "$cnt" "$ok40" "${out% }"'
  local r1 r0 c1 ok1 s1 c0 ok0 s0
  r1=$(bash -c "$cmd" 2>/dev/null || echo "0|0|")
  r0=$(ssh "$NODE0_SSH" "$cmd" 2>/dev/null || echo "0|0|")
  IFS='|' read -r c1 ok1 s1 <<< "$r1"
  IFS='|' read -r c0 ok0 s0 <<< "$r0"
  echo "  링크 속도: node1=[${s1:-없음}] | node0=[${s0:-없음}]"
  if [ "${c1:-0}" -lt 2 ] || [ "${ok1:-0}" -lt 2 ] || [ "${c0:-0}" -lt 2 ] || [ "${ok0:-0}" -lt 2 ]; then
    warn "USB4 링크가 정상 40G + 40G (80 Gbps) 상태가 아닙니다! (케이블 불량/접촉 이슈 또는 HW 점검 필요)"
    warn "  정밀 점검: ~/ai/StrixFold/tools/dsv41-hip/usb4_cable_test.sh"
  fi
}

apply_transport_to_conf() {
  local conf=$1 mode=$2
  if [ "$mode" = "rdma" ]; then
    local pair dev0 dev1
    pair=$(find_rdma_pair)
    read -r dev0 dev1 <<< "$pair"
    dev0="${dev0:-usb4_rdma0}"
    dev1="${dev1:-usb4_rdma0}"
    sed -i \
      -e "s|^RANK0_HOST=.*|RANK0_HOST=${NODE0_SSH}|" \
      -e 's|^MASTER_IP=.*|MASTER_IP=10.42.0.1|' \
      -e 's|^TRANSPORT=.*|TRANSPORT=rdma|' \
      -e "s|^RDMA_DEV0=.*|RDMA_DEV0=${dev0}|" \
      -e "s|^RDMA_DEV1=.*|RDMA_DEV1=${dev1}|" \
      -e 's|^RDMA_GID=.*|RDMA_GID=1|' \
      -e 's|^TP_STRIPE=.*|TP_STRIPE=|' \
      -e 's|^COLL_KIND=.*|COLL_KIND=rdma|' \
      -e 's|^COLL_PROXY_CPU=.*|COLL_PROXY_CPU=15|' \
      -e 's|^ENGINE_CPUS=.*|ENGINE_CPUS=0-5,8-14,16-21,24-31|' \
      -e 's|^COLL_SLOT_KIB=.*|COLL_SLOT_KIB=41024|' \
      -e 's|^COLL_PROXY_STRIPE_KIB=.*|COLL_PROXY_STRIPE_KIB=0|' \
      -e 's|^ROUND_MS=.*|ROUND_MS=30.1,37.4,42.3,47.1,51.6,53.9,58.1,62.3,66.4,70.5,74.3,77.9,81.4,84.8,88.1,91.4|' \
      -e 's|^DRAFT_MS=.*|DRAFT_MS=5.4|' \
      "$conf"
  else
    sed -i \
      -e 's|^RANK0_HOST=.*|RANK0_HOST=node0|' \
      -e 's|^MASTER_IP=.*|MASTER_IP=10.40.0.1|' \
      -e 's|^TRANSPORT=.*|TRANSPORT=tcp|' \
      -e 's|^RDMA_DEV0=.*|RDMA_DEV0=|' \
      -e 's|^RDMA_DEV1=.*|RDMA_DEV1=|' \
      -e 's|^RDMA_GID=.*|RDMA_GID=3|' \
      -e 's|^TP_STRIPE=.*|TP_STRIPE=10.40.1.1|' \
      -e 's|^COLL_KIND=.*|COLL_KIND=proxy|' \
      -e 's|^COLL_PROXY_CPU=.*|COLL_PROXY_CPU=6|' \
      -e 's|^COLL_PROXY_CPU2=.*|COLL_PROXY_CPU2=7|' \
      -e 's|^ENGINE_CPUS=.*|ENGINE_CPUS=0-5,8-21,24-31|' \
      -e 's|^COLL_SLOT_KIB=.*|COLL_SLOT_KIB=4352|' \
      -e 's|^COLL_PROXY_STRIPE_KIB=.*|COLL_PROXY_STRIPE_KIB=16|' \
      -e 's|^ROUND_MS=.*|ROUND_MS=30.0,37.9,42.4,47.8,52.3,56.6,60.6,64.6,68.6,72.6,76.5,80.2,83.8,87.3,90.8,94.2|' \
      -e 's|^DRAFT_MS=.*|DRAFT_MS=5.4|' \
      "$conf"
  fi
}

cmd_status() {
  echo "============================================================"
  echo " StrixFold 2노드 클러스터 상태"
  echo "============================================================"

  # Batch ALL node0 status probes into a SINGLE SSH round-trip (saves ~1–2s vs 10 separate SSH calls)
  local r0_raw
  if ! r0_raw=$(ssh -n -o BatchMode=yes -o ConnectTimeout=4 "$NODE0_SSH" '
    p0=$(pgrep -x tensorfold-nati 2>/dev/null | tr "\n" " ")
    prx=$(systemctl --user is-active strixfold-https-proxy.service 2>/dev/null || echo inactive)
    iommu=$(grep -qw amd_iommu=off /proc/cmdline && echo off || echo on)
    h2h=$([ -f /run/gtr9-usb4-h2h.applied ] && echo 1 || echo 0)
    mem=$(awk "/^MemAvailable:/ {a=\$2} /^CmaFree:/ {c=\$2} END {printf \"%.2f|%.2f\", (a-c)/1048576, c/1048576}" /proc/meminfo)
    gtt=$(cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -n1 | awk "{printf \"%.2f\", \$1/1073741824}")
    cnt=0; ok40=0; us=""
    for d in /sys/bus/thunderbolt/devices/*-*; do
      [ -f "$d/rx_speed" ] || continue
      cnt=$((cnt+1))
      rx=$(cat "$d/rx_speed" 2>/dev/null || echo "?"); rxl=$(cat "$d/rx_lanes" 2>/dev/null || echo "?")
      tx=$(cat "$d/tx_speed" 2>/dev/null || echo "?"); txl=$(cat "$d/tx_lanes" 2>/dev/null || echo "?")
      if [ "$rx" = "20.0 Gb/s" ] && [ "$rxl" = "2" ] && [ "$tx" = "20.0 Gb/s" ] && [ "$txl" = "2" ]; then
        ok40=$((ok40+1)); us="${us}$(basename "$d")(40G) "
      else
        us="${us}$(basename "$d")(WARN:${rx}x${rxl}/${tx}x${txl}) "
      fi
    done
    tmode=$(tr -d "[:space:]" < /var/lib/strixfold-thermal/mode 2>/dev/null || echo "?")
    tstat=$(tr -d "\r\n" < /run/strixfold-thermal/status.json 2>/dev/null || true)
    rdma=""
    for d in /sys/class/infiniband/usb4_rdma*; do
      [ -e "$d" ] && rdma="${rdma}$(basename "$d") $(cat "$d/node_desc");"
    done
    printf "P0=%s\nPRX=%s\nIOMMU=%s\nH2H=%s\nMEM=%s\nGTT=%s\nUSB=%d|%d|%s\nTMODE=%s\nTSTAT=%s\nRDMA=%s\n" \
      "$p0" "$prx" "$iommu" "$h2h" "$mem" "${gtt:-0.00}" "$cnt" "$ok40" "${us% }" "$tmode" "$tstat" "$rdma"
  ' 2>/dev/null); then
    if ! wait_node0; then exit 1; fi
    r0_raw=""
  fi

  local r_p0="" r_prx="inactive" r_iommu="?" r_h2h="0" r_mem="0.00|0.00" r_gtt="0.00" r_usb="0|0|" r_tmode="?" r_tstat="" r_rdma=""
  local k v
  while IFS='=' read -r k v; do
    case "$k" in
      P0) r_p0="$v" ;; PRX) r_prx="$v" ;; IOMMU) r_iommu="$v" ;; H2H) r_h2h="$v" ;;
      MEM) r_mem="$v" ;; GTT) r_gtt="$v" ;; USB) r_usb="$v" ;;
      TMODE) r_tmode="$v" ;; TSTAT) r_tstat="$v" ;; RDMA) r_rdma="$v" ;;
    esac
  done <<< "$r0_raw"

  echo "[1] 실행 중인 LLM 서버:"
  local p1
  p1=$(pgrep -x 'tf-dsv41-lanes' 2>/dev/null || true)
  if [ -n "$p1" ] || [ -n "${r_p0// /}" ]; then
    local mode_label="알 수 없음"
    if [ -f "$ACTIVE_FILE" ]; then
      local active_conf
      active_conf=$(cat "$ACTIVE_FILE")
      mode_label=$(basename "$active_conf")
      ok "실행 중 (설정: ${mode_label})"
      if [ -f "$active_conf" ]; then
        awk -F= '
          /^CONTEXT=/          {ctx=$2}
          /^POOL=/             {pool=$2}
          /^MAX_IMAGE_TOKENS=/ {img=$2}
          /^PROMPT_CACHE_GIB=/ {cache=$2}
          /^PARALLEL=/         {par=$2}
          /^THINKING=/         {think=$2}
          END {
            printf "  프로필: CONTEXT=%s | POOL=%s | PARALLEL=%s | THINKING=%s | MAX_IMAGE_TOKENS=%s | PROMPT_CACHE=%s GiB\n",
              (ctx?ctx:"?"), (pool?pool:"?"), (par?par:"?"), (think?think:"1"), (img?img:"4096"), (cache?cache:"0.5")
          }' "$active_conf"
      fi
    else
      ok "실행 중 (설정: ${mode_label})"
    fi
  else
    echo "  중지됨 (유휴 상태)"
  fi

  echo "[2] API Key 프록시 (node0 HTTP:${HTTP_PORT} / HTTPS:${HTTPS_PORT}):"
  if [ "$r_prx" = "active" ]; then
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

  local tr_mode
  tr_mode=$(detect_transport)
  echo "[3] USB4 고속 직결 링크 (감지 모드: ${tr_mode^^}):"
  if [ "$tr_mode" = "rdma" ]; then
    local ctrl_ok="FAIL" pair dev0 dev1 iommu1 local_desc peer_desc
    ping -c1 -W1 10.42.0.1 >/dev/null 2>&1 && ctrl_ok="OK (10.42.0.1)"
    peer_desc=$(printf '%s' "$r_rdma" | tr ';' '\n')
    local_desc=$(for d in /sys/class/infiniband/usb4_rdma*; do [ -e "$d" ] && echo "$(basename "$d") $(cat "$d/node_desc")"; done 2>/dev/null || true)
    pair=$(python3 - "$peer_desc" "$local_desc" <<'PY'
import sys, re
def parse(txt):
    out = []
    for line in txt.splitlines():
        m = re.match(r'(\S+)\s+tbv\s+l=(\S+)\s+r=(\S+)\s+lane=(\d+)', line.strip())
        if m: out.append((m.group(1), m.group(2), m.group(3), int(m.group(4))))
    return out
peer, loc = parse(sys.argv[1]), parse(sys.argv[2])
for pd, pl, pr, plane in peer:
    if plane != 0: continue
    for ld, ll, lr, llane in loc:
        if llane == 0 and pl == lr and pr == ll:
            print(f"{pd} {ld}"); sys.exit(0)
if peer and loc: print(f"{peer[0][0]} {loc[0][0]}")
PY
)
    read -r dev0 dev1 <<< "$pair"
    iommu1=$(grep -qw 'amd_iommu=off' /proc/cmdline && echo "off" || echo "on")
    echo "  전송 방식: USB4-over-RDMA (donnerkeule) | 10GbE 제어망: ${ctrl_ok}"
    echo "  RDMA 페어: node0=${dev0:-?} <-> node1=${dev1:-?} | amd_iommu: node1=${iommu1}, node0=${r_iommu}"
  else
    local p0_ok="FAIL" p1_ok="FAIL"
    ping -c1 -W1 10.40.0.1 >/dev/null 2>&1 && p0_ok="OK (10.40.0.1)"
    ping -c1 -W1 10.40.1.1 >/dev/null 2>&1 && p1_ok="OK (10.40.1.1)"
    echo "  전송 방식: USB4 Dual TCP (thunderbolt_net)"
    echo "  thunderbolt0: ${p0_ok} | thunderbolt1: ${p1_ok}"
  fi
  local c1=0 ok1=0 s1="" rx rxl tx txl c0 ok0 s0
  for d in /sys/bus/thunderbolt/devices/*-*; do
    [ -f "$d/rx_speed" ] || continue
    c1=$((c1 + 1))
    rx=$(cat "$d/rx_speed" 2>/dev/null || echo "?"); rxl=$(cat "$d/rx_lanes" 2>/dev/null || echo "?")
    tx=$(cat "$d/tx_speed" 2>/dev/null || echo "?"); txl=$(cat "$d/tx_lanes" 2>/dev/null || echo "?")
    if [ "$rx" = "20.0 Gb/s" ] && [ "$rxl" = "2" ] && [ "$tx" = "20.0 Gb/s" ] && [ "$txl" = "2" ]; then
      ok1=$((ok1 + 1)); s1="${s1}$(basename "$d")(40G) "
    else
      s1="${s1}$(basename "$d")(WARN:${rx}x${rxl}/${tx}x${txl}) "
    fi
  done
  IFS='|' read -r c0 ok0 s0 <<< "$r_usb"
  echo "  링크 속도: node1=[${s1% }] | node0=[${s0:-없음}]"
  if [ "${c1:-0}" -lt 2 ] || [ "${ok1:-0}" -lt 2 ] || [ "${c0:-0}" -lt 2 ] || [ "${ok0:-0}" -lt 2 ]; then
    warn "USB4 링크가 정상 40G + 40G (80 Gbps) 상태가 아닙니다! (케이블 불량/접촉 이슈 또는 HW 점검 필요)"
    warn "  정밀 점검: ~/ai/StrixFold/tools/dsv41-hip/usb4_cable_test.sh"
  fi
  echo -n "  node1 H2H: "; [ -f /run/gtr9-usb4-h2h.applied ] && echo "적용됨" || echo "미적용 (재부팅 직후라면 확인 필요)"
  echo "  node0 H2H: $([ "$r_h2h" = "1" ] && echo "적용됨" || echo "미적용")"

  echo "[4] 노드별 메모리 · GPU GTT:"
  awk '/^MemAvailable:/ {a=$2} /^CmaFree:/ {c=$2} END {printf "  node1: 실가용 %6.2f GiB (CmaFree %.2f GiB)\n", (a-c)/1048576, c/1048576}' /proc/meminfo
  cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -n1 | awk '{printf "  node1 GTT: %6.2f GiB\n", $1/1073741824}'
  local r_noncma r_cma
  IFS='|' read -r r_noncma r_cma <<< "$r_mem"
  printf "  node0: 실가용 %6.2f GiB (CmaFree %.2f GiB)\n" "${r_noncma:-0}" "${r_cma:-0}"
  printf "  node0 GTT: %6.2f GiB\n" "${r_gtt:-0}"
  echo "[5] 전력/팬 동적 제어 (Beelink GTR9 Pro 전용):"
  if [ -x "$THERMAL_CTL_SCRIPT" ]; then
    echo "  상태: $(THERMAL_NODE0_MODE="$r_tmode" THERMAL_NODE0_STATUS="$r_tstat" "$THERMAL_CTL_SCRIPT" brief 2>/dev/null || echo '확인 불가')"
  else
    echo "  미설치"
  fi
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
  echo "  [Standalone / node0 IP 전환]: ~/set_node0_ip.sh (또는 ~/llm.sh ip)"
  echo "============================================================"
}

build_profile_conf() {
  local base_conf=$1 profile=$2 out_conf=$3
  cp -f "$base_conf" "$out_conf"
  case "$profile" in
    524k)
      sed -i \
        -e 's|^CONTEXT=.*|CONTEXT=524288|' \
        -e 's|^POOL=.*|POOL=1048576|' \
        -e 's|^MAX_IMAGES=.*|MAX_IMAGES=128|' \
        -e 's|^MAX_IMAGE_TOKENS=.*|MAX_IMAGE_TOKENS=65536|' \
        -e 's|^PROMPT_CACHE_GIB=.*|PROMPT_CACHE_GIB=0.5|' \
        -e 's|^MEMORY_LIMIT_GB=.*|MEMORY_LIMIT_GB=111|' \
        -e 's|^MEMORY_RESERVE_GIB=.*|MEMORY_RESERVE_GIB=7|' \
        -e 's|^PEAK_GIB=.*|PEAK_GIB=108|' \
        "$out_conf"
      ;;
    1m)
      sed -i \
        -e 's|^CONTEXT=.*|CONTEXT=1046528|' \
        -e 's|^POOL=.*|POOL=2097152|' \
        -e 's|^MAX_IMAGES=.*|MAX_IMAGES=128|' \
        -e 's|^MAX_IMAGE_TOKENS=.*|MAX_IMAGE_TOKENS=65536|' \
        -e 's|^PROMPT_CACHE_GIB=.*|PROMPT_CACHE_GIB=0.5|' \
        -e 's|^MEMORY_LIMIT_GB=.*|MEMORY_LIMIT_GB=113|' \
        -e 's|^MEMORY_RESERVE_GIB=.*|MEMORY_RESERVE_GIB=6|' \
        -e 's|^PEAK_GIB=.*|PEAK_GIB=109|' \
        "$out_conf"
      ;;
    wide)
      sed -i \
        -e 's|^CONTEXT=.*|CONTEXT=524288|' \
        -e 's|^POOL=.*|POOL=2097152|' \
        -e 's|^MAX_IMAGES=.*|MAX_IMAGES=128|' \
        -e 's|^MAX_IMAGE_TOKENS=.*|MAX_IMAGE_TOKENS=65536|' \
        -e 's|^PROMPT_CACHE_GIB=.*|PROMPT_CACHE_GIB=1.0|' \
        -e 's|^MEMORY_LIMIT_GB=.*|MEMORY_LIMIT_GB=113|' \
        -e 's|^MEMORY_RESERVE_GIB=.*|MEMORY_RESERVE_GIB=6|' \
        -e 's|^PEAK_GIB=.*|PEAK_GIB=109|' \
        "$out_conf"
      ;;
    *)
      err "알 수 없는 프로필: $profile (사용 가능: 524k | 1m | wide)"
      exit 2
      ;;
  esac
}

sync_pi_models_context() {
  local ctx=$1
  # StrixFold usableContext(CONTEXT, ROUND_ROWS=16) = CONTEXT - 18 (e.g., 524288 -> 524270)
  local usable=$((ctx > 18 ? ctx - 18 : ctx))
  local target
  for target in "$PI_MODELS" "${HOME}/.pi/agent/models.json"; do
    [ -f "$target" ] || continue
    python3 - "$target" "$usable" <<'PY'
import json, sys
path, ctx = sys.argv[1], int(sys.argv[2])
try:
    data = json.load(open(path))
except Exception:
    sys.exit(0)
changed = False
for pname, prov in data.get("providers", {}).items():
    if not pname.startswith("strixfold"):
        continue
    for m in prov.get("models", []):
        if m.get("contextWindow") != ctx:
            m["contextWindow"] = ctx
            changed = True
if changed:
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
PY
  done
}

cmd_start() {
  local variant="stock"
  local profile="524k"
  local thermal_mode="off"
  local conf=""
  local base_conf=""
  local model_id=""
  local desc=""
  local pi_ctx=524288
  local arg

  # 유연한 인자 파싱: 프로필(524k|1m|wide|16k), 가중치(--unbound|--stock), 열제어(--thermal=...) 순서 무관
  for arg in "$@"; do
    case "$arg" in
      --unbound|unbound|u)          variant="unbound" ;;
      --stock|stock|s|orig)         variant="stock" ;;
      524k|default|std|current)     profile="524k" ;;
      1m|1M|full|max)               profile="1m" ;;
      wide|4s|4session|multi)       profile="wide" ;;
      16k|fast)                     profile="16k" ;;
      unbound-16k)                  variant="unbound"; profile="16k" ;;
      stock-16k)                    variant="stock"; profile="16k" ;;
      --thermal=*)                  thermal_mode="${arg#--thermal=}" ;;
      --thermal|--thermal-on|--boost-140w) thermal_mode="boost-140w" ;;
      --thermal-off|--quiet)        thermal_mode="off" ;;
      --summer|--summer-120w)       thermal_mode="summer-120w" ;;
      --summer-140w|--summer-boost) thermal_mode="summer-140w" ;;
      "") ;;
      *)
        err "알 수 없는 옵션/프로필: $arg (사용 가능: [524k|1m|wide|16k] [--unbound|--stock] [--thermal=off|boost-140w|summer-120w|summer-140w])"
        return 2
        ;;
    esac
  done

  # 열 제어 모드 정규화 및 사전 검증 (ON 시 Beelink GTR9 Pro 전용 필터링 강제)
  case "$thermal_mode" in
    off|quiet|120w|default|stock|disable|disabled|0) thermal_mode="off" ;;
    on|boost|boost-140w|140w|perf|performance|1)     thermal_mode="boost-140w" ;;
    summer|summer-120w|cool|2)                       thermal_mode="summer-120w" ;;
    summer-140w|summer-boost|max|3)                  thermal_mode="summer-140w" ;;
    *)
      err "알 수 없는 --thermal 모드: '${thermal_mode}' (사용 가능: off | boost-140w | summer-120w | summer-140w)"
      return 2
      ;;
  esac

  local v_label suffix
  if [ "$variant" = "unbound" ]; then
    base_conf="$CONF_UNBOUND"
    model_id="dsv41-fitq-unbound"
    v_label="비검열 Unbound v2"
    suffix="-unbound"
  else
    base_conf="$CONF_STOCK"
    model_id="dsv41-fitq"
    v_label="원본 Stock"
    suffix=""
  fi

  if [ "$profile" = "16k" ]; then
    conf=$([ "$variant" = "unbound" ] && echo "$CONF_UNBOUND_16K" || echo "$CONF_STOCK_16K")
    desc="${v_label} · 16K 빠른 테스트 (텍스트 전용)"
    pi_ctx=16384
  else
    [ -f "$base_conf" ] || { err "기본 설정 파일이 없습니다: $base_conf"; return 1; }
    case "$profile" in
      524k)
        conf="$base_conf"
        desc="${v_label} · 524K 기본 (524K / 1M 풀 / 4동시성 / 이미지 128장·64K / 캐시 0.5G)"
        pi_ctx=524288
        ;;
      1m)
        conf="${CONF_DIR}/fitq1214-dspark-1m-2mcache-vision${suffix}.conf"
        build_profile_conf "$base_conf" "1m" "$conf"
        desc="${v_label} · 1M 풀스펙 (1M / 2M 풀 / 4동시성 / 이미지 128장·64K / 캐시 0.5G)"
        pi_ctx=1046528
        ;;
      wide)
        conf="${CONF_DIR}/fitq1214-dspark-wide-2mcache-vision${suffix}.conf"
        build_profile_conf "$base_conf" "wide" "$conf"
        desc="${v_label} · 넓게 4세션 (524K / 2M 풀 / 3~4명 최적화 / 이미지 128장·64K / 캐시 1.0G)"
        pi_ctx=524288
        ;;
    esac
  fi

  [ -f "$conf" ] || { err "설정 파일이 없습니다: $conf"; return 1; }
  [ -x "$FIRST_LIGHT" ] || { err "first_light.sh가 없습니다: $FIRST_LIGHT"; return 1; }

  info "시작 모드: ${desc}"
  info "전력/팬 제어: $([ "$thermal_mode" = "off" ] && echo "OFF (기본 정숙 120W)" || echo "ON (${thermal_mode} — GTR9 Pro 전용)")"
  wait_node0 || return 1

  # 0. 동적 전력/팬 제어 ON 요청 시 Beelink GTR9 Pro 하드웨어 필터링 + 데몬 준비 사전 검증
  if [ "$thermal_mode" != "off" ]; then
    if [ ! -x "$THERMAL_CTL_SCRIPT" ]; then
      err "thermal_ctl.sh가 없습니다: $THERMAL_CTL_SCRIPT"
      return 1
    fi
    "$THERMAL_CTL_SCRIPT" preflight || return 1
  fi

  if check_running; then
    warn "이미 클러스터가 실행 중입니다!"
    cmd_status
    echo "모드를 바꾸려면 먼저 '~/llm.sh stop' 을 실행하세요."
    return 1
  fi

  # 1. USB4 링크 확인 (RDMA / TCP 자동 감지 및 설정 정합)
  local tr_mode
  tr_mode=$(detect_transport)
  info "USB4 직결 링크 확인 중... (감지 모드: ${tr_mode^^})"
  if [ "$tr_mode" = "rdma" ]; then
    if ! ping -c1 -W2 10.42.0.1 >/dev/null 2>&1; then
      err "RDMA 제어망 10GbE (10.42.0.1) 응답 없음! 노드 간 직결 이더넷 케이블을 확인하세요."
      exit 1
    fi
    local pair dev0 dev1
    pair=$(find_rdma_pair)
    read -r dev0 dev1 <<< "$pair"
    if [ -z "$dev0" ] || [ -z "$dev1" ]; then
      err "양 노드에서 usb4_rdma* 페어를 찾을 수 없습니다! USB4 케이블 및 thunderbolt_ibverbs 모듈을 확인하세요."
      exit 1
    fi
    apply_transport_to_conf "$conf" "rdma"
    ok "USB4-over-RDMA 정상 (제어망 10.42.0.1, 페어 node0=${dev0} <-> node1=${dev1})"
  elif [ "$tr_mode" = "tcp" ]; then
    if ! ping -c1 -W2 10.40.0.1 >/dev/null 2>&1; then
      err "thunderbolt0 (10.40.0.1) 응답 없음! USB4 케이블 연결 및 'sudo gtr9-usb4-h2h apply'를 확인하세요."
      exit 1
    fi
    if ! ping -c1 -W2 10.40.1.1 >/dev/null 2>&1; then
      warn "thunderbolt1 (10.40.1.1) 미응답 — 단일 링크 상태일 수 있습니다 (케이블 확인 권장)."
    else
      ok "USB4 듀얼 TCP 링크(10.40.0.1 / 10.40.1.1) 정상"
    fi
    apply_transport_to_conf "$conf" "tcp"
  else
    err "USB4 RDMA(usb4_rdma*)와 TCP(thunderbolt0) 모두 감지되지 않았습니다! 케이블 및 드라이버를 확인하세요."
    exit 1
  fi
  show_usb4_speeds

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

  # 5. 동적 전력/팬 제어 적용 (OFF: 설치된 경우 정숙 복원 / ON: GTR9 Pro 검증 후 활성화)
  if [ -x "$THERMAL_CTL_SCRIPT" ]; then
    if [ "$thermal_mode" = "off" ]; then
      "$THERMAL_CTL_SCRIPT" off --if-installed
    else
      "$THERMAL_CTL_SCRIPT" set "$thermal_mode" || return 1
    fi
  fi

  # 6. 2노드 클러스터 기동 (~90~110초 소요)
  info "2노드 클러스터 기동 중... (가중치 로딩 약 90~110초 소요, 잠시만 기다려 주세요)"
  sync_pi_models_context "$pi_ctx"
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
  if [ -x "$THERMAL_CTL_SCRIPT" ]; then
    "$THERMAL_CTL_SCRIPT" off --if-installed || true
  fi
  ok "클러스터 종료 완료 (HTTPS 프록시는 대기 상태로 유지, 전력/팬 기본 정숙 복원)"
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
    -d "{\"model\":\"${model_id}\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":512,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in Korean in one short sentence.\"}]}" \
    "${HTTPS_BASE}/v1/chat/completions" | python3 -c '
import sys, json
txt = []
rtxt = []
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
        if d.get("reasoning_content"): rtxt.append(d["reasoning_content"])
        if d.get("content"): txt.append(d["content"])
if rtxt:
    print("  추론: ON (%d chars)" % len("".join(rtxt)))
else:
    print("  추론: OFF")
print("  응답:", "".join(txt).strip())
if usage: print("  토큰:", usage)
'
  ok "실시간 HTTPS 스트리밍 테스트 통과!"
}

menu_status_summary() {
  local run_str="중지됨 (유휴)"
  if check_running; then
    if [ -f "$ACTIVE_FILE" ] && [ -f "$(cat "$ACTIVE_FILE")" ]; then
      local ac mname ctx pool var_tag prof_tag
      ac=$(cat "$ACTIVE_FILE")
      mname=$(awk -F= '/^SERVE_NAME=/{print $2}' "$ac")
      ctx=$(awk -F= '/^CONTEXT=/{print $2}' "$ac")
      pool=$(awk -F= '/^POOL=/{print $2}' "$ac")
      var_tag=$(echo "$ac" | grep -q "unbound" && echo "비검열 Unbound" || echo "원본 Stock")
      if [ "${ctx:-0}" -ge 1000000 ]; then prof_tag="1M"
      elif [ "${pool:-0}" -ge 2000000 ]; then prof_tag="wide(4세션)"
      elif [ "${ctx:-0}" -le 32768 ]; then prof_tag="16K"
      else prof_tag="524K"
      fi
      run_str="${c_green}실행 중${c_reset} [${var_tag} · ${prof_tag} · ${mname:-?}]"
    else
      run_str="${c_green}실행 중${c_reset}"
    fi
  fi

  local tr_mode loc_ok40=0 iommu_str
  tr_mode=$(detect_transport)
  for d in /sys/bus/thunderbolt/devices/*-*; do
    [ -f "$d/rx_speed" ] || continue
    if [ "$(cat "$d/rx_speed" 2>/dev/null)" = "20.0 Gb/s" ] && [ "$(cat "$d/rx_lanes" 2>/dev/null)" = "2" ] && \
       [ "$(cat "$d/tx_speed" 2>/dev/null)" = "20.0 Gb/s" ] && [ "$(cat "$d/tx_lanes" 2>/dev/null)" = "2" ]; then
      loc_ok40=$((loc_ok40 + 1))
    fi
  done
  iommu_str=$(grep -qw 'amd_iommu=off' /proc/cmdline && echo "amd_iommu=off" || echo "iommu=on")

  echo -e "  현재 상태 : ${run_str}"
  echo -e "  node0 IP  : ${NODE0_LAN_IP} (SSH: ${NODE0_SSH})"
  echo -e "  USB4 링크 : ${tr_mode^^} | 40G 링크 ${loc_ok40}/2 | ${iommu_str}"
  if [ -x "$THERMAL_CTL_SCRIPT" ]; then
    echo -e "  전력/팬   : $("$THERMAL_CTL_SCRIPT" brief 2>/dev/null || echo '확인 불가')"
  fi
  if [ "$loc_ok40" -lt 2 ]; then
    warn "USB4 링크가 정상 40G + 40G (80 Gbps) 상태가 아닙니다! (케이블 불량/접촉 이슈 또는 HW 점검 필요)"
  fi
  if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null || true)" = "no" ]; then
    warn "node1 systemd Linger=no 상태입니다 — 모든 SSH/PuTTY 종료 시 서버가 꺼질 수 있습니다: sudo loginctl enable-linger $USER"
  fi
}

menu_start_profile() {
  local prof=$1
  echo ""
  echo "  모델 가중치 옵션 선택 (${prof}):"
  echo "    1) 원본 Stock      (dsv41-fitq)          [기본]"
  echo "    2) 비검열 Unbound  (dsv41-fitq-unbound)"
  echo "    0) 취소 (메뉴로 돌아가기)"
  local vchoice variant
  read -r -p "  옵션 선택 [1-2, 기본 1]: " vchoice || return 0
  vchoice="${vchoice:-1}"
  case "$vchoice" in
    1|s|stock)   variant="stock" ;;
    2|u|unbound) variant="unbound" ;;
    0|q|c)       return 0 ;;
    *) warn "잘못된 선택입니다: $vchoice"; return 0 ;;
  esac

  echo ""
  echo "  전력/팬 동적 제어 선택 (Beelink GTR9 Pro 전용 — 타 보드 선택 시 오류):"
  echo "    1) OFF — 기본 정숙 (120W + BIOS 자동 팬)                     [기본]"
  echo "    2) ON  — 140W 프리필 부스트 (유휴 정숙 ↔ 부하 시 140W + 능동 팬)"
  echo "    3) ON  — 여름 냉각 120W    (유휴 정숙 ↔ 부하/고온 시 120W + 강력 팬)"
  echo "    4) ON  — 여름 + 140W 부스트 (유휴 정숙 ↔ 부하 시 140W + 강력 팬)"
  echo "    0) 취소 (메뉴로 돌아가기)"
  local tchoice tmode
  read -r -p "  전력/팬 선택 [1-4, 기본 1(OFF)]: " tchoice || return 0
  tchoice="${tchoice:-1}"
  case "$tchoice" in
    1|off|quiet)         tmode="off" ;;
    2|on|boost)          tmode="boost-140w" ;;
    3|summer)            tmode="summer-120w" ;;
    4|summer-boost|max)  tmode="summer-140w" ;;
    0|q|c)               return 0 ;;
    *) warn "잘못된 선택입니다: $tchoice"; return 0 ;;
  esac

  if [ "$tmode" != "off" ]; then
    if [ ! -x "$THERMAL_CTL_SCRIPT" ] || ! "$THERMAL_CTL_SCRIPT" preflight; then
      err "전력/팬 동적 제어(${tmode})를 활성화할 수 없습니다 (Beelink GTR9 Pro 전용 · 데몬 설치 필요)."
      return 0
    fi
  fi

  if check_running; then
    local yn
    read -r -p "  이미 실행 중입니다. 기존 서버를 중지하고 새 설정(${variant}/${prof}/thermal=${tmode})으로 전환할까요? [y/N]: " yn || return 0
    case "$yn" in
      y|Y|yes|YES) cmd_stop || return 0 ;;
      *) info "전환을 취소했습니다."; return 0 ;;
    esac
  fi

  cmd_start "$prof" "--${variant}" "--thermal=${tmode}" || true
}

interactive_menu() {
  while true; do
    echo ""
    echo "============================================================"
    echo "  StrixFold DeepSeek-V4.1-Flash-1214 제어판"
    menu_status_summary
    echo "============================================================"
    echo "  1) 시작 - 524K 기본      (524K / 1M 풀 / 이미지 128장·64K)"
    echo "  2) 시작 - 1M 풀스펙      (1M   / 2M 풀 / 이미지 128장·64K)"
    echo "  3) 시작 - 넓게(4세션)    (524K / 2M 풀 / 이미지 128장·64K / 캐시 1G)"
    echo "  4) 시작 - 16K 빠른테스트 (텍스트 전용)"
    echo "  5) 서버 상태 상세 확인   (USB4 · 메모리 · GPU · HTTPS) (status)"
    echo "  6) HTTPS + API Key 테스트                             (test)"
    echo "  7) 접속 정보 & pi agent 설정 보기                     (info)"
    echo "  8) 안전 종료 (LLM 서버만 중지)                         (stop)"
    echo "  9) node0 IP / Standalone 전환 (유선 10.42.0.1 ↔ LAN) (ip)"
    echo " 10) 전력/팬 동적 제어 (GTR9 Pro 전용: off/140W/여름)   (thermal)"
    echo " 11) 양쪽 노드 동시 종료 / 재부팅 (장비 전원)            (poweroff/reboot)"
    echo " 12) 실시간 모니터링 웹 대시보드 (:8899)                 (dashboard)"
    echo "  0) 나가기"
    echo "============================================================"
    read -r -p "번호를 선택하세요 [0-12]: " choice || exit 0
    case "${choice:-}" in
      1) menu_start_profile 524k ;;
      2) menu_start_profile 1m ;;
      3) menu_start_profile wide ;;
      4) menu_start_profile 16k ;;
      5) cmd_status || true ;;
      6) cmd_test || true ;;
      7) cmd_info || true ;;
      8) cmd_stop || true ;;
      9) "$SET_NODE0_IP_SCRIPT" || true; refresh_node0_urls ;;
      10) "$THERMAL_CTL_SCRIPT" || true ;;
      11) "$CLUSTER_POWER_SCRIPT" || true ;;
      12) "$DASHBOARD_CTL_SCRIPT" status || true
          read -r -p "  동작 선택 [start/stop/restart/Enter=돌아가기]: " dact || true
          [ -n "${dact:-}" ] && "$DASHBOARD_CTL_SCRIPT" "$dact" || true ;;
      0) exit 0 ;;
      *) warn "0~12 중에서 선택해 주세요." ;;
    esac
  done
}

case "${1:-menu}" in
  menu|"") interactive_menu ;;
  start)   shift; cmd_start "$@" ;;
  stop)    cmd_stop ;;
  status)  cmd_status ;;
  test)    cmd_test ;;
  info)    cmd_info ;;
  ip)      shift; exec "$SET_NODE0_IP_SCRIPT" "$@" ;;
  thermal) shift; exec "$THERMAL_CTL_SCRIPT" "$@" ;;
  dashboard|dash|mon|monitor) shift; exec "$DASHBOARD_CTL_SCRIPT" "$@" ;;
  poweroff|off|shutdown) shift; exec "$CLUSTER_POWER_SCRIPT" off "$@" ;;
  reboot)  shift; exec "$CLUSTER_POWER_SCRIPT" reboot "$@" ;;
  *)
    echo "사용법: $0 [start [524k|1m|wide|16k] [--unbound|--stock] [--thermal=off|boost-140w|summer-120w|summer-140w] | stop | status | test | info | ip | thermal [off|boost-140w|summer-120w|summer-140w|status] | dashboard [start|stop|restart|status] | poweroff | reboot]"
    exit 2
    ;;
esac
