#!/usr/bin/env bash
# searxng.sh — node1용 SearXNG 컨테이너 원클릭 제어 + 실행 시 자동 이미지 업데이트 스크립트
#
# 특징:
#   - 실행(start / update / restart)할 때마다 Docker Hub(searxng/searxng:latest) 업데이트 여부를 체크해
#     새 이미지가 있으면 자동으로 컨테이너를 교체하고 이전 이미지를 정리합니다.
#   - docker 또는 podman(기본 설치, rootless/데몬리스 RAM 0 MiB) 자동 감지 지원.
#   - StrixFold 추론/USB4 간섭 방지를 위해 RAM 1 GiB 상한 + 빈 CPU 코어(22-23) 격리 적용.
#   - HTML Web UI + JSON API(?format=json) 기본 활성화 (pi agent / 스크립트 연동 가능).
#
# 사용법:
#   ~/searxng.sh                 (대화형 메뉴)
#   ~/searxng.sh start           (이미지 업데이트 체크 → 최신 이미지로 기동/유지)
#   ~/searxng.sh update          (업데이트 체크 및 즉시 반영 — start와 동일)
#   ~/searxng.sh restart         (업데이트 체크 후 컨테이너 강제 재생성 — settings.yml 반영)
#   ~/searxng.sh stop            (안전 중지)
#   ~/searxng.sh status          (컨테이너 · 버전 · 메모리 · HTTP 상태 확인)
#   ~/searxng.sh test            (Web UI + JSON 검색 API 실시간 테스트)
#   ~/searxng.sh logs            (최근 로그 출력)
#   ~/searxng.sh info            (접속 URL 및 JSON API 사용 예시 안내)
set -euo pipefail

CONTAINER_NAME="${SEARXNG_NAME:-searxng}"
IMAGE="${SEARXNG_IMAGE:-docker.io/searxng/searxng:latest}"
HOST_BIND="${SEARXNG_BIND:-0.0.0.0}"
HOST_PORT="${SEARXNG_PORT:-8888}"
MEM_LIMIT="${SEARXNG_MEM_LIMIT:-1g}"
CPU_LIMIT="${SEARXNG_CPUS:-2}"
CPU_PIN="${SEARXNG_CPUSET:-22-23}"
DATA_VOL="${SEARXNG_DATA_VOL:-searxng-data}"
CONFIG_DIR="${SEARXNG_CONFIG_DIR:-${HOME}/.config/searxng}"
SETTINGS_FILE="${CONFIG_DIR}/settings.yml"

c_green='\033[1;32m'
c_yellow='\033[1;33m'
c_red='\033[1;31m'
c_cyan='\033[1;36m'
c_reset='\033[0m'

info()  { echo -e "${c_cyan}[INFO]${c_reset} $*"; }
ok()    { echo -e "${c_green}[ OK ]${c_reset} $*"; }
warn()  { echo -e "${c_yellow}[WARN]${c_reset} $*"; }
err()   { echo -e "${c_red}[ERR ]${c_reset} $*" >&2; }

detect_lan_ip() {
  local ip=""
  ip=$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") {print $(i+1); exit}}' || true)
  if [ -z "$ip" ]; then
    ip=$(hostname -I 2>/dev/null | awk '{print $1}' || true)
  fi
  echo "${ip:-127.0.0.1}"
}

detect_runtime() {
  if [ -n "${SEARXNG_RUNTIME:-}" ]; then
    if command -v "$SEARXNG_RUNTIME" >/dev/null 2>&1; then
      echo "$SEARXNG_RUNTIME"
      return 0
    fi
    err "지정한 런타임 '${SEARXNG_RUNTIME}'을 찾을 수 없습니다."
    return 1
  fi
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    echo "docker"
    return 0
  fi
  if command -v podman >/dev/null 2>&1; then
    echo "podman"
    return 0
  fi
  err "docker 또는 podman이 설치되어 있지 않습니다. (sudo apt install -y podman 또는 docker.io)"
  return 1
}

RT=$(detect_runtime)
LAN_IP=$(detect_lan_ip)

ensure_config() {
  mkdir -p "$CONFIG_DIR"
  chmod 755 "$CONFIG_DIR"
  if [ ! -f "$SETTINGS_FILE" ]; then
    local secret
    secret=$(python3 -c 'import secrets; print(secrets.token_hex(32))' 2>/dev/null || openssl rand -hex 32)
    cat > "$SETTINGS_FILE" <<EOF
# SearXNG 설정 (use_default_settings: true 유지 → 이미지 업데이트 시 최신 엔진 자동 상속)
# 수정 후 '~/searxng.sh restart'로 반영됩니다.
use_default_settings: true

general:
  instance_name: "StrixHalo SearXNG"
  contact_url: "mailto:searxng@local.lan"

server:
  secret_key: "${secret}"
  public_instance: false
  limiter: false
  image_proxy: true

search:
  formats:
    - html
    - json
EOF
    chmod 644 "$SETTINGS_FILE"
    ok "초기 설정 생성 완료: ${SETTINGS_FILE} (HTML + JSON API 활성)"
  fi
}

check_host_mem() {
  local avail cma noncma noncma_gib
  avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  cma=$(awk '/^CmaFree:/ {print $2}' /proc/meminfo)
  cma=${cma:-0}
  noncma=$((avail - cma))
  if [ "$noncma" -lt 0 ]; then noncma=0; fi
  noncma_gib=$(awk "BEGIN{printf \"%.2f\", $noncma/1048576}")
  if [ "$noncma" -lt 1048576 ]; then
    err "호스트 실가용 메모리가 ${noncma_gib} GiB (< 1.0 GiB)입니다. OOM 방지를 위해 기동을 중단합니다."
    return 1
  elif [ "$noncma" -lt 2097152 ]; then
    warn "호스트 실가용 메모리 주의: ${noncma_gib} GiB (컨테이너 상한 ${MEM_LIMIT})"
  else
    ok "호스트 실가용 메모리: ${noncma_gib} GiB (컨테이너 상한 ${MEM_LIMIT}, 안전)"
  fi
}

container_exists() {
  "$RT" container inspect "$CONTAINER_NAME" >/dev/null 2>&1
}

container_running() {
  local st=""
  st=$("$RT" container inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo "false")
  [ "$st" = "true" ]
}

image_id_of() {
  "$RT" image inspect -f '{{.Id}}' "$1" 2>/dev/null || true
}

image_version_of() {
  "$RT" image inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$1" 2>/dev/null \
    | awk -F= '$1=="__SEARXNG_VERSION" {print $2; exit}' || true
}

container_image_id() {
  "$RT" container inspect -f '{{.Image}}' "$CONTAINER_NAME" 2>/dev/null || true
}

can_use_cpuset() {
  if [ "$RT" = "docker" ]; then
    return 0
  fi
  local cg="/sys/fs/cgroup/user.slice/user-$(id -u).slice/cgroup.controllers"
  if [ -r "$cg" ] && grep -qw "cpuset" "$cg"; then
    return 0
  fi
  return 1
}

launch_container() {
  if container_exists; then
    "$RT" rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi

  local -a args=(
    run -d
    --name "$CONTAINER_NAME"
    -p "${HOST_BIND}:${HOST_PORT}:8080"
    -v "${CONFIG_DIR}:/etc/searxng:ro"
    -v "${DATA_VOL}:/var/cache/searxng"
    -e FORCE_OWNERSHIP=false
    --memory="$MEM_LIMIT"
    --memory-swap="$MEM_LIMIT"
    --cpus="$CPU_LIMIT"
    --pids-limit=256
    --cap-drop=ALL
    --cap-add=CHOWN
    --cap-add=SETGID
    --cap-add=SETUID
  )

  if [ "$RT" = "docker" ]; then
    args+=(--restart=unless-stopped)
  fi

  if can_use_cpuset; then
    args+=(--cpuset-cpus="$CPU_PIN")
    "$RT" "${args[@]}" "$IMAGE" >/dev/null
  elif command -v taskset >/dev/null 2>&1; then
    taskset -c "$CPU_PIN" "$RT" "${args[@]}" "$IMAGE" >/dev/null
  else
    "$RT" "${args[@]}" "$IMAGE" >/dev/null
  fi
}

wait_ready() {
  local i code
  for i in $(seq 1 25); do
    code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${HOST_PORT}/" 2>/dev/null || echo "000")
    if [ "$code" = "200" ]; then
      return 0
    fi
    sleep 1
  done
  err "SearXNG가 25초 내에 응답하지 않았습니다 (마지막 HTTP ${code}). 로그를 확인하세요:"
  "$RT" logs --tail 25 "$CONTAINER_NAME" 2>&1 || true
  return 1
}

cmd_start() {
  local force_recreate="${1:-0}"
  ensure_config
  info "런타임: ${RT} | 이미지: ${IMAGE}"

  local old_local_id old_ver running_id is_running=0
  old_local_id=$(image_id_of "$IMAGE")
  old_ver=$(image_version_of "$IMAGE")
  if container_running; then
    is_running=1
    running_id=$(container_image_id)
  else
    running_id=""
  fi

  info "Docker Hub 최신 SearXNG 이미지 업데이트 체크 중..."
  local pull_ok=1
  if ! "$RT" pull -q "$IMAGE" >/dev/null 2>&1; then
    pull_ok=0
    if [ -n "$old_local_id" ]; then
      warn "이미지 업데이트 체크 실패(오프라인 또는 일시적 네트워크 오류) — 로컬 캐시 이미지로 계속 진행합니다."
    else
      err "이미지 다운로드 실패(${IMAGE}). 인터넷 연결을 확인하세요."
      return 1
    fi
  fi

  local new_id new_ver updated=0
  new_id=$(image_id_of "$IMAGE")
  new_ver=$(image_version_of "$IMAGE")

  if [ "$pull_ok" = 1 ]; then
    if [ -n "$old_local_id" ] && [ "$new_id" != "$old_local_id" ]; then
      updated=1
      ok "새 SearXNG 이미지 감지! (${old_ver:-${old_local_id:0:12}} → ${new_ver:-${new_id:0:12}})"
    elif [ -z "$old_local_id" ]; then
      ok "SearXNG 이미지 다운로드 완료 (${new_ver:-${new_id:0:12}})"
    else
      ok "이미 최신 SearXNG 이미지입니다 (${new_ver:-${new_id:0:12}})"
    fi
  fi

  if [ "$is_running" = 1 ] && [ "$running_id" = "$new_id" ] && [ "$force_recreate" = 0 ]; then
    ok "최신 버전(${new_ver:-${new_id:0:12}})으로 이미 실행 중입니다. (재기동 불필요)"
    cmd_info
    return 0
  fi

  check_host_mem

  if [ "$is_running" = 1 ]; then
    if [ "$updated" = 1 ] || [ "$running_id" != "$new_id" ]; then
      info "컨테이너를 최신 이미지로 자동 교체 중..."
    else
      info "컨테이너를 재생성 중..."
    fi
  else
    info "SearXNG 컨테이너 기동 중... (포트 ${HOST_PORT}, RAM 상한 ${MEM_LIMIT}, CPU 코어 ${CPU_PIN})"
  fi

  launch_container

  if [ "$updated" = 1 ] && [ -n "$old_local_id" ] && [ "$old_local_id" != "$new_id" ]; then
    "$RT" image rm "$old_local_id" >/dev/null 2>&1 || true
    info "이전 이미지(${old_local_id:0:12}) 정리 완료"
  fi

  if wait_ready; then
    ok "SearXNG 기동 완료! (버전: ${new_ver:-unknown})"
    cmd_info
  else
    return 1
  fi
}

cmd_stop() {
  if container_exists; then
    info "SearXNG 컨테이너 중지 및 정리 중..."
    "$RT" rm -f "$CONTAINER_NAME" >/dev/null
    ok "SearXNG 중지 완료"
  else
    info "실행 중인 SearXNG 컨테이너가 없습니다."
  fi
}

cmd_status() {
  echo "============================================================"
  echo " SearXNG 서버 상태 (${RT})"
  echo "============================================================"
  if container_running; then
    local cid ver created started
    cid=$(container_image_id)
    ver=$(image_version_of "$cid")
    created=$("$RT" image inspect -f '{{.Created}}' "$cid" 2>/dev/null | cut -c1-19 || echo "?")
    started=$("$RT" container inspect -f '{{.State.StartedAt}}' "$CONTAINER_NAME" 2>/dev/null | cut -c1-19 || echo "?")
    ok "실행 중 (버전: ${ver:-unknown}, 이미지: ${cid:0:12}, 빌드: ${created})"
    echo "  시작 시각  : ${started}"
    echo "  포트 바인딩: http://${LAN_IP}:${HOST_PORT} (컨테이너 8080)"
    echo "  리소스 사용:"
    "$RT" stats --no-stream --format '    CPU: {{.CPUPerc}} | Mem: {{.MemUsage}} ({{.MemPerc}}) | PIDs: {{.PIDs}}' "$CONTAINER_NAME" 2>/dev/null || true
    local code
    code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${HOST_PORT}/" 2>/dev/null || echo "000")
    if [ "$code" = "200" ]; then
      ok "HTTP 응답 정상 (GET / → HTTP 200)"
    else
      warn "HTTP 응답 이상 (GET / → HTTP ${code})"
    fi
  else
    warn "중지됨"
    local lid ver
    lid=$(image_id_of "$IMAGE")
    if [ -n "$lid" ]; then
      ver=$(image_version_of "$lid")
      echo "  로컬 캐시 이미지: ${ver:-unknown} (${lid:0:12})"
    fi
  fi
  echo "  호스트 메모리:"
  local avail cma noncma_g
  avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  cma=$(awk '/^CmaFree:/ {print $2}' /proc/meminfo)
  cma=${cma:-0}
  noncma_g=$(awk "BEGIN{printf \"%.2f\", ($avail-$cma)/1048576}")
  echo "    $(hostname): 실가용 ${noncma_g} GiB (CmaFree $(awk "BEGIN{printf \"%.2f\", $cma/1048576}") GiB)"
  echo "============================================================"
}

cmd_test() {
  if ! container_running; then
    err "SearXNG가 실행 중이 아닙니다. 먼저 '~/searxng.sh start'를 실행하세요."
    return 1
  fi
  info "[1/2] Web UI 접속 테스트 (http://${LAN_IP}:${HOST_PORT}/)..."
  local code
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://${LAN_IP}:${HOST_PORT}/")
  if [ "$code" = "200" ]; then
    ok "Web UI 정상 (HTTP 200)"
  else
    err "Web UI 실패 (HTTP ${code})"
    return 1
  fi

  info "[2/2] JSON API 검색 테스트 (q=AMD+Strix+Halo&format=json)..."
  python3 - "http://${LAN_IP}:${HOST_PORT}/search?q=AMD+Strix+Halo&format=json" <<'PY'
import json, sys, time, urllib.request
url = sys.argv[1]
t0 = time.monotonic()
with urllib.request.urlopen(url, timeout=20) as r:
    data = json.loads(r.read().decode("utf-8"))
dt = time.monotonic() - t0
results = data.get("results", [])
print(f"[ OK ] JSON API 응답 성공 ({dt:.2f}s, 결과 {len(results)}건)")
for item in results[:3]:
    print(f"   - [{item.get('engine', '?')}] {item.get('title', '')[:70]} ({item.get('url', '')[:70]})")
if not results:
    print("[WARN] 결과 0건 (외부 검색엔진 일시 제한 또는 네트워크 점검 필요)", file=sys.stderr)
PY
}

cmd_logs() {
  if ! container_exists; then
    err "SearXNG 컨테이너가 존재하지 않습니다."
    return 1
  fi
  "$RT" logs --tail 50 "$CONTAINER_NAME"
}

cmd_info() {
  echo ""
  echo "============================================================"
  echo " SearXNG 접속 정보 (node1)"
  echo "============================================================"
  echo "  Web UI         : http://${LAN_IP}:${HOST_PORT}"
  echo "  JSON API       : http://${LAN_IP}:${HOST_PORT}/search?q=검색어&format=json"
  echo "  설정 파일      : ${SETTINGS_FILE}"
  echo "  컨테이너 런타임: ${RT} (RAM 상한 ${MEM_LIMIT}, CPU 코어 ${CPU_PIN})"
  echo ""
  echo "  [curl 빠른 테스트]"
  echo "    curl -s 'http://${LAN_IP}:${HOST_PORT}/search?q=deepseek&format=json' | head -c 400"
  echo ""
  echo "  [업데이트 확인 및 재실행]"
  echo "    ~/searxng.sh start     (매 실행 시 최신 이미지 자동 체크·교체)"
  echo "============================================================"
}

cmd_menu() {
  while true; do
    echo ""
    echo "============================================================"
    echo " SearXNG 검색 서버 제어판 (node1)"
    echo "============================================================"
    echo "  1) 시작 / 최신 이미지 자동 업데이트 (start)"
    echo "  2) 서버 상태 · 리소스 확인          (status)"
    echo "  3) Web UI + JSON 검색 테스트        (test)"
    echo "  4) 접속 URL · API 예시 보기         (info)"
    echo "  5) 최근 로그 보기                   (logs)"
    echo "  6) 강제 재시작 (설정 변경 반영)     (restart)"
    echo "  7) 서버 중지                        (stop)"
    echo "  0) 종료"
    echo "============================================================"
    read -r -p "번호를 선택하세요 [0-7]: " choice
    case "$choice" in
      1) cmd_start 0 ;;
      2) cmd_status ;;
      3) cmd_test ;;
      4) cmd_info ;;
      5) cmd_logs ;;
      6) cmd_start 1 ;;
      7) cmd_stop ;;
      0) exit 0 ;;
      *) warn "0~7 중에서 선택해 주세요." ;;
    esac
  done
}

case "${1:-menu}" in
  menu|"")  cmd_menu ;;
  start|update) cmd_start 0 ;;
  restart)  cmd_start 1 ;;
  stop)     cmd_stop ;;
  status)   cmd_status ;;
  test)     cmd_test ;;
  logs)     cmd_logs ;;
  info)     cmd_info ;;
  *)
    echo "사용법: $0 [start|update|restart|stop|status|test|logs|info]"
    exit 1
    ;;
esac
