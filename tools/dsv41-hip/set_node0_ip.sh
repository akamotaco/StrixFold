#!/usr/bin/env bash
# set_node0_ip.sh — node0 접속 IP 전환 도우미 (유선 직결 Standalone 10.42.0.1 ↔ 공유기 LAN IP)
#
# 사용법:
#   ~/set_node0_ip.sh                    (대화형 선택 메뉴)
#   ~/set_node0_ip.sh wired              (유선 직결 10.42.0.1 — 무-Wi-Fi/Standalone 기본)
#   ~/set_node0_ip.sh lan                (마지막 저장된 LAN IP, 기본 192.168.1.157)
#   ~/set_node0_ip.sh <IPv4>             (직접 node0 IP 지정, 예: 192.168.0.50)
#   ~/set_node0_ip.sh status             (현재 설정 및 연결 상태 확인)
#   옵션: --force                        (node0 미도달 상태에서도 설정 강제 반영)
set -euo pipefail

WIRED_IP="10.42.0.1"
DEFAULT_LAN_IP="192.168.1.157"
SSH_CONFIG="${HOME}/.ssh/config"
SSH_HOST_ALIAS="node0-lan"
SSH_USER="ubuntu"
SSH_KEY="${HOME}/.ssh/id_ed25519"
STATE_DIR="${HOME}/.config/strixfold"
NODE0_IP_FILE="${STATE_DIR}/node0_ip"
NODE0_LAN_LAST_FILE="${STATE_DIR}/node0_lan_last"
KEY_FILE="${STATE_DIR}/api_key"
TLS_DIR="/home/ubuntu/ai/serving/tls"
CA_CERT="/home/ubuntu/ai/serving/ca.crt"
PI_MODELS_FILES=(
  "/home/ubuntu/ai/serving/pi-agent/models.json"
  "${HOME}/.pi/agent/models.json"
)

mkdir -p "$STATE_DIR"

c_green='\033[1;32m'
c_yellow='\033[1;33m'
c_red='\033[1;31m'
c_cyan='\033[1;36m'
c_reset='\033[0m'

info() { echo -e "${c_cyan}[INFO]${c_reset} $*"; }
ok()   { echo -e "${c_green}[ OK ]${c_reset} $*"; }
warn() { echo -e "${c_yellow}[WARN]${c_reset} $*"; }
err()  { echo -e "${c_red}[ERR ]${c_reset} $*" >&2; }

valid_ipv4() {
  local ip=$1
  [[ "$ip" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || return 1
  local IFS=.
  local -a o=($ip)
  for n in "${o[@]}"; do
    [ "$n" -ge 0 ] && [ "$n" -le 255 ] || return 1
  done
  return 0
}

current_ssh_ip() {
  ssh -G "$SSH_HOST_ALIAS" 2>/dev/null | awk '/^hostname / {print $2; exit}'
}

current_state_ip() {
  if [ -s "$NODE0_IP_FILE" ]; then
    tr -d '[:space:]' < "$NODE0_IP_FILE"
  else
    current_ssh_ip
  fi
}

last_lan_ip() {
  if [ -s "$NODE0_LAN_LAST_FILE" ]; then
    tr -d '[:space:]' < "$NODE0_LAN_LAST_FILE"
  else
    echo "$DEFAULT_LAN_IP"
  fi
}

probe_ssh_ip() {
  local ip=$1
  ssh -o BatchMode=yes -o ConnectTimeout=3 -o StrictHostKeyChecking=accept-new \
    -i "$SSH_KEY" -o IdentitiesOnly=yes "${SSH_USER}@${ip}" "true" 2>/dev/null
}

show_status() {
  local ssh_ip state_ip lan_ip san_line=""
  ssh_ip=$(current_ssh_ip)
  state_ip=$(current_state_ip)
  lan_ip=$(last_lan_ip)

  echo "============================================================"
  echo " StrixFold node0 IP / Standalone 연결 상태"
  echo "============================================================"
  echo "  ~/.ssh/config (${SSH_HOST_ALIAS}) : ${ssh_ip:-미설정}"
  echo "  llm.sh 활성 IP (${NODE0_IP_FILE}) : ${state_ip:-미설정}"
  echo "  기억된 홈 LAN IP             : ${lan_ip}"
  for mf in "${PI_MODELS_FILES[@]}"; do
    if [ -f "$mf" ]; then
      local murl
      murl=$(grep -oE 'https?://[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+:[0-9]+' "$mf" | head -n 1 || true)
      echo "  pi models ($(basename "$(dirname "$mf")")/models.json) : ${murl:-없음}"
    fi
  done
  if [ -f "${TLS_DIR}/server.crt" ]; then
    san_line=$(openssl x509 -in "${TLS_DIR}/server.crt" -noout -ext subjectAltName 2>/dev/null | tail -n +2 | tr -d '\n' | sed 's/^ *//' || true)
    echo "  TLS server.crt SAN           : ${san_line:-확인 불가}"
  fi
  echo ""
  if probe_ssh_ip "$WIRED_IP"; then
    ok "유선 직결 10GbE (${WIRED_IP}) SSH 응답 정상"
  else
    warn "유선 직결 10GbE (${WIRED_IP}) SSH 응답 없음 (이더넷 케이블/전원 확인)"
  fi
  if [ -n "${ssh_ip:-}" ] && [ "$ssh_ip" != "$WIRED_IP" ]; then
    if probe_ssh_ip "$ssh_ip"; then
      ok "현재 설정 IP (${ssh_ip}) SSH 응답 정상"
    else
      warn "현재 설정 IP (${ssh_ip}) SSH 응답 없음"
    fi
  fi
  echo "============================================================"
}

update_ssh_config() {
  local new_ip=$1
  mkdir -p "${HOME}/.ssh"
  chmod 700 "${HOME}/.ssh"
  [ -f "$SSH_CONFIG" ] && cp -a "$SSH_CONFIG" "${SSH_CONFIG}.bak"
  python3 - "$SSH_CONFIG" "$SSH_HOST_ALIAS" "$new_ip" "$SSH_USER" "$SSH_KEY" <<'PY'
import os, re, sys

cfg_path, alias, new_ip, user, key = sys.argv[1:6]
lines = open(cfg_path, "r", encoding="utf-8").readlines() if os.path.exists(cfg_path) else []

out = []
in_target = False
found_host = False
replaced_hn = False

for line in lines:
    m = re.match(r'^\s*Host\s+(.+?)\s*$', line, re.IGNORECASE)
    if m:
        if in_target and not replaced_hn:
            out.append(f"    HostName {new_ip}\n")
            replaced_hn = True
        hosts = m.group(1).split()
        in_target = alias in hosts and len(hosts) == 1
        if in_target:
            found_host = True
        out.append(line)
        continue
    if in_target and re.match(r'^\s*HostName\s+\S+', line, re.IGNORECASE):
        indent = re.match(r'^(\s*)', line).group(1) or "    "
        out.append(f"{indent}HostName {new_ip}\n")
        replaced_hn = True
        continue
    out.append(line)

if in_target and not replaced_hn:
    out.append(f"    HostName {new_ip}\n")

if not found_host:
    if out and not out[-1].endswith("\n"):
        out[-1] += "\n"
    out.append(f"\nHost {alias}\n    HostName {new_ip}\n    User {user}\n    IdentityFile {key}\n    IdentitiesOnly yes\n")

tmp = cfg_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    f.writelines(out)
os.chmod(tmp, 0o600)
os.replace(tmp, cfg_path)
PY
  ok "~/.ssh/config (${SSH_HOST_ALIAS}) → ${new_ip} 갱신 완료"
}

update_pi_models() {
  local new_ip=$1
  for mf in "${PI_MODELS_FILES[@]}"; do
    [ -f "$mf" ] || continue
    python3 - "$mf" "$new_ip" <<'PY'
import re, sys
path, new_ip = sys.argv[1], sys.argv[2]
txt = open(path, "r", encoding="utf-8").read()
updated = re.sub(r'(https?://)([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)(:(?:8080|8443))', rf'\g<1>{new_ip}\g<3>', txt)
if updated != txt:
    open(path, "w", encoding="utf-8").write(updated)
PY
    ok "pi models 갱신: ${mf} → ${new_ip}"
  done
}

ensure_tls_san() {
  local new_ip=$1
  [ -f "${TLS_DIR}/server.crt" ] && [ -f "${TLS_DIR}/ca.key" ] && [ -f "${TLS_DIR}/ca.crt" ] && [ -f "${TLS_DIR}/server.key" ] || {
    warn "TLS CA 키가 없어 server.crt SAN 자동 보강을 건너뜁니다 (HTTP 8080은 영향 없음)."
    return 0
  }
  local cur_sans
  cur_sans=$(openssl x509 -in "${TLS_DIR}/server.crt" -noout -ext subjectAltName 2>/dev/null || true)
  if echo "$cur_sans" | grep -q "IP Address:${new_ip}"; then
    ok "TLS server.crt SAN에 ${new_ip} 이미 포함됨"
    return 0
  fi

  info "TLS server.crt SAN에 ${new_ip} 추가 재서명 중 (기존 Root CA 유지)..."
  local san_list
  san_list=$(python3 - "$cur_sans" "$new_ip" "$WIRED_IP" "$DEFAULT_LAN_IP" <<'PY'
import re, sys
raw, new_ip, wired_ip, def_lan = sys.argv[1:5]
ips = []
for ip in re.findall(r'IP Address:([0-9.]+)', raw) + [wired_ip, def_lan, "10.40.0.1", "127.0.0.1", new_ip]:
    if ip not in ips:
        ips.append(ip)
dns = []
for d in re.findall(r'DNS:([^\s,]+)', raw) + ["node0", "ubuntu", "localhost"]:
    if d not in dns:
        dns.append(d)
print(",".join([f"IP:{i}" for i in ips] + [f"DNS:{d}" for d in dns]))
PY
)
  local tmpdir
  tmpdir=$(mktemp -d)
  trap 'rm -rf "$tmpdir"' RETURN
  cat > "${tmpdir}/ext.cnf" <<EOF
basicConstraints=CA:FALSE
keyUsage=digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=${san_list}
EOF
  openssl req -new -key "${TLS_DIR}/server.key" -subj "/CN=node0" -out "${tmpdir}/server.csr"
  openssl x509 -req -in "${tmpdir}/server.csr" \
    -CA "${TLS_DIR}/ca.crt" -CAkey "${TLS_DIR}/ca.key" -CAcreateserial -CAserial "${TLS_DIR}/ca.srl" \
    -out "${tmpdir}/server.crt" -days 3650 -sha256 -extfile "${tmpdir}/ext.cnf" 2>/dev/null
  cp -a "${TLS_DIR}/server.crt" "${TLS_DIR}/server.crt.bak"
  cp -f "${tmpdir}/server.crt" "${TLS_DIR}/server.crt"
  scp -q "${TLS_DIR}/server.crt" "${SSH_HOST_ALIAS}:~/tfp/tls/server.crt"
  ssh "$SSH_HOST_ALIAS" "systemctl --user restart strixfold-https-proxy.service"
  ok "node0 TLS server.crt SAN 보강 및 프록시 재시작 완료 (LLM 서버 무중단)"
  info "포함된 SAN: ${san_list}"
}

apply_ip() {
  local target_ip=$1
  local force=${2:-0}

  if ! valid_ipv4 "$target_ip"; then
    err "올바른 IPv4 주소가 아닙니다: ${target_ip}"
    exit 1
  fi

  local reachable=0
  if probe_ssh_ip "$target_ip"; then
    reachable=1
    ok "사전 SSH 연결 확인 성공 (${SSH_USER}@${target_ip})"
  else
    if [ "$force" -eq 1 ]; then
      warn "${target_ip}에 현재 SSH 연결할 수 없으나 --force로 설정만 반영합니다."
    else
      err "${target_ip}에 SSH 연결 실패! node0 전원 및 케이블을 확인하세요."
      err "(미리 설정만 바꾸려면 --force 옵션을 추가하세요: $0 ${target_ip} --force)"
      exit 1
    fi
  fi

  update_ssh_config "$target_ip"
  printf '%s\n' "$target_ip" > "$NODE0_IP_FILE"
  if [ "$target_ip" != "$WIRED_IP" ]; then
    printf '%s\n' "$target_ip" > "$NODE0_LAN_LAST_FILE"
  fi
  ok "${NODE0_IP_FILE} → ${target_ip} 저장 완료"

  update_pi_models "$target_ip"

  if [ "$reachable" -eq 1 ]; then
    ensure_tls_san "$target_ip"

    echo ""
    info "적용 후 3종 연결 검증 중..."
    if ssh -o BatchMode=yes -o ConnectTimeout=3 "$SSH_HOST_ALIAS" "echo ok" >/dev/null 2>&1; then
      ok "1) SSH (${SSH_HOST_ALIAS} → ${target_ip}) 정상"
    else
      warn "1) SSH (${SSH_HOST_ALIAS}) 실패"
    fi

    local hcode
    hcode=$(curl -sS --max-time 3 -o /dev/null -w "%{http_code}" "http://${target_ip}:8080/health" 2>/dev/null || echo "000")
    if [ "$hcode" = "200" ] || [ "$hcode" = "503" ]; then
      ok "2) HTTP 프록시 (http://${target_ip}:8080/health → HTTP ${hcode}) 정상"
    else
      warn "2) HTTP 프록시 응답 없음 (HTTP ${hcode})"
    fi

    if [ -f "$CA_CERT" ] && [ -f "$KEY_FILE" ]; then
      local api_key scode
      api_key=$(cat "$KEY_FILE")
      scode=$(curl -sS --max-time 3 --cacert "$CA_CERT" -H "Authorization: Bearer ${api_key}" \
        -o /dev/null -w "%{http_code}" "https://${target_ip}:8443/v1/models" 2>/dev/null || echo "000")
      if [ "$scode" = "200" ] || [ "$scode" = "503" ]; then
        ok "3) HTTPS 프록시 (https://${target_ip}:8443/v1/models → HTTP ${scode}, CA 검증 통과)"
      else
        warn "3) HTTPS 프록시 검증 실패 (HTTP ${scode})"
      fi
    fi
  fi

  echo ""
  ok "전환 완료! 이제 '~/llm.sh'로 평소와 동일하게 제어할 수 있습니다."
  if [ "$target_ip" = "$WIRED_IP" ]; then
    info "Standalone 모드 활성: Wi-Fi/공유기 없이 유선 이더넷 1개 + USB4 2개만으로 동작합니다."
  fi
}

interactive_select() {
  show_status
  local lan_ip
  lan_ip=$(last_lan_ip)
  echo ""
  echo "  node0 접속 경로 선택:"
  echo "    1) 유선 직결 10GbE  (${WIRED_IP})     [Standalone / 무-Wi-Fi 기본]"
  echo "    2) 홈 LAN IP        (${lan_ip})"
  echo "    3) 직접 node0 IP 입력"
  echo "    0) 취소"
  echo ""
  local choice ip_in force_yn force=0
  read -r -p "번호를 선택하세요 [0-3, 기본 1]: " choice || exit 0
  choice="${choice:-1}"
  case "$choice" in
    1) ip_in="$WIRED_IP" ;;
    2) ip_in="$lan_ip" ;;
    3)
      read -r -p "node0 IP 주소 입력 (예: 192.168.1.157): " ip_in || exit 0
      ip_in=$(echo "$ip_in" | tr -d '[:space:]')
      [ -n "$ip_in" ] || { warn "취소되었습니다."; exit 0; }
      ;;
    0|q|c) exit 0 ;;
    *) err "0~3 중에서 선택해 주세요."; exit 1 ;;
  esac

  if ! valid_ipv4 "$ip_in"; then
    err "올바른 IPv4 주소가 아닙니다: ${ip_in}"
    exit 1
  fi
  if ! probe_ssh_ip "$ip_in"; then
    warn "${ip_in}에 현재 SSH 응답이 없습니다."
    read -r -p "그래도 설정을 미리 반영할까요? [y/N]: " force_yn || exit 0
    case "$force_yn" in
      y|Y|yes|YES) force=1 ;;
      *) info "취소했습니다."; exit 0 ;;
    esac
  fi
  apply_ip "$ip_in" "$force"
}

FORCE=0
TARGET=""
for arg in "$@"; do
  case "$arg" in
    --force|-f) FORCE=1 ;;
    -h|--help|help)
      awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
      exit 0
      ;;
    *) TARGET="$arg" ;;
  esac
done

case "${TARGET}" in
  "") interactive_select ;;
  status) show_status ;;
  wired|standalone|eth|direct) apply_ip "$WIRED_IP" "$FORCE" ;;
  lan|wifi|home) apply_ip "$(last_lan_ip)" "$FORCE" ;;
  *) apply_ip "$TARGET" "$FORCE" ;;
esac
