#!/usr/bin/env bash
# install_thermal.sh — One-time dual-node installer for Beelink GTR9 Pro thermal/fan daemon.
#
# Installs on BOTH node1 (local) and node0 (via SSH):
#   1. /usr/local/bin/ryzenadj (v0.19.0+ FAM_STRIXHALO)
#   2. frankcrawford/it87 via DKMS + /etc/modules-load.d/it87-gtr9pro.conf (boot persistent)
#   3. /usr/local/sbin/strixfold_thermald.py + /etc/systemd/system/strixfold-thermal.service
#   4. /var/lib/strixfold-thermal/mode (default: "off", owned by current user for passwordless toggle)
#
# CRITICAL SAFETY RULE:
#   Refuses to run unless BOTH nodes pass hw_guard.sh (AZW / GTR Pro, Fam26/Mod112, PCI 1022:1507).
#
# Usage:
#   ./install_thermal.sh                 (install & start on both node1 and node0, default mode=off)
#   ./install_thermal.sh --local-only    (install on local node only)
#   ./install_thermal.sh --uninstall     (cleanly remove service + DKMS on both nodes)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
source "${SCRIPT_DIR}/hw_guard.sh"

NODE0_SSH="${NODE0_SSH:-node0-lan}"
LOCAL_ONLY=0
UNINSTALL=0
TARGET_USER="${USER}"

for arg in "$@"; do
  case "$arg" in
    --local-only) LOCAL_ONLY=1 ;;
    --uninstall)  UNINSTALL=1 ;;
    *) echo "사용법: $0 [--local-only] [--uninstall]" >&2; exit 2 ;;
  esac
done

RYZENADJ_SRC="${RYZENADJ_SRC:-/home/ubuntu/ai/thermal/RyzenAdj/build/ryzenadj}"
[ -x "$RYZENADJ_SRC" ] || RYZENADJ_SRC="/usr/local/bin/ryzenadj"
IT87_SRC_DIR="${IT87_SRC_DIR:-/home/ubuntu/ai/thermal/it87}"
DAEMON_SRC="${SCRIPT_DIR}/strixfold_thermald.py"
IT87_VER="1.0"

echo "============================================================"
echo " [1] 하드웨어 가드 검증 (Beelink GTR9 Pro 전용)"
echo "============================================================"
check_gtr9_pro_hw
if [ "$LOCAL_ONLY" -eq 0 ]; then
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$NODE0_SSH" "bash -s" \
    < <(cat "${SCRIPT_DIR}/hw_guard.sh"; echo "check_gtr9_pro_hw")
fi

if [ "$UNINSTALL" -eq 0 ]; then
  if [ ! -x "$RYZENADJ_SRC" ]; then
    echo "[ERR ] ryzenadj 바이너리가 없습니다: $RYZENADJ_SRC" >&2
    echo "       RyzenAdj v0.19.0+ (FAM_STRIXHALO) 빌드 후 다시 실행하세요." >&2
    exit 1
  fi
  for f in it87.c compat.h Makefile dkms.conf; do
    if [ ! -f "${IT87_SRC_DIR}/${f}" ]; then
      echo "[ERR ] it87 소스 파일이 없습니다: ${IT87_SRC_DIR}/${f}" >&2
      exit 1
    fi
  done
  [ -f "$DAEMON_SRC" ] || { echo "[ERR ] 데몬 소스 없음: $DAEMON_SRC" >&2; exit 1; }
fi

echo ""
echo "============================================================"
echo " [2] sudo 인증 (1회 입력)"
echo "============================================================"
PW1=""
PW0=""
cleanup_pw() { PW1=""; PW0=""; unset PW1 PW0 2>/dev/null || true; }
trap cleanup_pw EXIT

read -r -s -p "[sudo] 비밀번호 입력: " PW1
echo ""
printf '%s\n' "$PW1" | sudo -S -v 2>/dev/null || { echo "[ERR ] 로컬 sudo 인증 실패" >&2; exit 1; }
if [ "$LOCAL_ONLY" -eq 0 ]; then
  if printf '%s\n' "$PW1" | ssh -o BatchMode=yes "$NODE0_SSH" "sudo -S -v" 2>/dev/null; then
    PW0="$PW1"
  else
    read -r -s -p "[sudo] node0 비밀번호 별도 입력: " PW0
    echo ""
    printf '%s\n' "$PW0" | ssh -o BatchMode=yes "$NODE0_SSH" "sudo -S -v" 2>/dev/null || { echo "[ERR ] node0 sudo 인증 실패" >&2; exit 1; }
  fi
fi
echo "[ OK ] sudo 인증 완료"

run_root_local() {
  local script=$1
  printf '%s\n' "$PW1" | sudo -S bash -c "$script"
}

run_root_node0() {
  local script=$1
  printf '%s\n' "$PW0" | ssh -o BatchMode=yes "$NODE0_SSH" "sudo -S bash -c $(printf '%q' "$script")"
}

if [ "$UNINSTALL" -eq 1 ]; then
  echo ""
  echo "============================================================"
  echo " [3] strixfold-thermal 서비스 및 it87 DKMS 제거"
  echo "============================================================"
  UNINSTALL_CMD="
    set -e
    systemctl disable --now strixfold-thermal.service 2>/dev/null || true
    rm -f /etc/systemd/system/strixfold-thermal.service
    rm -f /usr/local/sbin/strixfold_thermald.py
    rm -f /etc/modules-load.d/it87-gtr9pro.conf
    rm -rf /var/lib/strixfold-thermal /run/strixfold-thermal
    systemctl daemon-reload
    dkms remove -m it87 -v ${IT87_VER} --all 2>/dev/null || true
    rm -rf /usr/src/it87-${IT87_VER}
    echo '[ OK ] 제거 완료 (120W + BIOS 자동 팬 복원됨)'
  "
  echo "--- node1 ---"
  run_root_local "$UNINSTALL_CMD"
  if [ "$LOCAL_ONLY" -eq 0 ]; then
    echo "--- node0 ---"
    run_root_node0 "$UNINSTALL_CMD"
  fi
  exit 0
fi

# Stage files onto node0 first (non-root SCP)
if [ "$LOCAL_ONLY" -eq 0 ]; then
  echo ""
  echo "============================================================"
  echo " [3] 설치 파일 node0 동기화"
  echo "============================================================"
  ssh -o BatchMode=yes "$NODE0_SSH" "mkdir -p /tmp/strixfold-thermal-stage/it87"
  scp -q "$RYZENADJ_SRC" "${NODE0_SSH}:/tmp/strixfold-thermal-stage/ryzenadj"
  scp -q "$DAEMON_SRC" "${NODE0_SSH}:/tmp/strixfold-thermal-stage/strixfold_thermald.py"
  scp -q "${IT87_SRC_DIR}/it87.c" "${IT87_SRC_DIR}/compat.h" "${IT87_SRC_DIR}/Makefile" "${IT87_SRC_DIR}/dkms.conf" \
    "${NODE0_SSH}:/tmp/strixfold-thermal-stage/it87/"
  echo "[ OK ] node0 스테이징 완료"
fi

build_install_cmd() {
  local ryz=$1 dmn=$2 itdir=$3
  cat <<EOF
set -euo pipefail
install -m 0755 '${ryz}' /usr/local/bin/ryzenadj
install -m 0755 '${dmn}' /usr/local/sbin/strixfold_thermald.py

# Install it87 via DKMS for reboot & kernel-upgrade persistence
DKMS_DIR="/usr/src/it87-${IT87_VER}"
if ! dkms status -m it87 -v "${IT87_VER}" -k "\$(uname -r)" 2>/dev/null | grep -q installed; then
  dkms remove -m it87 -v "${IT87_VER}" --all 2>/dev/null || true
  rm -rf "\$DKMS_DIR"
  mkdir -p "\$DKMS_DIR"
  cp '${itdir}/it87.c' '${itdir}/compat.h' '${itdir}/Makefile' '${itdir}/dkms.conf' "\$DKMS_DIR/"
  sed -i -e '/^PACKAGE_VERSION=/ s/=.*/="${IT87_VER}"/' "\$DKMS_DIR/dkms.conf"
  echo "${IT87_VER}" > "\$DKMS_DIR/VERSION"
  dkms add -m it87 -v "${IT87_VER}"
  dkms build -m it87 -v "${IT87_VER}" -k "\$(uname -r)"
  dkms install --force -m it87 -v "${IT87_VER}" -k "\$(uname -r)"
  depmod -a
fi

printf 'hwmon-vid\nit87\n' > /etc/modules-load.d/it87-gtr9pro.conf
modprobe hwmon-vid
lsmod | grep -qw it87 || modprobe it87

# Verify it8613 hwmon present
IT_OK=0
for d in /sys/class/hwmon/hwmon*; do
  if [ "\$(cat "\$d/name" 2>/dev/null || true)" = "it8613" ]; then
    IT_OK=1
    echo "[ OK ] it8613 hwmon 확인: \$d (fan2=\$(cat "\$d/fan2_input" 2>/dev/null || echo ?) RPM)"
    break
  fi
done
[ "\$IT_OK" -eq 1 ] || { echo "[ERR ] it8613 hwmon을 찾지 못했습니다!" >&2; exit 1; }

# Create user-writable mode file (whitelist-validated by root daemon via O_NOFOLLOW)
install -d -m 0755 -o '${TARGET_USER}' -g '${TARGET_USER}' /var/lib/strixfold-thermal
if [ ! -f /var/lib/strixfold-thermal/mode ]; then
  printf 'off\n' > /var/lib/strixfold-thermal/mode
fi
chown '${TARGET_USER}:${TARGET_USER}' /var/lib/strixfold-thermal/mode
chmod 0644 /var/lib/strixfold-thermal/mode

cat > /etc/systemd/system/strixfold-thermal.service <<'UNIT'
[Unit]
Description=StrixFold Beelink GTR9 Pro Dynamic TDP and IT8613E Fan Daemon
After=multi-user.target systemd-modules-load.service

[Service]
Type=simple
ExecStart=/usr/bin/python3 -u /usr/local/sbin/strixfold_thermald.py
Restart=on-failure
RestartSec=5
TimeoutStopSec=15

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable strixfold-thermal.service
systemctl restart strixfold-thermal.service
sleep 1.2
systemctl is-active --quiet strixfold-thermal.service
echo "[ OK ] strixfold-thermal.service 활성: \$(cat /run/strixfold-thermal/status.json 2>/dev/null || echo pending)"
EOF
}

echo ""
echo "============================================================"
echo " [4] 데몬 + it87 DKMS 설치 및 기동 (기본 모드: off)"
echo "============================================================"
echo "--- node1 ---"
run_root_local "$(build_install_cmd "$RYZENADJ_SRC" "$DAEMON_SRC" "$IT87_SRC_DIR")"

if [ "$LOCAL_ONLY" -eq 0 ]; then
  echo "--- node0 ---"
  run_root_node0 "$(build_install_cmd "/tmp/strixfold-thermal-stage/ryzenadj" "/tmp/strixfold-thermal-stage/strixfold_thermald.py" "/tmp/strixfold-thermal-stage/it87")"
  ssh -o BatchMode=yes "$NODE0_SSH" "rm -rf /tmp/strixfold-thermal-stage"
fi

echo ""
echo "============================================================"
echo " [완료] 설치 및 검증 성공!"
echo "   - 기본 상태: OFF (120W 정숙 · BIOS 자동 팬)"
echo "   - 전환 명령: ~/llm.sh thermal [off|boost-140w|summer-120w|summer-140w|status]"
echo "   - 시작 옵션: ~/llm.sh start 524k [--unbound] [--thermal=boost-140w|summer-120w|summer-140w|off]"
echo "============================================================"
