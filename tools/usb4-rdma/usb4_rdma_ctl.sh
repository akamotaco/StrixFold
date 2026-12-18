#!/usr/bin/env bash
# usb4_rdma_ctl.sh — Dual Strix Halo (Ubuntu 26.04 / Linux 7.0+) USB4-over-RDMA (gufo-org/donnerkeule)
# Build, sync, install, live-activate, toggle amd_iommu=off, rollback to thunderbolt_net TCP, and bench.
#
# Usage:
#   ./usb4_rdma_ctl.sh status                        # Read-only diagnostics (modules, links, IOMMU, RDMA)
#   ./usb4_rdma_ctl.sh build                         # Build donnerkeule + 0001 + Linux 7.0 ringfix (0003/0005) + provider .deb
#   ./usb4_rdma_ctl.sh sync-node0                    # Rsync staged build artifacts to PEER_SSH (default: node0-lan)
#   sudo ./usb4_rdma_ctl.sh install <node0|node1>    # Install DKMS + provider + tbv0 + 10GbE ctrl (reboot after both nodes)
#   sudo ./usb4_rdma_ctl.sh activate <node0|node1>   # Live-switch module/h2h without reboot (after install)
#   sudo ./usb4_rdma_ctl.sh update-ringfix <node0|node1> # Live-upgrade thunderbolt-ringfix DKMS without reboot
#   sudo ./usb4_rdma_ctl.sh iommu-off                # Add GRUB drop-in amd_iommu=off + update-grub (reboot to apply)
#   sudo ./usb4_rdma_ctl.sh iommu-on                 # Remove GRUB drop-in + update-grub (reboot to apply)
#   sudo ./usb4_rdma_ctl.sh rollback <node0|node1>   # Restore stock thunderbolt.ko & thunderbolt_net TCP
#   ./usb4_rdma_ctl.sh bench                         # Run paired ib_write_lat / ib_write_bw benchmark
#
# Env overrides:
#   NODE0_SSH=node0-lan  CTRL_IFACE=enp198s0  CTRL_SUBNET=10.42.0  TBV_SUBNET=192.168.240
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="${BASE_DIR}/patches"
SRC_DIR="${BASE_DIR}/src"
OUT_DIR="${BASE_DIR}/out"
DONNER_REPO="https://github.com/gufo-org/donnerkeule.git"
DONNER_DIR="${SRC_DIR}/donnerkeule"
NODE0_SSH="${NODE0_SSH:-node0-lan}"
CTRL_IFACE="${CTRL_IFACE:-enp198s0}"
CTRL_SUBNET="${CTRL_SUBNET:-10.42.0}"
TBV_SUBNET="${TBV_SUBNET:-192.168.240}"
RDMA_CHECK="${RDMA_CHECK:-${BASE_DIR}/../dsv41-hip/rdma_check.py}"

RINGFIX_REV="3"
MODPROBE_CONF="/etc/modprobe.d/thunderbolt-ibverbs.conf"
MODLOAD_CONF="/etc/modules-load.d/thunderbolt-ibverbs.conf"
TBV_NETDEV="/etc/systemd/network/15-tbv0.netdev"
TBV_NETWORK="/etc/systemd/network/15-tbv0.network"
CTRL_10G_NETWORK="/etc/systemd/network/05-${CTRL_IFACE}-ctrl.network"
IOMMU_GRUB_CFG="/etc/default/grub.d/95-usb4-rdma-iommu.cfg"
UDEV_SRC="/usr/lib/udev/rules.d/60-rdma-persistent-naming.rules"
UDEV_DST="/etc/udev/rules.d/60-rdma-persistent-naming.rules"

info() { echo -e "\033[1;36m[INFO]\033[0m $*"; }
ok()   { echo -e "\033[1;32m[ OK ]\033[0m $*"; }
warn() { echo -e "\033[1;33m[WARN]\033[0m $*"; }
err()  { echo -e "\033[1;31m[ERR ]\033[0m $*" >&2; }
die()  { err "$*"; exit 1; }

require_root() {
  [ "$(id -u)" -eq 0 ] || die "root required: sudo $0 $*"
}

validate_node_arg() {
  case "${1:-}" in
    node0|node1) ;;
    *) die "Node argument must be 'node0' or 'node1' (got: '${1:-}')" ;;
  esac
}

check_llm_stopped() {
  if pgrep -f 'tensorfold-native|tf-dsv41-lanes' >/dev/null 2>&1; then
    die "StrixFold LLM process is running. Stop it cleanly first (e.g. ~/llm.sh stop)."
  fi
}

kernel_base() {
  local kver="${1:-$(uname -r)}"
  local base
  base="$(echo "$kver" | grep -oE '^[0-9]+\.[0-9]+(\.[0-9]+)?')" || die "Failed to parse kernel version: $kver"
  case "$base" in *.*.*) ;; *) base="${base}.0" ;; esac
  echo "$base"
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

cmd_status() {
  local kver
  kver="$(uname -r)"
  echo "============================================================"
  echo " USB4 RDMA (donnerkeule) Status [$(hostname) / $kver]"
  echo "============================================================"
  echo "[1] Kernel Modules & IOMMU"
  echo "  thunderbolt.ko      : $(modinfo -n thunderbolt 2>/dev/null || echo 'not found')"
  echo "  thunderbolt_ibverbs : $(modinfo -n thunderbolt_ibverbs 2>/dev/null || echo 'not installed')"
  echo "  loaded modules      : $(lsmod | awk '$1 ~ /^thunderbolt/ {printf "%s ", $1}')"
  echo "  amd_iommu=off       : $(grep -qw 'amd_iommu=off' /proc/cmdline && echo 'YES (IOMMU disabled)' || echo 'NO (IOMMU active)')"
  echo "  modprobe.d conf     : $( [ -f "$MODPROBE_CONF" ] && tr '\n' ' ' < "$MODPROBE_CONF" || echo 'none (thunderbolt_net TCP active)' )"

  echo "[2] DKMS & Userspace Provider"
  if command -v dkms >/dev/null 2>&1; then
    dkms status 2>/dev/null | grep -E 'thunderbolt|usb4' || echo "  (no thunderbolt/usb4 DKMS)"
  else
    echo "  dkms not installed"
  fi
  echo "  usb4-rdma-provider  : $(dpkg-query -W -f='${Status} ${Version}\n' usb4-rdma-provider 2>/dev/null || echo 'not installed')"
  echo "  libibverbs1         : $(dpkg-query -W -f='${Version}\n' libibverbs1 2>/dev/null || echo 'not installed')"

  echo "[3] USB4 Links & H2H"
  for d in /sys/bus/thunderbolt/devices/*-*; do
    [ -e "$d/rx_speed" ] || continue
    echo "  $(basename "$d"): rx=$(cat "$d/rx_speed") x$(cat "$d/rx_lanes") | tx=$(cat "$d/tx_speed") x$(cat "$d/tx_lanes")"
  done
  [ -f /run/gtr9-usb4-h2h.applied ] && echo "  H2H applied         : YES ($(cat /run/gtr9-usb4-h2h.applied))" || echo "  H2H applied         : NO"

  echo "[4] Network Interfaces (tbv0 / ${CTRL_IFACE} / thunderbolt0..1)"
  for ifn in tbv0 "$CTRL_IFACE" thunderbolt0 thunderbolt1; do
    ip -br addr show "$ifn" 2>/dev/null || true
  done

  echo "[5] RDMA Devices & RoCE v2 GID"
  if command -v ibv_devices >/dev/null 2>&1; then
    ibv_devices || true
  else
    echo "  ibv_devices not installed (sudo apt install ibverbs-utils)"
  fi
  if [ -d /sys/class/infiniband/usb4_rdma0/ports/1 ]; then
    for i in 0 1 2 3; do
      local g="/sys/class/infiniband/usb4_rdma0/ports/1/gids/$i"
      local t="/sys/class/infiniband/usb4_rdma0/ports/1/gid_attrs/types/$i"
      local n="/sys/class/infiniband/usb4_rdma0/ports/1/gid_attrs/ndevs/$i"
      [ -f "$g" ] && echo "  gid[$i]: $(cat "$g") | $(cat "$t" 2>/dev/null || echo '?') | ndev=$(cat "$n" 2>/dev/null || echo '?')"
    done
    if [ -f "$RDMA_CHECK" ]; then
      echo "[6] StrixFold rdma_check.py (--dev usb4_rdma0 --gid 1)"
      python3 "$RDMA_CHECK" --dev usb4_rdma0 --gid 1 || true
    fi
  else
    echo "  /sys/class/infiniband/usb4_rdma0 absent (TCP mode)"
  fi
  echo "============================================================"
}

cmd_build() {
  local kver base tarver pkgver
  kver="$(uname -r)"
  base="$(kernel_base "$kver")"
  tarver="${base%.0}"
  pkgver="${base}.${RINGFIX_REV}"

  info "=== [1/4] Checking build dependencies ==="
  local pkgs=(
    build-essential ca-certificates cmake dkms dpkg-dev git kmod
    "linux-headers-${kver}"
    libcap-dev libibverbs1 libnl-3-dev libnl-route-3-dev libsystemd-dev
    libudev-dev libssl-dev ninja-build patch patchelf perftest pkg-config
    python3-docutils python3-pyelftools rdma-core ibverbs-utils
  )
  local missing=()
  for p in "${pkgs[@]}"; do
    dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" || missing+=("$p")
  done
  if [ "${#missing[@]}" -gt 0 ]; then
    info "Installing missing packages: ${missing[*]}"
    sudo apt-get update -qq
    sudo apt-get install -y --no-install-recommends "${missing[@]}"
  else
    ok "All build packages installed"
  fi

  mkdir -p "$SRC_DIR" "$OUT_DIR"

  info "=== [2/4] Preparing gufo-org/donnerkeule + 0001 wc.byte_len patch ==="
  if [ ! -d "${DONNER_DIR}/.git" ]; then
    git clone --depth 1 "$DONNER_REPO" "$DONNER_DIR"
  else
    info "Using existing clone: ${DONNER_DIR} ($(git -C "$DONNER_DIR" rev-parse --short HEAD))"
  fi

  local ib_patch="${PATCH_DIR}/0001-ibdev-set-byte-len-rdma-write-with-imm.patch"
  if patch -d "$DONNER_DIR" -p1 -s --dry-run -R -f < "$ib_patch" >/dev/null 2>&1; then
    ok "0001 wc.byte_len patch already applied"
  else
    patch -d "$DONNER_DIR" -p1 -f < "$ib_patch"
    ok "0001 wc.byte_len patch applied"
  fi

  info "Dry-run compiling thunderbolt_ibverbs.ko (${kver})..."
  make -C "${DONNER_DIR}/kernel" KVER="$kver" clean >/dev/null 2>&1 || true
  make -C "${DONNER_DIR}/kernel" KVER="$kver" modules -j"$(nproc)"
  ok "thunderbolt_ibverbs.ko compiled cleanly"
  make -C "${DONNER_DIR}/kernel" KVER="$kver" clean >/dev/null 2>&1 || true

  info "=== [3/4] Building usb4-rdma-provider .deb (matching distro rdma-core ABI) ==="
  rm -f "${OUT_DIR}"/usb4-rdma-provider_*.deb
  sudo env OUT_DIR="$OUT_DIR" TBV_SKIP_DEPS=0 \
    "${DONNER_DIR}/tools/ci/distro-package-rdma.sh" ubuntu
  sudo chown -R "$(id -u):$(id -g)" "$OUT_DIR"
  ls -la "${OUT_DIR}"/usb4-rdma-provider_*.deb

  info "=== [4/4] Staging thunderbolt-ringfix-${pkgver} for Linux ${base} ==="
  local rf_dir="${OUT_DIR}/thunderbolt-ringfix-${pkgver}"
  rm -rf "$rf_dir"
  mkdir -p "$rf_dir"

  local work
  work="$(mktemp -d "${TMPDIR:-/var/tmp}/tb-ringfix-stage.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
  local url="https://cdn.kernel.org/pub/linux/kernel/v${base%%.*}.x/linux-${tarver}.tar.xz"
  info "Downloading upstream drivers/thunderbolt from ${url}"
  curl -fsSL --retry 3 -o "${work}/linux.tar.xz" "$url"
  tar -C "$rf_dir" -xf "${work}/linux.tar.xz" --strip-components=3 "linux-${tarver}/drivers/thunderbolt"
  rm -rf "$work"
  trap - EXIT

  patch -d "$rf_dir" -p3 -f < "${DONNER_DIR}/tools/thunderbolt-ringfix/patches/0001-thunderbolt-Do-not-match-XDomain-responses.patch"
  patch -d "$rf_dir" -p3 -f < "${DONNER_DIR}/tools/thunderbolt-ringfix/patches/0002-thunderbolt-Flush-the-ring-interrupt-status-clear.patch"

  if patch -d "$rf_dir" -p3 -s --dry-run -f < "${DONNER_DIR}/tools/thunderbolt-ringfix/patches/0003-thunderbolt-Clear-the-ring-interrupt-status-in-ring_work.patch" >/dev/null 2>&1; then
    patch -d "$rf_dir" -p3 -f < "${DONNER_DIR}/tools/thunderbolt-ringfix/patches/0003-thunderbolt-Clear-the-ring-interrupt-status-in-ring_work.patch"
  else
    patch -d "$rf_dir" -p3 -f < "${PATCH_DIR}/0003-thunderbolt-Clear-the-ring-interrupt-status-in-ring_work-linux70.patch"
  fi

  if grep -q "tb_domain_unregister_unplugged_xdomains" "${rf_dir}/tb.h" 2>/dev/null; then
    patch -d "$rf_dir" -p3 -f < "${DONNER_DIR}/tools/thunderbolt-ringfix/patches/0004-thunderbolt-Unregister-unplugged-XDomains-before-removing-the-domain.patch"
  else
    ok "Skipping 0004: Linux ${base} uses synchronous tb_xdomain_remove()"
  fi

  if ! grep -q "EXPORT_SYMBOL_GPL(tb_ring_throttling)" "${rf_dir}/nhi.c" 2>/dev/null; then
    patch -d "$rf_dir" -p3 -f < "${PATCH_DIR}/0005-thunderbolt-Export-tb_ring_throttling-linux70.patch"
    ok "Applied 0005: backported tb_ring_throttling() (disables 128 us MSI-X throttle)"
  fi
  find "$rf_dir" -name '*.orig' -delete

  cat > "${rf_dir}/dkms.conf" <<EOF
PACKAGE_NAME="thunderbolt-ringfix"
PACKAGE_VERSION="${pkgver}"
BUILT_MODULE_NAME[0]="thunderbolt"
DEST_MODULE_LOCATION[0]="/updates"
MAKE[0]="make -C \${kernel_source_dir} M=\${dkms_tree}/\${PACKAGE_NAME}/\${PACKAGE_VERSION}/build CONFIG_USB4=m modules"
BUILD_EXCLUSIVE_KERNEL="^${base//./\\.}-[^+]*\$"
AUTOINSTALL="yes"
EOF

  make -C "/lib/modules/${kver}/build" M="$rf_dir" CONFIG_USB4=m modules -j"$(nproc)"
  ok "thunderbolt-ringfix (${pkgver}) compiled cleanly"
  make -C "/lib/modules/${kver}/build" M="$rf_dir" clean >/dev/null 2>&1 || true

  ok "Build & staging complete! Next steps:"
  echo "  1) ./usb4_rdma_ctl.sh sync-node0"
  echo "  2) sudo ./usb4_rdma_ctl.sh install node1"
  echo "  3) ssh -t ${NODE0_SSH} 'sudo ${BASE_DIR}/usb4_rdma_ctl.sh install node0'"
  echo "  4) (Optional max perf) sudo ./usb4_rdma_ctl.sh iommu-off  (on both nodes)"
  echo "  5) Reboot both nodes, then run ./usb4_rdma_ctl.sh status && ../dsv41-hip/usb4_cable_test.sh"
}

cmd_sync_node0() {
  [ -d "$OUT_DIR" ] && [ -d "$DONNER_DIR" ] || die "Run './usb4_rdma_ctl.sh build' first."
  info "Syncing ${BASE_DIR}/ -> ${NODE0_SSH}:${BASE_DIR}/ ..."
  ssh "$NODE0_SSH" "mkdir -p '${BASE_DIR}'"
  rsync -av --delete --exclude '.git' "${BASE_DIR}/" "${NODE0_SSH}:${BASE_DIR}/"
  ok "Sync to ${NODE0_SSH} complete"
}

write_modprobe_and_net() {
  local node="$1"
  local tbv_ip ctrl_ip
  tbv_ip="$( [ "$node" = "node0" ] && echo "${TBV_SUBNET}.1/24" || echo "${TBV_SUBNET}.2/24" )"
  ctrl_ip="$( [ "$node" = "node0" ] && echo "${CTRL_SUBNET}.1/24" || echo "${CTRL_SUBNET}.2/24" )"

  cat > "$MODPROBE_CONF" <<'EOF'
# Managed by StrixFold tools/usb4-rdma/usb4_rdma_ctl.sh
# thunderbolt_net claims USB4 DMA rings needed by thunderbolt_ibverbs.
blacklist thunderbolt_net
install thunderbolt_net /bin/false
# StrixFold rdma_proxy uses IBV_WR_RDMA_WRITE_WITH_IMM -> dmabuf_verbs=0 (native framed mode, 4 rails)
options thunderbolt_ibverbs roce_netdev=tbv0 dmabuf_verbs=0 lanes=2
EOF

  cat > "$MODLOAD_CONF" <<'EOF'
# Managed by StrixFold tools/usb4-rdma/usb4_rdma_ctl.sh
thunderbolt_ibverbs
EOF

  cat > "$TBV_NETDEV" <<'EOF'
[NetDev]
Name=tbv0
Kind=dummy
EOF

  cat > "$TBV_NETWORK" <<EOF
[Match]
Name=tbv0

[Network]
Address=${tbv_ip}
DHCP=no
IPv6AcceptRA=no
LinkLocalAddressing=no

[Link]
RequiredForOnline=no
EOF

  cat > "$CTRL_10G_NETWORK" <<EOF
[Match]
Name=${CTRL_IFACE}

[Network]
Address=${ctrl_ip}
DHCP=no
IPv6AcceptRA=no
LinkLocalAddressing=no

[Link]
RequiredForOnline=no
EOF
  networkctl reload 2>/dev/null || true
  networkctl reconfigure "$CTRL_IFACE" 2>/dev/null || true

  local h2h="/usr/local/sbin/gtr9-usb4-h2h"
  if [ -f "$h2h" ] && ! grep -q "thunderbolt_ibverbs" "$h2h"; then
    cp -a "$h2h" "${h2h}.bak.pre-rdma"
    sed -i 's|modprobe -r thunderbolt_net thunderbolt 2>/dev/null|modprobe -r thunderbolt_ibverbs thunderbolt_net thunderbolt 2>/dev/null|' "$h2h"
    sed -i 's|^    modprobe thunderbolt_net$|    if [ -f /etc/modprobe.d/thunderbolt-ibverbs.conf ]; then modprobe thunderbolt_ibverbs; else modprobe thunderbolt_net; fi|' "$h2h"
    sed -i 's|modprobe thunderbolt_net 2>/dev/null \|\| true|if [ -f /etc/modprobe.d/thunderbolt-ibverbs.conf ]; then modprobe thunderbolt_ibverbs 2>/dev/null \|\| true; else modprobe thunderbolt_net 2>/dev/null \|\| true; fi|' "$h2h"
    ok "Patched ${h2h} for RDMA compatibility (backup: ${h2h}.bak.pre-rdma)"
  fi
}

cmd_install() {
  local node="${1:-}"
  validate_node_arg "$node"
  require_root install "$node"
  check_llm_stopped

  local kver base pkgver rf_dir deb dkms_name dkms_ver
  kver="$(uname -r)"
  base="$(kernel_base "$kver")"
  pkgver="${base}.${RINGFIX_REV}"
  rf_dir="${OUT_DIR}/thunderbolt-ringfix-${pkgver}"
  deb="$(find "$OUT_DIR" -maxdepth 1 -name 'usb4-rdma-provider_*.deb' | head -n1 || true)"

  [ -d "$DONNER_DIR" ] || die "Missing donnerkeule source (${DONNER_DIR}). Run build + sync-node0 first."
  [ -d "$rf_dir" ] || die "Missing thunderbolt-ringfix staging (${rf_dir})."
  [ -n "$deb" ] || die "Missing usb4-rdma-provider .deb (${OUT_DIR})."

  info "=== [${node}] 1/6: Runtime packages ==="
  local rpkgs=(build-essential dkms kmod "linux-headers-${kver}" rdma-core ibverbs-utils perftest)
  local missing=()
  for p in "${rpkgs[@]}"; do
    dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" || missing+=("$p")
  done
  if [ "${#missing[@]}" -gt 0 ]; then
    apt-get update -qq
    apt-get install -y --no-install-recommends "${missing[@]}"
  fi

  info "=== [${node}] 2/6: Installing usb4-rdma-provider .deb ==="
  dpkg -i "$deb"

  info "=== [${node}] 3/6: Installing thunderbolt-ringfix (${pkgver}) DKMS ==="
  while read -r pkg; do
    [ -n "$pkg" ] && dkms remove "$pkg" --all >/dev/null || true
  done < <(dkms status 2>/dev/null | awk -F'[,:]' '$1 ~ /^thunderbolt-ringfix\// {gsub(/ /, "", $1); print $1}' | sort -u)
  rm -rf /usr/src/thunderbolt-ringfix-*
  cp -a "$rf_dir" "/usr/src/thunderbolt-ringfix-${pkgver}"
  chown -R root:root "/usr/src/thunderbolt-ringfix-${pkgver}"
  dkms add "thunderbolt-ringfix/${pkgver}"
  dkms install "thunderbolt-ringfix/${pkgver}" -k "$kver"

  info "=== [${node}] 4/6: Installing thunderbolt_ibverbs DKMS ==="
  dkms_name="$(awk -F '"' '/^PACKAGE_NAME=/ { print $2; exit }' "${DONNER_DIR}/dkms.conf")"
  dkms_ver="$(awk -F '"' '/^PACKAGE_VERSION=/ { print $2; exit }' "${DONNER_DIR}/dkms.conf")"
  dkms status "${dkms_name}/${dkms_ver}" 2>/dev/null | grep -q . && \
    dkms remove "${dkms_name}/${dkms_ver}" --all >/dev/null || true
  rm -rf "/usr/src/${dkms_name}-${dkms_ver}"
  cp -a "$DONNER_DIR" "/usr/src/${dkms_name}-${dkms_ver}"
  rm -rf "/usr/src/${dkms_name}-${dkms_ver}/.git"
  chown -R root:root "/usr/src/${dkms_name}-${dkms_ver}"
  dkms add "${dkms_name}/${dkms_ver}"
  dkms install "${dkms_name}/${dkms_ver}" -k "$kver"

  info "=== [${node}] 5/6: Configuring modprobe, tbv0, ${CTRL_IFACE}, udev, and h2h ==="
  write_modprobe_and_net "$node"

  if [ -f "$UDEV_SRC" ]; then
    cp "$UDEV_SRC" "$UDEV_DST"
    if ! grep -q 'KERNEL!="usb4_rdma\*"' "$UDEV_DST"; then
      sed -i 's/PROGRAM="rdma_rename/KERNEL!="usb4_rdma*", PROGRAM="rdma_rename/' "$UDEV_DST"
    fi
    udevadm control --reload-rules
  else
    warn "${UDEV_SRC} not found — check rdma-core installation"
  fi

  info "=== [${node}] 6/6: Updating initramfs ==="
  update-initramfs -u -k "$kver"

  ok "[${node}] USB4 RDMA installed! Reboot both nodes to activate."
}

cmd_activate() {
  local node="${1:-}"
  validate_node_arg "$node"
  require_root activate "$node"
  check_llm_stopped

  write_modprobe_and_net "$node"
  rmmod thunderbolt_ibverbs 2>/dev/null || true
  rmmod thunderbolt_net 2>/dev/null || true
  rmmod thunderbolt 2>/dev/null || true
  if [ -x /usr/local/sbin/gtr9-usb4-h2h ]; then
    /usr/local/sbin/gtr9-usb4-h2h apply --no-wait || { modprobe thunderbolt; modprobe thunderbolt_ibverbs; }
  else
    modprobe thunderbolt
    modprobe thunderbolt_ibverbs
  fi
  modprobe thunderbolt_ibverbs 2>/dev/null || true
  sleep 2
  ok "[${node}] Live RDMA activation complete."
}

cmd_update_ringfix() {
  local node="${1:-}"
  validate_node_arg "$node"
  require_root update-ringfix "$node"
  check_llm_stopped

  local kver base pkgver rf_dir
  kver="$(uname -r)"
  base="$(kernel_base "$kver")"
  pkgver="${base}.${RINGFIX_REV}"
  rf_dir="${OUT_DIR}/thunderbolt-ringfix-${pkgver}"
  [ -d "$rf_dir" ] || die "Missing thunderbolt-ringfix staging (${rf_dir})."

  while read -r pkg; do
    [ -n "$pkg" ] && dkms remove "$pkg" --all >/dev/null || true
  done < <(dkms status 2>/dev/null | awk -F'[,:]' '$1 ~ /^thunderbolt-ringfix\// {gsub(/ /, "", $1); print $1}' | sort -u)
  rm -rf /usr/src/thunderbolt-ringfix-*
  cp -a "$rf_dir" "/usr/src/thunderbolt-ringfix-${pkgver}"
  chown -R root:root "/usr/src/thunderbolt-ringfix-${pkgver}"
  dkms add "thunderbolt-ringfix/${pkgver}"
  dkms install "thunderbolt-ringfix/${pkgver}" -k "$kver"
  update-initramfs -u -k "$kver"

  rmmod thunderbolt_ibverbs 2>/dev/null || true
  rmmod thunderbolt_net 2>/dev/null || true
  rmmod thunderbolt 2>/dev/null || true
  if [ -x /usr/local/sbin/gtr9-usb4-h2h ]; then
    /usr/local/sbin/gtr9-usb4-h2h apply --no-wait || { modprobe thunderbolt; modprobe thunderbolt_ibverbs; }
  else
    modprobe thunderbolt
    modprobe thunderbolt_ibverbs
  fi
  modprobe thunderbolt_ibverbs 2>/dev/null || true
  sleep 2
  ok "[${node}] thunderbolt-ringfix ${pkgver} live-reloaded."
}

cmd_iommu_off() {
  require_root iommu-off
  cat > "$IOMMU_GRUB_CFG" <<'EOF'
# Disable AMD IOMMU for USB4-over-RDMA (donnerkeule Strix Halo recommended setting)
case " ${GRUB_CMDLINE_LINUX_DEFAULT:-} " in
  *" amd_iommu=off "*) ;;
  *) GRUB_CMDLINE_LINUX_DEFAULT="${GRUB_CMDLINE_LINUX_DEFAULT:+$GRUB_CMDLINE_LINUX_DEFAULT }amd_iommu=off" ;;
esac
EOF
  update-grub
  ok "Added ${IOMMU_GRUB_CFG} (amd_iommu=off). Reboot to apply."
}

cmd_iommu_on() {
  require_root iommu-on
  rm -f "$IOMMU_GRUB_CFG"
  update-grub
  ok "Removed ${IOMMU_GRUB_CFG} (default IOMMU restored). Reboot to apply."
}

cmd_rollback() {
  local node="${1:-}"
  validate_node_arg "$node"
  require_root rollback "$node"
  check_llm_stopped

  local kver
  kver="$(uname -r)"
  info "=== [${node}] 1/4: Restoring modprobe / tbv0 / udev / h2h ==="
  rm -f "$MODPROBE_CONF" "$MODLOAD_CONF" "$TBV_NETDEV" "$TBV_NETWORK" "$UDEV_DST"
  if [ -f /usr/local/sbin/gtr9-usb4-h2h.bak.pre-rdma ]; then
    mv -f /usr/local/sbin/gtr9-usb4-h2h.bak.pre-rdma /usr/local/sbin/gtr9-usb4-h2h
  fi
  udevadm control --reload-rules 2>/dev/null || true

  info "=== [${node}] 2/4: Removing DKMS modules & restoring stock thunderbolt.ko ==="
  if command -v dkms >/dev/null 2>&1; then
    while read -r pkg; do
      [ -n "$pkg" ] && dkms remove "$pkg" --all || true
    done < <(dkms status 2>/dev/null | awk -F'[,:]' '$1 ~ /^(thunderbolt-ibverbs|thunderbolt-ringfix)\// {gsub(/ /, "", $1); print $1}' | sort -u)
  fi
  rm -rf /usr/src/thunderbolt-ibverbs-* /usr/src/thunderbolt-ringfix-*

  info "=== [${node}] 3/4: Removing usb4-rdma-provider ==="
  if dpkg-query -W -f='${Status}' usb4-rdma-provider 2>/dev/null | grep -q "install ok installed"; then
    dpkg -r usb4-rdma-provider || true
  fi

  info "=== [${node}] 4/4: Updating initramfs ==="
  update-initramfs -u -k "$kver"

  ok "[${node}] Rollback complete! Existing thunderbolt0/1 TCP configs preserved. Reboot to restore TCP mode."
}

cmd_bench() {
  command -v ib_write_lat >/dev/null 2>&1 || die "perftest not installed (ib_write_lat missing)"
  local pair dev0 dev1 peer_ip
  pair=$(find_rdma_pair)
  read -r dev0 dev1 <<< "$pair"
  [ -n "$dev0" ] && [ -n "$dev1" ] || die "Could not find paired usb4_rdma* devices across ${NODE0_SSH} and local."
  peer_ip="${CTRL_SUBNET}.1"
  if ! ping -c1 -W1 "$peer_ip" >/dev/null 2>&1; then
    peer_ip=$(getent ahostsv4 "$NODE0_SSH" | awk 'NR==1{print $1}')
  fi
  info "RDMA bench pair: ${NODE0_SSH}:${dev0} <-> local:${dev1} (ctrl=${peer_ip}, gid=1)"

  info "=== [1/2] RDMA Write Latency (64B / 4KiB / 20KiB / 120KiB / 320KiB) ==="
  for sz in 64 4096 20480 122880 327680; do
    echo "--- size=${sz} B ---"
    ssh "$NODE0_SSH" "pkill -x ib_write_lat 2>/dev/null || true; timeout 20 ib_write_lat -d ${dev0} -x 1 -s ${sz} -n 500 -F >/dev/null 2>&1 &"
    sleep 0.6
    timeout 20 ib_write_lat -d "$dev1" -x 1 -s "$sz" -n 500 -F "$peer_ip" | tail -n 5
    ssh "$NODE0_SSH" "pkill -x ib_write_lat 2>/dev/null || true"
  done

  info "=== [2/2] RDMA Write Bandwidth (--bidir, 256KiB / 1MiB / 4MiB) ==="
  for sz in 262144 1048576 4194304; do
    echo "--- bidir size=${sz} B ---"
    ssh "$NODE0_SSH" "pkill -x ib_write_bw 2>/dev/null || true; timeout 20 ib_write_bw -d ${dev0} -x 1 -s ${sz} --bidir --report_gbits -D 3 >/dev/null 2>&1 &"
    sleep 0.8
    timeout 20 ib_write_bw -d "$dev1" -x 1 -s "$sz" --bidir --report_gbits -D 3 "$peer_ip" | tail -n 5
    ssh "$NODE0_SSH" "pkill -x ib_write_bw 2>/dev/null || true"
  done
}

case "${1:-}" in
  status)         cmd_status ;;
  build)          cmd_build ;;
  sync-node0)     cmd_sync_node0 ;;
  install)        shift; cmd_install "${1:-}" ;;
  activate)       shift; cmd_activate "${1:-}" ;;
  update-ringfix) shift; cmd_update_ringfix "${1:-}" ;;
  iommu-off)      cmd_iommu_off ;;
  iommu-on)       cmd_iommu_on ;;
  rollback)       shift; cmd_rollback "${1:-}" ;;
  bench)          cmd_bench ;;
  *)
    sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
