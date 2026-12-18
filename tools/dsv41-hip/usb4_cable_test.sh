#!/usr/bin/env bash
# usb4_cable_test.sh — Validate dual USB4 40 Gbps cables under bidirectional load (RDMA or TCP).
# Detects marginal "40Gbps" cables that downshift to 20 Gbps (10.0 Gb/s x2) or drop frames under load.
#
# Usage:
#   ./usb4_cable_test.sh [PEER_SSH_HOST] [PEER_CTRL_IP] [--seconds N] [--mode auto|rdma|tcp] [--gid N]
#
# Examples:
#   ./usb4_cable_test.sh node0-lan 10.42.0.1
#   ./usb4_cable_test.sh node0-lan 10.40.0.1 --mode tcp --seconds 5
set -euo pipefail

PEER_HOST="${1:-node0-lan}"
PEER_IP="${2:-}"
shift $(( $# >= 2 ? 2 : $# )) || true

SECONDS_PER_TEST=3
MODE="auto"
GID_INDEX=1
TCP_IPS=("10.40.0.1" "10.40.1.1")

while (( $# > 0 )); do
  case "$1" in
    --seconds|-D) SECONDS_PER_TEST="$2"; shift 2 ;;
    --mode)       MODE="$2"; shift 2 ;;
    --gid|-x)     GID_INDEX="$2"; shift 2 ;;
    --tcp-ips)    IFS=',' read -r -a TCP_IPS <<< "$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

PASS=1
warn() { echo "[WARN] $*"; }
fail() { echo "[FAIL] $*"; PASS=0; }
ok()   { echo "[ OK ] $*"; }

run_peer() {
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$PEER_HOST" "$@"
}

check_usb4_links() {
  local label="$1"
  echo "=== USB4 Negotiated Link Speeds ($label) ==="
  local host cmd out
  cmd='found=0; for d in /sys/bus/thunderbolt/devices/*-*; do
    [ -f "$d/rx_speed" ] || continue
    found=1
    rx=$(cat "$d/rx_speed" 2>/dev/null || echo "?")
    rxl=$(cat "$d/rx_lanes" 2>/dev/null || echo "?")
    tx=$(cat "$d/tx_speed" 2>/dev/null || echo "?")
    txl=$(cat "$d/tx_lanes" 2>/dev/null || echo "?")
    printf "%s|%s|%s|%s|%s\n" "$(basename "$d")" "$rx" "$rxl" "$tx" "$txl"
  done
  if [ "$found" = 0 ]; then echo "NONE"; fi'

  for host in local "$PEER_HOST"; do
    echo "  [$host]"
    if [ "$host" = local ]; then
      out=$(bash -c "$cmd")
    else
      out=$(run_peer "$cmd")
    fi
    if [ "$out" = "NONE" ]; then
      fail "$host: no USB4 xdomain links detected"
      continue
    fi
    local nlinks=0
    while IFS='|' read -r dev rx rxl tx txl; do
      [ -z "$dev" ] && continue
      nlinks=$((nlinks + 1))
      printf "    %-6s rx=%-10s x%s | tx=%-10s x%s" "$dev" "$rx" "$rxl" "$tx" "$txl"
      if [ "$rx" = "20.0 Gb/s" ] && [ "$rxl" = "2" ] && [ "$tx" = "20.0 Gb/s" ] && [ "$txl" = "2" ]; then
        echo "  [40G OK]"
      else
        echo "  [DOWNGRADED!]"
        fail "$host $dev negotiated $rx x$rxl / $tx x$txl (expected 20.0 Gb/s x2)"
      fi
    done <<< "$out"
    if (( nlinks < 2 )); then
      warn "$host: only $nlinks USB4 link(s) connected (single-cable test)"
    fi
  done
}

detect_mode() {
  if [ "$MODE" != "auto" ]; then
    echo "$MODE"
    return
  fi
  if ls /sys/class/infiniband/usb4_rdma* >/dev/null 2>&1; then
    echo "rdma"
  elif ip link show thunderbolt0 >/dev/null 2>&1; then
    echo "tcp"
  else
    echo "none"
  fi
}

snapshot_rdma_lost() {
  local host="$1"
  local cmd='for d in /sys/class/infiniband/usb4_rdma*; do
    [ -e "$d" ] || continue
    printf "%s %s %s %s\n" "$(basename "$d")" \
      "$(cat "$d/ports/1/hw_counters/rx_lost_frames" 2>/dev/null || echo 0)" \
      "$(cat "$d/ports/1/hw_counters/rx_bytes" 2>/dev/null || echo 0)" \
      "$(cat "$d/ports/1/hw_counters/tx_bytes" 2>/dev/null || echo 0)"
  done'
  if [ "$host" = local ]; then bash -c "$cmd"; else run_peer "$cmd"; fi
}

find_rdma_pair() {
  # Pair local & peer usb4_rdma lane=0 devices on the same physical cable via node_desc UUIDs.
  local peer_desc local_desc
  peer_desc=$(run_peer 'for d in /sys/class/infiniband/usb4_rdma*; do [ -e "$d" ] && echo "$(basename "$d") $(cat "$d/node_desc")"; done')
  local_desc=$(for d in /sys/class/infiniband/usb4_rdma*; do [ -e "$d" ] && echo "$(basename "$d") $(cat "$d/node_desc")"; done)
  python3 - "$peer_desc" "$local_desc" <<'EOF'
import sys, re
def parse(txt):
    out = []
    for line in txt.splitlines():
        m = re.match(r'(\S+)\s+tbv\s+l=(\S+)\s+r=(\S+)\s+lane=(\d+)', line.strip())
        if m:
            out.append((m.group(1), m.group(2), m.group(3), int(m.group(4))))
    return out
peer = parse(sys.argv[1])
loc  = parse(sys.argv[2])
for pd, pl, pr, plane in peer:
    if plane != 0:
        continue
    for ld, ll, lr, llane in loc:
        if llane == 0 and pl == lr and pr == ll:
            print(f"{pd} {ld}")
            sys.exit(0)
if peer and loc:
    print(f"{peer[0][0]} {loc[0][0]}")
EOF
}

test_rdma() {
  command -v ib_write_bw >/dev/null || { fail "ib_write_bw not installed (sudo apt install perftest)"; return; }
  if [ -z "$PEER_IP" ]; then
    PEER_IP=$(getent ahostsv4 "$PEER_HOST" | awk 'NR==1{print $1}')
  fi
  local pair peer_dev loc_dev
  pair=$(find_rdma_pair)
  read -r peer_dev loc_dev <<< "$pair"
  echo "=== RDMA Bidirectional Cable Stress ($PEER_HOST:$peer_dev <-> local:$loc_dev, ctrl=$PEER_IP, gid=$GID_INDEX) ==="

  local pre_loc pre_peer post_loc post_peer
  pre_loc=$(snapshot_rdma_lost local)
  pre_peer=$(snapshot_rdma_lost "$PEER_HOST")

  run_one_bw() {
    local label="$1"; shift
    echo "--- $label ---"
    run_peer "timeout $((SECONDS_PER_TEST + 12)) ib_write_bw -d $peer_dev -x $GID_INDEX $* --report_gbits >/tmp/usb4_cable_test_s.log 2>&1 &"
    sleep 0.8
    local res rc=0
    res=$(timeout $((SECONDS_PER_TEST + 12)) ib_write_bw -d "$loc_dev" -x "$GID_INDEX" $* --report_gbits "$PEER_IP" 2>&1) || rc=$?
    run_peer "pkill -x ib_write_bw 2>/dev/null || true"
    echo "$res" | grep -E "^\s*[0-9]+|BW average|Failed|Completion with error" || echo "$res" | tail -n 5
    if (( rc != 0 )) || echo "$res" | grep -qE "Failed|Completion with error"; then
      fail "RDMA $label failed (possible marginal cable / frame drops)"
    fi
    sleep 0.5
  }

  run_one_bw "4 MiB UNIDIR" -s 4194304 -D "$SECONDS_PER_TEST"
  run_one_bw "4 MiB BIDIR"  -s 4194304 -D "$SECONDS_PER_TEST" -b
  run_one_bw "1 MiB BIDIR"  -s 1048576 -D "$SECONDS_PER_TEST" -b
  run_one_bw "256K BIDIR"   -s 262144  -D "$SECONDS_PER_TEST" -b

  post_loc=$(snapshot_rdma_lost local)
  post_peer=$(snapshot_rdma_lost "$PEER_HOST")

  echo "=== Per-Rail Frame Loss Delta (rx_lost_frames) ==="
  if ! python3 - "$pre_loc" "$post_loc" "$pre_peer" "$post_peer" "$PEER_HOST" <<'EOF'
import sys
def parse(s):
    d = {}
    for line in s.splitlines():
        p = line.split()
        if len(p) == 4:
            d[p[0]] = (int(p[1]), int(p[2]), int(p[3]))
    return d
bad = 0
for label, a_s, b_s in [("local", sys.argv[1], sys.argv[2]), (sys.argv[5], sys.argv[3], sys.argv[4])]:
    a, b = parse(a_s), parse(b_s)
    print(f"  [{label}]")
    for dev in sorted(b):
        l0, r0, t0 = a.get(dev, (0, 0, 0))
        l1, r1, t1 = b[dev]
        dl, dr, dt = l1 - l0, (r1 - r0) / 1e9, (t1 - t0) / 1e9
        tag = "OK" if dl == 0 else "FRAME LOSS!"
        print(f"    {dev:10s} rx=+{dr:5.2f} GB  tx=+{dt:5.2f} GB  lost=+{dl}  [{tag}]")
        if dl > 0:
            bad += 1
sys.exit(1 if bad else 0)
EOF
  then
    fail "RDMA frame loss detected on one or more rails (check which cable owns the failing usb4_rdma* device via node_desc)"
  else
    ok "0 lost frames across all RDMA rails on both nodes"
  fi
}

snapshot_tcp_errs() {
  local host="$1"
  local cmd='for iface in thunderbolt0 thunderbolt1; do
    [ -d "/sys/class/net/$iface/statistics" ] || continue
    printf "%s %s %s %s %s\n" "$iface" \
      "$(cat /sys/class/net/$iface/statistics/rx_errors)" \
      "$(cat /sys/class/net/$iface/statistics/rx_dropped)" \
      "$(cat /sys/class/net/$iface/statistics/tx_errors)" \
      "$(cat /sys/class/net/$iface/statistics/tx_dropped)"
  done'
  if [ "$host" = local ]; then bash -c "$cmd"; else run_peer "$cmd"; fi
}

test_tcp() {
  command -v iperf3 >/dev/null || { warn "iperf3 not installed — skipping TCP load test (sudo apt install iperf3)"; return; }
  echo "=== TCP Dual-Link Bidirectional Cable Stress (iperf3, ${SECONDS_PER_TEST}s) ==="
  local pre_loc pre_peer post_loc post_peer
  pre_loc=$(snapshot_tcp_errs local)
  pre_peer=$(snapshot_tcp_errs "$PEER_HOST")

  local port=5291
  for ip in "${TCP_IPS[@]}"; do
    echo "--- Link $ip (bidir -P 4) ---"
    run_peer "timeout $((SECONDS_PER_TEST + 10)) iperf3 -s -1 -p $port >/dev/null 2>&1 &"
    sleep 0.5
    timeout $((SECONDS_PER_TEST + 10)) iperf3 -c "$ip" -p "$port" --bidir -P 4 -t "$SECONDS_PER_TEST" \
      | grep -E "SUM.*(sender|receiver)" || fail "iperf3 failed on $ip"
    port=$((port + 1))
  done

  post_loc=$(snapshot_tcp_errs local)
  post_peer=$(snapshot_tcp_errs "$PEER_HOST")
  echo "=== TCP Interface Error/Drop Delta ==="
  if ! python3 - "$pre_loc" "$post_loc" "$pre_peer" "$post_peer" "$PEER_HOST" <<'EOF'
import sys
def parse(s):
    return {p[0]: tuple(map(int, p[1:])) for p in (l.split() for l in s.splitlines()) if len(p) == 5}
bad = 0
for label, a_s, b_s in [("local", sys.argv[1], sys.argv[2]), (sys.argv[5], sys.argv[3], sys.argv[4])]:
    a, b = parse(a_s), parse(b_s)
    print(f"  [{label}]")
    for iface in sorted(b):
        d = [b[iface][i] - a.get(iface, (0,0,0,0))[i] for i in range(4)]
        tag = "OK" if sum(d) == 0 else "ERRORS/DROPS!"
        print(f"    {iface:14s} rx_err=+{d[0]} rx_drop=+{d[1]} tx_err=+{d[2]} tx_drop=+{d[3]}  [{tag}]")
        if sum(d) > 0:
            bad += 1
sys.exit(1 if bad else 0)
EOF
  then
    fail "TCP interface errors/drops detected"
  else
    ok "0 TCP interface errors/drops on both nodes"
  fi
}

check_usb4_links "BEFORE load"
ACTIVE_MODE=$(detect_mode)
echo "=== Detected transport mode: $ACTIVE_MODE ==="
case "$ACTIVE_MODE" in
  rdma) test_rdma ;;
  tcp)  test_tcp ;;
  *)    warn "Neither usb4_rdma* nor thunderbolt0 found; checked physical links only." ;;
esac
check_usb4_links "AFTER load"

echo "========================================"
if (( PASS == 1 )); then
  echo "RESULT: PASS — Dual USB4 40 Gbps links healthy with 0 frame/packet loss."
  exit 0
else
  echo "RESULT: FAIL — Inspect degraded links or failing rails above."
  exit 1
fi
