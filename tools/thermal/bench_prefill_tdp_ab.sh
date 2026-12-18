#!/usr/bin/env bash
# bench_prefill_tdp_ab.sh — Hardware-gated 2-node GTR9 Pro 120W vs 140W Prefill A/B benchmark.
#
# Safety guarantees:
#   1. Enforces hw_guard.sh (AZW / GTR Pro, Fam26/Mod112, PCI 1022:1507) on BOTH node1 and node0.
#   2. Pre-verifies sudo credentials on BOTH nodes before making any change.
#   3. Verifies node0's RyzenAdj & it87 response before running the boosted leg.
#   4. Unconditionally restores 120W TDP + IT8613E BIOS SmartGuardian auto (pwm=70 -> enable=2)
#      on BOTH nodes via EXIT trap, even on Ctrl-C or error.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
source "${SCRIPT_DIR}/hw_guard.sh"

NODE0_SSH="node0-lan"
RYZENADJ="/home/ubuntu/ai/thermal/RyzenAdj/build/ryzenadj"
IT87_KO="/home/ubuntu/ai/thermal/it87/it87.ko"
CORPUS="/home/ubuntu/.gemini/antigravity-cli/brain/86b4b408-eca9-4c93-9ff7-454952dc51e8/scratch/real_code_corpus.txt"
OUT_LOG="/home/ubuntu/ai/thermal/prefill_tdp_140w_ab.log"
FAN_PWM="${FAN_PWM:-170}"   # ~67% safe active cooling during 140W test
BOOST_MW="${BOOST_MW:-140000}"

PW1=""
PW0=""
BOOSTED_1=0
BOOSTED_0=0

restore_all() {
  echo ""
  echo "[RESTORE] 양쪽 노드 120W + BIOS 자동 팬(pwm=70 → en=2) 복원 중..."
  if [ "$BOOSTED_1" -eq 1 ]; then
    local cmd1="
      '$RYZENADJ' --stapm-limit=120000 --fast-limit=120000 --slow-limit=120000 --tctl-temp=90 >/dev/null 2>&1 || true
      for d in /sys/class/hwmon/hwmon*; do
        if [ \"\$(cat \"\$d/name\" 2>/dev/null)\" = 'it8613' ]; then
          sp=\$(cat \"\$d/pwm2_auto_start\" 2>/dev/null || echo 70)
          [ \"\$sp\" -ge 50 ] && [ \"\$sp\" -le 120 ] 2>/dev/null || sp=70
          echo 1 > \"\$d/pwm2_enable\" 2>/dev/null || true
          echo 1 > \"\$d/pwm3_enable\" 2>/dev/null || true
          echo \"\$sp\" > \"\$d/pwm2\" 2>/dev/null || true
          echo \"\$sp\" > \"\$d/pwm3\" 2>/dev/null || true
          echo 2 > \"\$d/pwm2_enable\" 2>/dev/null || true
          echo 2 > \"\$d/pwm3_enable\" 2>/dev/null || true
        fi
      done
    "
    printf '%s\n' "$PW1" | sudo -S bash -c "$cmd1" 2>/dev/null || true
    echo "[ OK ] node1 120W + BIOS 자동 팬 복원 완료"
  fi
  if [ "$BOOSTED_0" -eq 1 ]; then
    local cmd0="
      '$RYZENADJ' --stapm-limit=120000 --fast-limit=120000 --slow-limit=120000 --tctl-temp=90 >/dev/null 2>&1 || true
      for d in /sys/class/hwmon/hwmon*; do
        if [ \"\$(cat \"\$d/name\" 2>/dev/null)\" = 'it8613' ]; then
          sp=\$(cat \"\$d/pwm2_auto_start\" 2>/dev/null || echo 70)
          [ \"\$sp\" -ge 50 ] && [ \"\$sp\" -le 120 ] 2>/dev/null || sp=70
          echo 1 > \"\$d/pwm2_enable\" 2>/dev/null || true
          echo 1 > \"\$d/pwm3_enable\" 2>/dev/null || true
          echo \"\$sp\" > \"\$d/pwm2\" 2>/dev/null || true
          echo \"\$sp\" > \"\$d/pwm3\" 2>/dev/null || true
          echo 2 > \"\$d/pwm2_enable\" 2>/dev/null || true
          echo 2 > \"\$d/pwm3_enable\" 2>/dev/null || true
        fi
      done
    "
    printf '%s\n' "$PW0" | ssh -o BatchMode=yes "$NODE0_SSH" "sudo -S bash -c $(printf '%q' "$cmd0")" 2>/dev/null || true
    echo "[ OK ] node0 120W + BIOS 자동 팬 복원 완료"
  fi
  ssh -o BatchMode=yes "$NODE0_SSH" "rm -f /tmp/.p9_corpus.txt" 2>/dev/null || true
  PW1=""; PW0=""; unset PW1 PW0 2>/dev/null || true
}
trap restore_all EXIT

echo "============================================================"
echo " [1] 양쪽 노드 하드웨어 가드 검증 (Beelink GTR9 Pro 전용)"
echo "============================================================"
check_gtr9_pro_hw
ssh -o BatchMode=yes "$NODE0_SSH" "bash -s" < <(cat "${SCRIPT_DIR}/hw_guard.sh"; echo "check_gtr9_pro_hw")

[ -x "$RYZENADJ" ] || { echo "ERR: $RYZENADJ 없음"; exit 1; }
[ -f "$IT87_KO" ] || { echo "ERR: $IT87_KO 없음"; exit 1; }
[ -f "$CORPUS" ] || { echo "ERR: $CORPUS 없음"; exit 1; }

# Sync ryzenadj & it87.ko to node0 (same Linux 7.0.0-48-generic kernel)
ssh -o BatchMode=yes "$NODE0_SSH" "mkdir -p /home/ubuntu/ai/thermal/RyzenAdj/build /home/ubuntu/ai/thermal/it87"
scp -q "$RYZENADJ" "${NODE0_SSH}:${RYZENADJ}"
scp -q "$IT87_KO" "${NODE0_SSH}:${IT87_KO}"
scp -q "$CORPUS" "${NODE0_SSH}:/tmp/.p9_corpus.txt"

MODEL=$(ssh -o BatchMode=yes "$NODE0_SSH" "curl -sS http://127.0.0.1:18080/v1/models" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['data'][0]['id'])")
echo "[INFO] 활성 LLM 모델: ${MODEL}"

echo ""
echo "============================================================"
echo " [2] 양쪽 노드 sudo 인증 (1회 입력)"
echo "============================================================"
read -r -s -p "[sudo] 비밀번호 입력 (node0·node1 공용): " PW1
echo ""
printf '%s\n' "$PW1" | sudo -S -v 2>/dev/null || { echo "ERR: node1 sudo 실패"; exit 1; }
if printf '%s\n' "$PW1" | ssh -o BatchMode=yes "$NODE0_SSH" "sudo -S -v" 2>/dev/null; then
  PW0="$PW1"
else
  read -r -s -p "[sudo] node0 비밀번호 별도 입력: " PW0
  echo ""
  printf '%s\n' "$PW0" | ssh -o BatchMode=yes "$NODE0_SSH" "sudo -S -v" 2>/dev/null || { echo "ERR: node0 sudo 실패"; exit 1; }
fi
echo "[ OK ] 양쪽 노드 sudo 인증 완료"

echo ""
echo "============================================================"
echo " [3] node0 (BIOS GTRPR09) RyzenAdj + it87 사전 확인"
echo "============================================================"
probe0="
  '$RYZENADJ' -i 2>&1 | grep -E 'CPU Family|SMU BIOS|PM Table|STAPM LIMIT|PPT LIMIT FAST|PPT LIMIT SLOW|THM LIMIT CORE'
  modprobe hwmon-vid 2>/dev/null || true
  lsmod | grep -qw it87 || insmod '$IT87_KO' 2>&1 || true
  for d in /sys/class/hwmon/hwmon*; do
    if [ \"\$(cat \"\$d/name\" 2>/dev/null)\" = 'it8613' ]; then
      echo \"node0 it8613: hw=\$d fan2=\$(cat \"\$d/fan2_input\") pwm2=\$(cat \"\$d/pwm2\") en=\$(cat \"\$d/pwm2_enable\")\"
    fi
  done
"
printf '%s\n' "$PW0" | ssh -o BatchMode=yes "$NODE0_SSH" "sudo -S bash -c $(printf '%q' "$probe0")"

echo ""
echo "============================================================"
echo " [4] 양쪽 노드 140W 부스트 + 안전 팬 PWM=${FAN_PWM} (~67%) 적용"
echo "============================================================"
apply_boost="
  modprobe hwmon-vid 2>/dev/null || true
  lsmod | grep -qw it87 || insmod '$IT87_KO' 2>/dev/null || true
  for d in /sys/class/hwmon/hwmon*; do
    if [ \"\$(cat \"\$d/name\" 2>/dev/null)\" = 'it8613' ]; then
      echo 1 > \"\$d/pwm2_enable\"
      echo 1 > \"\$d/pwm3_enable\"
      echo '$FAN_PWM' > \"\$d/pwm2\"
      echo '$FAN_PWM' > \"\$d/pwm3\"
    fi
  done
  '$RYZENADJ' --stapm-limit=$BOOST_MW --fast-limit=$BOOST_MW --slow-limit=$BOOST_MW --tctl-temp=88
  '$RYZENADJ' -i 2>&1 | grep -E 'STAPM LIMIT|PPT LIMIT FAST|PPT LIMIT SLOW|THM LIMIT CORE'
"
echo "--- node1 ---"
BOOSTED_1=1
printf '%s\n' "$PW1" | sudo -S bash -c "$apply_boost"
echo "--- node0 ---"
BOOSTED_0=1
printf '%s\n' "$PW0" | ssh -o BatchMode=yes "$NODE0_SSH" "sudo -S bash -c $(printf '%q' "$apply_boost")"
sleep 2

echo ""
echo "============================================================"
echo " [5] 140W 부스트 콜드 프리필 실측 (14K / 30K / 97K, 1Hz 텔레메트리)"
echo "============================================================"
python3 -u - "$MODEL" <<'PY' | tee "$OUT_LOG"
import glob, json, subprocess, sys, threading, time, uuid

MODEL = sys.argv[1]
stop_evt = threading.Event()
samples = []

def read_it8613_fan():
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(f"{d}/name").read().strip() == "it8613":
                return int(open(f"{d}/fan2_input").read())
        except Exception:
            pass
    return -1

def sample_once():
    try:
        p1 = int(open(glob.glob("/sys/class/drm/card0/device/hwmon/hwmon*/power1_average")[0]).read()) / 1e6
        t1 = int(open(glob.glob("/sys/class/drm/card0/device/hwmon/hwmon*/temp1_input")[0]).read()) / 1000.0
        b1 = int(open("/sys/class/drm/card0/device/gpu_busy_percent").read())
        s1 = [l for l in open("/sys/class/drm/card0/device/pp_dpm_sclk") if "*" in l][0].strip()
        f1 = read_it8613_fan()
    except Exception:
        p1, t1, b1, s1, f1 = 0.0, 0.0, 0, "?", -1
    try:
        out = subprocess.check_output(
            ["ssh", "-o", "ConnectTimeout=2", "node0-lan",
             "cat /sys/class/drm/card0/device/hwmon/hwmon*/power1_average /sys/class/drm/card0/device/hwmon/hwmon*/temp1_input /sys/class/drm/card0/device/gpu_busy_percent; grep '\\*' /sys/class/drm/card0/device/pp_dpm_sclk; for d in /sys/class/hwmon/hwmon*; do [ \"$(cat $d/name 2>/dev/null)\" = it8613 ] && cat $d/fan2_input && break; done; true"],
            text=True, timeout=3
        ).splitlines()
        p0 = int(out[0]) / 1e6
        t0 = int(out[1]) / 1000.0
        b0 = int(out[2])
        s0 = out[3].strip()
        f0 = int(out[4]) if len(out) > 4 else -1
    except Exception:
        p0, t0, b0, s0, f0 = 0.0, 0.0, 0, "?", -1
    return (p0, t0, b0, s0, f0, p1, t1, b1, s1, f1)

def monitor():
    while not stop_evt.is_set():
        samples.append(sample_once())
        stop_evt.wait(1.0)

nonce = uuid.uuid4().hex[:8]
for target, nchar in [(10240, 42000), (20480, 84000), (65536, 268000)]:
    samples.clear()
    stop_evt.clear()
    th = threading.Thread(target=monitor, daemon=True)
    th.start()
    cmd = f'''python3 -u - <<'EOF'
import json, time, urllib.request
corpus = open('/tmp/.p9_corpus.txt', errors='replace').read()
p = f'[tdp-140w-{nonce}-{target}]\\n' + corpus[:{nchar}] + '\\nReply OK.'
body = json.dumps({{"model":"{MODEL}","messages":[{{"role":"user","content":p}}],"max_tokens":4,"temperature":0,"draft":False,"stream":True,"stream_options":{{"include_usage":True}},"chat_template_kwargs":{{"enable_thinking":False}}}}).encode()
req = urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions', data=body, headers={{'Content-Type':'application/json'}})
t0 = time.monotonic(); meta={{}}; usage={{}}
with urllib.request.urlopen(req, timeout=300) as r:
    for l in r:
        s = l.decode('utf-8','replace').strip()
        if s.startswith('data: ') and s != 'data: [DONE]':
            o = json.loads(s[6:])
            if 'tensorfold' in o: meta = o['tensorfold']
            if 'usage' in o: usage = o['usage']
ptok = usage.get('prompt_tokens',0); cached=(usage.get('prompt_tokens_details') or {{}}).get('cached_tokens',0)
ps = meta.get('prefill_seconds',0.0)
print(json.dumps({{"ptok":ptok,"cached":cached,"prefill_s":round(ps,3),"pp":round(ptok/ps,1) if ps else 0,"wall_s":round(time.monotonic()-t0,3),"sha":meta.get("token_sha","")}}))
EOF'''
    res = subprocess.check_output(["ssh", "node0-lan", cmd], text=True).strip()
    stop_evt.set()
    th.join(timeout=3)
    busy = [s for s in samples if s[2] >= 50 or s[7] >= 50]
    if busy:
        p0_avg = sum(s[0] for s in busy)/len(busy); p0_max = max(s[0] for s in busy); t0_max = max(s[1] for s in busy); f0_max = max(s[4] for s in busy)
        p1_avg = sum(s[5] for s in busy)/len(busy); p1_max = max(s[5] for s in busy); t1_max = max(s[6] for s in busy); f1_max = max(s[9] for s in busy)
        tel = f"node0(avg={p0_avg:.1f}W max={p0_max:.1f}W Tmax={t0_max:.1f}C clk={busy[-1][3]} fan={f0_max}RPM) | node1(avg={p1_avg:.1f}W max={p1_max:.1f}W Tmax={t1_max:.1f}C clk={busy[-1][8]} fan={f1_max}RPM)"
    else:
        tel = f"samples={len(samples)}"
    print(f"BOOST_140W target={target:5d}: {res} | {tel}", flush=True)
PY
echo "[ OK ] 로그 저장: ${OUT_LOG}"
