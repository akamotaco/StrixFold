# DeepSeek-V4.1-Flash-1214 (FITQ 3.0 bpw) Setup Guide

This repository runs **DeepSeek-V4.1-Flash-1214** exclusively from the standalone **FITQ 1.0 (`t3` 3.0 bpw)** checkpoint:

- **Quantized Model**: [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)
  - Base checkpoint: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
  - Quantizer: [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) `v1.0.5`
  - Single self-contained file: `model.fitq` (**439.75 GiB** / 472.17 GB, SHA-256 `29d25450320eec702b5e39d417ff70cceb3676acf827a3e984d9eb8d7b288dc4`)
  - Includes all routed MoE (`t3`), attention (`t4`), LM head (`plain8`), Engram (`int8row`), shared experts/norms (`exact`), vision tower, and MTP DSpark layers — **no separate Engram or official MXFP4 repo download is required**.

For the optional zero-overhead uncensored overlay (`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`), see [UNCENSORED.md](UNCENSORED.md).

---

## 1. Download & Verify `model.fitq`

Download on `node1` (the build/prep box):

```bash
hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw \
    --local-dir ~/ai/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw
cd ~/ai/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw
sha256sum -c model.fitq.sha256
```

Expected SHA-256:
```text
29d25450320eec702b5e39d417ff70cceb3676acf827a3e984d9eb8d7b288dc4  model.fitq
```

---

## 2. Build Native FITQ Engine & Triton Kit (`node1`)

```bash
# Build the Triton AOT kit once (if ~/tfp/tri/kit/gfx1151 does not exist yet)
tools/dsv41-hip/tri/build_kit.sh

# Build native HIP binaries + FITQ/FP8/dense/glue/aux + Triton kit
tools/dsv41-hip/zig_build.sh native-hip -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151 -Doptimize=ReleaseFast
```

---

## 3. Convert `model.fitq` to TP2 Rank Caches & Engram

Compile [`tools/dsv41-hip/prepare_fitq_inputs.cpp`](../tools/dsv41-hip/prepare_fitq_inputs.cpp) and convert `model.fitq` into `rank0` and `rank1` bundles (`~100.4 GiB` per rank, Pure TP=2 `t3` MoE + `t4` attention + `plain8` head + native FP8 DSpark):

```bash
g++ -O3 -std=c++20 -pthread tools/dsv41-hip/prepare_fitq_inputs.cpp -o /tmp/prepare_fitq_inputs

BUNDLE=~/models/tf-port/fitq-1214
MODEL=~/ai/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw

# Generate rank0 + rank1 caches and Engram manifest
/tmp/prepare_fitq_inputs "$MODEL" "$BUNDLE"
```

Generate the token map and 524K / 1M RoPE tables:

```bash
python3 tools/dsv41-zig/inputs/make_token_map.py "$MODEL" "$BUNDLE/dsv41_token_map.json"
python3 tools/dsv41-zig/kit/make_rope.py "$MODEL" "$BUNDLE/ds-kit" 524352
```

> Use `524352` rows for `CONTEXT=524288`, or `1048640` rows for `CONTEXT=1048576` (`CONTEXT <= rows - 49`).

---

## 4. Extract Multimodal Vision Sidecar (Optional, for `MODALITIES=text_image`)

Extract the HIP ViT tower (`vision/`) and routing bias tensor (`ds-kit/vision/gate_bias_vl.safetensors`) directly from `model.fitq`:

```bash
python3 tools/dsv41-hip/extract_fitq_vision.py \
    --fitq "$MODEL/model.fitq" \
    --out-vision "$BUNDLE/vision" \
    --out-bias "$BUNDLE/ds-kit/vision/gate_bias_vl.safetensors"
```

Note the printed SHA-256 of `gate_bias_vl.safetensors` for `VISION_BIAS_SHA256` in your `.conf`. Install Pillow on `node0` (`sudo apt install python3-pil`) so JPEG/WebP/BMP uploads decode alongside PNG.

---

## 5. Sync to `node0` & Deploy

Sync `rank0`, `model`, `ds-kit`, `vision`, `engram`, and `dsv41_token_map.json` to `node0` over USB4:

```bash
rsync -a --exclude rank1/ "$BUNDLE/" node0:models/tf-port/fitq-1214/

C=$(git rev-parse HEAD)
tools/dsv41-hip/deploy_rank0.sh --native zig-out/native-hip --bin-commit "$C" --ds-kit "$BUNDLE/ds-kit"
tools/dsv41-hip/deploy_rank0.sh --host local --native zig-out/native-hip --bin-commit "$C" --ds-kit "$BUNDLE/ds-kit"
```

---

## 6. Recommended Production `serve.conf` Settings (524K / 1M Pool / 4 Streams / Agents)

On Linux 7.0+, make sure **`kho=off`** is active in GRUB on both nodes (`CmaFree: 0 kB` in `/proc/meminfo`) to avoid ~13.3 GiB of hidden CMA reservations.

Key settings verified for 2 × 128 GB Strix Halo coding-agent workloads (`pi agent`, OpenCode, etc.):

```bash
CONTEXT=524288
POOL=1048576
STREAMS=4
PARALLEL=4
ROUND_ROWS=16
DRAFTS=1
PREFILL_SPLIT=256
MODALITIES=text_image
MAX_IMAGES=128
MAX_IMAGE_TOKENS=65536
MEMORY_LIMIT_GB=111
MEMORY_RESERVE_GIB=7
PEAK_GIB=108
HC_INLINE=1
ENGRAM_AIO=1
L2_PREFETCH=1

# Agent-safe sampling (prevents greedy repeat loops; keeps DSpark acceptance high)
TEMPERATURE=0.6
MAX_TOKENS=65536
TOP_K_MAX=56
SEED_RANDOM=1
DRAFT_TEMPERATURE=1.0
LOOP_GUARD=1
SSE_KEEPALIVE=15

# Persistent prefix cache
PROMPT_CACHE_GIB=0.5
PROMPT_DISK_GIB=64
PROMPT_DISK_FLOOR_GIB=32
PROMPT_DISK_QUEUE_MIB=512
PROMPT_DISK_MIN_TOKENS=8192
```

- **Profile shortcuts in `llm.sh`**:
  - `524k` *(default above)*: `524K` ctx / `1M` pool / `0.5G` GPU cache / `LIMIT=111G, RESERVE=7G`
  - `1m`: `1,046,528` ctx / `2M` pool / `0.5G` GPU cache / `LIMIT=113G, RESERVE=6G` (needs `1048640`-row RoPE table)
  - `wide`: `524K` ctx / `2M` pool / `1.0G` GPU cache / `LIMIT=113G, RESERVE=6G` (3–4 concurrent sessions)
- **Why `TEMPERATURE=0.6` + `TOP_K_MAX=56` + `SEED_RANDOM=1` + `DRAFT_TEMPERATURE=1.0`?**
  See [AGENTS.md](AGENTS.md): greedy decoding (`TEMPERATURE=0`) can trigger post-thinking coding/tool-call loops, while `TOP_K_MAX=56` ensures standard OpenAI clients omitting `top_k` auto-default to `20` instead of receiving `HTTP 400`, and `DRAFT_TEMPERATURE=1.0` recovers speculative acceptance (~77% under concurrent load) without altering output tokens.

### 6.1 API-Key HTTP / HTTPS Proxy Setup on `node0` (Once)

Run once from `node1` to install the API-Key reverse proxy (`HTTP :8080` + `TLS 1.3 HTTPS :8443` → `127.0.0.1:18080`) on `node0`:

```bash
# 1. Generate a strong API key and copy it to both node1 and node0
mkdir -p ~/.config/strixfold
[ -s ~/.config/strixfold/api_key ] || python3 -c "import secrets; print('sk-sf-' + secrets.token_urlsafe(32))" > ~/.config/strixfold/api_key
chmod 600 ~/.config/strixfold/api_key
ssh node0-lan "mkdir -p ~/.config/strixfold ~/tfp/bin ~/tfp/tls ~/.config/systemd/user"
scp ~/.config/strixfold/api_key node0-lan:~/.config/strixfold/api_key
scp tools/dsv41-hip/strixfold_https_proxy.py node0-lan:~/tfp/bin/

# 2. Generate a local CA + server certificate (re-signable later via ~/set_node0_ip.sh)
mkdir -p ~/ai/serving
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -subj "/CN=StrixFold-Local-CA" \
    -keyout ~/ai/serving/ca.key -out ~/ai/serving/ca.crt
NODE0_IP=$(ssh -G node0-lan | awk '/^hostname / {print $2; exit}')
openssl req -newkey rsa:2048 -nodes -subj "/CN=${NODE0_IP}" \
    -keyout /tmp/server.key -out /tmp/server.csr
openssl x509 -req -in /tmp/server.csr -CA ~/ai/serving/ca.crt -CAkey ~/ai/serving/ca.key -CAcreateserial \
    -out /tmp/server.crt -days 825 -extfile <(printf "subjectAltName=IP:%s,IP:127.0.0.1,IP:10.42.0.1\n" "$NODE0_IP")
scp /tmp/server.crt /tmp/server.key node0-lan:~/tfp/tls/ && rm -f /tmp/server.crt /tmp/server.key /tmp/server.csr

# 3. Install & start systemd user service on node0 (requires Linger=yes on node0!)
ssh node0-lan 'cat > ~/.config/systemd/user/strixfold-https-proxy.service <<EOF
[Unit]
Description=StrixFold API Key Reverse Proxy (HTTP 8080 + HTTPS 8443 -> 127.0.0.1:18080)
After=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 %h/tfp/bin/strixfold_https_proxy.py --listen-host 0.0.0.0 --listen-port 8443 --http-port 8080 --upstream-host 127.0.0.1 --upstream-port 18080 --cert %h/tfp/tls/server.crt --key %h/tfp/tls/server.key --api-key-file %h/.config/strixfold/api_key
Restart=always
RestartSec=2

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload && systemctl --user enable --now strixfold-https-proxy.service'
```

Now launch/manage the cluster from `node1` with [`tools/dsv41-hip/llm.sh`](../tools/dsv41-hip/llm.sh) (`~/llm.sh`).

---

## 7. Measured Results (2 × Beelink GTR9 Pro, Phase 9C `kit 1baff6f45b41`, FITQ 3.0 bpw)

| Benchmark / Scenario | Option 1: Dual USB4 TCP *(120W)* | Option 2+: 80G USB4-over-RDMA (`amd_iommu=off`, 120W / **`140W` Boost**) |
| --- | ---: | ---: |
| Pure AR decode (`R=1`, `0K` / `128K` ctx) | `32.5–33.0 tok/s` | **`35.11 tok/s`** (`0K`, `140W`: `35.19`) / **`33.54 tok/s`** (`128K`, `29.8 ms`, `+0.51 ms` from `2K`) |
| Code decode (`DRAFTS=1`, 400t, greedy) | **83.36 tok/s** | **86.43 tok/s** (`140W`: **86.70 tok/s**) |
| Prose / Korean decode (`DRAFTS=1`, greedy) | **44.28 / 48.72 tok/s** | **49.24 / 55.43 tok/s** (`140W`: **49.43 / 55.06 tok/s**) |
| 2-Stream / 4-Stream parallel (`agg wall`) | **65.04 / 86.54 tok/s** | **71.87 / 91.74 tok/s** (`119.44 sum`; `140W`: **`93.21 agg / 119.46 sum`**) |
| Sampled 4-Stream parallel (`T=0.6, top_k=56`) | — | **`89.55 agg tok/s`** (`head_topk64_local`, `517×` less RDMA traffic, 0-bit exact) |
| Cold prompt prefill (`2K` / `30K` / `97K` / `150K`, `120W` → `140W`) | **1,747 / 1,761 / — / —** | **1,819 / 1,791 / 1,745 / 1,695** → **`1,888 / 1,860 / 1,815 / 1,785 tok/s`** (`+3.8% ~ +5.3%`) |
| 0-bit DSpark parity (`DRAFTS=1` vs `DRAFTS=0`) | **100% bit-exact** | **100% bit-exact (`0` lost RDMA frames, `0` host fallback)** |
| Host free RAM while live (`524K/1M + Vision + sf-disk + Unbound v2`) | **`node0` 8.3–9.0 GiB / `node1` 9.7 GiB** (`CmaFree = 0`) | **`node0` ~7.8–8.5 GiB / `node1` ~9.1–9.5 GiB** (`CmaFree = 0`, `-200 MiB/node` Phase 9A) |

---

## Credit

- Base model: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- FITQ checkpoint: [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) (MIT)
- Quantizer: [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)
