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
MODALITIES=text_image
MAX_IMAGES=32
MAX_IMAGE_TOKENS=4096
MEMORY_LIMIT_GB=110
MEMORY_RESERVE_GIB=8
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

- Why `TEMPERATURE=0.6` + `TOP_K_MAX=56` + `SEED_RANDOM=1` + `DRAFT_TEMPERATURE=1.0`?
  See [AGENTS.md](AGENTS.md): greedy decoding (`TEMPERATURE=0`) can trigger post-thinking coding/tool-call loops, while `TOP_K_MAX=56` ensures standard OpenAI clients omitting `top_k` auto-default to `20` instead of receiving `HTTP 400`, and `DRAFT_TEMPERATURE=1.0` recovers speculative acceptance (~76.9% at 57.2 tok/s under concurrent load) without altering output tokens.

Start/stop the cluster via [`tools/dsv41-hip/llm.sh`](../tools/dsv41-hip/llm.sh) (or `first_light.sh up` / `down`), and expose LAN HTTP (`:8080`) / TLS HTTPS (`:8443`) + API Key authentication via [`tools/dsv41-hip/strixfold_https_proxy.py`](../tools/dsv41-hip/strixfold_https_proxy.py).

---

## 7. Measured Results (2 × Beelink GTR9 Pro, FITQ 3.0 bpw)

| Benchmark / Scenario | Result |
| --- | --- |
| Code decode (`DRAFTS=1`, greedy) | **66.55 tok/s** |
| Prose decode (`DRAFTS=1`, greedy) | **36.78 tok/s** |
| Prompt prefill (`~1.8K` cold) | **1,344.8 tok/s** |
| 2 concurrent coding streams (`64K` max, `temp=0.6`, `draft_temp=1.0`, `effort=medium`) | **57.21 tok/s** (`76.9%` draft acceptance, `TTFT 0.006s`) |
| 0-bit DSpark parity (`DRAFTS=1` vs `DRAFTS=0`) | **10/10 prompts, 3,392/3,392 tokens exact match** |
| Host free RAM while live (`524K/1M + Vision + sf-disk + Unbound v2`) | **`node0` 9.0–9.7 GiB / `node1` 10.1–10.8 GiB** (`CmaFree = 0`) |

---

## Credit

- Base model: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- FITQ checkpoint: [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) (MIT)
- Quantizer: [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)
