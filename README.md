# StrixFold (FITQ Edition)

**FITQ-only** DeepSeek-V4.1-Flash-1214 inference engine for **two AMD Strix Halo (`gfx1151`) boxes** connected over dual USB4 networking — with Pure `TP=2` FITQ `t3`/`t4`/`plain8` HIP kernels, 0-bit lossless native FP8 DSpark speculative decoding, multimodal Vision, 524K–1M context (`sf-disk`), and zero-overhead Unbound v2 weight-override support.

> This repository (`akamotaco/StrixFold`) is a **FITQ-only** fork of [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold) (originally forked from [TensorFold](https://github.com/ashhart/TensorFold) via [Bertholomus AI](https://github.com/bertholomus/TensorFold)). All legacy EXL3 kernels, loaders, locks, and conversion pipelines have been removed.

---

## Models Used

| Role | Hugging Face Repository | Format & Notes |
| --- | --- | --- |
| **Base Quantized Model (Required)** | [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) | Standalone `model.fitq` (**439.75 GiB** / 472.17 GB, SHA-256 `29d25450320eec702b5e39d417ff70cceb3676acf827a3e984d9eb8d7b288dc4`). Self-contained FITQ 1.0 (`t3` 3-bit routed MoE, `t4` 4-bit attention, `plain8` LM head, `int8row` Engram, `exact` shared/norms, `packed4` MTP) quantized with [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). |
| **Uncensored Sidecar Source (Optional)** | [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound) | Re-encoded into a `4.25 GiB`/node FITQ Q-bit override sidecar via [`tools/dsv41-hip/make_unbound_override.hip`](tools/dsv41-hip/make_unbound_override.hip) (`WEIGHT_OVERRIDE`): **0.0% speed loss**, **0 MiB extra VRAM**, base `model.fitq` and rank-caches untouched. |

```bash
hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw --local-dir ~/ai/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw
cd ~/ai/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw && sha256sum -c model.fitq.sha256
```

---

## Verified Performance & Production Spec

Tested on **2 × Beelink GTR9 Pro** (AMD Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 128 GB LPDDR5X each, dual USB4 `thunderbolt_net` + SMU H2H, ROCm 10.1 / HIP 7.16, Linux 7.0 with `kho=off`, Zig 0.17.0, commit `9a88907c7`):

| Metric | Measured (FITQ 3.0 bpw + Native FP8/Q4 DSpark) | Notes |
| --- | ---: | --- |
| **Code Decode (`DRAFTS=1`, 400t)** | **79.06 tok/s** | `5.06 tok/round`, 100% row-invariant across `R=1..20` |
| **Prose Decode (`DRAFTS=1`, 372t)** | **47.14 tok/s** | Identical speed in Stock and Unbound v2 modes |
| **Korean Decode (`DRAFTS=1`, 200t)** | **46.63 tok/s** | `AR R=1`: **32.72 tok/s** |
| **2-Stream Parallel (`2×200t`, sum / agg)** | **88.31 / 67.87 tok/s** | Coalesced `KSplit` FP8 + 1-pass `t4` + `WCols=4` head |
| **4-Stream Parallel (`4×200t`, sum / agg)** | **110.41 / 84.48 tok/s** | `AR_N4` (`DRAFTS=0`): **69.57 / 62.47 tok/s** |
| **Prompt Prefill (`2K` / real Zig `2.4K`)** | **1,703 / 1,319 tok/s** | `BM=128` 2×2 `t4` WMMA (`35.1 TOPS`) + `BK=64` FP8 + Engram accel |
| **Context / KV Pool / Concurrency** | **524,288 / 1,048,576 pool / 4 streams** | `sf-disk` 64 GiB persistent prefix cache on both nodes |
| **Multimodal Vision** | **Enabled (`MODALITIES=text_image`)** | Up to 4 simultaneous images (`MAX_IMAGE_TOKENS=4096`), HIP ViT tower on `node0` (`+1.25 GiB`) |
| **Unbound v2 Weight Override** | **0.0% speed loss / +0 MiB VRAM** | `4.25 GiB`/node sidecar (`114` whole tensors + `1,856` sparse expert slices) |
| **Per-node GPU Weight & RAM Footprint** | **`108.16 GiB` (`node1`) / `109.39 GiB` (`node0` w/ ViT)** | **`9.0–10.1 GiB`** non-CMA RAM free (`CmaFree = 0.00 GiB`, incl. `988 MiB` Engram accel) |

---

## Key FITQ Architecture Features

- **Pure `TP=2` FITQ `t3` Routed MoE** ([`fitq_moe.hip`](zig/kernels/hip/dsv41/fitq_moe.hip), [`fitq_experts.zig`](zig/src/families/dsv41/fitq_experts.zig)): All 384 experts split across intermediate dim (`inter_local=1152`) with `addrspace(1)` `DirectB64` decode (`MaxGroup=8`, `KSplit=4`, `waves_per_eu(16,16)` prefill, `0` spills), zero EP straggler imbalance.
- **Coalesced `KSplit` LDS-WMMA FP8 Decode & `BK=64` Prefill** ([`fp8.hip`](zig/kernels/hip/dsv41/fp8.hip), [`dense.zig`](zig/src/families/dsv41/dense.zig)): 0-bit lossless E4M3fn + UE8M0 BF16 WMMA decode (`ks4`/`ks8`, 2-barrier `shared_swiglu`, 100% row-invariant across `R=1..20`, `2.0–2.7×` faster at `R=16`) and unified `BK=64` prefill GEMMs (`27.7–30.7 TFLOPS`), plus Q4_0 DSpark MTP drafter.
- **Native FITQ `t4` Attention & `plain8` LM Head** ([`fitq_linear.hip`](zig/kernels/hip/dsv41/fitq_linear.hip), [`fitq_linear.zig`](zig/src/families/dsv41/fitq_linear.zig)): Rotated-space WHT + A8 execution with `s_load_b128` 1-pass `R=1..16` decode (`168–198 GB/s`), `BM=128`/`BM=64` cooperative-dequant `2×2` INT8-WMMA prefill (`33.1–35.1 TOPS`, 3-barrier fused epilogue), and LDS `WCols=4` pure-FP32 `plain8` LM head (`232 GB/s` at `R=1`, `186 GB/s` at `R=16`, `0` spills).
- **Accelerated `int8row` Engram AIO** ([`engram_io.zig`](zig/src/families/dsv41/engram_io.zig), [`engram_cache.zig`](zig/src/families/dsv41/engram_cache.zig), [`engram.zig`](zig/src/families/dsv41/engram.zig)): Linux `io_submit` `O_DIRECT` with L1/L14 split submission, drafter-hidden NVMe APST keep-awake, rank-local `O_DIRECT` `ScalePin` (`732 MiB`/node, `-50%` cold IOPS), bounded 2-way LRU host-RAM `RowCache` (`256 MiB`/node, OOM-guarded), and generational in-batch deduplication (`-85% ~ -94%` total NVMe IOPS).
- **Zero-Overhead `WEIGHT_OVERRIDE` Sidecar** ([`rank_cache.zig`](zig/src/families/dsv41/rank_cache.zig), [`weights.zig`](zig/src/families/dsv41/weights.zig)): Overwrites whole tensors and sparse expert slices directly on rank-cache upload with SHA-256 verification and `sf-disk` namespace isolation.
- **Linux 7.0 KHO OOM Guard**: Subtracts `CmaFree` from `MemAvailable` across load/arena guards; pair with `kho=off` in GRUB on Linux 7.0+ kernels to recover ~13.3 GiB/node.

---

## Documentation & Guides

- **[`docs/DEEPSEEK-1214.md`](docs/DEEPSEEK-1214.md)** — Full FITQ-1214 setup: downloading `AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`, building rank-caches (`prepare_fitq_inputs.cpp`), generating 524K/1M RoPE tables, extracting Vision sidecars (`extract_fitq_vision.py`), deploying, and recommended agent sampling settings.
- **[`docs/UNCENSORED.md`](docs/UNCENSORED.md)** — Generating and running the zero-overhead FITQ Q-bit Unbound v2 override from `nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`.
- **[`docs/GETTING-STARTED.md`](docs/GETTING-STARTED.md)** — Bringing up two fresh Strix Halo boxes (OS, ROCm, USB4 dual-link, build, FITQ bundle, deploy, serve).
- **[`docs/AGENTS.md`](docs/AGENTS.md)** — Recommended agent sampling (`TEMPERATURE=0.6`, `TOP_K_MAX=56`, `SEED_RANDOM=1`, `DRAFT_TEMPERATURE=1.0`, `MAX_TOKENS=65536`, `LOOP_GUARD=1`) to prevent coding/tool-call repeat loops.
- **[`docs/api.md`](docs/api.md)** — OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), Vision, structured outputs, and reasoning effort fields.
- **[`docs/HARDWARE.md`](docs/HARDWARE.md)** & **[`docs/TUNING.md`](docs/TUNING.md)** — Box-specific BIOS, USB4, and ROCm tuning notes.

---

## Serving & Operations Tooling (`tools/dsv41-hip/`)

| Tool | Purpose |
| --- | --- |
| [`prepare_fitq_inputs.cpp`](tools/dsv41-hip/prepare_fitq_inputs.cpp) | Converts `model.fitq` into TP2 `rank0`/`rank1` caches (`100.4 GiB`/rank), `engram_fitq.json`, and FP8 DSpark weights |
| [`extract_fitq_vision.py`](tools/dsv41-hip/extract_fitq_vision.py) | Extracts HIP ViT vision sidecar (`SHA256SUMS`) and `vision/gate_bias_vl.safetensors` from `model.fitq` |
| [`make_unbound_override.hip`](tools/dsv41-hip/make_unbound_override.hip) | HIP GPU Sign-Damped Dual-Lagrange FITQ Q-bit re-encoder for `nokeepai/DeepSeek-V4.1-Flash-1214-Unbound` |
| [`strixfold_https_proxy.py`](tools/dsv41-hip/strixfold_https_proxy.py) | Zero-dependency dual-port API-Key streaming reverse proxy (LAN HTTP `:8080` + TLS 1.3 HTTPS `:8443` → `127.0.0.1:18080`) |
| [`llm.sh`](tools/dsv41-hip/llm.sh) | Reboot-safe interactive 2-node cluster launcher (`start [unbound\|stock]`, `stop`, `status`, `test`, `info`) with OOM & USB4 guards |
| [`pi_models.template.json`](tools/dsv41-hip/pi_models.template.json) | Ready-to-use `pi agent` provider configuration (`64K` output, `524K` context, Vision + Reasoning) |
| [`searxng.sh`](tools/dsv41-hip/searxng.sh) | Auto-updating rootless Podman/Docker SearXNG helper pinned to idle CPU cores (`22-23`) with `1 GiB` RAM cap |

---

## Credits & License

- **Base Model**: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- **FITQ Quantization**: [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) (MIT), quantized with [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)
- **Unbound Override Source**: [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound)
- **Upstream Engine**: [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold), [ashhart/TensorFold](https://github.com/ashhart/TensorFold), [bertholomus/TensorFold](https://github.com/bertholomus/TensorFold)
- See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
