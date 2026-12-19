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

Tested on **2 × Beelink GTR9 Pro** (AMD Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 128 GB LPDDR5X each, SMU H2H, ROCm 10.1 / HIP 7.16, Linux 7.0 with `kho=off`, Zig 0.17.0, **Phase 9D `kit 615eadfdd3ce`**, production 524K config):

| Metric | **Option 1: Dual USB4 TCP** *(2× USB4 only, 120W)* | **Option 2: 80G USB4-over-RDMA** *(120W Balanced / **`140W` GTR9 Boost**)* | Notes |
| --- | ---: | ---: | --- |
| **Code Decode (`DRAFTS=1`, 400t)** | **83.36 tok/s** | **85.96** / **86.60 tok/s** | `5.2–5.3 tok/round`, 100% deterministic & 0-bit row-invariant |
| **Prose Decode (`DRAFTS=1`, 372t)** | **44.11–44.28 tok/s** | **49.24** / **49.53 tok/s** | Phase 9B–9D RDMA early-done + FP8 multi + RoPE/head fusions + native `rowmm_parts` |
| **Korean Decode (`DRAFTS=1`, 200t)** | **48.72 tok/s** | **54.85** / **55.16 tok/s** | Pure `AR R=1`: **`35.15` (`120W`) / `35.21` (`140W`) tok/s** (`28.4 ms/tok`) |
| **2-Stream Parallel (`2×200t`, sum / agg)** | **94.19 / 65.04 tok/s** | **96.93 / 71.89** (`140W`: **`99.57 / 72.28`**) | `AR_N2`: **`52.00 / 48.02`** (`AR_N3`: `65.05` / `140W`: **`65.44 tok/s`**) |
| **4-Stream Parallel (`4×200t`, sum / agg)** | **115.82 / 86.54 tok/s** | **120.27 / 92.61** (`140W`: **`121.22 / 93.76`**) | `AR_N4`: **`75.28 / 68.12`** (`140W`: **`75.85 / 68.60`**) · Sampled (`T=0.6, k=56`): **`89.55 agg`** |
| **Prompt Prefill (`2K` / `30K` / `97K` / `150K`)** | **1,747 / 1,761 / — / —** | **1,812 / 1,787 / 1,749 / 1,696** (`140W`: **1,901 / 1,866 / 1,836 / 1,791 tok/s**) | `140W` GTR9 boost: **`+4.4% ~ +5.6%`** (`150K` **`-4.70 s`**), `0` host fallback (`PREFILL_SPLIT=256`) |
| **Context / KV Pool / Concurrency** | **524,288 / 1,048,576 pool / 4 streams** | *(same)* | `sf-disk` 64 GiB persistent prefix cache on both nodes (`PREFILL_SPLIT=256`) |
| **Multimodal Vision** | **Enabled (`MODALITIES=text_image`)** | *(same)* | `MAX_IMAGES=128`, `MAX_IMAGE_TOKENS=65536` (~64–128 imgs/session), ViT on `node0` (`+1.22 GiB`) |
| **Unbound v2 Weight Override** | **0.0% speed loss / +0 MiB VRAM** | *(same)* | `4.25 GiB`/node sidecar (`114` whole tensors + `1,856` sparse expert slices) |
| **Per-node GPU Weight & RAM Footprint** | **`108.28 GiB` (`node1`) / `109.51 GiB` (`node0` w/ ViT)** | *(+`~0.6 GiB` RDMA slab)* | **`-200 MiB/node`** GTT arena saved (Phase 9A); **`8.3–9.7 GiB`** non-CMA RAM free |

### Standardized Context Scaling (`pp` / `tg128`, Cold Real-Code Corpus, Phase 9D 80G RDMA + `amd_iommu=off`, 120W Balanced)

Measured with `temperature=0`, non-repeating real Zig/HIP source files, unique nonce per prompt (**`cached_tokens = 0`** verified on every `pp` row), `B=1`, pure Autoregressive (`draft=false`) and native lossless **DSpark MTP** (`draft=true`) on **Phase 9D (`752925e20`, `kit 615eadfdd3ce`)**:

| Context Depth (`N`) | Cold Prefill `pp` (`tok/s`) | Cold `TTFT` | Pure AR `tg128` (`draft=off`) | `TPOT` (AR) | Native DSpark MTP `tg128` (`draft=on`) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`0K`** *(29t)* | — | **`0.144 s`** | **`34.84 – 35.15 tok/s`** | **`28.4 – 28.7 ms`** | **`59.36 – 85.96 tok/s`** | `59.4` (`57%` acc, `tg128`) · `86.0` (`87%` acc, `code_400`, `AR==MTP` 0-bit) |
| **`512`** *(483t)* | **`821.4 tok/s`** | **`0.59 s`** | **`34.58 tok/s`** | **`28.9 ms`** | — | Cold Engram lookup startup (`+20.2%` vs Phase 8) |
| **`2K`** *(2,035t)* | **`1,561.7 tok/s`** | **`1.30 s`** | **`33.80 tok/s`** | **`29.6 ms`** | — | Real code (**`1,812 tok/s`** on `prefill_2k` @ 120W / **`1,901 tok/s`** @ 140W) |
| **`8K`** *(8,175t)* | **`1,718.2 tok/s`** | **`4.76 s`** | **`34.24 tok/s`** | **`29.2 ms`** | **`59.77 tok/s`** (`67.2%` acc) | Warm-prefix follow-up TTFT: **`1.34 s`** (`6.1k tok/s` eff.) |
| **`16K`** *(16,362t)* | **`1,779.2 tok/s`** | **`9.20 s`** | **`34.19 tok/s`** | **`29.3 ms`** | **`57.21 tok/s`** (`66.7%` acc) | Warm-prefix follow-up TTFT: **`1.31 s`** (`12.6k tok/s` eff.) |
| **`32K`** *(32,752t)* | **`1,775.7 tok/s`** | **`18.46 s`** | **`33.96 tok/s`** | **`29.5 ms`** | **`56.37 tok/s`** (`66.9%` acc) | Peak real-code cold prefill (`120W`: **`1,787/s`**, `140W`: **`1,866/s`**); warm TTFT `1.37 s` |
| **`64K`** *(65,499t)* | **`1,763.7 tok/s`** | **`37.17 s`** | **`33.49 tok/s`** | **`29.9 ms`** | **`52.95 tok/s`** (`60.3%` acc) | Warm-prefix follow-up TTFT **`1.41 s`** (`47.7k tok/s` eff.) |
| **`128K`** *(131,060t)* | **`1,714.7 tok/s`** | **`76.49 s`** | **`33.53 tok/s`** | **`29.8 ms`** | **`58.00 tok/s`** (`67.4%` acc) | **Sub-30ms AR & `-401 ms` cold prefill (`aux_hc_finish` + `aux.gather_tiles`)!** Warm TTFT **`1.51 s`** (`90.1k tok/s` eff.) |

---

## Quickstart: Bare Boxes to First Chat (5 Steps)

New to StrixFold? Follow these 5 steps in order (full copy-paste walkthrough in [`docs/GETTING-STARTED.md`](docs/GETTING-STARTED.md) and [`docs/DEEPSEEK-1214.md`](docs/DEEPSEEK-1214.md)):

1. **OS & Kernel Prep (both `node0` & `node1`)**:
   - Install ROCm 10.x + 124 GiB GTT kernel options (`amdgpu.gttsize=126976 ttm.pages_limit=32505856 ttm.page_pool_size=32505856`). On Linux 7.0+, **add `kho=off`** (`CmaFree = 0 kB`, recovers ~13.3 GiB/node).
   - Enable `systemd` Linger on **both** boxes so closing SSH/PuTTY never kills the cluster:
     ```bash
     sudo loginctl enable-linger "$USER"
     ```
2. **Link the Two Boxes**:
   - Connect **2 × certified 40 Gbps USB4 cables** and configure passwordless SSH (`node0` & `node0-lan`) from `node1` ([`GETTING-STARTED.md §3`](docs/GETTING-STARTED.md#3-link-the-two-boxes)).
   - *(Optional Option 2 — max speed)*: Also connect a direct 10GbE Ethernet cable (`10.42.0.1` ↔ `10.42.0.2`) and follow [`tools/usb4-rdma/README.md`](tools/usb4-rdma/README.md) (`./usb4_rdma_ctl.sh build && sync-node0 && install`). Verify 40G+40G & 0 lost frames with `tools/dsv41-hip/usb4_cable_test.sh`.
3. **Clone, Build & Prepare FITQ Inputs (`node1`)**:
   ```bash
   git clone https://github.com/akamotaco/StrixFold.git ~/ai/StrixFold && cd ~/ai/StrixFold
   # Build Triton AOT kit + native HIP binaries (see docs/DEEPSEEK-1214.md §1–§5)
   tools/dsv41-hip/tri/build_kit.sh
   tools/dsv41-hip/zig_build.sh native-hip -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151 -Doptimize=ReleaseFast
   ```
   Download `AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw` (`model.fitq`), convert to TP2 `rank0`/`rank1` caches (`prepare_fitq_inputs.cpp`), extract Vision (`extract_fitq_vision.py`), optionally generate Unbound v2 sidecar ([`docs/UNCENSORED.md`](docs/UNCENSORED.md)), sync to `node0`, and deploy (`deploy_rank0.sh`).
4. **Setup API-Key Proxy (`node0`, once) & Link Helper Scripts (`node1`)**:
   - Install `strixfold-https-proxy.service` on `node0` ([`docs/DEEPSEEK-1214.md §6.1`](docs/DEEPSEEK-1214.md#61-api-key-http--https-proxy-setup-on-node0-once)).
   - Link the one-click tools on `node1`:
     ```bash
     ln -sf ~/ai/StrixFold/tools/dsv41-hip/llm.sh ~/llm.sh
     ln -sf ~/ai/StrixFold/tools/dsv41-hip/set_node0_ip.sh ~/set_node0_ip.sh
     ln -sf ~/ai/StrixFold/tools/dsv41-hip/cluster_power.sh ~/cluster_power.sh
     ```
   - *(Optional, Beelink GTR9 Pro only)*: Add dynamic `120W ↔ 140W` prefill boost & summer active fan control via [`tools/thermal/README.md`](tools/thermal/README.md).
5. **Run, Connect & Power Off Safely (`node1`)**:
   ```bash
   ~/llm.sh                  # Interactive control panel (start/stop/status/test/info/ip/thermal/poweroff)
   ~/llm.sh test             # Verify API Key + live streaming response
   ~/llm.sh info             # Show LAN HTTP :8080 / HTTPS :8443 URLs, API Key & pi agent models.json
   ~/cluster_power.sh off    # Gracefully stop LLM (sf-disk flush) and power off both boxes together
   ```

---

## Interconnect Options: Dual USB4 TCP vs. USB4-over-RDMA

Choose whichever physical setup fits your desk and maintenance preference — **all three configurations run from this single `main` branch (zero code fork, identical binary/kernels, auto-detected by [`llm.sh`](tools/dsv41-hip/llm.sh))**:

| Option | Physical Cabling | Kernel / Driver Setup | Link Performance | Best For |
| --- | --- | --- | --- | --- |
| **Option 1: Dual USB4 TCP (Default, Cleanest)** | **2 × USB4 40 Gbps cables only** | Stock Ubuntu `thunderbolt_net` + SMU H2H (`0` extra DKMS modules) | Dual-cable `tcp_proxy` + `tcp_host` (`115.8 tok/s` `par4`, `83.4 tok/s` `code`) | Clean minimal wiring, zero custom RDMA kernel maintenance, plug-and-play after OS kernel upgrades |
| **Option 2: USB4-over-RDMA (Default IOMMU)** | **2 × USB4 40 Gbps cables + 1 × direct Ethernet cable** (10GbE `enp198s0`, `0.15 ms` RTT) | [`tools/usb4-rdma/`](tools/usb4-rdma/README.md) (`donnerkeule` + Linux 7.0 `0001`/`0003`/`0005` backports) | **`74.5 Gbps` unidir / `103.6 Gbps` bidir**, `8.8 / 33.1 / 63.3 µs` (`118.9 tok/s` `par4`, `84.7 tok/s` `code`, `1,789 tok/s` `2K`) | Lower TTFT & faster multi-stream/prefill while keeping default IOMMU enabled |
| **Option 2+: USB4-over-RDMA + `amd_iommu=off` (Max Perf)** | Same as Option 2 | Same + `sudo ./tools/usb4-rdma/usb4_rdma_ctl.sh iommu-off` (1-file reversible GRUB drop-in; per [`gufo-org/donnerkeule` Strix Halo guide](https://github.com/gufo-org/donnerkeule/blob/main/docs/STRIX_HALO_BOARDS.md)) | **`74.2 Gbps` unidir / `115.3 Gbps` bidir**, `8.3 / 32.5 / 63.0 µs` (**`86.0 tok/s` `code`**, **`120.3 / 92.6` `par4`**, **`1,812 tok/s` `2K`** @ 120W; **`121.2 / 93.8` `par4`** & **`1,901 tok/s` `2K`** @ 140W) | Peak verified performance (`0` lost frames, 2/2 clean cold/warm reboot persistence) |

> **Verified Physical Topology (`2 × Beelink GTR9 Pro`)**:
> - Rear USB4 port mapping on both units: **Left port = `0-2` (`domain 0`, `usb4_rdma0/1`)**, **Right port = `1-2` (`domain 1`, `usb4_rdma5/6`)**.
> - Tested 80 Gbps (`40G + 40G`) wiring: **Cable A (`node0 Left` ↔ `node1 Right`)**, **Cable B (`node0 Right` ↔ `node1 Left`)** *(plus optional direct 10GbE Ethernet on `enp198s0` for Option 2)*.
> - Both crossed (`L↔R / R↔L`) and straight (`L↔L / R↔R`) wiring work identically at full 80 Gbps; for Option 2 (`TRANSPORT=rdma`), pair `RDMA_DEV0` and `RDMA_DEV1` on the same physical cable (check `/sys/class/infiniband/usb4_rdma*/node_desc` — e.g. `RDMA_DEV0=usb4_rdma0`, `RDMA_DEV1=usb4_rdma5` when crossed, or `usb4_rdma0` / `usb4_rdma0` when straight) and `donnerkeule` automatically stripes across all 4 rails.

---

## Recommended Launch Profiles (2 × 128 GB Strix Halo)

Because DeepSeek-V4.1-Flash uses a compressed FP4 MLA KV cache (**`890 B/token`** in `POOL`) and a fixed-size ViT tower (`1,249 MiB` on `node0`, `img_buf` only **`10 KiB/image token`** per rank), two 128 GB Strix Halo boxes (`kho=off`, `1M` YaRN RoPE in `ds-kit`) comfortably support three ready-made profiles via [`llm.sh`](tools/dsv41-hip/llm.sh):

| Profile | Launch Command | `CONTEXT` / `POOL` | Concurrency | `MAX_IMAGE_TOKENS` | `PROMPT_CACHE` | `LIMIT` / `RESERVE` | Est. `node0` Free RAM (cache full) | Best For |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | --- |
| **`524k`** *(Default)* | `~/llm.sh start 524k [--unbound]` | `524,288` / `1,048,576` (`1M`) | `4` streams (`R=16`) | `65,536` (`128` imgs) | `0.5 GiB` | `111G` / `7G` | **`~7.8 GiB`** (`~7.3G`) | Daily coding & agent use with maximum OS headroom |
| **`1m`** *(Full Spec)* | `~/llm.sh start 1m [--unbound]` | **`1,046,528`** (`~1M`) / **`2,097,152`** (`2M`) | `4` streams (`R=16`) | **`65,536`** (`128` imgs) | `0.5 GiB` | `113G` / `6G` | **`~6.8 GiB`** (`~6.3G`) | 1–2 ultra-long sessions (up to full 1M context each) + heavy Vision |
| **`wide`** *(3–4 Users)* | `~/llm.sh start wide [--unbound]` | `524,288` / **`2,097,152`** (`2M`) | `4` streams (`R=16`) | **`65,536`** (`128` imgs) | **`1.0 GiB`** | `113G` / `6G` | **`~7.3 GiB`** (`~6.3G`) | 3–4 concurrent users (`4 × 512K` contention-free KV pool + 2× GPU prefix cache) |

> **Why `MEMORY_LIMIT_GB` & `MEMORY_RESERVE_GIB` change in `1m`/`wide`**: On `node0` (which also hosts the `1.22 GiB` ViT tower), raising `MEMORY_LIMIT_GB` to `113` prevents HIP admission refusal, and lowering `MEMORY_RESERVE_GIB` from `8` → `6` ensures the Engram OOM guard (`NonCmaAvail - (reserve + 1.5 GiB ViT margin)`) preserves 100% of `ENGRAM_PIN_SCALES` (`732 MiB`) and `ENGRAM_ROW_CACHE_MIB` (`256 MiB`). Keeping `ROUND_ROWS=16` (`4` streams) stays inside the Phase 5–9D `R<=16` kernel sweet spot (**`120.3–121.2 tok/s` sum / `92.6–93.8 tok/s` agg**).

---

## Key FITQ Architecture Features

- **Pure `TP=2` FITQ `t3` Routed MoE** ([`fitq_moe.hip`](zig/kernels/hip/dsv41/fitq_moe.hip), [`fitq_experts.zig`](zig/src/families/dsv41/fitq_experts.zig)): All 384 experts split across intermediate dim (`inter_local=1152`) with `addrspace(1)` `DirectB64` decode (`MaxGroup=8`, `KSplit=4`, `0` spills) and Adaptive WideBK (`BK=64/48/32/24/16`) 2× pipelined prefill with 1-barrier wave-fused register epilogue (`89/77 VGPR`, `0` spills), zero EP straggler imbalance.
- **Coalesced `KSplit` LDS-WMMA FP8 Decode, 4×4/2×4-Wave Prefill & Hybrid Q4_0 Drafter** ([`fp8.hip`](zig/kernels/hip/dsv41/fp8.hip), [`dense.zig`](zig/src/families/dsv41/dense.zig)): 0-bit lossless E4M3fn + UE8M0 BF16 WMMA decode (`ks4`/`ks8`, 2-barrier `shared_swiglu`, 100% row-invariant across `R=1..20`), `addrspace(1)` 16B-vectorized `4×4`/`2×4`-wave `128_*`/`64_*` prefill GEMMs (`106/82 VGPR`, `+10–68%` microbench), and Hybrid `BN=16/MaxGroup=16` Q4_0 DSpark MTP drafter (zero-LDS scalar for `rr<=2` + coalesced `KSplit` LDS-WMMA for `rr=3..16`, `0` spills).
- **Native HIP Routing, HyperConn & Long-Context Indexer/Attention** ([`aux_gate.hip`](zig/kernels/hip/dsv41/aux_gate.hip), [`aux_hc.hip`](zig/kernels/hip/dsv41/aux_hc.hip), [`aux_index.hip`](zig/kernels/hip/dsv41/aux_index.hip), [`aux_attn.hip`](zig/kernels/hip/dsv41/aux_attn.hip), [`tri_aux.zig`](zig/src/families/dsv41/tri_aux.zig)): `0-ULP` bit-exact `aux.rowmm_parts` (RDNA3 zero-LDS DPP, `1.40×–1.52×` at `R=16`) & `aux.route` (`22 VGPR, 0` spills, `4.3×`), `aux.hc_mix_dec` (`51 VGPR`, `+46.6%` at `R=16`), straight-line non-temporal `aux.hc_finish` (`37 VGPR, 0` spills), `aux.gather_tiles` (`9 VGPR`, `1.48×–1.69×` long-context prefill), 0-scratch `aux.sparse_attn` (`220 VGPR`), and Wave32 WMMA `aux.index_dec` + 2-load `__ballot` `aux.index_rows_pooled` (keeping **128K** pure AR decode at **`33.53 tok/s` / `29.8 ms/tok`**), all toggleable via `TF_DS_AUX=triton`.
- **Native FITQ `t4` Attention & `plain8` LM Head** ([`fitq_linear.hip`](zig/kernels/hip/dsv41/fitq_linear.hip), [`fitq_linear.zig`](zig/src/families/dsv41/fitq_linear.zig)): Rotated-space WHT + A8 execution with fused `rmsnorm_rot_q_256` (`q_norm` + `wq_b` rot/quant, decode + prefill) and `attn_merge_rope_rot1024` (fused split-merge + inv-RoPE + `rot_q_1024`, zero `rd.o` VRAM round-trips, `-120` launches/round), `s_load_b128` 1-pass `R=1..16` decode (`168–198 GB/s`), `BM=128`/`BM=64` cooperative-dequant `2×2` INT8-WMMA prefill (`33.1–35.1 TOPS`), and LDS `WCols=4` pure-FP32 `plain8` LM head (`232 GB/s` at `R=1`, `0` spills).
- **Accelerated `int8row` Engram AIO** ([`engram_io.zig`](zig/src/families/dsv41/engram_io.zig), [`engram_cache.zig`](zig/src/families/dsv41/engram_cache.zig), [`engram.zig`](zig/src/families/dsv41/engram.zig)): Linux `io_submit` `O_DIRECT` with L1/L14 split submission, drafter-hidden NVMe APST keep-awake, rank-local `O_DIRECT` `ScalePin` (`732 MiB`/node, `-50%` cold IOPS), bounded 2-way LRU host-RAM `RowCache` (`256 MiB`/node, OOM-guarded), and generational in-batch deduplication (`-85% ~ -94%` total NVMe IOPS).
- **Zero-Overhead `WEIGHT_OVERRIDE` Sidecar** ([`rank_cache.zig`](zig/src/families/dsv41/rank_cache.zig), [`weights.zig`](zig/src/families/dsv41/weights.zig)): Overwrites whole tensors and sparse expert slices directly on rank-cache upload with SHA-256 verification and `sf-disk` namespace isolation.
- **Linux 7.0 KHO OOM Guard**: Subtracts `CmaFree` from `MemAvailable` across load/arena guards; pair with `kho=off` in GRUB on Linux 7.0+ kernels to recover ~13.3 GiB/node.

---

## Troubleshooting

### "40 Gbps" Labeled Cables Dropping to 20 Gbps or Losing Frames Under Load

Even cables labeled **`USB4 40Gbps`** can have marginal high-frequency signal integrity (SI) at Gen 3 ×2 (`20.0 Gb/s × 2`). This shows up in two ways:

1. **Silent fallback to 20 Gbps (`10.0 Gb/s × 2`)**: On boot or after a USB4 controller reset (e.g., SMU H2H apply), the marginal cable fails Gen 3 training and silently downshifts to `10.0 Gb/s × 2` (`20 Gbps`), leaving the cluster in an asymmetric `40G + 20G` state. Equal-split striping across both cables then bottlenecks at `2 × 20G` (cutting dual-cable bandwidth roughly in half).
2. **Hidden frame/packet loss even when idle link reports 40 Gbps**: A borderline cable may occasionally train at `20.0 Gb/s × 2` when replugged one cable at a time, yet suffer heavy frame drops / retransmits / timeouts once sustained bidirectional traffic (`70–100+ Gbps`) hits both links simultaneously.

**How to diagnose and isolate:**

1. **Check negotiated link speed on both nodes** (both `0-2` and `1-2` must show `20.0 Gb/s x2` in RX and TX):
   ```bash
   for d in /sys/bus/thunderbolt/devices/*-*; do
     [ -f "$d/rx_speed" ] && printf "%-6s rx=%-10s x%s | tx=%-10s x%s\n" \
       "$(basename "$d")" "$(cat "$d/rx_speed")" "$(cat "$d/rx_lanes")" \
       "$(cat "$d/tx_speed")" "$(cat "$d/tx_lanes")"
   done
   ```
2. **Isolate port vs. cable**: Test one cable at a time across both ports on each box. If `10.0 Gb/s x2` (or errors under load) follows a specific cable while another cable passes `20.0 Gb/s x2` on all four ports, the cable is defective/marginal.
3. **Validate under bidirectional load, not idle link status alone** — run the bundled [`tools/dsv41-hip/usb4_cable_test.sh`](tools/dsv41-hip/usb4_cable_test.sh) helper (auto-detects RDMA vs TCP, checks `20.0 Gb/s x2` on both nodes before & after load, and verifies zero frame/packet loss per rail):
   ```bash
   ./tools/dsv41-hip/usb4_cable_test.sh node0-lan 10.42.0.1        # RDMA (auto)
   ./tools/dsv41-hip/usb4_cable_test.sh node0-lan --mode tcp       # TCP (iperf3)
   ```
   - **TCP (`thunderbolt_net`)**: Confirms bidirectional `iperf3` throughput and `0` RX/TX errors/drops on `thunderbolt0`/`thunderbolt1`.
   - **RDMA (`thunderbolt_ibverbs`)**: Runs `ib_write_bw -b` (`4 MiB` / `1 MiB` / `256 KiB`) across both cables and confirms `/sys/class/infiniband/usb4_rdma*/ports/1/hw_counters/rx_lost_frames` stays **`0`** on every rail on both nodes (a healthy 2 × 40G pair sustains `~74 Gbps` unidirectional / `100+ Gbps` bidirectional with `0` lost frames).
4. **Fix**: Replace the marginal cable with a short (0.3–0.8 m) USB-IF / Thunderbolt 4 certified passive 40 Gbps (or 80 Gbps) cable.

### Cluster Stops When Closing the Last SSH / PuTTY Session (`systemd` Linger)

- **Symptom**: After starting the cluster over SSH/PuTTY, closing one terminal while another remains open keeps the LLM running — but closing the **last** SSH/PuTTY session immediately stops the entire 2-node cluster (even if `screen` or `tmux` is used).
- **Cause**: With `SPAWN_UNIT=1`, `rank 0` and `rank 1` run as per-user transient units (`tfp-rank0-*.service`, `tfp-rank1-*.service`) under `user@<uid>.service`. When `systemd-logind` has **`Linger=no`** on either node (`node0` or `node1`), closing the last interactive login session stops `user@<uid>.service`, which kills that rank and triggers peer-disconnect shutdown on the other node.
- **Fix (permanent across reboots, run on BOTH `node0` and `node1`)**:
  ```bash
  sudo loginctl enable-linger "$USER"
  loginctl show-user "$USER" -p Linger   # expect: Linger=yes
  ```
  Once `Linger=yes` is enabled on both nodes, `user@<uid>.service` stays active with zero SSH sessions — no `screen`/`tmux` wrapper needed.

---

## Documentation & Guides

- **[`docs/FITQ-OPTIMIZATION-REPORT.md`](docs/FITQ-OPTIMIZATION-REPORT.md)** — Full engineering log & profiling report (Korean, Sections 1–41): FITQ TP=2 bring-up, lossless FP8/Q4 DSpark, Linux 7.0 KHO OOM postmortem, `524K`/Vision/Unbound v2, Phase 1–9D `rocprofv3`/ISA kernel optimizations (including Phase 9A–9D RDMA early-done, FP8 multi-GEMV, RoPE/head fusions, 0-scratch `sparse_attn`, native `rowmm_parts`/`gather_tiles`, and 0K–128K scaling), `donnerkeule` 80G USB4-over-RDMA + Linux 7.0 `tb_ring_throttling()` backport, marginal USB4 cable forensics, and Beelink GTR9 Pro dynamic TDP/fan control (`120W vs 140W` prefill A/B).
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
| [`relay/`](relay/README.md) | Zero-dependency standalone HTTPS relay, OpenAI/Anthropic gateway & mobile-first PWA family chat UI (Windows/IIS intranet direct mode + external VPS outbound WSS tunnel mode) |
| [`tools/monitor/`](tools/monitor/README.md) | Zero-dependency 5-tab real-time 2-node Web Monitoring Dashboard (`~/llm.sh dashboard start`, `:8899`): Overview / Inference / System & Network (IPs, USB4 `40G+40G`, RDMA Gbps/`rx_lost_frames`, GPU/Power/Temp/Fan) / Persistent SQLite Usage History (hourly/daily/weekly/monthly + CSV) / Severity-filtered Logs & Alerts |
| [`llm.sh`](tools/dsv41-hip/llm.sh) | Reboot-safe interactive 2-node cluster launcher (`start [524k\|1m\|wide] [--unbound\|--stock] [--thermal=off\|boost-140w\|summer-120w\|summer-140w]`, auto-detects TCP vs RDMA & auto-pairs `usb4_rdma*`, OOM/USB4/H2H/Linger checks) |
| [`set_node0_ip.sh`](tools/dsv41-hip/set_node0_ip.sh) | Interactive/CLI switcher for `node0` IP (`wired` `10.42.0.1` standalone ↔ LAN IP): updates `~/.ssh/config`, `llm.sh`, `pi-agent/models.json`, and re-signs `server.crt` SAN without restarting the LLM |
| [`cluster_power.sh`](tools/dsv41-hip/cluster_power.sh) | Safe dual-node simultaneous poweroff / reboot helper (`off\|reboot [--dry-run]`): pre-verifies `sudo` on both nodes, gracefully stops LLM (`sf-disk` flush), syncs disks, and powers off both boxes together |
| [`tools/thermal/`](tools/thermal/README.md) | **Beelink GTR9 Pro only** (hard-refuses other boards): dynamic `120W ↔ 140W` (`RyzenAdj`) & `IT8613E` active/summer fan daemon (`strixfold_thermald.py`, `thermal_ctl.sh`, `install_thermal.sh`, `hw_guard.sh`, `probe_readonly.sh`, `bench_prefill_tdp_ab.sh`) |
| [`usb4_cable_test.sh`](tools/dsv41-hip/usb4_cable_test.sh) | Dual-node USB4 40 Gbps cable validator (auto-detects RDMA/TCP, verifies `20.0 Gb/s × 2` before & after bidirectional load and `0` per-rail frame/packet loss) |
| [`tools/usb4-rdma/`](tools/usb4-rdma/README.md) | Optional Option 2 toolkit (`usb4_rdma_ctl.sh`, `0001`/`0003`/`0005` Linux 7.0 `tb_ring_throttling()` backport patches, `iommu-off`/`iommu-on` toggle, `rollback` to TCP) |
| [`pi_models.template.json`](tools/dsv41-hip/pi_models.template.json) | Ready-to-use `pi agent` provider configuration (`64K` output, `524K` context, Vision + Reasoning) |
| [`searxng.sh`](tools/dsv41-hip/searxng.sh) | Auto-updating rootless Podman/Docker SearXNG helper pinned to idle CPU cores (`22-23`) with `1 GiB` RAM cap |

---

## Credits & License

- **Base Model**: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- **FITQ Quantization**: [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) (MIT), quantized with [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)
- **Unbound Override Source**: [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound)
- **USB4-over-RDMA & `amd_iommu=off` Strix Halo Guidance**: [`gufo-org/donnerkeule`](https://github.com/gufo-org/donnerkeule) (Federico Izzo / `gufo-org`, [`docs/STRIX_HALO_BOARDS.md`](https://github.com/gufo-org/donnerkeule/blob/main/docs/STRIX_HALO_BOARDS.md)), forked from [`hellas-ai/thunderbolt-ibverbs`](https://github.com/hellas-ai/thunderbolt-ibverbs), motivated by [`neuhaus/gufo#24`](https://github.com/neuhaus/gufo/issues/24)
- **Upstream Engine**: [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold), [ashhart/TensorFold](https://github.com/ashhart/TensorFold), [bertholomus/TensorFold](https://github.com/bertholomus/TensorFold)
- See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
