# Uncensored DeepSeek-V4.1-Flash-1214 (FITQ Q-bit Overwrite — 0% Speed Loss)

StrixFold supports running [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound) directly on top of your existing [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) rank-caches via **`TF_DS_WEIGHT_OVERRIDE`** (`WEIGHT_OVERRIDE` in `serve.conf`).

Instead of storing an extra 206 GiB rank-cache or falling back to slow BF16 weights, [`tools/dsv41-hip/make_unbound_override.hip`](../tools/dsv41-hip/make_unbound_override.hip) re-encodes only the modified Unbound v2 tensors back into the base checkpoint's exact FITQ rotated lattice (`t3` / `t4` / `dense` BF16) as a compact **`4.25 GiB`/node sidecar**.

| Property | Value |
| --- | --- |
| **Base Checkpoint** | [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) (untouched on disk) |
| **Unbound Source** | [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound) |
| **Sidecar Size** | **`4.25 GiB` per node** (`114` whole tensors + `1,856` sparse expert slices across 172 entries) |
| **Decode Speed Loss** | **`0.00%`** (`code 66.55 tok/s`, `prose 36.78 tok/s`, `prefill 1,344.8 tok/s`) |
| **Extra VRAM / GTT** | **`0 MiB`** (patches tensors in place during rank-cache upload) |
| **Mode Switching** | Instant config toggle (`WEIGHT_OVERRIDE=...` on/off; `sf-disk` prefix caches auto-isolate by `override=<sha>`) |

---

## How It Works

1. **Exact Delta Scope**: `nokeepai/DeepSeek-V4.1-Flash-1214-Unbound` modifies a compact subset of layers (`wo_b`, `shared_experts`, selected routed experts, etc.) while keeping the rest of `DeepSeek-V4.1-Flash-1214` identical.
2. **Rotated-Space FITQ Re-Encoding** (`make_unbound_override.hip`):
   - Reads the base FITQ rank-cache signs (`sign_in`, `sign_out`) and applies the exact forward WHT rotation (`rot_in=1024` for `gate_up`, `rot_in=128` for `down`, `rot_out=128`).
   - Re-quantizes each changed matrix into native FITQ `t3`/`t4` codes on the Strix Halo GPU using Sign-Damped Dual-Lagrange optimization (both ranks run in parallel in ~34 minutes total on 2 × `gfx1151`).
   - Writes `unbound-v2-rank0.bin` and `unbound-v2-rank1.bin` (`TFWO` binary sidecar format with per-entry tensor keys, sparse expert slice indices, and payload digests).
3. **Zero-Overhead Runtime Patching** ([`rank_cache.zig`](../zig/src/families/dsv41/rank_cache.zig), [`weights.zig`](../zig/src/families/dsv41/weights.zig)):
   - On startup, each rank opens `TF_DS_WEIGHT_OVERRIDE`, logs `applied 114 whole tensors + 1856 sparse slices (4.25 GiB, 172/172 entries)`, and overlays the bytes directly into the GPU buffers during rank-cache upload.
   - Because tensor shapes, bit-widths, and kernels are 100% identical to the base FITQ model, decode latency and VRAM usage do not change by a single byte or millisecond.

---

## Generating the Sidecars

1. Download the Unbound v2 checkpoint (or point to your local copy):

```bash
hf download nokeepai/DeepSeek-V4.1-Flash-1214-Unbound \
    --local-dir ~/ai/models/DeepSeek-V4.1-Flash-1214-Unbound
```

2. Compile [`tools/dsv41-hip/make_unbound_override.hip`](../tools/dsv41-hip/make_unbound_override.hip) with `hipcc`:

```bash
/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1151 -std=c++17 \
    tools/dsv41-hip/make_unbound_override.hip -o /tmp/make_unbound_override
```

3. Run on `node0` (rank 0) and `node1` (rank 1) in parallel (stops the inference server first so the GPU is free):

```bash
# On node0 (rank 0):
/tmp/make_unbound_override \
    --base-cache ~/models/tf-port/fitq-1214/rank0/rank-cache \
    --unbound ~/ai/models/DeepSeek-V4.1-Flash-1214-Unbound \
    --rank 0 --world 2 \
    --out ~/models/tf-port/fitq-1214/rank0/unbound-v2-rank0.bin

# On node1 (rank 1):
/tmp/make_unbound_override \
    --base-cache ~/models/tf-port/fitq-1214/rank1/rank-cache \
    --unbound ~/ai/models/DeepSeek-V4.1-Flash-1214-Unbound \
    --rank 1 --world 2 \
    --out ~/models/tf-port/fitq-1214/rank1/unbound-v2-rank1.bin
```

---

## Serving Stock vs Unbound v2

Add one line to your `serve.conf` on both nodes (keep `BUNDLE` pointing to the same base FITQ bundle):

```bash
SERVE_NAME=dsv41-fitq-unbound
WEIGHT_OVERRIDE='$BUNDLE/rank$RANK/unbound-v2-rank$RANK.bin'
```

To switch back to the unmodified Stock model, set `WEIGHT_OVERRIDE=` (empty) and `SERVE_NAME=dsv41-fitq` — or switch modes interactively with [`tools/dsv41-hip/llm.sh`](../tools/dsv41-hip/llm.sh):

```bash
~/llm.sh start unbound   # Unbound v2 sidecar enabled
~/llm.sh start stock     # Unmodified FITQ Stock model
```

Both ranks verify the sidecar at startup and include its hash in the `sf-disk` prefix cache namespace, so Stock and Unbound prefix states never collide.
