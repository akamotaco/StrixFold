#!/usr/bin/env python3
"""extract_fitq_vision.py: extract StrixFold vision sidecar + gate_bias_vl.safetensors from model.fitq.

Usage:
    ~/venvs/tfp-inputs/bin/python tools/dsv41-hip/extract_fitq_vision.py \
        --model /home/ubuntu/ai/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw/model.fitq \
        --vision-out /home/ubuntu/models/tf-port/fitq-1214/vision \
        --bias-out /home/ubuntu/tfp/ds-kit-1m/vision/gate_bias_vl.safetensors

Produces:
  1. VISION_OUT/{vision.safetensors, model.safetensors.index.json, SHA256SUMS}
     All 266 vision.*/aligner.*/image_* tensors in BF16 (135 exact BF16 byte-for-byte +
     131 int8row decoded via exact HalfToFloat(scale[r]) * (u8 - 128) -> IEEE RNE BF16).
  2. BIAS_OUT (gate_bias_vl.safetensors)
     All 43 exact F32 *.ffn.gate.bias_vl tensors byte-for-byte.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import torch

SHAPES = {
    "vision.patch_embed.proj.weight": [1024, 588],
    "vision.patch_embed.proj.bias": [1024],
    "vision.norm.weight": [1024],
    "aligner.w1.weight": [5120, 9216],
    "aligner.w1.bias": [5120],
    "aligner.w2.weight": [5120, 5120],
    "aligner.w2.bias": [5120],
    "image_start": [5120],
    "image_newline": [5120],
    "image_end": [5120],
}
BLOCK = {
    "norm1.weight": [1024],
    "norm2.weight": [1024],
    "attn.wqkv.weight": [3072, 1024],
    "attn.wqkv.bias": [3072],
    "attn.wo.weight": [1024, 1024],
    "attn.wo.bias": [1024],
    "mlp.w1.weight": [5632, 1024],
    "mlp.w2.weight": [1024, 2816],
}
for _i in range(32):
    for _k, _s in BLOCK.items():
        SHAPES[f"vision.blocks.{_i}.{_k}"] = _s
assert len(SHAPES) == 266


def numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def read_part(f, data_base, rec, part_name):
    off, nbytes = rec["parts"][part_name]
    f.seek(data_base + off)
    raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise ValueError(f"truncated read for {part_name}: got {len(raw)}, expected {nbytes}")
    return raw


def decode_int8row_to_bf16_bytes(f, data_base, rec, name):
    shape = rec["shape"]
    if len(shape) != 2:
        raise ValueError(f"expected 2D int8row, got shape={shape}")
    r, k = shape
    scale_raw = read_part(f, data_base, rec, "scale")
    u8_raw = read_part(f, data_base, rec, "u8")
    if len(scale_raw) != r * 2 or len(u8_raw) != r * k:
        raise ValueError(f"bad part sizes for int8row {shape}: scale={len(scale_raw)}, u8={len(u8_raw)}")
    scale = torch.frombuffer(bytearray(scale_raw), dtype=torch.float16).reshape(r, 1).to(torch.float32)
    if not torch.isfinite(scale).all() or (scale < 0).any():
        raise ValueError(f"{name}: invalid int8row scale (min={scale.min().item()}, max={scale.max().item()})")
    u8 = torch.frombuffer(bytearray(u8_raw), dtype=torch.uint8).reshape(r, k).to(torch.int32)
    vals = (scale * (u8 - 128).to(torch.float32)).to(torch.bfloat16).contiguous()
    if not torch.isfinite(vals).all():
        raise ValueError(f"{name}: non-finite decoded BF16 values")
    return vals.view(torch.uint8).numpy().tobytes()


def identity(digests):
    h = hashlib.sha256()
    for name in sorted(digests):
        h.update(name.encode() + digests[name].encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to model.fitq")
    ap.add_argument("--vision-out", required=True, help="Output directory for vision sidecar")
    ap.add_argument("--bias-out", required=True, help="Output path for gate_bias_vl.safetensors")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        magic, ver, mlen = struct.unpack("<4sIQ", f.read(16))
        if magic != b"FITQ" or ver != 1:
            sys.exit(f"unexpected FITQ header: magic={magic!r}, ver={ver}")
        data_base = 16 + mlen
        manifest = json.loads(f.read(mlen))
        tensors = manifest["tensors"]

        # ---- 1. Vision sidecar (266 BF16 tensors) ----
        vis_names = sorted(k for k in tensors if k.startswith(("vision.", "aligner.", "image_")))
        if set(vis_names) != set(SHAPES):
            missing = sorted(set(SHAPES) - set(vis_names))
            extra = sorted(set(vis_names) - set(SHAPES))
            sys.exit(f"vision tensor mismatch: missing={missing[:4]}, extra={extra[:4]}")

        os.makedirs(args.vision_out, exist_ok=True)
        for fn in ("vision.safetensors", "model.safetensors.index.json", "SHA256SUMS"):
            p = os.path.join(args.vision_out, fn)
            if os.path.lexists(p):
                if not args.overwrite:
                    sys.exit(f"refusing to overwrite {p} (pass --overwrite)")
                os.unlink(p)

        hdr, off = {}, 0
        for k in vis_names:
            rec = tensors[k]
            if rec["shape"] != SHAPES[k]:
                sys.exit(f"{k}: shape {rec['shape']} != expected {SHAPES[k]}")
            nbytes = 2 * numel(SHAPES[k])
            hdr[k] = {"dtype": "BF16", "shape": SHAPES[k], "data_offsets": [off, off + nbytes]}
            off += nbytes
        hdr["__metadata__"] = {
            "format": "pt",
            "source": "FITQ vision sidecar (135 exact BF16 + 131 int8row->BF16) from " + os.path.basename(args.model),
        }
        js = json.dumps(hdr, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 8)

        vis_path = os.path.join(args.vision_out, "vision.safetensors")
        tmp = vis_path + ".part"
        whole = hashlib.sha256()
        digests = {}
        exact_cnt = int8_cnt = 0
        with open(tmp, "wb") as dst:
            for piece in (struct.pack("<Q", len(js)), js):
                dst.write(piece)
                whole.update(piece)
            for k in vis_names:
                rec = tensors[k]
                kind = rec["kind"]
                if kind == "exact" and rec.get("dtype") == "BF16":
                    raw = read_part(f, data_base, rec, "data")
                    bf = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                    if not torch.isfinite(bf).all() or bf.abs().max().item() > 1e4:
                        sys.exit(f"{k}: suspicious exact BF16 values (max_abs={bf.abs().max().item()})")
                    exact_cnt += 1
                elif kind == "int8row":
                    raw = decode_int8row_to_bf16_bytes(f, data_base, rec, k)
                    int8_cnt += 1
                else:
                    sys.exit(f"unsupported vision tensor kind for {k}: {rec}")
                expect_n = 2 * numel(SHAPES[k])
                if len(raw) != expect_n:
                    sys.exit(f"{k}: decoded {len(raw)} bytes, expected {expect_n}")
                digests[k] = hashlib.sha256(raw).hexdigest()
                dst.write(raw)
                whole.update(raw)
            dst.flush()
            os.fsync(dst.fileno())
        os.rename(tmp, vis_path)

        total_id = identity(digests)
        index = {
            "metadata": {"total_size": off, "tensor_identity": total_id},
            "weight_map": {k: "vision.safetensors" for k in vis_names},
        }
        index_bytes = (json.dumps(index, indent=1, sort_keys=True) + "\n").encode()
        with open(os.path.join(args.vision_out, "model.safetensors.index.json"), "wb") as out_f:
            out_f.write(index_bytes)
        sums = (
            f"{whole.hexdigest()}  vision.safetensors\n"
            f"{hashlib.sha256(index_bytes).hexdigest()}  model.safetensors.index.json\n"
        )
        with open(os.path.join(args.vision_out, "SHA256SUMS"), "w") as out_f:
            out_f.write(sums)

        # ---- 2. gate_bias_vl.safetensors (43 exact F32 tensors) ----
        bvl_names = sorted(k for k in tensors if k.endswith(".ffn.gate.bias_vl"))
        if len(bvl_names) != 43:
            sys.exit(f"expected 43 *.ffn.gate.bias_vl tensors, got {len(bvl_names)}")
        b_data, b_hdr, b_off = [], {}, 0
        for k in bvl_names:
            rec = tensors[k]
            if rec.get("kind") != "exact" or rec.get("dtype") != "F32":
                sys.exit(f"{k}: expected exact F32, got {rec}")
            raw = read_part(f, data_base, rec, "data")
            f32 = torch.frombuffer(bytearray(raw), dtype=torch.float32)
            if not torch.isfinite(f32).all() or f32.abs().max().item() > 1e3:
                sys.exit(f"{k}: suspicious F32 bias_vl values (max_abs={f32.abs().max().item()})")
            expect_n = 4 * numel(rec["shape"])
            if len(raw) != expect_n:
                sys.exit(f"{k}: got {len(raw)} bytes, expected {expect_n}")
            b_hdr[k] = {"dtype": "F32", "shape": rec["shape"], "data_offsets": [b_off, b_off + len(raw)]}
            b_data.append(raw)
            b_off += len(raw)
        b_hdr["__metadata__"] = {
            "source": "FITQ exact F32 *.ffn.gate.bias_vl from " + os.path.basename(args.model),
        }
        b_js = json.dumps(b_hdr).encode()
        b_js += b" " * (-len(b_js) % 8)
        b_blob = struct.pack("<Q", len(b_js)) + b_js + b"".join(b_data)
        os.makedirs(os.path.dirname(os.path.abspath(args.bias_out)), exist_ok=True)
        with open(args.bias_out, "wb") as out_f:
            out_f.write(b_blob)
        bias_sha = hashlib.sha256(b_blob).hexdigest()

        print(json.dumps({
            "vision_tensors": len(vis_names),
            "vision_exact_bf16": exact_cnt,
            "vision_int8row_decoded": int8_cnt,
            "vision_payload_mib": round(off / 1048576.0, 2),
            "vision_sha256": whole.hexdigest(),
            "vision_tensor_identity": total_id,
            "bias_tensors": len(bvl_names),
            "bias_bytes": len(b_blob),
            "bias_sha256": bias_sha,
        }, indent=2))


if __name__ == "__main__":
    main()
