#!/usr/bin/env python3
"""make_rope_tables.py CONFIG_JSON OUT_DIR ROWS [--reference REF_JSON] [--engram-json PATH]

Generates DeepSeek-V4.1 RoPE tables (rope-{plain,compressed}-{cos,sin}.f32) and rope.json
using the pinned CPU PyTorch algorithm (exact bit-for-bit match to tools/dsv41-hip/assets/
rope_reference_{65536,131072,262144,524288,1048576,1114112}.json).
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

ROPE_COMPAT = 1 << 19  # 524,288-row initial prefix block matching creator kit v0.6.1
ROPE_BLOCK = 1 << 16   # 65,536-row streaming write/tail block


def rope_contract(raw: dict) -> dict:
    c = raw.get("text_config", raw)
    dim = int(c["qk_rope_head_dim"])
    rs = c.get("rope_scaling") or {}
    contract = {
        "dimension": dim,
        "plain_base": c["rope_theta"],
        "compressed_base": c.get("compress_rope_theta", c["rope_theta"]),
        "original_length": int(rs.get("original_max_position_embeddings", 0)),
        "factor": rs.get("factor", 1.0),
        "beta_fast": rs.get("beta_fast", 32.0),
        "beta_slow": rs.get("beta_slow", 1.0),
    }
    if dim % 2 != 0 or dim <= 0 or dim > 512:
        raise ValueError(f"unsupported rotary dimension: {dim}")
    return contract


def rope_block(contract: dict, start: int, count: int, compressed: bool):
    import torch

    dim = contract["dimension"]
    base = contract["compressed_base"] if compressed else contract["plain_base"]
    orig = contract["original_length"] if compressed else 0
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim))
    if orig > 0:
        corr = lambda rot: dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corr(contract["beta_fast"])), 0)
        high = min(math.ceil(corr(contract["beta_slow"])), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32, device="cpu") - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / contract["factor"] * (1 - smooth) + freqs * smooth
    positions = torch.arange(start, start + count, dtype=torch.int64, device="cpu").to(torch.float32)
    angle = torch.outer(positions, freqs)
    return torch.polar(torch.ones_like(angle), angle)


def generate_rope(raw: dict, out: Path, rows: int, reference: dict | None = None) -> dict:
    import torch

    contract = rope_contract(raw)
    if rows <= 0 or rows > (1 << 24):
        raise ValueError(f"rows out of range (1..16777216): {rows}")
    if reference and (reference.get("rows") != rows or reference.get("half") != contract["dimension"] // 2):
        raise ValueError("RoPE reference shape differs from requested rows/dimension")

    out.mkdir(parents=True, exist_ok=True)
    result = {
        "rows": rows,
        "half": contract["dimension"] // 2,
        "contract": contract,
        "generator": "pinned_algorithm_cpu_torch",
        "torch_version": torch.__version__,
        "reference_hashes_verified": reference is not None,
    }
    for kind in ("plain", "compressed"):
        names = [f"rope-{kind}-{part}.f32" for part in ("cos", "sin")]
        handles, temporary, digests = [], [], [hashlib.sha256(), hashlib.sha256()]
        try:
            for name in names:
                fd, path = tempfile.mkstemp(prefix=f".{name}.", dir=out)
                temporary.append(Path(path))
                handles.append(os.fdopen(fd, "wb"))
            pos = 0
            while pos < rows:
                compute = ROPE_COMPAT if pos == 0 else min(ROPE_BLOCK, rows - pos)
                values = rope_block(contract, pos, compute, kind == "compressed")
                used = min(compute, rows - pos)
                for i, tab in enumerate((values.real, values.imag)):
                    for chunk in range(0, used, ROPE_BLOCK):
                        data = (
                            tab[chunk : min(used, chunk + ROPE_BLOCK)]
                            .contiguous()
                            .numpy()
                            .astype("<f4", copy=False)
                            .tobytes()
                        )
                        handles[i].write(data)
                        digests[i].update(data)
                pos += used
                del values
            for h in handles:
                h.flush()
                os.fsync(h.fileno())
                h.close()
            for name, tmp, digest in zip(names, temporary, digests):
                got = digest.hexdigest()
                if reference and reference.get(name) != got:
                    raise RuntimeError(
                        f"RoPE SHA-256 mismatch for {name}: got {got}, want {reference.get(name)}"
                    )
                os.replace(tmp, out / name)
                result[name] = got
        except Exception:
            for h in handles:
                if not h.closed:
                    h.close()
            for tmp in temporary:
                tmp.unlink(missing_ok=True)
            raise

    (out / "rope.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    ap = argparse.ArgumentParser(description="Generate and SHA256-verify DeepSeek-V4.1 RoPE tables.")
    ap.add_argument("config", type=Path, help="Model config.json path")
    ap.add_argument("out_dir", type=Path, help="Output ds-kit directory")
    ap.add_argument("rows", type=int, help="Number of RoPE rows (e.g. 524288, 1048576)")
    ap.add_argument("--reference", type=Path, default=None, help="Reference rope_reference_<rows>.json")
    ap.add_argument("--engram-json", type=Path, default=None, help="Optional engram.json to copy into out_dir")
    args = ap.parse_args()

    raw = json.loads(args.config.read_text())
    ref = json.loads(args.reference.read_text()) if args.reference else None
    res = generate_rope(raw, args.out_dir, args.rows, ref)
    if args.engram_json:
        shutil.copy2(args.engram_json, args.out_dir / "engram.json")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
