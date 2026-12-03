#!/usr/bin/env python3
"""Write copies of a LoRA adapter with the residual scaled by s.

The base weights stay put. The adapter adds B @ A, times alpha/r.
Scaling every lora_B tensor by s is the same as evaluating at scale s,
and scaling both A and B would apply s twice.

  python eval/scale_adapter.py --adapter adapters/swe_lora_v10 --scales 0.25 0.5 0.75
"""
from __future__ import annotations

import argparse
import os
import shutil

import torch
from safetensors.torch import load_file, save_file


def scale_weights(src, dst, scale):
    tensors = load_file(src)
    out = {}
    scaled = 0
    for name, tensor in tensors.items():
        if "lora_B" in name:
            out[name] = tensor * scale
            scaled += 1
        else:
            out[name] = tensor
    if scaled == 0:
        raise SystemExit(f"no lora_B tensors in {src}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    save_file(out, dst)
    return scaled


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--scales", type=float, nargs="+",
                    default=[0.25, 0.5, 0.75])
    ap.add_argument("--out-dir", default=None,
                    help="defaults to <adapter>_sXX next to the adapter")
    args = ap.parse_args()
    src = os.path.join(args.adapter, "adapter_model.safetensors")
    if not os.path.isfile(src):
        raise SystemExit(f"missing {src}")
    parent = os.path.dirname(os.path.abspath(args.adapter))
    stem = os.path.basename(os.path.abspath(args.adapter))
    for scale in args.scales:
        tag = f"s{int(round(scale * 100)):03d}"
        dest_dir = args.out_dir or os.path.join(parent, f"{stem}_{tag}")
        if args.out_dir:
            dest_dir = os.path.join(args.out_dir, tag)
        os.makedirs(dest_dir, exist_ok=True)
        for name in os.listdir(args.adapter):
            if name == "adapter_model.safetensors":
                continue
            src_path = os.path.join(args.adapter, name)
            if os.path.isfile(src_path):
                shutil.copy2(src_path, os.path.join(dest_dir, name))
        n = scale_weights(src, os.path.join(dest_dir, "adapter_model.safetensors"), scale)
        marker = os.path.join(dest_dir, "scale.json")
        with open(marker, "w", encoding="utf-8") as fh:
            fh.write(json_scale(scale, n))
        print(f"s={scale:.2f}  lora_B tensors={n}  -> {dest_dir}")


def json_scale(scale, n):
    import json
    return json.dumps({
        "scale": scale,
        "scaled_tensors": n,
        "how": "lora_B multiplied by scale; lora_A and alpha/r unchanged",
    }, indent=2)


if __name__ == "__main__":
    main()
