#!/usr/bin/env python3
"""Pre-flight diagnostic for the DGX Spark (run BEFORE training).

Loads the Gemma 4 31B checkpoint, then verifies everything train_lora.py
needs, and prints the result:

  1. checkpoint loads (qat 4-bit or bf16) and its actual dtype/size,
  2. which LoRA target modules REALLY exist in this architecture
     (the spec's programmatic validation — training on the wrong modules
     silently learns nothing),
  3. memory estimate: base + LoRA trainable + one training step,
  4. the real chat template renders one real trajectory sample —
     this is the TEMPLATE ALIGNMENT CHECK: compare the printed text
     against a real L2 harness trace before trusting the training run.

Exit code 0 + "READY TO TRAIN" = safe to start train_lora.py.

Usage (on the Spark):
  python train/probe_model.py --model-path /path/to/gemma-4-31b-it-qat-w4a16-ct \
      [--qat] [--sample data/trajectories/fastapi_15588.json]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_lora import (RENDER_TOOLCALLS, STOP_PROJ, load_base,  # noqa: E402
                        load_cfg, render_messages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--qat", action="store_true")
    ap.add_argument("--sample", default=None,
                    help="one trajectory json to render (template check)")
    args = ap.parse_args()
    cfg = load_cfg(os.path.join(os.path.dirname(HERE), "train", "config.yaml")) \
        if os.path.isfile(os.path.join(os.path.dirname(HERE), "train",
                                       "config.yaml")) else {}
    if args.qat:
        cfg["qat"] = True

    try:
        model, tokenizer = load_base(args.model_path, cfg)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"FATAL: checkpoint will not load: {e}\n"
                 "Check the path, that the file set is complete, and qat flag.")

    # 1. what we loaded
    # Gemma 4 multimodal configs nest text dims under text_config.
    cfg_m = model.config
    text_cfg = getattr(cfg_m, "text_config", None) or cfg_m
    layers = getattr(text_cfg, "num_hidden_layers", None) or getattr(
        cfg_m, "num_hidden_layers", None)
    hidden = getattr(text_cfg, "hidden_size", None) or getattr(
        cfg_m, "hidden_size", None)
    print(f"\n[1] model: {cfg_m.model_type if hasattr(cfg_m, 'model_type') else '?'}"
          f" layers={layers if layers is not None else '?'} "
          f"hidden={hidden if hidden is not None else '?'}")
    p = next(model.parameters())
    print(f"    dtype={p.dtype}  (qat={cfg.get('qat', False)})")

    # 2. LoRA targets
    names = {n.rsplit(".", 1)[-1] for n, _ in model.named_modules()}
    found = sorted(STOP_PROJ & names)
    proj_like = sorted(n for n in names if "proj" in n or "mlp" in n)
    print(f"[2] LoRA target candidates found: {found}")
    print(f"    projection-like modules available: {proj_like[:20]}")
    ok_targets = len(found) >= 4
    if not ok_targets:
        sys.exit("FATAL: no standard projection modules — this checkpoint's "
                 "module names differ; set target_modules explicitly in "
                 "config.yaml from the list above.")

    # 3. memory estimate
    import torch
    n_params = sum(x.numel() for x in model.parameters())
    bytes_per = 0.5 if "float8" in str(p.dtype) or "int8" in str(p.dtype) \
        or p.dtype == torch.int8 else (0.25 if p.dtype == torch.int4 else
                                       (2 if p.dtype in (torch.bfloat16,
                                                         torch.float16)
                                        else 4))
    base_gb = n_params * bytes_per / 1e9
    rank = cfg.get("rank", 16)
    if layers is None or hidden is None:
        sys.exit(f"FATAL: cannot read layers/hidden from config "
                 f"(layers={layers}, hidden={hidden})")
    lora_params = len(found) * 2 * rank * hidden * layers
    lora_gb = lora_params * 2 / 1e9  # bf16 adapters + their grads/optim
    print(f"[3] base ~{base_gb:.1f} GB ({n_params/1e9:.1f}B params) | "
          f"LoRA r={rank}: ~{lora_gb:.2f} GB trainable "
          f"({lora_params/1e6:.1f}M params, "
          f"{100*lora_params/n_params:.3f}% of model)")
    total_gb = base_gb + lora_gb * 3  # weights + grad + optim state
    if total_gb > 120:
        print("    WARNING: projected >120 GB — enable qat 4-bit or reduce "
              "rank/grad_accum before training")
    else:
        print(f"    projected peak ~{total_gb:.0f} GB — fits 128 GB unified")

    # 4. template alignment
    if args.sample:
        with open(args.sample, encoding="utf-8") as f:
            rec = json.load(f)
        rows = [(rec["task_id"], rec["messages"])]
        ids, mask = render_messages(
            tokenizer, rows[0][1],
            inline_toolcalls=RENDER_TOOLCALLS == "inline")
        n_asst = sum(1 for m in mask if m)
        print(f"[4] template check on {rec['task_id']}: "
              f"{len(ids)} tokens, {n_asst} loss-bearing "
              f"({100 * n_asst / max(1, len(ids)):.1f}%)")
        if n_asst == 0:
            sys.exit("FATAL: chat template produced no assistant tokens — "
                     "set RENDER_TOOLCALLS='inline' in train_lora.py and "
                     "re-probe.")
        print("    ---- rendered head (compare with a real L2 trace) ----")
        print(tokenizer.decode(ids[:800], skip_special_tokens=False))
        print("    ------------------------------------------------------")
    else:
        # no sample given: at least confirm the template exists
        probe = tokenizer.apply_chat_template(
            [{"role": "user", "content": "hi"}], tokenize=False)
        print(f"[4] (no sample given) template renders: {probe[:200]!r}")

    if ok_targets:
        print("\nREADY TO TRAIN:  python train/train_lora.py --config "
              "train/config.yaml --model-path " + args.model_path
              + (" --qat" if cfg.get("qat") else ""))
    sys.exit(0 if ok_targets else 1)


if __name__ == "__main__":
    main()
