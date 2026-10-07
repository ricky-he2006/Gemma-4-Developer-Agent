#!/usr/bin/env python3
"""LoRA SFT on trajectory data (spec §8). Runs on the DGX Spark.

Key requirements honored:
  - completion-only loss: user/tool text is context; only assistant
    (tool-action + summary) tokens carry gradient,
  - programmatic validation of LoRA target modules against the actual
    module names of the base model (fail loudly if <4 found),
  - bf16, gradient checkpointing, batch=1 + accumulation, deterministic
    seed, resume support,
  - PEFT-format adapter output (adapter_model.safetensors +
    adapter_config.json) — the exact layout the competition serves.

Template alignment: before training, the first sample is rendered with the
base tokenizer and PRINTED. Diff it against one real L2 harness trace; if
the harness renders tool calls differently, set RENDER_TOOLCALLS="inline"
below so trajectories serialize tool calls inside the assistant content
instead of as structured tool_calls.

Usage (on the Spark):
  python train/train_lora.py --config train/config.yaml \
      --model-path /path/to/gemma-4-31b-it-qat-w4a16-ct
"""
import argparse
import glob
import json
import os
import random
import sys

RENDER_TOOLCALLS = "structured"  # or "inline" — see module docstring
MAX_LEN = 16384
PROBE_LIMIT = 3  # samples rendered+printed before training

STOP_PROJ = {"q_proj", "k_proj", "v_proj", "o_proj",
             "gate_proj", "up_proj", "down_proj"}


def load_base(model_path, cfg):
    """Load the base model. Two supported checkpoints:

    qat: false  — plain bf16 Gemma 4 31B base (gemma-4-31b-it),
    qat: true   — the competition QAT W4A16 checkpoint
                  (gemma-4-31b-it-qat-w4a16-ct), loaded 4-bit via
                  bitsandbytes so the adapter is learned on the EXACT
                  base that will be served.

    Run train/probe_model.py first — it diagnoses the checkpoint before
    any training budget is spent.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if cfg.get("qat"):
        try:
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(load_in_4bit=True,
                                     bnb_4bit_quant_type="nf4")
            model = AutoModelForCausalLM.from_pretrained(
                model_path, quantization_config=bnb, device_map="auto")
            print(f"loaded QAT checkpoint 4-bit: {model_path}")
        except Exception as e:  # noqa: BLE001
            sys.exit(f"FATAL: QAT load failed ({e}). Run train/probe_model.py "
                     f"--model-path {model_path} for diagnosis. If the "
                     "checkpoint is a standard bf16 one, set qat: false.")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
            attn_implementation=cfg.get("attn", "sdpa"))
        print(f"loaded bf16 base: {model_path}")
    return model, tokenizer


def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_cfg(path):
    try:
        import yaml
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        sys.exit("pyyaml required: pip install pyyaml")


def load_trajectories(data_dir, splits=("train",)):
    rows = []
    for p in sorted(glob.glob(os.path.join(data_dir, "*.json"))):
        if os.path.basename(p) == "stats.json":
            continue
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("split") in splits:
            rows.append((rec["task_id"], rec["messages"]))
    return rows


def detect_target_modules(model, wanted=()):
    """Find real LoRA target modules in the base model (spec §8)."""
    names = {n.rsplit(".", 1)[-1] for n, _ in model.named_modules()}
    if wanted:
        found = [w for w in wanted if w in names]
    else:
        found = sorted(STOP_PROJ & names)
    if len(found) < 4:
        avail = sorted(n for n in names if "proj" in n or "mlp" in n)
        sys.exit(f"FATAL: only {found!r} match standard projection names. "
                 f"Available projection-like modules: {avail}. "
                 "LoRA on the wrong modules silently trains nothing useful — "
                 "pass target_modules explicitly in config.yaml.")
    print(f"LoRA target modules ({len(found)}): {found}")
    return found


def render_messages(tokenizer, messages, inline_toolcalls):
    """(text, assistant_char_spans) — spans for completion-only masking.

    Uses the template's assistant-token mask when available; falls back to
    per-turn sentinel rendering.
    """
    if inline_toolcalls:
        msgs = []
        for m in messages:
            m = dict(m)
            if m.get("tool_calls"):
                tc = json.dumps(m["tool_calls"][0]["arguments"], ensure_ascii=False)
                name = m["tool_calls"][0]["name"]
                m["content"] = (m.get("content") or "") + \
                    f"\n<tool_call>{{\"name\": \"{name}\", \"arguments\": " + \
                    f"{tc}}}\n</tool_call>"
                m.pop("tool_calls", None)
            msgs.append(m)
    else:
        msgs = messages
    try:
        out = tokenizer.apply_chat_template(
            msgs, tokenize=True, return_dict=True,
            return_assistant_tokens_mask=True)
        if out.get("assistant_masks") is not None:
            ids = out["input_ids"][0].tolist()
            mask = out["assistant_masks"][0].tolist()
            text = tokenizer.decode(ids, skip_special_tokens=False)
            # convert token mask -> char spans approximated by token bounds
            return ids, mask
    except Exception:  # noqa: BLE001
        pass
    # fallback: sentinel rendering per assistant turn
    import copy
    ids_full = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=False)
    mask = [0] * len(ids_full)
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        pre = tokenizer.apply_chat_template(
            copy.deepcopy(msgs[:i]) + [dict(m, content="\x00SENTINEL\x00")],
            tokenize=True, add_generation_prompt=False)
        # boundary = longest common prefix of pre and ids_full
        b = 0
        while b < len(pre) and b < len(ids_full) and pre[b] == ids_full[b]:
            b += 1
        sentinel = tokenizer.encode("\x00SENTINEL\x00", add_special_tokens=False)
        if not sentinel:
            # tokenizer dropped the sentinel: approximate the assistant span
            # as everything from the divergence point to the end
            for k in range(b, len(ids_full)):
                mask[k] = 1
            continue
        found = False
        for j in range(b, len(ids_full) - len(sentinel)):
            if ids_full[j:j + len(sentinel)] == sentinel:
                for k in range(j, len(ids_full)):
                    mask[k] = 1
                found = True
                break
        if not found:
            for k in range(b, len(ids_full)):
                mask[k] = 1
    return ids_full, mask


def build_samples(tokenizer, rows, inline_toolcalls):
    samples = []
    for task_id, messages in rows:
        ids, mask = render_messages(tokenizer, messages, inline_toolcalls)
        if len(ids) > MAX_LEN:  # truncate from the left, keep the fix
            cut = len(ids) - MAX_LEN
            ids, mask = ids[cut:], mask[cut:]
        if not any(mask):
            print(f"WARNING {task_id}: no assistant tokens masked — "
                  "template mask failed; sample excluded")
            continue
        labels = [-100 if not m else t for t, m in zip(ids, mask)]
        samples.append((task_id, ids, labels))
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="train/config.yaml")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data", default="data/trajectories")
    ap.add_argument("--out", default="adapters/swe_lora")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--qat", action="store_true",
                    help="force QAT 4-bit load (overrides config)")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    if args.qat:
        cfg["qat"] = True
    set_seed(cfg.get("seed", 1337))

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments

    model, tokenizer = load_base(args.model_path, cfg)

    # §8: programmatic target-module validation
    targets = detect_target_modules(
        model, wanted=cfg.get("target_modules") or ())

    rows = load_trajectories(args.data)
    print(f"loaded {len(rows)} train trajectories")
    samples = build_samples(tokenizer, rows,
                            inline_toolcalls=RENDER_TOOLCALLS == "inline")
    if not samples:
        sys.exit("FATAL: zero usable samples — check RENDER_TOOLCALLS mode")

    # template alignment probe
    print("=" * 70)
    print("TEMPLATE PROBE — compare against a real L2 harness trace before")
    print("trusting this run (see module docstring). First sample renders:")
    for i, (task_id, ids, labels) in enumerate(samples[:PROBE_LIMIT]):
        if i == 0:
            print(tokenizer.decode(ids, skip_special_tokens=False)[:4000])
            n_asst = sum(1 for l in labels if l != -100)
            print(f"  [{task_id}] tokens={len(ids)} "
                  f"loss-bearing={n_asst} ({100 * n_asst / len(ids):.1f}%)")
    print("=" * 70)

    class Collator:
        def __call__(self, batch):
            ids = [b[1] for b in batch]
            labels = [b[2] for b in batch]
            L = max(len(x) for x in ids)
            pad = tokenizer.pad_token_id or 0
            inp = torch.tensor(
                [[pad] * (L - len(x)) + x for x in ids], dtype=torch.long)
            lab = torch.tensor(
                [[-100] * (L - len(x)) + x for x in labels], dtype=torch.long)
            attn = (inp != pad).long()
            return {"input_ids": inp, "attention_mask": attn, "labels": lab}

    class DS:
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    args_t = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=float(cfg.get("epochs", 1.5)),
        per_device_train_batch_size=int(cfg.get("batch", 1)),
        gradient_accumulation_steps=int(cfg.get("grad_accum", 8)),
        learning_rate=float(cfg.get("lr", 1e-4)),
        lr_scheduler_type=cfg.get("scheduler", "cosine"),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.05)),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        seed=cfg.get("seed", 1337),
        dataloader_num_workers=0,
        report_to=[],
    )
    lora = LoraConfig(
        r=int(cfg.get("rank", 16)),
        lora_alpha=int(cfg.get("alpha", 2 * cfg.get("rank", 16))),
        lora_dropout=float(cfg.get("dropout", 0.05)),
        target_modules=targets,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    if cfg.get("grad_checkpointing", True):
        model.gradient_checkpointing_enable()

    trainer = Trainer(model=model, args=args_t,
                      train_dataset=DS(samples),
                      data_collator=Collator())
    trainer.train(resume_from_checkpoint=args.resume)
    model.save_pretrained(args.out)  # PEFT format: safetensors + adapter_config
    tokenizer.save_pretrained(args.out)
    print(f"adapter saved -> {args.out}")


if __name__ == "__main__":
    main()
