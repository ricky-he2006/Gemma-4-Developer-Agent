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

# Gemma 4 chat template expects OpenAI-style tool_calls[].function.*; our
# trajectories store flat {name, arguments}. Inline avoids the mismatch.
RENDER_TOOLCALLS = "inline"  # or "structured" — see module docstring
# 8192 still OOM'd on 128GB unified (SIGKILL after step 1). 4096 + real
# gradient checkpointing + dropping unused MM towers is the working set.
MAX_LEN = 4096
PROBE_LIMIT = 3  # samples rendered+printed before training

STOP_PROJ = {"q_proj", "k_proj", "v_proj", "o_proj",
             "gate_proj", "up_proj", "down_proj"}


def _resolve_model_class():
    """Gemma 4 QAT is Gemma4ForConditionalGeneration (multimodal), not CausalLM."""
    try:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText
    except ImportError:
        pass
    try:
        from transformers import Gemma4ForConditionalGeneration
        return Gemma4ForConditionalGeneration
    except ImportError:
        pass
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM


def load_base(model_path, cfg):
    """Load the base model. Two supported checkpoints:

    qat: false  — plain bf16 Gemma 4 31B base (gemma-4-31b-it),
    qat: true   — the competition QAT W4A16 compressed-tensors checkpoint
                  (gemma-4-31b-it-qat-w4a16-ct). Load native CompressedTensors
                  config from the checkpoint — do NOT wrap BitsAndBytesConfig
                  (that conflicts with CompressedTensorsConfig).

    Run train/probe_model.py first — it diagnoses the checkpoint before
    any training budget is spent.
    """
    import torch
    from transformers import AutoTokenizer

    ModelClass = _resolve_model_class()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if cfg.get("qat"):
        try:
            # Competition W4A16 compressed-tensors checkpoint. Decompress on
            # load (run_compressed=False) so layers expose .weight and PEFT
            # LoRA can attach; keep training on the same QAT weights.
            from transformers import AutoConfig, CompressedTensorsConfig
            raw_qc = AutoConfig.from_pretrained(model_path).quantization_config
            if isinstance(raw_qc, dict):
                raw_qc = {**raw_qc, "run_compressed": False}
            else:
                raw_qc = {**(raw_qc.to_dict() if hasattr(raw_qc, "to_dict")
                             else {}), "run_compressed": False}
            qcfg = CompressedTensorsConfig.from_dict(raw_qc)
            model = ModelClass.from_pretrained(
                model_path, device_map="auto", quantization_config=qcfg,
                torch_dtype=torch.bfloat16,
                attn_implementation=cfg.get("attn", "sdpa"))
            print(f"loaded QAT checkpoint decompressed for LoRA: {model_path}")
        except Exception as e:  # noqa: BLE001
            sys.exit(f"FATAL: QAT load failed ({e}). Run train/probe_model.py "
                     f"--model-path {model_path} for diagnosis. If the "
                     "checkpoint is a standard bf16 one, set qat: false. "
                     "Requires: pip install compressed-tensors")
    else:
        model = ModelClass.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
            attn_implementation=cfg.get("attn", "sdpa"))
        print(f"loaded bf16 base: {model_path}")
    drop_unused_mm_towers(model)
    return model, tokenizer


def drop_unused_mm_towers(model):
    """Free vision/audio towers — SWE trajectories are text-only.

    Gemma4ForConditionalGeneration only invokes these when pixel_values /
    input_features are passed; our collator never does.
    """
    import gc
    import torch

    root = getattr(model, "model", model)
    freed = []
    for attr in ("vision_tower", "embed_vision", "audio_tower", "embed_audio"):
        mod = getattr(root, attr, None)
        if mod is None:
            continue
        n = sum(p.numel() for p in mod.parameters())
        setattr(root, attr, None)
        freed.append(f"{attr}~{n * 2 / 1e9:.2f}GB")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if freed:
        print(f"dropped unused MM towers: {', '.join(freed)}")


def _rss_gb():
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return -1.0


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


# Vision tower uses Gemma4ClippableLinear (unsupported by PEFT). Exclude it;
# PEFT exclude_modules uses re.fullmatch on the full module key.
VISION_EXCLUDE_REGEX = r".*vision_tower.*"


def detect_target_modules(model, wanted=()):
    """Find real LoRA target modules in the base model (spec §8)."""
    full_names = [n for n, _ in model.named_modules()]
    leaf_names = {n.rsplit(".", 1)[-1] for n in full_names}
    if wanted:
        found = [w for w in wanted if w in leaf_names]
    else:
        found = sorted(STOP_PROJ & leaf_names)
    lm_hits = [n for n in full_names
               if "language_model" in n
               and n.rsplit(".", 1)[-1] in (set(found) if found else STOP_PROJ)]
    if len(found) < 4 or len(lm_hits) < 4:
        avail = sorted(n for n in leaf_names if "proj" in n or "mlp" in n)
        sys.exit(f"FATAL: only {found!r} match / {len(lm_hits)} LM hits. "
                 f"Available projection-like modules: {avail}. "
                 "LoRA on the wrong modules silently trains nothing useful — "
                 "pass target_modules explicitly in config.yaml.")
    print(f"LoRA target modules ({len(found)}): {found}")
    print(f"    exclude_modules={VISION_EXCLUDE_REGEX!r} "
          f"({len(lm_hits)} language_model hits)")
    return found


def _as_token_id_list(ids):
    """Normalize apply_chat_template output to a flat list[int]."""
    if ids is None:
        return []
    if hasattr(ids, "input_ids"):  # BatchEncoding
        ids = ids["input_ids"]
    if hasattr(ids, "ids") and not isinstance(ids, (list, tuple)):
        # tokenizers.Encoding
        ids = ids.ids
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return [int(x) for x in ids]


def render_messages(tokenizer, messages, inline_toolcalls):
    """(ids, assistant_token_mask) — mask for completion-only loss.

    Uses the template's assistant-token mask when available and nonzero;
    falls back to per-turn sentinel rendering.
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
            # Gemma chat template has no native "tool" role — map to user.
            if m.get("role") == "tool":
                name = m.get("name") or "tool"
                m = {"role": "user",
                     "content": f"<tool_response name=\"{name}\">\n"
                                f"{m.get('content') or ''}\n"
                                f"</tool_response>"}
            msgs.append(m)
    else:
        msgs = messages
    try:
        out = tokenizer.apply_chat_template(
            msgs, tokenize=True, return_dict=True,
            return_assistant_tokens_mask=True)
        ids = _as_token_id_list(out.get("input_ids"))
        raw_mask = out.get("assistant_masks")
        if raw_mask is not None and ids:
            if isinstance(raw_mask, list) and raw_mask and isinstance(
                    raw_mask[0], list):
                raw_mask = raw_mask[0]
            if hasattr(raw_mask, "tolist"):
                raw_mask = raw_mask.tolist()
            mask = [int(x) for x in raw_mask]
            if len(mask) == len(ids) and sum(mask) > 0:
                return ids, mask
    except Exception:  # noqa: BLE001
        pass
    # fallback: prefix-diff masking (template has no {% generation %})
    ids_full = _as_token_id_list(tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=False))
    mask = [0] * len(ids_full)
    prev_len = 0
    for i in range(len(msgs)):
        cur = _as_token_id_list(tokenizer.apply_chat_template(
            msgs[:i + 1], tokenize=True, add_generation_prompt=False))
        # Longest common prefix with previous prefix render
        b = 0
        while b < prev_len and b < len(cur) and ids_full[b] == cur[b]:
            b += 1
        # Prefer matching against ids_full growth for this turn
        turn_start = min(prev_len, len(ids_full))
        turn_end = min(len(cur), len(ids_full))
        if msgs[i].get("role") == "assistant":
            for k in range(turn_start, turn_end):
                mask[k] = 1
        prev_len = turn_end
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
            # Gemma4 multimodal forward requires mm_token_type_ids in train;
            # 0 = text tokens (we have no image/audio in SWE trajectories).
            mm = torch.zeros_like(inp)
            return {"input_ids": inp, "attention_mask": attn,
                    "mm_token_type_ids": mm, "labels": lab}

    class DS:
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    use_gc = bool(cfg.get("grad_checkpointing", True))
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
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=1,
        seed=cfg.get("seed", 1337),
        dataloader_num_workers=0,
        report_to=[],
        gradient_checkpointing=use_gc,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_gc else None,
        optim="adamw_torch",
        max_grad_norm=1.0,
    )
    lora = LoraConfig(
        r=int(cfg.get("rank", 16)),
        lora_alpha=int(cfg.get("alpha", 2 * cfg.get("rank", 16))),
        lora_dropout=float(cfg.get("dropout", 0.05)),
        target_modules=targets,
        exclude_modules=VISION_EXCLUDE_REGEX,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    # PEFT freezes base weights; without input grads, checkpointing is a no-op
    # and activation RAM blows past 128GB unified (SIGKILL 137 after step 1).
    if use_gc:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    for cfg_obj in (getattr(model, "config", None),
                    getattr(getattr(model, "get_base_model", lambda: None)(),
                            "config", None)):
        if cfg_obj is not None and hasattr(cfg_obj, "use_cache"):
            cfg_obj.use_cache = False
    print(f"RSS after LoRA wrap: {_rss_gb():.1f} GB | "
          f"grad_checkpointing={use_gc} MAX_LEN={MAX_LEN}")

    from transformers import TrainerCallback

    class _Rss(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):  # noqa: ARG002
            if state.global_step <= 3 or state.global_step % 5 == 0:
                print(f"RSS step {state.global_step}: {_rss_gb():.1f} GB",
                      flush=True)

    trainer = Trainer(model=model, args=args_t,
                      train_dataset=DS(samples),
                      data_collator=Collator(),
                      callbacks=[_Rss()])
    trainer.train(resume_from_checkpoint=args.resume)
    model.save_pretrained(args.out)  # PEFT format: safetensors + adapter_config
    tokenizer.save_pretrained(args.out)
    print(f"adapter saved -> {args.out} | RSS={_rss_gb():.1f} GB")


if __name__ == "__main__":
    main()
