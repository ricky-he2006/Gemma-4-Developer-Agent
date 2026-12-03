#!/usr/bin/env python3
"""Conservative DPO pass (beta=0.1, lr=5e-6, 1 epoch) initialized from adapters/e4b_onpolicy_v2."""
import json
import pathlib
import sys

from datasets import Dataset
from peft import PeftModel
from trl import DPOConfig, DPOTrainer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemma4-swe/train"))
import train_lora as tl  # noqa: E402


def main() -> None:
    tl.set_seed(1337)
    cfg = {
        "qat": True,
        "attn": "sdpa",
        "materialize_weights": True,
        "grad_checkpointing": True,
    }
    model_path = str(ROOT / "models/gemma-4-E4B-it-qat-w4a16-ct")
    init_adapter = str(ROOT / "adapters/e4b_onpolicy_v2")
    out_dir = str(ROOT / "adapters/exp_G003_e4b_dpo")

    model, tokenizer = tl.load_base(model_path, cfg)
    tl.drop_unused_mm_towers(model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    rows = [
        json.loads(l)
        for l in (ROOT / "experiments/exp_G003_dpo/pairs.jsonl").read_text().splitlines()
        if l.strip()
    ]
    ds = Dataset.from_list([
        {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
        for r in rows
    ])
    print(f"Loaded {len(ds)} DPO pairs", flush=True)

    dpo_args = DPOConfig(
        output_dir=out_dir,
        beta=0.1,
        learning_rate=5e-6,
        num_train_epochs=1.0,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        max_length=4096,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        seed=1337,
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # PEFT adapter: DPOTrainer uses disabled adapter as ref
        args=dpo_args,
        train_dataset=ds,
        processing_class=tokenizer,
    )
    trainer.train()
    model.save_pretrained(out_dir)
    print(f"Saved DPO adapter -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
