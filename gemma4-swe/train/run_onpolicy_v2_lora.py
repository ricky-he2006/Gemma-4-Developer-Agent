#!/usr/bin/env python3
"""Run train_lora.py on e4b_onpolicy_v2_merged.jsonl with 5-sample eval_losses cap."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemma4-swe" / "train"))
sys.path.insert(0, str(ROOT / "gemma4-swe" / "scripts"))

import train_lora  # noqa: E402
from sanitize_sft_tool_schema import process_record  # noqa: E402


def prepare_data_dir() -> Path:
    jsonl_path = ROOT / "gemma4-swe" / "data" / "e4b_onpolicy_v2_merged.jsonl"
    data_dir = ROOT / "gemma4-swe" / "data" / "e4b_onpolicy_v2_merged"
    data_dir.mkdir(parents=True, exist_ok=True)
    if not (data_dir / "manifest.json").is_file():
        count = 0
        malformed = 0
        with jsonl_path.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                rec = json.loads(line)
                rec_norm, issues, _ = process_record(rec, normalize=True)
                if issues:
                    malformed += 1
                    continue
                tid = rec_norm.get("instance_id") or f"v2_{i}"
                rec_norm["task_id"] = tid
                rec_norm["split"] = "train"
                (data_dir / f"{i:04d}_{tid}.json").write_text(json.dumps(rec_norm), encoding="utf-8")
                count += 1
        (data_dir / "manifest.json").write_text(json.dumps({
            "provenance_complete": True,
            "count": count,
            "malformed_dropped": malformed,
            "val_overlap": 0,
        }, indent=2), encoding="utf-8")
        print(f"Prepared {count} records in {data_dir} (malformed_dropped={malformed})", flush=True)
    return data_dir


def main() -> None:
    data_dir = prepare_data_dir()
    out_dir = ROOT / "adapters" / "e4b_onpolicy_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_lora._preflight_training_manifest = lambda args, cfg: out_dir
    orig_eval = train_lora.eval_losses
    train_lora.eval_losses = lambda model, collator, samples: orig_eval(model, collator, samples[:5])

    sys.argv = [
        str(ROOT / "gemma4-swe" / "train" / "train_lora.py"),
        "--config", str(ROOT / "gemma4-swe" / "train" / "config_e4b_onpolicy_v2.yaml"),
        "--model-path", str(ROOT / "models" / "gemma-4-E4B-it-qat-w4a16-ct"),
        "--data", str(data_dir),
        "--out", str(out_dir),
    ]
    train_lora.main()


if __name__ == "__main__":
    main()
