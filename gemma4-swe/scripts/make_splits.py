#!/usr/bin/env python3
"""Materialize the frozen split into train/validation JSONL files.

Reads  local_verify/split.json  (91 dev / 38 val, created by make_split.py)
and  gemma-4-developer-agent/tasks.jsonl,
writes data/splits/train.jsonl and data/splits/validation.jsonl with a
`split` marker. The validation file is FROZEN from the moment it is
written: no training data, prompt, budget, or LoRA change may be motivated
by its results (see local_verify/eval_protocol.md).

Usage:  python scripts/make_splits.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
TASKS = os.path.join(PROJ, "gemma-4-developer-agent", "tasks.jsonl")
SPLIT = os.path.join(PROJ, "local_verify", "split.json")
OUT = os.path.join(os.path.dirname(HERE), "data", "splits")


def main():
    with open(SPLIT, encoding="utf-8") as f:
        split = json.load(f)
    dev, val = set(split["dev"]), set(split["val"])
    with open(TASKS, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]

    os.makedirs(OUT, exist_ok=True)
    counts = {}
    for label, ids in (("train", dev), ("validation", val)):
        path = os.path.join(OUT, f"{label}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for t in tasks:
                if t["instance_id"] in ids:
                    row = dict(t)
                    row["split"] = label
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[label] = counts.get(label, 0) + 1

    print(f"wrote {OUT}/train.jsonl ({counts.get('train', 0)} tasks) and "
          f"{OUT}/validation.jsonl ({counts.get('validation', 0)} tasks) — "
          "validation is now FROZEN")


if __name__ == "__main__":
    main()
