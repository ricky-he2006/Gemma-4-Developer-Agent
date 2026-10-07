#!/usr/bin/env python3
"""Deterministic stratified dev/val split of the published tasks (~70/30).

Stratified by repo, val spread evenly across each repo's sorted id list
(no RNG — fully reproducible). The val set is NEVER used for tuning; it is
only the go/no-go gate before a Kaggle submission (see eval_protocol.md).

Usage:
  python local_verify/make_split.py
Writes: local_verify/split.json
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TASKS = os.path.join(ROOT, "gemma-4-developer-agent", "tasks.jsonl")


def main():
    with open(TASKS, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]

    by_repo = {}
    for t in tasks:
        by_repo.setdefault(t["repo"], []).append(t["instance_id"])

    dev, val, val_by_repo = [], [], {}
    for repo in sorted(by_repo):
        ids = sorted(by_repo[repo])
        val_ids = set()
        if len(ids) > 1:
            n_val = max(1, round(len(ids) * 0.30))
            step = len(ids) / n_val
            val_ids = {ids[min(int((i + 0.5) * step), len(ids) - 1)] for i in range(n_val)}
        val_by_repo[repo] = sorted(val_ids)
        for tid in ids:
            (val if tid in val_ids else dev).append(tid)

    out = {
        "n_total": len(tasks),
        "n_dev": len(dev),
        "n_val": len(val),
        "dev": sorted(dev),
        "val": sorted(val),
        "val_by_repo": val_by_repo,
        "rule": "stratified ~30% val per repo, evenly spread over sorted ids; "
                "val is reserved for go/no-go scoring, never for tuning",
    }
    dest = os.path.join(HERE, "split.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {dest}: dev={out['n_dev']} val={out['n_val']} "
          f"(val/repo: {{{', '.join(f'{k.split('/')[1]}:{len(v)}' for k, v in val_by_repo.items())}}})")


if __name__ == "__main__":
    main()
