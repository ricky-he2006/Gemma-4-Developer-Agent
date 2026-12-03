#!/usr/bin/env python3
"""Export gold-verified solves as oracle SFT trajectories.

Uses the merged-PR ``patch`` from tasks.jsonl (the online solution) that
``gold_verify_remaining.py`` already privately resolved. Builds grounded
search→read→edit→submit trajectories via ``build_trajectories.build_messages``
(privileged gold at curation time only — same idea as P2T / SWE gold SFT).

Also merges any DeepSeek blind/feedback solves from the teacher root so the
train set mixes agent trajectories + gold oracle fills.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
PROJ = PIPE.parent
sys.path.insert(0, str(HERE))

import build_trajectories as bt  # noqa: E402
from export_glm_teacher_sft import (  # noqa: E402
    BUDGET,
    HOLDOUT,
    SYSTEM_MD,
    _hidden_resolved,
    _load_split,
    _pick_solved_attempt,
    _problem,
    raw_to_messages,
)

TASKS_JSONL = PROJ / "gemma-4-developer-agent" / "tasks.jsonl"
OUT_DEFAULT = PIPE / "data" / "gold_oracle_sft"


def load_tasks() -> dict[str, dict]:
    out: dict[str, dict] = {}
    with TASKS_JSONL.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                out[row["instance_id"]] = row
    return out


def gold_resolved_ids(root: Path) -> list[str]:
    ids = []
    for meta in sorted(root.glob("*/gold_verified/meta.json")):
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if m.get("resolved"):
            ids.append(meta.parent.parent.name)
    return ids


def export_agent_solve(tid_dir: Path, system: str, split_dev: set, split_val: set) -> dict | None:
    picked = _pick_solved_attempt(tid_dir)
    if not picked:
        return None
    att, el, role = picked
    tid = tid_dir.name
    problem = _problem(tid)
    user = (
        f"{BUDGET}\n\nOffline environment: no network, no pip install. "
        f"Work only under /workspace.\n\nIssue:\n{problem}"
    )
    diff = ""
    for name in ("blind_final.diff", "final.diff"):
        dp = att / name
        if dp.is_file() and dp.stat().st_size > 10:
            diff = dp.read_text(encoding="utf-8", errors="replace")
            break
    messages, stats = raw_to_messages(
        att / "raw_trajectory.jsonl", system, user, final_diff=diff,
    )
    if stats["edits"] < 1 or stats["submits"] < 1:
        return None
    if tid in split_val:
        split = "val"
    elif tid in split_dev:
        split = "train"
    else:
        split = "train"
    return {
        "task_id": tid,
        "split": split,
        "origin_split": "dev" if tid in split_dev else ("val" if tid in split_val else "other"),
        "source": "deepseek_agent_solve",
        "role": role,
        "attempt": att.name,
        "eligibility": {
            "solution_eligible": bool(el.get("solution_eligible")),
            "blind_resolved": el.get("blind_resolved"),
            "blind_feedback_resolved": el.get("blind_feedback_resolved"),
            "dataset_class": role,
            "hidden_resolved": _hidden_resolved(att),
        },
        "messages": messages,
        "metrics": stats,
    }


def export_gold_oracle(task: dict, system: str, split_dev: set, split_val: set,
                       tmp_base: str) -> dict | None:
    tid = task["instance_id"]
    repo_root = bt.unpack_snapshot(tid, tmp_base)
    try:
        msgs, metrics = bt.build_messages(task, repo_root)
    finally:
        parent = os.path.dirname(repo_root)
        if parent == os.path.join(tmp_base, tid):
            shutil.rmtree(parent, ignore_errors=True)
    if msgs is None:
        return {"_skip": True, "task_id": tid, "reason": metrics.get("error")}
    # Prepend system to match train_lora / glm export shape.
    if not msgs or msgs[0].get("role") != "system":
        msgs = [{"role": "system", "content": system}] + list(msgs)
    if tid in split_val:
        split = "val"
    elif tid in split_dev:
        split = "train"
    else:
        split = "train"
    return {
        "task_id": tid,
        "repo": task.get("repo"),
        "split": split,
        "origin_split": "dev" if tid in split_dev else ("val" if tid in split_val else "other"),
        "source": "gold_oracle_merged_pr",
        "role": "oracle_assisted",
        "eligibility": {
            "solution_eligible": False,  # gold-assisted — not pristine blind
            "dataset_class": "oracle_assisted",
            "gold_verified": True,
        },
        "messages": msgs,
        "metrics": metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root-dir", default="results/deepseek_v41_teacher_v1")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--only-gold", action="store_true",
                    help="skip agent trajectories; gold-oracle only")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root_dir)
    if not root.is_absolute():
        root = PROJ / root
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJ / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.json"):
        if old.name != "manifest.json":
            old.unlink()

    system = SYSTEM_MD.read_text(encoding="utf-8")
    split_dev, split_val = _load_split()
    tasks = load_tasks()
    gold_ids = gold_resolved_ids(root)
    if args.limit:
        gold_ids = gold_ids[: args.limit]

    written = []
    skipped = []
    n_agent = n_gold = 0

    # Prefer agent solves when available; fill gaps with gold oracle.
    agent_done: set[str] = set()
    if not args.only_gold:
        for tid_dir in sorted(root.iterdir()):
            if not tid_dir.is_dir() or tid_dir.name.startswith("_"):
                continue
            tid = tid_dir.name
            if tid in HOLDOUT:
                skipped.append({"task": tid, "reason": "holdout"})
                continue
            rec = export_agent_solve(tid_dir, system, split_dev, split_val)
            if not rec:
                continue
            (out_dir / f"{tid}.json").write_text(
                json.dumps(rec, indent=2), encoding="utf-8"
            )
            written.append({"task": tid, "split": rec["split"], "source": rec["source"],
                            "role": rec["role"]})
            agent_done.add(tid)
            n_agent += 1

    tmp_base = tempfile.mkdtemp(prefix="gold_sft_")
    try:
        for tid in gold_ids:
            if tid in HOLDOUT:
                skipped.append({"task": tid, "reason": "holdout"})
                continue
            if tid in agent_done:
                continue  # keep real agent trajectory
            task = tasks.get(tid)
            if not task:
                skipped.append({"task": tid, "reason": "missing_task_row"})
                continue
            try:
                rec = export_gold_oracle(task, system, split_dev, split_val, tmp_base)
            except Exception as exc:  # noqa: BLE001
                skipped.append({"task": tid, "reason": repr(exc)})
                print(f"FAIL {tid}: {exc!r}", flush=True)
                continue
            if not rec or rec.get("_skip"):
                skipped.append({"task": tid, "reason": (rec or {}).get("reason", "build_failed")})
                continue
            (out_dir / f"{tid}.json").write_text(
                json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            written.append({"task": tid, "split": rec["split"], "source": rec["source"],
                            "role": rec["role"]})
            n_gold += 1
            print(f"ok gold {tid} edits={rec['metrics'].get('edits')}", flush=True)
    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)

    manifest = {
        "n": len(written),
        "n_train": sum(1 for w in written if w["split"] == "train"),
        "n_val": sum(1 for w in written if w["split"] == "val"),
        "n_agent": n_agent,
        "n_gold_oracle": n_gold,
        "written": written,
        "skipped": skipped,
        "note": (
            "Gold = merged PR from tasks.jsonl after private_evaluate pass. "
            "Oracle trajectories are privileged-curation SFT (not inference-time "
            "leakage). Agent solves preferred over gold when both exist."
        ),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("n", "n_train", "n_val", "n_agent", "n_gold_oracle")}, indent=2))
    print(f"wrote → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
