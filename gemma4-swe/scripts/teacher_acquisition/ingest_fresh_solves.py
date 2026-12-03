#!/usr/bin/env python3
"""Ingest fresh teacher successes from results/teacher_acquisition_v1/glm_fresh.

Only tasks in acquisition_pool.need_fresh_teacher (or fail_tasks).
Compress + causal-validate. Does not train.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ingest_existing_bank import ingest_tree  # noqa: E402
from validate_causal import main as validate_main  # noqa: E402

PIPE = HERE.parents[1]
PROJ = PIPE.parent
OUT = PIPE / "data" / "teacher_acquisition_v1"
REPORTS = OUT / "reports"
FRESH = PROJ / "results" / "teacher_acquisition_v1" / "glm_fresh"
SPLIT = PROJ / "local_verify" / "split.json"


def classify_failure(att: Path) -> str:
    """Best-effort failure taxonomy for unsolved attempts."""
    meta_p = att / "metadata.json"
    el_p = att / "eligibility.json"
    text = ""
    if meta_p.is_file():
        text += meta_p.read_text(encoding="utf-8", errors="replace")
    if el_p.is_file():
        text += el_p.read_text(encoding="utf-8", errors="replace")
    # scan last raw lines
    raw = att / "raw_trajectory.jsonl"
    if raw.is_file():
        lines = raw.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        text += "\n".join(lines)
    t = text.lower()
    if "timeout" in t or "wall" in t:
        return "TIMEOUT"
    if "tool" in t and ("error" in t or "failed" in t):
        return "TOOL_FAILURE"
    if "pytest" in t and ("fail" in t or "error" in t):
        if "edit_file" in t:
            return "INCOMPLETE_FIX"
        return "TEST_SELECTION"
    if "edit_file" not in t and "write_file" not in t:
        if "grep" in t or "read_file" in t:
            return "LOCALIZATION"
        return "RCA"
    if "edit_file" in t:
        return "PATCH_IMPLEMENTATION"
    return "OTHER"


def update_fresh_stats(pool: dict) -> dict:
    stats = {
        "uncovered_attempted": [],
        "total_attempts": 0,
        "attempt1_solves": [],
        "attempt2_solves": [],
        "attempt3_solves": [],
        "still_unsolved": [],
        "failure_classes": {},
        "teacher_solve_rate": None,
    }
    if not FRESH.is_dir():
        return stats
    need = set(pool.get("need_fresh_teacher") or pool.get("fail_tasks") or [])
    from collections import Counter

    fail_cls: Counter = Counter()
    attempted = []
    for tid_dir in sorted(FRESH.iterdir()):
        if not tid_dir.is_dir() or tid_dir.name.startswith("_"):
            continue
        tid = tid_dir.name
        if need and tid not in need:
            continue
        atts = sorted(
            tid_dir.glob("attempt_*"),
            key=lambda p: int(p.name.split("_")[1]),
        )
        if not atts:
            continue
        attempted.append(tid)
        solved_attempt = None
        for att in atts:
            stats["total_attempts"] += 1
            elp = att / "eligibility.json"
            if not elp.is_file():
                continue
            el = json.loads(elp.read_text(encoding="utf-8"))
            ok = bool(el.get("blind_resolved") or el.get("blind_feedback_resolved"))
            if ok and not el.get("oracle_exposed"):
                solved_attempt = int(att.name.split("_")[1])
                break
            fail_cls[classify_failure(att)] += 1
        if solved_attempt == 1:
            stats["attempt1_solves"].append(tid)
        elif solved_attempt == 2:
            stats["attempt2_solves"].append(tid)
        elif solved_attempt == 3:
            stats["attempt3_solves"].append(tid)
        else:
            stats["still_unsolved"].append(tid)
    stats["uncovered_attempted"] = attempted
    n_sol = (
        len(stats["attempt1_solves"])
        + len(stats["attempt2_solves"])
        + len(stats["attempt3_solves"])
    )
    stats["n_solved"] = n_sol
    stats["teacher_solve_rate"] = round(n_sol / len(attempted), 4) if attempted else None
    stats["failure_classes"] = dict(fail_cls)
    (REPORTS / "fresh_mining_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main() -> None:
    pool_path = OUT / "acquisition_pool.json"
    if not pool_path.is_file():
        raise SystemExit("acquisition_pool.json missing — finalize v3 matrix first")
    pool = json.loads(pool_path.read_text())
    split = json.loads(SPLIT.read_text())
    dev, val = set(split["dev"]), set(split["val"])

    if FRESH.is_dir():
        rows = ingest_tree(FRESH, "glm_structured_teacher_v2_fresh", dev, val)
        # Only keep compressed for need_fresh that are now in fail∩teacher
        print(f"fresh ingest rows={len(rows)}")
    stats = update_fresh_stats(pool)
    print(json.dumps({k: stats[k] for k in stats if not isinstance(stats[k], list)}, indent=2))
    print("solved", stats.get("n_solved"), "attempted", len(stats.get("uncovered_attempted") or []))
    validate_main()


if __name__ == "__main__":
    main()
