#!/usr/bin/env python3
"""Run fresh GLM teacher attempts on acquisition tasks lacking a genuine solve.

Respects attempt policy:
  attempt 1 fresh → stop on hidden PASS
  attempt 2 fresh → if meaningful progress, optional attempt 3
Hard resource ceilings via glm_structured orchestrator defaults.

Usage (after acquisition_pool.json exists):
  python gemma4-swe/scripts/teacher_acquisition/run_teacher_acquisition.py \
      [--dry-run] [--limit N]

Does NOT train. Writes under results/teacher_acquisition_v1/glm_fresh/.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[1]  # gemma4-swe
PROJ = PIPE.parent  # repo root
POOL = PIPE / "data" / "teacher_acquisition_v1" / "acquisition_pool.json"
OUT_ROOT = PROJ / "results" / "teacher_acquisition_v1" / "glm_fresh"
SWEEP = PIPE / "scripts" / "glm_structured_sweep.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=1)
    args = ap.parse_args()

    if not POOL.is_file():
        raise SystemExit(
            f"missing {POOL}\n"
            "Finish results/v3_dev_matrix then run finalize_acquisition_pool.py"
        )
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    tasks = list(pool.get("need_fresh_teacher") or [])
    if args.limit > 0:
        tasks = tasks[: args.limit]

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    task_file = OUT_ROOT / "todo_tasks.json"
    task_file.write_text(json.dumps({"n": len(tasks), "tasks": tasks}, indent=2) + "\n")
    print(f"fresh teacher targets: {len(tasks)}")
    if args.dry_run or not tasks:
        for t in tasks[:30]:
            print(" ", t)
        if len(tasks) > 30:
            print(f"  ... +{len(tasks)-30} more")
        return

    # Reuse structured sweep with bounded attempts (independent_blind=2 default).
    # Note: z-ai/glm-5.3 returned NIM HTTP 410 Gone (2026-11-10); use a live model.
    env = os.environ.copy()
    model = env.get("TEACHER_MODEL") or "nvidia/nemotron-3-ultra-550b-a55b"
    env["TEACHER_MODEL"] = model
    cmd = [
        sys.executable,
        str(SWEEP),
        "--root-dir",
        str(OUT_ROOT),
        "--concurrency",
        str(args.concurrency),
        "--until-solved",
        "--max-attempts",
        "3",
        "--model",
        model,
        "--dev-only",
        "--only",
        *tasks,
    ]
    print("exec:", " ".join(cmd[:10]), f"... --only ({len(tasks)} tasks)")
    subprocess.check_call(cmd, cwd=str(PROJ), env=env)


if __name__ == "__main__":
    main()
