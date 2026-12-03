#!/usr/bin/env python3
"""Retry still-open missing tasks with DeepSeek V4.1 Flash + same-repo inspiration.

Uses the structured teacher (locator→RCA→solver→review) via NIM proxy.
Inspiration briefs (file patterns from solved siblings) are appended to the
problem statement for teacher curation only.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ / "local_verify"))

import glm_structured_pilot as pilot  # noqa: E402
from glm_structured.orchestrator import DEFAULT_BUDGETS, run_attempt  # noqa: E402

OUT = PROJ / "results" / "inspire_missing24"
ROOT = OUT / "deepseek"
LOG = OUT / "deepseek_inspire.log"
MODEL = os.environ.get("TEACHER_MODEL", "deepseek-ai/deepseek-v4.1-flash")


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_task_inspired(tid: str, briefs: dict[str, str]) -> dict:
    task = dict(pilot.load_task(tid))
    brief = (briefs.get(tid) or "").strip()
    if brief:
        task["problem_statement"] = (
            (task.get("problem_statement") or "").rstrip()
            + "\n\n" + brief + "\n"
        )
    return task


def work_deepseek(tid: str, briefs: dict[str, str], max_indep: int = 2,
                  do_recovery: bool = True) -> dict:
    """Up to max_indep blind attempts + optional forensic recovery."""
    task_dir = ROOT / tid
    task_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "task": tid,
        "model": MODEL,
        "inspired": True,
        "attempts": [],
        "solved_attempt": None,
    }
    # resume if already solved
    for meta_path in sorted(task_dir.glob("attempt_*/eligibility.json")):
        el = json.loads(meta_path.read_text(encoding="utf-8"))
        if el.get("blind_resolved") or el.get("blind_feedback_resolved"):
            rec["solved_attempt"] = int(meta_path.parent.name.split("_")[-1])
            log(f"{tid}: already solved attempt={rec['solved_attempt']}")
            (task_dir / "task.json").write_text(json.dumps(rec, indent=2))
            return rec

    task = load_task_inspired(tid, briefs)
    indep_fails = 0

    for attempt in range(1, max_indep + 1):
        att = task_dir / f"attempt_{attempt}"
        if (att / "eligibility.json").is_file():
            el = json.loads((att / "eligibility.json").read_text())
            if el.get("blind_resolved"):
                rec["solved_attempt"] = attempt
                (task_dir / "task.json").write_text(json.dumps(rec, indent=2))
                return rec
            # incomplete/failed — clear and retry
            import shutil
            shutil.rmtree(att, ignore_errors=True)

        log(f"{tid} attempt {attempt}/{max_indep}: deepseek blind_independent")
        meta = run_attempt(
            task, attempt, ROOT, budgets=DEFAULT_BUDGETS,
            mode="blind_independent",
        )
        rec["attempts"].append(meta)
        el = meta.get("eligibility") or {}
        log(
            f"{tid} attempt {attempt}: blind={el.get('blind_resolved')} "
            f"status={meta.get('status')} runtime={meta.get('runtime_seconds')}s"
        )
        (task_dir / "task.json").write_text(json.dumps(rec, indent=2))
        if el.get("blind_resolved"):
            rec["solved_attempt"] = attempt
            (task_dir / "task.json").write_text(json.dumps(rec, indent=2))
            return rec
        indep_fails += 1

    if do_recovery and indep_fails >= 2:
        from glm_structured.forensic import load_attempt_bundle, run_forensic_review
        forensic_dir = task_dir / "forensic_review"
        forensic_path = forensic_dir / "forensic_review.json"
        if forensic_path.is_file():
            forensic = json.loads(forensic_path.read_text(encoding="utf-8"))
        else:
            log(f"{tid}: forensic reviewer")
            bundles = [
                load_attempt_bundle(task_dir / f"attempt_{i}")
                for i in range(1, max_indep + 1)
            ]
            forensic = run_forensic_review(
                problem=task.get("problem_statement") or "",
                attempt_bundles=bundles,
                out_dir=forensic_dir,
            )
        attempt = max_indep + 1
        log(f"{tid} attempt {attempt}: deepseek blind_feedback_recovery")
        meta = run_attempt(
            task, attempt, ROOT, budgets=DEFAULT_BUDGETS,
            mode="blind_feedback_recovery",
            forensic_analysis=forensic,
        )
        rec["attempts"].append(meta)
        el = meta.get("eligibility") or {}
        log(
            f"{tid} attempt {attempt}: feedback={el.get('blind_feedback_resolved')} "
            f"status={meta.get('status')}"
        )
        if el.get("blind_feedback_resolved"):
            rec["solved_attempt"] = attempt
        (task_dir / "task.json").write_text(json.dumps(rec, indent=2))

    return rec


def main() -> None:
    os.environ["TEACHER_MODEL"] = MODEL
    # Load .env for NVIDIA_API_KEY into process + proxy
    env_file = PROJ / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())

    still_path = OUT / "still_open.json"
    briefs_path = OUT / "inspiration_briefs.json"
    gold_ok_path = OUT / "gold_ok.json"

    still = json.loads(still_path.read_text())["tasks"]
    # drop anything gold already solved in inspire gold/
    gold_ok = []
    gold_root = OUT / "gold"
    if gold_root.exists():
        for meta in gold_root.glob("*/gold_verified/meta.json"):
            d = json.loads(meta.read_text())
            if d.get("resolved"):
                gold_ok.append(meta.parent.parent.name)
    if gold_ok_path.exists():
        gold_ok = list(set(gold_ok) | set(json.loads(gold_ok_path.read_text()).get("tasks") or []))
    gold_ok_path.write_text(json.dumps({"n": len(gold_ok), "tasks": sorted(set(gold_ok))}, indent=2))

    still = [t for t in still if t not in set(gold_ok)]
    briefs = json.loads(briefs_path.read_text()) if briefs_path.exists() else {}

    concurrency = int(os.environ.get("INSPIRE_CONCURRENCY", "3"))
    log(f"DeepSeek inspire start model={MODEL} tasks={len(still)} "
        f"gold_already={len(gold_ok)} concurrency={concurrency}")

    pilot.ensure_proxy()
    ROOT.mkdir(parents=True, exist_ok=True)

    records = []
    solved = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = {ex.submit(work_deepseek, tid, briefs): tid for tid in still}
        for fut in as_completed(futs):
            tid = futs[fut]
            try:
                rec = fut.result()
            except Exception as exc:  # noqa: BLE001
                rec = {"task": tid, "crash": repr(exc), "solved_attempt": None}
                log(f"{tid}: CRASH {exc!r}")
            records.append(rec)
            if rec.get("solved_attempt"):
                solved.append(tid)
                log(f"{tid}: SOLVED")

    summary = {
        "model": MODEL,
        "gold_ok": sorted(set(gold_ok)),
        "deepseek_ok": sorted(solved),
        "attempted": len(records),
        "remaining": [t for t in still if t not in set(solved)],
        "records": records,
    }
    (OUT / "deepseek_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"DONE deepseek_ok={len(solved)} remaining={len(summary['remaining'])} "
        f"gold_ok={len(gold_ok)}")


if __name__ == "__main__":
    main()
