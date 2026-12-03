#!/usr/bin/env python3
"""Apply gold patches and private-eval remaining tasks.

These Kaggle/SWE tasks already embed the merged GitHub PR as ``patch`` —
that *is* the online solution. Blind teachers plateau; this verifies the
gold ceiling and writes train-ready artifacts under each task dir:

  gold_verified/report.json
  gold_verified/final.diff
  gold_verified/meta.json   (resolved=true → usable as supervised target)

Does NOT call NIM. Safe to run while other teachers are idle.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ / "local_verify"))

from glm_structured.evaluate import private_evaluate  # noqa: E402

TASKS_JSONL = PROJ / "gemma-4-developer-agent" / "tasks.jsonl"


def load_tasks() -> dict[str, dict]:
    out: dict[str, dict] = {}
    with TASKS_JSONL.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                out[row["instance_id"]] = row
    return out


def already_agent_solved(root: Path, tid: str) -> bool:
    d = root / tid
    if not d.is_dir():
        return False
    for ep in d.glob("attempt_*/eligibility.json"):
        el = json.loads(ep.read_text(encoding="utf-8"))
        if el.get("blind_resolved") or el.get("blind_feedback_resolved"):
            return True
    return False


def verify_one(tid: str, task: dict, root: Path) -> dict:
    outdir = root / tid / "gold_verified"
    gold = task.get("patch") or ""
    meta = {
        "task": tid,
        "repo": task.get("repo"),
        "gold_bytes": len(gold),
        "source": "tasks.jsonl patch (merged PR)",
    }
    if not gold.strip():
        meta.update({"resolved": False, "error": "empty gold patch"})
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    t0 = time.time()
    report = private_evaluate(task, gold, outdir)
    meta.update({
        "resolved": bool(report.get("resolved")),
        "runtime_seconds": round(time.time() - t0, 1),
        "report_keys": sorted(report.keys()),
        "error": report.get("error"),
        "pytest_exit_code": report.get("pytest_exit_code"),
    })
    (outdir / "final.diff").write_text(gold, encoding="utf-8")
    (outdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # private_evaluate already writes report.json inside outdir
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root-dir", default="results/deepseek_v41_teacher_v1")
    ap.add_argument("--unsolved-json", default=None,
                    help="default: <root>/_unsolved.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--include-already-solved", action="store_true",
                    help="also re-verify tasks the agent already solved")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--no-skip-existing", action="store_false", dest="skip_existing")
    args = ap.parse_args()

    root = Path(args.root_dir)
    if not root.is_absolute():
        root = PROJ / root
    root.mkdir(parents=True, exist_ok=True)

    unsolved_path = Path(args.unsolved_json) if args.unsolved_json else root / "_unsolved.json"
    pool = json.loads(unsolved_path.read_text(encoding="utf-8"))["tasks"]
    if args.only:
        pool = [t for t in pool if t in set(args.only)]

    tasks = load_tasks()
    todo = []
    for tid in pool:
        if tid not in tasks:
            print(f"SKIP missing task row: {tid}", flush=True)
            continue
        if not args.include_already_solved and already_agent_solved(root, tid):
            continue
        meta_path = root / tid / "gold_verified" / "meta.json"
        if args.skip_existing and meta_path.is_file():
            continue
        todo.append(tid)

    print(f"gold-verify start n={len(todo)} workers={args.workers} root={root}", flush=True)
    results: list[dict] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(verify_one, tid, tasks[tid], root): tid for tid in todo}
        for fut in as_completed(futs):
            tid = futs[fut]
            try:
                meta = fut.result()
            except Exception as exc:  # noqa: BLE001
                meta = {"task": tid, "resolved": False, "error": repr(exc)}
                print(f"FAIL {tid}: {exc!r}", flush=True)
            results.append(meta)
            ok = sum(1 for r in results if r.get("resolved"))
            print(
                f"progress {len(results)}/{len(todo)} resolved={ok} "
                f"last={tid} ok={bool(meta.get('resolved'))} "
                f"{meta.get('runtime_seconds')}s",
                flush=True,
            )

    ok = [r for r in results if r.get("resolved")]
    bad = [r for r in results if not r.get("resolved")]
    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_minutes": round((time.time() - t0) / 60, 1),
        "attempted": len(results),
        "gold_resolved": len(ok),
        "gold_failed": len(bad),
        "resolved_tasks": sorted(r["task"] for r in ok),
        "failed_tasks": sorted(r["task"] for r in bad),
        "note": (
            "Gold = merged PR from tasks.jsonl. Use resolved_tasks as "
            "supervised training targets (problem→patch) or feed into "
            "gold-oracle teacher distillation."
        ),
    }
    out = root / "gold_verify_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"DONE gold_resolved={len(ok)}/{len(results)} "
        f"in {summary['wall_minutes']} min → {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
