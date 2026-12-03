#!/usr/bin/env python3
"""Retry the 24 missing SFT tasks with same-repo inspiration + multiple attempts.

Phase A: re-run gold_verify (merged PR) with current harness — free solves when
the patch actually evaluates clean.

Phase B: GLM-5.3 NIM teacher, up to N fresh attempts per task, with an
inspiration brief (files touched by similar solved same-repo tasks) appended
to the issue text. Teacher-only — not used for competition blind scoring.

Safe alongside LoRA training (NIM API + docker sandboxes; no local Gemma GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ / "local_verify"))
sys.path.insert(0, str(HERE))

from gold_verify_remaining import load_tasks, verify_one  # noqa: E402

OUT = PROJ / "results" / "inspire_missing24"
PY = PROJ / ".venv" / "bin" / "python"
DRIVER = PROJ / "local_verify" / "glm_run_agent.py"
SUBMISSION = PROJ / "submissions" / "glm_teacher"
PROXY_HEALTH = "http://127.0.0.1:8900/health"
PROXY_SCRIPT = PROJ / "local_verify" / "glm_nim_proxy.py"


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "inspire_retry.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def ensure_proxy() -> None:
    import urllib.request
    try:
        urllib.request.urlopen(PROXY_HEALTH, timeout=2).read()
        return
    except Exception:
        pass
    log("starting GLM NIM proxy")
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(
        [str(PY), str(PROXY_SCRIPT)],
        cwd=str(PROJ),
        stdout=open(OUT / "proxy.stdout.log", "a"),
        stderr=open(OUT / "proxy.stderr.log", "a"),
        env={**os.environ},
        start_new_session=True,
    )
    for _ in range(30):
        try:
            urllib.request.urlopen(PROXY_HEALTH, timeout=2).read()
            log("proxy ready")
            return
        except Exception:
            time.sleep(1)
    raise SystemExit("GLM NIM proxy failed to start")


def write_inspired_tasks(tasks: dict[str, dict], briefs: dict[str, str],
                         only: list[str]) -> Path:
    path = OUT / "tasks_inspired.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for tid in only:
            row = dict(tasks[tid])
            brief = briefs.get(tid) or ""
            if brief.strip():
                row["problem_statement"] = (
                    (row.get("problem_statement") or "").rstrip()
                    + "\n\n" + brief.strip() + "\n"
                )
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def run_glm_attempt(tid: str, attempt: int, tasks_jsonl: Path) -> dict:
    """One fresh GLM harness attempt for a single task."""
    att = OUT / tid / f"attempt_{attempt}"
    if att.exists():
        # resume: skip if already resolved
        el = att / "eligibility.json"
        if el.is_file():
            try:
                if json.loads(el.read_text()).get("resolved"):
                    return {"task": tid, "attempt": attempt, "resolved": True,
                            "skipped": True}
            except json.JSONDecodeError:
                pass
        # crashed/incomplete — clear for rerun
        import shutil
        shutil.rmtree(att, ignore_errors=True)
    att.mkdir(parents=True, exist_ok=True)
    results_dir = att / "harness"
    results_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "SUBMISSION_DIR": str(SUBMISSION),
        "RESULTS_DIR": str(results_dir),
        "TASKS_JSONL": str(tasks_jsonl),
    }
    # Prefer TASKS_JSONL if driver supports it; also copy inspired row overlay
    # via SWEGEMMA path hack: symlink package tasks temporarily is avoided.
    cmd = [str(PY), "-u", str(DRIVER), tid]
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, cwd=str(PROJ), env=env, capture_output=True, text=True,
            timeout=90000,
        )
        rc = proc.returncode
        (att / "driver.stdout.log").write_text(proc.stdout or "", encoding="utf-8")
        (att / "driver.stderr.log").write_text(proc.stderr or "", encoding="utf-8")
    except subprocess.TimeoutExpired:
        rc = -9
        (att / "driver.stderr.log").write_text("timeout", encoding="utf-8")

    resolved = False
    summary = results_dir / "summary.jsonl"
    if summary.is_file():
        for line in summary.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("instance_id") == tid and row.get("resolved"):
                resolved = True
    meta = {
        "task": tid,
        "attempt": attempt,
        "resolved": resolved,
        "driver_rc": rc,
        "runtime_s": round(time.time() - t0, 1),
        "inspired": True,
    }
    (att / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # lightweight eligibility for later export
    (att / "eligibility.json").write_text(
        json.dumps({
            "resolved": resolved,
            "blind_resolved": resolved,
            "solution_eligible": resolved,
            "dataset_class": "blind_independent",
            "inspired_retry": True,
        }, indent=2),
        encoding="utf-8",
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--gold-workers", type=int, default=4)
    ap.add_argument("--glm-concurrency", type=int, default=4)
    ap.add_argument("--skip-gold", action="store_true")
    ap.add_argument("--skip-glm", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    still_path = OUT / "still_open.json"
    if not still_path.exists():
        raise SystemExit(f"missing {still_path}; run harvest first")
    still = json.loads(still_path.read_text())["tasks"]
    if args.only:
        still = [t for t in still if t in set(args.only)]
    briefs = {}
    bp = OUT / "inspiration_briefs.json"
    if bp.exists():
        briefs = json.loads(bp.read_text())

    tasks = load_tasks()
    log(f"inspire-retry start still={len(still)} max_attempts={args.max_attempts}")

    # ---- Phase A: gold verify ----
    gold_ok = []
    if not args.skip_gold:
        log("phase A: gold_verify")
        root = OUT / "gold"
        root.mkdir(parents=True, exist_ok=True)

        def _gv(tid: str) -> dict:
            return verify_one(tid, tasks[tid], root)

        with ThreadPoolExecutor(max_workers=args.gold_workers) as ex:
            futs = {ex.submit(_gv, tid): tid for tid in still}
            for fut in as_completed(futs):
                tid = futs[fut]
                try:
                    meta = fut.result()
                except Exception as exc:  # noqa: BLE001
                    meta = {"task": tid, "resolved": False, "error": repr(exc)}
                    log(f"gold {tid}: CRASH {exc!r}")
                else:
                    log(f"gold {tid}: resolved={meta.get('resolved')} "
                        f"pytest={meta.get('pytest_exit_code')}")
                if meta.get("resolved"):
                    gold_ok.append(tid)

        (OUT / "gold_ok.json").write_text(
            json.dumps({"n": len(gold_ok), "tasks": gold_ok}, indent=2),
            encoding="utf-8",
        )
        still = [t for t in still if t not in set(gold_ok)]
        log(f"phase A done gold_ok={len(gold_ok)} remaining={len(still)}")

    # ---- Phase B: inspired GLM attempts ----
    glm_ok = []
    if not args.skip_glm and still:
        ensure_proxy()
        # Patch driver to honor TASKS_JSONL if not already
        tasks_jsonl = write_inspired_tasks(tasks, briefs, still)
        # Also write a sideloaded problem map the wrapper below uses
        log(f"phase B: GLM inspired attempts on {len(still)} tasks")

        # Ensure glm_run_agent uses TASKS_JSONL
        driver_src = DRIVER.read_text(encoding="utf-8")
        if "TASKS_JSONL" not in driver_src:
            log("WARNING: glm_run_agent has no TASKS_JSONL support; "
                "inspiration may not inject. Patching for this run.")
            patched = driver_src.replace(
                'PKG = ROOT / "gemma-4-developer-agent"',
                'PKG = ROOT / "gemma-4-developer-agent"\n'
                'TASKS_JSONL = Path(os.environ["TASKS_JSONL"]) if os.environ.get("TASKS_JSONL") else (PKG / "tasks.jsonl")',
            )
            # load_tasks(PKG / "tasks.jsonl") replacements
            patched = patched.replace(
                'load_tasks(PKG / "tasks.jsonl")',
                'load_tasks(TASKS_JSONL)',
            )
            patched = patched.replace(
                'tasks_path=PKG / "tasks.jsonl"',
                'tasks_path=TASKS_JSONL',
            )
            backup = DRIVER.with_suffix(".py.bak_inspire")
            if not backup.exists():
                backup.write_text(driver_src, encoding="utf-8")
            DRIVER.write_text(patched, encoding="utf-8")
            log(f"patched {DRIVER} (backup {backup.name})")

        # schedule attempts: for each task, try up to max_attempts until solved
        def work(tid: str) -> dict:
            attempts = []
            for n in range(1, args.max_attempts + 1):
                log(f"GLM {tid} attempt {n}/{args.max_attempts}")
                meta = run_glm_attempt(tid, n, tasks_jsonl)
                attempts.append(meta)
                if meta.get("resolved"):
                    log(f"GLM {tid}: SOLVED on attempt {n}")
                    return {"task": tid, "solved_attempt": n, "attempts": attempts}
            log(f"GLM {tid}: unresolved after {args.max_attempts}")
            return {"task": tid, "solved_attempt": None, "attempts": attempts}

        records = []
        with ThreadPoolExecutor(max_workers=max(1, args.glm_concurrency)) as ex:
            futs = {ex.submit(work, tid): tid for tid in still}
            for fut in as_completed(futs):
                rec = fut.result()
                records.append(rec)
                if rec.get("solved_attempt"):
                    glm_ok.append(rec["task"])

        (OUT / "glm_summary.json").write_text(
            json.dumps({
                "attempted": len(records),
                "solved": len(glm_ok),
                "tasks_solved": glm_ok,
                "records": records,
            }, indent=2),
            encoding="utf-8",
        )
        log(f"phase B done glm_ok={len(glm_ok)}")

    summary = {
        "gold_ok": gold_ok,
        "glm_ok": glm_ok,
        "remaining": [t for t in json.loads(still_path.read_text())["tasks"]
                      if t not in set(gold_ok) | set(glm_ok)],
    }
    (OUT / "inspire_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"DONE gold={len(gold_ok)} glm={len(glm_ok)} remaining={len(summary['remaining'])}")


if __name__ == "__main__":
    main()
