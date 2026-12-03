#!/usr/bin/env python3
"""Qwen3.8-27B blind teacher-trajectory PILOT.

Answers: can local Qwen3.8-27B (vLLM model name "spark") generate
high-quality, verified SWE trajectories on development tasks the Gemma
agent cannot reliably solve?

Pilot rules:
  - tasks: a pilot of 10 development tasks (split.json dev pool, val and
    the four Rich holdout tasks excluded by construction) that the Gemma
    base run (results/v101_base_dev) completed with resolved=false. The
    list is selected deterministically per repo (fastapi 6, rich 2,
    requests 1, httpx 1; patch-submitting failures before timeouts) and
    pinned in results/qwen_teacher/pilot_tasks.json after the first run.
  - output layout: <root>/<task_id>/attempt_<n>/ (root defaults to
    results/qwen_teacher_clean) holds the driver results dir
    (summary.jsonl row, traces/trace_<task>.json trajectory,
    patches/<task>.patch final diff, hidden_eval/<task>.json private
    test-patch result) plus a metadata.json annotating that attempt with
    competition-compatibility / training-eligibility signals.
    <root>/<task_id>/task.json indexes the attempts + Gemma baseline row.
  - each task retries on independent fresh attempts until the private
    evaluator verifies it solved (no cap by default); each attempt is a
    fresh driver process and a fresh sandbox session, so attempt 2 cannot
    see attempt 1's patch.
  - a task drops out of the retry queue as soon as one attempt is
    verified resolved by the private evaluator (test_patch + hidden
    tests). The teacher never sees gold: the sandbox has no volume
    mounts, no network, and test_patch is applied only by the
    verification container after the session ends. The competition-shaped
    agent has NO web access (web tools are unregistered).

This process only drives the harness. It does not start vLLM, does not
train, and does not touch submission_2, V10/V10.1 results, adapters, or
any validation task.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import traces_to_v10 as t10  # noqa: E402  (split + holdout definitions)
import teacher_metadata as tmeta  # noqa: E402  (trace -> eligibility metadata)

PIPE = os.path.dirname(HERE)
PROJ = os.path.dirname(PIPE)
PY = os.path.join(PROJ, ".venv", "bin", "python")
DRIVER = os.path.join(PROJ, "local_verify", "qwen_run_agent.py")
SUBMISSION = os.path.join(PROJ, "submissions", "qwen_teacher")
GEMMA_DEV = os.path.join(PROJ, "results", "v101_base_dev")
GEMMA_ALL = [
    os.path.join(PROJ, "results", "agent_eval_r2"),
    os.path.join(PROJ, "results", "cmp_step1_base"),
    os.path.join(PROJ, "results", "cmp_val_sub2"),
    GEMMA_DEV,
]
# Clean (no-web, competition-compatible) run directory. The web-assisted run
# is preserved separately under results/qwen_teacher_web_assisted/ and is NOT
# training data. Override with --root-dir.
ROOT = os.path.join(PROJ, "results", "qwen_teacher_clean")
PIN = os.path.join(ROOT, "pilot_tasks.json")
SUMMARY = os.path.join(ROOT, "pilot_summary.json")
PROGRESS = os.path.join(ROOT, "progress.json")
LOG = os.path.join(PIPE, "logs", "qwen_teacher_pilot.log")
HEALTH = "http://127.0.0.1:8000/health"

# 0 = no cap: keep launching fresh attempts until the private evaluator
# verifies the task as solved. Each individual attempt is still bounded by
# the ATTEMPT_TIMEOUT_S safety valve below, so a wedged/unsolvable task
# makes finite progress per attempt rather than hanging a worker forever.
MAX_ATTEMPTS = 0
# Standing constraint: never push more than this many parallel vLLM
# sequences (vLLM runs --max-num-seqs 16; keep headroom).
CONCURRENCY_CAP = 12
# No effective per-attempt time limit (session ends on submit_patch); this
# is only a safety valve against a wedged driver: 24 h budget headroom +
# verification + startup.
ATTEMPT_TIMEOUT_S = 87300


def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def rows_by_id(results_dir):
    """Last summary row per task id in a harness results dir."""
    path = os.path.join(results_dir, "summary.jsonl")
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            out[row["instance_id"]] = row
    return out


def dev_pool():
    dev, val = t10.load_split()
    pool = dev - val - t10.HOLDOUT
    if pool & (val | t10.HOLDOUT):
        raise SystemExit("val/holdout leak in dev pool")
    return pool


def pick_pilot(pool, gemma_rows, quota):
    """Deterministic selection from completed Gemma failures.

    For each repo: failures that submitted a patch (patch_chars > 0)
    first, then timeout failures (exit_code == -1), each sorted by id,
    up to the repo quota. Repos without a quota take every failure.
    """
    failures = [
        iid for iid in sorted(pool)
        if iid in gemma_rows and not gemma_rows[iid].get("resolved")
    ]
    chosen = []
    for repo, q in sorted(quota.items()):
        repo_fail = [i for i in failures if i.startswith(repo + "_")]
        with_patch = [i for i in repo_fail
                      if gemma_rows[i].get("patch_chars", 0) > 0]
        timeout_only = [i for i in repo_fail if i not in with_patch]
        if q is None:
            chosen.extend(repo_fail)
        else:
            chosen.extend((with_patch + timeout_only)[:q])
    return sorted(chosen)


def pin_or_load_pilot(pool, gemma_rows, quota):
    if os.path.isfile(PIN):
        with open(PIN, encoding="utf-8") as fh:
            pinned = json.load(fh)
        tasks = pinned["tasks"]
        bad = [t for t in tasks if t not in pool]
        if bad:
            raise SystemExit(f"pinned pilot tasks outside dev pool: {bad}")
        log(f"reusing pinned pilot list ({len(tasks)} tasks)")
        return pinned
    tasks = pick_pilot(pool, gemma_rows, quota)
    pinned = {
        "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "results/v101_base_dev resolved=false rows",
        "quota": quota,
        "tasks": tasks,
    }
    os.makedirs(ROOT, exist_ok=True)
    with open(PIN, "w", encoding="utf-8") as fh:
        json.dump(pinned, fh, indent=2)
    log(f"pinned pilot list: {len(tasks)} tasks")
    for t in tasks:
        log(f"  pilot {t}")
    return pinned


def wait_healthy(deadline, interval=60):
    while True:
        try:
            with urllib.request.urlopen(HEALTH, timeout=10) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        if time.time() > deadline:
            raise SystemExit("vLLM /health never came up; aborting pilot")
        log("vLLM unhealthy, retrying in 60 s")
        time.sleep(interval)


def attempt_dir(task, attempt):
    return os.path.join(ROOT, task, f"attempt_{attempt}")


def run_attempt(task, attempt, model):
    res_dir = attempt_dir(task, attempt)
    env = os.environ.copy()
    env["SUBMISSION_DIR"] = SUBMISSION
    env["RESULTS_DIR"] = res_dir
    env["TEACHER_MODEL"] = model
    log(f"{task} attempt {attempt}: launch (results={os.path.relpath(res_dir, PROJ)})")
    try:
        proc = subprocess.run(
            [PY, "-u", DRIVER, task],
            cwd=PROJ, env=env, check=False, timeout=ATTEMPT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        log(f"{task} attempt {attempt}: driver exceeded {ATTEMPT_TIMEOUT_S}s; killed")
        return {"instance_id": task, "resolved": False, "error": "driver timeout",
                "exit_code": None, "patch_chars": 0, "tool_calls": 0,
                "duration_seconds": ATTEMPT_TIMEOUT_S}
    row = rows_by_id(res_dir).get(task)
    if row is None:
        log(f"{task} attempt {attempt}: driver exit {proc.returncode} with no "
            f"summary row (crash before eval)")
        return {"instance_id": task, "resolved": False,
                "error": f"driver exit {proc.returncode}, no summary row",
                "exit_code": None, "patch_chars": 0, "tool_calls": 0,
                "duration_seconds": 0}
    row["attempt_dir"] = res_dir
    log(f"{task} attempt {attempt}: resolved={row['resolved']} "
        f"exit={row.get('exit_code')} tools={row.get('tool_calls')} "
        f"dur={row.get('duration_seconds')}s patch={row.get('patch_chars')}")
    return row


def write_task_record(record):
    task_dir = os.path.join(ROOT, record["task"])
    os.makedirs(task_dir, exist_ok=True)
    with open(os.path.join(task_dir, "task.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)


def work_task(task, gemma_rows, model, max_attempts):
    """Run fresh attempts until verified solved (or the optional cap is hit).

    max_attempts of 0 (default) means no cap: retry until the private
    evaluator marks the task resolved. Each attempt is a fresh driver
    process and a fresh sandbox session, so attempt N cannot see attempt
    N-1's patch. The task drops out of the retry queue the moment one
    attempt is verified resolved.
    """
    record = {
        "task": task,
        "gemma_v101_base_dev": gemma_rows.get(task),
        "attempts": [],
        "solved_attempt": None,
    }
    attempt = 0
    while True:
        attempt += 1
        row = run_attempt(task, attempt, model)
        # Annotate this attempt with competition-compat / training-eligibility
        # signals from its recorded trajectory (writes metadata.json).
        meta = tmeta.build_attempt_metadata(task, attempt, row,
                                            attempt_dir(task, attempt))
        record["attempts"].append({"attempt": attempt, "row": row,
                                   "metadata": meta})
        if row.get("resolved"):
            record["solved_attempt"] = attempt
        # Write AFTER setting solved_attempt so the on-disk task.json reflects
        # the winning attempt (previously it lagged one write behind).
        write_task_record(record)
        if row.get("resolved"):
            log(f"{task}: VERIFIED on attempt {attempt}; dropped from retry queue")
            break
        if max_attempts and attempt >= max_attempts:
            log(f"{task}: attempt {attempt} unresolved; reached "
                f"max_attempts={max_attempts}, stopping this task")
            break
        log(f"{task}: attempt {attempt} unresolved, "
            f"retrying (launching attempt {attempt + 1})")
    return record


def gemma_success_anywhere(iid):
    for src in GEMMA_ALL:
        rows = rows_by_id(src)
        if iid in rows and rows[iid].get("resolved"):
            return True
    return False


def main():
    global ROOT, PIN, SUMMARY, PROGRESS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="spark",
                    help="vLLM model name serving Qwen3.8-27B")
    ap.add_argument("--concurrency", type=int, default=2,
                    help="parallel task workers (each worker = 1 vLLM sequence)")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these pilot tasks (default: full pinned list)")
    ap.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS,
                    help="attempts per task before giving up; 0 = no cap "
                         "(retry until verified solved; default)")
    ap.add_argument("--wait-seconds", type=int, default=0,
                    help="seconds to wait for a healthy vLLM before aborting")
    ap.add_argument("--root-dir", default=ROOT,
                    help="results dir for this run (default "
                         "results/qwen_teacher_clean)")
    args = ap.parse_args()
    root = args.root_dir
    if not os.path.isabs(root):
        root = os.path.join(PROJ, root)
    ROOT = os.path.abspath(root)
    PIN = os.path.join(ROOT, "pilot_tasks.json")
    SUMMARY = os.path.join(ROOT, "pilot_summary.json")
    PROGRESS = os.path.join(ROOT, "progress.json")
    max_attempts = args.max_attempts
    # Standing constraint: never exceed CONCURRENCY_CAP parallel sequences.
    concurrency = max(1, min(args.concurrency, CONCURRENCY_CAP))
    if concurrency != args.concurrency:
        log(f"clamping concurrency {args.concurrency} -> {concurrency} "
            f"(cap {CONCURRENCY_CAP})")

    pool = dev_pool()
    gemma_rows = rows_by_id(GEMMA_DEV)
    if not gemma_rows:
        raise SystemExit("no Gemma dev rows in " + GEMMA_DEV)
    pinned = pin_or_load_pilot(pool, gemma_rows,
                               {"fastapi": 6, "httpx": 1, "requests": 1,
                                "rich": 2})
    tasks = pinned["tasks"]
    if args.only:
        unknown = set(args.only) - set(tasks)
        if unknown:
            raise SystemExit(f"--only has tasks outside the pilot list: {sorted(unknown)}")
        tasks = [t for t in tasks if t in set(args.only)]

    cap_txt = "unlimited" if not max_attempts else str(max_attempts)
    log(f"pilot start model={args.model} tasks={len(tasks)} "
        f"concurrency={concurrency} max_attempts={cap_txt}")
    if args.wait_seconds > 0:
        wait_healthy(time.time() + args.wait_seconds)

    started = time.time()
    records = []
    lock = threading.Lock()

    def update_progress():
        with lock:
            done_rows = {r["task"]: r for r in records}
        with open(PROGRESS, "w", encoding="utf-8") as fh:
            json.dump({"finished": len(done_rows), "total": len(tasks),
                       "records": sorted(done_rows.values(),
                                        key=lambda r: r["task"])},
                      fh, indent=2)

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(work_task, t, gemma_rows, args.model,
                             max_attempts): t
                   for t in tasks}
        for fut in as_completed(futures):
            try:
                rec = fut.result()
            except Exception as exc:  # noqa: BLE001
                rec = {"task": futures[fut], "attempts": [],
                       "solved_attempt": None, "crash": repr(exc)}
                log(f"{rec['task']}: worker crashed: {exc!r}")
            records.append(rec)
            update_progress()

    finished = time.time()
    solved = [r for r in records if r.get("solved_attempt")]
    summary = {
        "model": args.model,
        "teacher": "Qwen3.8-27B-NVFP4 (local vLLM, reasoning parser qwen3)",
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(finished)),
        "wall_minutes": round((finished - started) / 60, 1),
        "selection": pinned,
        "tasks": sorted(records, key=lambda r: r["task"]),
        "stats": {
            "tasks_attempted": len(records),
            "qwen_solved": len(solved),
            "solve_rate": round(len(solved) / len(records), 3) if records else None,
            "total_attempts": sum(len(r["attempts"]) for r in records),
            "max_attempts_used": max((len(r["attempts"]) for r in records),
                                     default=0),
            # Attempt numbers are variable (unbounded by default), so bucket
            # by the attempt values actually observed rather than a fixed range.
            "solved_by_attempt": {
                str(k): sum(1 for r in solved if r["solved_attempt"] == k)
                for k in sorted({r["solved_attempt"] for r in solved})
            },
            "avg_tool_calls_success": round(
                sum(r["attempts"][r["solved_attempt"] - 1]["row"]["tool_calls"]
                    for r in solved
                    if r["attempts"] and r["solved_attempt"]) / len(solved), 1
            ) if solved else None,
            "avg_runtime_seconds_success": round(
                sum(r["attempts"][r["solved_attempt"] - 1]["row"]["duration_seconds"]
                    for r in solved
                    if r["attempts"] and r["solved_attempt"]) / len(solved), 1
            ) if solved else None,
            "overlap_with_gemma_success": sorted(
                r["task"] for r in solved if gemma_success_anywhere(r["task"])
            ),
            "teacher_wins": sorted(
                r["task"] for r in solved if not gemma_success_anywhere(r["task"])
            ),
        },
    }
    os.makedirs(ROOT, exist_ok=True)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    log(f"pilot done in {summary['wall_minutes']} min: "
        f"solved {summary['stats']['qwen_solved']}/{summary['stats']['tasks_attempted']}")
    log(f"summary -> {SUMMARY}")
    log("PILOT_COMPLETE (no training; scaling is a separate decision)")


if __name__ == "__main__":
    main()
