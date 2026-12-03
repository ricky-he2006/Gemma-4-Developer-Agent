#!/usr/bin/env python3
"""GLM-5.3 (NVIDIA NIM) blind teacher-trajectory sweep over the dev pool.

Replaces the unsuccessful local Qwen teacher experiment: GLM-5.3
(z-ai/glm-5.3 via the NVIDIA NIM OpenAI-compatible API) generates
high-quality, verified SWE trajectories on development tasks, for later
Gemma trajectory distillation.

Rules:
  - tasks: ALL eligible development tasks = dev pool (split.json dev)
    minus val and the four Rich4 holdout tasks (rich_2943, rich_3278,
    rich_3468, rich_4077 — all already in val, so excluded by
    construction). Pinned in results/glm53_nim_teacher/dev_tasks.json.
  - output: <root>/<task_id>/attempt_<n>/ holds the driver results dir
    (summary.jsonl row, traces/trace_<task>.json, patches/<task>.patch,
    hidden_eval/<task>.json) plus metadata.json (eligibility signals).
    <root>/<task_id>/task.json indexes attempts + Gemma/Qwen baseline
    rows. <root>/api_log.jsonl is the proxy's per-request token log.
  - at most 3 independent attempts per task; each attempt is a fresh
    driver process + fresh sandbox + fresh GLM conversation (no
    previous-attempt information). The task drops out as soon as the
    private evaluator verifies it resolved.
  - blind by construction: sandbox net=none, zero volume mounts,
    test_patch applied only in the verification container after the
    session ends; the agent has NO web tools.
  - transport: local rate-limiting proxy (local_verify/glm_nim_proxy.py)
    enforces the global account budget (just under 40 req/min,
    <=10 in-flight) across all concurrent workers; this supervisor
    auto-starts the proxy if it is down.
  - restartable: resolved tasks are skipped; unresolved tasks resume at
    the next attempt number; a crash leaves no row, so that attempt
    number is re-run clean.

This process only drives the harness. It does not train, and does not
touch Qwen/Codex/Gemma/V10/V10.1 results, submission_2, or adapters.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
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
DRIVER = os.path.join(PROJ, "local_verify", "glm_run_agent.py")
SUBMISSION = os.path.join(PROJ, "submissions", "glm_teacher")
PROXY_SCRIPT = os.path.join(PROJ, "local_verify", "glm_nim_proxy.py")
PROXY_HEALTH = "http://127.0.0.1:8900/health"
GEMMA_DEV = os.path.join(PROJ, "results", "v101_base_dev")
GEMMA_ALL = [
    os.path.join(PROJ, "results", "agent_eval_r2"),
    os.path.join(PROJ, "results", "cmp_step1_base"),
    os.path.join(PROJ, "results", "cmp_val_sub2"),
    GEMMA_DEV,
]
QWEN_REPORT = os.path.join(PROJ, "results", "qwen_teacher_clean", "report.json")
ROOT = os.path.join(PROJ, "results", "glm53_nim_teacher")
PIN = os.path.join(ROOT, "dev_tasks.json")
SUMMARY = os.path.join(ROOT, "glm_summary.json")
PROGRESS = os.path.join(ROOT, "progress.json")
LOG = os.path.join(PIPE, "logs", "glm_teacher_sweep.log")
PROXY_LOG = os.path.join(PROJ, "logs", "glm_nim_proxy.log")

# Hard cap per user spec: at most 3 independent attempts per task.
MAX_ATTEMPTS = 3
# Concurrency: 5-10 parallel sessions (proxy caps in-flight at 10 and
# the global rate at just under 40 req/min regardless).
CONCURRENCY_DEFAULT = 6
CONCURRENCY_CAP = 10
# Safety valve against a wedged driver (the harness itself caps sessions
# at 400 tool calls / 400 turns / 24 h wall).
ATTEMPT_TIMEOUT_S = 90000
# Crashed attempt (no summary row) is re-run clean, up to this many
# times before the attempt number is consumed as a failed attempt.
CRASH_RERUNS = 2


def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def rows_by_id(results_dir):
    """Last summary row per task id in a harness results dir (robust to
    a torn final line from a crash)."""
    path = os.path.join(results_dir, "summary.jsonl")
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict) and "instance_id" in row:
                out[row["instance_id"]] = row
    return out


def dev_pool():
    dev, val = t10.load_split()
    pool = dev - val - t10.HOLDOUT
    if pool & (val | t10.HOLDOUT):
        raise SystemExit("val/holdout leak in dev pool")
    return pool


def pin_or_load_tasks(pool):
    if os.path.isfile(PIN):
        with open(PIN, encoding="utf-8") as fh:
            pinned = json.load(fh)
        tasks = pinned["tasks"]
        bad = [t for t in tasks if t not in pool]
        if bad:
            raise SystemExit(f"pinned dev tasks outside dev pool: {bad}")
        log(f"reusing pinned dev task list ({len(tasks)} tasks)")
        return pinned
    tasks = sorted(pool)
    pinned = {
        "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "split.json dev pool (val + Rich4 holdout excluded)",
        "n_tasks": len(tasks),
        "tasks": tasks,
    }
    os.makedirs(ROOT, exist_ok=True)
    with open(PIN, "w", encoding="utf-8") as fh:
        json.dump(pinned, fh, indent=2)
    log(f"pinned dev task list: {len(tasks)} tasks")
    return pinned


def proxy_healthy():
    try:
        with urllib.request.urlopen(PROXY_HEALTH, timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def ensure_proxy():
    if proxy_healthy():
        log("proxy already running on 127.0.0.1:8900")
        return
    os.makedirs(os.path.dirname(PROXY_LOG), exist_ok=True)
    env = os.environ.copy()
    env_file = os.path.join(PROJ, ".env")
    if os.path.isfile(env_file):
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                env.setdefault(k.strip(), v.strip())
    log("starting GLM NIM proxy")
    with open(PROXY_LOG, "a", encoding="utf-8") as fh:
        subprocess.Popen([PY, "-u", PROXY_SCRIPT], env=env, stdout=fh,
                         stderr=subprocess.STDOUT)
    deadline = time.time() + 60
    while time.time() < deadline:
        if proxy_healthy():
            log("proxy healthy")
            return
        time.sleep(2)
    raise SystemExit("proxy never became healthy; aborting sweep")


def attempt_dir(task, attempt):
    return os.path.join(ROOT, task, f"attempt_{attempt}")


def run_attempt(task, attempt, res_dir):
    env = os.environ.copy()
    env["SUBMISSION_DIR"] = SUBMISSION
    env["RESULTS_DIR"] = res_dir
    env["TEACHER_MODEL"] = "z-ai/glm-5.3"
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
        return None
    row["attempt_dir"] = res_dir
    log(f"{task} attempt {attempt}: resolved={row['resolved']} "
        f"exit={row.get('exit_code')} tools={row.get('tool_calls')} "
        f"dur={row.get('duration_seconds')}s patch={row.get('patch_chars')}")
    return row


def load_qwen_rows():
    """task -> {qwen_resolved, qwen_attempts} from the archived Qwen run."""
    out = {}
    if not os.path.isfile(QWEN_REPORT):
        return out
    try:
        with open(QWEN_REPORT, encoding="utf-8") as fh:
            report = json.load(fh)
        for entry in report.get("per_task", []):
            out[entry["task"]] = {
                "qwen_resolved": bool(entry.get("qwen_resolved")),
                "qwen_attempts": entry.get("qwen_attempts"),
            }
    except Exception:
        pass
    return out


def load_record(task):
    """Load task.json, or reconstruct attempts from attempt dirs."""
    task_dir = os.path.join(ROOT, task)
    tj = os.path.join(task_dir, "task.json")
    if os.path.isfile(tj):
        try:
            with open(tj, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            pass
    attempts = []
    if os.path.isdir(task_dir):
        for name in sorted(os.listdir(task_dir)):
            if not name.startswith("attempt_"):
                continue
            try:
                n = int(name.split("_", 1)[1])
            except ValueError:
                continue
            res_dir = os.path.join(task_dir, name)
            row = rows_by_id(res_dir).get(task)
            if row is None:
                continue  # crashed attempt, no result
            row["attempt_dir"] = res_dir
            meta_path = os.path.join(res_dir, "metadata.json")
            meta = None
            if os.path.isfile(meta_path):
                try:
                    with open(meta_path, encoding="utf-8") as fh:
                        meta = json.load(fh)
                except Exception:
                    pass
            attempts.append({"attempt": n, "row": row, "metadata": meta})
    attempts.sort(key=lambda a: a["attempt"])
    record = {
        "task": task,
        "gemma_v101_base_dev": rows_by_id(GEMMA_DEV).get(task),
        "qwen_clean_run": load_qwen_rows().get(task),
        "attempts": attempts,
        "solved_attempt": next(
            (a["attempt"] for a in attempts if a["row"].get("resolved")), None,
        ),
    }
    write_task_record(record)
    return record


def write_task_record(record):
    task_dir = os.path.join(ROOT, record["task"])
    os.makedirs(task_dir, exist_ok=True)
    with open(os.path.join(task_dir, "task.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)


def work_task(task, max_attempts):
    """Run fresh attempts until verified solved or the 3-attempt cap."""
    record = load_record(task)
    if record.get("solved_attempt"):
        log(f"{task}: already solved on attempt {record['solved_attempt']}; skip")
        return record
    crash_streak = 0
    while len(record["attempts"]) < max_attempts:
        next_attempt = len(record["attempts"]) + 1
        res_dir = attempt_dir(task, next_attempt)
        # A stale dir from a previous crash (no summary row) is re-run
        # clean rather than mixed with half-written artifacts.
        if os.path.isdir(res_dir) and rows_by_id(res_dir).get(task) is None:
            log(f"{task} attempt {next_attempt}: stale dir from earlier "
                f"crash, clearing and re-running")
            shutil.rmtree(res_dir)
        row = run_attempt(task, next_attempt, res_dir)
        if row is None:
            crash_streak += 1
            if crash_streak > CRASH_RERUNS:
                row = {"instance_id": task, "resolved": False,
                       "error": "driver crashed (no summary row)",
                       "exit_code": None, "patch_chars": 0, "tool_calls": 0,
                       "duration_seconds": 0}
                row["attempt_dir"] = res_dir
                record["attempts"].append(
                    {"attempt": next_attempt, "row": row, "metadata": None})
                write_task_record(record)
                log(f"{task}: attempt {next_attempt} consumed as failed "
                    f"after {CRASH_RERUNS} crash re-runs")
            else:
                log(f"{task}: attempt {next_attempt} crashed; re-running "
                    f"same attempt number (crash {crash_streak}/{CRASH_RERUNS})")
            continue
        crash_streak = 0
        meta = tmeta.build_attempt_metadata(task, next_attempt, row, res_dir)
        record["attempts"].append({"attempt": next_attempt, "row": row,
                                   "metadata": meta})
        if row.get("resolved"):
            record["solved_attempt"] = next_attempt
            write_task_record(record)
            log(f"{task}: VERIFIED on attempt {next_attempt}; "
                f"dropped from retry queue")
            break
        write_task_record(record)
        if len(record["attempts"]) >= max_attempts:
            log(f"{task}: attempt {next_attempt} unresolved; reached "
                f"max_attempts={max_attempts}, stopping this task")
        else:
            log(f"{task}: attempt {next_attempt} unresolved, "
                f"launching attempt {next_attempt + 1}")
    return record


def main():
    global ROOT, PIN, SUMMARY, PROGRESS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY_DEFAULT,
                    help="parallel task workers (5-10; each worker holds "
                         "one in-flight GLM session)")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these dev tasks (default: full dev pool)")
    ap.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS,
                    help="attempts per task before giving up (default 3)")
    ap.add_argument("--root-dir", default=ROOT,
                    help="results dir for this run (default "
                         "results/glm53_nim_teacher)")
    args = ap.parse_args()
    root = args.root_dir
    if not os.path.isabs(root):
        root = os.path.join(PROJ, root)
    ROOT = os.path.abspath(root)
    PIN = os.path.join(ROOT, "dev_tasks.json")
    SUMMARY = os.path.join(ROOT, "glm_summary.json")
    PROGRESS = os.path.join(ROOT, "progress.json")
    max_attempts = min(args.max_attempts, MAX_ATTEMPTS)
    concurrency = max(1, min(args.concurrency, CONCURRENCY_CAP))
    if concurrency != args.concurrency:
        log(f"clamping concurrency {args.concurrency} -> {concurrency} "
            f"(cap {CONCURRENCY_CAP})")

    pool = dev_pool()
    if not pool:
        raise SystemExit("empty dev pool")
    pinned = pin_or_load_tasks(pool)
    tasks = pinned["tasks"]
    if args.only:
        unknown = set(args.only) - set(tasks)
        if unknown:
            raise SystemExit(
                f"--only has tasks outside the dev pool: {sorted(unknown)}")
        tasks = [t for t in tasks if t in set(args.only)]

    ensure_proxy()
    log(f"sweep start model=z-ai/glm-5.3 (NVIDIA NIM) tasks={len(tasks)} "
        f"concurrency={concurrency} max_attempts={max_attempts}")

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
        futures = {ex.submit(work_task, t, max_attempts): t for t in tasks}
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
    stats = {
        "tasks_attempted": len(records),
        "glm_solved": len(solved),
        "solve_rate": round(len(solved) / len(records), 3) if records else None,
        "total_attempts": sum(len(r["attempts"]) for r in records),
        "solve_by_attempt": {
            str(k): sum(1 for r in solved if r.get("solved_attempt") == k)
            for k in sorted({r["solved_attempt"] for r in solved if
                             r.get("solved_attempt")})
        },
    }
    summary = {
        "model": "z-ai/glm-5.3",
        "teacher": "GLM-5.3 via NVIDIA NIM OpenAI-compatible API "
                   "(reasoning_effort=max, temperature=0.2, "
                   "max_output_tokens=32768, 1M context)",
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(finished)),
        "wall_minutes": round((finished - started) / 60, 1),
        "selection": pinned,
        "tasks": sorted(records, key=lambda r: r["task"]),
        "stats": stats,
    }
    os.makedirs(ROOT, exist_ok=True)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    log(f"sweep done in {summary['wall_minutes']} min: "
        f"solved {stats['glm_solved']}/{stats['tasks_attempted']}")
    log(f"summary -> {SUMMARY}")
    log("SWEEP_COMPLETE (no training; distillation is a separate decision)")


if __name__ == "__main__":
    main()
