#!/usr/bin/env python3
"""5-task pilot for the structured GLM-5.3 NIM teacher (v2).

Does NOT launch the full 91-task sweep.
Excludes validation / Rich4 holdouts.
Max 2 independent attempts per task.
Supports parallel task workers (default 5, max 10) under the NIM RPM cap.
Preserves existing glm53_nim_teacher (v1) results untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ / "local_verify"))

from glm_structured.forensic import load_attempt_bundle, run_forensic_review  # noqa: E402
from glm_structured.oracle_postmortem import run_oracle_postmortem  # noqa: E402
from glm_structured.orchestrator import DEFAULT_BUDGETS, run_attempt  # noqa: E402

ROOT = PROJ / "results" / "glm53_nim_teacher_v2"
PIN_DEV = PROJ / "results" / "glm53_nim_teacher" / "dev_tasks.json"
SPLIT = PROJ / "local_verify" / "split.json"
HOLDOUT = {"rich_2943", "rich_3468", "rich_4077", "rich_3278"}
PROXY_HEALTH = "http://127.0.0.1:8900/health"
PROXY_SCRIPT = PROJ / "local_verify" / "glm_nim_proxy.py"
PY = PROJ / ".venv" / "bin" / "python"
TASKS_JSONL = PROJ / "gemma-4-developer-agent" / "tasks.jsonl"
LOG = PROJ / "gemma4-swe" / "logs" / "glm_structured_pilot.log"
PROXY_LOG = PROJ / "logs" / "glm_nim_proxy.log"

# Mixed pilot: easier / medium / difficult / Gemma-failed. All in dev pool.
DEFAULT_PILOT = [
    "requests_7315",   # easier, Gemma solved
    "rich_3894",       # medium, Gemma solved
    "fastapi_9425",    # shorter fail
    "requests_7205",   # medium fail
    "fastapi_12942",   # difficult; v1 unconstrained diagnostic baseline
]

# NIM account budget (user-confirmed ~20 rpm). Stay just under.
DEFAULT_RPM = 20
DEFAULT_INFLIGHT = 10
CONCURRENCY_DEFAULT = 5
CONCURRENCY_CAP = 10

_print_lock = threading.Lock()


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with _print_lock:
        print(line, flush=True)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def proxy_stats() -> dict | None:
    try:
        with urllib.request.urlopen(PROXY_HEALTH, timeout=5) as resp:
            if resp.status != 200:
                return None
            body = resp.read().decode("utf-8", "replace")
            try:
                return json.loads(body)
            except Exception:
                return {"ok": True}
    except Exception:
        return None


def _proxy_env() -> dict:
    env = os.environ.copy()
    env_file = PROJ / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                env.setdefault(k.strip(), v.strip())
    env["GLM_NIM_RPM"] = str(int(env.get("GLM_NIM_RPM") or DEFAULT_RPM))
    env["GLM_NIM_MAX_INFLIGHT"] = str(
        int(env.get("GLM_NIM_MAX_INFLIGHT") or DEFAULT_INFLIGHT)
    )
    env.setdefault(
        "GLM_NIM_PROXY_LOGDIR",
        str(PROJ / "results" / "glm53_nim_teacher_v2"),
    )
    return env


def ensure_proxy(*, restart: bool = False, rpm: int = DEFAULT_RPM,
                 inflight: int = DEFAULT_INFLIGHT) -> None:
    """Ensure the local NIM proxy is up with the desired RPM / inflight caps."""
    stats = proxy_stats()
    want_rpm = int(os.environ.get("GLM_NIM_RPM") or rpm)
    want_inf = int(os.environ.get("GLM_NIM_MAX_INFLIGHT") or inflight)
    if stats is not None and not restart:
        have_rpm = stats.get("rpm_limit")
        have_inf = stats.get("max_inflight")
        if have_rpm is None or (have_rpm == want_rpm and have_inf == want_inf):
            log(f"proxy healthy on 127.0.0.1:8900 (rpm={have_rpm} inflight={have_inf})")
            return
        log(f"proxy rpm/inflight mismatch (have {have_rpm}/{have_inf}, "
            f"want {want_rpm}/{want_inf}); restarting")
        restart = True

    if restart and stats is not None:
        # Best-effort: kill listeners on 8900 owned by our proxy script.
        subprocess.run(
            ["pkill", "-f", "local_verify/glm_nim_proxy.py"],
            check=False, capture_output=True,
        )
        time.sleep(2)

    env = _proxy_env()
    env["GLM_NIM_RPM"] = str(want_rpm)
    env["GLM_NIM_MAX_INFLIGHT"] = str(want_inf)
    PROXY_LOG.parent.mkdir(parents=True, exist_ok=True)
    log(f"starting GLM NIM proxy rpm={want_rpm} inflight<={want_inf}")
    with PROXY_LOG.open("a", encoding="utf-8") as fh:
        subprocess.Popen([str(PY), "-u", str(PROXY_SCRIPT)], env=env,
                         stdout=fh, stderr=subprocess.STDOUT)
    deadline = time.time() + 60
    while time.time() < deadline:
        stats = proxy_stats()
        if stats is not None:
            log(f"proxy healthy rpm={stats.get('rpm_limit')} "
                f"inflight={stats.get('max_inflight')}")
            return
        time.sleep(2)
    raise SystemExit("proxy never became healthy")


def load_task(task_id: str) -> dict:
    with TASKS_JSONL.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["instance_id"] == task_id:
                return row
    raise SystemExit(f"unknown task {task_id}")


def assert_dev_only(tasks: list[str]) -> None:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    dev, val = set(split["dev"]), set(split["val"])
    pinned = set(json.loads(PIN_DEV.read_text(encoding="utf-8"))["tasks"]) if PIN_DEV.is_file() else (dev - val - HOLDOUT)
    for t in tasks:
        if t in HOLDOUT or t in val:
            raise SystemExit(f"refusing excluded task {t}")
        if t not in pinned and t not in (dev - val - HOLDOUT):
            raise SystemExit(f"task {t} not in eligible development pool")


def median(xs: list[float]) -> float | None:
    return float(statistics.median(xs)) if xs else None


def load_task_record(root: Path, tid: str) -> dict:
    path = root / tid / "task.json"
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"task": tid, "attempts": [], "solved_attempt": None}


def attempt_complete(root: Path, tid: str, attempt: int) -> bool:
    meta = root / tid / f"attempt_{attempt}" / "metadata.json"
    return meta.is_file()


def clear_incomplete_attempt(root: Path, tid: str, attempt: int) -> None:
    d = root / tid / f"attempt_{attempt}"
    if d.is_dir() and not (d / "metadata.json").is_file():
        log(f"{tid} attempt {attempt}: clearing incomplete dir before re-run")
        shutil.rmtree(d)


def _scan_attempts_on_disk(root: Path, tid: str) -> list[dict]:
    """Load all completed attempt metadata for a task, ordered by attempt number."""
    existing = []
    task_dir = root / tid
    if not task_dir.is_dir():
        return existing
    nums = []
    for name in task_dir.iterdir():
        if not name.is_dir() or not name.name.startswith("attempt_"):
            continue
        try:
            nums.append(int(name.name.split("_", 1)[1]))
        except ValueError:
            continue
    for n in sorted(nums):
        meta_path = task_dir / f"attempt_{n}" / "metadata.json"
        if meta_path.is_file():
            try:
                existing.append(json.loads(meta_path.read_text(encoding="utf-8")))
            except Exception:
                continue
    return existing


def _attempt_dirs(root: Path, tid: str) -> list[Path]:
    task_dir = root / tid
    if not task_dir.is_dir():
        return []
    dirs = []
    for p in task_dir.iterdir():
        if p.is_dir() and p.name.startswith("attempt_"):
            try:
                n = int(p.name.split("_", 1)[1])
            except ValueError:
                continue
            dirs.append((n, p))
    return [p for _, p in sorted(dirs)]


def _is_independent_meta(meta: dict) -> bool:
    el = meta.get("eligibility") or {}
    mode = meta.get("mode") or el.get("dataset_class") or "blind_independent"
    if meta.get("mode") == "blind_feedback_recovery":
        return False
    if el.get("dataset_class") == "blind_feedback_assisted":
        return False
    if el.get("blind_feedback_resolved"):
        return False
    # Legacy solved attempts count as independent blinds.
    return True


def _task_done_reason(task_rec: dict, existing: list[dict], root: Path, tid: str) -> str | None:
    if task_rec.get("solved_attempt"):
        return f"blind_independent solved_attempt={task_rec['solved_attempt']}"
    if task_rec.get("blind_feedback_resolved_attempt"):
        return (
            f"blind_feedback_assisted attempt="
            f"{task_rec['blind_feedback_resolved_attempt']}"
        )
    if task_rec.get("escalation_complete"):
        return "escalation_complete (postmortem done)"
    post = root / tid / "oracle_postmortem.json"
    if post.is_file():
        return "oracle_postmortem on disk"
    for meta in existing:
        el = meta.get("eligibility") or {}
        if el.get("blind_resolved"):
            return f"blind_resolved attempt={meta.get('attempt')}"
        if el.get("blind_feedback_resolved"):
            return f"blind_feedback_resolved attempt={meta.get('attempt')}"
    return None


def work_task(tid: str, root: Path, max_attempts: int,
              until_solved: bool = False,
              burst: int = 0) -> dict:
    """Escalation policy (v4 scaffold retained):

    1–2: blind_independent attempts (fresh each time)
    after 2 fails: blind forensic reviewer → one recovery attempt
    recovery fail: local oracle postmortem (diagnostic only)

    ``burst`` limits how many *new* independent/recovery attempts this call
    may launch. Forensic+postmortem do not count as attempts.
    """
    task_rec = load_task_record(root, tid)
    existing = _scan_attempts_on_disk(root, tid)
    task_rec["attempts"] = existing

    reason = _task_done_reason(task_rec, existing, root, tid)
    if reason:
        # Persist solved_attempt if only eligibility says so.
        for meta in existing:
            el = meta.get("eligibility") or {}
            if el.get("blind_resolved") and not task_rec.get("solved_attempt"):
                task_rec["solved_attempt"] = meta.get("attempt")
            if el.get("blind_feedback_resolved") and not task_rec.get(
                "blind_feedback_resolved_attempt"
            ):
                task_rec["blind_feedback_resolved_attempt"] = meta.get("attempt")
        (root / tid).mkdir(parents=True, exist_ok=True)
        (root / tid / "task.json").write_text(
            json.dumps(task_rec, indent=2), encoding="utf-8"
        )
        log(f"{tid}: skip — {reason}")
        return task_rec

    indep_need = int(DEFAULT_BUDGETS.get("independent_blind_attempts") or 2)
    indep_metas = [m for m in existing if _is_independent_meta(m)]
    indep_fails = [
        m for m in indep_metas
        if not (m.get("eligibility") or {}).get("blind_resolved")
    ]
    indep_pass = [
        m for m in indep_metas
        if (m.get("eligibility") or {}).get("blind_resolved")
    ]
    if indep_pass:
        task_rec["solved_attempt"] = indep_pass[0].get("attempt")
        (root / tid / "task.json").write_text(
            json.dumps(task_rec, indent=2), encoding="utf-8"
        )
        log(f"{tid}: found blind_independent solve; skip")
        return task_rec

    # Soft ceiling for *new independent* attempts only. Recovery/postmortem
    # still run after two independent fails even on legacy multi-fail tasks.
    if until_solved:
        ceiling = max_attempts if max_attempts and max_attempts > 0 else (
            indep_need + 1
        )
    else:
        ceiling = max(1, max_attempts)
    # If we already have ≥ indep_need fails on disk, allow one more recovery slot.
    if len(indep_fails) >= indep_need:
        ceiling = max(ceiling, len(existing) + 1)

    task = load_task(tid)
    launched = 0

    def _save() -> None:
        (root / tid).mkdir(parents=True, exist_ok=True)
        (root / tid / "task.json").write_text(
            json.dumps(task_rec, indent=2), encoding="utf-8"
        )

    # ---- Phase A: independent blind attempts ----
    while len(indep_fails) + len(indep_pass) < indep_need:
        if burst and launched >= burst:
            log(f"{tid}: burst={burst} reached after independent phase; yield")
            _save()
            return task_rec
        if len(task_rec["attempts"]) >= ceiling:
            break
        attempt = len(task_rec["attempts"]) + 1
        clear_incomplete_attempt(root, tid, attempt)
        log(f"{tid} attempt {attempt}: blind_independent "
            f"({len(indep_fails)+1}/{indep_need})")
        meta = run_attempt(
            task, attempt, root, budgets=DEFAULT_BUDGETS,
            mode="blind_independent",
        )
        task_rec["attempts"].append(meta)
        launched += 1
        el = meta.get("eligibility") or {}
        log(
            f"{tid} attempt {attempt}: class={el.get('dataset_class')} "
            f"blind={el.get('blind_resolved')} eligible={el.get('solution_eligible')} "
            f"status={meta['status']} runtime={meta['runtime_seconds']}s "
            f"api={meta['metrics']['api_calls']}"
        )
        _save()
        if el.get("blind_resolved"):
            task_rec["solved_attempt"] = attempt
            _save()
            return task_rec
        indep_fails.append(meta)
        existing = task_rec["attempts"]

    # Refresh independent fail dirs (need complete metadata.json).
    indep_dirs = []
    for meta in task_rec["attempts"]:
        if not _is_independent_meta(meta):
            continue
        if (meta.get("eligibility") or {}).get("blind_resolved"):
            continue
        n = int(meta.get("attempt") or 0)
        if n:
            indep_dirs.append(root / tid / f"attempt_{n}")

    if len(indep_dirs) < indep_need:
        # Need more independent attempts next burst.
        log(f"{tid}: independent fails so far={len(indep_dirs)}/"
            f"{indep_need}; wait for next burst")
        _save()
        return task_rec

    # ---- Phase B: forensic + one recovery ----
    recovery_metas = [
        m for m in task_rec["attempts"]
        if m.get("mode") == "blind_feedback_recovery"
        or (m.get("eligibility") or {}).get("dataset_class")
        == "blind_feedback_assisted"
    ]
    if not recovery_metas:
        # ALWAYS continue into forensic+recovery after 2 independent fails.
        # Burst only caps extra independent attempts above; it must not block
        # the recovery step or forensic never runs until a later round.
        forensic_dir = root / tid / "forensic_review"
        forensic_path = forensic_dir / "forensic_review.json"
        if forensic_path.is_file():
            forensic = json.loads(forensic_path.read_text(encoding="utf-8"))
            log(f"{tid}: reusing forensic_review on disk")
        else:
            log(f"{tid}: launching BLIND forensic reviewer "
                f"(no gold / no test_patch)")
            bundles = [load_attempt_bundle(p) for p in indep_dirs[:indep_need]]
            forensic = run_forensic_review(
                problem=task.get("problem_statement") or "",
                attempt_bundles=bundles,
                out_dir=forensic_dir,
            )
        task_rec["forensic_path"] = str(forensic_path)
        _save()

        attempt = len(task_rec["attempts"]) + 1
        clear_incomplete_attempt(root, tid, attempt)
        log(f"{tid} attempt {attempt}: blind_feedback_recovery")
        meta = run_attempt(
            task, attempt, root, budgets=DEFAULT_BUDGETS,
            mode="blind_feedback_recovery",
            forensic_analysis=forensic,
        )
        task_rec["attempts"].append(meta)
        launched += 1
        el = meta.get("eligibility") or {}
        log(
            f"{tid} attempt {attempt}: class={el.get('dataset_class')} "
            f"feedback={el.get('blind_feedback_resolved')} "
            f"eligible={el.get('solution_eligible')} "
            f"status={meta['status']} runtime={meta['runtime_seconds']}s"
        )
        if el.get("blind_feedback_resolved"):
            task_rec["blind_feedback_resolved_attempt"] = attempt
            task_rec["dataset_class_best"] = "blind_feedback_assisted"
            _save()
            return task_rec
        recovery_metas = [meta]
        _save()

    # ---- Phase C: local oracle postmortem (diagnostic only) ----
    post_path = root / tid / "oracle_postmortem.json"
    if not post_path.is_file():
        log(f"{tid}: local ORACLE POSTMORTEM (diagnostic; not training data)")
        forensic = {}
        fp = root / tid / "forensic_review" / "forensic_review.json"
        if fp.is_file():
            forensic = json.loads(fp.read_text(encoding="utf-8"))
        all_dirs = []
        for meta in task_rec["attempts"]:
            n = int(meta.get("attempt") or 0)
            if n:
                all_dirs.append(root / tid / f"attempt_{n}")
        # Prefer the two independent fails + recovery.
        use_dirs = (indep_dirs[:indep_need] + [
            root / tid / f"attempt_{recovery_metas[-1].get('attempt')}"
        ]) if recovery_metas else all_dirs
        post = run_oracle_postmortem(
            task=task,
            attempt_dirs=use_dirs,
            forensic=forensic,
            out_dir=root / tid,
        )
        task_rec["oracle_postmortem_path"] = str(post_path)
        task_rec["primary_failure"] = post.get("primary_failure")
        task_rec["repeated_rca_error"] = post.get("repeated_rca_error")
        task_rec["repeated_patch_error"] = post.get("repeated_patch_error")
    task_rec["escalation_complete"] = True
    task_rec["dataset_class_best"] = "unresolved"
    _save()
    log(f"{tid}: escalation_complete primary_failure="
        f"{task_rec.get('primary_failure')}")
    return task_rec


def build_report(records: list[dict], tasks: list[str], t0: float, root: Path,
                 concurrency: int) -> dict:
    rows = []
    solve1 = solve2 = 0
    success_runtimes: list[float] = []
    success_apis: list[float] = []
    success_tools: list[float] = []
    files_reads: list[float] = []
    repairs = 0
    stagnations = 0
    pytest_repair_success = 0
    for rec in records:
        if not rec.get("attempts"):
            continue
        solved = rec.get("solved_attempt") is not None
        if solved:
            if rec["solved_attempt"] == 1:
                solve1 += 1
            solve2 += 1
        att = rec["attempts"][rec["solved_attempt"] - 1] if solved else rec["attempts"][-1]
        m = att["metrics"]
        rows.append({
            "Task": rec["task"],
            "Solved": solved,
            "Attempt": att["attempt"],
            "Runtime": m.get("runtime_seconds"),
            "API calls": m.get("api_calls"),
            "Tool calls": m.get("tool_calls"),
            "Files read": m.get("files_read_count"),
            "Pytests": m.get("pytests"),
            "Repair": m.get("repairs", 0),
            "Compactions": m.get("compactions", 0),
            "Status": att.get("status"),
        })
        files_reads.append(m.get("files_read_count") or 0)
        if m.get("repairs"):
            repairs += 1
        if att.get("status") == "stagnation" or (m.get("stagnation_events") or 0) >= 2:
            stagnations += 1
        if solved:
            success_runtimes.append(m.get("runtime_seconds") or 0)
            success_apis.append(m.get("api_calls") or 0)
            success_tools.append(m.get("tool_calls") or 0)
            if m.get("repairs") and solved:
                pytest_repair_success += 1

    n = len(records)
    report = {
        "pilot": True,
        "scaffold": "glm_structured_v2",
        "concurrency": concurrency,
        "nim_rpm_cap": int(os.environ.get("GLM_NIM_RPM") or DEFAULT_RPM),
        "wall_minutes": round((time.time() - t0) / 60, 1),
        "tasks": tasks,
        "table": rows,
        "aggregates": {
            "solve_at_1": solve1 / n if n else 0,
            "solve_at_2": solve2 / n if n else 0,
            "total_solved": solve2,
            "n": n,
            "median_successful_runtime": median(success_runtimes),
            "median_successful_api_calls": median(success_apis),
            "median_tool_calls_success": median(success_tools),
            "average_files_read": (sum(files_reads) / len(files_reads)) if files_reads else 0,
            "repair_count": repairs,
            "pytest_failure_repair_success_count": pytest_repair_success,
            "stagnation_terminations": stagnations,
        },
        "records": records,
        "note": "STOP after pilot — do not auto-start 91-task sweep or LoRA training",
    }
    out = root / "pilot_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"pilot report -> {out}")

    md = [
        "| Task | Solved | Attempt | Runtime | API calls | Tool calls | Files read | Pytests | Repair | Compactions |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['Task']} | {r['Solved']} | {r['Attempt']} | {r['Runtime']} | "
            f"{r['API calls']} | {r['Tool calls']} | {r['Files read']} | "
            f"{r['Pytests']} | {r['Repair']} | {r['Compactions']} |"
        )
    (root / "pilot_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    agg = report["aggregates"]
    print(
        f"\nsolve@1={agg['solve_at_1']:.2f} solve@2={agg['solve_at_2']:.2f} "
        f"solved={agg['total_solved']}/{agg['n']} "
        f"median_success_runtime={agg['median_successful_runtime']} "
        f"median_success_api={agg['median_successful_api_calls']} "
        f"concurrency={concurrency}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="*", default=DEFAULT_PILOT)
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--root-dir", default=str(ROOT))
    ap.add_argument(
        "--concurrency", type=int, default=CONCURRENCY_DEFAULT,
        help=f"parallel task workers (1-{CONCURRENCY_CAP}; default {CONCURRENCY_DEFAULT}). "
             f"Proxy caps global NIM traffic at ~{DEFAULT_RPM} rpm / {DEFAULT_INFLIGHT} inflight.",
    )
    ap.add_argument("--rpm", type=int, default=DEFAULT_RPM,
                    help=f"NIM requests/min cap enforced by local proxy (default {DEFAULT_RPM})")
    ap.add_argument("--inflight", type=int, default=DEFAULT_INFLIGHT,
                    help=f"max simultaneous upstream NIM calls (default {DEFAULT_INFLIGHT})")
    ap.add_argument("--restart-proxy", action="store_true",
                    help="force-restart the local NIM proxy with the given rpm/inflight")
    ap.add_argument("--dry-run", action="store_true", help="validate selection only")
    args = ap.parse_args()
    tasks = list(args.tasks)
    assert_dev_only(tasks)
    concurrency = max(1, min(args.concurrency, CONCURRENCY_CAP))
    if concurrency != args.concurrency:
        log(f"clamping concurrency {args.concurrency} -> {concurrency}")

    root = Path(args.root_dir)
    if not root.is_absolute():
        root = PROJ / root
    root.mkdir(parents=True, exist_ok=True)
    (root / "pilot_tasks.json").write_text(json.dumps({
        "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tasks": tasks,
        "max_attempts": args.max_attempts,
        "concurrency": concurrency,
        "nim_rpm_cap": args.rpm,
        "nim_max_inflight": args.inflight,
        "budgets": DEFAULT_BUDGETS,
        "excludes": sorted(HOLDOUT),
        "note": "Pilot only — do not auto-launch 91-task sweep",
    }, indent=2), encoding="utf-8")

    log(f"pilot tasks={tasks} concurrency={concurrency} rpm_cap={args.rpm}")
    if args.dry_run:
        log("dry-run complete")
        return

    os.environ["GLM_NIM_RPM"] = str(args.rpm)
    os.environ["GLM_NIM_MAX_INFLIGHT"] = str(args.inflight)
    ensure_proxy(restart=args.restart_proxy, rpm=args.rpm, inflight=args.inflight)

    t0 = time.time()
    records: list[dict] = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(work_task, tid, root, args.max_attempts): tid for tid in tasks}
        for fut in as_completed(futs):
            tid = futs[fut]
            try:
                rec = fut.result()
            except Exception as exc:  # noqa: BLE001
                log(f"{tid}: worker crashed: {exc!r}")
                rec = {"task": tid, "attempts": [], "solved_attempt": None,
                       "crash": repr(exc)}
            records.append(rec)
            # Live progress snapshot
            (root / "progress.json").write_text(json.dumps({
                "finished": len(records),
                "total": len(tasks),
                "concurrency": concurrency,
                "records": sorted(records, key=lambda r: r["task"]),
            }, indent=2), encoding="utf-8")

    records = sorted(records, key=lambda r: tasks.index(r["task"]) if r["task"] in tasks else 999)
    build_report(records, tasks, t0, root, concurrency)
    log("PILOT_COMPLETE — awaiting decision before any full sweep")


if __name__ == "__main__":
    main()
