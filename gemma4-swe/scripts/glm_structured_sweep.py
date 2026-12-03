#!/usr/bin/env python3
"""Full public-pool sweep for the structured NIM teacher (v2).

Rules:
  - default: all 129 public Kaggle tasks (dev + val) so teacher trajectories
    exist for a later full-set student train after a val gate
  - optional --dev-only: old 91-task pool (split.dev, val/Rich4 excluded)
  - restartable: skip tasks already verified resolved
  - incomplete attempts are cleared and re-run
  - concurrency under the local NIM proxy RPM/inflight caps
  - NEVER auto-starts LoRA training

Pilot/sweep results in results/glm53_nim_teacher_v2/ are reused (solved skipped).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ / "local_verify"))

# Reuse pilot helpers (proxy, work_task, logging, holdouts).
_spec = importlib.util.spec_from_file_location(
    "glm_structured_pilot", HERE / "glm_structured_pilot.py"
)
pilot = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(pilot)

from glm_structured.orchestrator import DEFAULT_BUDGETS  # noqa: E402

ROOT = PROJ / "results" / "glm53_nim_teacher_v2"
PIN_DEV = PROJ / "results" / "glm53_nim_teacher" / "dev_tasks.json"
PIN_FULL = PROJ / "results" / "glm53_nim_teacher" / "public_tasks_129.json"
TASKS_JSONL = PROJ / "gemma-4-developer-agent" / "tasks.jsonl"
SPLIT = PROJ / "local_verify" / "split.json"
HOLDOUT = pilot.HOLDOUT
SUMMARY = ROOT / "glm_structured_summary.json"
PROGRESS = ROOT / "progress.json"
LOG = PROJ / "gemma4-swe" / "logs" / "glm_structured_sweep.log"


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# Override pilot's log so work_task messages go to the sweep log too.
pilot.log = log  # type: ignore[attr-defined]
pilot.LOG = LOG


def load_all_public_tasks() -> list[str]:
    """All 129 public Kaggle tasks from tasks.jsonl (stable sort)."""
    ids: list[str] = []
    with TASKS_JSONL.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ids.append(json.loads(line)["instance_id"])
    ids = sorted(set(ids))
    if len(ids) != 129:
        raise SystemExit(f"expected 129 public tasks, found {len(ids)}")
    PIN_FULL.parent.mkdir(parents=True, exist_ok=True)
    PIN_FULL.write_text(json.dumps({
        "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "gemma-4-developer-agent/tasks.jsonl (full public 129)",
        "n_tasks": len(ids),
        "tasks": ids,
        "note": (
            "Teacher may collect trajectories on val tasks. For student "
            "training: first train on split.dev only, gate on split.val, "
            "then optionally retrain on all eligible teacher trajectories."
        ),
    }, indent=2), encoding="utf-8")
    log(f"using full public task list ({len(ids)} tasks)")
    return ids


def load_dev_tasks() -> list[str]:
    """Legacy 91-task pool: split.dev, excluding val + Rich4 holdout."""
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    dev, val = set(split["dev"]), set(split["val"])
    pool = sorted(dev - val - HOLDOUT)
    if pool and (set(pool) & (val | HOLDOUT)):
        raise SystemExit("val/holdout leak in sweep pool")
    if PIN_DEV.is_file():
        pinned = json.loads(PIN_DEV.read_text(encoding="utf-8"))["tasks"]
        bad = [t for t in pinned if t not in set(pool)]
        if bad:
            raise SystemExit(f"pinned tasks outside pool: {bad}")
        log(f"using pinned dev task list ({len(pinned)} tasks)")
        return list(pinned)
    PIN_DEV.parent.mkdir(parents=True, exist_ok=True)
    PIN_DEV.write_text(json.dumps({
        "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "split.json dev pool (val + Rich4 holdout excluded)",
        "n_tasks": len(pool),
        "tasks": pool,
    }, indent=2), encoding="utf-8")
    log(f"pinned new dev task list: {len(pool)} tasks")
    return pool


def preflight_model(model: str, timeout: float | None = None) -> None:
    """Fail fast if the teacher model cannot complete a tiny chat call."""
    import urllib.request

    # DeepSeek free NIM often has 150–220s TTFT; keep a long default.
    if timeout is None:
        timeout = 300.0 if "deepseek" in (model or "").lower() else 120.0

    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Reply PONG"}],
        "temperature": 0.2,
        "max_tokens": 16,
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8900/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
        log(f"preflight OK model={model} {time.time() - t0:.1f}s content={content!r}")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"preflight FAILED for {model} after {time.time() - t0:.1f}s: {exc!r}. "
            f"Refusing to burn task attempts. Set TEACHER_MODEL to a working NIM model."
        ) from exc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--max-attempts", type=int, default=0,
                    help="attempt ceiling per task (0 = until_solved safety "
                         "ceiling of 100). Ignored as a stop condition when "
                         "--until-solved is on, except as a safety cap.")
    ap.add_argument("--until-solved", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="keep retrying each task until private eval resolves "
                         "(default: true)")
    ap.add_argument("--burst", type=int, default=2,
                    help="new attempts per task per scheduling round "
                         "(default 2; keeps hard tasks from monopolizing workers)")
    ap.add_argument("--full-public", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="run all 129 public Kaggle tasks (default: true). "
                         "Use --dev-only / --no-full-public for the old 91-task pool.")
    ap.add_argument("--dev-only", action="store_true",
                    help="alias for --no-full-public (91-task split.dev pool)")
    ap.add_argument("--rpm", type=int, default=20)
    ap.add_argument("--inflight", type=int, default=10)
    ap.add_argument("--restart-proxy", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--root-dir", default=str(ROOT))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=os.environ.get(
        "TEACHER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
                    help="NVIDIA NIM model id for the teacher")
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args()
    os.environ["TEACHER_MODEL"] = args.model

    concurrency = max(1, min(args.concurrency, pilot.CONCURRENCY_CAP))
    root = Path(args.root_dir)
    if not root.is_absolute():
        root = PROJ / root
    root.mkdir(parents=True, exist_ok=True)
    # Bind summary/progress to the chosen root (not the glm53 default).
    global SUMMARY, PROGRESS
    SUMMARY = root / "glm_structured_summary.json"
    PROGRESS = root / "progress.json"

    if args.dev_only:
        args.full_public = False
    tasks = load_all_public_tasks() if args.full_public else load_dev_tasks()
    if args.only:
        unknown = set(args.only) - set(tasks)
        if unknown:
            raise SystemExit(f"--only outside pool: {sorted(unknown)}")
        tasks = [t for t in tasks if t in set(args.only)]

    def _finished(tid: str, rec: dict) -> bool:
        if rec.get("solved_attempt") or rec.get("blind_feedback_resolved_attempt"):
            return True
        if rec.get("escalation_complete"):
            return True
        if (root / tid / "oracle_postmortem.json").is_file():
            return True
        for meta in pilot._scan_attempts_on_disk(root, tid):
            el = meta.get("eligibility") or {}
            if el.get("blind_resolved") or el.get("blind_feedback_resolved"):
                return True
        return False

    # Skip finished tasks (blind solve, feedback solve, or full escalation).
    pending = []
    already = []
    for tid in tasks:
        rec = pilot.load_task_record(root, tid)
        if _finished(tid, rec):
            already.append(tid)
            continue
        pending.append(tid)

    def _indep_fail_count(tid: str) -> int:
        n = 0
        for meta in pilot._scan_attempts_on_disk(root, tid):
            el = meta.get("eligibility") or {}
            if meta.get("mode") == "blind_feedback_recovery":
                continue
            if el.get("dataset_class") == "blind_feedback_assisted":
                continue
            if el.get("blind_resolved"):
                continue
            n += 1
        return n

    def _has_recovery(tid: str) -> bool:
        if (root / tid / "forensic_review" / "forensic_review.json").is_file():
            # forensic alone isn't recovery, but check attempts
            pass
        for meta in pilot._scan_attempts_on_disk(root, tid):
            el = meta.get("eligibility") or {}
            if meta.get("mode") == "blind_feedback_recovery":
                return True
            if el.get("dataset_class") == "blind_feedback_assisted":
                return True
            if el.get("blind_feedback_resolved"):
                return True
        return False

    def _schedule_key(tid: str):
        """Forensic-ready first, then least-tried."""
        fails = _indep_fail_count(tid)
        ready = 0 if (fails >= 2 and not _has_recovery(tid)) else 1
        return (ready, len(pilot._scan_attempts_on_disk(root, tid)), tid)

    pending.sort(key=_schedule_key)
    n_forensic_ready = sum(1 for t in pending if _schedule_key(t)[0] == 0)
    log(
        f"sweep start scaffold=glm_structured_v4_escalation tasks={len(tasks)} "
        f"already_done={len(already)} pending={len(pending)} "
        f"forensic_ready={n_forensic_ready} "
        f"concurrency={concurrency} until_solved={args.until_solved} "
        f"burst={args.burst} "
        f"max_attempts={args.max_attempts or ('escalation_chain' if args.until_solved else 3)} "
        f"rpm={args.rpm} inflight={args.inflight}"
    )
    log("NOTE: will NOT auto-start LoRA training when complete")
    if args.dry_run:
        log(f"dry-run pending sample: {pending[:20]}")
        return

    os.environ["GLM_NIM_RPM"] = str(args.rpm)
    os.environ["GLM_NIM_MAX_INFLIGHT"] = str(args.inflight)
    os.environ["TEACHER_MODEL"] = args.model
    pilot.ensure_proxy(
        restart=args.restart_proxy, rpm=args.rpm, inflight=args.inflight
    )
    if not args.skip_preflight:
        preflight_model(args.model)

    started = time.time()
    records: list[dict] = []
    lock_records = []

    def _save_progress() -> None:
        solved_n = sum(1 for r in records if r.get("solved_attempt"))
        feedback_n = sum(
            1 for r in records if r.get("blind_feedback_resolved_attempt")
        )
        esc_n = sum(1 for r in records if r.get("escalation_complete"))
        PROGRESS.write_text(json.dumps({
            "finished": len(records),
            "total": len(tasks),
            "blind_independent_solved": solved_n,
            "blind_feedback_solved": feedback_n,
            "escalation_complete": esc_n,
            "pending_at_start": len(pending),
            "already_done_at_start": len(already),
            "concurrency": concurrency,
            "wall_minutes": round((time.time() - started) / 60, 1),
            "records": sorted(records, key=lambda r: r["task"]),
        }, indent=2), encoding="utf-8")

    # Include already-done records in final summary.
    for tid in already:
        rec = pilot.load_task_record(root, tid)
        for meta in pilot._scan_attempts_on_disk(root, tid):
            if meta not in (rec.get("attempts") or []):
                rec.setdefault("attempts", []).append(meta)
            el = meta.get("eligibility") or {}
            if el.get("blind_resolved") and not rec.get("solved_attempt"):
                rec["solved_attempt"] = meta.get("attempt")
            if el.get("blind_feedback_resolved") and not rec.get(
                "blind_feedback_resolved_attempt"
            ):
                rec["blind_feedback_resolved_attempt"] = meta.get("attempt")
        if (root / tid / "oracle_postmortem.json").is_file():
            rec["escalation_complete"] = True
        records.append(rec)
    _save_progress()

    # Escalation chain = 2 independent + 1 recovery (postmortem is not an attempt).
    ceiling = (
        args.max_attempts if args.max_attempts > 0
        else (3 if args.until_solved else 3)
    )
    burst = max(0, args.burst)
    # Round-robin: each round runs ``burst`` new attempts per still-pending task
    # so until_solved cannot park both workers on the same two hard tasks forever.
    by_task = {r["task"]: r for r in records}
    round_n = 0
    # Wave scheduling: only run `concurrency` tasks at a time, then re-prioritize.
    # Previously all pending were queued in one ThreadPoolExecutor, so forensic
    # recovery waited until the entire 100+ task round finished (~days).
    while pending:
        round_n += 1
        pending.sort(key=_schedule_key)
        wave = pending[: max(1, concurrency)]
        n_ready = sum(1 for t in wave if _schedule_key(t)[0] == 0)
        log(
            f"wave {round_n}: scheduling {len(wave)}/{len(pending)} "
            f"(forensic_ready_in_wave={n_ready}), burst={burst or 'unlimited'}"
        )
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = {
                ex.submit(
                    pilot.work_task, tid, root, ceiling,
                    until_solved=args.until_solved,
                    burst=burst,
                ): tid
                for tid in wave
            }
            for fut in as_completed(futs):
                tid = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:  # noqa: BLE001
                    log(f"{tid}: worker crashed: {exc!r}")
                    rec = {"task": tid, "attempts": [], "solved_attempt": None,
                           "crash": repr(exc)}
                by_task[tid] = rec
                records[:] = list(by_task.values())
                _save_progress()
                solved_n = sum(1 for r in records if r.get("solved_attempt"))
                fb_n = sum(
                    1 for r in records if r.get("blind_feedback_resolved_attempt")
                )
                esc_n = sum(1 for r in records if r.get("escalation_complete"))
                log(
                    f"progress blind={solved_n} feedback={fb_n} "
                    f"escalated={esc_n}/{len(tasks)} "
                    f"(wave {round_n}, task={tid})"
                )

        if not args.until_solved:
            break
        # Rebuild full unfinished set from disk (not just this wave).
        pending = [tid for tid in tasks if not _finished(tid, by_task.get(tid) or pilot.load_task_record(root, tid))]
        if not pending:
            break
        if burst <= 0:
            break

    finished = time.time()
    records = sorted(by_task.values(), key=lambda r: r["task"])
    solved = [r for r in records if r.get("solved_attempt")]
    feedback = [r for r in records if r.get("blind_feedback_resolved_attempt")]
    escalated = [r for r in records if r.get("escalation_complete")]
    stats = {
        "tasks_attempted": len(records),
        "blind_independent_solved": len(solved),
        "blind_feedback_solved": len(feedback),
        "escalation_complete": len(escalated),
        "blind_or_feedback_solved": len(solved) + len(feedback),
        "solve_rate_blind_independent": (
            round(len(solved) / len(records), 3) if records else None
        ),
        "solve_rate_blind_or_feedback": (
            round((len(solved) + len(feedback)) / len(records), 3)
            if records else None
        ),
        "total_attempts": sum(len(r.get("attempts") or []) for r in records),
        "solve_by_attempt": {
            str(k): sum(1 for r in solved if r.get("solved_attempt") == k)
            for k in sorted(
                {r["solved_attempt"] for r in solved if r.get("solved_attempt")}
            )
        },
        "budgets": DEFAULT_BUDGETS,
        "concurrency": concurrency,
        "max_attempts": args.max_attempts,
        "nim_rpm_cap": args.rpm,
    }
    summary = {
        "model": os.environ.get("TEACHER_MODEL", "deepseek-ai/deepseek-v4.1-flash"),
        "scaffold": "glm_structured_v4_escalation",
        "teacher": (
            "v4 scaffold + escalation: blind×2 → forensic → recovery → "
            "local oracle postmortem (no LoRA)"
        ),
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(finished)),
        "wall_minutes": round((finished - started) / 60, 1),
        "selection": {
            "n_tasks": len(tasks),
            "source": (
                "full public 129" if args.full_public
                else "dev pool excluding val + Rich4"
            ),
            "excludes": [] if args.full_public else sorted(HOLDOUT),
        },
        "tasks": records,
        "stats": stats,
        "note": "SWEEP_COMPLETE — distillation/LoRA is a SEPARATE manual decision",
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(
        f"sweep done in {summary['wall_minutes']} min: "
        f"blind={stats['blind_independent_solved']} "
        f"feedback={stats['blind_feedback_solved']} "
        f"escalated={stats['escalation_complete']}/{stats['tasks_attempted']}"
    )
    log(f"summary -> {SUMMARY}")
    log("SWEEP_COMPLETE (no training; distillation is a separate decision)")


if __name__ == "__main__":
    main()
