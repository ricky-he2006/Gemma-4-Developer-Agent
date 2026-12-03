#!/usr/bin/env python3
"""Report + winning-trajectory selection for the Qwen teacher CLEAN run.

Reads the clean (no-web) results under <root> (default results/qwen_teacher_clean),
cross-references the Gemma baselines, and produces:

  - the §8 report table:
        | Task | Gemma result | Qwen attempts | Qwen resolved
          | Winning attempt | Tool calls | Runtime | Repair? |
  - the §8 stats (solve@1, solve-after-retries, verified teacher wins,
    avg successful tool calls / runtime, pytest-failure->repair->pass count,
    Gemma-failed-but-Qwen-solved, training-eligible trajectories);
  - the §6 winning-attempt selection per task, written to report.json so the
    later (separate) training step has an explicit, defensible candidate list.

This script is READ-ONLY: it never launches the driver, never trains, and does
not touch Submission 2 / V10 / V10.1. It only reads results directories and
writes report.md + report.json into <root>.

Usage:
  python qwen_teacher_report.py [--root-dir results/qwen_teacher_clean]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
PROJ = os.path.dirname(PIPE)

ROOT = os.path.join(PROJ, "results", "qwen_teacher_clean")
GEMMA_DEV = os.path.join(PROJ, "results", "v101_base_dev")
GEMMA_ALL = [
    os.path.join(PROJ, "results", "agent_eval_r2"),
    os.path.join(PROJ, "results", "cmp_step1_base"),
    os.path.join(PROJ, "results", "cmp_val_sub2"),
    GEMMA_DEV,
]
MODEL = "Qwen3.8-27B-NVFP4 (local vLLM 'spark', no web access)"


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


def gemma_success_anywhere(iid):
    """True if Gemma solved this task in ANY recorded run."""
    for src in GEMMA_ALL:
        rows = rows_by_id(src)
        if iid in rows and rows[iid].get("resolved"):
            return True
    return False


def _fmt_runtime(sec):
    if sec is None:
        return "—"
    sec = int(sec)
    if sec >= 60:
        return f"{sec}s ({sec // 60}m{sec % 60:02d}s)"
    return f"{sec}s"


def _sig(attempt):
    return (attempt.get("metadata") or {}).get("signals") or {}


def pick_winner(attempts):
    """Pick the training-candidate attempt for a task (§6).

    Only attempts verified resolved by the private evaluator AND
    competition-compatible (no web) are eligible. Among those, rank best-first
    by the §6 priority order:
      (2) real pytest executed successfully  -> pytest_final_passed
      (3) evidence-grounded investigation    -> files_read + pytest_runs + repair
      (4) correct / minimal patch            -> smaller patch_chars
      (5) efficient tool usage / runtime     -> fewer tool_calls, shorter runtime
    A short attempt with "unsupported jumps" (little evidence, no passing
    pytest) therefore ranks BELOW a longer, better-grounded one — we do NOT
    blindly pick the shortest. Returns the attempt dict, or None.
    """
    cands = []
    for a in attempts:
        row = a.get("row") or {}
        meta = a.get("metadata") or {}
        if not row.get("resolved"):
            continue
        if not meta.get("competition_compatible", False):
            continue
        cands.append(a)
    if not cands:
        return None

    def evidence(a):
        s = _sig(a)
        return (int(s.get("files_read", 0))
                + int(s.get("pytest_runs", 0))
                + (2 if s.get("repair") else 0))

    def key(a):
        row = a["row"]
        s = _sig(a)
        return (
            0 if s.get("pytest_final_passed") else 1,   # (2) real pytest passed
            -evidence(a),                                # (3) more evidence first
            int(row.get("patch_chars") or 0),           # (4) minimal patch
            int(row.get("tool_calls") or 0),            # (5) fewer tools
            float(row.get("duration_seconds") or 0.0),  # (5) shorter runtime
        )

    return sorted(cands, key=key)[0]


def gemma_result_str(row):
    if row is None:
        return "n/a"
    if row.get("resolved"):
        return "PASS"
    if row.get("patch_chars", 0) > 0:
        return "fail (patch rejected)"
    if row.get("exit_code") == -1:
        return "fail (timeout)"
    return "fail"


def load_pinned(root):
    pin_path = os.path.join(root, "pilot_tasks.json")
    if os.path.isfile(pin_path):
        with open(pin_path, encoding="utf-8") as fh:
            return json.load(fh).get("tasks", [])
    # No pin file: fall back to whatever task dirs exist.
    if os.path.isdir(root):
        return sorted(d for d in os.listdir(root)
                      if os.path.isdir(os.path.join(root, d)))
    return []


def build_report(root):
    tasks = load_pinned(root)
    gemma_dev = rows_by_id(GEMMA_DEV)

    per_task = []
    winners = {}
    for task in tasks:
        tjson = os.path.join(root, task, "task.json")
        record = None
        if os.path.isfile(tjson):
            with open(tjson, encoding="utf-8") as fh:
                record = json.load(fh)
        attempts = (record or {}).get("attempts", []) if record else []
        solved_attempt = (record or {}).get("solved_attempt")
        # Robust: count the task as solved if ANY attempt row is resolved, even
        # if task.json's solved_attempt wasn't persisted for the winning write
        # (the pilot writes task.json before it sets that field on the winner).
        resolved_attempts = [a["attempt"] for a in attempts
                             if (a.get("row") or {}).get("resolved")]
        if solved_attempt is None and resolved_attempts:
            solved_attempt = min(resolved_attempts)
        n_attempts = len(attempts)
        qwen_resolved = solved_attempt is not None
        winner = pick_winner(attempts)
        g_row = gemma_dev.get(task)

        if winner is not None:
            wrow = winner["row"]
            winners[task] = {
                "attempt": winner["attempt"],
                "tool_calls": wrow.get("tool_calls"),
                "runtime_seconds": wrow.get("duration_seconds"),
                "patch_chars": wrow.get("patch_chars"),
                "repair": _sig(winner).get("repair", False),
                "pytest_final_passed": _sig(winner).get("pytest_final_passed", False),
                "training_eligible": (winner.get("metadata") or {})
                                     .get("training_eligible", False),
                "attempt_dir": os.path.join(root, task,
                                            f"attempt_{winner['attempt']}"),
            }

        per_task.append({
            "task": task,
            "gemma_result": gemma_result_str(g_row),
            "gemma_v101_base_dev": g_row,
            "qwen_attempts": n_attempts,
            "qwen_resolved": qwen_resolved,
            "solved_attempt": solved_attempt,
            "winning_attempt": (winner["attempt"] if winner else None),
            "winning": winners.get(task),
            "gemma_failed_but_qwen_solved": (
                qwen_resolved and not gemma_success_anywhere(task)),
            "gemma_overlap": (
                qwen_resolved and gemma_success_anywhere(task)),
            # every attempt's repair flag, for the repair->pass stat
            "attempt_repairs": [_sig(a).get("repair", False)
                                for a in attempts],
            "attempt_eligible": [(a.get("metadata") or {})
                                 .get("training_eligible", False)
                                 for a in attempts],
        })

    # ---- stats (§8) ----
    total_tasks = len(tasks)
    solved = [t for t in per_task if t["qwen_resolved"]]
    solve_at_1 = [t for t in solved if t["solved_attempt"] == 1]
    solve_after_retry = [t for t in solved if (t["solved_attempt"] or 0) > 1]
    teacher_wins = [t for t in per_task if t["gemma_failed_but_qwen_solved"]]
    overlap = [t for t in per_task if t["gemma_overlap"]]
    win_rows = [winners[t["task"]] for t in per_task if t["winning"]]
    avg_tools = (sum(w["tool_calls"] for w in win_rows
                     if w.get("tool_calls") is not None)
                 / max(1, sum(1 for w in win_rows if w.get("tool_calls") is not None))
                 if win_rows else None)
    runtimes = [w["runtime_seconds"] for w in win_rows
                if w.get("runtime_seconds") is not None]
    avg_runtime = (sum(runtimes) / len(runtimes)) if runtimes else None
    repair_episodes = sum(
        sum(1 for r in t["attempt_repairs"] if r) for t in per_task)
    repair_tasks = sum(1 for t in per_task
                       if any(t["attempt_repairs"]))
    eligible_attempts = sum(
        sum(1 for e in t["attempt_eligible"] if e) for t in per_task)
    eligible_tasks = sum(1 for t in per_task
                         if t["winning"] and t["winning"].get("training_eligible"))

    stats = {
        "total_tasks": total_tasks,
        "qwen_solved": len(solved),
        "qwen_solve_rate": (round(len(solved) / total_tasks, 3)
                           if total_tasks else None),
        "solve_at_1": len(solve_at_1),
        "solve_at_1_tasks": [t["task"] for t in solve_at_1],
        "solve_after_retry": len(solve_after_retry),
        "solve_after_retry_tasks": [t["task"] for t in solve_after_retry],
        "verified_teacher_wins": len(teacher_wins),
        "teacher_wins_tasks": [t["task"] for t in teacher_wins],
        "gemma_overlap": len(overlap),
        "gemma_overlap_tasks": [t["task"] for t in overlap],
        "avg_successful_tool_calls": (round(avg_tools, 1)
                                      if avg_tools is not None else None),
        "avg_successful_runtime_seconds": (round(avg_runtime, 1)
                                          if avg_runtime is not None else None),
        "pytest_failure_repair_pass_episodes": repair_episodes,
        "tasks_with_repair": repair_tasks,
        "training_eligible_trajectories": eligible_attempts,
        "tasks_with_eligible_winner": eligible_tasks,
    }

    return {"per_task": per_task, "winners": winners, "stats": stats}


def render_markdown(root, report):
    stats = report["stats"]
    per_task = report["per_task"]
    lines = []
    lines.append("# Qwen 3.8-27B teacher — clean (no-web) pilot report")
    lines.append("")
    lines.append(f"- Root: `{os.path.relpath(root, PROJ)}`")
    lines.append(f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- Teacher: {MODEL}")
    lines.append("- Integrity: sandbox `network_mode=none`, 0 volume mounts, "
                 "`test_patch` applied only in the separate verification "
                 "container AFTER the session ends; web tools unregistered in "
                 "`swegemma.tools.create_tools` and absent from the "
                 "submission. Gold patch and hidden tests never reachable by "
                 "the agent.")
    lines.append("")
    lines.append("## Per-task")
    lines.append("")
    lines.append("| Task | Gemma result | Qwen attempts | Qwen resolved "
                 "| Winning attempt | Tool calls | Runtime | Repair? |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for t in per_task:
        w = t["winning"]
        lines.append(
            "| {task} | {gemma} | {att} | {res} | {win} | {tools} | "
            "{rt} | {rep} |".format(
                task=t["task"],
                gemma=t["gemma_result"],
                att=t["qwen_attempts"],
                res="yes" if t["qwen_resolved"] else "no",
                win=(t["winning_attempt"]
                     if t["winning_attempt"] is not None else "—"),
                tools=(w["tool_calls"] if w else "—"),
                rt=_fmt_runtime(w["runtime_seconds"]) if w else "—",
                rep=("yes" if w and w["repair"] else "no") if w else "—",
            ))
    lines.append("")
    lines.append("## Stats")
    lines.append("")
    lines.append(f"- total tasks: {stats['total_tasks']}")
    lines.append(f"- Qwen solved: {stats['qwen_solved']}"
                 + (f" ({stats['qwen_solve_rate']:.0%})"
                    if stats['qwen_solve_rate'] is not None else ""))
    lines.append(f"- Qwen solve@1: {stats['solve_at_1']} "
                 f"({', '.join(stats['solve_at_1_tasks']) or '—'})")
    lines.append(f"- Qwen solve after retries: {stats['solve_after_retry']} "
                 f"({', '.join(stats['solve_after_retry_tasks']) or '—'})")
    lines.append(f"- verified teacher wins (Gemma-failed, Qwen-solved): "
                 f"{stats['verified_teacher_wins']} "
                 f"({', '.join(stats['teacher_wins_tasks']) or '—'})")
    lines.append(f"- overlap (Gemma already solved somewhere): "
                 f"{stats['gemma_overlap']} "
                 f"({', '.join(stats['gemma_overlap_tasks']) or '—'})")
    lines.append(f"- avg successful tool calls: "
                 f"{stats['avg_successful_tool_calls']}")
    lines.append(f"- avg successful runtime: "
                 f"{_fmt_runtime(stats['avg_successful_runtime_seconds'])}")
    lines.append(f"- pytest-failure→repair→pass episodes: "
                 f"{stats['pytest_failure_repair_pass_episodes']} "
                 f"(across {stats['tasks_with_repair']} tasks)")
    lines.append(f"- training-eligible trajectories: "
                 f"{stats['training_eligible_trajectories']} attempts / "
                 f"{stats['tasks_with_eligible_winner']} tasks "
                 "with an eligible winner")
    lines.append("")
    lines.append("## Primary question")
    lines.append("")
    lines.append("> Can Qwen3.8-27B solve tasks Gemma misses using ONLY "
                 "information and capabilities that will exist at competition "
                 "inference time?")
    lines.append("")
    sr = stats['qwen_solve_rate']
    if sr is None:
        verdict = "No results yet (run not complete / no tasks finished)."
    else:
        verdict = (
            f"Qwen solved {stats['qwen_solved']}/{stats['total_tasks']} "
            f"({sr:.0%}) of the Gemma-failed pilot tasks with no web access. "
            f"{stats['verified_teacher_wins']} are verified teacher wins "
            "(Gemma never solved them in any recorded run). "
            f"{stats['training_eligible_trajectories']} trajectory attempt(s) "
            f"are competition-compatible and training-eligible."
        )
    lines.append(verdict)
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root-dir", default=ROOT,
                    help="clean-run results dir (default "
                         "results/qwen_teacher_clean)")
    args = ap.parse_args()
    root = args.root_dir
    if not os.path.isabs(root):
        root = os.path.join(PROJ, root)
    root = os.path.abspath(root)

    if not os.path.isdir(root):
        sys.exit(f"root dir does not exist yet: {root}")

    report = build_report(root)

    md = render_markdown(root, report)
    os.makedirs(root, exist_ok=True)
    md_path = os.path.join(root, "report.md")
    json_path = os.path.join(root, "report.json")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md + "\n")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(md)
    print(f"\n[report] -> {md_path}\n[report] -> {json_path}")


if __name__ == "__main__":
    main()
