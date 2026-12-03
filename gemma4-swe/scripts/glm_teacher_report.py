#!/usr/bin/env python3
"""GLM-5.3 NIM teacher sweep report.

Read-only over results/glm53_nim_teacher (+ the proxy api_log, the
archived Qwen run, and Gemma dev/eval rows) and writes
results/glm53_nim_teacher/glm_report.json plus a console table.

Metrics (per the experiment spec):
  - tasks attempted; solve@1 / solve@2 / solve@3
  - total solved / unresolved
  - total API calls; total input / output / reasoning tokens (NIM usage)
  - average / median runtime (all attempts + winning attempts)
  - average / median tool calls (all attempts + winning attempts)
  - pytest failure->repair->success attempt count
  - solution-eligible trajectories: no gold/test_patch exposure (by
    construction: net=none sandbox, 0 mounts, test_patch applied only
    in the verification container), no web tools, real edit, real
    pytest, hidden evaluator resolved
  - end-to-end-eligible: solution-eligible AND proper final submission
    (submit_patch) — a verified solution that forgot submit_patch is
    still solution-eligible but not end-to-end-eligible
  - tasks Gemma failed but GLM solved
  - comparison with the Qwen clean run
  - unresolved task list
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import traces_to_v10 as t10  # noqa: E402

PIPE = os.path.dirname(HERE)
PROJ = os.path.dirname(PIPE)
ROOT = Path(os.path.join(PROJ, "results", "glm53_nim_teacher"))
API_LOG = ROOT / "api_log.jsonl"
QWEN_REPORT = os.path.join(PROJ, "results", "qwen_teacher_clean", "report.json")
GEMMA_DEV = os.path.join(PROJ, "results", "v101_base_dev")
GEMMA_ALL = [
    os.path.join(PROJ, "results", "agent_eval_r2"),
    os.path.join(PROJ, "results", "cmp_step1_base"),
    os.path.join(PROJ, "results", "cmp_val_sub2"),
    GEMMA_DEV,
]


def rows_by_id(results_dir):
    path = os.path.join(results_dir, "summary.jsonl")
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    row = json.loads(line)
                    out[row["instance_id"]] = row
                except Exception:
                    continue
    return out


def load_tasks():
    tasks = {}
    for task_dir in sorted(ROOT.glob("*/")):
        name = task_dir.name
        if not name.replace("_", "").isalnum() or name in ("patches", "hidden_eval"):
            continue
        tj = task_dir / "task.json"
        if not tj.is_file():
            continue
        try:
            with open(tj, encoding="utf-8") as fh:
                tasks[name] = json.load(fh)
        except Exception:
            continue
    return tasks


def avg_med(values):
    if not values:
        return None, None
    return round(statistics.mean(values), 1), round(statistics.median(values), 1)


def main():
    tasks = load_tasks()
    if not tasks:
        raise SystemExit(f"no task records found under {ROOT}")

    # Per-task solve info + per-attempt eligibility.
    solve_by_attempt = {1: 0, 2: 0, 3: 0}
    solved, unresolved = [], []
    api_stats = {"attempts": 0, "solved": 0}
    all_durations, win_durations = [], []
    all_tools, win_tools = [], []
    repair_count = 0
    solution_eligible, e2e_eligible = [], []
    gemma_failed_glm_solved = []

    for task, record in sorted(tasks.items()):
        attempts = record.get("attempts", [])
        solved_attempt = record.get("solved_attempt")
        if solved_attempt:
            solved.append(task)
            if 1 <= solved_attempt <= 3:
                solve_by_attempt[solved_attempt] += 1
            for a in attempts:
                if a["attempt"] == solved_attempt:
                    row = a["row"]
                    win_durations.append(float(row.get("duration_seconds") or 0))
                    win_tools.append(int(row.get("tool_calls") or 0))
        else:
            unresolved.append(task)
        for a in attempts:
            row = a["row"]
            meta = a.get("metadata") or {}
            api_stats["attempts"] += 1
            all_durations.append(float(row.get("duration_seconds") or 0))
            all_tools.append(int(row.get("tool_calls") or 0))
            if row.get("resolved"):
                api_stats["solved"] += 1
            signals = meta.get("signals") or {}
            if signals.get("repair"):
                repair_count += 1
            # Eligibility per the experiment spec.
            resolved = bool(row.get("resolved"))
            web_used = bool(meta.get("web_assisted") or signals.get("web_used"))
            edited = bool(signals.get("edited"))
            pytest_executed = bool(signals.get("pytest_executed"))
            submitted = bool(signals.get("submitted"))
            # No-gold exposure is guaranteed by construction (air-gapped
            # sandbox, test_patch applied only in the verification
            # container); web_used is the trajectory-level check.
            if resolved and not web_used and edited and pytest_executed:
                solution_eligible.append(task)
                if submitted:
                    e2e_eligible.append(task)
        # Gemma comparison for solved tasks.
        if solved_attempt:
            gemma_solved_anywhere = any(
                rows_by_id(src).get(task, {}).get("resolved") for src in GEMMA_ALL
            )
            if not gemma_solved_anywhere:
                gemma_failed_glm_solved.append(task)

    # API + token totals from the proxy log.
    api_calls = 0
    in_tok = out_tok = reason_tok = 0
    status_counts = {}
    total_retries = 0
    if API_LOG.is_file():
        with open(API_LOG, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                api_calls += 1
                in_tok += int(row.get("prompt_tokens") or 0)
                out_tok += int(row.get("completion_tokens") or 0)
                reason_tok += int(row.get("reasoning_tokens") or 0)
                total_retries += int(row.get("retries") or 0)
                status_counts[row.get("status")] = (
                    status_counts.get(row.get("status"), 0) + 1)

    # Qwen comparison (archived clean run).
    qwen = {}
    if os.path.isfile(QWEN_REPORT):
        with open(QWEN_REPORT, encoding="utf-8") as fh:
            for entry in json.load(fh).get("per_task", []):
                qwen[entry["task"]] = entry

    both, glm_only, qwen_only = [], [], []
    for task in sorted(set(solved) & set(qwen)):
        if qwen[task].get("qwen_resolved"):
            both.append(task)
        else:
            glm_only.append(task)
    for task, q in qwen.items():
        if q.get("qwen_resolved") and task not in solved:
            qwen_only.append(task)

    report = {
        "model": "z-ai/glm-5.3 (NVIDIA NIM)",
        "tasks_attempted": len(tasks),
        "solve@1": solve_by_attempt[1],
        "solve@2": solve_by_attempt[1] + solve_by_attempt[2],
        "solve@3": solve_by_attempt[1] + solve_by_attempt[2] + solve_by_attempt[3],
        "solve_by_attempt": solve_by_attempt,
        "total_solved": len(solved),
        "solved_tasks": sorted(solved),
        "total_unresolved": len(unresolved),
        "unresolved_tasks": sorted(unresolved),
        "total_attempts": api_stats["attempts"],
        "api": {
            "total_api_calls": api_calls,
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
            "total_reasoning_tokens": reason_tok,
            "upstream_retries": total_retries,
            "status_counts": status_counts,
        },
        "runtime_seconds": {
            "all_attempts": {"avg": avg_med(all_durations)[0],
                             "median": avg_med(all_durations)[1]},
            "winning_attempts": {"avg": avg_med(win_durations)[0],
                                 "median": avg_med(win_durations)[1]},
        },
        "tool_calls": {
            "all_attempts": {"avg": avg_med(all_tools)[0],
                             "median": avg_med(all_tools)[1]},
            "winning_attempts": {"avg": avg_med(win_tools)[0],
                                 "median": avg_med(win_tools)[1]},
        },
        "pytest_failure_repair_success_attempts": repair_count,
        "solution_eligible_trajectories": len(solution_eligible),
        "solution_eligible_tasks": sorted(solution_eligible),
        "end_to_end_eligible_trajectories": len(e2e_eligible),
        "end_to_end_eligible_tasks": sorted(e2e_eligible),
        "gemma_failed_but_glm_solved": sorted(gemma_failed_glm_solved),
        "qwen_comparison": {
            "overlap_tasks": sorted(set(solved) & set(qwen)),
            "glm_solved_qwen_not": sorted(glm_only),
            "qwen_solved_glm_not": sorted(qwen_only),
            "both_solved": sorted(both),
        },
    }

    out_path = ROOT / "glm_report.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"=== GLM-5.3 NIM teacher report ({ROOT.name}) ===")
    print(f"tasks attempted:        {report['tasks_attempted']}")
    print(f"solve@1/@2/@3:          "
          f"{report['solve@1']} / {report['solve@2']} / {report['solve@3']}")
    print(f"solved / unresolved:    {report['total_solved']} / "
          f"{report['total_unresolved']}")
    print(f"total attempts:         {report['total_attempts']}")
    print(f"api calls:              {api_calls} "
          f"(in={in_tok:,} out={out_tok:,} reasoning={reason_tok:,} "
          f"retries={total_retries})")
    print(f"runtime avg/median s:   all={report['runtime_seconds']['all_attempts']} "
          f"winning={report['runtime_seconds']['winning_attempts']}")
    print(f"tool calls avg/median:  all={report['tool_calls']['all_attempts']} "
          f"winning={report['tool_calls']['winning_attempts']}")
    print(f"repair (fail->pass):    {repair_count} attempts")
    print(f"solution-eligible:      {len(solution_eligible)} "
          f"({', '.join(solution_eligible) or '-'})")
    print(f"end-to-end-eligible:    {len(e2e_eligible)} "
          f"({', '.join(e2e_eligible) or '-'})")
    print(f"gemma-failed-glm-solved:{len(gemma_failed_glm_solved)} "
          f"({', '.join(gemma_failed_glm_solved) or '-'})")
    qc = report["qwen_comparison"]
    print(f"vs Qwen: both={qc['both_solved']} glm-only={qc['glm_solved_qwen_not']} "
          f"qwen-only={qc['qwen_solved_glm_not']}")
    print(f"unresolved:             {', '.join(unresolved) or '-'}")
    print(f"report -> {out_path}")


if __name__ == "__main__":
    main()
