#!/usr/bin/env python3
"""Curate verified Qwen teacher trajectories and write the pilot report.

Reads results/qwen_teacher/pilot_summary.json produced by
qwen_teacher_pilot.py. For every task Qwen solved, the private
evaluator has already verified the task (hidden test_patch + JUnit
validation). This script additionally applies the same 4-rule gate as
the V10 curation (traces_to_v10.consider):

  - an edit_file was actually applied
  - real pytest was run and the last parseable result passed
  - submit_patch was called

plus the private-eval resolved flag. Raw attempt artifacts are kept in
place under results/qwen_teacher/<task_id>/attempt_<n>/; only the
selected verified trajectory is written to gemma4-swe/data/qwen_teacher/.

Selection when several attempts of one task are verified: prefer no
driver error, then fewer tool calls, then shorter runtime. "Clean and
evidence-grounded" beats "fewest tokens" by construction: the gate
requires real evidence, and among verified trajectories we prefer the
one with the least wasted work.

Terminology: a task the Gemma agent fails but Qwen solves is a
teacher_win. This is NOT a V10.1 acquisition, and nothing here trains.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import traces_to_v10 as t10  # noqa: E402

PIPE = os.path.dirname(HERE)
PROJ = os.path.dirname(PIPE)
ROOT = os.path.join(PROJ, "results", "qwen_teacher")
SUMMARY = os.path.join(ROOT, "pilot_summary.json")
DATA = os.path.join(PIPE, "data", "qwen_teacher")
REPORTS = os.path.join(PIPE, "reports")


def load_pilot():
    if not os.path.isfile(SUMMARY):
        raise SystemExit(f"missing {SUMMARY}; run qwen_teacher_pilot.py first")
    with open(SUMMARY, encoding="utf-8") as fh:
        return json.load(fh)


def attempt_trace_dir(task, attempt):
    return os.path.join(ROOT, task, f"attempt_{attempt}")


def repair_stats(pytest_outcomes):
    n_fail = sum(1 for o in pytest_outcomes if not o["ok"])
    n_pass = sum(1 for o in pytest_outcomes if o["ok"])
    last_ok = bool(pytest_outcomes) and pytest_outcomes[-1]["ok"]
    return {
        "pytest_fail_runs": n_fail,
        "pytest_pass_runs": n_pass,
        "final_pytest_ok": last_ok,
        "failure_repair_success": n_fail >= 1 and last_ok,
    }


def curate_task(task, record, pilot_model):
    """Apply the gate to each verified attempt; return (record|None, verdict)."""
    verified = [
        (a["attempt"], a["row"])
        for a in record.get("attempts", [])
        if a["row"].get("resolved")
    ]
    if not verified:
        return None, {"task": task, "verified_attempts": 0, "kept": False,
                      "reasons": ["unresolved by the private evaluator"]}
    candidates = []
    for attempt, row in verified:
        trace_path = os.path.join(attempt_trace_dir(task, attempt),
                                  "traces", f"trace_{task}.json")
        if not os.path.isfile(trace_path):
            candidates.append(None)
            continue
        verdict = t10.consider(trace_path, row)
        candidates.append((attempt, row, verdict, trace_path))
    ranked = [c for c in candidates
              if c is not None and c[2]["ok"]]
    if not ranked:
        reasons = sorted({r for c in candidates if c is not None
                          for r in c[2]["reasons"]}) or ["missing trace"]
        return None, {"task": task, "verified_attempts": len(verified),
                      "kept": False, "reasons": reasons}
    ranked.sort(key=lambda c: (
        bool(c[1].get("error")), c[2]["tool_calls"],
        c[1].get("duration_seconds") or 0,
    ))
    attempt, row, verdict, trace_path = ranked[0]
    outcomes = verdict["pytest"]
    record_out = {
        "task_id": task,
        "split": "train",
        "origin_split": "dev",
        "source": "qwen_teacher_pilot",
        "role": "teacher",
        "model": pilot_model,
        "teacher": "Qwen3.8-27B-NVFP4 (local vLLM, blind sandbox)",
        "gemma_v101_base_dev": record.get("gemma_v101_base_dev"),
        "solved_attempt": record.get("solved_attempt"),
        "selected_attempt": attempt,
        "results_dir": os.path.relpath(attempt_trace_dir(task, attempt), PROJ),
        "messages": verdict["messages"],
        "metrics": {
            "real_pytest": True,
            "pytest_passed": True,
            "pytest": outcomes,
            "repair": repair_stats(outcomes),
            "edits_applied": verdict["edits_applied"],
            "tool_calls": verdict["tool_calls"],
            "decision_chars": verdict["decision_chars"],
            "runtime_seconds": row.get("duration_seconds"),
            "gemma_tool_calls": (record.get("gemma_v101_base_dev") or {}).get("tool_calls"),
            "gemma_duration_seconds": (record.get("gemma_v101_base_dev") or {}).get("duration_seconds"),
            "verified_attempts": len(verified),
            "simulated_outputs": [],
        },
    }
    kept = {"task": task, "verified_attempts": len(verified), "kept": True,
            "selected_attempt": attempt, "reasons": []}
    return record_out, kept


def gemma_cell(row):
    if not row:
        return "no run"
    if row.get("resolved"):
        return "solved"
    err = (row.get("error") or "").strip()
    if "timeout" in err.lower():
        return f"timeout ({row.get('tool_calls')} calls)"
    return f"fail exit {row.get('exit_code')} ({row.get('tool_calls')} calls)"


def write_report(pilot, curation, out_path):
    s = pilot["stats"]
    lines = []
    ap = lines.append
    ap("# Qwen3.8-27B blind teacher-trajectory pilot — report")
    ap("")
    ap(f"- Date: {pilot['finished']} (wall {s['wall_minutes']} min)")
    ap(f"- Teacher: {pilot['teacher']}")
    ap(f"- Submission under test: `submissions/qwen_teacher` (model `{pilot['model']}`, "
       f"thinking on, 9 min / 80 tool-call budget)")
    ap(f"- Baseline Gemma rows: `results/v101_base_dev` (Submission 2, base Gemma)")
    ap(f"- Sandbox: structurally blind (no volume mounts, network off; "
       f"test_patch applied only by the private verification container after the "
       f"session ends).")
    ap("")
    ap("A task the Gemma agent fails but Qwen solves is a **teacher_win**. "
       "Nothing here is a V10.1 acquisition, and no training was run.")
    ap("")
    ap("## Per-task table")
    ap("")
    ap("| Task | Gemma (v101_base_dev) | Qwen Attempts | Qwen Solved | Tool Calls | Runtime (s) |")
    ap("|---|---|---|---|---|---|")
    for rec in pilot["tasks"]:
        task = rec["task"]
        gemma = gemma_cell(rec.get("gemma_v101_base_dev"))
        n_attempts = len(rec.get("attempts", []))
        solved = rec.get("solved_attempt")
        if solved:
            row = rec["attempts"][solved - 1]["row"]
            solved_cell = f"yes (a{solved})"
            tools = row.get("tool_calls")
            dur = row.get("duration_seconds")
        else:
            solved_cell = "no"
            totals = rec.get("attempts", [])
            tools = sum(a["row"].get("tool_calls") or 0 for a in totals) if totals else "-"
            dur = "-"
        ap(f"| {task} | {gemma} | {n_attempts} | {solved_cell} | {tools} | {dur} |")
    ap("")
    ap("## Aggregate")
    ap("")
    ap(f"- Tasks attempted: **{s['tasks_attempted']}**")
    ap(f"- Qwen solved (private eval): **{s['qwen_solved']}** "
       f"(solve rate {s['solve_rate']})")
    ap(f"- Solved on attempt 1 / 2 / 3: "
       f"**{s['solved_by_attempt'].get('1', 0)} / "
       f"{s['solved_by_attempt'].get('2', 0)} / "
       f"{s['solved_by_attempt'].get('3', 0)}**")
    ap(f"- Avg tool calls, successful trajectories: "
       f"**{s['avg_tool_calls_success']}**")
    ap(f"- Avg runtime, successful trajectories: "
       f"**{s['avg_runtime_seconds_success']}** s")
    repair_total = sum(1 for c in curation
                       if c["kept"] and
                       c["metrics"]["repair"]["failure_repair_success"])
    ap(f"- Pytest failure -> repair -> success (kept trajectories): "
       f"**{repair_total}**")
    ap(f"- Overlap with Gemma successes (any Gemma dev run): "
       f"**{len(s['overlap_with_gemma_success'])}** "
       f"({', '.join(s['overlap_with_gemma_success']) or 'none'})")
    ap(f"- Genuinely new teacher wins: **{len(s['teacher_wins'])}** "
       f"({', '.join(s['teacher_wins']) or 'none'})")
    ap("")
    ap("## Curation gate (4-rule, same as V10)")
    ap("")
    ap("Gate: applied edit + real pytest with last result passing + "
       "submit_patch + private eval resolved. Raw attempts remain in "
       "`results/qwen_teacher/<task_id>/attempt_<n>/`; selected verified "
       "trajectories are in `gemma4-swe/data/qwen_teacher/`.")
    ap("")
    for c in curation:
        if c.get("kept"):
            ap(f"- **{c['task']}** kept (selected attempt {c['selected_attempt']} "
               f"of {c['verified_attempts']} verified; "
               f"{c['metrics']['tool_calls']} tool calls, "
               f"{c['metrics']['repair']['pytest_fail_runs']} failing pytest runs "
               f"before the passing one)")
        else:
            ap(f"- {c['task']}: rejected — {', '.join(c['reasons'])}")
    ap("")
    ap("## Constraints honored")
    ap("")
    ap("- Validation tasks untouched (no rich_2943 / rich_3468 / rich_4077 / "
       "rich_3278 in the pool).")
    ap("- Submission 2, V10 and V10.1 results and existing adapters unmodified.")
    ap("- Gold patch / test_patch never available to the teacher process; "
       "structural isolation, not a prompt rule.")
    ap("- No training run; scaling to the rest of the unresolved dev set is "
       "a separate decision.")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    pilot = load_pilot()
    curation = []
    kept_records = []
    for rec in pilot["tasks"]:
        record, verdict = curate_task(rec["task"], rec, pilot["model"])
        if record is not None:
            kept_records.append(record)
            curation.append({**verdict, "metrics": record["metrics"]})
        else:
            curation.append(verdict)
    kept_records.sort(key=lambda r: r["task_id"])
    os.makedirs(DATA, exist_ok=True)
    for rec in kept_records:
        with open(os.path.join(DATA, f"{rec['task_id']}.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(rec, fh)
    manifest = {
        "role": "teacher",
        "model": pilot["model"],
        "teacher": pilot["teacher"],
        "rule": (
            "private eval resolved + applied edit + last real pytest passed "
            "+ submit_patch (same 4-rule gate as V10 curation)"
        ),
        "selection": (
            "best verified attempt per task: no driver error, then fewer "
            "tool calls, then shorter runtime"
        ),
        "raw_attempts": ("results/qwen_teacher/<task_id>/attempt_<n>/ "
                         "(preserved, not deleted)"),
        "held_out": "validation tasks and the four Rich holdout tasks are "
                    "never mined; gold is never shown to the teacher",
        "kept": sorted(r["task_id"] for r in kept_records),
        "rejected": [c["task"] for c in curation if not c["kept"]],
    }
    with open(os.path.join(DATA, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    os.makedirs(REPORTS, exist_ok=True)
    report = os.path.join(REPORTS, "qwen_teacher_pilot_report.md")
    write_report(pilot, curation, report)
    print(f"kept {len(kept_records)} trajectories -> {DATA}")
    print(f"manifest -> {os.path.join(DATA, 'manifest.json')}")
    print(f"report   -> {report}")


if __name__ == "__main__":
    main()
