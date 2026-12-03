#!/usr/bin/env python3
"""Build the 91-task Candidate C baseline scorecard from audited outputs."""
from __future__ import annotations
import json, subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "gemma4-swe/data/improvement_program_v1/repro_baseline_v1_scorecard.json"
BASE = json.loads((ROOT / "results/improvement_program_v1/candidate_C_full_development_audit.json").read_text())
TOOL = json.loads((ROOT / "gemma4-swe/data/improvement_program_v1/candidate_c_tool_policy_failure_audit.json").read_text())
RECLASS = json.loads((ROOT / "gemma4-swe/data/improvement_program_v1/acquisition_reclassification_repro_baseline_v1.json").read_text())
QWEN = json.loads((ROOT / "gemma4-swe/data/improvement_program_v1/qwen_acquisition_v1/dataset_manifest.json").read_text())
PROVISIONAL = ROOT / "gemma4-swe/data/improvement_program_v1/acquisition_distillability_provisional.jsonl"


def main():
    grade = {}
    for line in PROVISIONAL.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            grade[row.get("task_id") or row.get("task")] = row.get("grade")
    acq = {x["task_id"]: x for x in RECLASS["true_acquisition_tasks"]}
    qwen = {x["task_id"]: x for x in QWEN["task_rows"]}
    tool = {x["task_id"]: x for x in TOOL["task_rows"]}
    rows = []
    for base in BASE["tasks"]:
        task_id = base["task_id"]
        tr = tool[task_id]
        teacher = []
        if task_id in acq:
            teacher.append({"source": acq[task_id]["teacher_source"],
                            "teacher_role": acq[task_id]["teacher_role"],
                            "grade": acq[task_id]["provisional_grade"],
                            "verified_for_C_fail_to_teacher_pass": True})
        if task_id in qwen:
            teacher.append({"source": "nvidia/Qwen3.8-27B-NVFP4", "grade": qwen[task_id]["grade"],
                            "verified_for_C_fail_to_teacher_pass": True,
                            "historical_v3_matrix_pass": qwen[task_id]["historical_v3_matrix_pass"]})
        rows.append({
            "task_id": task_id,
            "split": base["split"],
            "baseline_checkpoint_sha256": BASE["checkpoint_sha256"],
            "baseline_attempt_id": base["attempt_id"],
            "baseline_snapshot_sha256": base["snapshot_sha256"],
            "outcome": "PASS" if base["evaluator_resolved"] else "FAIL",
            "timeout": base["timeout_failure"],
            "patch_produced": base["final_patch_bytes"] > 0,
            "final_patch_bytes": base["final_patch_bytes"],
            "real_final_edit": base["final_patch_bytes"] > 0,
            "submit_patch_count": base["submit_patch_count"],
            "malformed_edit_calls": tr["malformed_edit_call_count"],
            "malformed_edit_types": tr["malformed_edit_errors"],
            "schema_valid": base["schema_valid"],
            "causal_valid_heuristic": base["causal_valid_heuristic"],
            "tool_calls_excluding_submit_as_reported": base["tool_calls"],
            "primary_failure": base["primary_failure"],
            "secondary_failure_signals": list(dict.fromkeys(
                (["schema_invalid"] if not base["schema_valid"] else []) +
                (["causal_heuristic_invalid"] if not base["causal_valid_heuristic"] else []) +
                (["patch_without_submit"] if base["final_patch_bytes"] > 0 and base["submit_patch_count"] == 0 else [])
            )),
            "existing_clean_teacher_solution": bool(teacher),
            "teacher_solutions": teacher,
            "existing_acquisition_grade": grade.get(task_id),
        })
    outcomes = Counter(r["outcome"] for r in rows)
    summary = {
        "baseline_name": "repro_baseline_v1",
        "candidate": "Candidate C",
        "base_model": BASE["base_model"],
        "checkpoint_sha256": BASE["checkpoint_sha256"],
        "development_task_count": len(rows),
        "development_pass_count": outcomes["PASS"],
        "development_fail_count": outcomes["FAIL"],
        "development_pass_rate": outcomes["PASS"] / len(rows),
        "timeouts": sum(r["timeout"] for r in rows),
        "patches_produced": sum(r["patch_produced"] for r in rows),
        "malformed_edit_tasks": sum(r["malformed_edit_calls"] > 0 for r in rows),
        "malformed_edit_events": sum(r["malformed_edit_calls"] for r in rows),
        "submits": sum(r["submit_patch_count"] > 0 for r in rows),
        "tasks_with_existing_C_fail_teacher_pass": sum(r["existing_clean_teacher_solution"] for r in rows),
        "clean_six_heldout_touched": False,
        "training_started": False,
        "limitations": [
            "Final patch nonempty is used as the reliable proxy for a real final edit; it does not count edits that were later reverted.",
            "The historical v3 pass identity remains unproven; the scorecard labels that historical comparison only as matrix evidence.",
            "Qwen tool counts are reconciled from trajectory and harness counts; baseline counts remain as recorded by the audited baseline harness.",
        ],
        "rows": rows,
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="rows"}, indent=2))


if __name__ == "__main__":
    main()
