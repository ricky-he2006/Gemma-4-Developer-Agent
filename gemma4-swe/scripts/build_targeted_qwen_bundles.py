#!/usr/bin/env python3
"""Create immutable review bundles from strictly validated Qwen successes."""
from __future__ import annotations
import hashlib, json, os, shutil, stat, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "gemma4-swe/data/improvement_program_v1/qwen_acquisition_v1"
RUNS = sorted((ROOT / "results/improvement_program_v1").glob("qwen_local_targeted_20261112T*/validation.json"))
BASELINE = json.loads((ROOT / "results/improvement_program_v1/candidate_C_full_development_audit.json").read_text())
BASE_ROWS = {x["task_id"]: x for x in BASELINE["tasks"]}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_bundle(run: Path, validation: dict, row: dict) -> dict:
    task_id = row["task_id"]
    if not row.get("eligible_for_acquisition_review") or not row.get("resolved"):
        raise RuntimeError(f"refusing ineligible task: {task_id}")
    base = BASE_ROWS[task_id]
    if base.get("evaluator_resolved") is not False:
        raise RuntimeError(f"Candidate C did not fail {task_id}")
    if not row.get("snapshot_matches_candidate_C"):
        raise RuntimeError(f"snapshot mismatch for {task_id}")
    if validation.get("teacher_weight_identity_complete") is not True:
        raise RuntimeError("teacher weight identity is unresolved")
    if row.get("selection_gold_informed") is not False or row.get("gold_oracle_passed_to_agent") is not False:
        raise RuntimeError("gold/oracle contamination gate failed")
    if not row.get("schema_valid") or not row.get("causal_valid"):
        raise RuntimeError(f"schema/causal gate failed for {task_id}")
    if not row.get("evaluator_same_attempt_patch_bound"):
        raise RuntimeError(f"patch/evaluator binding failed for {task_id}")

    attempt = run / task_id / "attempt_1"
    result = json.loads((attempt / "eval_results/task_result.json").read_text())
    manifest = json.loads((run / "manifest.pre_run.json").read_text())
    evaluation_artifacts = attempt / "eval_results"
    trajectory = evaluation_artifacts / result["trajectory_path"]
    patch = evaluation_artifacts / result["patch_path"]
    snap = manifest["task_snapshots"][task_id]
    if digest(trajectory) != result["trajectory_sha256"] or digest(patch) != result["patch_sha256"]:
        raise RuntimeError(f"artifact hash mismatch for {task_id}")
    if snap["sha256"] != base["snapshot_sha256"]:
        raise RuntimeError(f"task base differs from baseline snapshot for {task_id}")

    tools = int(row["tool_calls"])
    grade = "A" if tools <= 12 and row.get("last_visible_pytest", {}).get("ok") else "B"
    # This is a second-layer description of historical status, not a claim
    # that the ambiguous old checkpoint was the current baseline.
    known_historical_v3_loss = task_id in BASELINE.get("historical_lost_task_ids", [])
    metadata = {
        "task_id": task_id,
        "split": "DEVELOPMENT",
        "baseline": "repro_baseline_v1 Candidate C",
        "candidate_C_baseline_pass": False,
        "candidate_C_baseline_attempt_id": base["attempt_id"],
        "candidate_C_checkpoint_sha256": BASELINE["checkpoint_sha256"],
        "exact_task_snapshot_path": snap["path"],
        "exact_task_snapshot_sha256": snap["sha256"],
        "attempt_id": result["attempt_id"],
        "experiment_id": manifest["experiment_id"],
        "teacher_model": manifest["teacher_deployment"]["model_id"],
        "teacher_model_revision": validation["teacher_weight_revision"],
        "teacher_deployment_sha256": manifest["teacher_deployment_sha256"],
        "teacher_prompt_sha256": manifest["prompt_sha256"],
        "teacher_agent_yaml_sha256": manifest["agent_yaml_sha256"],
        "teacher_sampling_config_sha256": manifest["sampling_config_sha256"],
        "teacher_evaluation_config_sha256": manifest["evaluation_config_sha256"],
        "run_manifest_path": str(run / "manifest.pre_run.json"),
        "run_manifest_sha256": digest(run / "manifest.pre_run.json"),
        "raw_trajectory_sha256": result["trajectory_sha256"],
        "final_patch_sha256": result["patch_sha256"],
        "private_evaluator": {"resolved": True, "exit_code": result["test_exit_code"],
                               "same_attempt_patch_binding": True},
        "tool_schema_valid": row["schema_valid"],
        "causal_valid": row["causal_valid"],
        "successful_edit_count": row["successful_edit_count"],
        "submit_patch_count": row["submit_patch_count"],
        "trajectory_tool_count": tools,
        "visible_pytest_evidence": row.get("last_visible_pytest"),
        "gold_oracle_passed_to_agent": False,
        "selection_gold_informed": False,
        "web_access_in_sandbox": False,
        "historical_v3_comparison": "historical matrix marked PASS; old checkpoint identity is unproven" if known_historical_v3_loss else "not a known historical-v3 loss",
        "capability_relation": "restores a task Candidate C fails; historical-v3 matrix also marked PASS" if known_historical_v3_loss else "acquisition relative to Candidate C",
        "provisional_distillability_grade": grade,
        "training_eligible": True,
        "training_eligibility_note": "provenance/tool/causal/evaluator gates pass; inclusion in train vs internal holdout remains undecided",
    }
    dest = OUT / task_id
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(trajectory, dest / "raw_trajectory.json")
    shutil.copyfile(patch, dest / "final_patch.diff")
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest_row = {"task_id": task_id, "metadata_sha256": digest(dest / "metadata.json"),
                    "trajectory_sha256": digest(dest / "raw_trajectory.json"),
                    "patch_sha256": digest(dest / "final_patch.diff")}
    (dest / "bundle.sha256").write_text(
        "\n".join(f"{v}  {k}" for k, v in [(manifest_row["metadata_sha256"], "metadata.json"),
                                              (manifest_row["trajectory_sha256"], "raw_trajectory.json"),
                                              (manifest_row["patch_sha256"], "final_patch.diff")]) + "\n"
    )
    # Mark raw bundle contents read-only after hashes are written.
    for p in dest.iterdir():
        p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return manifest_row | {"grade": grade, "tool_calls": tools,
                           "teacher_duration_seconds": result["duration_seconds"],
                           "historical_v3_matrix_pass": known_historical_v3_loss}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    built=[]
    for validation_path in RUNS:
        run = validation_path.parent
        validation = json.loads(validation_path.read_text())
        for row in validation["rows"]:
            if row.get("resolved"):
                built.append(make_bundle(run, validation, row))
    result = {
        "dataset": "qwen_acquisition_v1",
        "created_at": "2026-11-12",
        "baseline": "repro_baseline_v1 Candidate C",
        "baseline_checkpoint_sha256": BASELINE["checkpoint_sha256"],
        "teacher_model": "nvidia/Qwen3.8-27B-NVFP4",
        "teacher_model_revision": "482ca0f3832238542f8f5295dde86b5f22711d80",
        "successful_examples": len(built),
        "provisional_grade_counts": {g: sum(x["grade"] == g for x in built) for g in ["A", "B", "C", "D"]},
        "task_rows": built,
        "all_gold_oracle_free": True,
        "clean_six_heldout_touched": False,
        "training_started": False,
        "selection_gold_informed": False,
        "note": "Immutable raw trajectory bundles. Grade and training eligibility are provisional pending split/mixture review; no training has started.",
    }
    path = OUT / "dataset_manifest.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
