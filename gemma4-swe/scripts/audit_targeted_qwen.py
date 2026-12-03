#!/usr/bin/env python3
"""Fail-closed audit of provenance-pinned targeted Qwen runs."""
from __future__ import annotations
import hashlib, json, re, subprocess, sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemma4-swe/scripts"))
sys.path.insert(0, str(ROOT / "gemma4-swe/scripts/teacher_acquisition"))
from traces_to_v10 import atif_to_messages, pytest_outcome
from schema import validate_messages
from validate_causal import causal_check


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(run: Path) -> dict:
    manifest_path = run / "manifest.pre_run.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_sha = sha(manifest_path)
    baseline = json.loads((ROOT / "results/improvement_program_v1/candidate_C_full_development_audit.json").read_text())
    baseline_rows = {x["task_id"]: x for x in baseline["tasks"]}
    # Resolve the model actually loaded by the unchanged vLLM container. The
    # startup log binds the model path to the immutable HF snapshot revision.
    weight_resolution = {"resolved": False, "reason": "startup log evidence unavailable"}
    try:
        import docker
        c = docker.from_env().containers.get("vllm-spark")
        attrs = c.attrs
        logs = c.logs(stdout=True, stderr=True).decode("utf-8", "replace")
        model_lines = [line for line in logs.splitlines()
                       if "HF_HUB_OFFLINE is True" in line and "Qwen3.8-27B-NVFP4" in line]
        match = re.search(r"snapshots/([0-9a-f]{40})", "\n".join(model_lines))
        same_container = c.id == manifest.get("teacher_deployment", {}).get("container_id")
        exp_started = datetime.fromisoformat(manifest["created_at_utc"])
        service_started = datetime.fromisoformat(attrs["State"]["StartedAt"].replace("Z", "+00:00"))
        revision = match.group(1) if match else None
        ref = c.exec_run(["cat", "/root/.cache/huggingface/hub/models--nvidia--Qwen3.8-27B-NVFP4/refs/main"])
        cached_revision = ref.output.decode("utf-8", "replace").strip()
        resolved = bool(same_container and revision and revision == cached_revision and service_started < exp_started)
        weight_resolution = {
            "resolved": resolved,
            "container_id_matches_pre_run_manifest": same_container,
            "container_started_before_experiment": service_started < exp_started,
            "loaded_snapshot_revision_from_startup_log": revision,
            "local_cache_main_revision": cached_revision,
            "loaded_revision_matches_cache": bool(revision and revision == cached_revision),
            "startup_log_evidence_sha256": hashlib.sha256("\n".join(model_lines).encode()).hexdigest(),
            "provenance": "same running container's vLLM startup log plus its local HF cache ref",
        }
    except Exception as exc:
        weight_resolution = {"resolved": False, "reason": f"resolution error: {type(exc).__name__}: {exc}"}
    rows = []
    for attempt_file in sorted(run.glob("*/attempt_1/attempt.pre_run.json")):
        attempt_dir = attempt_file.parent
        start = json.loads(attempt_file.read_text())
        task_id = start["task_id"]
        result_file = attempt_dir / "eval_results/task_result.json"
        trace_file = attempt_dir / "eval_results/traces" / f"trace_{task_id}.json"
        patch_file = attempt_dir / "eval_results/patches" / f"{task_id}.patch"
        agent_log = attempt_dir / "eval_results/logs" / f"{task_id}.log"
        errs = []
        result = json.loads(result_file.read_text()) if result_file.is_file() else None
        if start.get("manifest_sha256") != manifest_sha:
            errs.append("attempt_manifest_hash_mismatch")
        snap = manifest.get("task_snapshots", {}).get(task_id, {})
        if not snap or sha(Path(snap["path"])) != snap.get("sha256"):
            errs.append("snapshot_hash_mismatch")
        baseline_row = baseline_rows.get(task_id, {})
        baseline_c_fail = baseline_row.get("evaluator_resolved") is False
        snapshot_matches_baseline = snap.get("sha256") == baseline_row.get("snapshot_sha256")
        if baseline.get("checkpoint_sha256") != manifest.get("baseline_checkpoint_sha256"):
            errs.append("baseline_checkpoint_mismatch")
        if not baseline_c_fail:
            errs.append("candidate_C_did_not_fail_task")
        if not snapshot_matches_baseline:
            errs.append("snapshot_differs_from_candidate_C_baseline")
        if not result:
            rows.append({"task_id": task_id, "attempt_id": start.get("attempt_id"),
                         "status": "no_task_result", "errors": errs + ["missing_task_result"]})
            continue
        if result.get("task_id") != task_id or result.get("attempt_id") != start.get("attempt_id"):
            errs.append("task_or_attempt_id_mismatch")
        if result.get("snapshot_sha256") != snap.get("sha256"):
            errs.append("result_snapshot_binding_mismatch")
        if result.get("checkpoint_or_deployment_sha256") != manifest.get("teacher_deployment_sha256"):
            errs.append("teacher_deployment_binding_mismatch")
        if result.get("patch_evaluator_same_call") is not True:
            errs.append("evaluator_not_bound_to_same_call")
        if result.get("gold_oracle_passed_to_agent") is not False:
            errs.append("gold_oracle_exposure_unknown")
        if not patch_file.is_file() or sha(patch_file) != result.get("patch_sha256"):
            errs.append("captured_patch_hash_mismatch")
        if not trace_file.is_file() or sha(trace_file) != result.get("trajectory_sha256"):
            errs.append("captured_trajectory_hash_mismatch")
        calls=[]; schema={"ok": False, "errors": ["trace_missing"]}; causal={"ok": False, "errors": ["trace_missing"]}
        last_pytest = None
        if trace_file.is_file():
            trace = json.loads(trace_file.read_text())
            messages, calls = atif_to_messages(trace)
            schema = validate_messages(messages, max_tools=80)
            causal = causal_check(messages)
            for c in calls:
                if c["name"] == "run_command" and "pytest" in str(c["arguments"].get("command") or ""):
                    outcome = pytest_outcome(c["observation"])
                    if outcome is not None:
                        last_pytest = outcome
        # The harness trace groups simultaneous tool calls in a single ATIF
        # step and stores only one observation for that step. Use the
        # evaluator's ordered agent log as the second source for pytest
        # progress markers when a pytest call shares a step with another tool.
        pytest_commands = [c for c in calls if c["name"] == "run_command" and "pytest" in str(c["arguments"].get("command") or "")]
        pytest_log_evidence = None
        if pytest_commands and agent_log.is_file():
            log_text = agent_log.read_text(errors="replace")
            markers = re.findall(r"→\s*([.s]+)\s*\[100%\]", log_text)
            if markers:
                marker = markers[-1]
                pytest_log_evidence = {"ok": "F" not in marker and "E" not in marker,
                                       "progress_marker": marker, "passed_count": None,
                                       "source": "ordered evaluator agent log; pytest summary count not retained"}
                if pytest_log_evidence["ok"]:
                    last_pytest = pytest_log_evidence
        if not schema.get("ok"):
            errs.append("invalid_tool_schema")
        if not causal.get("ok"):
            errs.append("causal_validation_failed")
        if not any(c["name"] == "edit_file" and '"status": "ok"' in str(c.get("observation") or "") for c in calls):
            errs.append("no_successful_edit")
        if not any(c["name"] == "submit_patch" for c in calls):
            errs.append("submit_patch_missing")
        if not last_pytest or not last_pytest.get("ok"):
            errs.append("no_passing_visible_pytest")
        if not result.get("resolved") or result.get("test_exit_code") != 0:
            errs.append("private_evaluator_not_pass")
        patch_bytes = patch_file.stat().st_size if patch_file.is_file() else 0
        if patch_bytes == 0 or patch_bytes != result.get("patch_bytes"):
            errs.append("patch_missing_or_size_mismatch")
        submit_count = sum(1 for c in calls if c["name"] == "submit_patch")
        count_matches = int(schema.get("n_tools", -2)) == int(result.get("tool_calls", -1)) + submit_count
        warnings = []
        if not count_matches:
            warnings.append("harness_tool_count_differs_from_trajectory_after_submit_reconciliation")
        rows.append({
            "task_id": task_id,
            "attempt_id": start.get("attempt_id"),
            "resolved": bool(result.get("resolved")),
            "candidate_C_baseline_fail": baseline_c_fail,
            "snapshot_matches_candidate_C": snapshot_matches_baseline,
            "candidate_C_baseline_attempt_id": baseline_row.get("attempt_id"),
            "tool_calls": schema.get("n_tools"),
            "harness_reported_tool_calls_excluding_submit": result.get("tool_calls"),
            "submit_patch_count": submit_count,
            "tool_call_count_reconciled": count_matches,
            "schema_valid": bool(schema.get("ok")),
            "schema_errors": schema.get("errors", []),
            "causal_valid": bool(causal.get("ok")),
            "causal_errors": causal.get("errors", []),
            "successful_edit_count": sum(1 for c in calls if c["name"] == "edit_file" and '"status": "ok"' in str(c.get("observation") or "")),
            "last_visible_pytest": last_pytest,
            "pytest_log_evidence": pytest_log_evidence,
            "patch_sha256": result.get("patch_sha256"),
            "patch_bytes": patch_bytes,
            "trajectory_sha256": result.get("trajectory_sha256"),
            "evaluator_same_attempt_patch_bound": not any(x in errs for x in ("task_or_attempt_id_mismatch", "result_snapshot_binding_mismatch", "captured_patch_hash_mismatch", "evaluator_not_bound_to_same_call")),
            "selection_gold_informed": manifest.get("selection_gold_informed"),
            "gold_oracle_passed_to_agent": result.get("gold_oracle_passed_to_agent"),
            "eligible_for_acquisition_review": not errs,
            "errors": errs,
            "warnings": warnings,
        })
    return {
        "experiment_id": manifest["experiment_id"],
        "manifest_sha256": manifest_sha,
        "teacher_weight_revision": weight_resolution.get("loaded_snapshot_revision_from_startup_log"),
        "teacher_weight_identity_complete": weight_resolution.get("resolved", False),
        "teacher_weight_resolution": weight_resolution,
        "attempt_count": len(rows),
        "verified_pass_count": sum(r.get("resolved", False) and not r.get("errors") for r in rows),
        "rows": rows,
        "note": "This audit validates attempt/patch/evaluator/tool/causal linkage. Teacher weight revision is reported separately; unknown revision blocks exact checkpoint identity claims.",
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: audit_targeted_qwen.py RUN_DIR")
    run_dir = Path(sys.argv[1]).resolve()
    report = audit(run_dir)
    out = run_dir / "validation.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
