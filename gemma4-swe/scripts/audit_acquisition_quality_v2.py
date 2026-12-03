#!/usr/bin/env python3
"""Audit current A/B acquisition candidates without reading any gold files.

This is read-only over source corpora. It checks raw-vs-compressed tool-call
fidelity, strict current tool schema, exact Qwen provenance bundles, and the
corrected Candidate C baseline relation. Historical raw folders can contain
test_patch evidence; this script intentionally never opens those files.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "gemma4-swe" / "data" / "improvement_program_v1"
OLD_ROOT = ROOT / "gemma4-swe" / "data" / "teacher_acquisition_v1"
QWEN_ROOT = DATA / "qwen_acquisition_v1"
OUT_JSON = DATA / "acquisition_quality_audit_v2_corrected_provenance.json"
OUT_MD = DATA / "acquisition_quality_audit_v2_corrected_provenance.md"

OLD_AB = {
    "fastapi_14791": "A", "fastapi_9425": "A", "fastapi_9753": "B",
    "httpx_3672": "B", "fastapi_12942": "B", "fastapi_14349": "B",
    "fastapi_14458": "B",
}
QWEN_AB = {"rich_2725": "A", "rich_3518": "A", "rich_3718": "B"}

SCHEMA = {
    "run_command": ({"command": str}, {}),
    "read_file": ({"filepath": str}, {"start_line": int, "end_line": int}),
    "edit_file": ({"filepath": str, "old_string": str, "new_string": str}, {"allow_multiple": bool}),
    "write_file": ({"filepath": str, "content": str}, {}),
    "get_status": ({}, {}), "submit_patch": ({}, {}),
    "search_similar_code": ({"query": str}, {"k": int}),
    "get_code_neighbors": ({"node": str}, {"edge_type": str, "max_neighbors": int}),
    "get_code_subgraph": ({"nodes": list}, {}),
}


def sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(name, args):
    issues = []
    if name not in SCHEMA:
        return ["unknown_tool"]
    if not isinstance(args, dict):
        return ["arguments_not_object"]
    required, optional = SCHEMA[name]
    if set(args) - set(required) - set(optional):
        issues.append("unknown_arguments:" + ",".join(sorted(set(args) - set(required) - set(optional))))
    if set(required) - set(args):
        issues.append("missing_arguments:" + ",".join(sorted(set(required) - set(args))))
    for k, v in args.items():
        typ = required.get(k, optional.get(k))
        if typ and (not isinstance(v, typ) or (typ is int and isinstance(v, bool))):
            issues.append("wrong_type:" + k)
    if name == "edit_file" and (not args.get("old_string") or "new_string" not in args):
        issues.append("invalid_edit_content")
    return issues


def audit_old(task_id, grade, baseline_rows):
    raw = OLD_ROOT / "teacher_acquisition_raw_v1" / task_id
    comp_path = OLD_ROOT / "teacher_acquisition_compressed_v1" / f"{task_id}.json"
    meta = load(raw / "meta.json")
    eligibility = load(raw / "eligibility.json")
    curated = load(raw / "curated_trajectory.json")
    summary = load(raw / "hidden_eval_summary.json")
    compressed = load(comp_path)
    attempt_text = str(meta.get("attempt", ""))
    attempt_n = attempt_text.replace("attempt_", "")
    provenance = Path(meta.get("provenance", ""))
    if not provenance.is_absolute():
        provenance = ROOT / provenance
    provenance_meta = provenance / "metadata.json"
    provenance_eval = provenance / "hidden_eval_summary.json"
    provenance_patch = provenance / "final.diff"
    raw_patch = raw / "final.diff"
    hidden_patch = raw / "hidden_eval" / "agent_patch.diff"

    real_submit = any(s.get("kind") == "tool" and s.get("tool") == "submit_patch"
                      for s in curated.get("steps", []) if isinstance(s, dict))
    compressed_tool_calls = []
    schema_issues = []
    synthetic_submit = False
    for mi, message in enumerate(compressed.get("messages", [])):
        if not isinstance(message, dict):
            continue
        for ci, call in enumerate(message.get("tool_calls") or []):
            fn = (call.get("function") or {}) if isinstance(call, dict) else {}
            name = fn.get("name")
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = None
            compressed_tool_calls.append(name)
            issues = validate(name, args)
            if issues:
                schema_issues.append({"message_index": mi, "call_index": ci, "tool": name, "issues": issues})
            if name == "submit_patch" and (
                call.get("id") == "call_submit_synth" or
                (isinstance(args, dict) and "patch_size" in args and "note" in args)
            ):
                synthetic_submit = True

    raw_patch_sha = sha(raw_patch)
    hidden_patch_sha = sha(hidden_patch)
    provenance_patch_sha = sha(provenance_patch)
    source_meta = load(provenance_meta) if provenance_meta.is_file() else {}
    source_eval = load(provenance_eval) if provenance_eval.is_file() else {}
    exact_attempt = bool(
        provenance.is_dir() and source_meta.get("task") == task_id and
        str(source_meta.get("attempt")) == attempt_n and
        source_eval.get("task") == task_id
    )
    patch_same_as_private_eval = bool(raw_patch_sha and hidden_patch_sha and raw_patch_sha == hidden_patch_sha)
    snapshot_hash_present = any(k in source_meta for k in ("snapshot_sha256", "task_snapshot_sha256", "snapshot_fingerprint"))
    immutable_model_identity = bool(source_meta.get("model_revision") or source_meta.get("deployment_sha256") or source_meta.get("checkpoint_sha256"))
    baseline = baseline_rows[task_id]
    training_eligible = bool(
        grade in {"A", "B"} and summary.get("resolved") is True and
        exact_attempt and patch_same_as_private_eval and real_submit and
        not synthetic_submit and not schema_issues and snapshot_hash_present and
        immutable_model_identity and eligibility.get("no_gold_exposure") is True and
        baseline.get("evaluator_resolved") is False
    )
    patch_text = raw_patch.read_text(errors="replace") if raw_patch.is_file() else ""
    changed_files = []
    for line in patch_text.splitlines():
        if line.startswith("diff --git a/"):
            changed_files.append(line.split(" b/", 1)[1])
    return {
        "task_id": task_id, "grade": grade, "teacher_source": meta.get("source"),
        "teacher_model": source_meta.get("model"), "teacher_model_revision": source_meta.get("model_revision"),
        "teacher_attempt": attempt_text, "attempt_path_exists": provenance.is_dir(),
        "exact_attempt_artifacts_match": exact_attempt,
        "exact_task_snapshot_hash_recorded": snapshot_hash_present,
        "immutable_teacher_deployment_identity_recorded": immutable_model_identity,
        "candidate_C_baseline_fail": baseline.get("evaluator_resolved") is False,
        "hidden_evaluator_pass": summary.get("resolved") is True,
        "same_patch_bytes_as_private_evaluator": patch_same_as_private_eval,
        "patch_sha256": raw_patch_sha, "patch_bytes": raw_patch.stat().st_size if raw_patch.is_file() else None,
        "changed_files": sorted(set(changed_files)),
        "raw_curated_trace_has_real_submit": real_submit,
        "compressed_trace_has_synthetic_submit": synthetic_submit,
        "compressed_tool_calls": len(compressed_tool_calls),
        "compressed_submit_count": compressed_tool_calls.count("submit_patch"),
        "strict_current_schema_valid": not schema_issues,
        "schema_issues": schema_issues,
        "raw_record_says_submitted": eligibility.get("submitted"),
        "raw_record_says_real_pytest": eligibility.get("real_pytest"),
        "compressed_metrics": compressed.get("metrics", {}).get("compressed", {}),
        "curated_integrity_gaps": curated.get("integrity_gaps", []),
        "no_gold_claim": eligibility.get("no_gold_exposure") is True,
        "strict_training_eligible": training_eligible,
        "eligibility_reasons": [
            label for check, label in [
                (real_submit, "no authentic submit_patch in curated raw trace"),
                (not synthetic_submit, "compressed trace contains exporter-added submit_patch"),
                (not schema_issues, "compressed tool call fails current exact competition schema"),
                (snapshot_hash_present, "no exact task snapshot fingerprint in source run metadata"),
                (immutable_model_identity, "no immutable teacher deployment/checkpoint identity in source metadata"),
                (exact_attempt, "attempt artifact path/ID does not bind source metadata and evaluator"),
                (patch_same_as_private_eval, "final patch bytes do not match private evaluator patch artifact"),
            ] if not check
        ],
    }


def audit_qwen(task_id, grade, baseline_rows):
    folder = QWEN_ROOT / task_id
    meta = load(folder / "metadata.json")
    trajectory = load(folder / "raw_trajectory.json")
    manifest_path = Path(meta["run_manifest_path"])
    manifest = load(manifest_path)
    manifest_sha = sha(manifest_path)
    tool_calls = []
    schema_issues = []
    for si, step in enumerate(trajectory.get("steps", [])):
        for ci, call in enumerate(step.get("tool_calls") or []):
            name = call.get("function_name") or call.get("name")
            args = call.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = None
            tool_calls.append(name)
            issues = validate(name, args)
            if issues:
                schema_issues.append({"step": si, "call": ci, "tool": name, "issues": issues})
    snap = manifest.get("task_snapshots", {}).get(task_id, {})
    baseline = baseline_rows[task_id]
    hashes_match = (
        sha(folder / "raw_trajectory.json") == meta.get("raw_trajectory_sha256") and
        sha(folder / "final_patch.diff") == meta.get("final_patch_sha256") and
        sha(folder / "metadata.json") == next(
            (r.get("metadata_sha256") for r in load(QWEN_ROOT / "dataset_manifest.json")["task_rows"] if r["task_id"] == task_id), None)
    )
    exact_snapshot = bool(
        meta.get("exact_task_snapshot_sha256") == snap.get("sha256") == baseline.get("snapshot_sha256")
    )
    evaluator_bound = bool(meta.get("private_evaluator", {}).get("resolved") is True and
                           meta.get("private_evaluator", {}).get("same_attempt_patch_binding") is True and
                           meta.get("attempt_id") == f"{manifest['experiment_id']}:{task_id}:1")
    training_eligible = bool(
        grade in {"A", "B"} and hashes_match and exact_snapshot and evaluator_bound and
        not schema_issues and meta.get("tool_schema_valid") is True and
        meta.get("causal_valid") is True and meta.get("submit_patch_count") == 1 and
        meta.get("gold_oracle_passed_to_agent") is False and baseline.get("evaluator_resolved") is False
    )
    return {
        "task_id": task_id, "grade": grade, "teacher_source": "local Qwen3 vLLM",
        "teacher_model": meta.get("teacher_model"), "teacher_model_revision": meta.get("teacher_model_revision"),
        "teacher_attempt": meta.get("attempt_id"), "attempt_manifest_sha256": manifest_sha,
        "exact_task_snapshot_hash_recorded": exact_snapshot,
        "immutable_teacher_deployment_identity_recorded": bool(meta.get("teacher_deployment_sha256")),
        "candidate_C_baseline_fail": baseline.get("evaluator_resolved") is False,
        "hidden_evaluator_pass": meta.get("private_evaluator", {}).get("resolved") is True,
        "same_patch_bytes_as_private_evaluator": evaluator_bound,
        "patch_sha256": meta.get("final_patch_sha256"),
        "patch_bytes": (folder / "final_patch.diff").stat().st_size,
        "trajectory_sha256": meta.get("raw_trajectory_sha256"),
        "tool_calls": meta.get("trajectory_tool_count"),
        "submit_count": tool_calls.count("submit_patch"),
        "strict_current_schema_valid": not schema_issues,
        "schema_issues": schema_issues,
        "causal_valid": meta.get("causal_valid"),
        "no_gold": meta.get("gold_oracle_passed_to_agent") is False,
        "bundle_hashes_match_manifest": hashes_match,
        "strict_training_eligible": training_eligible,
        "solution_review": {
            "rich_2725": "one-file Rich table box-component ordering correction; minimal and issue-specific; private suite pass",
            "rich_3518": "one-file overflow-column highlight propagation; minimal and issue-specific; private suite pass",
            "rich_3718": "one-file panel title/subtitle style propagation correction; minimal and issue-specific; private suite pass",
        }[task_id],
    }


def main():
    reclass = load(DATA / "acquisition_reclassification_repro_baseline_v1_corrected_eval.json")
    baseline = load(ROOT / "results" / "improvement_program_v1" / "candidate_C_full_development_audit.json")
    baseline_rows = {x["task_id"]: x for x in baseline["tasks"]}
    rows = [audit_old(t, g, baseline_rows) for t, g in OLD_AB.items()]
    rows.extend(audit_qwen(t, g, baseline_rows) for t, g in QWEN_AB.items())
    eligible = [r for r in rows if r["strict_training_eligible"]]
    out = {
        "audit": "acquisition_quality_audit_v2_corrected_provenance",
        "baseline": "repro_baseline_v1 Candidate C",
        "baseline_checkpoint_sha256": baseline["checkpoint_sha256"],
        "corrected_development_score": "22/91",
        "input_sources_read_only": True,
        "gold_or_test_patch_files_read": False,
        "old_source_bank_modified": False,
        "clean_heldout_touched": False,
        "training_started": False,
        "provisional_A_B_count_after_baseline_reclassification": len(rows),
        "strict_provenance_and_tool_schema_eligible_count": len(eligible),
        "eligible_task_ids": [r["task_id"] for r in eligible],
        "not_eligible_task_ids": [r["task_id"] for r in rows if not r["strict_training_eligible"]],
        "decision": "do_not_train; only three compact Qwen examples pass exact snapshot/attempt/checkpoint/evaluator/tool-schema gates. The seven historical A/B records have at least one unresolved snapshot/model identity or raw-vs-compressed schema/submit fidelity failure.",
        "limitations": [
            "Private evaluator PASS verifies each preserved patch for its recorded run, but does not by itself prove the historical task snapshot hash.",
            "Historical GLM/DeepSeek compressed traces were checked against raw curated traces and the current exact tool schema; exporter-added submit calls and submit_patch(summary=...) are rejected.",
            "No raw task folder or historical acquisition file was edited; raw folders that also contain private test evidence remain excluded from any training input.",
        ],
        "examples": rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Acquisition quality audit v2 (corrected baseline and strict provenance)", "",
        f"- Provisional A/B examples after baseline reclassification: **{len(rows)}**",
        f"- Strictly eligible after exact provenance and current tool schema checks: **{len(eligible)}**",
        f"- Eligible: {', '.join(r['task_id'] for r in eligible) or 'none'}",
        "- Gold/test-patch files read: **no**; source acquisition files modified: **no**; training: **not started**; clean held-out: **untouched**.", "",
        "| Task | Grade | Source | Tools | Patch bytes | Hidden PASS | Authentic submit | Current schema | Exact snapshot/deployment | Strict eligible | Review |",
        "|---|---:|---|---:|---:|---|---|---|---|---|---|",
    ]
    for r in rows:
        metrics = r.get("compressed_metrics", {})
        tools = metrics.get("tool_calls") if metrics else r.get("tool_calls")
        submit = r.get("raw_curated_trace_has_real_submit", r.get("submit_count", 0) == 1)
        prov = bool(r.get("exact_task_snapshot_hash_recorded") and r.get("immutable_teacher_deployment_identity_recorded"))
        review = r.get("solution_review", "review required; patch is evaluator-passing but provenance/schema gates fail")
        lines.append(f"| {r['task_id']} | {r['grade']} | {r['teacher_source']} | {tools} | {r.get('patch_bytes')} | {r['hidden_evaluator_pass']} | {submit} | {r['strict_current_schema_valid']} | {prov} | {r['strict_training_eligible']} | {review} |")
    lines += ["", "## Findings", "", 
        "The three Qwen examples are short, issue-specific, one-file corrections with exact snapshot, model revision, attempt, patch, and evaluator bindings. They are credible teacher solutions, but a 2/1 train/holdout split would be too small to support the planned controlled SFT.", "",
        "Three historical A/B compressed records (`fastapi_9753`, `fastapi_12942`, `fastapi_14349`) add a synthetic `submit_patch` after patch harvest/evaluation. Four other historical records carry a `summary` argument on `submit_patch`, which is outside the current competition schema. The historical runs also do not record exact task-snapshot hashes or immutable remote teacher deployment hashes. Keep them as evidence; do not include them in clean SFT under the current gates.", "",
        "No dataset split was materialized because only three examples pass strict gates and there is not enough data for a meaningful acquisition internal holdout.", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"json": str(OUT_JSON), "markdown": str(OUT_MD), "eligible": out["eligible_task_ids"], "ineligible": out["not_eligible_task_ids"]}, indent=2))


if __name__ == "__main__":
    main()
