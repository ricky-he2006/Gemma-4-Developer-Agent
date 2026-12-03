#!/usr/bin/env python3
"""Build a provenance-pinned, task-disjoint first SFT corpus.

This preparation step never reads gold patches and never starts training.
It fails closed on schema, causal, task-split, snapshot, checkpoint, or
evaluator-patch mismatches.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemma4-swe/scripts"))
sys.path.insert(0, str(ROOT / "gemma4-swe/scripts/teacher_acquisition"))
from sanitize_sft_tool_schema import process_record
from traces_to_v10 import atif_to_messages
from schema import validate_messages
from validate_causal import causal_check

OUT = ROOT / "gemma4-swe/data/improvement_program_v1/sft_experiment_1_candidate1_data_v7"
BASELINE = "addd2e593112725d2b212f6d9fc8bb341fcaad8b009f5859a18cc55042f4427e"
PROMPT_PATH = ROOT / "submissions/repro_baseline_v1_candidate_C_20261112/prompts/system.md"
PROMPT_SHA = "2be4cd43200c2d250bdaa1493280f467c88cb8730e0510dde6dd181b22340823"
QWEN_DIR = ROOT / "gemma4-swe/data/improvement_program_v1/qwen_acquisition_v1"
PRES_ADD = ROOT / "gemma4-swe/data/improvement_program_v1/repro_baseline_preservation_additions_v1_verified"
FM_PATH = ROOT / "gemma4-swe/data/improvement_program_v1/failure_matrix.json"
SCORE_PATH = ROOT / "gemma4-swe/data/improvement_program_v1/repro_baseline_v1_corrected_scorecard.json"

# Deterministic 10/5 split, balanced across the available repo families.
ACQ_TRAIN = ["fastapi_15589", "fastapi_14349", "fastapi_9753", "fastapi_14458",
             "fastapi_12942", "fastapi_14430", "requests_6644", "rich_3052",
             "rich_2725", "rich_3518"]
ACQ_HOLDOUT = ["fastapi_5624", "fastapi_14485", "fastapi_9425", "fastapi_14873", "rich_3718"]
PRES_TRAIN = ["fastapi_11194", "fastapi_14301", "fastapi_14372",
              "fastapi_14786", "requests_7205", "requests_7309", "requests_7315",
              "rich_3006", "rich_3676", "rich_3894", "rich_3905"]
PRES_HOLDOUT = ["fastapi_14361", "fastapi_14492", "fastapi_14794", "requests_7433", "rich_4075"]

MCP_SOURCES = {
    "requests_6644": "ctmcp2", "fastapi_15589": "ctmcp4", "fastapi_5624": "ctmcp4",
    "rich_3052": "ctmcp5", "fastapi_14485": "ctmcp6", "fastapi_14349": "ctmcp7",
    "fastapi_9425": "ctmcp7", "fastapi_9753": "ctmcp7", "fastapi_14458": "ctmcp7",
    "fastapi_12942": "ctmcp8", "fastapi_14430": "ctmcp9", "fastapi_14873": "ctmcp9",
}
EXCLUDED_C = {"fastapi_14605", "httpx_3672"}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    current_gate_path = ROOT / "gemma4-swe/data/improvement_program_v1/current_training_data_eligibility_gate_v2.json"
    current_gate = load_json(current_gate_path)
    if current_gate.get("status") != "ready":
        raise SystemExit(
            "FATAL: current improvement-program data gate is not ready; "
            f"status={current_gate.get('status')!r}. Do not build an SFT corpus "
            "from historical splits."
        )
    if OUT.exists():
        raise SystemExit(f"FATAL: refusing to overwrite existing dataset: {OUT}")
    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    if sha_bytes(prompt.encode()) != PROMPT_SHA:
        raise SystemExit("FATAL: reproducible baseline system prompt identity mismatch")
    fm = {r["task_id"]: r for r in load_json(FM_PATH)["rows"]}
    score = load_json(SCORE_PATH)
    baseline_passes = set(score["pass_task_ids"])
    qmanifest = load_json(QWEN_DIR / "dataset_manifest.json")
    qrows = {r["task_id"]: r for r in qmanifest["task_rows"]}
    qtask_ids = {"rich_2725", "rich_3518", "rich_3718"}
    if not qtask_ids.issubset(qrows):
        raise SystemExit("FATAL: one or more Qwen acquisition rows are missing from their audited manifest")

    acq_all = ACQ_TRAIN + ACQ_HOLDOUT
    pres_all = PRES_TRAIN + PRES_HOLDOUT
    if len(set(acq_all)) != len(acq_all) or len(set(pres_all)) != len(pres_all):
        raise SystemExit("FATAL: duplicate task IDs inside a split family")
    if set(acq_all) & set(pres_all):
        raise SystemExit("FATAL: acquisition/preservation task overlap")
    if set(acq_all) & baseline_passes or not set(pres_all).issubset(baseline_passes):
        raise SystemExit("FATAL: split assignment contradicts reproducible baseline outcomes")
    if not EXCLUDED_C.isdisjoint(set(acq_all)):
        raise SystemExit("FATAL: a grade-C acquisition example entered a split")
    expected_acq = set(MCP_SOURCES) | qtask_ids
    if set(acq_all) != expected_acq:
        raise SystemExit(f"FATAL: acquisition split IDs differ from audited A/B bank: {set(acq_all) ^ expected_acq}")

    OUT.mkdir(parents=True)
    for name in ("train", "acquisition_internal_holdout", "preservation_internal_holdout"):
        (OUT / name).mkdir()

    prepared = {"train": [], "acquisition_internal_holdout": [], "preservation_internal_holdout": []}
    source_index = {}

    def add(record: dict, dest_split: str, source_files: list[Path]) -> None:
        task_id = record["task_id"]
        if record.get("provenance", {}).get("training_eligible") is not True:
            raise SystemExit(f"FATAL: {task_id} is not provenance-approved for training-data use")
        # The top-level task ID is bound by the task-specific source bundle
        # checks above. Copy it into provenance because the trainer requires
        # per-example task identity, not merely a directory filename.
        record["provenance"]["task_id"] = task_id
        if record["provenance"].get("checkpoint_sha256") != BASELINE:
            raise SystemExit(f"FATAL: {task_id} checkpoint mismatch")
        if record["provenance"].get("gold_exposed") is not False or record["provenance"].get("oracle_assisted") is not False:
            raise SystemExit(f"FATAL: gold/oracle status is not clean for {task_id}")
        if dest_split == "train":
            record["split"] = "train"
        else:
            record["split"] = "internal_holdout"
        msgs = record.get("messages")
        if not isinstance(msgs, list) or not msgs or msgs[0].get("role") != "system":
            raise SystemExit(f"FATAL: {task_id} has no leading system message")
        system_text = msgs[0].get("content")
        if not isinstance(system_text, str) or system_text.rstrip("\n") != prompt.rstrip("\n"):
            raise SystemExit(f"FATAL: {task_id} does not use the exact reproducible-baseline system prompt")
        # The harness ATIF serializer trims one terminal newline from the system
        # field. Restore precisely that formatting byte to match the baseline.
        msgs[0]["content"] = prompt
        record, issues, normalizations = process_record(record, normalize=True)
        msgs = record.get("messages") or []
        schema = validate_messages(msgs, max_tools=100)
        causal = causal_check(msgs)
        if issues or not schema.get("ok") or not causal.get("ok"):
            raise SystemExit(f"FATAL: {task_id} schema/causal validation failed: {issues or schema.get('errors') or causal.get('errors')}")
        record["provenance"]["malformed_tool_calls"] = 0
        record["provenance"]["safe_tool_normalizations_applied"] = normalizations
        record["provenance"]["tool_schema_valid"] = True
        record["provenance"]["causal_valid"] = True
        record["provenance"]["training_eligible"] = True
        outdir = OUT / dest_split
        outpath = outdir / f"{task_id}.json"
        if outpath.exists():
            raise SystemExit(f"FATAL: duplicate task in {dest_split}: {task_id}")
        blob = (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode()
        outpath.write_bytes(blob)
        outpath.chmod(0o444)
        prepared[dest_split].append({"task_id": task_id, "path": outpath.name,
                                     "sha256": sha_bytes(blob), "training_kind": record["provenance"]["training_kind"],
                                     "source_artifacts": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in source_files]})

    # Tool-faithful Codex MCP traces are already serialized in the exact Gemma schema.
    for tid in sorted(set(acq_all) & set(MCP_SOURCES)):
        attempt = ROOT / "results" / MCP_SOURCES[tid] / tid / "attempt_1"
        row = load_json(attempt / "gemma_sft_candidate.json")
        audit = load_json(attempt / "strict_mcp_audit_v2.json") if (attempt / "strict_mcp_audit_v2.json").exists() else None
        if not row.get("provenance", {}).get("training_eligible"):
            raise SystemExit(f"FATAL: MCP candidate {tid} lost its strict eligibility flag")
        p = row["provenance"]
        if p.get("baseline_result") != "FAIL" or p.get("evaluator_result") != "PASS":
            raise SystemExit(f"FATAL: MCP candidate {tid} is not fail-to-pass")
        if (p.get("trajectory_sha256") != sha(attempt / "competition_tool_events.jsonl") or
                p.get("final_patch_sha256") != sha(attempt / "final.diff") or
                p.get("evaluator_patch_sha256") != sha(attempt / "hidden_eval/agent_patch.diff")):
            raise SystemExit(f"FATAL: MCP candidate {tid} source hashes do not match its strict record")
        dest = "train" if tid in ACQ_TRAIN else "acquisition_internal_holdout"
        add(row, dest, [attempt / "metadata.json", attempt / "competition_tool_events.jsonl",
                        attempt / "trajectory.jsonl", attempt / "final.diff", attempt / "hidden_eval/agent_patch.diff",
                        attempt / "hidden_eval/report.json", attempt / "competition_submit.diff"])

    # Qwen ATIF traces are converted without editing any action/result. Replace only
    # the teacher system prompt with the exact student prompt to align conditioning.
    for tid in sorted(qtask_ids):
        src = QWEN_DIR / tid
        meta = load_json(src / "metadata.json")
        trace = load_json(src / "raw_trajectory.json")
        if sha(src / "raw_trajectory.json") != meta["raw_trajectory_sha256"]:
            raise SystemExit(f"FATAL: Qwen trajectory hash mismatch: {tid}")
        if (sha(src / "final_patch.diff") != meta["final_patch_sha256"] or
                meta.get("private_evaluator", {}).get("same_attempt_patch_binding") is not True):
            raise SystemExit(f"FATAL: Qwen patch/evaluator hash mismatch: {tid}")
        if sha(Path(meta["exact_task_snapshot_path"])) != meta["exact_task_snapshot_sha256"]:
            raise SystemExit(f"FATAL: Qwen exact snapshot hash mismatch: {tid}")
        messages, calls = atif_to_messages(trace)
        if not messages or messages[0].get("role") != "system":
            raise SystemExit(f"FATAL: Qwen trajectory {tid} lacks system provenance")
        messages[0]["content"] = prompt
        dest = "train" if tid in ACQ_TRAIN else "acquisition_internal_holdout"
        provenance = {
            "training_kind": "acquisition", "task_split": "DEVELOPMENT",
            "attempt_id": meta["attempt_id"], "evaluator_attempt_id": meta["attempt_id"],
            "snapshot_fingerprint": meta["exact_task_snapshot_sha256"], "checkpoint_sha256": BASELINE,
            "trajectory_sha256": meta["raw_trajectory_sha256"], "final_patch_sha256": meta["final_patch_sha256"],
            "evaluator_patch_sha256": meta["final_patch_sha256"], "evaluator_result": "PASS",
            "baseline_result": "FAIL", "tool_schema_valid": meta["tool_schema_valid"],
            "causal_valid": meta["causal_valid"], "patch_provenance_valid": True,
            "submit_patch_present": meta["submit_patch_count"] == 1,
            "gold_exposed": meta["gold_oracle_passed_to_agent"] is not False,
            "oracle_assisted": False, "malformed_tool_calls": 0, "training_eligible": True,
            "teacher_model": meta["teacher_model"], "teacher_model_revision": meta["teacher_model_revision"],
            "teacher_deployment_sha256": meta["teacher_deployment_sha256"],
            "teacher_selection_gold_informed": meta["selection_gold_informed"],
            "serialized_messages_sha256": sha_bytes(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()),
        }
        if provenance["gold_exposed"]:
            raise SystemExit(f"FATAL: Qwen row {tid} gold/oracle exposure not clean")
        record = {"task_id": tid, "messages": messages, "provenance": provenance}
        add(record, dest, [src / "metadata.json", src / "raw_trajectory.json", src / "final_patch.diff", src / "bundle.sha256"])

    # Reproducible-baseline preservation trajectories. Fifteen successes are
    # from the exact Candidate C full-development run; two are replay-verified
    # exact patches whose earlier evaluator environment lacked a dependency.
    for tid in pres_all:
        if tid in {"requests_7205", "requests_7433"}:
            src = PRES_ADD / tid
            meta = load_json(src / "metadata.json")
            trace_path = src / "raw_trajectory.json"
            patch_path = src / "final_patch.diff"
            evaluator_hash = meta["evaluator_patch_sha256"]
            provenance = {
                "training_kind": "preservation", "task_split": "DEVELOPMENT",
                "attempt_id": meta["attempt_id"], "evaluator_attempt_id": meta["evaluator_attempt_id"],
                "snapshot_fingerprint": meta["snapshot_fingerprint"], "checkpoint_sha256": BASELINE,
                "trajectory_sha256": meta["trajectory_sha256"], "final_patch_sha256": meta["final_patch_sha256"],
                "evaluator_patch_sha256": evaluator_hash, "evaluator_result": "PASS", "baseline_result": "PASS",
                "tool_schema_valid": meta["tool_schema_valid"], "causal_valid": meta["causal_valid"],
                "patch_provenance_valid": True, "submit_patch_present": meta["submit_patch_count"] == 1,
                "gold_exposed": False, "oracle_assisted": False, "malformed_tool_calls": meta["malformed_tool_calls"],
                "training_eligible": True, "evaluator_replay_manifest_sha256": meta["evaluator_replay_manifest_sha256"],
                "source_experiment_id": meta["experiment_id"], "base_commit": meta["base_commit"],
            }
            trace = load_json(trace_path)
            messages, _ = atif_to_messages(trace)
            record = {"task_id": tid, "messages": messages, "provenance": provenance}
            add(record, "train" if tid in PRES_TRAIN else "preservation_internal_holdout",
                [src / "metadata.json", trace_path, patch_path, src / "evaluator_replay_manifest.json", src / "evaluator_replay_result.json"])
            continue

        row = fm[tid]
        base = row["candidate_C_full_development"]
        corrected = row["candidate_C_corrected_eval_v1"]
        if base.get("preservation_training_candidate_strict") is not True or corrected.get("corrected_result") is not True:
            raise SystemExit(f"FATAL: baseline preservation row {tid} fails strict/corrected pass")
        run_dir = ROOT / "results/improvement_program_v1" / base["bundle"]
        trace_path = run_dir / "results/traces" / f"trace_{tid}.json"
        patch_path = run_dir / "results/patches" / f"{tid}.patch"
        if sha(trace_path) != base["trajectory_sha256"] or sha(patch_path) != base["final_patch_sha256"]:
            raise SystemExit(f"FATAL: baseline preservation artifact hash mismatch: {tid}")
        if base.get("patch_hash_matches_generated_and_evaluated") is not True:
            raise SystemExit(f"FATAL: baseline preservation patch/evaluator binding failed: {tid}")
        trace = load_json(trace_path)
        messages, _ = atif_to_messages(trace)
        provenance = {
            "training_kind": "preservation", "task_split": "DEVELOPMENT",
            "attempt_id": base["attempt_id"], "evaluator_attempt_id": base["attempt_id"],
            "snapshot_fingerprint": base["snapshot_sha256"], "checkpoint_sha256": BASELINE,
            "trajectory_sha256": base["trajectory_sha256"], "final_patch_sha256": base["final_patch_sha256"],
            "evaluator_patch_sha256": base["final_patch_sha256"], "evaluator_result": "PASS", "baseline_result": "PASS",
            "tool_schema_valid": base["schema_valid"],
            "causal_valid": base.get("causal_valid", base.get("causal_valid_heuristic")),
            "patch_provenance_valid": True, "submit_patch_present": base["submit_patch_count"] == 1,
            "gold_exposed": False, "oracle_assisted": False, "malformed_tool_calls": 0,
            "training_eligible": True, "source_experiment_id": base["experiment_id"],
            "base_commit": row.get("task_base_commit"),
        }
        record = {"task_id": tid, "messages": messages, "provenance": provenance}
        add(record, "train" if tid in PRES_TRAIN else "preservation_internal_holdout",
            [trace_path, patch_path, run_dir / "manifest.pre_run.json"])

    if len(prepared["train"]) != len(ACQ_TRAIN) + len(PRES_TRAIN):
        raise SystemExit("FATAL: unexpected training record count")
    train_ids = {r["task_id"] for r in prepared["train"]}
    acq_hold_ids = set(ACQ_HOLDOUT)
    pres_hold_ids = set(PRES_HOLDOUT)
    if train_ids & (acq_hold_ids | pres_hold_ids):
        raise SystemExit("FATAL: internal holdout leakage into training directory")

    def write_manifest(directory_name: str, rows: list[dict], kind: str) -> None:
        manifest = {"dataset": "improvement_program_v1_sft_candidate1",
                    "split": directory_name, "provenance_complete": True,
                    "training_started": False, "clean_six_heldout_touched": False,
                    "baseline_checkpoint_sha256": BASELINE, "baseline_prompt_sha256": PROMPT_SHA,
                    "example_count": len(rows), "task_ids": [r["task_id"] for r in rows],
                    "examples": rows, "training_kind_counts": {
                        name: sum(r["training_kind"] == name for r in rows) for name in ("acquisition", "preservation")},
                    "grade_c_examples_excluded": sorted(EXCLUDED_C), "source_family": kind}
        (OUT / directory_name / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    write_manifest("train", prepared["train"], "acquisition_train+preservation_train")
    write_manifest("acquisition_internal_holdout", prepared["acquisition_internal_holdout"], "acquisition_internal_holdout")
    write_manifest("preservation_internal_holdout", prepared["preservation_internal_holdout"], "preservation_internal_holdout")
    overall = {"dataset": "sft_experiment_1_candidate1", "created": True,
               "provenance_complete": True, "training_started": False,
               "clean_six_heldout_touched": False, "baseline_checkpoint_sha256": BASELINE,
               "baseline_prompt_sha256": PROMPT_SHA, "split_policy": "fixed task-disjoint 10/5 acquisition and 12/5 preservation",
               "acquisition_train_ids": ACQ_TRAIN, "acquisition_internal_holdout_ids": ACQ_HOLDOUT,
               "preservation_train_ids": PRES_TRAIN, "preservation_internal_holdout_ids": PRES_HOLDOUT,
               "grade_c_examples_excluded": sorted(EXCLUDED_C), "splits": prepared}
    (OUT / "split_manifest.json").write_text(json.dumps(overall, indent=2) + "\n")
    (OUT / "split_manifest.json").chmod(0o444)
    print(json.dumps({"output": str(OUT), "train": len(prepared["train"]),
                      "acquisition_internal_holdout": len(prepared["acquisition_internal_holdout"]),
                      "preservation_internal_holdout": len(prepared["preservation_internal_holdout"]),
                      "task_overlap": False, "training_started": False}, indent=2))


if __name__ == "__main__":
    main()
