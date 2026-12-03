#!/usr/bin/env python3
"""Build a new Candidate 4 corpus by adding five strict teacher acquisitions.

This script never reads gold patches and never starts training. It copies the
exact 19 rows used by Candidate 3, retains both predeclared internal holdouts,
and appends only newly verified same-attempt fail-to-pass examples.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "gemma4-swe/data/improvement_program_v1"
SOURCE_ROOT = DATA_ROOT / "sft_candidate2_rich2725_compressed_v2"
SOURCE_TRAIN = SOURCE_ROOT / "train"
SOURCE_AUDIT = DATA_ROOT / "candidate3_training_corpus_provenance_audit_v1.json"
PROMPT = ROOT / "submissions/repro_baseline_v1_candidate_C_20261112/prompts/system.md"
FM = DATA_ROOT / "failure_matrix.json"
OUT = DATA_ROOT / "sft_candidate4_expanded_acquisition_v1"
BASELINE_SHA = "addd2e593112725d2b212f6d9fc8bb341fcaad8b009f5859a18cc55042f4427e"
PROMPT_SHA = "2be4cd43200c2d250bdaa1493280f467c88cb8730e0510dde6dd181b22340823"
NEW_SOURCES = {
    "rich_3675": "ctmcp11",
    "fastapi_14356": "ctmcp12",
    "fastapi_14459": "ctmcp12",
    "fastapi_13207": "ctmcp14",
    "fastapi_14482": "ctmcp14",
}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> bytes:
    blob = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(blob)
    path.chmod(0o444)
    return blob


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"FATAL: refusing to overwrite {OUT}")
    prompt_bytes = PROMPT.read_bytes()
    if sha_bytes(prompt_bytes) != PROMPT_SHA:
        raise SystemExit("FATAL: baseline prompt hash mismatch")
    prompt = prompt_bytes.decode("utf-8")

    sys.path.insert(0, str(ROOT / "gemma4-swe/scripts"))
    sys.path.insert(0, str(ROOT / "gemma4-swe/scripts/teacher_acquisition"))
    from sanitize_sft_tool_schema import process_record
    from traces_to_v10 import atif_to_messages
    from schema import validate_messages
    from validate_causal import causal_check

    candidate3_audit = read_json(SOURCE_AUDIT)
    if candidate3_audit.get("rows_total") != 19 or candidate3_audit.get("rows_eligible") != 19:
        raise SystemExit("FATAL: Candidate 3's 19-row provenance audit is not fully clean")
    candidate3_ids = {row["task_id"] for row in candidate3_audit["rows"] if row.get("row_eligible") is True}
    if len(candidate3_ids) != 19:
        raise SystemExit("FATAL: Candidate 3 audit does not contain exactly 19 eligible task IDs")

    source_manifest = read_json(SOURCE_TRAIN / "manifest.json")
    source_examples = {row["task_id"]: row for row in source_manifest["task_rows"]}
    if set(source_examples) != candidate3_ids:
        raise SystemExit("FATAL: Candidate 3 audit IDs differ from training source manifest")

    fm_rows = {row["task_id"]: row for row in read_json(FM)["rows"]}
    train_acq_ids = set()
    train_pres_ids = set()
    for tid in candidate3_ids:
        row = read_json(SOURCE_TRAIN / f"{tid}.json")
        prov = row.get("provenance", {})
        expected = source_examples[tid]
        if sha(SOURCE_TRAIN / f"{tid}.json") != expected["sha256"]:
            raise SystemExit(f"FATAL: source training row hash mismatch: {tid}")
        if prov.get("training_eligible") is not True or prov.get("checkpoint_sha256") != BASELINE_SHA:
            raise SystemExit(f"FATAL: source training row provenance mismatch: {tid}")
        if prov.get("gold_exposed") is not False or prov.get("oracle_assisted") is not False:
            raise SystemExit(f"FATAL: source row has unsafe contamination flags: {tid}")
        if prov.get("training_kind") == "acquisition":
            train_acq_ids.add(tid)
        elif prov.get("training_kind") == "preservation":
            train_pres_ids.add(tid)
        else:
            raise SystemExit(f"FATAL: unknown source training kind: {tid}")

    if len(train_acq_ids) != 10 or len(train_pres_ids) != 9:
        raise SystemExit("FATAL: unexpected Candidate 3 source mixture")

    existing_ids = set(candidate3_ids)
    holdout_ids = set()
    for split in ("acquisition_internal_holdout", "preservation_internal_holdout"):
        folder = SOURCE_ROOT / split
        manifest = read_json(folder / "manifest.json")
        examples = manifest.get("examples", [])
        if len(examples) != 5:
            raise SystemExit(f"FATAL: {split} must retain five examples")
        ids = {e["task_id"] for e in examples}
        if ids & existing_ids or ids & holdout_ids:
            raise SystemExit(f"FATAL: duplicate task ID across train/holdout: {split}")
        holdout_ids |= ids

    out_train = OUT / "train"
    out_acq_hold = OUT / "acquisition_internal_holdout"
    out_pres_hold = OUT / "preservation_internal_holdout"
    for directory in (out_train, out_acq_hold, out_pres_hold):
        directory.mkdir(parents=True)

    train_rows = []
    for tid in sorted(candidate3_ids):
        src = SOURCE_TRAIN / f"{tid}.json"
        dst = out_train / src.name
        shutil.copyfile(src, dst)
        dst.chmod(0o444)
        train_rows.append({
            "task_id": tid, "path": dst.name, "sha256": sha(dst),
            "training_kind": read_json(dst)["provenance"]["training_kind"],
            "source_artifacts": [{
                "path": str(src.relative_to(ROOT)), "sha256": sha(src),
            }],
        })

    new_acq_rows = []
    for tid, run in NEW_SOURCES.items():
        attempt = ROOT / "results" / run / tid / "attempt_1"
        run_manifest = read_json(ROOT / "results" / run / "manifest.json")
        meta = read_json(attempt / "metadata.json")
        candidate = read_json(attempt / "gemma_sft_candidate.json")
        evaluator = read_json(attempt / "hidden_eval/report.json")
        submit = read_json(attempt / "competition_submit.json")
        snap = run_manifest["task_snapshots"][tid]
        record = candidate
        prov = record.get("provenance", {})
        required_true = (
            "tool_schema_valid", "causal_valid", "local_test_quality_valid",
            "patch_provenance_valid", "submit_patch_present", "training_eligible",
        )
        if any(prov.get(key) is not True for key in required_true):
            raise SystemExit(f"FATAL: new teacher row is not strictly eligible: {tid}")
        if (prov.get("task_split") != "DEVELOPMENT" or prov.get("training_kind") != "acquisition"
                or prov.get("baseline_result") != "FAIL" or prov.get("evaluator_result") != "PASS"
                or prov.get("attempt_id") != meta.get("attempt_id")
                or prov.get("evaluator_attempt_id") != meta.get("attempt_id")
                or prov.get("snapshot_fingerprint") != snap.get("snapshot_sha256")
                or prov.get("checkpoint_sha256") != BASELINE_SHA
                or prov.get("gold_exposed") is not False or prov.get("oracle_assisted") is not False
                or prov.get("malformed_tool_calls") != 0):
            raise SystemExit(f"FATAL: attempt/snapshot/checkpoint/contamination mismatch: {tid}")
        final_patch = attempt / "final.diff"
        evaluated_patch = attempt / "hidden_eval/agent_patch.diff"
        trajectory = attempt / "competition_tool_events.jsonl"
        if (not evaluator.get("resolved") or not submit.get("submitted")
                or final_patch.read_bytes() != evaluated_patch.read_bytes()
                or sha(final_patch) != prov.get("final_patch_sha256")
                or sha(evaluated_patch) != prov.get("evaluator_patch_sha256")
                or sha(trajectory) != prov.get("trajectory_sha256")
                or submit.get("patch_sha256") != sha(final_patch)):
            raise SystemExit(f"FATAL: exact submitted/evaluated patch binding failed: {tid}")
        base_row = fm_rows.get(tid, {}).get("candidate_C_full_development", {})
        corrected = fm_rows.get(tid, {}).get("candidate_C_corrected_eval_v1", {})
        if base_row.get("evaluator_resolved") is not False or corrected.get("corrected_result") is True:
            raise SystemExit(f"FATAL: {tid} is not an unambiguous Candidate C failure")
        if tid in existing_ids or tid in holdout_ids:
            raise SystemExit(f"FATAL: new acquisition overlaps an existing split: {tid}")
        if len(record.get("messages", [])) == 0 or record["messages"][0].get("content", "").rstrip("\n") != prompt.rstrip("\n"):
            raise SystemExit(f"FATAL: new row does not use the exact baseline prompt: {tid}")
        record["messages"][0]["content"] = prompt
        record["provenance"]["task_id"] = tid
        record["split"] = "train"
        record, issues, normalizations = process_record(record, normalize=True)
        schema = validate_messages(record["messages"], max_tools=100)
        causal = causal_check(record["messages"])
        if issues or not schema.get("ok") or not causal.get("ok"):
            raise SystemExit(f"FATAL: strict schema/causal revalidation failed: {tid}: {issues or schema.get('errors') or causal.get('errors')}")
        record["provenance"]["malformed_tool_calls"] = 0
        record["provenance"]["safe_tool_normalizations_applied"] = normalizations
        out = out_train / f"{tid}.json"
        blob = write_json(out, record)
        artifacts = [
            attempt / "metadata.json", trajectory, attempt / "trajectory.jsonl",
            final_patch, evaluated_patch, attempt / "hidden_eval/report.json",
            attempt / "competition_submit.diff", attempt / "competition_submit.json",
        ]
        new_acq_rows.append({
            "task_id": tid, "path": out.name, "sha256": sha_bytes(blob),
            "training_kind": "acquisition",
            "source_artifacts": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in artifacts],
        })

    if len(new_acq_rows) != 5:
        raise SystemExit("FATAL: did not append all five fresh acquisition examples")
    train_rows.extend(new_acq_rows)

    holdout_manifests = {}
    for split, destination in (("acquisition_internal_holdout", out_acq_hold),
                               ("preservation_internal_holdout", out_pres_hold)):
        source = SOURCE_ROOT / split
        for src in sorted(source.glob("*.json")):
            if src.name == "manifest.json":
                continue
            dst = destination / src.name
            shutil.copyfile(src, dst)
            dst.chmod(0o444)
        src_manifest = source / "manifest.json"
        dst_manifest = destination / "manifest.json"
        shutil.copyfile(src_manifest, dst_manifest)
        dst_manifest.chmod(0o444)
        holdout_manifests[split] = {"source": str(src_manifest.relative_to(ROOT)), "sha256": sha(dst_manifest)}

    all_ids = [r["task_id"] for r in train_rows]
    if len(all_ids) != 24 or len(set(all_ids)) != 24:
        raise SystemExit("FATAL: Candidate 4 corpus must contain exactly 24 unique training tasks")
    if set(all_ids) & holdout_ids:
        raise SystemExit("FATAL: training task overlaps internal holdout")
    train_manifest = {
        "dataset": "improvement_program_v1_candidate4_expanded_acquisition_v1",
        "split": "train", "provenance_complete": True, "training_started": False,
        "clean_six_heldout_touched": False, "baseline_checkpoint_sha256": BASELINE_SHA,
        "baseline_prompt_sha256": PROMPT_SHA, "example_count": len(train_rows),
        "task_ids": all_ids, "acquisition_count": 15, "preservation_count": 9,
        "new_acquisition_task_ids": sorted(NEW_SOURCES), "examples": train_rows,
        "source_candidate3_manifest_sha256": sha(SOURCE_TRAIN / "manifest.json"),
        "source_candidate3_audit_sha256": sha(SOURCE_AUDIT),
    }
    write_json(out_train / "manifest.json", train_manifest)
    dataset_manifest = {
        "dataset": "improvement_program_v1_candidate4_expanded_acquisition_v1",
        "created": True, "provenance_complete": True, "training_started": False,
        "clean_six_heldout_touched": False, "baseline_checkpoint_sha256": BASELINE_SHA,
        "training_example_count": len(train_rows), "acquisition_train_count": 15,
        "preservation_train_count": 9,
        "acquisition_internal_holdout_count": 5, "preservation_internal_holdout_count": 5,
        "new_acquisition_task_ids": sorted(NEW_SOURCES),
        "holdout_manifests": holdout_manifests,
        "task_disjoint": True,
        "gold_oracle_rows": 0, "malformed_tool_calls": 0,
    }
    write_json(OUT / "dataset_manifest.json", dataset_manifest)
    split_manifest = {
        "dataset": dataset_manifest["dataset"],
        "parent_dataset": str(SOURCE_ROOT.relative_to(ROOT)),
        "training_task_ids": all_ids,
        "acquisition_train_ids": sorted(train_acq_ids | set(NEW_SOURCES)),
        "preservation_train_ids": sorted(train_pres_ids),
        "acquisition_internal_holdout_ids": sorted(
            read_json(SOURCE_ROOT / "acquisition_internal_holdout/manifest.json")["task_ids"]
        ),
        "preservation_internal_holdout_ids": sorted(
            read_json(SOURCE_ROOT / "preservation_internal_holdout/manifest.json")["task_ids"]
        ),
        "new_acquisition_ids": sorted(NEW_SOURCES),
        "clean_six_heldout_touched": False,
    }
    write_json(OUT / "split_manifest.json", split_manifest)
    print(json.dumps({"dataset": str(OUT.relative_to(ROOT)), **dataset_manifest}, indent=2))


if __name__ == "__main__":
    main()
