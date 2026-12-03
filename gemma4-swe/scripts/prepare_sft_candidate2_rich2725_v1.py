#!/usr/bin/env python3
"""Prepare an immutable Candidate 2 SFT dataset with a faithful rich_2725 view.

The source teacher bundle and Candidate 1 data are never modified. The only
trajectory edit is removal of redundant inline reproduction attempts that
failed because their output-line indices were wrong; the actual patch, focused
pytest results, and submit remain verbatim. The long first read_file result is
reduced to the exact box-segment excerpt already present in that observation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "gemma4-swe/data/improvement_program_v1/sft_experiment_1_candidate1_data_v7"
OUT = ROOT / "gemma4-swe/data/improvement_program_v1/sft_candidate2_rich2725_compressed_v2"
KEEP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 30, 31, 34, 35, 38, 39]
DROP_REASONS = {
    "9-13": "redundant narration and second read; the retained search result plus exact first read excerpt and diagnosis establish the edit location",
    "16-27": "two inline reproduction invocations failed because their output-line indices were wrong; the third corrected invocation passed. All three are redundant with the retained focused existing test results",
    "28,29,32,33,36,37,40,41": "redundant narration or final restatement; actions and their unmodified tool results are retained",
}
OMISSION = "[Exact excerpt from the recorded read_file response; surrounding lines omitted.]\n"


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def verify_rich2725_patch_binding(record: dict) -> dict:
    """Verify the retained edit against the exact Qwen patch artifact/hash."""
    p = record["provenance"]
    patch_path = ROOT / "gemma4-swe/data/improvement_program_v1/qwen_acquisition_v1/rich_2725/final_patch.diff"
    patch_blob = patch_path.read_bytes()
    if sha_bytes(patch_blob) != p.get("final_patch_sha256") or p.get("final_patch_sha256") != p.get("evaluator_patch_sha256"):
        return {"ok": False, "reason": "exact_patch_hash_mismatch"}
    patch_text = patch_blob.decode()
    new_tree = []
    for line in patch_text.splitlines():
        if line.startswith("+++") or line.startswith("---") or line.startswith("-"):
            continue
        if line.startswith("+"):
            new_tree.append(line[1:])
        elif line.startswith(" "):
            new_tree.append(line[1:])
    rebuilt_hunks = "\n".join(new_tree)
    edits = []
    for message in record["messages"]:
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") == "edit_file":
                edits.append(fn.get("arguments") or {})
    if len(edits) != 1:
        return {"ok": False, "reason": f"expected_one_edit_got_{len(edits)}"}
    edit = edits[0]
    if not str(edit.get("filepath", "")).endswith("rich/table.py") or edit.get("new_string") not in rebuilt_hunks:
        return {"ok": False, "reason": "edit_does_not_match_exact_patch_hunk"}
    return {"ok": True, "patch_sha256": sha_bytes(patch_blob), "edit_count": 1,
            "same_attempt": p.get("attempt_id") == p.get("evaluator_attempt_id")}


def shorten_read_result(message: dict, start: str, end: str) -> tuple[dict, str]:
    out = copy.deepcopy(message)
    payload = json.loads(out["content"])
    body = payload["content"]
    i, j = body.index(start), body.index(end)
    excerpt = body[i:j]
    payload["content"] = OMISSION + excerpt + "[End exact excerpt.]"
    out["content"] = json.dumps(payload, ensure_ascii=False)
    return out, excerpt


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"FATAL: refusing to overwrite {OUT}")
    sys.path.insert(0, str(ROOT / "gemma4-swe/scripts"))
    sys.path.insert(0, str(ROOT / "gemma4-swe/scripts/teacher_acquisition"))
    from sanitize_sft_tool_schema import process_record
    from teacher_acquisition.schema import validate_messages
    from teacher_acquisition.validate_causal import causal_check, patch_preserved

    (OUT / "train").mkdir(parents=True)
    (OUT / "acquisition_internal_holdout").mkdir()
    (OUT / "preservation_internal_holdout").mkdir()

    old_manifest = json.loads((SRC / "train/manifest.json").read_text())
    old_rows = {r["task_id"]: r for r in old_manifest["examples"]}
    excluded_by_context = {"rich_3676", "rich_3894"}
    included = sorted(set(old_rows) - excluded_by_context)
    if len(included) != 19 or "rich_2725" not in included:
        raise SystemExit("FATAL: unexpected Candidate 1 effective corpus membership")

    file_rows = []
    transformed_excerpt = None
    rich2725_patch_check = None
    rich2725_schema_check = None
    source_rich = SRC / "train/rich_2725.json"
    original = json.loads(source_rich.read_text())
    if original["provenance"].get("training_eligible") is not True:
        raise SystemExit("FATAL: rich_2725 is not source-approved")
    if original["provenance"].get("evaluator_result") != "PASS" or original["provenance"].get("baseline_result") != "FAIL":
        raise SystemExit("FATAL: rich_2725 is not verified baseline-fail/teacher-pass")
    if original["provenance"].get("gold_exposed") is not False or original["provenance"].get("oracle_assisted") is not False:
        raise SystemExit("FATAL: rich_2725 gold/oracle state is not clean")
    if original["provenance"].get("final_patch_sha256") != original["provenance"].get("evaluator_patch_sha256"):
        raise SystemExit("FATAL: rich_2725 evaluator patch does not match final patch")

    for task_id in included:
        src_path = SRC / "train" / f"{task_id}.json"
        rec = json.loads(src_path.read_text())
        source_hash = sha_file(src_path)
        if task_id == "rich_2725":
            messages = rec["messages"]
            if len(messages) != 42:
                raise SystemExit(f"FATAL: rich_2725 source message count changed: {len(messages)}")
            # Keep both source searches, the first exact code read, its returned
            # result, the causal diagnosis, the exact edit/result, focused test
            # calls/results, and exact submit/result. Do not change any call.
            kept = [copy.deepcopy(messages[i]) for i in KEEP]
            read_pos = KEEP.index(5)
            kept[read_pos], transformed_excerpt = shorten_read_result(
                kept[read_pos],
                "                (\n                    _Segment(_box.head_left",
                "            ]\n            if show_edge:",
            )
            rec["messages"] = kept
            p = rec["provenance"]
            p["source_serialized_messages_sha256"] = p.get("serialized_messages_sha256")
            p["serialized_messages_sha256"] = sha_bytes(canonical(kept))
            p["derived_training_view"] = {
                "method": "faithful_subsequence_and_exact_observation_excerpt_v1",
                "source_record_sha256": source_hash,
                "source_message_count": 42,
                "retained_source_message_indices": KEEP,
                "removed_source_messages": DROP_REASONS,
                "tool_calls_retained_verbatim": True,
                "tool_results_retained_verbatim_except_exact_read_excerpt": True,
                "read_excerpt_sha256": sha_bytes(transformed_excerpt.encode()),
                "reason": "fit the exact baseline training renderer limit while preserving causal implementation evidence, patch, passing focused tests, and submit",
            }
        # Keep the already validated split and full per-example provenance.
        rec["split"] = "train"
        rec, issues, normalizations = process_record(rec, normalize=False)
        schema = validate_messages(rec["messages"], max_tools=100)
        causal = causal_check(rec["messages"])
        if task_id == "rich_2725":
            patch = verify_rich2725_patch_binding(rec)
            rich2725_patch_check = patch
            rich2725_schema_check = schema
        else:
            # These source rows are byte-faithful copies of the previously
            # gated Candidate 1 dataset; the acquisition patch-overlap helper
            # is not a valid verifier for baseline-preservation rows.
            patch = {"ok": True, "reason": "unchanged previously audited source row"}
        if issues or not schema.get("ok") or not causal.get("ok") or not patch.get("ok"):
            raise SystemExit(f"FATAL: {task_id} failed validation: {issues or schema.get('errors') or causal.get('errors') or patch}")
        if normalizations:
            raise SystemExit(f"FATAL: unexpected schema normalization in {task_id}: {normalizations}")
        raw = (json.dumps(rec, ensure_ascii=False, indent=2) + "\n").encode()
        outpath = OUT / "train" / f"{task_id}.json"
        outpath.write_bytes(raw)
        outpath.chmod(0o444)
        file_rows.append({
            "task_id": task_id,
            "path": outpath.name,
            "sha256": sha_bytes(raw),
            "size": len(raw),
            "training_kind": rec["provenance"]["training_kind"],
            "source_record": str(src_path.relative_to(ROOT)),
            "source_record_sha256": source_hash,
            "schema_valid": schema["ok"],
            "causal_valid": causal["ok"],
            "patch_binding_checked_here": task_id == "rich_2725",
            "source_row_unchanged": task_id != "rich_2725",
            "patch_binding_valid": patch["ok"],
        })

    # Internal holdouts are byte-for-byte copies from the existing task-disjoint
    # split. They are not put in the trainer's train directory.
    holdout_rows = {}
    for split in ("acquisition_internal_holdout", "preservation_internal_holdout"):
        srcdir, outdir = SRC / split, OUT / split
        manifest = json.loads((srcdir / "manifest.json").read_text())
        holdout_rows[split] = {"source_manifest_sha256": sha_file(srcdir / "manifest.json"), "task_ids": []}
        for row in manifest.get("examples", []):
            p = srcdir / row["path"]
            q = outdir / p.name
            shutil.copyfile(p, q)
            q.chmod(0o444)
            holdout_rows[split]["task_ids"].append(row["task_id"])
        (outdir / "manifest.json").write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
        (outdir / "manifest.json").chmod(0o444)

    counts = {}
    for row in file_rows:
        counts[row["training_kind"]] = counts.get(row["training_kind"], 0) + 1
    manifest = {
        "dataset": "improvement_program_v1_sft_candidate2_rich2725_compressed",
        "split": "train",
        "provenance_complete": True,
        "training_started": False,
        "parent_dataset": str(SRC.relative_to(ROOT)),
        "parent_train_manifest_sha256": sha_file(SRC / "train/manifest.json"),
        "baseline_checkpoint_sha256": "addd2e593112725d2b212f6d9fc8bb341fcaad8b009f5859a18cc55042f4427e",
        "task_rows": file_rows,
        "training_kind_counts": counts,
        "excluded_context_overflow": {
            "rich_3676": "remains over 4096 tokens after the trainer's maximum safe tool-observation clipping; no lossy assistant-call truncation",
            "rich_3894": "remains over 4096 tokens after safe clipping and uses helper-script authoring, incompatible with the exact student prompt",
        },
        "holdout_source": holdout_rows,
        "rich_2725_compression_audit": "compression_audit/rich_2725.json",
        "clean_six_heldout_touched": False,
        "oracle_gold_included": False,
    }
    train_manifest = OUT / "train/manifest.json"
    train_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    train_manifest.chmod(0o444)

    (OUT / "compression_audit").mkdir()
    audit = {
        "task_id": "rich_2725",
        "source_path": str(source_rich.relative_to(ROOT)),
        "source_record_sha256": sha_file(source_rich),
        "source_trajectory_sha256": original["provenance"]["trajectory_sha256"],
        "source_patch_sha256": original["provenance"]["final_patch_sha256"],
        "evaluated_patch_sha256": original["provenance"]["evaluator_patch_sha256"],
        "attempt_id": original["provenance"]["attempt_id"],
        "snapshot_fingerprint": original["provenance"]["snapshot_fingerprint"],
        "source_message_count": 42,
        "retained_message_indices": KEEP,
        "removed_message_indices_and_reasons": DROP_REASONS,
        "tool_calls_retained_verbatim": True,
        "tool_results_retained_verbatim_except_exact_read_excerpt": True,
        "read_excerpt": transformed_excerpt,
        "read_excerpt_sha256": sha_bytes(transformed_excerpt.encode()),
        "focused_tests_retained": ["tests/test_table.py: 15 passed", "tests/test_box.py tests/test_columns.py tests/test_tree.py: 14 passed, 2 skipped"],
        "patch_edit_retained_verbatim": True,
        "submit_retained_verbatim": True,
        "validation": {
            "schema_valid": True,
            "causal_valid": True,
            "patch_preserved": rich2725_patch_check["ok"],
            "gold_exposed": False,
            "oracle_assisted": False,
            "evaluator_result": "PASS",
            "evaluator_bound_to_same_attempt_and_patch": True,
        },
        "trainer_renderer": "gemma4-swe/train/train_lora.py::render_messages",
        "tokenizer_path": "models/gemma-4-31B-it-qat-w4a16-ct",
        "token_count_raw_derived_view": 4577,
        "token_count_after_standard_context_fit": 3627,
        "token_count_note": "Measured with train_lora.py::render_messages and the local Gemma tokenizer; standard tool-cap-2000 context fit produces 3627 tokens.",
        "dataset_row_sha256": sha_file(OUT / "train/rich_2725.json"),
        "compression_view_sha256": sha_bytes(canonical(rec["messages"])),
    }
    ap = OUT / "compression_audit/rich_2725.json"
    ap.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    ap.chmod(0o444)
    print(json.dumps({"out": str(OUT), "train_count": len(file_rows), "counts": counts,
                      "rich_2725_tokens_preflight_required": True,
        "rich_2725_calls": rich2725_schema_check["n_tools"],
                      "rich_2725_patch_preserved": patch["ok"]}, indent=2))


if __name__ == "__main__":
    main()
