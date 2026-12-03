#!/usr/bin/env python3
"""Inventory tool-call schema variants across available historical SFT data."""
from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "gemma4-swe/data"
OUT = DATA / "improvement_program_v1/training_tool_schema_audit.json"
SPEC = importlib.util.spec_from_file_location("schema_sanitizer", ROOT / "gemma4-swe/scripts/sanitize_sft_tool_schema.py")
assert SPEC and SPEC.loader
sanitizer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sanitizer)

CORPORA = {
    "v3_oracle_style": ["trajectories_oracle_rejected", "gold_oracle_sft", "eval_fail_gold_sft"],
    "recovery": ["recover_v3_mix_sft"],
    "genuine_teacher_raw": ["teacher_acquisition_v1/teacher_acquisition_raw_v1", "glm_teacher_v2_pristine"],
    "genuine_teacher_compressed": [
        "teacher_acquisition_v1/teacher_acquisition_compressed_v1",
        "teacher_acquisition_v1/staging/compressed_teacher_pass_v3_pass",
        "teacher_acquisition_v1/staging/compressed_non_acquisition",
        "teacher_acquisition_v1/staging/compressed_not_acquisition",
    ],
    "combined_mixed": ["combined_glm_gold_sft", "combined_all_sft", "combined_all_noloop_sft", "combined_noloop_sft"],
    "v10": ["v10"],
    "scripted_s4": ["trajectories_s4"],
}


def calls(record):
    for mi, msg in enumerate(record.get("messages") or []):
        if not isinstance(msg, dict):
            continue
        for ci, call in enumerate(msg.get("tool_calls") or []):
            yield mi, ci, call


def audit_corpus(name: str, rel_paths: list[str]) -> dict:
    files = []
    for rel in rel_paths:
        folder = DATA / rel
        if folder.is_dir():
            files.extend(p for p in folder.rglob("*.json") if p.name not in sanitizer.SKIP)
    files = sorted(set(files))
    counts = Counter()
    edit_counts = Counter()
    error_counts = Counter()
    schema_by = Counter()
    trajectory_errors = 0
    records = 0
    total_calls = 0
    edit_calls = 0
    for path in files:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
            continue
        records += 1
        bad_this = False
        for mi, ci, call in calls(record):
            total_calls += 1
            function = call.get("function") or {}
            tool = function.get("name")
            args_value = function.get("arguments")
            try:
                args, _ = sanitizer.parse_args_value(args_value)
            except Exception as e:
                args = {}
                error_counts["malformed_json"] += 1
                schema_by[tool or "UNKNOWN"] += 1
                bad_this = True
                continue
            counts[f"tool:{tool}"] += 1
            if tool == "edit_file":
                edit_calls += 1
                for key in ("filepath", "path", "old_string", "new_string"):
                    edit_counts[f"has_{key}"] += key in args
                edit_counts["path_and_filepath_both"] += "path" in args and "filepath" in args
                edit_counts["missing_filepath_and_path"] += "path" not in args and "filepath" not in args
                legacy_only_path = "path" in args and "filepath" not in args
                if legacy_only_path:
                    edit_counts["safe_path_alias_candidate"] += 1
                try:
                    sanitizer.validate_tool_call(call, normalize=True)
                    edit_counts["valid_after_safe_normalization"] += 1
                except Exception as e:
                    edit_counts["invalid_even_after_normalization"] += 1
                    error_counts[str(e)] += 1
                    schema_by[tool] += 1
                    bad_this = True
            else:
                try:
                    sanitizer.validate_tool_call(call, normalize=True)
                except Exception as e:
                    error_counts[str(e)] += 1
                    schema_by[tool or "UNKNOWN"] += 1
                    bad_this = True
        trajectory_errors += bad_this
    return {
        "paths": rel_paths,
        "trajectory_file_count": records,
        "tool_call_count": total_calls,
        "edit_file_call_count": edit_calls,
        "malformed_trajectory_count_even_after_safe_path_normalization": trajectory_errors,
        "edit_file_variants": dict(edit_counts),
        "tool_counts": {k[5:]: v for k, v in counts.items() if k.startswith("tool:")},
        "schema_error_by_tool": dict(schema_by),
        "schema_error_details": dict(error_counts),
        "provenance_note": "Corpus files are read-only inventory; same example may occur in multiple derived corpora. Presence does not prove the adapter consumed that corpus.",
    }


def main():
    results = {name: audit_corpus(name, paths) for name, paths in CORPORA.items()}
    actual_history_unknown = {
        "swe_lora_v3_exact_consumed_corpus": "UNKNOWN",
        "interpretation": "These counts describe artifacts available in the repository. Historical adapter training logs often do not link an exact dataset; do not infer actual exposure from file presence or adapter names.",
    }
    out = {
        "schema_contract": "Exact competition harness file tools use filepath; edit_file requires filepath, old_string, new_string. Only an exclusive path->filepath key rename is accepted as safely normalizable.",
        "corpora": results,
        "historical_consumption": actual_history_unknown,
        "training_gate": "Future SFT corpus must validate to malformed_tool_calls=0 before training.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {"trajectories": v["trajectory_file_count"], "tool_calls": v["tool_call_count"], "edit_file_calls": v["edit_file_call_count"], "edit_variants": v["edit_file_variants"], "bad_trajectories": v["malformed_trajectory_count_even_after_safe_path_normalization"]} for k, v in results.items()}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
