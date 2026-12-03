#!/usr/bin/env python3
"""Offline-only DEVELOPMENT failure diagnosis; never expose output to a solver."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"
DATA = ROOT / "gemma4-swe/data/improvement_program_v1"
SPLIT = json.loads((ROOT / "local_verify/split.json").read_text())
DEV = set(SPLIT["dev"])
VAL = set(SPLIT["val"])
HELDOUT = set(json.loads((ROOT / "gemma4-swe/data/splits/clean_heldout.json").read_text())["tasks"])
SCORE = json.loads((DATA / "repro_baseline_v1_scorecard.json").read_text())
SCORE_ROWS = {r["task_id"]: r for r in SCORE["rows"]}
AUDIT = json.loads((ROOT / "results/improvement_program_v1/candidate_C_full_development_audit.json").read_text())
AUDIT_ROWS = {r["task_id"]: r for r in AUDIT["tasks"]}
TYPE_ROWS = {r["task_id"]: r for r in json.loads((DATA / "task_type_classification_v1.json").read_text())["records"]}


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def patch_paths(diff: str) -> set[str]:
    paths: set[str] = set()
    for line in diff.splitlines():
        if line.startswith("+++ ") or line.startswith("--- "):
            name = line[4:].split("\t", 1)[0]
            if name == "/dev/null":
                continue
            name = re.sub(r"^[ab]/", "", name)
            if name:
                paths.add(name)
    return paths


def patch_operations(diff: str) -> list[dict]:
    if not re.search(r"(?m)^diff --git ", diff):
        paths = sorted(patch_paths(diff))
        rename = bool(re.search(r"(?m)^rename (from|to) ", diff))
        file_operation = "/dev/null" in diff or rename
        if rename or file_operation:
            return [{"paths": paths, "rename": rename, "file_operation": file_operation}]
        return [{"paths": [path], "rename": False, "file_operation": False} for path in paths]
    chunks = re.split(r"(?m)(?=^diff --git )", diff)
    operations = []
    for chunk in chunks:
        if not chunk.strip():
            continue
        paths = patch_paths(chunk)
        if not paths:
            continue
        rename = bool(re.search(r"(?m)^rename (from|to) ", chunk))
        file_operation = "/dev/null" in chunk or rename
        operations.append({"paths": sorted(paths), "rename": rename, "file_operation": file_operation})
    if not operations and patch_paths(diff):
        operations.append({"paths": sorted(patch_paths(diff)), "rename": False, "file_operation": False})
    return operations


def patch_stats(diff: str) -> tuple[int, int]:
    added = removed = 0
    for line in diff.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def scope(path: str) -> str:
    low = path.lower()
    if "/test" in low or low.startswith("test"):
        return "test"
    if low.startswith(("docs", "docs_src", "examples", "tutorials")):
        return "docs_example"
    if path.endswith(".py"):
        return "python_source"
    return "other"


if DEV & VAL or DEV & HELDOUT:
    raise SystemExit("split overlap detected")
if set(SCORE_ROWS) != DEV or set(AUDIT_ROWS) != DEV:
    raise SystemExit("scorecard/full audit do not exactly cover DEVELOPMENT")

# Iterate canonical records, but access gold fields only after the instance is
# confirmed to be in DEVELOPMENT. No gold content is written to the report.
records: dict[str, dict] = {}
for line in (PKG / "tasks.jsonl").read_text().splitlines():
    record = json.loads(line)
    task_id = record["instance_id"]
    if task_id not in DEV:
        continue
    gold_patch = record.get("patch", "")
    test_patch = record.get("test_patch", "")
    records[task_id] = {
        "repo": record["repo"],
        "gold_patch": gold_patch,
        "test_patch": test_patch,
    }
if set(records) != DEV:
    raise SystemExit("canonical task records do not exactly cover DEVELOPMENT")

rows = []
for task_id in sorted(DEV):
    score = SCORE_ROWS[task_id]
    if score["outcome"] == "PASS":
        continue
    audit = AUDIT_ROWS[task_id]
    task = records[task_id]
    gold_files = patch_paths(task["gold_patch"])
    gold_test_files = patch_paths(task["test_patch"])
    gold_operations = patch_operations(task["gold_patch"])
    candidate_path = ROOT / "results/improvement_program_v1" / audit["bundle"] / audit["final_patch_path"]
    candidate_patch = candidate_path.read_text(errors="replace") if candidate_path.is_file() else ""
    candidate_files = patch_paths(candidate_patch)
    added, removed = patch_stats(task["gold_patch"])
    cand_added, cand_removed = patch_stats(candidate_patch)
    overlap = gold_files & candidate_files
    missing_gold_files = gold_files - candidate_files
    file_recall = len(overlap) / len(gold_files) if gold_files else None

    if not candidate_patch.strip():
        if score.get("malformed_edit_calls", 0):
            diagnosis = "no_patch_tool_schema_and_progress_failure"
        else:
            diagnosis = "no_patch_localization_or_reasoning_loop"
    elif not overlap:
        diagnosis = "patch_does_not_touch_gold_files_localization_suspected"
    elif missing_gold_files:
        diagnosis = "partial_gold_file_coverage_multifile_fix_suspected"
    else:
        diagnosis = "gold_files_touched_semantics_or_implementation_suspected"
    if score.get("primary_failure") == "missing_submit":
        diagnosis += "_plus_missing_submit"
    if score.get("malformed_edit_calls", 0) and candidate_patch.strip():
        diagnosis += "_malformed_call_recovered_or_coexisted"
    if not candidate_patch.strip():
        recovery_bucket = "no_patch_tool_schema" if score.get("malformed_edit_calls", 0) else "no_patch_no_malformed_tool"
    elif not overlap:
        recovery_bucket = "patch_misses_gold_files_localization_suspected"
    elif missing_gold_files:
        recovery_bucket = "partial_gold_file_coverage_suspected"
    else:
        recovery_bucket = "gold_files_touched_semantics_or_implementation_suspected"

    total_changed = added + removed
    gold_has_file_operation = any(op["file_operation"] for op in gold_operations)
    gold_has_rename = any(op["rename"] for op in gold_operations)
    op_count = len(gold_operations)
    if gold_has_file_operation:
        shape = "rename_or_file_operation"
    elif op_count > 1:
        shape = "multi_file"
    else:
        shape = "tiny_single_file" if total_changed <= 10 else "moderate_single_file"
    rows.append({
        "task_id": task_id,
        "repo": task["repo"],
        "task_family_issue_only": TYPE_ROWS[task_id]["primary_family"],
        "difficulty_estimate_issue_only": TYPE_ROWS[task_id]["estimated_difficulty"],
        "baseline_failure_primary": score.get("primary_failure"),
        "baseline_timeout": bool(score.get("timeout")),
        "baseline_malformed_edit_calls": score.get("malformed_edit_calls", 0),
        "baseline_patch_bytes": score.get("final_patch_bytes", 0),
        "baseline_submit_patch_count": score.get("submit_patch_count", 0),
        "baseline_tool_calls": score.get("tool_calls_excluding_submit_as_reported"),
        "gold_solution_shape_offline": shape,
        "gold_changed_file_operation_count_offline": op_count,
        "gold_changed_file_count_offline": len(gold_files),
        "gold_has_rename_or_file_operation_offline": gold_has_file_operation,
        "gold_has_rename_offline": gold_has_rename,
        "gold_changed_files_offline": sorted(gold_files),
        "gold_test_file_count_offline": len(gold_test_files),
        "gold_test_files_offline": sorted(gold_test_files),
        "gold_added_lines_offline": added,
        "gold_removed_lines_offline": removed,
        "gold_file_scopes_offline": dict(Counter(scope(p) for p in gold_files)),
        "gold_patch_sha256_offline": digest(task["gold_patch"]),
        "test_patch_sha256_offline": digest(task["test_patch"]),
        "candidate_changed_files": sorted(candidate_files),
        "candidate_changed_file_count": len(candidate_files),
        "candidate_added_lines": cand_added,
        "candidate_removed_lines": cand_removed,
        "candidate_gold_file_overlap_count_evaluator_only": len(overlap),
        "candidate_missing_gold_files_evaluator_only": sorted(missing_gold_files),
        "candidate_gold_file_recall_evaluator_only": file_recall,
        "candidate_patch_sha256": digest(candidate_patch),
        "diagnosis_heuristic": diagnosis,
        "recovery_bucket": recovery_bucket,
        "missing_submit_flag": score.get("primary_failure") == "missing_submit",
        "malformed_edit_recovered_or_coexisted": bool(score.get("malformed_edit_calls", 0) and candidate_patch.strip()),
        "diagnosis_confidence": "low_to_medium; file overlap cannot prove semantic correctness",
        "selection_gold_informed": True,
        "gold_passed_to_solver": False,
        "training_eligible_from_gold": False,
    })

summary = {
    "report": "development_failure_gold_map_v1",
    "purpose": "evaluator-only diagnosis to distinguish likely localization, incomplete multi-file, semantic, and tool/progress failures",
    "baseline_checkpoint_sha256": SCORE["checkpoint_sha256"],
    "task_universe": "DEVELOPMENT only",
    "development_task_count": len(DEV),
    "development_failures_audited": len(rows),
    "validation_tasks_read_for_analysis": 0,
    "clean_heldout_touched": False,
    "gold_used_offline": True,
    "gold_or_test_patch_passed_to_solver": False,
    "gold_patch_contents_in_report": False,
    "gold_file_paths_are_evaluator_only": True,
    "training_started": False,
    "shape_counts_offline": dict(Counter(r["gold_solution_shape_offline"] for r in rows)),
    "failure_diagnosis_counts": dict(Counter(r["diagnosis_heuristic"] for r in rows)),
    "recovery_bucket_counts": dict(Counter(r["recovery_bucket"] for r in rows)),
    "gold_shape_by_recovery_bucket": {bucket: dict(Counter(r["gold_solution_shape_offline"] for r in rows if r["recovery_bucket"] == bucket))
                                      for bucket in sorted({r["recovery_bucket"] for r in rows})},
    "missing_submit_failures": sum(r["missing_submit_flag"] for r in rows),
    "malformed_edit_failures_with_nonempty_patch": sum(r["malformed_edit_recovered_or_coexisted"] for r in rows),
    "primary_failure_counts": dict(Counter(r["baseline_failure_primary"] for r in rows)),
    "records": rows,
    "limitations": [
        "File overlap is only a localization proxy; it does not establish that the agent understood the root cause.",
        "A patch touching all gold files can still be semantically wrong or miss behavior in an unchanged file.",
        "The private evaluator result remains the correctness authority.",
        "This report contains evaluator-only gold filenames and must never be mounted into a solver or training corpus.",
    ],
}
json_path = DATA / "development_failure_gold_map_v1.json"
json_path.write_text(json.dumps(summary, indent=2) + "\n")

md = ["# DEVELOPMENT failure map (gold evaluator-only)", "",
      f"Audited {len(rows)} failed tasks from the frozen 91-task DEVELOPMENT matrix. Gold patches and test patches were used only offline; their contents were not copied into this report and were never passed to a solver. The clean six-task held-out and all other validation tasks were excluded.", "",
      "This map compares the baseline patch’s changed files with evaluator-only gold changed files. That overlap is a localization clue, not proof of correct reasoning. Do not use this report as training data.", "",
      "| Diagnostic bucket | Count |", "|---|---:|"]
for key, count in sorted(summary["failure_diagnosis_counts"].items()):
    md.append(f"| {key} | {count} |")
md += ["", "## Gold solution shape (offline)", "", "| Shape | Count |", "|---|---:|"]
for key, count in sorted(summary["shape_counts_offline"].items()):
    md.append(f"| {key} | {count} |")
md += ["", "## Actionable failure buckets", "", "| Bucket | Count | Tiny single-file | Moderate single-file | Multi-file |", "|---|---:|---:|---:|---:|"]
for key, count in sorted(summary["recovery_bucket_counts"].items()):
    shape = summary["gold_shape_by_recovery_bucket"].get(key, {})
    md.append(f"| {key} | {count} | {shape.get('tiny_single_file', 0)} | {shape.get('moderate_single_file', 0)} | {shape.get('multi_file', 0)} |")
md += ["", f"Five failures had a nonempty patch but no `submit_patch` call; the evaluator still checked those patches and returned FAIL. {summary['malformed_edit_failures_with_nonempty_patch']} failures contained malformed edit calls but later produced a nonempty patch, so schema repair alone would not have made those attempts correct.", "", "Per-task file paths and overlap are stored in the evaluator-only JSON. Solver and training pipelines must not read that file.", ""]
(DATA / "development_failure_gold_map_v1.md").write_text("\n".join(md))
print(json.dumps({k: summary[k] for k in ("development_failures_audited", "shape_counts_offline", "failure_diagnosis_counts", "primary_failure_counts")}, indent=2))
