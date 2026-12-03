#!/usr/bin/env python3
"""Classify DEVELOPMENT tasks from issue statements only; never reads gold fields."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"
DATA = ROOT / "gemma4-swe/data/improvement_program_v1"
FASTAPI_RULES = [
    ("compatibility_deprecation", r"deprecat|compatib|pydantic.?v[12]|backward|migration"),
    ("lifecycle_async_state", r"startup|shutdown|lifespan|thread|concurren|event handler|background task|middleware order"),
    ("schema_serialization", r"json schema|openapi|schema|serializ|deserializ|json field|\$ref|content.?type|response model"),
    ("typing_validation", r"typing|annotation|type hint|validation|discriminator|union|alias|parameter model|query parameter|generic type"),
    ("cli_config_build", r"command.?line|\bcli\b|option|argument|config|build|release|package"),
]

WORKFLOWS = {
    "terminal_rendering": "Trace input text/style through the renderer to emitted segments; inspect the closest output test; avoid repository-wide searches once the rendering path is found.",
    "http_client_transport": "Trace the request from preparation to adapter/transport; inspect URL parsing and the direct caller; test the exact protocol edge case locally.",
    "compatibility_deprecation": "Identify the compatibility boundary and supported versions; inspect both the implementation and existing warning/compatibility tests before changing behavior.",
    "lifecycle_async_state": "Trace initialization and shutdown order through the base class and framework wrapper; cover the relevant sync/async path without rereading unrelated modules.",
    "schema_serialization": "Follow one value from input model through schema/serialization output; distinguish schema objects from reference strings and test the adjacent edge type.",
    "typing_validation": "Trace annotation/alias normalization into runtime validation and output; inspect direct callers and test the stated type variants only.",
    "cli_config_build": "Follow option/config parsing to the behavior that consumes it; run the named command or focused test, not a broad package suite.",
    "general_api_behavior": "Start from the named endpoint/symbol; follow one direct caller to implementation and a targeted behavior test.",
}

def label(statement, repo):
    s = statement.lower()
    if repo == "Textualize/rich":
        family = "terminal_rendering"
    elif repo in {"psf/requests", "encode/httpx"}:
        family = "http_client_transport"
        families = []
    else:
        families = [name for name, pat in FASTAPI_RULES if re.search(pat, s)]
        family = families[0] if families else "general_api_behavior"
    if repo == "Textualize/rich": families = []
    cross = [w for w in ("both", "multiple", "several", "combined", "nested", "across", "backward", "sync and async", "input and output", "request and response") if w in s]
    broad = [w for w in ("refactor", "redesign", "architecture", "throughout the entire", "all endpoints", "across the codebase") if w in s]
    words = re.findall(r"\b[\w'-]+\b", statement)
    if broad or (len(words) > 180 and len(cross) >= 2):
        difficulty, confidence, basis = "hard", "medium", broad or ["long statement with multiple interaction signals"]
    elif cross or len(words) > 80:
        difficulty, confidence = "medium", "low" if not cross else "medium"
        basis = cross or ["statement length"]
    else:
        difficulty, confidence, basis = "simple", "low", ["localized behavior heuristic"]
    shape = "docs_or_example_sensitive" if re.search(r"docs_src|documentation|tutorial", s) else ("cross_path_or_multi_behavior" if cross or len(families) > 1 else "localized_behavior")
    secondary = families[1:]
    return {"primary_family": family, "secondary_family_signals": secondary,
            "estimated_difficulty": difficulty, "difficulty_confidence": confidence,
            "difficulty_rule_signals": basis, "work_shape": shape,
            "problem_statement_word_count": len(words), "classification_evidence": "problem_statement_only",
            "workflow_profile": WORKFLOWS[family],
            "selection_gold_informed": False}

def main():
    dev = set(json.loads((ROOT / "local_verify/split.json").read_text())["dev"])
    heldout = set(json.loads((ROOT / "gemma4-swe/data/splits/clean_heldout.json").read_text())["tasks"])
    if dev & heldout: raise SystemExit("DEVELOPMENT/heldout overlap")
    tasks = {}
    for line in (PKG / "tasks.jsonl").read_text().splitlines():
        d = json.loads(line); tid = d["instance_id"]
        if tid in dev:
            # Only copy statement/repository/commit; never emit patch or test_patch.
            tasks[tid] = {"repo": d["repo"], "base_commit": d["base_commit"], "statement": d["problem_statement"]}
    if set(tasks) != dev: raise SystemExit("canonical DEVELOPMENT task inventory mismatch")
    score = json.loads((DATA / "repro_baseline_v1_scorecard.json").read_text())
    outcomes = {r["task_id"]: r["outcome"] for r in score["rows"]}
    acq = json.loads((DATA / "acquisition_reclassification_repro_baseline_v1.json").read_text())
    grades = {r["task_id"]: r.get("provisional_grade") for r in acq["true_acquisition_tasks"]}
    rows = []
    for tid, d in sorted(tasks.items()):
        rows.append({"task_id": tid, "repo": d["repo"], "base_commit": d["base_commit"],
                     "problem_statement_sha256": hashlib.sha256(d["statement"].encode()).hexdigest(),
                     **label(d["statement"], d["repo"]),
                     "baseline_outcome_evaluator_only": outcomes.get(tid, "UNKNOWN"),
                     "existing_acquisition_grade_evaluator_only": grades.get(tid)})
    families = Counter(r["primary_family"] for r in rows); tiers = Counter(r["estimated_difficulty"] for r in rows)
    matrix = defaultdict(Counter)
    for r in rows: matrix[r["primary_family"]][r["baseline_outcome_evaluator_only"]] += 1
    report = {"taxonomy": "task_type_classification_v1", "method": "heuristic from issue statement only; review labels before training",
              "gold_or_test_patch_read_for_labels": False, "selection_gold_informed": False,
              "task_count": len(rows), "clean_heldout_touched": False, "training_started": False,
              "difficulty_definition": {"simple": "localized behavior/edge case", "medium": "cross-path semantics, compatibility, type/schema, or lifecycle interaction", "hard": "broad feature/refactor or several interacting surfaces", "caveat": "lexical estimate, not measured patch complexity"},
              "family_counts": dict(sorted(families.items())), "difficulty_counts": dict(sorted(tiers.items())),
              "baseline_outcome_by_family_evaluator_only": {k: dict(v) for k,v in sorted(matrix.items())}, "records": rows}
    pjson = DATA / "task_type_classification_v1.json"; pmd = DATA / "task_type_classification_v1.md"
    pjson.write_text(json.dumps(report, indent=2) + "\n")
    routing = {"version": "task_type_routing_v1", "classification_basis": "problem statement and repository only",
               "gold_or_test_patch_read_for_labels": False,
               "profiles": {r["task_id"]: {k: r[k] for k in ("problem_statement_sha256", "primary_family",
                    "estimated_difficulty", "workflow_profile")} for r in rows}}
    (DATA / "task_type_routing_profiles_v1.json").write_text(json.dumps(routing, indent=2) + "\n")
    lines = ["# DEVELOPMENT task type classification v1", "",
             "Heuristic labels use issue statements only. Gold and hidden test patches were not read for labels or shown to a solver. Difficulty estimates are weak lexical priors and need review before being used as training labels.", "",
             "| Family | Tasks | Baseline PASS | Baseline FAIL |", "|---|---:|---:|---:|"]
    for k,n in sorted(families.items()): lines.append(f"| {k} | {n} | {matrix[k]['PASS']} | {matrix[k]['FAIL']} |")
    lines += ["", "Difficulty: " + ", ".join(f"{k}={v}" for k,v in sorted(tiers.items())), "",
              "Use a family to select a compact investigation workflow, not to reveal solution hints. Review uncertain labels and balance future train/internal-holdout splits by family and difficulty.", "",
              "Per-task labels, statement hashes, and evaluator-only baseline outcomes are in `task_type_classification_v1.json`.", ""]
    pmd.write_text("\n".join(lines))
    print(json.dumps({"tasks": len(rows), "families": dict(families), "difficulty": dict(tiers)}, indent=2))

if __name__ == "__main__": main()
