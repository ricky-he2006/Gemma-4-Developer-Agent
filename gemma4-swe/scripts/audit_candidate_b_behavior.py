#!/usr/bin/env python3
"""Offline audit of Candidate B and available paired historical traces."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/improvement_program_v1/candidate_B-bf3f33a1_20261111T165554Z_710552ef"
FAILURE_MATRIX = ROOT / "gemma4-swe/data/improvement_program_v1/failure_matrix.json"
TASKS = ROOT / "gemma-4-developer-agent/tasks.jsonl"
OUT = ROOT / "gemma4-swe/data/improvement_program_v1/candidate_b_behavior_audit.json"
ALLOWED_TOOLS = {
    "run_command", "read_file", "edit_file", "write_file", "get_status",
    "submit_patch", "search_similar_code", "get_code_neighbors",
    "get_code_subgraph",
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_map() -> dict[str, dict]:
    out = {}
    for line in TASKS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["instance_id"]] = row
    return out


def gold_paths(task: dict) -> list[str]:
    import re
    patch = task.get("patch") or ""
    paths = re.findall(r"^\+\+\+\s+b/(.+)$", patch, re.M)
    if not paths:
        paths = [b for _, b in re.findall(r"^diff --git a/(.+?) b/(.+)$", patch, re.M)]
    return list(dict.fromkeys(p.strip().lstrip("./") for p in paths if p.strip()))


def call_events(trace: dict) -> list[dict]:
    events = []
    for step in trace.get("steps", []):
        if step.get("source") != "agent":
            continue
        obs = step.get("observation") or {}
        obs_extra = obs.get("extra") if isinstance(obs, dict) else {}
        content = obs.get("content") if isinstance(obs, dict) else None
        if isinstance(content, str):
            try:
                response = json.loads(content)
            except Exception:
                response = {"raw": content}
        elif isinstance(content, dict):
            response = content
        else:
            response = {}
        calls = step.get("tool_calls") or []
        for call in calls:
            fn = call.get("function_name") or call.get("name") or "UNKNOWN"
            args = call.get("arguments")
            args_parse_error = False
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args_parse_error = True
                    args = None
            if not isinstance(args, dict):
                args = {}
                args_parse_error = True
            extra = call.get("extra") or {}
            event_extra = obs_extra or {}
            events.append({
                "tool": fn,
                "args": args,
                "args_parse_error": args_parse_error,
                "response": response,
                "tool_call_id": call.get("tool_call_id"),
                "elapsed_s": event_extra.get("elapsed_s"),
                "timestamp": event_extra.get("timestamp"),
                "model_latency_s": extra.get("elapsed_s"),
            })
    return events


def schema_issues(event: dict) -> list[str]:
    tool, args = event["tool"], event["args"]
    issues = []
    if event["args_parse_error"]:
        issues.append("malformed_json")
        return issues
    if tool not in ALLOWED_TOOLS:
        issues.append("wrong_tool")
        return issues
    required = {
        "run_command": ("command",),
        "read_file": ("filepath",),
        "edit_file": ("filepath", "old_string", "new_string"),
        "write_file": ("filepath", "content"),
        "get_status": (),
        "submit_patch": (),
        "search_similar_code": ("query",),
        "get_code_neighbors": ("node",),
        "get_code_subgraph": ("nodes",),
    }.get(tool, ())
    if "path" in args and "filepath" not in args and tool in {"read_file", "edit_file", "write_file"}:
        issues.append("path_instead_of_filepath")
    for key in required:
        if key not in args:
            if key == "filepath" and "path" in args:
                continue
            issues.append(f"missing_{key}")
        elif not isinstance(args.get(key), str) or not args.get(key):
            issues.append(f"invalid_{key}")
    return list(dict.fromkeys(issues))


def operation_error(event: dict) -> str | None:
    response = event.get("response") or {}
    if response.get("status") != "error":
        return None
    msg = str(response.get("error_message") or response.get("error") or "").lower()
    if "old_string not found" in msg or "failed to replace" in msg:
        return "old_string_mismatch"
    if "no changes to apply" in msg:
        return "no_op_edit"
    if "not found" in msg and event["tool"] == "edit_file":
        return "edit_target_or_old_string_not_found"
    if "mandatory input" in msg or "required" in msg:
        return "runtime_required_argument_error"
    return "other_tool_execution_error"


def profile_trace(path: Path) -> dict | None:
    if not path.is_file():
        return None
    trace = json.loads(path.read_text(encoding="utf-8"))
    events = call_events(trace)
    tool_names = [e["tool"] for e in events]
    edit_positions = [i for i, e in enumerate(events) if e["tool"] == "edit_file"]
    first_edit = edit_positions[0] if edit_positions else None
    first_edit_elapsed = events[first_edit].get("elapsed_s") if first_edit is not None else None
    first_submit = next((i for i, e in enumerate(events) if e["tool"] == "submit_patch"), None)
    submit_elapsed = events[first_submit].get("elapsed_s") if first_submit is not None else None
    reads_pre = sum(e["tool"] == "read_file" for e in events[:first_edit]) if first_edit is not None else len([e for e in events if e["tool"] == "read_file"])
    searches_pre = sum(
        e["tool"] in {"search_similar_code", "get_code_neighbors", "get_code_subgraph"}
        or (e["tool"] == "run_command" and any(x in str(e["args"].get("command", "")) for x in ("grep", "rg ", "find ", "fd ")))
        for e in (events[:first_edit] if first_edit is not None else events)
    )
    edits = [e for e in events if e["tool"] == "edit_file"]
    malformed = []
    operation_errors = []
    failed_edit_signatures = set()
    for i, e in enumerate(events):
        sig = json.dumps([e["tool"], e["args"]], sort_keys=True)
        if e["tool"] == "edit_file" and sig in failed_edit_signatures:
            e["repeated_invalid_edit"] = True
        if operation_error(e):
            op_category = operation_error(e)
            operation_errors.append({"call_index": i + 1, "tool": e["tool"], "category": op_category,
                                     "response": e.get("response"),
                                     "repeated_invalid_edit": bool(e.get("repeated_invalid_edit"))})
            if e["tool"] == "edit_file":
                failed_edit_signatures.add(sig)
        issues = schema_issues(e)
        if not issues:
            continue
        recover = None
        for j in range(i + 1, len(events)):
            later = events[j]
            if later["tool"] == e["tool"] and not schema_issues(later) and (later.get("response") or {}).get("status") == "ok":
                recover = j
                break
        prior_elapsed = events[i - 1].get("elapsed_s") if i else 0
        err_elapsed = e.get("elapsed_s")
        interval = None
        if isinstance(err_elapsed, (int, float)) and isinstance(prior_elapsed, (int, float)):
            interval = round(max(0, err_elapsed - prior_elapsed), 2)
        malformed.append({
            "call_index": i + 1, "tool": e["tool"], "issues": issues,
            "arguments": e["args"], "response": e.get("response"),
            "elapsed_s_at_response": err_elapsed,
            "elapsed_interval_s_since_previous_call": interval,
            "interval_isolated_cost": False,
            "recovered_by_later_success_same_tool": recover is not None,
            "recovery_call_index": recover + 1 if recover is not None else None,
            "calls_after_error_until_recovery_or_end": (recover - i - 1) if recover is not None else len(events) - i - 1,
        })
    duplicates = []
    seen = {}
    for i, e in enumerate(events):
        sig = json.dumps([e["tool"], e["args"]], sort_keys=True)
        if sig in seen:
            duplicates.append({"first_call_index": seen[sig] + 1, "repeat_call_index": i + 1, "tool": e["tool"], "arguments": e["args"]})
        else:
            seen[sig] = i
    submit_event = events[first_submit] if first_submit is not None else None
    submit_response = (submit_event or {}).get("response") or {}
    successful_edit_paths = [
        e["args"].get("filepath") for e in edits
        if (e.get("response") or {}).get("status") == "ok" and e["args"].get("filepath")
    ]
    return {
        "trace_sha256": digest(path),
        "trace_tool_call_count": len(events),
        "tool_counts": dict(Counter(tool_names)),
        "malformed_call_count": len(malformed),
        "malformed_calls": malformed,
        "tool_operation_errors": operation_errors,
        "tool_operation_error_count": len(operation_errors),
        "edit_file_calls": len(edits),
        "edit_file_valid_schema_calls": sum(not schema_issues(e) for e in edits),
        "edit_file_success_calls": sum((e.get("response") or {}).get("status") == "ok" for e in edits),
        "edit_file_paths_successful": list(dict.fromkeys(successful_edit_paths)),
        "reads_before_first_edit": reads_pre,
        "searches_before_first_edit": searches_pre,
        "time_to_first_edit_s": first_edit_elapsed,
        "submit_patch": first_submit is not None,
        "submit_patch_size": submit_response.get("patch_size"),
        "time_to_submit_s": submit_elapsed,
        "repeated_identical_calls": duplicates,
        "events": events,
    }


def main() -> None:
    histories = json.loads(FAILURE_MATRIX.read_text(encoding="utf-8"))["rows"]
    hist = {r["task_id"]: r for r in histories}
    tasks = task_map()
    b_rows = {r["instance_id"]: r for r in load_jsonl(RUN / "results/summary.jsonl")}
    source_roots = {
        "candidate_B": RUN / "results/traces",
        "historical_v3": ROOT / "results/v3_dev_matrix/traces",
        "base": ROOT / "results/v101_base_dev/traces",
    }
    all_tasks = sorted(b_rows)
    task_records = []
    profile_cache = {}
    for tid in all_tasks:
        profiles = {}
        for name, folder in source_roots.items():
            profile = profile_trace(folder / f"trace_{tid}.json")
            profiles[name] = profile
            profile_cache[(name, tid)] = profile
        b = b_rows[tid]
        h = hist.get(tid, {})
        cm = (h.get("candidate_B") or {})
        b_prof = profiles["candidate_B"] or {}
        task = tasks.get(tid, {})
        gold = gold_paths(task)
        touched = b_prof.get("edit_file_paths_successful") or []
        target_intersection = sorted(set(touched) & set(gold))
        known_base = h.get("base_resolved")
        known_v3 = h.get("historical_v3_resolved")
        known_win = known_base is True or known_v3 is True
        resolved = b.get("resolved") is True
        malformed = b_prof.get("malformed_calls", [])
        error = str(b.get("error") or "")
        if resolved:
            primary = "evaluator_pass_noop" if not b_prof.get("submit_patch_size") else "pass"
        elif "timeout" in error.lower():
            if b_prof.get("edit_file_success_calls") and not target_intersection:
                primary = "wrong_localization_plus_repeated_test_loop"
            elif malformed and not b_prof.get("edit_file_success_calls"):
                primary = "unrecovered_edit_schema_failure"
            else:
                primary = "timeout_with_tool_loop_or_semantic_failure_unresolved"
        elif malformed:
            primary = "tool_policy_failure_with_swe_correctness_unresolved"
        elif b.get("patch_chars", 0) > 0:
            primary = "valid_submission_evaluator_fail_semantics_or_tests_unknown"
        else:
            primary = "no_patch_or_evaluator_fail_unknown"
        task_records.append({
            "task_id": tid,
            "historical_classification": {"base": known_base, "historical_v3": known_v3},
            "candidate_b_reported_evaluator_result": "PASS" if resolved else "FAIL",
            "candidate_b_timeout": "timeout" in error.lower(),
            "candidate_b_summary_tool_calls": b.get("tool_calls"),
            "candidate_b_trace_tool_calls": b_prof.get("trace_tool_call_count"),
            "real_edit": bool(b_prof.get("edit_file_success_calls")),
            "submit_patch": b_prof.get("submit_patch"),
            "submit_patch_size": b_prof.get("submit_patch_size"),
            "malformed_tool_calls": malformed,
            "malformed_call_count": len(malformed),
            "tool_operation_errors": b_prof.get("tool_operation_errors"),
            "tool_operation_error_count": b_prof.get("tool_operation_error_count"),
            "whether_any_malformed_call_recovered": any(x["recovered_by_later_success_same_tool"] for x in malformed),
            "malformed_call_time_cost": [
                {k: x[k] for k in ("call_index", "issues", "elapsed_s_at_response", "elapsed_interval_s_since_previous_call", "interval_isolated_cost", "recovered_by_later_success_same_tool", "calls_after_error_until_recovery_or_end")}
                for x in malformed
            ],
            "malformed_call_types": sorted({issue for x in malformed for issue in x["issues"]}),
            "reads_before_first_edit": b_prof.get("reads_before_first_edit"),
            "searches_before_first_edit": b_prof.get("searches_before_first_edit"),
            "time_to_first_edit_s": b_prof.get("time_to_first_edit_s"),
            "time_to_submit_s": b_prof.get("time_to_submit_s"),
            "repeated_identical_calls": b_prof.get("repeated_identical_calls"),
            "gold_files_evaluator_only": gold,
            "successful_edit_paths": touched,
            "successful_edit_hits_gold_path": bool(target_intersection),
            "successful_edit_gold_path_intersection_evaluator_only": target_intersection,
            "final_patch_available": False,
            "evaluator_task_result_present": True,
            "evaluator_patch_linkage_established": False,
            "known_win": known_win,
            "known_win_retained": bool(known_win and resolved),
            "known_win_lost": bool(known_win and not resolved),
            "primary_failure": primary,
            "causal_attribution": (
                "tool_policy_primary" if primary == "unrecovered_edit_schema_failure"
                else "SWE_localization_primary_with_tool_loop_secondary" if primary == "wrong_localization_plus_repeated_test_loop"
                else "mixed_or_unresolved"
            ),
            "failure_evidence": error,
            "historical_trace_profiles": {k: v for k, v in profiles.items() if k != "candidate_B"},
            "candidate_b_trace_profile": {k: v for k, v in b_prof.items() if k != "events"},
        })

    summaries = {}
    for name in source_roots:
        profiles = [(tid, profile_cache[(name, tid)]) for tid in all_tasks if profile_cache[(name, tid)] is not None]
        timeouts = None
        summary_path = {
            "candidate_B": RUN / "results/summary.jsonl",
            "historical_v3": ROOT / "results/v3_dev_matrix/summary.jsonl",
            "base": ROOT / "results/v101_base_dev/summary.jsonl",
        }[name]
        result_rows = {r["instance_id"]: r for r in load_jsonl(summary_path)}
        solved = sum(result_rows.get(tid, {}).get("resolved") is True for tid, _ in profiles)
        malformed_tasks = sum(p["malformed_call_count"] > 0 for _, p in profiles)
        tool_counts = [p["trace_tool_call_count"] for _, p in profiles]
        edits = [p["edit_file_success_calls"] > 0 for _, p in profiles]
        submitted = [p["submit_patch"] for _, p in profiles]
        valid_edits = [p["edit_file_valid_schema_calls"] == p["edit_file_calls"] for _, p in profiles]
        ts = [result_rows.get(tid, {}).get("error", "") for tid, _ in profiles]
        timeout_n = sum("timeout" in x.lower() for x in ts)
        summaries[name] = {
            "trace_count": len(profiles), "summary_solved": solved,
            "malformed_schema_task_count": malformed_tasks,
            "malformed_schema_task_rate": malformed_tasks / len(profiles) if profiles else None,
            "edit_file_valid_all_calls_task_count": sum(valid_edits),
            "real_edit_task_count": sum(edits), "submit_patch_task_count": sum(submitted),
            "timeout_task_count": timeout_n,
            "median_trace_tool_calls": sorted(tool_counts)[len(tool_counts)//2] if tool_counts else None,
            "median_time_to_first_edit_s": sorted([p["time_to_first_edit_s"] for _, p in profiles if p["time_to_first_edit_s"] is not None])[len([p for _, p in profiles if p["time_to_first_edit_s"] is not None])//2] if any(p["time_to_first_edit_s"] is not None for _, p in profiles) else None,
        }
    audit = {
        "experiment": "candidate_b_behavior_audit",
        "candidate_b_adapter_sha256": "bf3f33a13d67f1d3cf17a22ef62f9fc553905386bf364fbfe1a43daa880b181b",
        "panel": all_tasks,
        "selection_gold_informed": True,
        "gold_use": "offline evaluator-only path overlap metrics; no gold passed to solver",
        "candidate_b_run_provenance_complete": False,
        "candidate_b_exact_patch_linked_tasks": 0,
        "tool_schema": "competition tool contract in gemma-4-developer-agent/HARNESS_README.md: filepath for file tools; edit_file requires filepath, old_string, new_string",
        "method_notes": [
            "Malformed-call time is recorded as cumulative elapsed-at-error and the interval since the preceding recorded call; that interval includes model and tool latency and is not a causal cost estimate.",
            "Successful edit path overlap with gold is localization evidence only; it does not establish semantic patch correctness.",
            "Candidate B final patch bytes are unavailable; evaluator hashes cannot be checked against the patch.",
            "Historical v3/base trace comparison is available only where stored traces exist; it does not prove exact model identity beyond artifact folder labels.",
        ],
        "comparative_summaries": summaries,
        "failure_causality_summary": {
            "failed_tasks": [t["task_id"] for t in task_records if t["candidate_b_reported_evaluator_result"] == "FAIL"],
            "known_wins_lost": [t["task_id"] for t in task_records if t["known_win_lost"]],
            "tool_policy_primary_failures": [t["task_id"] for t in task_records if t["causal_attribution"] == "tool_policy_primary"],
            "swe_localization_primary_with_tool_loop": [t["task_id"] for t in task_records if t["causal_attribution"] == "SWE_localization_primary_with_tool_loop_secondary"],
            "mixed_or_unresolved": [t["task_id"] for t in task_records if t["candidate_b_reported_evaluator_result"] == "FAIL" and t["causal_attribution"] == "mixed_or_unresolved"],
            "interpretation": "One lost known win (rich_4076) is strongly attributable to malformed edit schema blocking any real edit. The other (fastapi_14372) has an off-gold-path successful edit and a repeated identical pytest loop; the timeout is tool-policy related, but the wrong localization means it is not evidence of a correct solution merely hidden by tool discipline. A second non-win failure (fastapi_13920) is also tool-policy-primary; fastapi_14258 is mixed because the malformed edit and empty submission coexist with unsupported RCA. Exact final patches are unavailable, so causality remains conservative.",
        },
        "tasks": task_records,
    }
    OUT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(OUT), "tasks": len(task_records), "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
