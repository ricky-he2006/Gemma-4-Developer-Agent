#!/usr/bin/env python3
"""Conservative provenance audit for frozen-v3 preservation traces.

Git output is accepted only when its root is exactly the explicitly supplied
task snapshot. In particular, this module never searches parent directories
for a repository when a task snapshot has no .git directory.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIPE = ROOT / "gemma4-swe"
PRES = PIPE / "data/teacher_acquisition_v1/v3_preservation_v1"
OLD = PIPE / "data/training_inventory_v1/preservation_validation.json"
OUT_JSON = PIPE / "data/training_inventory_v1/preservation_provenance_audit.json"
OUT_MD = PIPE / "data/training_inventory_v1/preservation_provenance_audit.md"
PATCH_DIR = PIPE / "data/training_inventory_v1/preservation_patches"


def assert_task_local_git_root(snapshot: Path, git_root: Path) -> None:
    """Reject a git root unless it is the task snapshot itself."""
    snapshot = snapshot.resolve()
    git_root = git_root.resolve()
    if not (snapshot / ".git").exists():
        raise AssertionError(f"task snapshot has no .git metadata: {snapshot}")
    if git_root != snapshot:
        raise AssertionError(
            f"refusing non-task-local Git root {git_root}; expected exactly {snapshot}"
        )


def _tool_calls(trace: dict) -> list[tuple[str, dict]]:
    calls = []
    for step in trace.get("steps", []):
        for call in step.get("tool_calls", []):
            calls.append((call.get("function_name", ""), call.get("arguments") or {}))
    return calls


def _schema_errors(calls: list[tuple[str, dict]]) -> list[str]:
    errors = []
    allowed = {
        "run_command", "read_file", "edit_file", "write_file", "submit_patch",
        "get_status", "search_similar_code", "get_code_neighbors", "get_code_subgraph",
    }
    for i, (name, args) in enumerate(calls):
        if name not in allowed:
            errors.append(f"call {i}: illegal tool {name!r}")
        elif name == "edit_file" and not all(k in args for k in ("filepath", "old_string", "new_string")):
            errors.append(f"call {i}: malformed edit_file")
        elif name == "write_file" and not all(k in args for k in ("filepath", "content")):
            errors.append(f"call {i}: malformed write_file")
        elif name == "read_file" and "filepath" not in args:
            errors.append(f"call {i}: malformed read_file")
        elif name == "run_command" and not args.get("command"):
            errors.append(f"call {i}: malformed run_command")
    submits = [i for i, (n, _) in enumerate(calls) if n == "submit_patch"]
    if len(submits) != 1:
        errors.append(f"expected one submit_patch, found {len(submits)}")
    elif submits[0] != len(calls) - 1:
        errors.append("submit_patch is not the final tool call")
    return errors


def main() -> None:
    prior = json.loads(OLD.read_text())
    prior_by_id = {x["task_id"]: x for x in prior["items"]}
    tasks = sorted(p.name for p in PRES.iterdir() if p.is_dir() and (p / "trace.json").is_file())
    rows = []
    invalidated = []
    for task in tasks:
        trace_path = PRES / task / "trace.json"
        trace = json.loads(trace_path.read_text())
        calls = _tool_calls(trace)
        errors = _schema_errors(calls)
        old = prior_by_id.get(task, {})
        old_patch = old.get("reconstructed_patch")
        if old_patch:
            invalidated.append({
                "task_id": task,
                "path": old_patch,
                "reason": "prior Git root was not proven equal to exact task snapshot; retained unchanged",
            })
        # The export does not identify an exact task snapshot or attempt ID,
        # so none of its edits can be bound to the PASS-producing run.
        rows.append({
            "task_id": task,
            "task_snapshot": None,
            "successful_v3_run": f"results/v3_dev_matrix summary row for {task}; attempt/run ID absent",
            "source": "unknown",
            "patch_provenance": "unknown",
            "exact_run_patch_recovered": False,
            "schema_valid": not errors,
            "schema_errors": errors,
            "causal_valid": False,
            "replay_valid": False,
            "preservation_eligible": False,
            "prior_replay_invalidated": bool(old.get("replay_valid")),
        })

    # Permanent safety invariant: missing task-local Git metadata must fail
    # closed. It must never trigger a parent-repository lookup.
    try:
        assert_task_local_git_root(Path("/task/snapshot-without-git"), Path(ROOT))
    except AssertionError:
        pass
    else:  # pragma: no cover - safety assertion
        raise AssertionError("outer-Git fallback guard did not reject missing task-local .git")

    schema_count = sum(r["schema_valid"] for r in rows)
    report = {
        "audit_version": 2,
        "frozen_v3_unchanged": True,
        "original_v3_successes": len(rows),
        "exact_run_patches_recovered": 0,
        "provenance_valid": 0,
        "schema_valid": schema_count,
        "causal_valid": 0,
        "replay_valid": 0,
        "fully_preservation_eligible": 0,
        "unknown_unrecoverable": len(rows),
        "outer_git_fallback_forbidden": True,
        "invalidated_prior_patch_results_retained": invalidated,
        "rows": rows,
        "dataset_split_created": False,
        "split_reason": "No preservation example has a recoverable exact-run patch; acquisition artifacts remain unchanged.",
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    md = [
        "# Frozen v3 preservation provenance audit",
        "",
        "Prior patch reconstructions and replay results are invalidated when their Git root cannot be proven to be the exact task-local repository. Original patch files remain intact as evidence.",
        "",
        "- Original v3 successes: **18**",
        "- Exact-run patches recovered: **0**",
        f"- Provenance-valid: **0**",
        f"- Schema-valid: **{schema_count}** (trace tool-call schema only)",
        "- Causal-valid: **0**",
        "- Replay-valid: **0**",
        "- Fully preservation-eligible: **0**",
        f"- Unknown/unrecoverable: **{len(rows)}**",
        "",
        "No experiment split was created because no preservation example cleared provenance. The acquisition corpus and clean six-task held-out set were not modified.",
        "",
        "| Task | Source | Schema-valid | Causal-valid | Replay-valid | Eligible |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(f"| `{r['task_id']}` | `{r['source']}` | {'yes' if r['schema_valid'] else 'no'} | no | no | no |")
    md += ["", "`task_local_git`, `trajectory_replay`, and `task_before_after` were unavailable with exact successful-run binding; all sources are `unknown`.", ""]
    OUT_MD.write_text("\n".join(md))
    print(json.dumps({k: report[k] for k in (
        "original_v3_successes", "exact_run_patches_recovered", "provenance_valid",
        "schema_valid", "causal_valid", "replay_valid", "fully_preservation_eligible",
        "unknown_unrecoverable",
    )}, indent=2))


if __name__ == "__main__":
    main()
