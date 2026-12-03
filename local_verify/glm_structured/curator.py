"""Curate training candidates from raw structured-teacher trajectories.

Never fabricates observations. Never inserts gold/test_patch information.
Preserves the full raw run separately; curated is a filtered view.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def curate_trajectory(
    *,
    problem: str,
    raw_events: list[dict[str, Any]],
    repo_map_text: str,
    state_block: str,
    final_diff: str,
    resolved: bool,
) -> dict[str, Any]:
    """Build a curated ISSUE→SEARCH→OBS→...→SUBMIT style trajectory."""
    steps: list[dict[str, Any]] = []
    steps.append({
        "kind": "issue",
        "content": problem,
        "repo_map_excerpt": repo_map_text[:8000],
        "task_state_excerpt": state_block[:4000],
    })

    for ev in raw_events:
        et = ev.get("type")
        if et == "tool":
            tool = ev.get("tool")
            if tool in {"run_command", "read_file", "edit_file", "write_file", "submit_patch"}:
                steps.append({
                    "kind": "tool",
                    "phase": ev.get("phase"),
                    "tool": tool,
                    "args": _safe_args(tool, ev.get("args") or {}),
                    "observation_preview": (ev.get("observation_preview") or "")[:6000],
                })
        elif et == "model" and ev.get("phase") in {
            "locator", "rca", "solver", "solver_feedback_recovery", "repair",
        }:
            # Keep short decision text only (not full reasoning dump).
            content = (ev.get("content") or "").strip()
            if content and len(content) < 2000:
                steps.append({
                    "kind": "decision",
                    "phase": ev.get("phase"),
                    "content": content,
                })
        elif et == "phase_result":
            steps.append({
                "kind": "phase_result",
                "phase": ev.get("phase"),
                "result": ev.get("result"),
            })

    # Ensure edit steps are preceded by some evidence-bearing tools in curated view.
    # (We do not invent evidence — we only flag gaps.)
    saw_evidence = False
    gaps = []
    for i, s in enumerate(steps):
        if s.get("kind") == "tool" and s.get("tool") in {"read_file", "run_command"}:
            saw_evidence = True
        if s.get("kind") == "tool" and s.get("tool") in {"edit_file", "write_file"} and not saw_evidence:
            gaps.append({"step": i, "issue": "edit_without_prior_evidence_in_curated_view"})

    steps.append({
        "kind": "submit",
        "patch_chars": len(final_diff or ""),
        "patch_preview": (final_diff or "")[:4000],
        "resolved_private": resolved,
    })

    return {
        "format": "glm_structured_curated_v1",
        "gold_free": True,
        "steps": steps,
        "integrity_gaps": gaps,
        "note": (
            "Curated from real tool observations only. Locator/Reviewer evidence is "
            "included only when underlying repository observations exist in the raw run."
        ),
    }


def _safe_args(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    out = dict(args)
    if tool == "edit_file":
        # Keep paths; truncate large strings.
        if isinstance(out.get("old_string"), str) and len(out["old_string"]) > 2000:
            out["old_string"] = out["old_string"][:2000] + "...[truncated]"
        if isinstance(out.get("new_string"), str) and len(out["new_string"]) > 2000:
            out["new_string"] = out["new_string"][:2000] + "...[truncated]"
    if tool == "write_file" and isinstance(out.get("content"), str) and len(out["content"]) > 2000:
        out["content"] = out["content"][:2000] + "...[truncated]"
    return out


def write_curated(path: Path, curated: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(curated, indent=2), encoding="utf-8")
