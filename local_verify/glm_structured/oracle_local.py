"""LOCAL-only oracle analysis after a blind failure.

Gold / competition patches NEVER leave this machine and are NEVER sent to
external teacher APIs (NVIDIA NIM, etc.). Analysis stays on disk for
scaffold analytics only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .classify import classify_attempt
from .evaluate import private_evaluate


def _diff_files(diff: str) -> list[str]:
    files = []
    for line in (diff or "").splitlines():
        if line.startswith("diff --git ") and " b/" in line:
            files.append(line.split(" b/", 1)[1].strip())
    return files


def _hunk_count(diff: str) -> int:
    return sum(1 for line in (diff or "").splitlines() if line.startswith("@@"))


def local_oracle_analysis(
    *,
    task: dict[str, Any],
    blind_diff: str,
    attempt_dir: Path,
    gold_label_blind: dict[str, Any],
    files_read: list[str],
    edits: list[str],
    patch_contract: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare blind patch to gold locally; verify gold still resolves.

    Returns an analysis dict. Sets oracle_exposed=True conceptually for any
    consumer — callers must hard-taint downstream artifacts.
    """
    gold_diff = task.get("patch") or ""
    attempt_dir = Path(attempt_dir)
    attempt_dir.mkdir(parents=True, exist_ok=True)

    # Confirm reference patch still passes private eval (local Docker only).
    ref_report = private_evaluate(
        task, gold_diff, attempt_dir / "hidden_eval_reference"
    )
    reference_resolved = bool(ref_report.get("resolved"))

    analysis = {
        "oracle_exposed": True,
        "oracle_mode": "local_only_no_external_api",
        "gold_transmitted_to_external_api": False,
        "blind_label": gold_label_blind.get("label"),
        "blind_details": gold_label_blind.get("details"),
        "gold_files": _diff_files(gold_diff),
        "teacher_files": _diff_files(blind_diff),
        "gold_hunks": _hunk_count(gold_diff),
        "teacher_hunks": _hunk_count(blind_diff),
        "files_read": files_read,
        "edits": edits,
        "had_patch_contract": bool(patch_contract),
        "reference_resolved": reference_resolved,
        "reference_eval": {
            k: ref_report.get(k)
            for k in (
                "resolved", "pytest_exit_code", "junit",
                "required_missing", "required_not_passed", "error",
            )
        },
        # High-level missing-file signal (paths only; still competition-derived —
        # kept LOCAL, never forwarded to external APIs).
        "missed_gold_files": sorted(
            set(_diff_files(gold_diff)) - set(_diff_files(blind_diff))
        ),
        "extra_teacher_files": sorted(
            set(_diff_files(blind_diff)) - set(_diff_files(gold_diff))
        ),
        "note": (
            "Gold stayed local. No gold patch/body was sent to NIM or any "
            "external teacher. Use for analytics + optional later local-model "
            "oracle rescue only after organizer clarification."
        ),
    }
    # Re-run classify for consistency (gold local).
    analysis["classification"] = classify_attempt(
        teacher_diff=blind_diff,
        gold_diff=gold_diff,
        resolved=False,
        status="completed",
        stagnation_stops=0,
        files_read=files_read,
        edits=edits,
        patch_contract=patch_contract,
    )
    (attempt_dir / "oracle_local_analysis.json").write_text(
        json.dumps(analysis, indent=2), encoding="utf-8"
    )
    return analysis


def taint_events(raw_events: list[dict[str, Any]], from_index: int) -> None:
    """Mark every event at/after gold exposure as oracle_exposed."""
    for i, ev in enumerate(raw_events):
        if i >= from_index:
            ev["oracle_exposed"] = True


def split_blind_events(
    raw_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Events safe for blind curated trajectories (pre-exposure only)."""
    out = []
    for ev in raw_events:
        if ev.get("oracle_exposed"):
            break
        if ev.get("type") in {"private_eval_oracle", "oracle_local_analysis"}:
            break
        if ev.get("phase") in {"oracle_repair", "blind_replay_after_oracle"}:
            # replay is separate; don't mix into original blind curated
            if ev.get("phase") == "blind_replay_after_oracle":
                continue
            break
        out.append(ev)
    return out
