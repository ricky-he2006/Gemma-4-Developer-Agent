"""Offline gold comparison for scaffold improvement — NEVER fed back into the same attempt."""

from __future__ import annotations

import re
from typing import Any


def classify_attempt(
    *,
    teacher_diff: str,
    gold_diff: str,
    resolved: bool,
    status: str,
    stagnation_stops: int,
    files_read: list[str],
    edits: list[str],
    patch_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify failure/success characteristics using gold only AFTER the attempt ends.

    Labels are chosen to answer: is the bottleneck RCA or patch construction?
    """
    base = {"gold_used_only_offline": True, "had_edit": bool(edits or (teacher_diff or "").strip()),
            "had_contract": bool(patch_contract)}

    if resolved:
        return {**base, "label": "SUCCESS", "details": "Private evaluator resolved."}

    if status in {"timeout", "stagnation"} and not (teacher_diff or "").strip():
        return {
            **base,
            "label": "TOOL_LOOP" if status == "stagnation" else "TIMEOUT",
            "details": f"status={status} stagnation_stops={stagnation_stops}",
        }

    gold_files = _diff_files(gold_diff)
    teacher_files = _diff_files(teacher_diff)
    files_read_n = {_norm(f) for f in files_read}
    gold_n = {_norm(f) for f in gold_files}
    teacher_n = {_norm(f) for f in teacher_files}

    if not (teacher_diff or "").strip():
        if gold_n and not (gold_n & files_read_n) and not any(
            any(g.endswith(r) or r.endswith(g) for r in files_read_n) for g in gold_n
        ):
            return {
                **base,
                "label": "LOCALIZATION_FAILURE",
                "details": f"gold files {gold_files} never read; no teacher diff",
                "gold_files": gold_files,
            }
        if not patch_contract:
            return {
                **base,
                "label": "NO_PATCH_CONTRACT",
                "details": "never committed a patch contract / never edited",
                "gold_files": gold_files,
            }
        return {
            **base,
            "label": "ROOT_CAUSE_FAILURE",
            "details": "contract or reads present but produced no patch",
            "gold_files": gold_files,
        }

    # Has a patch but private eval failed.
    overlap = teacher_n & gold_n
    if gold_n and teacher_n and not overlap:
        # Wrong file — or wrong abstraction if same top-level package.
        same_pkg = _same_package(teacher_files, gold_files)
        return {
            **base,
            "label": "WRONG_ABSTRACTION_LAYER" if same_pkg else "MISSED_PRIMARY_FILE",
            "details": f"teacher={teacher_files} gold={gold_files}",
            "gold_files": gold_files,
            "teacher_files": teacher_files,
        }

    if gold_n - teacher_n and overlap:
        return {
            **base,
            "label": "MISSED_SECOND_FILE",
            "details": f"touched {sorted(overlap)} but missed {sorted(gold_n - teacher_n)}",
            "gold_files": gold_files,
            "teacher_files": teacher_files,
        }

    if overlap:
        sim = _similarity(teacher_diff, gold_diff)
        if sim >= 0.55:
            return {
                **base,
                "label": "CORRECT_CONCEPT_INCOMPLETE_IMPL",
                "details": f"high token overlap with gold ({sim:.2f}) but unresolved",
                "gold_files": gold_files,
                "teacher_files": teacher_files,
                "similarity": round(sim, 3),
            }
        if sim >= 0.30:
            return {
                **base,
                "label": "CORRECT_LOCALIZATION_WRONG_SEMANTICS",
                "details": f"same files, moderate similarity ({sim:.2f})",
                "gold_files": gold_files,
                "teacher_files": teacher_files,
                "similarity": round(sim, 3),
            }
        return {
            **base,
            "label": "CORRECT_FILE_WRONG_LOGIC",
            "details": f"same files, low similarity ({sim:.2f})",
            "gold_files": gold_files,
            "teacher_files": teacher_files,
            "similarity": round(sim, 3),
        }

    if edits and not (teacher_diff or "").strip():
        return {
            **base,
            "label": "TEST_SELECTION_FAILURE",
            "details": "edits recorded but empty final diff (possibly reverted)",
        }

    return {
        **base,
        "label": "ROOT_CAUSE_FAILURE",
        "details": "unresolved with inconclusive gold overlap",
        "gold_files": gold_files,
        "teacher_files": teacher_files,
    }


def _norm(p: str) -> str:
    p = (p or "").replace("\\", "/")
    for prefix in ("/workspace/", "a/", "b/"):
        if p.startswith(prefix):
            p = p[len(prefix):]
    return p


def _diff_files(diff: str) -> list[str]:
    files = []
    for line in (diff or "").splitlines():
        if line.startswith("diff --git ") and " b/" in line:
            files.append(line.split(" b/", 1)[1].strip())
    return files


def _same_package(a: list[str], b: list[str]) -> bool:
    def top(paths: list[str]) -> set[str]:
        out = set()
        for p in paths:
            parts = _norm(p).split("/")
            if parts:
                out.add(parts[0])
        return out
    return bool(top(a) & top(b))


def _similarity(a: str, b: str) -> float:
    def tokens(d: str) -> set[str]:
        return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", d))
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, min(len(ta), len(tb)))


def _roughly_similar(a: str, b: str) -> bool:
    return _similarity(a, b) > 0.35
