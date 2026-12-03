"""LOCAL oracle postmortem after blind+forensic recovery all fail.

Gold / test_patch may be inspected HERE for diagnostics only.
Nothing from this module is written into blind trajectories, solution_eligible
data, curated blind SFT, or later blind attempts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .classify import classify_attempt
from .evaluate import private_evaluate

PRIMARY_LABELS = (
    "LOCALIZATION",
    "RCA_SEMANTICS",
    "WRONG_ABSTRACTION",
    "PATCH_IMPLEMENTATION",
    "INCOMPLETE_FIX",
    "MISSED_EDGE_CASE",
    "COMPATIBILITY",
    "TEST_SELECTION",
    "REVIEW_FAILURE",
    "OTHER",
)


def _diff_files(diff: str) -> list[str]:
    files = []
    for line in (diff or "").splitlines():
        if line.startswith("diff --git ") and " b/" in line:
            files.append(line.split(" b/", 1)[1].strip())
    return files


def _norm(p: str) -> str:
    return (p or "").replace("\\", "/").lstrip("./")


def _token_set(text: str) -> set[str]:
    return {t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text or "")}


def _similarity(a: str, b: str) -> float:
    sa, sb = _token_set(a), _token_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def _map_classify_label(label: str) -> str:
    lab = (label or "").upper()
    mapping = {
        "LOCALIZATION_FAILURE": "LOCALIZATION",
        "MISSED_PRIMARY_FILE": "LOCALIZATION",
        "WRONG_ABSTRACTION_LAYER": "WRONG_ABSTRACTION",
        "MISSED_SECOND_FILE": "INCOMPLETE_FIX",
        "CORRECT_CONCEPT_INCOMPLETE_IMPL": "INCOMPLETE_FIX",
        "SEMANTIC_MISMATCH": "RCA_SEMANTICS",
        "ROOT_CAUSE_FAILURE": "RCA_SEMANTICS",
        "NO_PATCH_CONTRACT": "RCA_SEMANTICS",
        "TOOL_LOOP": "OTHER",
        "TIMEOUT": "OTHER",
        "PATCH_NOISE": "PATCH_IMPLEMENTATION",
        "WRONG_FIX": "PATCH_IMPLEMENTATION",
    }
    return mapping.get(lab, "OTHER" if lab else "OTHER")


def _load_bundle(attempt_dir: Path) -> dict[str, Any]:
    from .forensic import load_attempt_bundle

    return load_attempt_bundle(attempt_dir)


def run_oracle_postmortem(
    *,
    task: dict[str, Any],
    attempt_dirs: list[Path],
    forensic: dict[str, Any] | None,
    out_dir: Path,
) -> dict[str, Any]:
    """Compare all failed blind/recovery attempts to gold. Local only."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_diff = task.get("patch") or ""
    test_patch = task.get("test_patch") or ""
    bundles = [_load_bundle(Path(p)) for p in attempt_dirs]

    # Reference still resolves?
    ref = private_evaluate(task, gold_diff, out_dir / "hidden_eval_reference")
    reference_resolved = bool(ref.get("resolved"))

    gold_files = [_norm(f) for f in _diff_files(gold_diff)]
    gold_set = set(gold_files)

    per_attempt: list[dict[str, Any]] = []
    labels: list[str] = []
    for b in bundles:
        teacher = b.get("diff") or ""
        teacher_files = [_norm(f) for f in _diff_files(teacher)]
        clf = classify_attempt(
            teacher_diff=teacher,
            gold_diff=gold_diff,
            resolved=False,
            status=str(b.get("status") or "completed"),
            stagnation_stops=0,
            files_read=list(b.get("files_read") or []),
            edits=list(b.get("edits") or []),
            patch_contract=b.get("patch_contract"),
        )
        primary = _map_classify_label(str(clf.get("label") or ""))
        labels.append(primary)
        files_read_n = {_norm(f) for f in (b.get("files_read") or [])}
        loc_ok = bool(gold_set & files_read_n) or bool(gold_set & set(teacher_files))
        target_ok = bool(gold_set & set(teacher_files))
        sim = _similarity(teacher, gold_diff)
        rca = b.get("rca") or {}
        rca_text = " ".join(
            str(rca.get(k) or "")
            for k in ("root_cause", "candidate_fix", "expected_behavior")
        )
        gold_tok = _token_set(gold_diff)
        rca_ok = bool(rca_text) and (
            _similarity(rca_text, gold_diff) >= 0.12
            or bool(_token_set(rca_text) & gold_tok)
        )
        direction_ok = sim >= 0.25 and target_ok
        per_attempt.append({
            "attempt": b.get("attempt"),
            "dataset_class": b.get("dataset_class"),
            "classify_label": clf.get("label"),
            "primary_failure": primary,
            "teacher_files": teacher_files,
            "localization_correct": loc_ok,
            "target_file_correct": target_ok,
            "rca_substantially_correct": rca_ok,
            "patch_direction_correct": direction_ok,
            "similarity_to_gold": round(sim, 3),
            "review_verdict": b.get("review_verdict"),
            "review_issues": b.get("review_issues"),
        })

    # Earliest important divergence: first attempt where localization fails,
    # else first where RCA fails, else first where patch incomplete.
    earliest = "unknown"
    for row in per_attempt:
        if not row["localization_correct"]:
            earliest = f"attempt {row['attempt']}: localization diverged"
            break
        if not row["rca_substantially_correct"]:
            earliest = f"attempt {row['attempt']}: RCA semantics diverged"
            break
        if not row["target_file_correct"]:
            earliest = f"attempt {row['attempt']}: wrong target file/symbol"
            break
        if not row["patch_direction_correct"]:
            earliest = f"attempt {row['attempt']}: patch direction/impl diverged"
            break
    else:
        if per_attempt:
            earliest = (
                f"attempt {per_attempt[-1]['attempt']}: late-stage incomplete "
                "fix / missed edge case vs gold"
            )

    # Majority / last-attempt primary label.
    primary = labels[-1] if labels else "OTHER"
    if labels:
        # Prefer most severe early failure across attempts.
        for cand in (
            "LOCALIZATION",
            "RCA_SEMANTICS",
            "WRONG_ABSTRACTION",
            "INCOMPLETE_FIX",
            "MISSED_EDGE_CASE",
            "PATCH_IMPLEMENTATION",
            "COMPATIBILITY",
            "TEST_SELECTION",
            "REVIEW_FAILURE",
        ):
            if cand in labels:
                primary = cand
                break

    # Repeated error rates across the three attempts.
    rca_flags = [bool(r.get("rca_substantially_correct") is False) for r in per_attempt]
    patch_flags = [
        bool(
            r.get("localization_correct")
            and r.get("target_file_correct")
            and not r.get("patch_direction_correct")
        )
        for r in per_attempt
    ]
    repeated_rca = sum(rca_flags) >= 2
    repeated_patch = sum(patch_flags) >= 2

    # Forensic quality: did recovery change files toward gold?
    forensic_helped = False
    if len(per_attempt) >= 3:
        forensic_helped = (
            per_attempt[-1]["similarity_to_gold"]
            > max(r["similarity_to_gold"] for r in per_attempt[:-1]) + 0.05
        )

    missed_req = ""
    if gold_set:
        last_files = set(per_attempt[-1]["teacher_files"]) if per_attempt else set()
        missed = sorted(gold_set - last_files)
        if missed:
            missed_req = f"missed gold file(s)/region: {missed}"
        elif per_attempt and per_attempt[-1]["similarity_to_gold"] < 0.4:
            missed_req = (
                "touched overlapping files but semantic hunks diverge from gold"
            )
        else:
            missed_req = "likely missed edge-case / compatibility semantics in gold"

    review_fail_reason = (
        "Reviewer/counterexamples either accepted a superficial fix or only "
        "checked cases already covered by visible tests; hidden requirements "
        "were not distinguished."
    )

    scaffold_vs_model = (
        "stronger_model_capability"
        if primary in {"RCA_SEMANTICS", "MISSED_EDGE_CASE", "COMPATIBILITY"}
        else "better_scaffolding"
        if primary in {"LOCALIZATION", "TEST_SELECTION", "REVIEW_FAILURE", "INCOMPLETE_FIX"}
        else "mixed_or_unclear"
    )

    postmortem = {
        "oracle_exposed": True,
        "oracle_mode": "local_postmortem_no_external_api",
        "gold_transmitted_to_external_api": False,
        "purpose": "diagnostic_only_not_training_data",
        "reference_resolved": reference_resolved,
        "gold_files": gold_files,
        "test_patch_present": bool((test_patch or "").strip()),
        "test_patch_chars": len(test_patch or ""),
        # Do NOT embed full test_patch body into anything that could leak to NIM.
        "n_attempts_analyzed": len(bundles),
        "per_attempt": per_attempt,
        "earliest_important_divergence": earliest,
        "primary_failure": primary if primary in PRIMARY_LABELS else "OTHER",
        "localization_correct": all(
            r["localization_correct"] for r in per_attempt
        ) if per_attempt else False,
        "rca_substantially_correct": any(
            r["rca_substantially_correct"] for r in per_attempt
        ),
        "target_file_or_symbol_correct": any(
            r["target_file_correct"] for r in per_attempt
        ),
        "patch_direction_correct": any(
            r["patch_direction_correct"] for r in per_attempt
        ),
        "semantic_requirement_missed": missed_req,
        "why_reviewer_failed": review_fail_reason,
        "forensic_present": bool(forensic),
        "forensic_moved_toward_gold": forensic_helped,
        "forensic_hypothesis": (forensic or {}).get("failure_hypothesis"),
        "repeated_rca_error": repeated_rca,
        "repeated_patch_error": repeated_patch,
        "recoverable_via": scaffold_vs_model,
        "note": (
            "Gold/test_patch inspected locally only. Do not insert into blind "
            "trajectories, solution_eligible data, curated blind SFT, or later "
            "blind attempts."
        ),
    }
    (out_dir / "oracle_postmortem.json").write_text(
        json.dumps(postmortem, indent=2), encoding="utf-8"
    )
    return postmortem
