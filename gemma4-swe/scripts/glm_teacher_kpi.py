#!/usr/bin/env python3
"""Teacher KPIs with hard blind / feedback / oracle separation.

Primary decision numbers:
  1) solve@blind_attempt1
  2) incremental solve from blind_attempt2
  3) forensic recovery rate
  4) total blind-or-feedback solve rate
  5) oracle failure-label distribution
  6) repeated-RCA-error / repeated-patch-error rates
  7) blind edit→hidden-pass vs ~32.7% baseline

sweep_complete is inventory only — never a train signal.
Only dataset_class=blind_independent is auto SFT-eligible.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "results" / "glm53_nim_teacher_v2"


def _el(att: Path, meta: dict) -> dict:
    elp = att / "eligibility.json"
    if elp.is_file():
        return json.loads(elp.read_text(encoding="utf-8"))
    return meta.get("eligibility") or {}


def _has_edit(p: Path) -> bool:
    return p.is_file() and p.stat().st_size > 10


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DEFAULT))
    args = ap.parse_args()
    root = Path(args.root)

    attempts_edit = 0
    attempts_blind_pass = 0
    contracts = 0
    solution_eligible_n = 0
    sweep_complete_only = 0

    tasks_total = 0
    solve_at_1 = 0
    solve_at_2_incremental = 0
    forensic_recovery_ok = 0
    forensic_recovery_tried = 0
    blind_or_feedback_ok = 0
    escalation_complete_n = 0
    repeated_rca = 0
    repeated_patch = 0
    primary_labels: Counter[str] = Counter()
    offline_labels: Counter[str] = Counter()

    blind_solved: list[str] = []
    feedback_solved: list[str] = []

    for tid_dir in sorted(root.iterdir()):
        if not tid_dir.is_dir() or tid_dir.name.startswith("_"):
            continue
        tasks_total += 1
        task_json = {}
        tj = tid_dir / "task.json"
        if tj.is_file():
            try:
                task_json = json.loads(tj.read_text(encoding="utf-8"))
            except Exception:
                task_json = {}

        indep_attempts: list[tuple[int, dict, dict]] = []
        feedback_ok = False
        blind_ok = False

        for att in sorted(
            tid_dir.glob("attempt_*"),
            key=lambda p: int(p.name.split("_")[1]),
        ):
            mp = att / "metadata.json"
            if not mp.is_file():
                continue
            meta = json.loads(mp.read_text(encoding="utf-8"))
            el = _el(att, meta)
            m = meta.get("metrics") or {}
            reached = bool(m.get("reached_edit")) or _has_edit(
                att / "blind_final.diff"
            ) or _has_edit(att / "final.diff")
            if (att / "patch_contract.json").is_file() or m.get("had_patch_contract"):
                contracts += 1

            mode = meta.get("mode") or ""
            dclass = el.get("dataset_class") or mode or "blind_independent"
            is_feedback = (
                mode == "blind_feedback_recovery"
                or dclass == "blind_feedback_assisted"
                or bool(el.get("blind_feedback_resolved"))
            )
            is_indep = (not is_feedback) and dclass != "oracle_assisted"

            if el.get("solution_eligible"):
                solution_eligible_n += 1
            if el.get("sweep_complete") and not el.get("solution_eligible"):
                sweep_complete_only += 1

            if is_indep:
                n = int(meta.get("attempt") or att.name.split("_")[1])
                indep_attempts.append((n, el, meta))
                if reached:
                    attempts_edit += 1
                    if el.get("blind_resolved") and not el.get("oracle_exposed"):
                        attempts_blind_pass += 1
                if el.get("blind_resolved") and not el.get("oracle_exposed"):
                    blind_ok = True

            if is_feedback:
                forensic_recovery_tried += 1
                if el.get("blind_feedback_resolved"):
                    forensic_recovery_ok += 1
                    feedback_ok = True

            og = att / "offline_gold_classification.json"
            if og.is_file() and not el.get("blind_resolved"):
                lab = json.loads(og.read_text(encoding="utf-8")).get("label")
                if lab:
                    offline_labels[lab] += 1

        # solve@1 / incremental@2 from ordered independent attempts
        indep_attempts.sort(key=lambda x: x[0])
        if indep_attempts:
            e1 = indep_attempts[0][1]
            if e1.get("blind_resolved"):
                solve_at_1 += 1
            elif len(indep_attempts) >= 2 and indep_attempts[1][1].get("blind_resolved"):
                solve_at_2_incremental += 1

        if (tid_dir / "forensic_review" / "forensic_review.json").is_file():
            # Count forensic as tried even if recovery not finished yet.
            if forensic_recovery_tried == 0 or not any(
                (tid_dir / f"attempt_{n}").is_dir()
                for n in range(1, 20)
            ):
                pass

        post = tid_dir / "oracle_postmortem.json"
        if post.is_file():
            escalation_complete_n += 1
            try:
                pm = json.loads(post.read_text(encoding="utf-8"))
                if pm.get("primary_failure"):
                    primary_labels[str(pm["primary_failure"])] += 1
                if pm.get("repeated_rca_error"):
                    repeated_rca += 1
                if pm.get("repeated_patch_error"):
                    repeated_patch += 1
            except Exception:
                pass
        elif task_json.get("escalation_complete"):
            escalation_complete_n += 1

        if blind_ok or task_json.get("solved_attempt"):
            blind_solved.append(tid_dir.name)
            blind_or_feedback_ok += 1
        elif feedback_ok or task_json.get("blind_feedback_resolved_attempt"):
            feedback_solved.append(tid_dir.name)
            blind_or_feedback_ok += 1

    # Forensic tried: tasks with forensic_review dir or recovery attempt
    forensic_tasks = 0
    for tid_dir in root.iterdir():
        if not tid_dir.is_dir() or tid_dir.name.startswith("_"):
            continue
        if (tid_dir / "forensic_review" / "forensic_review.json").is_file():
            forensic_tasks += 1
    if forensic_tasks > forensic_recovery_tried:
        # Prefer task-level forensic count for rate denominator when recovery
        # attempts lag forensic writes.
        pass
    forensic_denom = max(forensic_recovery_tried, forensic_tasks)

    rate = round(attempts_blind_pass / attempts_edit, 4) if attempts_edit else None
    report = {
        "root": str(root),
        "BLIND": {
            "solve_at_blind_attempt1": solve_at_1,
            "incremental_solve_from_blind_attempt2": solve_at_2_incremental,
            "tasks_blind_independent_solved": len(set(blind_solved)),
            "blind_solved_tasks": sorted(set(blind_solved)),
            "attempts_reached_edit": attempts_edit,
            "attempts_blind_hidden_pass": attempts_blind_pass,
            "edit_to_blind_hidden_pass_rate": rate,
            "baseline_compare": 0.327,
            "attempts_with_patch_contract": contracts,
            "solution_eligible_attempts": solution_eligible_n,
        },
        "FORENSIC": {
            "forensic_tasks": forensic_tasks,
            "recovery_attempts": forensic_recovery_tried,
            "forensic_recovery_successes": forensic_recovery_ok,
            "forensic_recovery_rate": (
                round(forensic_recovery_ok / forensic_denom, 4)
                if forensic_denom
                else None
            ),
            "feedback_assisted_solved_tasks": sorted(set(feedback_solved)),
        },
        "COMBINED": {
            "total_blind_or_feedback_solved": blind_or_feedback_ok,
            "total_blind_or_feedback_solve_rate": (
                round(blind_or_feedback_ok / tasks_total, 4) if tasks_total else None
            ),
            "tasks_scanned": tasks_total,
        },
        "ORACLE_POSTMORTEM": {
            "escalation_complete_tasks": escalation_complete_n,
            "primary_failure_distribution": dict(primary_labels.most_common()),
            "repeated_rca_error_tasks": repeated_rca,
            "repeated_patch_error_tasks": repeated_patch,
            "repeated_rca_error_rate": (
                round(repeated_rca / escalation_complete_n, 4)
                if escalation_complete_n
                else None
            ),
            "repeated_patch_error_rate": (
                round(repeated_patch / escalation_complete_n, 4)
                if escalation_complete_n
                else None
            ),
        },
        "INVENTORY": {
            "note": "sweep_complete ≠ train-eligible; only blind_independent is pristine SFT",
            "sweep_complete_but_not_solution_eligible": sweep_complete_only,
        },
        "offline_failure_labels": dict(offline_labels.most_common()),
        "decision_gate": {
            "note": "No further scaffolding until these rates stabilize",
            "primary_kpi": "BLIND.edit_to_blind_hidden_pass_rate vs 0.327",
            "escalation_kpis": [
                "solve_at_blind_attempt1",
                "incremental_solve_from_blind_attempt2",
                "forensic_recovery_rate",
                "total_blind_or_feedback_solve_rate",
                "primary_failure_distribution",
            ],
        },
    }
    out = root / "teacher_kpi.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
