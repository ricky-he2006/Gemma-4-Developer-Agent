"""Structured NIM teacher orchestrator (v4 scaffold + escalation policy).

Per-attempt modes:
  blind_independent — ordinary gold-blind solve (pristine SFT if resolved)
  blind_feedback_recovery — one recovery using blind forensic analysis
    (dataset_class=blind_feedback_assisted; NEVER auto-mixed into pristine SFT)

Task-level escalation (owned by the pilot, not this function):
  independent×2 → forensic reviewer → one recovery → local oracle postmortem

Oracle machinery remains implemented but is OFF during independent attempts.
Postmortem runs only after the full blind+forensic chain fails (pilot).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .classify import classify_attempt
from .curator import curate_trajectory, write_curated
from .evaluate import private_evaluate
from .loop import run_tool_loop, _extract_json
from .nim import NimClient
from .repo_map import (
    build_repo_map_from_snapshot,
    format_repo_map_for_prompt,
    path_evidence_class,
)
from .eligibility import (
    DATASET_BLIND_FEEDBACK,
    DATASET_BLIND_INDEPENDENT,
    assert_eligibility_invariants,
    build_eligibility,
)
from .oracle_local import local_oracle_analysis, split_blind_events, taint_events
from .roles import (
    LOCATOR_SYSTEM, RCA_SYSTEM, SOLVER_SYSTEM, REVIEWER_SYSTEM, REPAIR_SYSTEM,
    ORACLE_REPAIR_SYSTEM,
    locator_user, rca_user, solver_user, reviewer_user, repair_user,
    oracle_repair_user, recovery_solver_user,
)
from .patch_contract import format_contract
from .sandbox import Sandbox, snapshot_for_task as snap_path
from .stagnation import StagnationDetector
from .task_state import TaskState
from .tools import READ_TOOLS, SOLVER_TOOLS

ROOT = Path(__file__).resolve().parents[2]


# Pilot budgets (configurable).
DEFAULT_BUDGETS = {
    "locator_calls": 10,
    "rca_calls": 8,
    "solver_calls": 40,
    "repair_calls": 12,
    "hard_api_ceiling": 90,
    "hard_wall_minutes": 110,
    "max_attempts": 2,
    "independent_blind_attempts": 2,
    # Deferred: oracle/postmortem owned by escalation after 2 blinds + recovery.
    "oracle_local_analysis": 0,
    # External gold→NIM oracle machinery: implemented, DEFAULT OFF (rules).
    "allow_external_gold_oracle": 0,
    "oracle_repair_calls": 16,
    # Replaced by blind forensic recovery; keep flag for legacy, default OFF.
    "blind_replay_after_oracle": 0,
    "blind_replay_calls": 24,
}


def run_attempt(
    task: dict,
    attempt: int,
    results_root: Path,
    *,
    budgets: dict[str, int] | None = None,
    proxy_logdir: Path | None = None,
    mode: str = "blind_independent",
    forensic_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    budgets = {**DEFAULT_BUDGETS, **(budgets or {})}
    if mode == "blind_independent":
        # Never auto-oracle / replay on pristine independent attempts.
        budgets["oracle_local_analysis"] = 0
        budgets["blind_replay_after_oracle"] = 0
        budgets["allow_external_gold_oracle"] = 0
    elif mode == "blind_feedback_recovery":
        budgets["oracle_local_analysis"] = 0
        budgets["blind_replay_after_oracle"] = 0
        budgets["allow_external_gold_oracle"] = 0
    task_id = task["instance_id"]
    attempt_dir = Path(results_root) / task_id / f"attempt_{attempt}"
    attempt_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    wall_deadline = started + float(budgets["hard_wall_minutes"]) * 60.0
    raw_events: list[dict[str, Any]] = []
    metrics = {
        "api_calls": 0,
        "tool_calls": 0,
        "files_read": [],
        "pytests": 0,
        "repairs": 0,
        "compactions": 0,  # state refresh injections counted as soft compaction recovery
        "stagnation_events": 0,
        "phases": {},
    }

    # --- deterministic repo map (no LLM, no gold) ---
    snap = snap_path(task)
    repo_map = build_repo_map_from_snapshot(snap, task.get("problem_statement") or "")
    (attempt_dir / "repo_map.json").write_text(json.dumps(repo_map, indent=2), encoding="utf-8")
    repo_map_text = format_repo_map_for_prompt(repo_map)

    state = TaskState(problem=task.get("problem_statement") or "")
    state.phase = "mapped"
    if mode == "blind_feedback_recovery" and forensic_analysis:
        state.next_objective = (
            "Recovery from blind forensic analysis — avoid shared wrong assumptions."
        )
        (attempt_dir / "forensic_analysis.json").write_text(
            json.dumps(forensic_analysis, indent=2), encoding="utf-8"
        )
    else:
        state.next_objective = "Localize likely files/symbols from the issue + repo map."
    state.save(attempt_dir / "task_state.json")

    client = NimClient(log_path=attempt_dir / "api_calls.jsonl")
    stagnation = StagnationDetector()
    locator: dict[str, Any] = {}
    rca: dict[str, Any] = {}
    review: dict[str, Any] = {}
    final_diff = ""
    submitted = False
    status = "running"
    phase_status = {}
    blind_diff = ""
    blind_replay_diff = ""
    blind_resolved = False
    ordinary_blind_resolved = False
    blind_feedback_resolved = False
    oracle_resolved = False
    reference_resolved = False
    oracle_exposed = False
    blind_replay_resolved = False
    gold_sent_external = False
    hidden: dict[str, Any] = {"resolved": False}
    gold_label_blind: dict[str, Any] = {
        "label": "NOT_RUN",
        "gold_used_only_offline": True,
    }

    try:
        with Sandbox(task, attempt_dir) as sandbox:
            # -------- LOCATOR --------
            if time.time() < wall_deadline and client.calls < budgets["hard_api_ceiling"]:
                loc = run_tool_loop(
                    client=client, sandbox=sandbox, state=state, stagnation=stagnation,
                    system=LOCATOR_SYSTEM,
                    user=locator_user(state.problem, repo_map_text, state.format_block()),
                    tools=READ_TOOLS, allow_edit=False,
                    max_calls=min(budgets["locator_calls"], budgets["hard_api_ceiling"] - client.calls),
                    reasoning_effort="high", phase="locator",
                    wall_deadline=wall_deadline, raw_events=raw_events,
                )
                phase_status["locator"] = loc["status"]
                locator = loc.get("result") or _heuristic_locator(repo_map)
                locator = _normalize_locator_evidence(locator)
                raw_events.append({"type": "phase_result", "phase": "locator", "result": locator})
                state.merge_locator(locator)
                state.save(attempt_dir / "task_state.json")
                metrics["phases"]["locator"] = loc

                # Extra short locator pass if only docs/example evidence so far.
                if (
                    not _implementation_evidence_ok(locator)
                    and time.time() < wall_deadline
                    and client.calls < budgets["hard_api_ceiling"]
                ):
                    cont = run_tool_loop(
                        client=client, sandbox=sandbox, state=state, stagnation=stagnation,
                        system=LOCATOR_SYSTEM,
                        user=(
                            locator_user(state.problem, repo_map_text, state.format_block())
                            + "\n\nPRIOR LOCATOR RESULT (insufficient):\n"
                            + json.dumps(locator, indent=2)[:4000]
                            + "\n\nimplementation_evidence_established is false / docs-heavy.\n"
                            "Continue: search and READ package source files only "
                            "(not docs_src). Then finish with updated evidence_by_class."
                        ),
                        tools=READ_TOOLS, allow_edit=False,
                        max_calls=min(6, budgets["hard_api_ceiling"] - client.calls),
                        reasoning_effort="high", phase="locator_continue",
                        wall_deadline=wall_deadline, raw_events=raw_events,
                    )
                    phase_status["locator_continue"] = cont["status"]
                    if cont.get("result"):
                        locator = _normalize_locator_evidence(cont["result"])
                        raw_events.append({
                            "type": "phase_result",
                            "phase": "locator_continue",
                            "result": locator,
                        })
                        state.merge_locator(locator)
                        state.save(attempt_dir / "task_state.json")
                    metrics["phases"]["locator_continue"] = cont

            # -------- ROOT CAUSE --------
            if time.time() < wall_deadline and client.calls < budgets["hard_api_ceiling"]:
                if mode == "blind_feedback_recovery" and forensic_analysis:
                    # Seed RCA from forensic (still gold-blind); short confirming loop.
                    seeded = {
                        "root_cause": forensic_analysis.get("new_root_cause")
                        or forensic_analysis.get("failure_hypothesis")
                        or "forensic-derived root cause",
                        "evidence": list(forensic_analysis.get("evidence") or [])[:8],
                        "expected_behavior": "",
                        "current_behavior": "",
                        "candidate_fix": forensic_analysis.get(
                            "recommended_patch_strategy"
                        )
                        or "",
                        "files_to_modify": state.likely_relevant_files[:5],
                        "forensic_distinguishing_cases": forensic_analysis.get(
                            "distinguishing_cases"
                        )
                        or [],
                        "avoid_assumptions": forensic_analysis.get(
                            "shared_wrong_assumptions"
                        )
                        or [],
                    }
                    state.merge_rca(seeded)
                    rca_loop = run_tool_loop(
                        client=client, sandbox=sandbox, state=state,
                        stagnation=stagnation,
                        system=RCA_SYSTEM,
                        user=(
                            rca_user(
                                state.problem, repo_map_text,
                                state.format_block(), locator,
                            )
                            + "\n\nBLIND FORENSIC SEED (no gold):\n"
                            + json.dumps(forensic_analysis, indent=2)[:8000]
                            + "\n\nValidate or revise this forensic RCA with evidence. "
                            "Do NOT repeat shared_wrong_assumptions."
                        ),
                        tools=READ_TOOLS, allow_edit=False,
                        max_calls=min(
                            budgets["rca_calls"],
                            budgets["hard_api_ceiling"] - client.calls,
                        ),
                        reasoning_effort="max", phase="rca",
                        wall_deadline=wall_deadline, raw_events=raw_events,
                        max_completion_tokens=12288,
                    )
                    phase_status["rca"] = rca_loop["status"]
                    rca = rca_loop.get("result") or seeded
                else:
                    rca_loop = run_tool_loop(
                        client=client, sandbox=sandbox, state=state,
                        stagnation=stagnation,
                        system=RCA_SYSTEM,
                        user=rca_user(
                            state.problem, repo_map_text,
                            state.format_block(), locator,
                        ),
                        tools=READ_TOOLS, allow_edit=False,
                        max_calls=min(
                            budgets["rca_calls"],
                            budgets["hard_api_ceiling"] - client.calls,
                        ),
                        reasoning_effort="max", phase="rca",
                        wall_deadline=wall_deadline, raw_events=raw_events,
                        max_completion_tokens=12288,
                    )
                    phase_status["rca"] = rca_loop["status"]
                    rca = rca_loop.get("result") or {
                        "root_cause": state.current_hypothesis
                        or "insufficient evidence",
                        "evidence": state.important_evidence[:5],
                        "expected_behavior": "",
                        "current_behavior": "",
                        "candidate_fix": state.current_hypothesis,
                        "files_to_modify": state.likely_relevant_files[:5],
                    }
                rca = _normalize_rca_evidence(rca)
                raw_events.append({"type": "phase_result", "phase": "rca", "result": rca})
                state.merge_rca(rca)
                state.save(attempt_dir / "task_state.json")
                metrics["phases"]["rca"] = rca_loop

                # If RCA still lacks implementation evidence, one short confirm pass.
                if (
                    not _implementation_evidence_ok(rca)
                    and time.time() < wall_deadline
                    and client.calls < budgets["hard_api_ceiling"]
                ):
                    rca2 = run_tool_loop(
                        client=client, sandbox=sandbox, state=state, stagnation=stagnation,
                        system=RCA_SYSTEM,
                        user=(
                            rca_user(
                                state.problem, repo_map_text,
                                state.format_block(), locator,
                            )
                            + "\n\nPRIOR RCA (rejected — no implementation evidence):\n"
                            + json.dumps(rca, indent=2)[:4000]
                            + "\n\nDo NOT commit a clever design from docs_src alone.\n"
                            "Read package source, then finish with implementation evidence."
                        ),
                        tools=READ_TOOLS, allow_edit=False,
                        max_calls=min(6, budgets["hard_api_ceiling"] - client.calls),
                        reasoning_effort="max", phase="rca_continue",
                        wall_deadline=wall_deadline, raw_events=raw_events,
                        max_completion_tokens=12288,
                    )
                    phase_status["rca_continue"] = rca2["status"]
                    if rca2.get("result"):
                        rca = _normalize_rca_evidence(rca2["result"])
                        raw_events.append({
                            "type": "phase_result",
                            "phase": "rca_continue",
                            "result": rca,
                        })
                        state.merge_rca(rca)
                        state.save(attempt_dir / "task_state.json")
                    metrics["phases"]["rca_continue"] = rca2

            # -------- SOLVER --------
            if time.time() < wall_deadline and client.calls < budgets["hard_api_ceiling"]:
                remaining = budgets["hard_api_ceiling"] - client.calls
                if mode == "blind_feedback_recovery" and forensic_analysis:
                    solver_prompt = recovery_solver_user(
                        state.problem, repo_map_text,
                        state.format_block(), forensic_analysis,
                    )
                    solver_phase = "solver_feedback_recovery"
                else:
                    solver_prompt = solver_user(
                        state.problem, repo_map_text, state.format_block(), rca,
                    )
                    solver_phase = "solver"
                sol = run_tool_loop(
                    client=client, sandbox=sandbox, state=state, stagnation=stagnation,
                    system=SOLVER_SYSTEM,
                    user=solver_prompt,
                    tools=SOLVER_TOOLS, allow_edit=True,
                    max_calls=min(budgets["solver_calls"], remaining),
                    reasoning_effort="high", phase=solver_phase,
                    wall_deadline=wall_deadline, raw_events=raw_events,
                    max_completion_tokens=12288,
                )
                phase_status["solver"] = sol["status"]
                metrics["phases"]["solver"] = {
                    "status": sol["status"],
                    "api_calls_used": sol["api_calls_used"],
                    "tool_calls": sol["tool_calls"],
                }
                final_diff = sol.get("submitted_diff")
                if final_diff is None:
                    final_diff = sandbox.diff()
                else:
                    submitted = True
                if sol["status"] == "stagnation":
                    status = "stagnation"
                elif sol["status"] == "timeout":
                    status = "timeout"

            # -------- FRESH REVIEWER (no tools; counterexamples required) --------
            pytest_results = "\n".join(state.tests_run[-8:]) or "(no pytest recorded)"
            if final_diff.strip() and time.time() < wall_deadline and client.calls < budgets["hard_api_ceiling"]:
                # Fresh client context — do not reuse solver message history.
                rev_messages = [
                    {"role": "system", "content": REVIEWER_SYSTEM},
                    {"role": "user", "content": reviewer_user(
                        state.problem,
                        state.format_block(3500) + "\n\n" + format_contract(state.patch_contract),
                        final_diff,
                        pytest_results,
                        contract=state.patch_contract,
                    )},
                ]
                rev = client.chat(
                    rev_messages, tools=None, reasoning_effort="high",
                    max_completion_tokens=6144,
                )
                raw_events.append({
                    "type": "review", "content": rev.get("content"),
                    "usage": rev.get("usage"),
                })
                try:
                    review = json.loads(_extract_json(rev.get("content") or ""))
                except Exception:
                    review = {
                        "verdict": "accept",
                        "confidence": 0.4,
                        "issues": ["reviewer_parse_failure"],
                        "counterexamples": [],
                        "recommended_checks": [],
                        "repair_guidance": [],
                    }
                # Execute safe recommended_checks (real runs only; never invent results).
                check_logs: list[dict[str, Any]] = []
                for cmd in (review.get("recommended_checks") or [])[:5]:
                    cmd_s = str(cmd).strip()
                    if not _safe_check_command(cmd_s):
                        check_logs.append({"command": cmd_s, "skipped": True, "reason": "unsafe"})
                        continue
                    cres = sandbox.exec(cmd_s, timeout=90)
                    check_logs.append({
                        "command": cmd_s,
                        "exit_code": cres.get("exit_code"),
                        "output_preview": (cres.get("output") or "")[:2000],
                    })
                    raw_events.append({
                        "type": "reviewer_check",
                        "command": cmd_s,
                        "exit_code": cres.get("exit_code"),
                        "output_preview": (cres.get("output") or "")[:1500],
                    })
                review["executed_checks"] = check_logs
                if any(
                    c.get("exit_code") not in (0, None) and not c.get("skipped")
                    for c in check_logs
                ):
                    # Force a repair if reviewer-proposed checks failed.
                    if (review.get("verdict") or "").lower() == "accept":
                        review["verdict"] = "repair"
                        review.setdefault("repair_guidance", []).append(
                            "One or more reviewer recommended_checks failed — fix those cases."
                        )
                (attempt_dir / "review.json").write_text(json.dumps(review, indent=2), encoding="utf-8")

                # -------- OPTIONAL ONE REPAIR --------
                if (review.get("verdict") or "").lower() == "repair" and client.calls < budgets["hard_api_ceiling"]:
                    metrics["repairs"] = 1
                    state.phase = "repair"
                    state.needs_failure_explanation = False
                    state.next_objective = "Apply one focused repair from reviewer guidance."
                    state.save(attempt_dir / "task_state.json")
                    remaining = budgets["hard_api_ceiling"] - client.calls
                    rep = run_tool_loop(
                        client=client, sandbox=sandbox, state=state, stagnation=stagnation,
                        system=REPAIR_SYSTEM,
                        user=repair_user(state.problem, state.format_block(), review, final_diff),
                        tools=SOLVER_TOOLS, allow_edit=True,
                        max_calls=min(budgets["repair_calls"], remaining),
                        reasoning_effort="max", phase="repair",
                        wall_deadline=wall_deadline, raw_events=raw_events,
                    )
                    phase_status["repair"] = rep["status"]
                    metrics["phases"]["repair"] = {
                        "status": rep["status"],
                        "api_calls_used": rep["api_calls_used"],
                    }
                    if rep.get("submitted_diff") is not None:
                        final_diff = rep["submitted_diff"]
                        submitted = True
                    else:
                        final_diff = sandbox.diff()
                        submitted = bool(final_diff.strip())

            # Harvest diff if never explicitly submitted.
            if not final_diff:
                final_diff = sandbox.diff()
            if final_diff.strip() and not submitted:
                # end-to-end requires submit behavior; still solution-eligible if resolved
                submitted = False

            # -------- BLIND private eval (still inside sandbox so we can bounce) --------
            blind_diff = final_diff or ""
            (attempt_dir / "blind_final.diff").write_text(blind_diff, encoding="utf-8")
            hidden_blind = private_evaluate(
                task, blind_diff, attempt_dir / "hidden_eval_blind"
            )
            # Mode-specific resolve flags (never mix classes).
            passed_hidden = bool(hidden_blind.get("resolved"))
            if mode == "blind_feedback_recovery":
                blind_feedback_resolved = passed_hidden
                blind_resolved = False
                ordinary_blind_resolved = False
            else:
                blind_resolved = passed_hidden
                ordinary_blind_resolved = blind_resolved
                blind_feedback_resolved = False
            raw_events.append({
                "type": "private_eval_blind",
                "resolved": passed_hidden,
                "mode": mode,
                "dataset_class": (
                    DATASET_BLIND_FEEDBACK
                    if mode == "blind_feedback_recovery"
                    else DATASET_BLIND_INDEPENDENT
                ),
                "summary": {
                    k: hidden_blind.get(k)
                    for k in (
                        "resolved", "pytest_exit_code", "junit",
                        "required_missing", "required_not_passed",
                    )
                },
            })

            gold_label_blind = classify_attempt(
                teacher_diff=blind_diff,
                gold_diff=task.get("patch") or "",
                resolved=blind_resolved,
                status=status if status != "running" else "completed",
                stagnation_stops=stagnation.stagnation_events,
                files_read=list(state.files_already_inspected),
                edits=state.edits,
                patch_contract=state.patch_contract,
            )
            (attempt_dir / "offline_gold_classification_blind.json").write_text(
                json.dumps(gold_label_blind, indent=2), encoding="utf-8"
            )

            oracle_exposed = False
            oracle_resolved = False
            reference_resolved = False
            blind_replay_resolved = False
            blind_replay_diff = ""
            gold_sent_external = False
            exposure_index = len(raw_events)
            gold_diff = task.get("patch") or ""

            # -------- LOCAL oracle analysis (default; gold stays local) --------
            if (
                (not ordinary_blind_resolved)
                and gold_diff.strip()
                and int(budgets.get("oracle_local_analysis") or 0) > 0
            ):
                oracle_exposed = True
                analysis = local_oracle_analysis(
                    task=task,
                    blind_diff=blind_diff,
                    attempt_dir=attempt_dir,
                    gold_label_blind=gold_label_blind,
                    files_read=list(state.files_already_inspected),
                    edits=list(state.edits),
                    patch_contract=state.patch_contract,
                )
                reference_resolved = bool(analysis.get("reference_resolved"))
                raw_events.append({
                    "type": "oracle_local_analysis",
                    "oracle_exposed": True,
                    "blind_label": analysis.get("blind_label"),
                    "reference_resolved": reference_resolved,
                    "gold_transmitted_to_external_api": False,
                })
                taint_events(raw_events, exposure_index)
                metrics["oracle_local_analysis"] = 1
                metrics["reference_resolved"] = reference_resolved
                phase_status["oracle_local"] = "done"

                # -------- OPTIONAL external gold→API oracle (OFF by default) --------
                if (
                    int(budgets.get("allow_external_gold_oracle") or 0) > 0
                    and time.time() < wall_deadline
                    and client.calls < budgets["hard_api_ceiling"]
                ):
                    gold_sent_external = True
                    state.oracle_mode = True
                    state.needs_failure_explanation = False
                    state.phase = "oracle_repair"
                    remaining = budgets["hard_api_ceiling"] - client.calls
                    ore = run_tool_loop(
                        client=client, sandbox=sandbox, state=state,
                        stagnation=stagnation,
                        system=ORACLE_REPAIR_SYSTEM,
                        user=oracle_repair_user(
                            state.problem,
                            state.format_block(),
                            blind_diff,
                            gold_diff,
                            gold_label_blind,
                            {
                                k: hidden_blind.get(k)
                                for k in (
                                    "resolved", "pytest_exit_code", "junit",
                                    "required_missing", "required_not_passed",
                                )
                            },
                        ),
                        tools=SOLVER_TOOLS, allow_edit=True,
                        max_calls=min(
                            int(budgets.get("oracle_repair_calls") or 16), remaining
                        ),
                        reasoning_effort="high", phase="oracle_repair",
                        wall_deadline=wall_deadline, raw_events=raw_events,
                        max_completion_tokens=12288,
                    )
                    state.oracle_mode = False
                    taint_events(raw_events, exposure_index)
                    phase_status["oracle_repair"] = ore["status"]
                    metrics["phases"]["oracle_repair"] = {
                        "status": ore["status"],
                        "api_calls_used": ore["api_calls_used"],
                    }
                    metrics["external_gold_oracle"] = 1
                    o_diff = (
                        ore.get("submitted_diff")
                        if ore.get("submitted_diff") is not None
                        else sandbox.diff()
                    )
                    (attempt_dir / "oracle_final.diff").write_text(
                        o_diff or "", encoding="utf-8"
                    )
                    hidden_oracle = private_evaluate(
                        task, o_diff or "", attempt_dir / "hidden_eval_oracle"
                    )
                    oracle_resolved = bool(hidden_oracle.get("resolved"))
                    raw_events.append({
                        "type": "private_eval_oracle",
                        "resolved": oracle_resolved,
                        "oracle_exposed": True,
                        "gold_transmitted_to_external_api": True,
                    })
                    (attempt_dir / "hidden_eval_oracle_summary.json").write_text(
                        json.dumps(hidden_oracle, indent=2), encoding="utf-8"
                    )

                # -------- FRESH blind replay (separate label; never SFT-eligible) --------
                if (
                    int(budgets.get("blind_replay_after_oracle") or 0) > 0
                    and time.time() < wall_deadline
                    and client.calls < budgets["hard_api_ceiling"]
                ):
                    sandbox.exec("git reset --hard HEAD && git clean -fd", timeout=120)
                    replay_state = TaskState(problem=state.problem)
                    replay_state.phase = "blind_replay_after_oracle"
                    replay_state.next_objective = (
                        "Fresh blind rediscovery after a prior miss. No gold in prompts."
                    )
                    replay_stag = StagnationDetector()
                    remaining = budgets["hard_api_ceiling"] - client.calls
                    rep = run_tool_loop(
                        client=client, sandbox=sandbox, state=replay_state,
                        stagnation=replay_stag,
                        system=SOLVER_SYSTEM,
                        user=solver_user(
                            replay_state.problem,
                            repo_map_text,
                            replay_state.format_block(),
                            {
                                "root_cause": "(fresh blind replay — rediscover)",
                                "evidence": [],
                                "candidate_fix": "",
                                "files_to_modify": [],
                            },
                        ),
                        tools=SOLVER_TOOLS, allow_edit=True,
                        max_calls=min(
                            int(budgets.get("blind_replay_calls") or 24), remaining
                        ),
                        reasoning_effort="high",
                        phase="blind_replay_after_oracle",
                        wall_deadline=wall_deadline, raw_events=raw_events,
                        max_completion_tokens=12288,
                    )
                    for ev in raw_events[exposure_index:]:
                        if ev.get("phase") == "blind_replay_after_oracle":
                            ev["blind_replay_after_oracle"] = True
                            ev["oracle_exposed"] = True  # permanent attempt taint
                    phase_status["blind_replay_after_oracle"] = rep["status"]
                    metrics["phases"]["blind_replay_after_oracle"] = {
                        "status": rep["status"],
                        "api_calls_used": rep["api_calls_used"],
                    }
                    if rep.get("submitted_diff") is not None:
                        blind_replay_diff = rep["submitted_diff"] or ""
                    else:
                        blind_replay_diff = sandbox.diff()
                    (attempt_dir / "blind_replay_after_oracle.diff").write_text(
                        blind_replay_diff or "", encoding="utf-8"
                    )
                    hidden_replay = private_evaluate(
                        task, blind_replay_diff or "",
                        attempt_dir / "hidden_eval_blind_replay",
                    )
                    blind_replay_resolved = bool(hidden_replay.get("resolved"))
                    raw_events.append({
                        "type": "private_eval_blind_replay",
                        "resolved": blind_replay_resolved,
                        "blind_replay_after_oracle": True,
                        "oracle_exposed": True,
                    })
                    (attempt_dir / "hidden_eval_blind_replay_summary.json").write_text(
                        json.dumps(hidden_replay, indent=2), encoding="utf-8"
                    )
                    # DO NOT set blind_resolved — keep populations separate.
                    metrics["blind_replay_resolved"] = blind_replay_resolved

            # Restore ordinary blind flags (never mixed with replay).
            blind_resolved = ordinary_blind_resolved
            hidden = hidden_blind
            final_diff = blind_diff
            (attempt_dir / "hidden_eval_summary.json").write_text(
                json.dumps(hidden, indent=2), encoding="utf-8"
            )
            he_dir = attempt_dir / "hidden_eval"
            he_dir.mkdir(parents=True, exist_ok=True)
            (he_dir / "report.json").write_text(
                json.dumps(hidden, indent=2), encoding="utf-8"
            )

    except Exception as exc:  # noqa: BLE001
        status = "error"
        raw_events.append({"type": "error", "error": repr(exc)})
        (attempt_dir / "error.txt").write_text(repr(exc), encoding="utf-8")
        hidden = {"resolved": False, "error": repr(exc)}
        blind_resolved = False
        ordinary_blind_resolved = False
        blind_feedback_resolved = False
        oracle_resolved = False
        reference_resolved = False
        # Preserve prior oracle_exposed if exposure already happened this attempt.
        blind_replay_resolved = False
        blind_diff = final_diff or ""
        gold_label_blind = {
            "label": "ERROR",
            "details": repr(exc),
            "gold_used_only_offline": True,
        }

    runtime = time.time() - started
    if status == "running":
        if time.time() >= wall_deadline:
            status = "timeout"
        elif stagnation.stagnation_events >= stagnation.max_stagnation_events:
            status = "stagnation"
        else:
            status = "completed"

    if mode == "blind_feedback_recovery":
        blind_resolved = False
    else:
        blind_resolved = bool(ordinary_blind_resolved)
    (attempt_dir / "final.diff").write_text(final_diff or "", encoding="utf-8")
    (attempt_dir / "raw_trajectory.jsonl").write_text(
        "\n".join(json.dumps(e) for e in raw_events) + ("\n" if raw_events else ""),
        encoding="utf-8",
    )
    state.save(attempt_dir / "task_state.json")

    files_read = list(state.files_already_inspected)
    tool_calls = sum(1 for e in raw_events if e.get("type") == "tool")
    pytests = sum(1 for e in raw_events if e.get("type") == "tool" and e.get("tool") == "run_command"
                  and "pytest" in str((e.get("args") or {}).get("command", "")))

    real_edit = bool((blind_diff or "").strip())
    real_pytest = pytests > 0
    eligibility = build_eligibility(
        blind_resolved=blind_resolved,
        blind_feedback_resolved=blind_feedback_resolved,
        oracle_exposed=oracle_exposed,
        oracle_resolved=oracle_resolved,
        blind_replay_resolved=blind_replay_resolved,
        reference_resolved=reference_resolved,
        submitted=submitted,
        real_edit=real_edit,
        real_pytest=real_pytest,
        gold_transmitted_to_external_api=gold_sent_external,
        mode=mode,
    )
    assert_eligibility_invariants(eligibility)
    solution_eligible = bool(eligibility["solution_eligible"])
    sweep_complete = bool(eligibility["sweep_complete"])
    dataset_class = eligibility["dataset_class"]
    (attempt_dir / "eligibility.json").write_text(
        json.dumps(eligibility, indent=2), encoding="utf-8"
    )

    metrics.update({
        "api_calls": client.calls,
        "tool_calls": tool_calls,
        "files_read": files_read,
        "files_read_count": len(files_read),
        "pytests": pytests,
        "stagnation_events": stagnation.stagnation_events,
        "runtime_seconds": round(runtime, 1),
        "token_usage": client.usage_summary(),
        "phase_status": phase_status,
        "mode": mode,
        "dataset_class": dataset_class,
        "blind_resolved": bool(blind_resolved),
        "blind_feedback_resolved": bool(blind_feedback_resolved),
        "oracle_resolved": bool(oracle_resolved),
        "reference_resolved": bool(reference_resolved),
        "oracle_exposed": bool(oracle_exposed),
        "blind_replay_resolved": bool(blind_replay_resolved),
        "sweep_complete": sweep_complete,
        "solution_eligible": solution_eligible,
        "end_to_end_eligible": bool(eligibility["end_to_end_eligible"]),
        "gold_transmitted_to_external_api": bool(gold_sent_external),
        "allow_external_gold_oracle": int(
            budgets.get("allow_external_gold_oracle") or 0
        ),
    })

    gold_label = classify_attempt(
        teacher_diff=blind_diff or "",
        gold_diff=task.get("patch") or "",
        resolved=bool(blind_resolved or blind_feedback_resolved),
        status=status,
        stagnation_stops=stagnation.stagnation_events,
        files_read=files_read,
        edits=state.edits,
        patch_contract=state.patch_contract,
    )
    gold_label["dataset_class"] = dataset_class
    gold_label["local_oracle"] = {
        "exposed": bool(oracle_exposed),
        "reference_resolved": bool(reference_resolved),
        "oracle_resolved_model": bool(oracle_resolved),
        "blind_replay_resolved": bool(blind_replay_resolved),
        "blind_feedback_resolved": bool(blind_feedback_resolved),
        "blind_label": gold_label_blind.get("label"),
        "gold_transmitted_to_external_api": bool(gold_sent_external),
    }
    (attempt_dir / "offline_gold_classification.json").write_text(
        json.dumps(gold_label, indent=2), encoding="utf-8"
    )

    metrics["reached_edit"] = bool(state.edits) or real_edit
    metrics["had_patch_contract"] = bool(state.patch_contract)
    metrics["hidden_resolved_given_edit"] = bool(
        (blind_resolved or blind_feedback_resolved) and metrics["reached_edit"]
    )
    if state.patch_contract:
        (attempt_dir / "patch_contract.json").write_text(
            json.dumps(state.patch_contract, indent=2), encoding="utf-8"
        )

    # Curated traj: never includes oracle-tainted events.
    curated = curate_trajectory(
        problem=state.problem,
        raw_events=split_blind_events(raw_events),
        repo_map_text=repo_map_text,
        state_block=state.format_block(),
        final_diff=blind_diff or "",
        resolved=bool(blind_resolved or blind_feedback_resolved),
    )
    curated["oracle_exposed"] = bool(oracle_exposed)
    curated["dataset_class"] = dataset_class
    curated["blind_replay_resolved"] = False
    curated["blind_feedback_resolved"] = bool(blind_feedback_resolved)
    curated["solution_eligible"] = bool(solution_eligible)
    curated["gold_transmitted_to_external_api"] = bool(gold_sent_external)
    write_curated(attempt_dir / "curated_trajectory.json", curated)
    if mode == "blind_feedback_recovery":
        # Explicit separate artifact — do not mix into pristine blind SFT.
        write_curated(
            attempt_dir / "curated_blind_feedback_assisted.json",
            {
                **curated,
                "label": DATASET_BLIND_FEEDBACK,
                "solution_eligible": False,
                "gold_in_prompt": False,
            },
        )
    if blind_replay_resolved or any(
        e.get("phase") == "blind_replay_after_oracle" for e in raw_events
    ):
        replay_curated = curate_trajectory(
            problem=state.problem,
            raw_events=[
                e for e in raw_events
                if e.get("blind_replay_after_oracle")
                or e.get("phase") == "blind_replay_after_oracle"
                or e.get("type") == "private_eval_blind_replay"
            ],
            repo_map_text=repo_map_text,
            state_block="TASK STATE\nPhase: blind_replay_after_oracle",
            final_diff=blind_replay_diff or "",
            resolved=bool(blind_replay_resolved),
        )
        replay_curated["label"] = "blind_replay_after_oracle"
        replay_curated["oracle_exposed_attempt"] = True
        replay_curated["gold_in_prompt"] = False
        replay_curated["solution_eligible"] = False
        write_curated(
            attempt_dir / "curated_blind_replay_after_oracle.json", replay_curated
        )

    metadata = {
        "task": task_id,
        "attempt": attempt,
        "scaffold": "glm_structured_v4_escalation",
        "mode": mode,
        "dataset_class": dataset_class,
        "model": client.model,
        "status": status,
        "runtime_seconds": round(runtime, 1),
        "budgets": budgets,
        "metrics": metrics,
        "eligibility": eligibility,
        "locator": locator,
        "rca": rca,
        "review": review,
        "offline_classification": gold_label,
        # Inventory flag — NOT a train signal.
        "diagnostic_only_if_unresolved": not (
            blind_resolved or blind_feedback_resolved
        ),
    }
    (attempt_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _safe_check_command(cmd: str) -> bool:
    """Allow only offline, local verification commands from the reviewer."""
    c = (cmd or "").strip()
    if not c or len(c) > 500:
        return False
    banned = ("pip ", "curl ", "wget ", "apt", "npm ", "git clone", "ssh ",
              "rm -rf", "mkfs", "dd ", ">", "sudo", "chmod ", "chown ")
    if any(b in c for b in banned):
        return False
    return bool(
        c.startswith("python3 -c")
        or c.startswith("python -c")
        or c.startswith("pytest")
        or c.startswith("python3 -m pytest")
        or c.startswith("python -m pytest")
    )


def _heuristic_locator(repo_map: dict[str, Any]) -> dict[str, Any]:
    """Fallback if the model never called finish — still gold-free."""
    files = []
    by = repo_map.get("keyword_file_matches_by_class") or {}
    preferred = (by.get("implementation") or []) + (by.get("test") or [])
    source = preferred or (repo_map.get("keyword_file_matches") or [])
    for hit in source[:5]:
        files.append(hit.split(" ")[0])
    # Prefer non-docs paths.
    files = [f for f in files if path_evidence_class(f) != "doc_example"][:5] or files[:5]
    return {
        "likely_files": files,
        "likely_symbols": [],
        "relevant_tests": (repo_map.get("likely_test_files") or [])[:5],
        "evidence": ["fallback_from_repo_map_keywords"],
        "evidence_by_class": {
            "implementation": [f for f in files if path_evidence_class(f) == "implementation"],
            "test": [f for f in files if path_evidence_class(f) == "test"],
            "caller": [],
            "doc_example": [],
        },
        "implementation_evidence_established": any(
            path_evidence_class(f) == "implementation" for f in files
        ),
        "initial_hypotheses": [],
    }


def _paths_from_evidence_blob(blob: Any) -> list[str]:
    out: list[str] = []
    if isinstance(blob, list):
        for item in blob:
            if isinstance(item, str):
                # "path.py: note" or bare path
                path = item.split(":", 1)[0].strip().strip("`").strip()
                if path.endswith(".py") or "/" in path:
                    out.append(path)
            elif isinstance(item, dict):
                p = item.get("path") or item.get("file") or ""
                if p:
                    out.append(str(p))
    return out


def _normalize_locator_evidence(locator: dict[str, Any]) -> dict[str, Any]:
    loc = dict(locator or {})
    by = loc.get("evidence_by_class")
    if not isinstance(by, dict):
        by = {"implementation": [], "test": [], "caller": [], "doc_example": []}
    # Backfill classes from likely_files / evidence strings.
    for f in loc.get("likely_files") or []:
        if not isinstance(f, str):
            continue
        cls = path_evidence_class(f)
        bucket = "doc_example" if cls == "doc_example" else (
            "test" if cls == "test" else "implementation"
        )
        if f not in by.setdefault(bucket, []):
            by[bucket].append(f)
    for e in _paths_from_evidence_blob(loc.get("evidence")):
        cls = path_evidence_class(e)
        bucket = "doc_example" if cls == "doc_example" else (
            "test" if cls == "test" else "implementation"
        )
        if e not in by.setdefault(bucket, []):
            by[bucket].append(e)
    loc["evidence_by_class"] = by
    loc["implementation_evidence_established"] = bool(
        loc.get("implementation_evidence_established")
        or by.get("implementation")
    )
    # Re-rank likely_files: implementation first, then tests, docs last.
    files = list(loc.get("likely_files") or [])
    files = sorted(
        files,
        key=lambda p: (
            0 if path_evidence_class(str(p)) == "implementation" else
            1 if path_evidence_class(str(p)) == "test" else 2,
            str(p),
        ),
    )
    loc["likely_files"] = files
    return loc


def _normalize_rca_evidence(rca: dict[str, Any]) -> dict[str, Any]:
    out = dict(rca or {})
    by = out.get("evidence_by_class")
    if not isinstance(by, dict):
        by = {"implementation": [], "test": [], "caller": [], "doc_example": []}
    for e in _paths_from_evidence_blob(out.get("evidence")):
        cls = path_evidence_class(e)
        bucket = "doc_example" if cls == "doc_example" else (
            "test" if cls == "test" else "implementation"
        )
        if e not in by.setdefault(bucket, []):
            by[bucket].append(e)
    for f in out.get("files_to_modify") or []:
        if isinstance(f, str) and path_evidence_class(f) == "implementation":
            if f not in by.setdefault("implementation", []):
                by["implementation"].append(f)
    out["evidence_by_class"] = by
    established = bool(by.get("implementation"))
    out["implementation_evidence_established"] = established
    rc = (out.get("root_cause") or "").strip().lower()
    if not established and "implementation evidence not established" not in rc:
        out["root_cause"] = "implementation evidence not established yet"
        # Drop docs-only modify targets so solver isn't steered into tutorials.
        out["files_to_modify"] = [
            f for f in (out.get("files_to_modify") or [])
            if isinstance(f, str) and path_evidence_class(f) != "doc_example"
        ]
    return out


def _implementation_evidence_ok(blob: dict[str, Any] | None) -> bool:
    if not blob:
        return False
    if blob.get("implementation_evidence_established"):
        return True
    by = blob.get("evidence_by_class") or {}
    if isinstance(by, dict) and by.get("implementation"):
        return True
    for f in blob.get("likely_files") or blob.get("files_to_modify") or []:
        if isinstance(f, str) and path_evidence_class(f) == "implementation":
            return True
    for e in _paths_from_evidence_blob(blob.get("evidence")):
        if path_evidence_class(e) == "implementation":
            return True
    return False
