"""Blind forensic reviewer — NO gold, NO test_patch, NO oracle analysis.

After two independent blind failures, synthesize why both failed and produce
a structured hypothesis for ONE recovery attempt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .loop import _extract_json
from .nim import NimClient
from .roles import FORENSIC_SYSTEM, forensic_user

REQUIRED_KEYS = (
    "failure_hypothesis",
    "shared_wrong_assumptions",
    "evidence",
    "new_root_cause",
    "distinguishing_cases",
    "recommended_patch_strategy",
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_text(path: Path, limit: int = 20000) -> str:
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:limit]
    except Exception:
        return ""


def load_attempt_bundle(attempt_dir: Path) -> dict[str, Any]:
    """Collect gold-free artifacts from a prior blind attempt."""
    attempt_dir = Path(attempt_dir)
    meta = _read_json(attempt_dir / "metadata.json") or {}
    el = _read_json(attempt_dir / "eligibility.json") or meta.get("eligibility") or {}
    state = _read_json(attempt_dir / "task_state.json") or {}
    review = _read_json(attempt_dir / "review.json") or {}
    contract = _read_json(attempt_dir / "patch_contract.json") or state.get("patch_contract")
    rca = meta.get("rca") or {}
    locator = meta.get("locator") or {}

    diff = _read_text(attempt_dir / "blind_final.diff") or _read_text(
        attempt_dir / "final.diff"
    )
    # Visible pytest only — never hidden eval bodies / gold.
    pytest_bits: list[str] = []
    for t in (state.get("tests_run") or [])[-10:]:
        pytest_bits.append(str(t)[:1500])
    # Private eval FAIL fact only (no test bodies).
    hidden = (
        _read_json(attempt_dir / "hidden_eval_blind" / "report.json")
        or _read_json(attempt_dir / "hidden_eval_summary.json")
        or _read_json(attempt_dir / "hidden_eval" / "report.json")
        or {}
    )
    hidden_fact = {
        "resolved": bool(hidden.get("resolved")),
        "pytest_exit_code": hidden.get("pytest_exit_code"),
        "junit": hidden.get("junit"),
        "required_missing": hidden.get("required_missing"),
        "required_not_passed": hidden.get("required_not_passed"),
        "note": "private evaluation returned FAIL" if not hidden.get("resolved") else "PASS",
    }
    # Trajectory summary (truncate; no gold fields).
    traj_summary = []
    raw_path = attempt_dir / "raw_trajectory.jsonl"
    if raw_path.is_file():
        for i, line in enumerate(raw_path.read_text(encoding="utf-8", errors="replace").splitlines()):
            if i > 80:
                traj_summary.append("...(truncated)...")
                break
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("oracle_exposed"):
                break
            t = ev.get("type")
            if t in {"phase_result", "private_eval_blind", "review", "tool"}:
                slim = {"type": t, "phase": ev.get("phase"), "tool": ev.get("tool")}
                if t == "phase_result":
                    slim["result_keys"] = list((ev.get("result") or {}).keys())[:12]
                if t == "private_eval_blind":
                    slim["resolved"] = ev.get("resolved")
                traj_summary.append(slim)

    return {
        "attempt": meta.get("attempt") or attempt_dir.name,
        "dataset_class": el.get("dataset_class"),
        "blind_resolved": el.get("blind_resolved"),
        "status": meta.get("status"),
        "locator": locator,
        "rca": rca,
        "patch_contract": contract,
        "review_verdict": (review or {}).get("verdict"),
        "review_issues": (review or {}).get("issues") or [],
        "diff": diff,
        "visible_pytest": pytest_bits,
        "private_eval_fact": hidden_fact,
        "trajectory_summary": traj_summary,
        "files_read": (meta.get("metrics") or {}).get("files_read") or state.get(
            "files_already_inspected"
        ) or [],
        "edits": state.get("edits") or [],
    }


def normalize_forensic(obj: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {k: (obj or {}).get(k) for k in REQUIRED_KEYS}
    if not isinstance(out.get("shared_wrong_assumptions"), list):
        out["shared_wrong_assumptions"] = list(
            filter(None, [out.get("shared_wrong_assumptions")])
        ) if out.get("shared_wrong_assumptions") else []
    if not isinstance(out.get("evidence"), list):
        out["evidence"] = list(filter(None, [out.get("evidence")])) if out.get("evidence") else []
    if not isinstance(out.get("distinguishing_cases"), list):
        out["distinguishing_cases"] = (
            list(filter(None, [out.get("distinguishing_cases")]))
            if out.get("distinguishing_cases")
            else []
        )
    for k in ("failure_hypothesis", "new_root_cause", "recommended_patch_strategy"):
        if not out.get(k):
            out[k] = "(forensic parse incomplete — rediscover carefully)"
    return out


def run_forensic_review(
    *,
    problem: str,
    attempt_bundles: list[dict[str, Any]],
    out_dir: Path,
    client: NimClient | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Call NIM forensic reviewer (gold-blind). Writes forensic_review.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = client or NimClient(log_path=log_path or (out_dir / "forensic_api_calls.jsonl"))

    messages = [
        {"role": "system", "content": FORENSIC_SYSTEM},
        {"role": "user", "content": forensic_user(problem, attempt_bundles)},
    ]
    resp = client.chat(
        messages,
        tools=None,
        reasoning_effort="high",
        max_completion_tokens=8192,
    )
    raw = resp.get("content") or ""
    (out_dir / "forensic_raw.txt").write_text(raw, encoding="utf-8")
    try:
        parsed = json.loads(_extract_json(raw))
    except Exception:
        parsed = {}
    forensic = normalize_forensic(parsed if isinstance(parsed, dict) else {})
    forensic["gold_in_prompt"] = False
    forensic["test_patch_in_prompt"] = False
    forensic["oracle_analysis_in_prompt"] = False
    forensic["n_prior_attempts"] = len(attempt_bundles)
    forensic["api_usage"] = resp.get("usage")
    (out_dir / "forensic_review.json").write_text(
        json.dumps(forensic, indent=2), encoding="utf-8"
    )
    return forensic
