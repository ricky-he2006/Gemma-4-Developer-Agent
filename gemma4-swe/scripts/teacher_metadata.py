"""Shared helpers for the Qwen teacher clean-trajectory experiment.

Parses the ATIF trajectory traces produced by the swegemma harness and
computes the competition-compatibility / training-eligibility signals used
to (a) annotate each attempt with a ``metadata.json`` and (b) select a
training-candidate trajectory in the report.

Used by:
  - gemma4-swe/scripts/qwen_teacher_pilot.py   (writes per-attempt metadata)
  - gemma4-swe/scripts/qwen_teacher_report.py  (report + selection)

Integrity guarantees (clean run)
--------------------------------
The teacher runs in the same air-gapped sandbox as the competition agent:
``network_mode=none`` (no network namespace at all), zero volume mounts,
and the hidden ``test_patch`` is applied only by the separate verification
container AFTER the session ends. So gold-patch and test-patch exposure are
prevented by construction. The signals here additionally verify, from the
recorded trajectory, that no web tool was actually used, and that the
attempt made a real edit, ran visible pytest, and called ``submit_patch``.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Iterator, Optional, Tuple

WEB_TOOLS = {"web_search", "web_fetch"}
EDIT_TOOLS = {"edit_file", "write_file"}


def _load_trace(path: Optional[str]):
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _steps(trace) -> list:
    if not isinstance(trace, dict):
        return []
    steps = trace.get("steps")
    return steps if isinstance(steps, list) else []


def iter_tool_calls(trace) -> Iterator[Tuple[Optional[str], dict, Any]]:
    """Yield ``(function_name, arguments, step_id)`` for every model tool
    call, in step order. ``arguments`` is coerced to a dict."""
    for step in _steps(trace):
        for tc in (step.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function_name") or tc.get("name")
            args = tc.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"raw": args}
            if not isinstance(args, dict):
                args = {}
            yield (fn, args, step.get("step_id"))


def iter_observations(trace) -> Iterator[Tuple[Optional[str], Optional[str]]]:
    """Yield ``(tool_name, content)`` for every tool-result observation, in
    step order. ``content`` is the (possibly JSON) string result body."""
    for step in _steps(trace):
        obs = step.get("observation")
        if not isinstance(obs, dict):
            continue
        name = (obs.get("extra") or {}).get("tool_name")
        yield (name, obs.get("content"))


def _parse_rc_result(content: Optional[str]) -> Tuple[str, Optional[int]]:
    """Parse a run_command observation into ``(stdout, exit_code)``."""
    if not content or not isinstance(content, str):
        return "", None
    try:
        d = json.loads(content)
    except Exception:
        return content, None
    if isinstance(d, dict):
        return (d.get("stdout") or "", d.get("exit_code"))
    return str(d), None


def _classify_pytest(stdout: str, exit_code: Optional[int]) -> Optional[str]:
    """Return 'passed' / 'failed' if ``stdout`` looks like a pytest run, else
    None. A run 'failed' when the summary reports failures/errors or the exit
    code is non-zero (e.g. 'no tests ran' -> exit 5)."""
    s = (stdout or "").lower()
    if not s:
        return None
    looks_like_pytest = (
        "====" in s
        or "no tests ran" in s
        or re.search(r"\b\d+\s+(passed|failed|error)", s) is not None
        or "collected" in s
    )
    if not looks_like_pytest:
        return None
    has_failed = re.search(r"\b\d+\s+(failed|error)", s) is not None
    has_passed = re.search(r"\b\d+\s+passed", s) is not None
    if has_failed or (exit_code is not None and exit_code != 0):
        return "failed"
    if has_passed:
        return "passed"
    return "failed"  # e.g. 'no tests ran'


def trace_signals(trace_path: Optional[str]) -> dict:
    """Compute the integrity/behavior signals for one attempt from its trace.

    Never raises: a missing/unreadable trace yields a conservative record.
    """
    trace = _load_trace(trace_path)
    if trace is None:
        return {
            "trace_available": False,
            "web_used": False,
            "pytest_executed": False,
            "pytest_runs": 0,
            "pytest_final_passed": False,
            "submitted": False,
            "edited": False,
            "repair": False,
            "files_read": 0,
            "tool_counts": {},
        }

    tool_counts: dict[str, int] = {}
    web_used = False
    submitted = False
    edited = False
    files_read = 0
    for fn, _args, _sid in iter_tool_calls(trace):
        if not fn:
            continue
        tool_counts[fn] = tool_counts.get(fn, 0) + 1
        if fn in WEB_TOOLS:
            web_used = True
        elif fn == "submit_patch":
            submitted = True
        elif fn in EDIT_TOOLS:
            edited = True
        elif fn == "read_file":
            files_read += 1

    pytest_events: list[str] = []
    for name, content in iter_observations(trace):
        if name != "run_command":
            continue
        out, code = _parse_rc_result(content)
        cls = _classify_pytest(out, code)
        if cls:
            pytest_events.append(cls)

    # Repair: a failed pytest followed (later in the trace) by a passing one.
    repair = any(
        e == "failed" and any(x == "passed" for x in pytest_events[k + 1:])
        for k, e in enumerate(pytest_events)
    )
    pytest_executed = any(e in ("passed", "failed") for e in pytest_events)
    # "Real pytest executed successfully": at least one run, and the last
    # visible run passed. (A single passing run also satisfies this.)
    pytest_final_passed = bool(pytest_events) and pytest_events[-1] == "passed"

    return {
        "trace_available": True,
        "web_used": web_used,
        "pytest_executed": pytest_executed,
        "pytest_runs": len(pytest_events),
        "pytest_final_passed": pytest_final_passed,
        "submitted": submitted,
        "edited": edited,
        "repair": repair,
        "files_read": files_read,
        "tool_counts": tool_counts,
    }


def build_attempt_metadata(task_id: str, attempt: int, row: dict, attempt_dir: str) -> dict:
    """Compute and write ``metadata.json`` for one attempt directory.

    ``row`` is the summary.jsonl row (resolved, patch_chars, tool_calls,
    duration_seconds, exit_code, ...). Returns the metadata dict.
    """
    safe = task_id.replace("/", "__")
    trace_path = os.path.join(attempt_dir, "traces", f"trace_{task_id}.json")
    sig = trace_signals(trace_path)

    patch_chars = int(row.get("patch_chars") or 0)
    resolved = bool(row.get("resolved"))
    web_used = bool(sig.get("web_used"))
    # No web + air-gapped sandbox (net=none, 0 mounts) => competition-shaped.
    competition_compatible = not web_used
    edited = bool(sig.get("edited")) or patch_chars > 0
    pytest_executed = bool(sig.get("pytest_executed"))
    submitted = bool(sig.get("submitted"))

    training_eligible = (
        competition_compatible and resolved and edited and pytest_executed and submitted
    )

    meta = {
        "task_id": task_id,
        "attempt": attempt,
        "resolved": resolved,
        "web_assisted": web_used,
        "competition_compatible": competition_compatible,
        "training_eligible": training_eligible,
        "signals": {
            "web_used": web_used,
            "edited": edited,
            "pytest_executed": pytest_executed,
            "pytest_runs": sig.get("pytest_runs", 0),
            "pytest_final_passed": sig.get("pytest_final_passed", False),
            "submitted": submitted,
            "repair": sig.get("repair", False),
            "files_read": sig.get("files_read", 0),
            "tool_counts": sig.get("tool_counts", {}),
        },
        "patch_chars": patch_chars,
        "tool_calls": row.get("tool_calls"),
        "duration_seconds": row.get("duration_seconds"),
        "exit_code": row.get("exit_code"),
        "exposure_guarantees": {
            "network_mode": "none",
            "volume_mounts": 0,
            "test_patch_applied_only_in_verification_container": True,
            "gold_patch_visible_to_agent": False,
        },
        "artifacts": {
            "summary": "summary.jsonl",
            "trace": f"traces/trace_{task_id}.json",
            "patch": f"patches/{safe}.patch",
            "hidden_eval": f"hidden_eval/{safe}.json",
        },
    }
    with open(os.path.join(attempt_dir, "metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta
