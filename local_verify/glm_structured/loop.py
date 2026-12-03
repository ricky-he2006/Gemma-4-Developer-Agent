"""Bounded tool-calling loop shared by Locator / RCA / Solver roles."""

from __future__ import annotations

import json
import time
from typing import Any

from .nim import NimClient
from .sandbox import Sandbox
from .stagnation import StagnationDetector
from .task_state import TaskState
from .tools import execute_tool, parse_args


def run_tool_loop(
    *,
    client: NimClient,
    sandbox: Sandbox,
    state: TaskState,
    stagnation: StagnationDetector,
    system: str,
    user: str,
    tools: list[dict[str, Any]],
    allow_edit: bool,
    max_calls: int,
    reasoning_effort: str,
    phase: str,
    wall_deadline: float,
    raw_events: list[dict[str, Any]],
    max_completion_tokens: int = 8192,
) -> dict[str, Any]:
    """Run a multi-turn tool loop until finish/submit/budget/stagnation/time.

    Returns dict with keys: status, result, messages_tail, tool_calls, api_calls_used.
    """
    state.phase = phase
    stagnation.reset_phase(phase)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    calls_used = 0
    submitted_diff = None
    finish_payload = None
    status = "budget"

    while calls_used < max_calls:
        if time.time() > wall_deadline:
            status = "timeout"
            break

        # Inject task state periodically so compaction-equivalent loss is mitigated.
        if calls_used > 0 and calls_used % 6 == 0:
            messages.append({
                "role": "user",
                "content": (
                    "Context refresh — restore focus using this TASK STATE "
                    "(do not re-explore files already listed unless new evidence requires it):\n\n"
                    + state.format_block()
                ),
            })

        # Convergence: contract → edit → test → (explain) → submit.
        active_tools = tools
        if allow_edit and phase in {"solver", "solver_feedback_recovery", "repair"}:
            if not state.patch_contract and state.explore_since_edit >= 3:
                inspected = list(state.files_already_inspected)[:12]
                messages.append({
                    "role": "user",
                    "content": (
                        "STOP. Call set_patch_contract NOW with concrete "
                        "root_cause / evidence / patch_intent / invariants / "
                        "target / test_plan. edit_file is blocked without it.\n"
                        "LOCALIZATION GATE: target must be a .py path you already "
                        f"read. files_already_inspected={inspected}. "
                        "If the intended file is missing, read_file it first."
                    ),
                })
            if state.needs_failure_explanation:
                messages.append({
                    "role": "user",
                    "content": (
                        "Your post-edit test failed. Call explain_test_failure "
                        "with wrong_assumption, observed_failure, revised_intent "
                        "BEFORE any further edit_file."
                    ),
                })
            elif state.patch_contract and not state.edits and state.post_contract_reads >= 2:
                messages.append({
                    "role": "user",
                    "content": (
                        "Patch contract is set. STOP exploring. NEXT tool MUST be "
                        f"edit_file on target={state.patch_contract.get('target')}. "
                        f"Intent: {state.patch_contract.get('patch_intent', '')[:500]}"
                    ),
                })
            # Collapse tools once contracted (or when failure explanation required).
            if state.patch_contract and (
                state.post_contract_reads >= 3 or state.needs_failure_explanation or state.edits
            ):
                allowed = {
                    "set_patch_contract", "explain_test_failure",
                    "edit_file", "write_file", "run_command",
                    "submit_patch", "finish",
                }
                if state.post_contract_reads < 4 and not state.edits:
                    allowed.add("read_file")
                active_tools = [
                    t for t in tools
                    if (t.get("function") or {}).get("name") in allowed
                ]

        resp = client.chat(
            messages,
            tools=active_tools,
            tool_choice="auto",
            reasoning_effort=reasoning_effort,
            max_completion_tokens=max_completion_tokens,
        )
        calls_used += 1
        event = {
            "type": "model",
            "phase": phase,
            "call_index": calls_used,
            "content": resp.get("content"),
            "tool_calls": resp.get("tool_calls"),
            "usage": resp.get("usage"),
            "reasoning_effort": resp.get("reasoning_effort"),
            "extra": resp.get("extra"),
        }
        raw_events.append(event)

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": resp.get("content") or "",
        }
        if resp.get("tool_calls"):
            assistant_msg["tool_calls"] = resp["tool_calls"]
        # Prefer reasoning_content only (NIM-safe); do not also send reasoning.
        rc = (resp.get("extra") or {}).get("reasoning_content")
        if rc:
            assistant_msg["reasoning_content"] = rc
        messages.append(assistant_msg)

        tool_calls = resp.get("tool_calls") or []
        if not tool_calls:
            # Nudge once toward a tool or finish.
            messages.append({
                "role": "user",
                "content": (
                    "Continue with a tool call, or call finish/submit_patch when done. "
                    "Do not narrate without acting."
                ),
            })
            continue

        stop_phase = False
        for tc in tool_calls:
            fn = tc["function"]["name"]
            args = parse_args(tc["function"].get("arguments") or "{}")
            obs, meta = execute_tool(
                fn, args, sandbox, state, stagnation,
                allow_edit=allow_edit,
            )
            raw_events.append({
                "type": "tool",
                "phase": phase,
                "tool": fn,
                "args": args,
                "observation_preview": obs[:4000],
                "meta": {k: v for k, v in meta.items() if k not in {"diff"}},
            })
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": obs,
            })

            if meta.get("submitted"):
                submitted_diff = meta.get("diff") or ""
                status = "submitted"
                stop_phase = True
            if meta.get("finished"):
                finish_payload = meta.get("result_json")
                status = "finished"
                stop_phase = True

        if stop_phase:
            break

        # Stagnation check after tool batch (phase-scoped).
        report = stagnation.check(
            bool(state.current_hypothesis or state.root_cause),
            phase=phase,
        )
        if report:
            raw_events.append({"type": "stagnation", "phase": phase, **report})
            if report.get("should_stop"):
                status = "stagnation"
                break
            messages.append({"role": "user", "content": report["checkpoint_prompt"]})
            # Force a high-reasoning checkpoint reply without tools first.
            chk = client.chat(
                messages + [{"role": "system", "content": "Reply with the checkpoint JSON only."}],
                tools=None,
                reasoning_effort="high",
                max_completion_tokens=2048,
            )
            calls_used += 1
            raw_events.append({
                "type": "stagnation_checkpoint",
                "phase": phase,
                "content": chk.get("content"),
                "usage": chk.get("usage"),
            })
            messages.append({"role": "assistant", "content": chk.get("content") or ""})
            # Try to absorb hypothesis from checkpoint.
            try:
                data = json.loads(_extract_json(chk.get("content") or ""))
                hyps = data.get("hypotheses") or []
                if hyps:
                    state.current_hypothesis = str(hyps[0])
                if data.get("next_action"):
                    state.next_objective = str(data["next_action"])
            except Exception:
                pass

    result_obj = None
    if finish_payload:
        try:
            result_obj = json.loads(_extract_json(finish_payload))
        except Exception:
            result_obj = {"raw": finish_payload}

    return {
        "status": status,
        "result": result_obj,
        "submitted_diff": submitted_diff,
        "tool_calls": sum(1 for e in raw_events if e.get("type") == "tool" and e.get("phase") == phase),
        "api_calls_used": calls_used,
        "messages": messages,
    }


def _extract_json(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.startswith("```")]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text
