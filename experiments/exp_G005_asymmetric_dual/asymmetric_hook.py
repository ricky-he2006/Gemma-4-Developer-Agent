"""SequentialAgent hook: clean-tree reset + asymmetric stage budgets (18/120 → 8/60)."""
from __future__ import annotations

import asyncio
import os
import subprocess
from typing import Any

_INSTALLED = False

STAGE1_TOOLS = 18
STAGE1_SECONDS = 120.0
STAGE2_TOOLS = 8
STAGE2_SECONDS = 60.0


def install_asymmetric_hook() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from contextlib import aclosing

    from google.adk.agents import SequentialAgent
    from google.adk.agents.sequential_agent import SequentialAgentState

    async def _run_async_impl(self, ctx):  # type: ignore[no-untyped-def]
        if not self.sub_agents:
            return
        agent_state = self._load_agent_state(ctx, SequentialAgentState)
        start_index = self._get_start_index(agent_state)
        pause_invocation = False
        resuming_sub_agent = agent_state is not None

        # Cap session budget to stage1 at start if possible.
        _apply_stage1_cap(ctx)

        for i in range(start_index, len(self.sub_agents)):
            sub_agent = self.sub_agents[i]
            if i > 0 and not resuming_sub_agent:
                await _clean_workspace(ctx)
                _apply_stage2_cap(ctx)
            if not resuming_sub_agent:
                if ctx.is_resumable:
                    agent_state = SequentialAgentState(current_sub_agent=sub_agent.name)
                    ctx.set_agent_state(self.name, agent_state=agent_state)
                    yield self._create_agent_state_event(ctx)
            async with aclosing(sub_agent.run_async(ctx)) as agen:
                async for event in agen:
                    yield event
                    if ctx.should_pause_invocation(event):
                        pause_invocation = True
            if pause_invocation:
                return
            resuming_sub_agent = False
        if ctx.is_resumable:
            ctx.set_agent_state(self.name, end_of_agent=True)
            yield self._create_agent_state_event(ctx)

    SequentialAgent._run_async_impl = _run_async_impl  # type: ignore[method-assign]
    _INSTALLED = True
    print("ASYMMETRIC_HOOK_INSTALLED", flush=True)


def _budget(ctx: Any):
    # InvocationContext wraps session state; tool ctx may be on plugin path.
    for obj in (ctx, getattr(ctx, "session", None), getattr(ctx, "_invocation_context", None)):
        if obj is None:
            continue
        b = getattr(obj, "budget", None)
        if b is not None:
            return obj, b
    return None, None


def _apply_stage1_cap(ctx: Any) -> None:
    owner, b = _budget(ctx)
    if b is None:
        # Try swegemma EvalContext via session state
        return
    try:
        if getattr(b, "tool_calls", None) is not None:
            b.tool_calls = STAGE1_TOOLS + STAGE2_TOOLS  # total 26
        print("ASYMMETRIC_STAGE1_CAP", STAGE1_TOOLS, STAGE1_SECONDS, flush=True)
    except Exception as exc:  # noqa: BLE001
        print("ASYMMETRIC_STAGE1_CAP_FAIL", repr(exc), flush=True)


def _apply_stage2_cap(ctx: Any) -> None:
    """Force remaining budget to stage2 allotment after clean reset."""
    # Walk common places for the swegemma tool context.
    candidates = []
    for name in ("_swegemma_ctx", "tool_context", "eval_context", "context"):
        obj = getattr(ctx, name, None)
        if obj is not None:
            candidates.append(obj)
    candidates.append(ctx)
    session = getattr(ctx, "session", None)
    if session is not None:
        state = getattr(session, "state", None) or {}
        if isinstance(state, dict):
            for v in state.values():
                candidates.append(v)

    for obj in candidates:
        if obj is None:
            continue
        b = getattr(obj, "budget", None)
        if b is None:
            continue
        max_calls = getattr(b, "tool_calls", None)
        if max_calls is not None and hasattr(obj, "tool_calls_used"):
            # Leave exactly STAGE2_TOOLS remaining.
            obj.tool_calls_used = max(0, int(max_calls) - STAGE2_TOOLS)
            print(
                "ASYMMETRIC_STAGE2_CAP",
                {"remaining_tools": STAGE2_TOOLS, "used": obj.tool_calls_used, "max": max_calls},
                flush=True,
            )
            return
    print("ASYMMETRIC_STAGE2_CAP_NO_CTX", flush=True)


async def _clean_workspace(ctx: Any) -> None:
    container = os.environ.get("SWE_SANDBOX_CONTAINER") or os.environ.get("SANDBOX_CONTAINER")
    cmd = "cd /workspace && git checkout -- . && git clean -fd"
    if container:
        def _run() -> None:
            subprocess.run(
                ["docker", "exec", container, "bash", "-lc", cmd],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )

        await asyncio.to_thread(_run)
        print("ASYMMETRIC_CLEAN_RESET", container, flush=True)
        return
    if os.path.isdir("/workspace/.git"):
        def _run_local() -> None:
            subprocess.run(["bash", "-lc", cmd], check=False, capture_output=True, text=True, timeout=60)

        await asyncio.to_thread(_run_local)
        print("ASYMMETRIC_CLEAN_RESET_LOCAL", flush=True)
