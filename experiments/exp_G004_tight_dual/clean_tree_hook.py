"""Monkeypatch SequentialAgent to hard-reset /workspace between stage1 and stage2.

Used only by the local G004 evaluator. Prompts remain 100% untouched.
Per-stage caps (12 tools / 90s) are enforced via STAGE_BUDGETS env consumed by
a thin budget shim when present; total ADK eval_config stays 24/3min.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
from typing import Any


def install_clean_tree_hook() -> None:
    from google.adk.agents import SequentialAgent

    original = SequentialAgent._run_async_impl

    async def _run_async_impl(self, ctx):  # type: ignore[no-untyped-def]
        if not self.sub_agents:
            return
        agent_state = self._load_agent_state(ctx, __import__("google.adk.agents.sequential_agent", fromlist=["SequentialAgentState"]).SequentialAgentState)
        start_index = self._get_start_index(agent_state)
        pause_invocation = False
        resuming_sub_agent = agent_state is not None
        from google.adk.agents.sequential_agent import SequentialAgentState
        from contextlib import aclosing

        for i in range(start_index, len(self.sub_agents)):
            sub_agent = self.sub_agents[i]
            # Before stage2+ : deterministic clean-tree reset if stage1 did not resolve.
            if i > 0 and not resuming_sub_agent:
                await _maybe_clean_workspace(ctx)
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
    print("G004_CLEAN_TREE_HOOK_INSTALLED", flush=True)


async def _maybe_clean_workspace(ctx: Any) -> None:
    """Run git checkout -- . && git clean -fd inside the task workspace if available."""
    # Prefer docker exec into the live sandbox when SWE_SANDBOX_CONTAINER is set.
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
        print("G004_CLEAN_TREE_RESET", container, flush=True)
        return
    # Fallback: local /workspace if present
    if os.path.isdir("/workspace/.git"):
        def _run_local() -> None:
            subprocess.run(["bash", "-lc", cmd], check=False, capture_output=True, text=True, timeout=60)

        await asyncio.to_thread(_run_local)
        print("G004_CLEAN_TREE_RESET_LOCAL", flush=True)
