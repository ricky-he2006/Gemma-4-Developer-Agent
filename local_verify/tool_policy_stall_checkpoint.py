"""One-time runtime checkpoint for investigations stalled before first edit."""
from __future__ import annotations

import json
from functools import wraps
from typing import Any, Callable


CHECKPOINT = (
    "PROGRESS CHECKPOINT: substantial time has passed and no edit has succeeded. "
    "Use the implementation evidence already collected. Make a minimal change "
    "only if that evidence supports it. If one specific fact is missing, do one "
    "targeted source read to answer that question; then edit, run one focused "
    "test, and submit the patch. Avoid another broad or repeated search. The "
    "task deadline and correctness requirements are unchanged."
)


class StallCheckpoint:
    def __init__(self, ctx: Any, threshold_seconds: int = 150) -> None:
        self.ctx = ctx
        self.threshold_seconds = threshold_seconds
        self.successful_edits = 0
        self.checkpoint_emitted = False
        self.stats: dict[str, Any] = {
            "enabled": True,
            "mode": "one_time_checkpoint_after_150s_without_successful_edit",
            "threshold_seconds": threshold_seconds,
            "checkpoint_emitted": False,
            "elapsed_seconds_at_checkpoint": None,
            "successful_edits": 0,
            "edit_errors": 0,
        }

    @staticmethod
    def _decoded(result: Any) -> dict[str, Any] | None:
        if isinstance(result, dict):
            return result
        if isinstance(result, str):
            try:
                value = json.loads(result)
                return value if isinstance(value, dict) else None
            except Exception:
                return None
        return None

    @classmethod
    def _success(cls, result: Any) -> bool:
        parsed = cls._decoded(result)
        return bool(parsed and parsed.get("status") == "ok")

    def _attach_if_stalled(self, result: Any) -> Any:
        elapsed = float(getattr(self.ctx, "elapsed_seconds", 0.0) or 0.0)
        if (self.checkpoint_emitted or self.successful_edits
                or elapsed < self.threshold_seconds):
            return result
        parsed = self._decoded(result)
        if parsed is not None:
            result = {**parsed, "progress_checkpoint": CHECKPOINT,
                      "progress_checkpoint_elapsed_seconds": round(elapsed, 1)}
        elif isinstance(result, str):
            result = result + "\n\n" + CHECKPOINT
        else:
            result = {"tool_result": result, "progress_checkpoint": CHECKPOINT,
                      "progress_checkpoint_elapsed_seconds": round(elapsed, 1)}
        self.checkpoint_emitted = True
        self.stats["checkpoint_emitted"] = True
        self.stats["elapsed_seconds_at_checkpoint"] = round(elapsed, 1)
        return result

    def wrap(self, tools: dict[str, Callable]) -> dict[str, Callable]:
        wrapped = dict(tools)
        for name in ("read_file", "run_command", "search_similar_code",
                     "get_code_neighbors", "get_code_subgraph"):
            original = tools.get(name)
            if original is None:
                continue

            def make_wrapper(tool_name: str, fn: Callable) -> Callable:
                @wraps(fn)
                def checkpointed(*args: Any, **kwargs: Any) -> Any:
                    return self._attach_if_stalled(fn(*args, **kwargs))
                return checkpointed

            wrapped[name] = make_wrapper(name, original)

        for name in ("edit_file", "write_file"):
            original = tools.get(name)
            if original is None:
                continue

            def make_mutation_wrapper(tool_name: str, fn: Callable) -> Callable:
                @wraps(fn)
                def tracked(*args: Any, **kwargs: Any) -> Any:
                    result = fn(*args, **kwargs)
                    if self._success(result):
                        self.successful_edits += 1
                        self.stats["successful_edits"] = self.successful_edits
                        return result
                    self.stats["edit_errors"] += 1
                    return self._attach_if_stalled(result)
                return tracked

            wrapped[name] = make_mutation_wrapper(name, original)
        return wrapped


_INSTANCES: dict[str, StallCheckpoint] = {}


def install_tool_policy_guard() -> None:
    import swegemma.context as context_module

    original = context_module.SwegemmaContext.create_tools
    if getattr(original, "_stall_checkpoint_installed", False):
        return

    def create_checkpointed_tools(ctx: Any) -> dict[str, Callable]:
        checkpoint = StallCheckpoint(ctx)
        task_id = str(getattr(ctx, "task_id", None) or getattr(ctx, "_task_id", "unknown"))
        _INSTANCES[task_id] = checkpoint
        return checkpoint.wrap(original(ctx))

    create_checkpointed_tools._stall_checkpoint_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_checkpointed_tools


def tool_policy_stats(task_id: str) -> dict[str, Any] | None:
    checkpoint = _INSTANCES.get(task_id)
    return dict(checkpoint.stats) if checkpoint else None
