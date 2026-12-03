"""Procedural checkpoint after edits and focused test failures.

This policy provides no task-specific hints. It only reinforces the existing
edit -> focused test -> one evidence-based repair -> submit workflow.
"""
from __future__ import annotations

import json
from functools import wraps
from typing import Any, Callable


AFTER_EDIT = (
    "CHECKPOINT: this edit was accepted. Run the single most relevant existing "
    "focused test now. If it fails, use the failure output for at most one "
    "targeted correction, rerun that same test once, then submit the patch. "
    "Do not broaden exploration unless the test output identifies a specific gap."
)
AFTER_TEST_FAILURE = (
    "CHECKPOINT: this focused test failed. Diagnose only from this failure "
    "output; make at most one targeted correction and rerun the same test once. "
    "Then submit the patch. Do not start a broad test suite."
)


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


def _append(result: Any, key: str, message: str) -> Any:
    parsed = _decoded(result)
    if parsed is not None:
        return {**parsed, key: message}
    if isinstance(result, str):
        return result + "\n\n" + message
    return {"tool_result": result, key: message}


def _ok(result: Any) -> bool:
    parsed = _decoded(result)
    return bool(parsed and parsed.get("status") == "ok")


class PostEditCheckpoint:
    def __init__(self) -> None:
        self.successful_edits = 0
        self.after_edit_emitted = False
        self.failed_test_emitted = False
        self.stats: dict[str, Any] = {
            "enabled": True,
            "mode": "post_successful_edit_and_first_focused_test_failure",
            "successful_edits": 0,
            "after_edit_checkpoint_emitted": False,
            "focused_test_failures": 0,
            "test_failure_checkpoint_emitted": False,
        }

    def wrap(self, tools: dict[str, Callable]) -> dict[str, Callable]:
        wrapped = dict(tools)
        for name in ("edit_file", "write_file"):
            fn = tools.get(name)
            if fn is None:
                continue

            def make_edit_wrapper(original: Callable) -> Callable:
                @wraps(original)
                def tracked(*args: Any, **kwargs: Any) -> Any:
                    result = original(*args, **kwargs)
                    if _ok(result):
                        self.successful_edits += 1
                        self.stats["successful_edits"] = self.successful_edits
                        if not self.after_edit_emitted:
                            self.after_edit_emitted = True
                            self.stats["after_edit_checkpoint_emitted"] = True
                            return _append(result, "workflow_checkpoint", AFTER_EDIT)
                    return result
                return tracked

            wrapped[name] = make_edit_wrapper(fn)

        fn = tools.get("run_command")
        if fn is not None:
            @wraps(fn)
            def tracked_command(*args: Any, **kwargs: Any) -> Any:
                command = kwargs.get("command")
                if command is None and args:
                    command = args[0]
                result = fn(*args, **kwargs)
                if (self.successful_edits and not self.failed_test_emitted
                        and isinstance(command, str)
                        and "pytest" in command.lower() and not _ok(result)):
                    self.failed_test_emitted = True
                    self.stats["focused_test_failures"] += 1
                    self.stats["test_failure_checkpoint_emitted"] = True
                    return _append(result, "workflow_checkpoint", AFTER_TEST_FAILURE)
                if (self.successful_edits and isinstance(command, str)
                        and "pytest" in command.lower() and not _ok(result)):
                    self.stats["focused_test_failures"] += 1
                return result
            wrapped["run_command"] = tracked_command
        return wrapped


_INSTANCES: dict[str, PostEditCheckpoint] = {}


def install_tool_policy_guard() -> None:
    import swegemma.context as context_module

    original = context_module.SwegemmaContext.create_tools
    if getattr(original, "_post_edit_checkpoint_installed", False):
        return

    @wraps(original)
    def create_checkpointed_tools(ctx: Any) -> dict[str, Callable]:
        policy = PostEditCheckpoint()
        task_id = str(getattr(ctx, "task_id", None) or getattr(ctx, "_task_id", "unknown"))
        _INSTANCES[task_id] = policy
        return policy.wrap(original(ctx))

    create_checkpointed_tools._post_edit_checkpoint_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_checkpointed_tools


def tool_policy_stats(task_id: str) -> dict[str, Any] | None:
    policy = _INSTANCES.get(task_id)
    return dict(policy.stats) if policy else None
