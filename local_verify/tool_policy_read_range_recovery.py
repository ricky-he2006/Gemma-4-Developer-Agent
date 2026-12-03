"""Repair malformed ranges, then stop returning exact duplicate slices.

This composes two narrowly scoped controls: the exact trailing-quote range
normalization observed in Gemma traces, and a task-local duplicate-range block
after two successful reads without an intervening successful edit.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from functools import wraps
from typing import Any, Callable


_STATS: dict[str, Any] = {
    "enabled": True,
    "mode": "normalize_exact_range_typos_then_block_exact_range_after_two_reads",
    "read_file_calls": 0,
    "normalized_start_line": 0,
    "normalized_end_line": 0,
    "duplicate_reads_blocked": 0,
    "successful_edits": 0,
}


def _line_value(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def _normalize(args: dict[str, Any]) -> dict[str, Any]:
    fixed = dict(args)
    for key in ("start_line", "end_line"):
        typo = key + '"'
        if typo in fixed and key not in fixed:
            value = _line_value(fixed[typo])
            if value is not None:
                del fixed[typo]
                fixed[key] = value
                stat_key = "normalized_" + key
                _STATS[stat_key] += 1
    return fixed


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


class ReadRangeRecovery:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.mutation_epoch = 0

    @staticmethod
    def _ok(result: Any) -> bool:
        value = _decoded(result)
        return bool(value and value.get("status") == "ok")

    def wrap(self, tools: dict[str, Callable]) -> dict[str, Callable]:
        wrapped = dict(tools)
        read_file = tools.get("read_file")
        if read_file:
            @wraps(read_file)
            def guarded_read(filepath: str, start_line: int | None = None,
                             end_line: int | None = None) -> Any:
                _STATS["read_file_calls"] += 1
                identity = json.dumps(
                    [filepath, start_line, end_line, self.mutation_epoch],
                    ensure_ascii=False, separators=(",", ":"),
                )
                digest = hashlib.sha256(identity.encode()).hexdigest()
                self.counts[digest] += 1
                if self.counts[digest] > 2:
                    _STATS["duplicate_reads_blocked"] += 1
                    return {
                        "status": "blocked_duplicate",
                        "error": (
                            "This exact file range has already been returned twice "
                            "since the last successful edit. Do not request it again. "
                            "Use the evidence already in context, inspect a different "
                            "range or file, make a focused edit, or run the named test."
                        ),
                    }
                return read_file(filepath, start_line, end_line)
            wrapped["read_file"] = guarded_read

        edit_file = tools.get("edit_file")
        if edit_file:
            @wraps(edit_file)
            def track_edit(filepath: str, old_string: str, new_string: str,
                           allow_multiple: bool = False) -> Any:
                result = edit_file(filepath, old_string, new_string, allow_multiple)
                if self._ok(result):
                    self.mutation_epoch += 1
                    _STATS["successful_edits"] += 1
                return result
            wrapped["edit_file"] = track_edit
        return wrapped


_INSTANCES: dict[str, ReadRangeRecovery] = {}


def install_tool_policy_guard() -> None:
    from google.adk.tools.function_tool import FunctionTool
    import swegemma.context as context_module

    original_preprocess = FunctionTool._preprocess_args
    if not getattr(original_preprocess, "_range_recovery_installed", False):
        @wraps(original_preprocess)
        def preprocess(self: Any, args: dict[str, Any]) -> dict[str, Any]:
            if getattr(getattr(self, "func", None), "__name__", "") == "read_file":
                args = _normalize(args)
            return original_preprocess(self, args)
        preprocess._range_recovery_installed = True  # type: ignore[attr-defined]
        FunctionTool._preprocess_args = preprocess

    original_create = context_module.SwegemmaContext.create_tools
    if getattr(original_create, "_range_recovery_installed", False):
        return

    @wraps(original_create)
    def create_tools(ctx: Any) -> dict[str, Callable]:
        policy = ReadRangeRecovery()
        task_id = str(getattr(ctx, "task_id", None) or getattr(ctx, "_task_id", "unknown"))
        _INSTANCES[task_id] = policy
        return policy.wrap(original_create(ctx))
    create_tools._range_recovery_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_tools


def tool_policy_stats(task_id: str | None = None) -> dict[str, Any]:
    return dict(_STATS)
