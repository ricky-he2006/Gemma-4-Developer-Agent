"""Progress-preserving nudge for repeated identical read-only tool calls.

Unlike the historical duplicate guard, this module never removes a prior
successful tool result from the model context. After two identical calls in
the same workspace state, it replays the cached result and adds a concise
notice that no new information was produced.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Any, Callable


READ_ONLY_PREFIXES = (
    "grep ", "rg ", "find ", "cat ", "head ", "tail ", "nl ",
    "git status", "git diff", "git show ",
)
MUTATING_MARKERS = (">", "rm ", "mv ", "cp ", "touch ", "sed -i", "tee ", "apply_patch")
NOTICE = (
    "This exact read/search result was already returned. Keep the result above, "
    "change the query or inspect the most relevant file, then proceed toward an edit."
)


class ToolPolicyNudge:
    def __init__(self) -> None:
        self.mutation_epoch = 0
        self.read_counts: Counter[str] = Counter()
        self.command_counts: Counter[str] = Counter()
        self.read_cache: dict[str, Any] = {}
        self.command_cache: dict[str, Any] = {}
        self.stats = {
            "enabled": True,
            "mode": "cached_result_plus_progress_nudge_after_two_calls",
            "read_file_calls": 0,
            "run_command_calls": 0,
            "edit_file_calls": 0,
            "successful_edits": 0,
            "duplicate_reads_nudged": 0,
            "duplicate_read_only_commands_nudged": 0,
            "edit_errors": 0,
            "mutation_epoch": 0,
        }

    @staticmethod
    def _fingerprint(value: Any) -> str:
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    @staticmethod
    def _with_notice(result: Any) -> Any:
        if isinstance(result, dict):
            return {**result, "progress_hint": NOTICE}
        if isinstance(result, str):
            try:
                decoded = json.loads(result)
                if isinstance(decoded, dict):
                    return {**decoded, "progress_hint": NOTICE}
            except Exception:
                pass
            return result + "\n\n" + NOTICE
        return result

    @staticmethod
    def _ok(result: Any) -> bool:
        if isinstance(result, dict):
            return result.get("status") == "ok"
        if isinstance(result, str):
            try:
                decoded = json.loads(result)
                return isinstance(decoded, dict) and decoded.get("status") == "ok"
            except Exception:
                return False
        return False

    def wrap(self, tools: dict[str, Callable]) -> dict[str, Callable]:
        wrapped = dict(tools)
        read_file = tools.get("read_file")
        if read_file:
            def nudged_read_file(filepath: str, start_line: int | None = None,
                                 end_line: int | None = None) -> Any:
                self.stats["read_file_calls"] += 1
                sig = self._fingerprint([filepath, start_line, end_line, self.mutation_epoch])
                self.read_counts[sig] += 1
                if sig in self.read_cache and self.read_counts[sig] > 2:
                    self.stats["duplicate_reads_nudged"] += 1
                    return self._with_notice(self.read_cache[sig])
                result = read_file(filepath, start_line, end_line)
                if self._ok(result):
                    self.read_cache[sig] = result
                return result
            nudged_read_file.__name__ = "read_file"
            nudged_read_file.__doc__ = read_file.__doc__
            wrapped["read_file"] = nudged_read_file

        run_command = tools.get("run_command")
        if run_command:
            def nudged_run_command(command: str) -> Any:
                self.stats["run_command_calls"] += 1
                normalized = command.strip()
                low = normalized.lower()
                is_read_only = low.startswith(READ_ONLY_PREFIXES) and not any(
                    marker in low for marker in MUTATING_MARKERS
                )
                if not is_read_only:
                    return run_command(command)
                sig = self._fingerprint([normalized, self.mutation_epoch])
                self.command_counts[sig] += 1
                if sig in self.command_cache and self.command_counts[sig] > 2:
                    self.stats["duplicate_read_only_commands_nudged"] += 1
                    return self._with_notice(self.command_cache[sig])
                result = run_command(command)
                if self._ok(result):
                    self.command_cache[sig] = result
                return result
            nudged_run_command.__name__ = "run_command"
            nudged_run_command.__doc__ = run_command.__doc__
            wrapped["run_command"] = nudged_run_command

        edit_file = tools.get("edit_file")
        if edit_file:
            def tracked_edit_file(filepath: str, old_string: str, new_string: str,
                                  allow_multiple: bool = False) -> Any:
                self.stats["edit_file_calls"] += 1
                result = edit_file(filepath, old_string, new_string, allow_multiple)
                if self._ok(result):
                    self.mutation_epoch += 1
                    self.stats["successful_edits"] += 1
                    self.stats["mutation_epoch"] = self.mutation_epoch
                else:
                    self.stats["edit_errors"] += 1
                return result
            tracked_edit_file.__name__ = "edit_file"
            tracked_edit_file.__doc__ = edit_file.__doc__
            wrapped["edit_file"] = tracked_edit_file
        return wrapped


_NUDGES: dict[str, ToolPolicyNudge] = {}


def install_tool_policy_guard() -> None:
    import swegemma.context as context_module
    original = context_module.SwegemmaContext.create_tools
    if getattr(original, "_policy_nudge_installed", False):
        return

    def create_nudged_tools(ctx: Any) -> dict[str, Callable]:
        nudge = ToolPolicyNudge()
        task_id = str(getattr(ctx, "task_id", None) or getattr(ctx, "_task_id", "unknown"))
        _NUDGES[task_id] = nudge
        return nudge.wrap(original(ctx))

    create_nudged_tools._policy_nudge_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_nudged_tools


def tool_policy_stats(task_id: str) -> dict[str, Any] | None:
    nudge = _NUDGES.get(task_id)
    return dict(nudge.stats) if nudge else None
