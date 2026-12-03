"""Optional per-task guard against exact no-progress tool-call repetition.

This module leaves the competition tool signatures and successful tool results
unchanged. It only suppresses an exact duplicate read or clearly read-only shell
command after two identical executions in the same workspace state.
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


class ToolPolicyGuard:
    def __init__(self) -> None:
        self.mutation_epoch = 0
        self.read_counts: Counter[str] = Counter()
        self.command_counts: Counter[str] = Counter()
        self.stats = {
            "enabled": True,
            "read_file_calls": 0,
            "run_command_calls": 0,
            "edit_file_calls": 0,
            "successful_edits": 0,
            "successful_writes": 0,
            "duplicate_read_calls_blocked": 0,
            "duplicate_read_only_commands_blocked": 0,
            "edit_errors": 0,
            "mutation_epoch": 0,
        }

    @staticmethod
    def _fingerprint(value: Any) -> str:
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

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
            def guarded_read_file(
                filepath: str,
                start_line: int | None = None,
                end_line: int | None = None,
            ) -> dict[str, Any]:
                self.stats["read_file_calls"] += 1
                sig = self._fingerprint([filepath, start_line, end_line, self.mutation_epoch])
                self.read_counts[sig] += 1
                if self.read_counts[sig] > 2:
                    self.stats["duplicate_read_calls_blocked"] += 1
                    return {
                        "status": "blocked_duplicate",
                        "error": "This exact file range has already been returned twice without a successful edit. No new read was performed. Choose a different range or file, then make a change, run a focused test, or submit.",
                    }
                return read_file(filepath, start_line, end_line)

            guarded_read_file.__name__ = "read_file"
            guarded_read_file.__doc__ = read_file.__doc__
            wrapped["read_file"] = guarded_read_file

        run_command = tools.get("run_command")
        if run_command:
            def guarded_run_command(command: str) -> dict[str, Any]:
                self.stats["run_command_calls"] += 1
                normalized = command.strip()
                low = normalized.lower()
                is_read_only = low.startswith(READ_ONLY_PREFIXES) and not any(m in low for m in MUTATING_MARKERS)
                if is_read_only:
                    sig = self._fingerprint([normalized, self.mutation_epoch])
                    self.command_counts[sig] += 1
                    if self.command_counts[sig] > 2:
                        self.stats["duplicate_read_only_commands_blocked"] += 1
                        return {
                            "status": "blocked_duplicate",
                            "error": "This exact read-only command already returned its result twice without a successful edit. It was not run again. Use a different query or act on the result.",
                        }
                return run_command(command)

            guarded_run_command.__name__ = "run_command"
            guarded_run_command.__doc__ = run_command.__doc__
            wrapped["run_command"] = guarded_run_command

        edit_file = tools.get("edit_file")
        if edit_file:
            def guarded_edit_file(
                filepath: str,
                old_string: str,
                new_string: str,
                allow_multiple: bool = False,
            ) -> dict[str, Any]:
                self.stats["edit_file_calls"] += 1
                result = edit_file(filepath, old_string, new_string, allow_multiple)
                if self._ok(result):
                    self.mutation_epoch += 1
                    self.stats["successful_edits"] += 1
                    self.stats["mutation_epoch"] = self.mutation_epoch
                else:
                    self.stats["edit_errors"] += 1
                return result

            guarded_edit_file.__name__ = "edit_file"
            guarded_edit_file.__doc__ = edit_file.__doc__
            wrapped["edit_file"] = guarded_edit_file

        write_file = tools.get("write_file")
        if write_file:
            def guarded_write_file(filepath: str, content: str) -> dict[str, Any]:
                result = write_file(filepath, content)
                if self._ok(result):
                    self.mutation_epoch += 1
                    self.stats["successful_writes"] += 1
                    self.stats["mutation_epoch"] = self.mutation_epoch
                return result

            guarded_write_file.__name__ = "write_file"
            guarded_write_file.__doc__ = write_file.__doc__
            wrapped["write_file"] = guarded_write_file

        return wrapped


_GUARDS: dict[str, ToolPolicyGuard] = {}


def install_tool_policy_guard() -> None:
    """Patch context tool creation for this evaluation process only."""
    import swegemma.context as context_module

    original = context_module.SwegemmaContext.create_tools
    if getattr(original, "_policy_guard_installed", False):
        return

    def create_guarded_tools(ctx: Any) -> dict[str, Callable]:
        guard = ToolPolicyGuard()
        task_id = str(getattr(ctx, "task_id", None) or getattr(ctx, "_task_id", "unknown"))
        _GUARDS[task_id] = guard
        return guard.wrap(original(ctx))

    create_guarded_tools._policy_guard_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_guarded_tools


def tool_policy_stats(task_id: str) -> dict[str, Any] | None:
    guard = _GUARDS.get(task_id)
    return dict(guard.stats) if guard else None
