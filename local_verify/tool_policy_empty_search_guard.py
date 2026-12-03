"""Suppress only repeated, exactly identical successful empty searches.

File reads, mutating commands, and searches that returned any output remain
unchanged. An exact empty command may run twice; later repeats return a short
instruction to change the query or inspect the repository.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Callable

from tool_policy_nudge import MUTATING_MARKERS, READ_ONLY_PREFIXES


class EmptySearchGuard:
    def __init__(self) -> None:
        self.epochs: Counter[str] = Counter()
        self.calls: Counter[tuple[str, int]] = Counter()
        self.empty_successes: Counter[tuple[str, int]] = Counter()
        self.stats = {
            "enabled": True,
            "mode": "block_exact_repeat_after_two_successful_empty_read_only_commands",
            "run_command_calls": 0,
            "empty_search_calls": 0,
            "repeated_empty_search_calls_blocked": 0,
        }

    @staticmethod
    def _parsed(result: Any) -> dict[str, Any] | None:
        if isinstance(result, dict):
            return result
        if isinstance(result, str):
            try:
                value = json.loads(result)
                return value if isinstance(value, dict) else None
            except Exception:
                return None
        return None

    def wrap(self, tools: dict[str, Callable]) -> dict[str, Callable]:
        wrapped = dict(tools)
        run_command = tools.get("run_command")
        if not run_command:
            return wrapped

        def guarded_run_command(command: str) -> Any:
            self.stats["run_command_calls"] += 1
            normalized = command.strip()
            low = normalized.lower()
            eligible = (low.startswith(READ_ONLY_PREFIXES) and
                        not any(marker in low for marker in MUTATING_MARKERS))
            if not eligible:
                return run_command(command)
            epoch = self.epochs["workspace"]
            key = (normalized, epoch)
            parsed = None
            if self.calls[key] > 0 and self.empty_successes[key] >= 2:
                self.stats["repeated_empty_search_calls_blocked"] += 1
                return {
                    "status": "blocked_repeated_empty_search",
                    "error": (
                        "This exact read-only search returned no output twice and was not run again. "
                        "Change the search term/path or inspect the relevant implementation file."
                    ),
                }
            result = run_command(command)
            parsed = self._parsed(result)
            self.calls[key] += 1
            if parsed is not None and parsed.get("status") == "ok":
                stdout = parsed.get("stdout")
                stderr = parsed.get("stderr")
                if isinstance(stdout, str) and not stdout.strip() and (not isinstance(stderr, str) or not stderr.strip()):
                    self.empty_successes[key] += 1
                    self.stats["empty_search_calls"] += 1
            return result

        guarded_run_command.__name__ = "run_command"
        guarded_run_command.__doc__ = run_command.__doc__
        wrapped["run_command"] = guarded_run_command

        edit_file = tools.get("edit_file")
        if edit_file:
            def guarded_edit_file(filepath: str, old_string: str, new_string: str,
                                  allow_multiple: bool = False) -> Any:
                result = edit_file(filepath, old_string, new_string, allow_multiple)
                parsed = self._parsed(result)
                if parsed is not None and parsed.get("status") == "ok":
                    self.epochs["workspace"] += 1
                return result
            guarded_edit_file.__name__ = "edit_file"
            guarded_edit_file.__doc__ = edit_file.__doc__
            wrapped["edit_file"] = guarded_edit_file

        write_file = tools.get("write_file")
        if write_file:
            def guarded_write_file(filepath: str, content: str) -> Any:
                result = write_file(filepath, content)
                parsed = self._parsed(result)
                if parsed is not None and parsed.get("status") == "ok":
                    self.epochs["workspace"] += 1
                return result
            guarded_write_file.__name__ = "write_file"
            guarded_write_file.__doc__ = write_file.__doc__
            wrapped["write_file"] = guarded_write_file
        return wrapped


_INSTANCES: dict[str, EmptySearchGuard] = {}


def install_tool_policy_guard() -> None:
    import swegemma.context as context_module
    original = context_module.SwegemmaContext.create_tools
    if getattr(original, "_empty_search_guard_installed", False):
        return

    def create_guarded_tools(ctx: Any) -> dict[str, Callable]:
        guard = EmptySearchGuard()
        task_id = str(getattr(ctx, "task_id", None) or getattr(ctx, "_task_id", "unknown"))
        _INSTANCES[task_id] = guard
        return guard.wrap(original(ctx))

    create_guarded_tools._empty_search_guard_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_guarded_tools


def tool_policy_stats(task_id: str) -> dict[str, Any] | None:
    guard = _INSTANCES.get(task_id)
    return dict(guard.stats) if guard else None
