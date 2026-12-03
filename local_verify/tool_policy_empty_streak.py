"""Bound consecutive unsuccessful grep/rg/find calls without limiting reads.

Eight successful empty search results are allowed per workspace/read epoch.
After that, further grep/rg/find calls are suppressed until a read or mutation
provides new evidence. Nonempty search results reset the streak.
"""
from __future__ import annotations

import json
from typing import Any, Callable

SEARCH_PREFIXES = ("grep ", "rg ", "find ")


class EmptySearchStreak:
    def __init__(self, limit: int = 8) -> None:
        self.limit = limit
        self.empty_streak = 0
        self.stats = {
            "enabled": True,
            "mode": "suppress_grep_rg_find_after_8_consecutive_empty_results_until_read_or_edit",
            "empty_search_limit": limit,
            "run_command_calls": 0,
            "empty_search_results": 0,
            "nonempty_search_results": 0,
            "blocked_search_calls": 0,
            "read_file_calls": 0,
            "successful_edits": 0,
            "empty_streak": 0,
        }

    @staticmethod
    def _parsed(result: Any) -> dict[str, Any] | None:
        if isinstance(result, dict):
            return result
        if isinstance(result, str):
            try:
                parsed = json.loads(result)
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                return None
        return None

    def _reset(self) -> None:
        self.empty_streak = 0
        self.stats["empty_streak"] = 0

    def wrap(self, tools: dict[str, Callable]) -> dict[str, Callable]:
        wrapped = dict(tools)
        run_command = tools.get("run_command")
        if run_command:
            def guarded_run_command(command: str) -> Any:
                self.stats["run_command_calls"] += 1
                low = command.strip().lower()
                if low.startswith(SEARCH_PREFIXES) and self.empty_streak >= self.limit:
                    self.stats["blocked_search_calls"] += 1
                    return {
                        "status": "blocked_empty_search_streak",
                        "error": (
                            "Eight consecutive read-only searches returned no matches. Further grep/rg/find "
                            "calls are paused until new evidence is read or an edit is made. Use read_file on "
                            "the most likely implementation path or inspect the evidence already found."
                        ),
                    }
                result = run_command(command)
                if low.startswith(SEARCH_PREFIXES):
                    parsed = self._parsed(result)
                    stdout = parsed.get("stdout") if parsed else None
                    stderr = parsed.get("stderr") if parsed else None
                    if (parsed and parsed.get("status") == "ok" and isinstance(stdout, str)
                            and not stdout.strip() and (not isinstance(stderr, str) or not stderr.strip())):
                        self.empty_streak += 1
                        self.stats["empty_search_results"] += 1
                    elif parsed and parsed.get("status") == "ok" and isinstance(stdout, str) and stdout.strip():
                        self.stats["nonempty_search_results"] += 1
                        self._reset()
                    self.stats["empty_streak"] = self.empty_streak
                return result
            guarded_run_command.__name__ = "run_command"
            guarded_run_command.__doc__ = run_command.__doc__
            wrapped["run_command"] = guarded_run_command

        read_file = tools.get("read_file")
        if read_file:
            def tracked_read_file(filepath: str, start_line: int | None = None,
                                  end_line: int | None = None) -> Any:
                result = read_file(filepath, start_line, end_line)
                parsed = self._parsed(result)
                if parsed and parsed.get("status") == "ok":
                    self.stats["read_file_calls"] += 1
                    self._reset()
                return result
            tracked_read_file.__name__ = "read_file"
            tracked_read_file.__doc__ = read_file.__doc__
            wrapped["read_file"] = tracked_read_file

        edit_file = tools.get("edit_file")
        if edit_file:
            def tracked_edit_file(filepath: str, old_string: str, new_string: str,
                                  allow_multiple: bool = False) -> Any:
                result = edit_file(filepath, old_string, new_string, allow_multiple)
                parsed = self._parsed(result)
                if parsed and parsed.get("status") == "ok":
                    self.stats["successful_edits"] += 1
                    self._reset()
                return result
            tracked_edit_file.__name__ = "edit_file"
            tracked_edit_file.__doc__ = edit_file.__doc__
            wrapped["edit_file"] = tracked_edit_file

        write_file = tools.get("write_file")
        if write_file:
            def tracked_write_file(filepath: str, content: str) -> Any:
                result = write_file(filepath, content)
                parsed = self._parsed(result)
                if parsed and parsed.get("status") == "ok":
                    self.stats["successful_edits"] += 1
                    self._reset()
                return result
            tracked_write_file.__name__ = "write_file"
            tracked_write_file.__doc__ = write_file.__doc__
            wrapped["write_file"] = tracked_write_file
        return wrapped


_INSTANCES: dict[str, EmptySearchStreak] = {}


def install_tool_policy_guard() -> None:
    import swegemma.context as context_module
    original = context_module.SwegemmaContext.create_tools
    if getattr(original, "_empty_search_streak_installed", False):
        return

    def create_guarded_tools(ctx: Any) -> dict[str, Callable]:
        guard = EmptySearchStreak()
        task_id = str(getattr(ctx, "task_id", None) or getattr(ctx, "_task_id", "unknown"))
        _INSTANCES[task_id] = guard
        return guard.wrap(original(ctx))

    create_guarded_tools._empty_search_streak_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_guarded_tools


def tool_policy_stats(task_id: str) -> dict[str, Any] | None:
    guard = _INSTANCES.get(task_id)
    return dict(guard.stats) if guard else None
