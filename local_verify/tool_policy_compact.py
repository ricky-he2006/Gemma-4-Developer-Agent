"""Compact repeated successful read/search results without blocking the call.

The first two identical results remain in model context. Later identical
read-only calls receive a short notice and a digest pointing back to the
already-returned result, reducing duplicate prompt growth while preserving the
underlying tool-call interface.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any, Callable

from tool_policy_nudge import MUTATING_MARKERS, READ_ONLY_PREFIXES


class CompactDuplicateResults:
    def __init__(self) -> None:
        self.mutation_epoch = 0
        self.read_counts: Counter[str] = Counter()
        self.command_counts: Counter[str] = Counter()
        self.read_cache: dict[str, Any] = {}
        self.command_cache: dict[str, Any] = {}
        self.stats = {
            "enabled": True,
            "mode": "compact_duplicate_after_two_identical_successful_calls",
            "read_file_calls": 0,
            "run_command_calls": 0,
            "edit_file_calls": 0,
            "successful_edits": 0,
            "duplicate_reads_compacted": 0,
            "duplicate_read_only_commands_compacted": 0,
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

    @staticmethod
    def _compact(result: Any) -> dict[str, str]:
        if isinstance(result, str):
            raw = result.encode("utf-8", "replace")
        else:
            raw = json.dumps(result, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        return {
            "status": "duplicate_result_compacted",
            "previous_result_sha256": hashlib.sha256(raw).hexdigest(),
            "progress_hint": (
                "This identical successful read/search result was already returned earlier in this task. "
                "Use that earlier evidence; change the query or inspect/edit the relevant implementation."
            ),
        }

    def wrap(self, tools: dict[str, Callable]) -> dict[str, Callable]:
        wrapped = dict(tools)
        read_file = tools.get("read_file")
        if read_file:
            def compact_read_file(filepath: str, start_line: int | None = None,
                                  end_line: int | None = None) -> Any:
                self.stats["read_file_calls"] += 1
                sig = self._fingerprint([filepath, start_line, end_line, self.mutation_epoch])
                self.read_counts[sig] += 1
                if sig in self.read_cache and self.read_counts[sig] > 2:
                    self.stats["duplicate_reads_compacted"] += 1
                    return self._compact(self.read_cache[sig])
                result = read_file(filepath, start_line, end_line)
                if self._ok(result):
                    self.read_cache[sig] = result
                return result
            compact_read_file.__name__ = "read_file"
            compact_read_file.__doc__ = read_file.__doc__
            wrapped["read_file"] = compact_read_file

        run_command = tools.get("run_command")
        if run_command:
            def compact_run_command(command: str) -> Any:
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
                    self.stats["duplicate_read_only_commands_compacted"] += 1
                    return self._compact(self.command_cache[sig])
                result = run_command(command)
                if self._ok(result):
                    self.command_cache[sig] = result
                return result
            compact_run_command.__name__ = "run_command"
            compact_run_command.__doc__ = run_command.__doc__
            wrapped["run_command"] = compact_run_command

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


_INSTANCES: dict[str, CompactDuplicateResults] = {}


def install_tool_policy_guard() -> None:
    import swegemma.context as context_module
    original = context_module.SwegemmaContext.create_tools
    if getattr(original, "_compact_duplicates_installed", False):
        return

    def create_compact_tools(ctx: Any) -> dict[str, Callable]:
        policy = CompactDuplicateResults()
        task_id = str(getattr(ctx, "task_id", None) or getattr(ctx, "_task_id", "unknown"))
        _INSTANCES[task_id] = policy
        return policy.wrap(original(ctx))

    create_compact_tools._compact_duplicates_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_compact_tools


def tool_policy_stats(task_id: str) -> dict[str, Any] | None:
    policy = _INSTANCES.get(task_id)
    return dict(policy.stats) if policy else None
