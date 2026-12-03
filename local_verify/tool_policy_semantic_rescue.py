"""Use the existing code index after a repeated empty exact-symbol search.

This is a task-agnostic locator fallback: it extracts only an identifier from
the model's own grep/rg query and passes it to the same semantic search tool
available to the agent. It never reads gold, tests, or task-specific labels.
"""
from __future__ import annotations

import json
import re
import shlex
from typing import Any, Callable

from tool_policy_nudge import ToolPolicyNudge


IDENTIFIER = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$")


class ToolPolicySemanticRescue(ToolPolicyNudge):
    def __init__(self) -> None:
        super().__init__()
        self.semantic_cache: dict[str, Any] = {}
        self.stats["mode"] = "cached_duplicate_result_plus_semantic_search_after_repeated_empty_query"
        self.stats["semantic_fallback_calls"] = 0
        self.stats["semantic_fallback_with_candidates"] = 0

    @staticmethod
    def _query(command: str) -> str | None:
        if not re.search(r"(?:^|\s)(?:grep|rg)(?:\s|$)", command):
            return None
        try:
            tokens = shlex.split(command)
        except ValueError:
            return None
        pattern = None
        for i, token in enumerate(tokens[:-1]):
            if token == "-e":
                pattern = tokens[i + 1]
                break
        if pattern is None:
            for token in tokens[1:]:
                if token.startswith("-"):
                    continue
                pattern = token
                break
        return pattern if pattern and IDENTIFIER.fullmatch(pattern) else None

    @staticmethod
    def _empty_success(result: Any) -> bool:
        if isinstance(result, dict):
            return result.get("status") == "ok" and not str(result.get("stdout", "")).strip()
        if isinstance(result, str):
            try:
                value = json.loads(result)
                return isinstance(value, dict) and value.get("status") == "ok" and not str(value.get("stdout", "")).strip()
            except Exception:
                return False
        return False

    def wrap(self, tools: dict[str, Callable]) -> dict[str, Callable]:
        wrapped = super().wrap(tools)
        base_run_command = wrapped.get("run_command")
        semantic_search = tools.get("search_similar_code")
        if not base_run_command or not semantic_search:
            self.stats["semantic_tool_available"] = False
            return wrapped

        def rescued_run_command(command: str) -> Any:
            result = base_run_command(command)
            query = self._query(command)
            normalized = command.strip()
            signature = self._fingerprint([normalized, self.mutation_epoch])
            if (query and self._empty_success(result)
                    and self.command_counts[signature] >= 3):
                if signature not in self.semantic_cache:
                    self.stats["semantic_fallback_calls"] += 1
                    candidates = semantic_search(query=query, k=5)
                    self.semantic_cache[signature] = candidates
                    if candidates:
                        self.stats["semantic_fallback_with_candidates"] += 1
                if isinstance(result, dict):
                    result = {
                        **result,
                        "semantic_locator_fallback": self.semantic_cache[signature],
                        "progress_hint": (
                            f"No textual matches for `{query}`. Semantic code candidates are provided; "
                            "inspect the most relevant implementation file or change your search."
                        ),
                    }
                elif isinstance(result, str):
                    result += "\n\nSemantic code candidates: " + json.dumps(self.semantic_cache[signature], ensure_ascii=False)
            return result

        rescued_run_command.__name__ = "run_command"
        rescued_run_command.__doc__ = base_run_command.__doc__
        wrapped["run_command"] = rescued_run_command
        self.stats["semantic_tool_available"] = True
        return wrapped


_RESCUES: dict[str, ToolPolicySemanticRescue] = {}


def install_tool_policy_guard() -> None:
    import swegemma.context as context_module
    original = context_module.SwegemmaContext.create_tools
    if getattr(original, "_semantic_rescue_installed", False):
        return

    def create_rescued_tools(ctx: Any) -> dict[str, Callable]:
        rescue = ToolPolicySemanticRescue()
        task_id = str(getattr(ctx, "task_id", None) or getattr(ctx, "_task_id", "unknown"))
        _RESCUES[task_id] = rescue
        return rescue.wrap(original(ctx))

    create_rescued_tools._semantic_rescue_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_rescued_tools


def tool_policy_stats(task_id: str) -> dict[str, Any] | None:
    rescue = _RESCUES.get(task_id)
    return dict(rescue.stats) if rescue else None
