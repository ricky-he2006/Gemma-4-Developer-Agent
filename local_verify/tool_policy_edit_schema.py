"""Add an exact, task-neutral argument example to the edit_file tool schema.

This does not repair or reinterpret malformed edits. It only makes the required
top-level fields explicit in the tool description presented to the model.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


_EXPLICIT_SCHEMA = """

IMPORTANT ARGUMENT FORMAT: provide these as separate top-level fields in the
tool call: filepath (string), old_string (string copied verbatim from the
current file), and new_string (replacement string). Optional allow_multiple is
a boolean. Do not put field labels inside another field's text and do not
combine old_string with new_string. Example shape only:
{"filepath":"pkg/module.py","old_string":"before","new_string":"after"}
"""

_STATS: dict[str, Any] = {
    "enabled": True,
    "mode": "append_explicit_edit_file_top_level_schema_example",
    "tasks_with_tool": 0,
}


def install_tool_policy_guard() -> None:
    import swegemma.context as context_module

    original = context_module.SwegemmaContext.create_tools
    if getattr(original, "_explicit_edit_schema_installed", False):
        return

    def create_tools_with_schema(ctx: Any) -> dict[str, Callable]:
        tools = original(ctx)
        edit = tools.get("edit_file")
        if edit is not None:
            edit.__doc__ = (edit.__doc__ or "") + _EXPLICIT_SCHEMA
            _STATS["tasks_with_tool"] = int(_STATS["tasks_with_tool"]) + 1
        return tools

    create_tools_with_schema._explicit_edit_schema_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_tools_with_schema


def tool_policy_stats(task_id: str | None = None) -> dict[str, Any]:
    return dict(_STATS)
