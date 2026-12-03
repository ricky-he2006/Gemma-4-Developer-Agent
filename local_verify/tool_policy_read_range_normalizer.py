"""Normalize one exact malformed read_file range encoding seen in traces.

Gemma sometimes emits ``start_line\"`` / ``end_line\"`` and decimal strings.
ADK otherwise drops those unknown keys before calling read_file, silently
turning a requested slice into a full-file read.  This adapter only repairs
that unambiguous typo at the FunctionTool boundary; conflicts and other
malformed values are left untouched for the normal schema validator.
"""
from __future__ import annotations

from functools import wraps
from typing import Any


_STATS: dict[str, int | bool | str] = {
    "enabled": True,
    "mode": "normalize_exact_trailing_quote_read_range_keys_and_decimal_strings",
    "calls": 0,
    "normalized_start_line": 0,
    "normalized_end_line": 0,
    "conflicts": 0,
    "invalid_values": 0,
}


def _line_value(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def normalize_read_range_args(args: dict[str, Any]) -> dict[str, Any]:
    """Return args with only the exact known typo repaired, fail closed."""
    normalized = dict(args)
    for canonical in ("start_line", "end_line"):
        typo = canonical + '"'
        if typo not in normalized:
            continue
        if canonical in normalized:
            _STATS["conflicts"] = int(_STATS["conflicts"]) + 1
            continue
        value = _line_value(normalized[typo])
        if value is None:
            _STATS["invalid_values"] = int(_STATS["invalid_values"]) + 1
            continue
        del normalized[typo]
        normalized[canonical] = value
        stat_key = "normalized_" + canonical
        _STATS[stat_key] = int(_STATS[stat_key]) + 1
    return normalized


def install_tool_policy_guard() -> None:
    from google.adk.tools.function_tool import FunctionTool

    original = FunctionTool._preprocess_args
    if getattr(original, "_read_range_normalizer_installed", False):
        return

    @wraps(original)
    def preprocess(self: Any, args: dict[str, Any]) -> dict[str, Any]:
        if getattr(getattr(self, "func", None), "__name__", "") == "read_file":
            _STATS["calls"] = int(_STATS["calls"]) + 1
            args = normalize_read_range_args(args)
        return original(self, args)

    preprocess._read_range_normalizer_installed = True  # type: ignore[attr-defined]
    FunctionTool._preprocess_args = preprocess


def tool_policy_stats(task_id: str | None = None) -> dict[str, Any]:
    return dict(_STATS)
