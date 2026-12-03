"""Competition/student tool-schema helpers for acquisition traces."""

from __future__ import annotations

import json
from typing import Any

STUDENT_TOOLS = {
    "run_command",
    "read_file",
    "edit_file",
    "write_file",
    "submit_patch",
    "get_status",
    "search_similar_code",
    "get_code_neighbors",
    "get_code_subgraph",
}

# Required args for tools we distill most heavily.
REQUIRED = {
    "run_command": {"command"},
    "read_file": set(),  # filepath OR path after normalize
    "edit_file": {"old_string", "new_string"},  # + filepath
    "write_file": set(),
    "submit_patch": set(),
}


def parse_args(args: Any) -> dict[str, Any]:
    if args is None:
        return {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return {"raw": args}
    if not isinstance(args, dict):
        return {"raw": args}
    return dict(args)


def normalize_args(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """Map teacher `path` → student `filepath` for file tools."""
    out = dict(args)
    if tool in {"read_file", "edit_file", "write_file"}:
        if "filepath" not in out and "path" in out:
            out["filepath"] = out.pop("path")
        elif "filepath" in out and "path" in out:
            # Prefer filepath; drop redundant path if identical.
            if out["filepath"] == out["path"]:
                out.pop("path")
    return out


def validate_tool_call(tool: str, args: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if tool not in STUDENT_TOOLS:
        errs.append(f"illegal_tool:{tool}")
        return errs
    args = normalize_args(tool, args)
    if tool == "edit_file":
        if "filepath" not in args or not str(args.get("filepath") or "").strip():
            errs.append("edit_file:missing_filepath")
        if "old_string" not in args:
            errs.append("edit_file:missing_old_string")
        if "new_string" not in args:
            errs.append("edit_file:missing_new_string")
        elif args.get("old_string") == args.get("new_string"):
            errs.append("edit_file:noop_identical_strings")
    elif tool == "read_file":
        if "filepath" not in args or not str(args.get("filepath") or "").strip():
            errs.append("read_file:missing_filepath")
    elif tool == "run_command":
        if "command" not in args or not str(args.get("command") or "").strip():
            errs.append("run_command:missing_command")
    elif tool == "write_file":
        if "filepath" not in args and "path" not in args:
            errs.append("write_file:missing_filepath")
        if "content" not in args:
            errs.append("write_file:missing_content")
    return errs


def validate_messages(messages: list[dict[str, Any]], *, max_tools: int = 60) -> dict[str, Any]:
    errors: list[str] = []
    n_tools = 0
    n_edit = 0
    n_submit = 0
    n_pytest = 0
    n_read = 0
    n_search = 0
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = (tc.get("function") or {})
            name = fn.get("name") or tc.get("name") or ""
            args = parse_args(fn.get("arguments") if fn else tc.get("arguments"))
            args_n = normalize_args(name, args)
            errs = validate_tool_call(name, args_n)
            for e in errs:
                errors.append(f"msg{i}:{e}")
            n_tools += 1
            if name == "edit_file":
                n_edit += 1
            elif name == "submit_patch":
                n_submit += 1
            elif name == "read_file":
                n_read += 1
            elif name == "run_command":
                cmd = str(args_n.get("command") or "")
                if "pytest" in cmd:
                    n_pytest += 1
                if any(x in cmd for x in ("grep", "rg ", "find ")):
                    n_search += 1
            elif name in {"search_similar_code", "get_code_neighbors", "get_code_subgraph"}:
                n_search += 1
    if n_tools > max_tools:
        errors.append(f"too_many_tools:{n_tools}>{max_tools}")
    return {
        "ok": not errors,
        "errors": errors,
        "n_tools": n_tools,
        "n_edit": n_edit,
        "n_submit": n_submit,
        "n_pytest": n_pytest,
        "n_read": n_read,
        "n_search": n_search,
    }


def rewrite_messages_schema(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy with normalized tool arguments (path→filepath)."""
    out: list[dict[str, Any]] = []
    for m in messages:
        m2 = dict(m)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc2 = dict(tc)
                fn = dict(tc.get("function") or {})
                name = fn.get("name") or ""
                args = normalize_args(name, parse_args(fn.get("arguments")))
                fn["name"] = name
                fn["arguments"] = args
                tc2["function"] = fn
                tcs.append(tc2)
            m2["tool_calls"] = tcs
        out.append(m2)
    return out
