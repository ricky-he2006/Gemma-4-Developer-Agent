"""Zero-prompt wrappers: consecutive loop-breaker + ast.parse submit_patch guard.

Installed via PYTHONPATH sitecustomize before swegemma tool binding.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any, Callable

_INSTALLED = False
DUP_MSG = "Duplicate tool call blocked—inspect a different file/line range or apply your edit."


def _norm_args(kwargs: dict) -> str:
    def clean(v: Any) -> Any:
        if isinstance(v, str):
            return re.sub(r"\s+", " ", v).strip()
        if isinstance(v, dict):
            return {k: clean(v[k]) for k in sorted(v)}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v

    try:
        return json.dumps(clean(dict(kwargs)), sort_keys=True, default=str)
    except Exception:
        return repr(kwargs)


def _modified_py_files(ctx: Any) -> list[str]:
    cmd = (
        "cd /workspace && "
        "(git diff --name-only --diff-filter=ACMR _swegemma_baseline 2>/dev/null "
        "|| git diff --name-only --diff-filter=ACMR HEAD); "
        "(git ls-files --others --exclude-standard)"
    )
    res = ctx.docker.exec(ctx.container_id, cmd)
    if res.exit_code != 0:
        return []
    files = []
    for line in (res.stdout or "").splitlines():
        p = line.strip()
        if p.endswith(".py"):
            files.append(p)
    return sorted(set(files))


def _read_workspace_file(ctx: Any, rel: str) -> str | None:
    import shlex

    code = (
        "from pathlib import Path; import sys; "
        f"sys.stdout.write(Path('/workspace', {rel!r}).read_text(encoding='utf-8', errors='replace'))"
    )
    res = ctx.docker.exec(ctx.container_id, "python3 -c " + shlex.quote(code))
    if res.exit_code != 0:
        return None
    return res.stdout


def _first_syntax_error(ctx: Any) -> tuple[str, int, str] | None:
    for rel in _modified_py_files(ctx):
        src = _read_workspace_file(ctx, rel)
        if src is None:
            continue
        try:
            ast.parse(src, filename=rel)
        except SyntaxError as exc:
            return rel, int(exc.lineno or 0), (exc.msg or str(exc))
    return None


def _wrap_loop_breaker(name: str, fn: Callable, ctx: Any) -> Callable:
    from swegemma.tools.base import error_response, parse_tool_response

    def wrapped(**kwargs):
        key = (name, _norm_args(kwargs))
        prev = getattr(ctx, "_last_tool_call_key", None)
        if prev == key:
            print(f"LOOP_BREAKER_BLOCK {name}", flush=True)
            return parse_tool_response(
                error_response(error_type="DuplicateToolCall", error_message=DUP_MSG)
            )
        ctx._last_tool_call_key = key
        return fn(**kwargs)

    wrapped.__name__ = name
    wrapped.__doc__ = getattr(fn, "__doc__", None)
    return wrapped


def install_guards() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from swegemma.tools import execution
    from swegemma.tools.base import error_response, parse_tool_response
    import swegemma.tools as tools_mod

    original_submit = execution.submit_patch

    def submit_patch_guarded(ctx: Any) -> str:
        rejects = int(getattr(ctx, "_syntax_guard_rejects", 0) or 0)
        err = _first_syntax_error(ctx)
        if err is not None and rejects < 1:
            rel, line, msg = err
            ctx._syntax_guard_rejects = rejects + 1
            print(f"SYNTAX_GUARD_REJECT file={rel} line={line}", flush=True)
            return error_response(
                error_type="SyntaxError",
                error_message=f"SyntaxError in {rel} line {line}: {msg}. Fix syntax before submitting.",
            )
        # mark non-duplicate for submit (args empty)
        ctx._last_tool_call_key = ("submit_patch", "")
        return original_submit(ctx)

    def make_submit_patch(ctx: Any):
        def submit_patch_tool() -> dict[str, Any]:
            return parse_tool_response(submit_patch_guarded(ctx))

        submit_patch_tool.__name__ = "submit_patch"
        return submit_patch_tool

    execution.submit_patch = submit_patch_guarded  # type: ignore[assignment]
    execution.make_submit_patch = make_submit_patch  # type: ignore[assignment]
    tools_mod.submit_patch = submit_patch_guarded  # type: ignore[assignment]
    tools_mod.make_submit_patch = make_submit_patch  # type: ignore[assignment]

    _orig_create = tools_mod.create_tools

    def create_tools(ctx: Any):
        d = _orig_create(ctx)
        # Force guarded submit
        d["submit_patch"] = make_submit_patch(ctx)
        # Loop-breaker on mutating / read tools (not submit — handled above)
        for name in ("run_command", "read_file", "edit_file", "write_file", "get_status"):
            if name in d and callable(d[name]):
                d[name] = _wrap_loop_breaker(name, d[name], ctx)
        # Do not unregister here — yaml declaration controls exposure; keep graph
        # factories unused when not listed in agent yaml.
        return d

    tools_mod.create_tools = create_tools  # type: ignore[assignment]
    _INSTALLED = True
    print("GUARDS_INSTALLED loop_breaker+ast_parse", flush=True)
