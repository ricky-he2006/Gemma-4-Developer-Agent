"""Monkeypatch swegemma submit_patch: reject first syntax-invalid .py submission."""
from __future__ import annotations

import ast
import json
from typing import Any

_INSTALLED = False


def _modified_py_files(ctx: Any) -> list[str]:
    """Return workspace-relative paths of modified/added .py files."""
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
            line = int(exc.lineno or 0)
            msg = exc.msg or str(exc)
            return rel, line, msg
    return None


def install_syntax_guard() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from swegemma.tools import execution
    from swegemma.tools.base import error_response, parse_tool_response

    original = execution.submit_patch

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
        # Clean, or retry after a prior reject → allow original submit.
        return original(ctx)

    def make_submit_patch(ctx: Any):
        def submit_patch_tool() -> dict[str, Any]:
            return parse_tool_response(submit_patch_guarded(ctx))

        submit_patch_tool.__name__ = "submit_patch"
        return submit_patch_tool

    execution.submit_patch = submit_patch_guarded  # type: ignore[assignment]
    execution.make_submit_patch = make_submit_patch  # type: ignore[assignment]
    import swegemma.tools as tools_mod

    tools_mod.submit_patch = submit_patch_guarded  # type: ignore[assignment]
    tools_mod.make_submit_patch = make_submit_patch  # type: ignore[assignment]
    _orig_create = tools_mod.create_tools

    def create_tools(ctx: Any):
        d = _orig_create(ctx)
        d["submit_patch"] = make_submit_patch(ctx)
        return d

    tools_mod.create_tools = create_tools  # type: ignore[assignment]
    _INSTALLED = True
    print("SYNTAX_GUARD_INSTALLED", flush=True)
