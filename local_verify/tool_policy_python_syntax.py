"""Fast syntax preflight for successful edits to Python files.

The check runs inside the task sandbox and returns only the parser result for
the edited file. It never reads tests, gold patches, or evaluator data.
"""
from __future__ import annotations

import json
import shlex
from functools import wraps
from pathlib import PurePosixPath
from typing import Any, Callable


class PythonSyntaxPreflight:
    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self.stats: dict[str, Any] = {
            "enabled": True,
            "mode": "ast_parse_after_successful_python_edit",
            "python_edits_checked": 0,
            "syntax_passes": 0,
            "syntax_failures": 0,
            "preflight_errors": 0,
        }

    @staticmethod
    def _decoded(result: Any) -> dict[str, Any] | None:
        if isinstance(result, dict):
            return result
        if isinstance(result, str):
            try:
                value = json.loads(result)
                return value if isinstance(value, dict) else None
            except Exception:
                return None
        return None

    def _check(self, filepath: str) -> tuple[bool | None, str]:
        rel = PurePosixPath(filepath)
        if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".py":
            return None, ""
        path_literal = json.dumps(filepath)
        code = (
            "import ast,pathlib; p=pathlib.Path('/workspace')/"
            f"pathlib.PurePosixPath({path_literal}); "
            "ast.parse(p.read_text(encoding='utf-8'), filename=str(p))"
        )
        try:
            result = self.ctx.exec(f"python3 -c {shlex.quote(code)}", timeout=5)
        except Exception as exc:
            return None, f"syntax preflight unavailable: {type(exc).__name__}: {exc}"
        if getattr(result, "timed_out", False):
            return None, "syntax preflight timed out after 5 seconds"
        if getattr(result, "exit_code", 1) == 0:
            return True, ""
        detail = (getattr(result, "stderr", "") or getattr(result, "stdout", "") or "parser failed")
        return False, str(detail)[-1800:]

    def wrap(self, tools: dict[str, Callable]) -> dict[str, Callable]:
        wrapped = dict(tools)
        original = tools.get("edit_file")
        if original is None:
            return wrapped

        @wraps(original)
        def checked_edit(filepath: str, old_string: str, new_string: str,
                         allow_multiple: bool = False) -> Any:
            result = original(filepath, old_string, new_string, allow_multiple)
            parsed = self._decoded(result)
            if not parsed or parsed.get("status") != "ok" or not filepath.endswith(".py"):
                return result
            self.stats["python_edits_checked"] += 1
            passed, detail = self._check(filepath)
            if passed is True:
                self.stats["syntax_passes"] += 1
                return result
            if passed is None:
                self.stats["preflight_errors"] += 1
                parsed["syntax_preflight"] = {
                    "status": "unavailable", "filepath": filepath, "detail": detail,
                }
                return parsed
            self.stats["syntax_failures"] += 1
            parsed["syntax_preflight"] = {
                "status": "failed", "filepath": filepath, "detail": detail,
                "instruction": (
                    "The edit was applied but this Python file does not parse. "
                    "Fix only the reported syntax issue, rerun the syntax check "
                    "implicitly by making another edit, and do not run pytest "
                    "until the syntax preflight passes."
                ),
            }
            return parsed

        wrapped["edit_file"] = checked_edit
        return wrapped


_INSTANCES: dict[str, PythonSyntaxPreflight] = {}


def install_tool_policy_guard() -> None:
    import swegemma.context as context_module

    original = context_module.SwegemmaContext.create_tools
    if getattr(original, "_python_syntax_preflight_installed", False):
        return

    @wraps(original)
    def create_checked_tools(ctx: Any) -> dict[str, Callable]:
        policy = PythonSyntaxPreflight(ctx)
        task_id = str(getattr(ctx, "task_id", None) or getattr(ctx, "_task_id", "unknown"))
        _INSTANCES[task_id] = policy
        return policy.wrap(original(ctx))

    create_checked_tools._python_syntax_preflight_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_checked_tools


def tool_policy_stats(task_id: str) -> dict[str, Any] | None:
    policy = _INSTANCES.get(task_id)
    return dict(policy.stats) if policy else None
