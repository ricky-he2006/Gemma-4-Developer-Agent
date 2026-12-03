"""Offer a task-neutral AST outline after repeated reads of one Python file."""
from __future__ import annotations

import ast
import json
import re
import shlex
from collections import Counter
from functools import wraps
from typing import Any, Callable


class RepeatedFileOutline:
    def __init__(self, ctx: Any, threshold: int = 3) -> None:
        self.ctx = ctx
        self.problem_statement = str(getattr(ctx, "problem_statement", "") or "")
        self.threshold = threshold
        self.read_counts: Counter[str] = Counter()
        self.full_source: dict[str, str] = {}
        self.outline_emitted: set[str] = set()
        self.stats: dict[str, Any] = {
            "enabled": True,
            "mode": "task_local_ast_outline_after_repeated_same_file_reads",
            "threshold": threshold,
            "read_file_calls": 0,
            "outline_emissions": 0,
            "outline_unavailable": 0,
            "successful_edits": 0,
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

    def _outline(self, filepath: str) -> tuple[str, list[dict[str, Any]]]:
        title = next((line.strip() for line in self.problem_statement.splitlines() if line.strip()), "")
        title_terms = list(dict.fromkeys(
            word.lower() for word in re.findall(r"[A-Za-z_]{4,}", title)
            if word.lower() not in {"issue", "fixes", "fix", "bug", "with", "from", "into", "that", "this"}
        ))[:12]
        code = f"""import ast,json,pathlib
p=pathlib.Path('/workspace')/pathlib.PurePosixPath({json.dumps(filepath)})
source=p.read_text(encoding='utf-8')
t=ast.parse(source, filename=str(p))
rows=[]
for n in t.body:
 if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
  k='async def' if isinstance(n,ast.AsyncFunctionDef) else 'def'
  rows.append(f'{{k}} {{n.name}} (lines {{n.lineno}}-{{getattr(n,"end_lineno",n.lineno)}})')
 elif isinstance(n,ast.ClassDef):
  rows.append(f'class {{n.name}} (lines {{n.lineno}}-{{getattr(n,"end_lineno",n.lineno)}})')
  for m in n.body:
   if isinstance(m,(ast.FunctionDef,ast.AsyncFunctionDef)):
    k='async def' if isinstance(m,ast.AsyncFunctionDef) else 'def'
    rows.append(f'  {{k}} {{n.name}}.{{m.name}} (lines {{m.lineno}}-{{getattr(m,"end_lineno",m.lineno)}})')
print('\\n'.join(rows[:100]))
terms=json.loads({json.dumps(json.dumps(title_terms))})
hits=[]
for i,line in enumerate(source.splitlines(),1):
 matched=[term for term in terms if __import__('re').search(r'\\b'+__import__('re').escape(term)+r'\\b',line,__import__('re').I)]
 if matched: hits.append({{'line':i,'terms':matched,'text':line.strip()[:220]}})
print('\\n__TERM_HITS__\\n'+json.dumps(hits[:30]))
"""
        result = self.ctx.exec(f"python3 -c {shlex.quote(code)}", timeout=5)
        if getattr(result, "timed_out", False):
            raise TimeoutError("AST outline timed out")
        if getattr(result, "exit_code", 1) != 0:
            detail = getattr(result, "stderr", "") or getattr(result, "stdout", "") or "AST parse failed"
            raise SyntaxError(str(detail)[-1200:])
        output = str(getattr(result, "stdout", ""))[:14000]
        outline, marker, hits_json = output.partition("\n__TERM_HITS__\n")
        hits: list[dict[str, Any]] = []
        if marker:
            try:
                parsed_hits = json.loads(hits_json)
                if isinstance(parsed_hits, list):
                    hits = parsed_hits
            except json.JSONDecodeError:
                pass
        self._last_term_hits = hits
        return outline, hits

    def wrap(self, tools: dict[str, Callable]) -> dict[str, Callable]:
        wrapped = dict(tools)
        read_file = tools.get("read_file")
        if read_file:
            @wraps(read_file)
            def outlined_read(filepath: str, start_line: int | None = None,
                              end_line: int | None = None) -> Any:
                result = read_file(filepath, start_line, end_line)
                self.stats["read_file_calls"] += 1
                parsed = self._decoded(result)
                if not parsed or parsed.get("status") != "ok":
                    return result
                self.read_counts[filepath] += 1
                if (filepath.endswith(".py") and self.read_counts[filepath] >= self.threshold
                        and filepath not in self.outline_emitted):
                    try:
                        outline, term_hits = self._outline(filepath)
                    except SyntaxError as exc:
                        outline = f"AST outline unavailable: source currently has {type(exc).__name__} at line {exc.lineno}."
                        term_hits = []
                    except Exception as exc:
                        self.stats["outline_unavailable"] += 1
                        outline = f"AST outline unavailable: {type(exc).__name__}: {exc}"
                        term_hits = []
                    parsed["file_navigation_outline"] = {
                        "filepath": filepath,
                        "reads_of_this_file": self.read_counts[filepath],
                        "symbols": outline,
                        "issue_title_source_matches": term_hits,
                        "next_step": (
                            "Navigation aid only, generated from this task's issue title and current file. "
                            "Choose one specific definition to inspect, then make the smallest "
                            "evidence-based edit or run a focused test; avoid rereading broad ranges."
                        ),
                    }
                    self.outline_emitted.add(filepath)
                    self.stats["outline_emissions"] += 1
                    return parsed
                return result
            wrapped["read_file"] = outlined_read

        edit_file = tools.get("edit_file")
        if edit_file:
            @wraps(edit_file)
            def track_edit(filepath: str, old_string: str, new_string: str,
                           allow_multiple: bool = False) -> Any:
                result = edit_file(filepath, old_string, new_string, allow_multiple)
                parsed = self._decoded(result)
                if parsed and parsed.get("status") == "ok":
                    self.stats["successful_edits"] += 1
                    self.read_counts[filepath] = 0
                    self.outline_emitted.discard(filepath)
                return result
            wrapped["edit_file"] = track_edit
        return wrapped


_INSTANCES: dict[str, RepeatedFileOutline] = {}


def install_tool_policy_guard() -> None:
    import swegemma.context as context_module

    original = context_module.SwegemmaContext.create_tools
    if getattr(original, "_file_outline_installed", False):
        return

    @wraps(original)
    def create_outlined_tools(ctx: Any) -> dict[str, Callable]:
        policy = RepeatedFileOutline(ctx)
        task_id = str(getattr(ctx, "task_id", None) or getattr(ctx, "_task_id", "unknown"))
        _INSTANCES[task_id] = policy
        return policy.wrap(original(ctx))

    create_outlined_tools._file_outline_installed = True  # type: ignore[attr-defined]
    context_module.SwegemmaContext.create_tools = create_outlined_tools


def tool_policy_stats(task_id: str) -> dict[str, Any] | None:
    policy = _INSTANCES.get(task_id)
    return dict(policy.stats) if policy else None
