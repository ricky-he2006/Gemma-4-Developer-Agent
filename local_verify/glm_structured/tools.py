"""Tool schemas and sandbox-backed execution for structured teacher roles."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .patch_contract import (
    extract_target_paths,
    path_was_inspected,
    validate_patch_contract,
)
from .sandbox import Sandbox
from .stagnation import StagnationDetector
from .task_state import TaskState

# Tools available to Locator / RCA (read-only + search/shell; no edits).
READ_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in /workspace (offline). Prefer targeted grep/find/pytest.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file slice from the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Finish this phase and return structured JSON result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "result_json": {
                        "type": "string",
                        "description": "JSON object string with the phase result.",
                    },
                },
                "required": ["result_json"],
            },
        },
    },
]

SOLVER_TOOLS = READ_TOOLS[:-1] + [
    {
        "type": "function",
        "function": {
            "name": "set_patch_contract",
            "description": (
                "REQUIRED before any edit. Commit a concrete patch contract "
                "(root cause, evidence, intent, invariants, target, test plan). "
                "Edits are blocked until this succeeds."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "contract_json": {
                        "type": "string",
                        "description": (
                            "JSON object with keys: root_cause, evidence (list>=2), "
                            "patch_intent, invariants, target, test_plan"
                        ),
                    },
                },
                "required": ["contract_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_test_failure",
            "description": (
                "REQUIRED after a failed pytest that followed an edit, before "
                "another edit_file. Explain why the hypothesis/implementation was wrong."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "wrong_assumption": {"type": "string"},
                    "observed_failure": {"type": "string"},
                    "revised_intent": {"type": "string"},
                },
                "required": ["wrong_assumption", "observed_failure", "revised_intent"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace an exact unique old_string with new_string. "
                "Blocked until set_patch_contract succeeds; blocked again after a "
                "failed post-edit test until explain_test_failure."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a new file (avoid unless necessary). Do not write tests. Same gates as edit_file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_patch",
            "description": "Submit the current working-tree diff and end the solver phase.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                },
                "required": [],
            },
        },
    },
    READ_TOOLS[-1],  # finish also allowed for early structured exit
]


def _classify_command(command: str) -> str:
    c = command or ""
    if re.search(r"\bpytest\b", c):
        return "pytest"
    if re.search(r"\b(grep|rg|find)\b", c):
        return "search"
    return "shell"


def execute_tool(
    name: str,
    args: dict[str, Any],
    sandbox: Sandbox,
    state: TaskState,
    stagnation: StagnationDetector,
    *,
    allow_edit: bool,
) -> tuple[str, dict[str, Any]]:
    """Execute one tool. Returns (observation_text, event_meta)."""
    meta: dict[str, Any] = {"tool": name, "args": args}
    hyp = state.current_hypothesis or state.root_cause or ""

    if name == "run_command":
        command = str(args.get("command") or "")
        # Hard bans: network/package install / gold hunting.
        banned = ("pip install", "curl ", "wget ", "apt-get", "npm install", "git clone")
        if any(b in command for b in banned):
            obs = json.dumps({"error": "command blocked (offline / policy)"})
            meta["blocked"] = True
            return obs, meta
        kind = _classify_command(command)
        # After patch contract: collapse search. Before contract: still cap thrash.
        if (
            allow_edit
            and state.phase in {
                "solver", "solver_feedback_recovery", "repair",
                "diagnosed", "contracted",
            }
            and kind in {"search", "shell"}
        ):
            if state.patch_contract and state.post_contract_reads >= 4:
                meta["blocked"] = True
                return json.dumps({
                    "error": "post-contract exploration exhausted. "
                             "Call edit_file now (or explain_test_failure if blocked), "
                             "then pytest / submit_patch.",
                    "contract_target": (state.patch_contract or {}).get("target"),
                }), meta
            if (
                not state.patch_contract
                and state.root_cause
                and state.explore_since_edit >= 4
            ):
                meta["blocked"] = True
                return json.dumps({
                    "error": "search blocked: call set_patch_contract with concrete "
                             "evidence, then edit_file. Vague exploration is not allowed.",
                }), meta
        res = sandbox.exec(command, timeout=300 if kind == "pytest" else 120)
        stagnation.record(kind, f"run:{command[:200]}", state.phase, hyp)
        if kind in {"search", "shell"} and state.phase in {
            "solver", "repair", "diagnosed", "contracted"
        }:
            state.explore_since_edit += 1
            if state.patch_contract:
                state.post_contract_reads += 1
        if kind == "pytest":
            out = res.get("output") or ""
            summary = _pytest_summary(out, res.get("exit_code"))
            state.record_test(command, summary)
            if res.get("exit_code") == 0 and re.search(r"\d+ passed", out):
                stagnation.record_pytest_pass()
                state.current_failures = []
                state.needs_failure_explanation = False
            else:
                fail_sig = _failure_signature(out)
                stagnation.record_pytest_failure(fail_sig)
                if fail_sig:
                    state.current_failures = [fail_sig[:500]]
                # If we already edited under a contract, require an explanation
                # before another edit.
                if state.edits and state.patch_contract:
                    state.needs_failure_explanation = True
        obs = json.dumps(res)[:20000]
        return obs, meta

    if name == "set_patch_contract":
        if not allow_edit:
            return json.dumps({"error": "patch contract only in solver/repair"}), meta
        contract, err = validate_patch_contract(
            args.get("contract_json") or args,
            files_read=list(state.files_already_inspected),
        )
        if err:
            meta["blocked"] = True
            meta["localization_gate"] = True
            return json.dumps({
                "error": f"invalid patch contract: {err}",
                "required_keys": [
                    "root_cause", "evidence", "patch_intent",
                    "invariants", "target", "test_plan",
                ],
                "files_already_inspected": list(state.files_already_inspected)[:30],
                "hint": (
                    "Read the concrete .py file you intend to edit, put that "
                    "path in target (e.g. pkg/mod.py::symbol), and cite it in evidence."
                ),
            }), meta
        state.set_patch_contract(contract)  # type: ignore[arg-type]
        stagnation.record("other", "set_patch_contract", state.phase, hyp)
        meta["contract_set"] = True
        return json.dumps({
            "status": "patch_contract_accepted",
            "contract": contract,
            "localization_ok": True,
            "next": (
                "edit_file ONLY on contract target_paths "
                f"{contract.get('target_paths')}, then test_plan."
            ),
        }), meta

    if name == "explain_test_failure":
        if not allow_edit:
            return json.dumps({"error": "explain_test_failure only in solver/repair"}), meta
        wrong = str(args.get("wrong_assumption") or "").strip()
        observed = str(args.get("observed_failure") or "").strip()
        revised = str(args.get("revised_intent") or "").strip()
        if len(wrong) < 15 or len(observed) < 10 or len(revised) < 15:
            meta["blocked"] = True
            return json.dumps({
                "error": "explanation too thin — need concrete wrong_assumption, "
                         "observed_failure, and revised_intent",
            }), meta
        state.last_failure_explanation = (
            f"wrong={wrong[:400]} | observed={observed[:400]} | revised={revised[:400]}"
        )
        state.needs_failure_explanation = False
        state.current_hypothesis = revised[:800]
        if state.patch_contract:
            state.patch_contract = dict(state.patch_contract)
            state.patch_contract["patch_intent"] = revised[:1500]
        stagnation.record("other", "explain_test_failure", state.phase, hyp)
        return json.dumps({
            "status": "failure_explained",
            "next": "Apply one focused edit_file implementing revised_intent, then retest.",
        }), meta

    if name == "read_file":
        path = str(args.get("path") or "")
        # Post-contract global read budget (collapse exploration).
        if (
            allow_edit
            and state.patch_contract
            and state.post_contract_reads >= 4
            and state.phase in {
                "solver", "solver_feedback_recovery", "repair", "contracted",
            }
        ):
            meta["blocked"] = True
            return json.dumps({
                "error": "post-contract read budget exhausted (4). "
                         "edit_file / explain_test_failure / submit_patch only.",
                "target": (state.patch_contract or {}).get("target"),
            }), meta
        n = state.bump_read(path)
        # Hard cap: each path at most twice in solver/repair.
        if allow_edit and state.phase in {
            "solver", "repair", "diagnosed", "contracted"
        } and n > 2:
            meta["blocked"] = True
            stagnation.record("read", f"read-blocked:{state.normalize_path(path)}", state.phase, hyp)
            return json.dumps({
                "error": f"re-read blocked ({n}x): {state.normalize_path(path)}. "
                         "Do NOT read it again. set_patch_contract (if missing) → "
                         "edit_file → pytest → submit_patch.",
                "read_count": n,
                "has_contract": bool(state.patch_contract),
            }), meta
        res = sandbox.read_file(
            path,
            args.get("start_line"),
            args.get("end_line"),
        )
        stagnation.record("read", f"read:{state.normalize_path(path)}", state.phase, hyp)
        if allow_edit and isinstance(res, dict):
            res = dict(res)
            if not state.patch_contract:
                res["warning"] = (
                    "No patch contract yet. After confirming evidence, call "
                    "set_patch_contract before any edit_file."
                )
            elif n >= 2:
                res["warning"] = (
                    "Second read of this file. Next action MUST be edit_file "
                    "(or explain_test_failure if a test just failed)."
                )
        return json.dumps(res)[:20000], meta

    if name in {"edit_file", "write_file"}:
        if not allow_edit:
            return json.dumps({"error": "edits not allowed in this phase"}), meta
        # Oracle bounce may edit without a blind patch contract.
        if not state.oracle_mode:
            if not state.patch_contract:
                meta["blocked"] = True
                return json.dumps({
                    "error": "NO PATCH CONTRACT — edit blocked. Call set_patch_contract "
                             "with root_cause, evidence (>=2), patch_intent, invariants, "
                             "target, test_plan first.",
                }), meta
            if state.needs_failure_explanation:
                meta["blocked"] = True
                return json.dumps({
                    "error": "edit blocked until explain_test_failure: your last pytest "
                             "after an edit failed. Explain why the hypothesis/"
                             "implementation was wrong, then edit once.",
                    "current_failures": state.current_failures[:3],
                }), meta
        path = str(args.get("path") or "")
        if _is_protected(path):
            return json.dumps({"error": "cannot edit protected test/config files"}), meta
        # Localization gate on edit: must edit a path covered by the contract
        # target, and that path must have been read.
        if not state.oracle_mode and state.patch_contract:
            target = str((state.patch_contract or {}).get("target") or "")
            target_paths = list(
                (state.patch_contract or {}).get("target_paths")
                or extract_target_paths(target)
            )
            if target_paths and not any(
                path_was_inspected(tp, [path]) or path_was_inspected(path, [tp])
                for tp in target_paths
            ):
                meta["blocked"] = True
                meta["localization_gate"] = True
                return json.dumps({
                    "error": (
                        "LOCALIZATION GATE: edit path must match contract "
                        f"target_paths={target_paths}. Refusing edit of {path}."
                    ),
                    "target": target,
                }), meta
            if not path_was_inspected(path, list(state.files_already_inspected)):
                meta["blocked"] = True
                meta["localization_gate"] = True
                return json.dumps({
                    "error": (
                        "LOCALIZATION GATE: cannot edit a file you never read. "
                        f"read_file {path} first (or retarget the contract)."
                    ),
                }), meta
        if name == "edit_file":
            res = sandbox.edit_file(
                path, str(args.get("old_string") or ""), str(args.get("new_string") or ""),
            )
            state.record_edit(f"edit {path}")
            stagnation.record("edit", f"edit:{path}", state.phase, hyp)
        else:
            res = sandbox.write_file(path, str(args.get("content") or ""))
            state.record_edit(f"write {path}")
            stagnation.record("edit", f"write:{path}", state.phase, hyp)
        # Next failing pytest will require explanation before another edit.
        state.needs_failure_explanation = False
        return json.dumps(res)[:8000], meta

    if name == "submit_patch":
        diff = sandbox.diff()
        meta["submitted"] = True
        meta["diff"] = diff
        meta["summary"] = args.get("summary") or ""
        return json.dumps({"status": "submitted", "patch_chars": len(diff)}), meta

    if name == "finish":
        meta["finished"] = True
        meta["result_json"] = args.get("result_json") or "{}"
        return json.dumps({"status": "finished"}), meta

    return json.dumps({"error": f"unknown tool {name}"}), meta


def _is_protected(path: str) -> bool:
    p = path.replace("\\", "/").lower()
    name = p.rsplit("/", 1)[-1]
    if name in {"conftest.py", "pytest.ini", "pyproject.toml", "tox.ini", "setup.cfg"}:
        return True
    if "/tests/" in f"/{p}/" or p.startswith("tests/") or "/test/" in f"/{p}/":
        return True
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    return False


def _pytest_summary(output: str, exit_code: int | None) -> str:
    m = re.search(r"(\d+ passed[^\n]*)", output or "")
    if m:
        return m.group(1).strip()
    m = re.search(r"(=+ .*(failed|error|passed).*=+)", output or "", re.I)
    if m:
        return m.group(1).strip()[:200]
    return f"exit={exit_code}"


def _failure_signature(output: str) -> str:
    lines = (output or "").splitlines()
    keep = [ln for ln in lines if ("FAILED" in ln or "E " in ln[:4] or "Error" in ln or "assert" in ln)]
    return " | ".join(keep[:8])[:400]


def parse_args(raw: str | dict) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        data = json.loads(raw or "{}")
        return data if isinstance(data, dict) else {"raw": raw}
    except Exception:
        return {"raw": raw}
