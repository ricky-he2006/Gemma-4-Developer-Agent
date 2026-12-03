"""Post-hoc trajectory compression for genuine teacher successes.

Removes redundant loops while preserving causal evidence and repair sequences.
Never fabricates tool outputs. Never changes patch semantics.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from schema import normalize_args, parse_args, rewrite_messages_schema

PYTEST_RE = re.compile(r"\bpytest\b")


def _tool_sig(name: str, args: dict[str, Any]) -> str:
    args = normalize_args(name, args)
    # Stable signature for dedupe.
    blob = json.dumps({"t": name, "a": args}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()


def _is_pytest(name: str, args: dict[str, Any]) -> bool:
    if name != "run_command":
        return False
    return bool(PYTEST_RE.search(str(args.get("command") or "")))


def _assistant_blocks(messages: list[dict[str, Any]]) -> list[tuple[int, dict, list[dict]]]:
    """Return (asst_idx, asst_msg, following_tool_msgs)."""
    blocks = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tools = []
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                tools.append(messages[j])
                j += 1
            blocks.append((i, m, tools))
            i = j
        else:
            i += 1
    return blocks


def compress_messages(
    messages: list[dict[str, Any]],
    *,
    keep_failed_pytest_repair: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compress a student-format message trajectory.

    Strategy (conservative):
    - Normalize schema (path→filepath)
    - Drop exact-duplicate consecutive tool blocks (same tool signatures)
    - Drop repeated identical read_file of same filepath+range when no edit
      occurred since the previous identical read
    - Drop repeated identical searches when no edit since prior
    - Truncate very long assistant prose (>1200 chars) only when tool_calls exist
    - NEVER drop: edit_file, submit_patch, or a pytest that fails then is
      followed by an edit (repair sequence)
    - NEVER invent observations
    """
    msgs = rewrite_messages_schema(messages)
    removed: list[dict[str, Any]] = []
    preserved_repair = 0

    # Mark indices to keep. Always keep system/user and final text assistant.
    keep = [True] * len(msgs)

    # Identify pytest fail → later edit as protected repair chain.
    protected_tool_msg_idx: set[int] = set()
    pytest_fail_idxs: list[int] = []
    for i, m in enumerate(msgs):
        if m.get("role") != "tool":
            continue
        name = m.get("name") or ""
        content = str(m.get("content") or "")
        # Find matching assistant tool call for this observation roughly by order.
        # Heuristic: if content looks like pytest failure.
        if "pytest" in content.lower() or "FAILED" in content or "Error" in content[:200]:
            # check prior assistant had pytest command
            for k in range(i - 1, -1, -1):
                if msgs[k].get("role") == "assistant" and msgs[k].get("tool_calls"):
                    for tc in msgs[k]["tool_calls"]:
                        fn = tc.get("function") or {}
                        args = parse_args(fn.get("arguments"))
                        if _is_pytest(fn.get("name") or "", args):
                            pytest_fail_idxs.append(i)
                            break
                    break

    # Protect from first pytest-fail through next edit_file block.
    if keep_failed_pytest_repair and pytest_fail_idxs:
        for fail_i in pytest_fail_idxs:
            # protect fail observation and its asst call
            protected_tool_msg_idx.add(fail_i)
            for k in range(fail_i, len(msgs)):
                m = msgs[k]
                if m.get("role") == "assistant":
                    for tc in m.get("tool_calls") or []:
                        if (tc.get("function") or {}).get("name") == "edit_file":
                            # protect this assistant + following tools
                            protected_tool_msg_idx.add(k)
                            j = k + 1
                            while j < len(msgs) and msgs[j].get("role") == "tool":
                                protected_tool_msg_idx.add(j)
                                j += 1
                            preserved_repair += 1
                            break
                    else:
                        continue
                    break

    last_read_sig_since_edit: set[str] = set()
    last_search_sig_since_edit: set[str] = set()
    last_block_sig: str | None = None

    for bi, (asst_i, asst, tools) in enumerate(_assistant_blocks(msgs)):
        # Build block signature from tool calls only.
        sigs = []
        has_edit = False
        has_submit = False
        has_pytest = False
        # Drop noop edit_file (identical old/new) before scoring the block.
        cleaned_tcs = []
        for tc in asst.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            args = normalize_args(name, parse_args(fn.get("arguments")))
            if (
                name == "edit_file"
                and args.get("old_string") is not None
                and args.get("old_string") == args.get("new_string")
            ):
                removed.append({"kind": "noop_edit", "asst_i": asst_i})
                # also drop matching tool observation later via id
                continue
            cleaned_tcs.append(tc)
            sigs.append(_tool_sig(name, args))
            if name == "edit_file":
                has_edit = True
            if name == "submit_patch":
                has_submit = True
            if _is_pytest(name, args):
                has_pytest = True
        if len(cleaned_tcs) < len(asst.get("tool_calls") or []):
            kept_ids = {tc.get("id") for tc in cleaned_tcs}
            asst = dict(asst)
            asst["tool_calls"] = cleaned_tcs
            msgs[asst_i] = asst
            for j, t in enumerate(tools):
                if t.get("tool_call_id") not in kept_ids:
                    keep[asst_i + 1 + j] = False
            if not cleaned_tcs:
                keep[asst_i] = False
                for j in range(len(tools)):
                    keep[asst_i + 1 + j] = False
                removed.append({"kind": "empty_after_noop_edit", "asst_i": asst_i})
                continue
        block_sig = "|".join(sigs)

        protected = asst_i in protected_tool_msg_idx or any(
            (asst_i + 1 + j) in protected_tool_msg_idx for j in range(len(tools))
        )

        # Drop exact consecutive duplicate blocks (unless protected / edit / submit).
        if (
            not protected
            and not has_edit
            and not has_submit
            and block_sig
            and block_sig == last_block_sig
        ):
            keep[asst_i] = False
            for j, t in enumerate(tools):
                keep[asst_i + 1 + j] = False
            removed.append({"kind": "dup_block", "asst_i": asst_i, "sigs": sigs})
            continue

        # Within-block: drop redundant reads/searches already seen since last edit.
        if not protected and not has_edit and not has_submit:
            new_tcs = []
            drop_ids = set()
            for tc in asst.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = fn.get("name") or ""
                args = normalize_args(name, parse_args(fn.get("arguments")))
                sig = _tool_sig(name, args)
                if name == "read_file" and sig in last_read_sig_since_edit:
                    drop_ids.add(tc.get("id"))
                    removed.append({"kind": "dup_read", "asst_i": asst_i, "sig": sig})
                    continue
                if name == "run_command" and not _is_pytest(name, args):
                    cmd = str(args.get("command") or "")
                    if any(x in cmd for x in ("grep", "rg ", "find ")) and sig in last_search_sig_since_edit:
                        drop_ids.add(tc.get("id"))
                        removed.append({"kind": "dup_search", "asst_i": asst_i, "sig": sig})
                        continue
                new_tcs.append(tc)
                if name == "read_file":
                    last_read_sig_since_edit.add(sig)
                elif name == "run_command" and any(
                    x in str(args.get("command") or "") for x in ("grep", "rg ", "find ")
                ):
                    last_search_sig_since_edit.add(sig)

            if not new_tcs:
                # Entire block became empty → drop block.
                keep[asst_i] = False
                for j in range(len(tools)):
                    keep[asst_i + 1 + j] = False
                removed.append({"kind": "empty_after_dedupe", "asst_i": asst_i})
                continue

            if len(new_tcs) < len(asst.get("tool_calls") or []):
                asst = dict(asst)
                asst["tool_calls"] = new_tcs
                msgs[asst_i] = asst
                # Drop tool observations whose tool_call_id was removed.
                for j, t in enumerate(tools):
                    if t.get("tool_call_id") in drop_ids:
                        keep[asst_i + 1 + j] = False

        # Truncate verbose assistant content when tools present.
        content = asst.get("content") or ""
        if isinstance(content, str) and len(content) > 1200 and asst.get("tool_calls"):
            asst = dict(msgs[asst_i])
            asst["content"] = content[:1200] + "…"
            msgs[asst_i] = asst
            removed.append({"kind": "truncate_assistant", "asst_i": asst_i, "was": len(content)})

        if has_edit:
            last_read_sig_since_edit.clear()
            last_search_sig_since_edit.clear()
        last_block_sig = block_sig

        # Always keep edits/submits/pytest.
        if has_edit or has_submit or has_pytest:
            keep[asst_i] = True
            for j in range(len(tools)):
                if keep[asst_i + 1 + j] is False and (asst_i + 1 + j) in protected_tool_msg_idx:
                    keep[asst_i + 1 + j] = True

    # Always keep leading system/user and any non-tool assistant text tails.
    for i, m in enumerate(msgs):
        if m.get("role") in {"system", "user"}:
            keep[i] = True
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            keep[i] = True

    compressed = [m for i, m in enumerate(msgs) if keep[i]]

    # Second pass: if still over student tool budget, drop oldest non-essential
    # read/search blocks while preserving edits, pytest, submit, and protected repair.
    def _count_tc(ms: list[dict]) -> int:
        n = 0
        for m in ms:
            if m.get("role") == "assistant":
                n += len(m.get("tool_calls") or [])
        return n

    if _count_tc(compressed) > 55:
        keep2 = [True] * len(compressed)
        # Walk early blocks; drop pure read/search blocks from the front.
        for asst_i, asst, tools in _assistant_blocks(compressed):
            if _count_tc([m for i, m in enumerate(compressed) if keep2[i]]) <= 50:
                break
            names = [
                (tc.get("function") or {}).get("name")
                for tc in (asst.get("tool_calls") or [])
            ]
            if any(n in {"edit_file", "submit_patch", "write_file"} for n in names):
                continue
            if any(
                _is_pytest(
                    (tc.get("function") or {}).get("name") or "",
                    normalize_args(
                        (tc.get("function") or {}).get("name") or "",
                        parse_args((tc.get("function") or {}).get("arguments")),
                    ),
                )
                for tc in (asst.get("tool_calls") or [])
            ):
                continue
            # Drop this exploratory block.
            keep2[asst_i] = False
            for j in range(len(tools)):
                keep2[asst_i + 1 + j] = False
            removed.append({"kind": "budget_trim_explore", "asst_i": asst_i})
        # Always keep system/user
        for i, m in enumerate(compressed):
            if m.get("role") in {"system", "user"}:
                keep2[i] = True
            if m.get("role") == "assistant" and not m.get("tool_calls"):
                keep2[i] = True
        compressed = [m for i, m in enumerate(compressed) if keep2[i]]

    def count_tools(ms: list[dict]) -> dict[str, int]:
        n = n_read = n_search = n_edit = n_pytest = n_submit = n_asst = 0
        for m in ms:
            if m.get("role") == "assistant":
                n_asst += 1
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    name = fn.get("name") or ""
                    args = normalize_args(name, parse_args(fn.get("arguments")))
                    n += 1
                    if name == "read_file":
                        n_read += 1
                    elif name == "edit_file":
                        n_edit += 1
                    elif name == "submit_patch":
                        n_submit += 1
                    elif name == "run_command":
                        if _is_pytest(name, args):
                            n_pytest += 1
                        elif any(x in str(args.get("command") or "") for x in ("grep", "rg ", "find ")):
                            n_search += 1
        return {
            "tool_calls": n,
            "model_turns": n_asst,
            "reads": n_read,
            "searches": n_search,
            "edits": n_edit,
            "pytest": n_pytest,
            "submit": n_submit,
        }

    raw_stats = count_tools(rewrite_messages_schema(messages))
    cmp_stats = count_tools(compressed)
    ratio = (
        round(cmp_stats["tool_calls"] / raw_stats["tool_calls"], 4)
        if raw_stats["tool_calls"]
        else 1.0
    )
    meta = {
        "raw": raw_stats,
        "compressed": cmp_stats,
        "compression_ratio_tools": ratio,
        "removed": removed[:200],
        "n_removed_events": len(removed),
        "preserved_repair_sequences": preserved_repair,
        "estimated_student_feasible": (
            cmp_stats["tool_calls"] <= 40 and cmp_stats["model_turns"] <= 50
        ),
    }
    return compressed, meta
