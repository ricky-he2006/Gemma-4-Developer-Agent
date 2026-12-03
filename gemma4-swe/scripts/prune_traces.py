#!/usr/bin/env python3
"""Causal target-file trajectory pruner for e4b_onpolicy_v2_merged.jsonl -> e4b_onpolicy_v3_pruned.jsonl."""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
IN_PATH = ROOT / "gemma4-swe/data/e4b_onpolicy_v2_merged.jsonl"
OUT_PATH = ROOT / "gemma4-swe/data/e4b_onpolicy_v3_pruned.jsonl"
VAL_PATH = ROOT / "gemma4-swe/data/splits/validation.jsonl"


def norm_path(p: str | None) -> str:
    if not p:
        return ""
    p = str(p).strip()
    if p.startswith("/workspace/"):
        p = p[len("/workspace/"):]
    if p.startswith("./"):
        p = p[2:]
    return p


def parse_tool_result(content: str) -> dict:
    if not isinstance(content, str):
        return {}
    try:
        obj = json.loads(content)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return {}


def is_edit_error(content: str) -> bool:
    if not isinstance(content, str):
        return False
    obj = parse_tool_result(content)
    if obj:
        if obj.get("exit_code", 0) != 0:
            return True
        out = str(obj.get("output", ""))
        if '"status": "error"' in out or "'status': 'error'" in out or "FileEditError" in out or "old_string not found" in out:
            return True
        return False
    if "FileEditError" in content or "old_string not found" in content or "Error:" in content[:40]:
        return True
    return False


def is_cmd_failure(content: str) -> bool:
    obj = parse_tool_result(content)
    if "exit_code" in obj:
        return obj["exit_code"] != 0
    return False


def cmd_output(content: str) -> str:
    obj = parse_tool_result(content)
    if "output" in obj:
        return str(obj["output"])
    return str(content or "")


def group_turns(messages: list[dict]) -> list[tuple[dict, list[dict]]]:
    turns = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        role = msg.get("role")
        if role == "assistant":
            tcs = msg.get("tool_calls") or []
            tool_msgs = []
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                tool_msgs.append(messages[j])
                j += 1
            assert len(tool_msgs) == len(tcs), f"Mismatch tool_calls ({len(tcs)}) vs tool_msgs ({len(tool_msgs)})"
            turns.append((msg, tool_msgs))
            i = j
        else:
            assert role in ("system", "user"), f"Unexpected role at {i}: {role}"
            turns.append((msg, []))
            i += 1
    return turns


def is_workspace_edit_cmd(cmd: str) -> bool:
    if any(k in cmd for k in ("sed -i", "git apply", "patch -p", "apply_patch")):
        return True
    if any(w in cmd for w in ("write_text(", "open(", "with open")) and not cmd.lstrip().startswith(("pytest", "python3 -m pytest")):
        # Check if it writes to a non-/tmp/ .py file
        if re.search(r"['\"][^'\"]*\.py['\"]", cmd) and "/tmp/repro.py" not in cmd:
            return True
    if re.search(r">\s*[A-Za-z0-9_./-]+\.py\b", cmd) and "/tmp/" not in cmd:
        return True
    return False


def prune_trace(row: dict) -> dict:
    turns = group_turns(row["messages"])

    # 1. Identify target files and edit turn boundaries
    target_files: set[str] = set()
    edit_turn_indices: list[int] = []
    final_pytest_cmd_idx: int | None = None
    final_repro_cmd_idx: int | None = None

    for idx, (amsg, tmsgs) in enumerate(turns):
        if amsg.get("role") != "assistant":
            continue
        for tc, tmsg in zip(amsg.get("tool_calls") or [], tmsgs):
            fn = tc["function"]["name"]
            args = tc["function"].get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            content = tmsg.get("content", "")
            if fn == "edit_file" and not is_edit_error(content):
                fp = norm_path(args.get("filepath") or args.get("path") or args.get("file_path"))
                if fp:
                    target_files.add(fp)
                edit_turn_indices.append(idx)
            elif fn == "run_command":
                cmd = str(args.get("command", ""))
                if not is_cmd_failure(content) and is_workspace_edit_cmd(cmd):
                    for m in re.findall(r"([A-Za-z0-9_./-]+\.py)", cmd):
                        nm = norm_path(m)
                        if not nm.startswith("tmp/"):
                            target_files.add(nm)
                    edit_turn_indices.append(idx)

    first_edit_turn = min(edit_turn_indices) if edit_turn_indices else len(turns)
    last_edit_turn = max(edit_turn_indices) if edit_turn_indices else -1

    # Find final passing pytest and final passing repro after last_edit_turn (or anywhere if no edit_file)
    for idx, (amsg, tmsgs) in enumerate(turns):
        if amsg.get("role") != "assistant" or idx <= last_edit_turn:
            continue
        for tc, tmsg in zip(amsg.get("tool_calls") or [], tmsgs):
            if tc["function"]["name"] != "run_command":
                continue
            args = tc["function"].get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            cmd = str(args.get("command", ""))
            content = tmsg.get("content", "")
            if not is_cmd_failure(content):
                if "pytest" in cmd:
                    final_pytest_cmd_idx = idx
                    for m in re.findall(r"([A-Za-z0-9_./-]*test[A-Za-z0-9_./-]*\.py)", cmd):
                        target_files.add(norm_path(m))
                if "repro.py" in cmd:
                    final_repro_cmd_idx = idx

    target_basenames = {pathlib.Path(f).name for f in target_files if f}

    # Find at most 1 pre-edit non-target read_file right before first_edit_turn (direct import/caller)
    direct_ref_turn: int | None = None
    for idx in range(first_edit_turn - 1, -1, -1):
        amsg, tmsgs = turns[idx]
        if amsg.get("role") != "assistant":
            continue
        for tc, tmsg in zip(amsg.get("tool_calls") or [], tmsgs):
            if tc["function"]["name"] == "read_file":
                args = tc["function"].get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                fp = norm_path(args.get("filepath") or args.get("path") or args.get("file_path"))
                if fp and fp not in target_files:
                    direct_ref_turn = idx
                    break
        if direct_ref_turn is not None:
            break

    # 2. Causal pruning pass
    seen_reads = set()
    kept_pre_greps = 0
    kept_failing_repro = False
    kept_repro_write = False
    new_turns = []

    for idx, (amsg, tmsgs) in enumerate(turns):
        if amsg.get("role") != "assistant":
            new_turns.append((amsg, []))
            continue
        tcs = amsg.get("tool_calls") or []
        if not tcs:
            new_turns.append((amsg, []))
            continue

        kept_tcs = []
        kept_tmsgs = []
        for tc, tmsg in zip(tcs, tmsgs):
            fn = tc["function"]["name"]
            args = tc["function"].get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            content = tmsg.get("content", "")

            if fn == "read_file":
                fp = norm_path(args.get("filepath") or args.get("path") or args.get("file_path"))
                if fp not in target_files and idx != direct_ref_turn:
                    continue
                key = (fp, args.get("start_line"), args.get("end_line"))
                if key in seen_reads:
                    continue
                seen_reads.add(key)

            elif fn == "edit_file":
                if is_edit_error(content):
                    continue
                fp = norm_path(args.get("filepath") or args.get("path") or args.get("file_path"))
                if fp:
                    seen_reads = {k for k in seen_reads if k[0] != fp}

            elif fn == "run_command":
                cmd = re.sub(r"\s+", " ", str(args.get("command", "")).strip())
                failed = is_cmd_failure(content)
                out = cmd_output(content)

                if idx < first_edit_turn:
                    is_repro_write = ("> /tmp/repro.py" in cmd or ">/tmp/repro.py" in cmd) and not failed
                    is_repro_run = ("repro.py" in cmd) and not is_repro_write
                    is_search = any(tok in cmd for tok in ("grep ", "rg ", "find "))
                    if is_repro_write and not kept_repro_write:
                        kept_repro_write = True
                    elif failed and (is_repro_run or "pytest" in cmd) and not kept_failing_repro:
                        kept_failing_repro = True
                    elif not failed and is_search and kept_pre_greps < 2:
                        if any(tf in out for tf in target_files) or any(tb in out for tb in target_basenames):
                            kept_pre_greps += 1
                        else:
                            continue
                    else:
                        continue
                elif idx <= last_edit_turn:
                    if failed:
                        continue
                    if not is_workspace_edit_cmd(cmd) and "py_compile" not in cmd:
                        continue
                else:
                    # Post-edit: keep final passing repro + final passing pytest + py_compile
                    if failed:
                        continue
                    if idx == final_pytest_cmd_idx or idx == final_repro_cmd_idx or "py_compile" in cmd:
                        pass
                    else:
                        continue

            kept_tcs.append(tc)
            kept_tmsgs.append(tmsg)

        if kept_tcs:
            new_amsg = dict(amsg)
            new_amsg["tool_calls"] = kept_tcs
            new_turns.append((new_amsg, kept_tmsgs))

    new_messages = []
    for amsg, tmsgs in new_turns:
        new_messages.append(amsg)
        new_messages.extend(tmsgs)

    out = dict(row)
    out["messages"] = new_messages
    return out


def validate_trace(row: dict, val_ids: set[str]) -> int:
    iid = row["instance_id"]
    assert iid not in val_ids, f"val38 overlap: {iid}"
    text = json.dumps(row)
    assert "<teacher_hint>" not in text, f"<teacher_hint> found in {iid}"
    assert "BudgetExceeded" not in text, f"BudgetExceeded found in {iid}"

    msgs = row["messages"]
    i = 0
    tool_count = 0
    while i < len(msgs):
        m = msgs[i]
        role = m.get("role")
        if role in ("system", "user"):
            i += 1
            continue
        assert role == "assistant", f"{iid}: unexpected role at {i}: {role}"
        tcs = m.get("tool_calls") or []
        tool_count += len(tcs)
        i += 1
        for tc in tcs:
            assert i < len(msgs) and msgs[i].get("role") == "tool", f"{iid}: missing tool msg at {i}"
            assert msgs[i].get("tool_call_id") == tc.get("id"), f"{iid}: tool_call_id mismatch"
            i += 1
    return tool_count


def main() -> None:
    val_ids = {
        json.loads(l)["instance_id"]
        for l in VAL_PATH.read_text().splitlines()
        if l.strip()
    }
    rows = [json.loads(l) for l in IN_PATH.read_text().splitlines() if l.strip()]
    before_counts = []
    after_counts = []
    pruned_rows = []

    for r in rows:
        before_counts.append(
            sum(len(m.get("tool_calls") or []) for m in r["messages"])
        )
        pr = prune_trace(r)
        tc = validate_trace(pr, val_ids)
        after_counts.append(tc)
        pruned_rows.append(pr)

    OUT_PATH.write_text("".join(json.dumps(r) + "\n" for r in pruned_rows))

    def stats(name: str, arr: list[int]) -> None:
        n = len(arr)
        le20 = sum(x <= 20 for x in arr)
        print(
            f"{name}: n={n} | min={min(arr)} | avg={sum(arr)/n:.1f} | max={max(arr)} | <=20={le20}/{n} ({100*le20/n:.1f}%)"
        )

    stats("BEFORE", before_counts)
    stats("AFTER ", after_counts)


if __name__ == "__main__":
    main()
