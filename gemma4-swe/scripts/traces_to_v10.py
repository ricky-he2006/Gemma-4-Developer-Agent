#!/usr/bin/env python3
"""Turn real harness traces into the v10 SFT set.

A trajectory is kept only when the agent itself did all of the following
inside the sandbox:

  - applied at least one edit_file
  - ran pytest and the last pytest result passed
  - called submit_patch
  - the hidden tests resolved the task

The gold patch is not used to choose the search word, the file, or the
edit. For dev-split tasks it is read afterward and stored as step labels
so a later curator can see which actions touched the patched files. Val
gold is never opened.

Nothing is invented. Empty assistant messages stay empty. A trace that
resolved the hidden tests without a passing pytest is written to
rejected.jsonl and is not trained on.
"""
from __future__ import annotations

import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
PROJ = os.path.dirname(PIPE)
TASKS = os.path.join(PROJ, "gemma-4-developer-agent", "tasks.jsonl")
SPLIT = os.path.join(PROJ, "local_verify", "split.json")

# Scored only at eval time. Training on them would turn the 4-task gate
# into a replay of the traces.
HOLDOUT = {"rich_2943", "rich_3278", "rich_3468", "rich_4077"}

# Base-model runs only. Adapter evals are a different policy.
DEFAULT_RESULTS = [
    os.path.join(PROJ, "results", "agent_eval_r2"),
    os.path.join(PROJ, "results", "cmp_step1_base"),
    os.path.join(PROJ, "results", "cmp_val_sub2"),
]


def load_split():
    with open(SPLIT, encoding="utf-8") as fh:
        raw = json.load(fh)
    return set(raw["dev"]), set(raw["val"])


def gold_paths_for_dev(dev_ids):
    """Map instance id -> patched paths. Val ids are absent on purpose."""
    out = {}
    with open(TASKS, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            iid = row["instance_id"]
            if iid not in dev_ids:
                continue
            paths = []
            for part in (row.get("patch") or "").splitlines():
                if part.startswith("diff --git ") and " b/" in part:
                    paths.append(part.split(" b/", 1)[1].strip())
            out[iid] = paths
    return out


def _loads(raw):
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {"stdout": str(raw)}
    return data if isinstance(data, dict) else {"stdout": str(data)}


def pytest_outcome(obs_raw):
    data = _loads(obs_raw)
    text = "\n".join(
        str(data.get(k) or "") for k in ("stdout", "stderr", "error_message")
    )
    passed = re.search(r"(\d+) passed", text)
    failed = re.search(r"(\d+) failed", text)
    errors = re.search(r"(\d+) error", text)
    if passed is None and failed is None and "passed" not in text:
        return None
    n_pass = int(passed.group(1)) if passed else 0
    n_fail = int(failed.group(1)) if failed else 0
    n_err = int(errors.group(1)) if errors else 0
    status = str(data.get("status") or "")
    ok = n_pass > 0 and n_fail == 0 and n_err == 0 and status in ("ok", "")
    return {"passed": n_pass, "failed": n_fail, "errors": n_err,
            "ok": ok, "status": status}


def atif_to_messages(trace):
    messages = []
    calls = []
    for step in trace["steps"]:
        src = step.get("source")
        if src == "system":
            messages.append({"role": "system", "content": step.get("message") or ""})
            continue
        if src == "user":
            messages.append({"role": "user", "content": step.get("message") or ""})
            continue
        if src != "agent":
            continue
        tool_calls = step.get("tool_calls") or []
        content = step.get("message") or ""
        if not tool_calls:
            if content.strip():
                messages.append({"role": "assistant", "content": content})
            continue
        formatted = []
        for i, call in enumerate(tool_calls):
            args = call.get("arguments") or {}
            formatted.append({
                "id": call.get("tool_call_id") or f"call_{step['step_id']}_{i}",
                "type": "function",
                "function": {
                    "name": call.get("function_name") or "",
                    "arguments": args,
                },
            })
            calls.append({
                "name": call.get("function_name") or "",
                "arguments": args if isinstance(args, dict) else {},
                "observation": (step.get("observation") or {}).get("content") or "",
            })
        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": formatted,
        })
        obs = (step.get("observation") or {}).get("content") or ""
        if not isinstance(obs, str):
            obs = json.dumps(obs)
        messages.append({
            "role": "tool",
            "name": formatted[0]["function"]["name"],
            "tool_call_id": formatted[0]["id"],
            "content": obs,
        })
    return messages, calls


def label_steps(calls, gold_files):
    """Offline labels. They are stored, never used to rewrite the path."""
    if gold_files is None:
        return None
    gold = set(gold_files)
    labels = []
    for call in calls:
        name = call["name"]
        args = call["arguments"]
        path = str(args.get("filepath") or "")
        cmd = str(args.get("command") or "")
        obs = call["observation"]
        if name in ("edit_file", "read_file") and path in gold:
            tag = "high"
        elif name == "run_command" and "pytest" in cmd:
            tag = "test"
        elif name == "submit_patch":
            tag = "submit"
        elif name == "run_command" and any(g in obs for g in gold):
            tag = "useful"
        elif name in ("edit_file", "read_file"):
            tag = "mild"
        else:
            tag = "low"
        labels.append({"tool": name, "label": tag, "path": path})
    return labels


def consider(trace_path, summary_row):
    trace = json.loads(open(trace_path, encoding="utf-8").read())
    messages, calls = atif_to_messages(trace)
    reasons = []
    if not summary_row.get("resolved"):
        reasons.append("unresolved")
    edits = [
        c for c in calls
        if c["name"] == "edit_file" and '"status": "ok"' in c["observation"]
    ]
    if not edits:
        reasons.append("no applied edit")
    pytest_calls = []
    for c in calls:
        if c["name"] == "run_command" and "pytest" in str(c["arguments"].get("command") or ""):
            outcome = pytest_outcome(c["observation"])
            pytest_calls.append(outcome)
    known = [o for o in pytest_calls if o is not None]
    if not known:
        reasons.append("no real pytest")
    elif not known[-1]["ok"]:
        reasons.append("last pytest did not pass")
    if not any(c["name"] == "submit_patch" for c in calls):
        reasons.append("no submit_patch")
    decision_chars = sum(
        len(m.get("content") or "")
        for m in messages
        if m.get("role") == "assistant"
    )
    return {
        "ok": not reasons,
        "reasons": reasons,
        "messages": messages,
        "calls": calls,
        "edits_applied": len(edits),
        "pytest": known,
        "decision_chars": decision_chars,
        "tool_calls": len(calls),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", action="append", default=None,
                    help="harness results dir (summary.jsonl + traces/). "
                         "Repeatable. Default: the base-model runs.")
    ap.add_argument("--out", default=os.path.join(PIPE, "data", "v10"))
    args = ap.parse_args()
    sources = args.results or DEFAULT_RESULTS
    dev, val = load_split()
    gold = gold_paths_for_dev(dev)

    holdout_dir = args.out + "_holdout"
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(holdout_dir, exist_ok=True)
    for folder in (args.out, holdout_dir):
        for name in os.listdir(folder):
            if name.endswith(".json"):
                os.remove(os.path.join(folder, name))

    seen = set()
    kept = []
    held_out = []
    rejected = []
    for src in sources:
        summary = os.path.join(src, "summary.jsonl")
        if not os.path.isfile(summary):
            print(f"skip missing {summary}")
            continue
        with open(summary, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        for row in rows:
            iid = row["instance_id"]
            if iid in seen or not row.get("resolved"):
                continue
            trace_path = os.path.join(src, "traces", f"trace_{iid}.json")
            if not os.path.isfile(trace_path):
                rejected.append({"task_id": iid, "source": src,
                                 "reasons": ["no trace"]})
                continue
            verdict = consider(trace_path, row)
            if not verdict["ok"]:
                rejected.append({
                    "task_id": iid, "source": os.path.basename(src),
                    "reasons": verdict["reasons"],
                    "pytest": verdict["pytest"],
                })
                continue
            seen.add(iid)
            origin = "dev" if iid in dev else "val" if iid in val else "unknown"
            held = iid in HOLDOUT
            record = {
                "task_id": iid,
                "split": "train",
                "origin_split": origin,
                "source": os.path.basename(src),
                "role": "holdout" if held else "preservation",
                "messages": verdict["messages"],
                "metrics": {
                    "real_pytest": True,
                    "pytest_passed": True,
                    "pytest": verdict["pytest"],
                    "edits_applied": verdict["edits_applied"],
                    "tool_calls": verdict["tool_calls"],
                    "decision_chars": verdict["decision_chars"],
                    "simulated_outputs": [],
                    "gold_files": gold.get(iid) if origin == "dev" else None,
                    "gold_step_labels": label_steps(
                        verdict["calls"], gold.get(iid) if origin == "dev" else None
                    ),
                },
            }
            dest = holdout_dir if held else args.out
            path = os.path.join(dest, f"{iid}.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(record, fh)
            bucket = held_out if held else kept
            bucket.append({
                "task_id": iid,
                "source": record["source"],
                "origin_split": origin,
                "tool_calls": verdict["tool_calls"],
                "decision_chars": verdict["decision_chars"],
                "edits_applied": verdict["edits_applied"],
            })
            print(f"{'hold' if held else 'keep'} {iid:16} {origin:4} {record['source']:16} "
                  f"tools={verdict['tool_calls']} "
                  f"decision_chars={verdict['decision_chars']}")

    manifest = {
        "role": "preservation",
        "rule": "real edit + last pytest passed + submit_patch + hidden tests resolved",
        "gold": "dev-split paths stored as labels only; val gold is not read",
        "not_included": (
            "Oracle scripts and SWE-smith diff-paste traces are not in this "
            "directory. Improvement and external trajectories are added by "
            "rerunning this script on a new results dir once those rollouts "
            "exist and pass the same rule."
        ),
        "kept": kept,
        "holdout": held_out,
        "holdout_reason": (
            "rich_2943, rich_3468, rich_4077, rich_3278 are the micro eval. "
            "They are not trained on."
        ),
        "rejected_resolved": rejected,
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nkept {len(kept)}  rejected_resolved {len(rejected)}  -> {args.out}")


if __name__ == "__main__":
    main()
