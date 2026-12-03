#!/usr/bin/env python3
"""Curate v10.1 from real submission-2 mining rounds.

A trajectory is trainable only when that rollout applied an edit, passed a
real pytest, called submit_patch, and the hidden tests resolved. Validation
tasks and the four Rich discriminator tasks are dropped even if a results
directory contains them.

When several verified rollouts exist for one task, the shortest one is kept
(fewer tool calls, then shorter wall time, then less assistant text). Nothing
is invented to fill a quota.

A first-try verified success is preservation. A verified success that follows
an unresolved attempt on the same task is a recovered success. This script
only writes the training files. It does not train.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import traces_to_v10 as t10  # noqa: E402

PIPE = os.path.dirname(HERE)
PROJ = os.path.dirname(PIPE)
PROMPT = os.path.join(PROJ, "submissions", "submission_2", "prompts", "system.md")

# Both buckets have to be real before a later step may train. These floors
# are not a target count. A set below 100 can pass them, and a round that
# only has first-try wins cannot.
MIN_PRESERVATION = 5
MIN_RECOVERED = 5


def prompt_ok(messages):
    with open(PROMPT, encoding="utf-8") as fh:
        current = fh.read().strip()
    system = next((m.get("content") or "" for m in messages if m.get("role") == "system"), "")
    return system.strip() == current


def failure_type(calls, summary_row, gold_files):
    names = [(c["name"], json.dumps(c["arguments"], sort_keys=True)) for c in calls]
    repeats = {}
    for item in names:
        repeats[item] = repeats.get(item, 0) + 1
    error = (summary_row.get("error") or "").lower()
    if not any(c["name"] == "submit_patch" for c in calls):
        return "timeout" if "timeout" in error else "no_submit"
    if max(repeats.values() or [0]) >= 3:
        return "tool_loop"
    edits = [c for c in calls if c["name"] == "edit_file" and '"status": "ok"' in c["observation"]]
    if not edits:
        return "localization" if not any(c["name"] == "edit_file" for c in calls) else "wrong_patch"
    edited = {str(c["arguments"].get("filepath") or "") for c in edits}
    if gold_files and not edited & set(gold_files):
        return "localization"
    pytest = [t10.pytest_outcome(c["observation"]) for c in calls
              if c["name"] == "run_command" and "pytest" in str(c["arguments"].get("command") or "")]
    known = [o for o in pytest if o is not None]
    if known and not known[-1]["ok"]:
        return "testing"
    if gold_files and edited & set(gold_files):
        return "wrong_patch"
    return "root_cause"


def is_repair(calls):
    saw_fail = False
    for call in calls:
        if call["name"] != "run_command" or "pytest" not in str(call["arguments"].get("command") or ""):
            continue
        outcome = t10.pytest_outcome(call["observation"])
        if outcome is None:
            continue
        if not outcome["ok"]:
            saw_fail = True
        elif saw_fail:
            return True
    return False


def load_rows(src):
    summary = os.path.join(src, "summary.jsonl")
    if not os.path.isfile(summary):
        return []
    rows = []
    with open(summary, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                row["_source"] = src
                rows.append(row)
    return rows


def shorter(a, b):
    """True when candidate a is the tighter verified rollout."""
    key_a = (a["tool_calls"], a["duration_seconds"], a["decision_chars"])
    key_b = (b["tool_calls"], b["duration_seconds"], b["decision_chars"])
    return key_a < key_b


def curate(result_dirs):
    dev, val = t10.load_split()
    gold = t10.gold_paths_for_dev(dev)
    by_task = {}
    rejected = []
    for src in result_dirs:
        for row in load_rows(src):
            iid = row["instance_id"]
            by_task.setdefault(iid, []).append(row)

    best = {}
    failures = []
    for iid, rows in by_task.items():
        if iid in t10.HOLDOUT or iid in val or iid not in dev:
            rejected.append({"task_id": iid, "reasons": ["validation_or_rich4"]})
            continue
        verified = []
        saw_unresolved = False
        for row in rows:
            if not row.get("resolved"):
                saw_unresolved = True
                continue
            trace_path = os.path.join(row["_source"], "traces", f"trace_{iid}.json")
            if not os.path.isfile(trace_path):
                rejected.append({"task_id": iid, "reasons": ["resolved_without_trace"],
                                 "source": os.path.basename(row["_source"])})
                continue
            verdict = t10.consider(trace_path, row)
            if not prompt_ok(verdict["messages"]):
                rejected.append({"task_id": iid, "reasons": ["prompt_mismatch"],
                                 "source": os.path.basename(row["_source"])})
                continue
            if not verdict["ok"]:
                rejected.append({"task_id": iid, "reasons": verdict["reasons"],
                                 "source": os.path.basename(row["_source"])})
                continue
            verified.append({
                "row": row,
                "verdict": verdict,
                "tool_calls": verdict["tool_calls"],
                "duration_seconds": float(row.get("duration_seconds") or 0),
                "decision_chars": verdict["decision_chars"],
                "after_failure": saw_unresolved,
            })
        if not verified:
            last = rows[-1]
            trace_path = os.path.join(last["_source"], "traces", f"trace_{iid}.json")
            if os.path.isfile(trace_path):
                verdict = t10.consider(trace_path, last)
                failures.append({
                    "task_id": iid,
                    "failure_type": failure_type(
                        verdict["calls"], last, gold.get(iid)),
                    "source": os.path.basename(last["_source"]),
                })
            continue
        chosen = verified[0]
        for candidate in verified[1:]:
            if shorter(candidate, chosen):
                chosen = candidate
        # Recovered means some finished attempt on this task was unresolved
        # before a later verified success. First-try successes are preservation.
        role = "recovered" if chosen["after_failure"] or any(
            not row.get("resolved") for row in rows
        ) else "preservation"
        best[iid] = {"role": role, "chosen": chosen, "n_verified": len(verified)}

    return best, failures, rejected, gold


def write_set(result_dirs, out_dir):
    best, failures, rejected, gold = curate(result_dirs)
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(out_dir):
        if name.endswith(".json"):
            os.remove(os.path.join(out_dir, name))

    kept = []
    for iid, item in sorted(best.items()):
        chosen = item["chosen"]
        verdict = chosen["verdict"]
        row = chosen["row"]
        record = {
            "task_id": iid,
            "split": "train",
            "origin_split": "dev",
            "source": os.path.basename(row["_source"]),
            "role": item["role"],
            "messages": verdict["messages"],
            "metrics": {
                "real_pytest": True,
                "pytest_passed": True,
                "edits_applied": verdict["edits_applied"],
                "tool_calls": verdict["tool_calls"],
                "decision_chars": verdict["decision_chars"],
                "duration_seconds": chosen["duration_seconds"],
                "repair": is_repair(verdict["calls"]),
                "verified_rollouts": item["n_verified"],
                "simulated_outputs": [],
                "gold_files": gold.get(iid),
            },
        }
        with open(os.path.join(out_dir, f"{iid}.json"), "w", encoding="utf-8") as fh:
            json.dump(record, fh)
        kept.append({
            "task_id": iid,
            "role": item["role"],
            "tool_calls": verdict["tool_calls"],
            "duration_seconds": chosen["duration_seconds"],
            "source": record["source"],
            "verified_rollouts": item["n_verified"],
        })
        print(f"keep {iid:16} {item['role']:12} tools={verdict['tool_calls']} "
              f"from={record['source']}")

    by_role = {
        "preservation": sum(1 for row in kept if row["role"] == "preservation"),
        "recovered": sum(1 for row in kept if row["role"] == "recovered"),
    }
    hist = {}
    for row in failures:
        hist[row["failure_type"]] = hist.get(row["failure_type"], 0) + 1
    ready = (by_role["preservation"] >= MIN_PRESERVATION
             and by_role["recovered"] >= MIN_RECOVERED)
    if ready:
        reason = "preservation and recovered successes both cleared the floor"
    elif by_role["recovered"] == 0:
        reason = "no recovered success yet; do not train on first-try wins alone"
    else:
        reason = (
            f"need at least {MIN_PRESERVATION} preservation and "
            f"{MIN_RECOVERED} recovered, have {by_role['preservation']} and "
            f"{by_role['recovered']}"
        )
    manifest = {
        "kept": kept,
        "n": len(kept),
        "by_role": by_role,
        "train_ready": ready,
        "train_blocked_reason": None if ready else reason,
        "floors": {"preservation": MIN_PRESERVATION, "recovered": MIN_RECOVERED},
        "rejected": rejected,
        "failure_histogram": hist,
        "failures": failures,
        "excluded": sorted(t10.HOLDOUT | set()),
        "excluded_rule": "validation split and rich_2943, rich_3468, rich_4077, rich_3278",
        "selection": "shortest verified rollout: tool_calls, duration_seconds, decision_chars",
        "not_used": "trajectories_s4 and trajectories_oracle_rejected are gold-scripted",
        "sources": [os.path.basename(src) for src in result_dirs],
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"kept {len(kept)} train_ready={ready} -> {out_dir}")
    print("roles", by_role)
    if not ready:
        print("TRAIN_BLOCKED", reason)
    else:
        print("TRAIN_READY", reason)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", action="append", required=True)
    ap.add_argument("--out", default=os.path.join(PIPE, "data", "v101"))
    args = ap.parse_args()
    write_set(args.results, args.out)


if __name__ == "__main__":
    main()
