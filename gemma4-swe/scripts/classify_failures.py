#!/usr/bin/env python3
"""Failure taxonomy classifier (spec §5C, local_verify/eval_protocol.md §4).

Consumes per-run records produced by local eval runs:
  runs/<label>/*.json   — one JSON per task, schema in eval_protocol.md §2
    {instance_id, repo, submitted(bool), resolved(bool),
     runtime_seconds, first_edit_seconds, tool_calls, duplicate_calls,
     context_tokens_peak, edited_files[], gold_files[](optional)}
or a directory of L2 trace files (any JSON; unknown fields are tolerated).

Emits, in priority order (first match wins):
  NO_SUBMIT          never called submit_patch
  TIMEOUT            hit the time budget
  TOOL_LOOP          >=3 identical (name, args) calls
  CONTEXT_OVERFLOW   peak context tokens > 24000
  NO_EDIT            called submit with an empty patch / no edit
  LOCALIZATION       edited, but no gold file touched (needs gold_files)
  WRONG_EDIT         gold file touched, still failed
  TEST_SELECTION     ran a too-broad / wrong test set (flag in record)
  REGRESSION         passed targeted test but broke others (flag in record)
  UNDERSTANDING      failed without any of the above
  RESOLVED           (success row, kept for the histogram)

Outputs:
  <out>/failure_histogram.json
  <out>/failures.jsonl            (one line per task + category + evidence)
  <out>/corrective_candidates.jsonl (failures where a gold trajectory exists —
                                     ready for corrective-pair generation)

Usage:
  python scripts/classify_failures.py --runs runs --out reports
"""
import argparse
import json
import os

PRIORITY = ["NO_SUBMIT", "TIMEOUT", "TOOL_LOOP", "CONTEXT_OVERFLOW",
            "NO_EDIT", "LOCALIZATION", "WRONG_EDIT", "TEST_SELECTION",
            "REGRESSION", "UNDERSTANDING", "RESOLVED"]


def load_records(runs_dir):
    recs = []
    for name in sorted(os.listdir(runs_dir)):
        if not name.endswith(".json") or name == "failure_histogram.json":
            continue
        path = os.path.join(runs_dir, name)
        if os.path.isdir(path):
            for sub in sorted(os.listdir(path)):
                if sub.endswith(".json"):
                    recs.append(json.load(open(os.path.join(path, sub),
                                               encoding="utf-8")))
        else:
            recs.append(json.load(open(path, encoding="utf-8")))
    return recs


def classify(r):
    """Return (category, evidence)."""
    if r.get("resolved"):
        return "RESOLVED", "resolved"
    if not r.get("submitted", False):
        return "NO_SUBMIT", f"submitted=false runtime={r.get('runtime_seconds')}s"
    if r.get("timed_out"):
        return "TIMEOUT", f"runtime={r.get('runtime_seconds')}s"
    if r.get("duplicate_calls", 0) >= 3:
        return "TOOL_LOOP", f"duplicate_calls={r['duplicate_calls']}"
    if (r.get("context_tokens_peak") or 0) > 24000:
        return "CONTEXT_OVERFLOW", f"peak={r['context_tokens_peak']}"
    edits = r.get("edit_calls") if "edit_calls" in r else r.get("edits")
    if not edits:
        return "NO_EDIT", "no edit_file/write_file recorded"
    gold = r.get("gold_files") or []
    edited = r.get("edited_files") or []
    if gold and edited and not set(gold) & set(edited):
        return "LOCALIZATION", f"edited={edited} gold={gold}"
    if gold:
        return "WRONG_EDIT", f"touched gold {sorted(set(gold) & set(edited))} but failed"
    if r.get("bad_test_selection"):
        return "TEST_SELECTION", "flagged in record"
    if r.get("regression"):
        return "REGRESSION", "flagged in record"
    return "UNDERSTANDING", f"edited={edited}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="dir of run record JSONs")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--traj-dir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "trajectories"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    recs = load_records(args.runs)
    hist = {}
    rows, corrective = [], []
    for r in recs:
        cat, evidence = classify(r)
        hist[cat] = hist.get(cat, 0) + 1
        row = {"instance_id": r.get("instance_id"), "repo": r.get("repo"),
               "category": cat, "evidence": evidence,
               "runtime_seconds": r.get("runtime_seconds"),
               "tool_calls": r.get("tool_calls")}
        rows.append(row)
        if cat in ("LOCALIZATION", "WRONG_EDIT", "TEST_SELECTION",
                   "UNDERSTANDING", "NO_EDIT") and \
                os.path.isfile(os.path.join(args.traj_dir,
                                            f"{row['instance_id']}.json")):
            corrective.append({"instance_id": row["instance_id"],
                               "category": cat,
                               "gold_trajectory": os.path.join(
                                   args.traj_dir, f"{row['instance_id']}.json"),
                               "note": "candidate for corrective pair "
                                       "(failure trace -> gold fix)"})

    with open(os.path.join(args.out, "failure_histogram.json"), "w") as f:
        json.dump(hist, f, indent=1)
    with open(os.path.join(args.out, "failures.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with open(os.path.join(args.out, "corrective_candidates.jsonl"), "w") as f:
        for row in corrective:
            f.write(json.dumps(row) + "\n")

    print(f"{len(recs)} records -> {args.out}/")
    for cat in PRIORITY:
        if cat in hist:
            print(f"  {cat:<16} {hist[cat]:4d}")
    print(f"  corrective candidates: {len(corrective)}")


if __name__ == "__main__":
    main()
