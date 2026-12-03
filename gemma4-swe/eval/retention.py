#!/usr/bin/env python3
"""Retention and acquisition against a base-model summary.

Retention is the fraction of tasks the base model solved that the adapter
still solves. Acquisition is the number of tasks the base model missed and
the adapter solves. An adapter that trades the base wins for a few new ones
fails the gate even when the headline count looks similar.

The v10 gate, once both summaries cover the same 129 tasks:

  retain at least 9 of the base wins
  acquire at least 5
  total strictly above the base total
"""
from __future__ import annotations

import argparse
import json
import sys


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["instance_id"]] = bool(row.get("resolved"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="base summary.jsonl")
    ap.add_argument("--adapter", required=True, help="adapter summary.jsonl")
    ap.add_argument("--min-retain", type=int, default=9)
    ap.add_argument("--min-acquire", type=int, default=5)
    args = ap.parse_args()
    base = load(args.base)
    ada = load(args.adapter)
    common = sorted(set(base) & set(ada))
    if not common:
        sys.exit("no shared instance ids")
    base_wins = [i for i in common if base[i]]
    retained = [i for i in base_wins if ada[i]]
    lost = [i for i in base_wins if not ada[i]]
    acquired = [i for i in common if not base[i] and ada[i]]
    base_total = sum(base[i] for i in common)
    ada_total = sum(ada[i] for i in common)
    print(f"compared {len(common)} tasks")
    print(f"base {base_total}  adapter {ada_total}")
    print(f"retention {len(retained)}/{len(base_wins)}")
    print(f"  kept: {', '.join(retained) or '-'}")
    print(f"  lost: {', '.join(lost) or '-'}")
    print(f"acquisition {len(acquired)}")
    print(f"  new:  {', '.join(acquired) or '-'}")
    full = len(common) >= 129 and len(base_wins) >= 11
    if not full:
        print("gate not applied: need the full 129-task summaries")
        return
    ok = (
        len(retained) >= args.min_retain
        and len(acquired) >= args.min_acquire
        and ada_total > base_total
    )
    print("GATE", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
