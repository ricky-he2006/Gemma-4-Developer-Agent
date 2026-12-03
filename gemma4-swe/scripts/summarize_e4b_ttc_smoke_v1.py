#!/usr/bin/env python3
"""Summarize an e4b_ttc 10-task smoke (3 chunk workers) vs the Nov 17 E4B baseline.

Reads:
  - the 3 chunk experiment dirs (candidate_<tag>_c{1,2,3}_*, tag defaults to
    e4b_ttc_v1_smoke; pass --tag e4b_ttc_v2_smoke for the v2 run)
  - the Nov 17 full-dev E4B baseline run_result.json (10-task subset)
Prints a comparison table + NO_PATCH / tool-schema-error / p50 / p90 metrics.
Stage-of-death analysis is done by hand from the per-task logs.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "improvement_program_v1"
BASELINE = OUT / "candidate_E4B_full_development_baseline_v1_20261117T013736Z_a7b69a8f"
TASKS = [
    "rich_3905", "rich_3180", "rich_3718", "rich_3930", "rich_2725",
    "fastapi_14301", "fastapi_14303", "fastapi_11194", "fastapi_12942", "fastapi_14099",
]

# The harness logs "Tool 'search_similar_code' not found" but the colored
# log interleaves ANSI escapes between "Tool" and the quoted name, so match
# the quoted name + "not found" instead.
SCHEMA_ERR = re.compile(r"'([^']{0,80})' not found")


def chunk_dirs(tag: str) -> dict[str, Path]:
    found = {}
    for c in (1, 2, 3):
        matches = sorted(OUT.glob(f"candidate_{tag}_c{c}_*"))
        if len(matches) != 1:
            raise SystemExit(f"expected exactly 1 smoke chunk dir for {tag} c{c}, got {len(matches)}")
        found[f"c{c}"] = matches[0]
    return found


def collect(tag: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for chunk, d in chunk_dirs(tag).items():
        summary = d / "results" / "summary.jsonl"
        if not summary.is_file():
            raise SystemExit(f"missing {summary}")
        for line in summary.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row["instance_id"]
            rec = {**row, "chunk": chunk, "exp_dir": d.name}
            log = d / "results" / "logs" / f"{tid}.log"
            schema_errors = 0
            schema_snips = []
            if log.is_file():
                text = log.read_text(encoding="utf-8", errors="replace")
                for m in SCHEMA_ERR.finditer(text):
                    schema_errors += 1
                    if len(schema_snips) < 3:
                        schema_snips.append(m.group(1))
            rec["schema_errors"] = schema_errors
            rec["schema_snips"] = schema_snips
            patch = d / "results" / "patches" / f"{tid}.patch"
            rec["patch_file_bytes"] = patch.stat().st_size if patch.is_file() else None
            rows[tid] = rec
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="e4b_ttc_v1_smoke",
                    help="chunk-dir tag: candidate_<tag>_c{1,2,3}_* "
                         "(v2 uses e4b_ttc_v2_smoke)")
    args = ap.parse_args()
    base = {a["task_id"]: a for a in json.loads(
        (BASELINE / "run_result.json").read_text())["attempts"]}
    rows = collect(args.tag)
    missing = [t for t in TASKS if t not in rows]
    print(f"=== {args.tag} 10-task smoke vs Nov 17 E4B baseline ===")
    print(f"{'task':<16}{'smoke':>8}{'base':>8}{'smk_pch':>9}{'smk_s':>8}{'tools':>7}{'schema':>8}{'chunk':>7}")
    solved = solved_base = 0
    for t in TASKS:
        r = rows.get(t)
        b = base.get(t)
        if r is None:
            print(f"{t:<16}{'MISSING':>8}")
            continue
        s = bool(r["resolved"])
        solved += s
        solved_base += bool(b["resolved"])
        print(f"{t:<16}{str(int(s)):>8}{str(int(b['resolved'])):>8}"
              f"{r['patch_chars']:>9}{r['duration_seconds']:>8.1f}{r['tool_calls']:>7}"
              f"{r['schema_errors']:>8} {t if r['schema_snips'] else '':<0}"
              f"{r['chunk']:>7}")
    durs = [rows[t]["duration_seconds"] for t in TASKS if t in rows]
    durs_sorted = sorted(durs)

    def pct(p: float) -> float:
        if not durs_sorted:
            return 0.0
        k = (len(durs_sorted) - 1) * p
        f, c = int(k), min(int(k) + 1, len(durs_sorted) - 1)
        return durs_sorted[f] + (durs_sorted[c] - durs_sorted[f]) * (k - f)

    no_patch = [t for t in TASKS if t in rows and rows[t]["patch_chars"] == 0]
    schema_tasks = [t for t in TASKS if t in rows and rows[t]["schema_errors"] > 0]
    total_schema = sum(rows[t]["schema_errors"] for t in rows)
    print(f"\nsolve: smoke {solved}/10  vs  baseline {solved_base}/10")
    print(f"NO_PATCH: {len(no_patch)}/10 ({len(no_patch)*10}%)  {no_patch}")
    print(f"tool-schema-error tasks: {len(schema_tasks)}/10 ({len(schema_tasks)*10}%)  "
          f"total malformed-call events: {total_schema}")
    for t in TASKS:
        if t in rows and rows[t]["schema_errors"]:
            print(f"  {t}: {rows[t]['schema_snips']}")
    print(f"wall p50 = {pct(0.5):.1f}s   p90 = {pct(0.9):.1f}s  (n={len(durs)})")
    print(f"wall per task: {[(t, round(rows[t]['duration_seconds'],1)) for t in TASKS if t in rows]}")
    if missing:
        print(f"MISSING TASKS: {missing}")
    for t in TASKS:
        if t in rows and not rows[t]["resolved"]:
            r = rows[t]
            print(f"FAILED {t} [{r['exp_dir']}] log: "
                  f"{OUT/r['exp_dir']/'results'/'logs'/ (t + '.log')}")


if __name__ == "__main__":
    main()
