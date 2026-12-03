#!/usr/bin/env python3
"""Per-turn latency scanner for harness task logs (v3 gap diagnosis).

v2's root cause was 90-128s generation gaps: the patcher consumed the
full 2048-token budget at ~19 tok/s, so one turn took >100s and hit
max_tokens with a truncated {"raw": ""} tool call. v3 must show <15s
per turn.

The harness logs each event with an elapsed timestamp like
[   7.1s] (ANSI-colored). This scanner strips ANSI, extracts every
timestamped event, and reports:
  - the gap distribution between consecutive events (max / p90 / p50)
  - the single largest gap with surrounding context
  - presence of truncated tool calls ({"raw": ""} / "raw": "")
  - wall clock (last timestamp) and event count

Usage:
    .venv/bin/python gemma4-swe/scripts/scan_turn_latency.py <log> [<log> ...]
    ... --threshold 15   # exit 1 if any log has a gap >= threshold

Exit code 0 = every log's max gap is below --threshold (default 15).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
TS_RE = re.compile(r"^\s*\[\s*(\d+(?:\.\d+)?)s\]")
RAW_EMPTY_RE = re.compile(r'"\s*raw\s*"\s*:\s*"\s*"')


def scan(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    text = ANSI_RE.sub("", text)
    events: list[tuple[float, str]] = []
    for line in text.splitlines():
        m = TS_RE.match(line)
        if m:
            events.append((float(m.group(1)), line.strip()[:120]))
    gaps: list[tuple[float, int, float, float]] = []
    for i in range(1, len(events)):
        dt = events[i][0] - events[i - 1][0]
        if dt < 0:
            dt = 0.0
        gaps.append((dt, i, events[i - 1][0], events[i][0]))
    out = {
        "log": str(path),
        "events": len(events),
        "wall_s": events[-1][0] if events else None,
        "max_gap_s": max((g[0] for g in gaps), default=None),
        "p90_gap_s": (
            statistics.quantiles([g[0] for g in gaps], n=10)[8]
            if len(gaps) >= 10 else
            (max(g[0] for g in gaps) if gaps else None)),
        "p50_gap_s": (
            statistics.median([g[0] for g in gaps]) if gaps else None),
        "raw_empty_hits": len(RAW_EMPTY_RE.findall(text)),
    }
    if gaps:
        worst = max(gaps, key=lambda g: g[0])
        i = worst[1]
        ctx = [events[max(0, i - 2)][1], events[i - 1][1], events[i][1]]
        out["worst_gap_ctx"] = ctx
        out["worst_gap_s"] = round(worst[0], 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--threshold", type=float, default=15.0,
                    help="fail if any log's max gap >= threshold seconds")
    args = ap.parse_args()
    ok = True
    for p in args.logs:
        if not p.is_file():
            print(f"MISSING {p}", flush=True)
            ok = False
            continue
        r = scan(p)
        line = (f"{r['log']}: events={r['events']} wall={r['wall_s']}s "
                f"max_gap={r.get('worst_gap_s')}s "
                f"p90={r['p90_gap_s'] and round(r['p90_gap_s'], 1)}s "
                f"p50={r['p50_gap_s'] and round(r['p50_gap_s'], 1)}s "
                f"raw_empty={r['raw_empty_hits']}")
        print(line, flush=True)
        if r.get("worst_gap_ctx"):
            for c in r["worst_gap_ctx"]:
                print(f"    {c}", flush=True)
        if r["max_gap_s"] is not None and r["max_gap_s"] >= args.threshold:
            ok = False
            print(f"  ^^ GAP >= {args.threshold}s", flush=True)
    print(json.dumps({"ok": ok, "threshold": args.threshold}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
