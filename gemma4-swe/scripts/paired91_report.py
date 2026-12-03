#!/usr/bin/env python3
"""Paired 91-task DEV benchmark report: 31B base (A) vs 31B + swe_lora (B).

Merges every candidate_paired91_<arm>_* experiment dir (chunks + retries),
then reports per arm:
  - overall solve rate x/91
  - per-repo breakdown (fastapi / rich / requests / httpx)
  - p50 / p90 elapsed time (seconds, from summary duration_seconds)
  - failure breakdown over the unresolved:
      % NO_PATCH                 (0-byte patch)
      % tool-schema error        (malformed tool-call args in the trace)
      % touched-gold-but-failed  (non-empty patch touching >=1 gold file)
      (residual: non-empty patch missing all gold files)
  - paired deltas: A-only wins, B-only wins, both, neither
Writes results/improvement_program_v1/paired91_report.json and prints a
human summary. Read-only: never touches val or any submission.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/improvement_program_v1"
TASKS = ROOT / "gemma4-swe" / "tasks.jsonl" if (ROOT / "gemma4-swe" / "tasks.jsonl").is_file() \
    else ROOT / "gemma-4-developer-agent" / "tasks.jsonl"
DEV = sorted(json.loads((ROOT / "local_verify/split.json").read_text())["dev"])
ARMS = ("base", "lora")

SCHEMA_RE = re.compile(r"mandatory input parameters are not present|failed as the following")
GOLD_RE = re.compile(r"^\+\+\+ b/(.+)$", re.M)


def gold_files() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in TASKS.read_text().splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        patch = t.get("patch") or ""
        out[t["instance_id"]] = sorted(set(GOLD_RE.findall(patch)))
    return out


def collect(arm: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for d in sorted(OUT.glob(f"candidate_paired91_{arm}_*")):
        s = d / "results" / "summary.jsonl"
        if not s.is_file():
            continue
        for line in s.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            iid = row.get("instance_id")
            if iid and iid not in rows:
                row["_dir"] = d.name
                rows[iid] = row
    return rows


def trace_flags(arm_dir: str, iid: str) -> tuple[bool, int]:
    """Return (had_schema_error, max_identical_streak) for a task trace."""
    t = OUT / arm_dir / "results" / "traces" / f"trace_{iid}.json"
    if not t.is_file():
        return False, 0
    try:
        j = json.loads(t.read_text())
    except json.JSONDecodeError:
        return False, 0
    schema = False
    last = None
    streak = 0
    best = 0
    for s in j.get("steps", []):
        obs = s.get("observation") or {}
        content = obs.get("content") if isinstance(obs, dict) else None
        if isinstance(content, str) and SCHEMA_RE.search(content):
            schema = True
        for tc in s.get("tool_calls") or []:
            sig = (tc.get("function_name"), json.dumps(tc.get("arguments", {}), sort_keys=True))
            streak = streak + 1 if sig == last else 1
            best = max(best, streak)
            last = sig
    return schema, best


def stats(arm: str, rows: dict[str, dict], gold: dict[str, list[str]]) -> dict:
    n = len(rows)
    resolved = [i for i, r in rows.items() if r.get("resolved")]
    failed = {i: r for i, r in rows.items() if not r.get("resolved")}
    by_repo: Counter = Counter()
    for i in resolved:
        by_repo[i.split("_")[0]] += 1
    repo_tot = Counter(i.split("_")[0] for i in rows)
    durs = sorted(r.get("duration_seconds") or 0 for r in rows.values())
    def pctl(q: float) -> float:
        if not durs:
            return 0.0
        return durs[min(len(durs) - 1, int(q * len(durs)))]
    schema_err, loop5 = [], 0
    gold_failed, nogold_failed, nopatch = [], [], []
    for iid, r in failed.items():
        patch = (OUT / r["_dir"] / "results" / "patches" / f"{iid}.patch")
        touched = set(GOLD_RE.findall(patch.read_text(errors="ignore"))) if patch.is_file() else set()
        if (r.get("patch_chars") or 0) == 0:
            nopatch.append(iid)
        elif touched & set(gold.get(iid, [])):
            gold_failed.append(iid)
        else:
            nogold_failed.append(iid)
        se, streak = trace_flags(r["_dir"], iid)
        if se:
            schema_err.append(iid)
        if streak >= 5:
            loop5 += 1
    n_f = len(failed) or 1
    return {
        "arm": arm,
        "tasks_with_rows": n,
        "missing_tasks": sorted(set(DEV) - set(rows)),
        "resolved": len(resolved),
        "solve_rate": round(len(resolved) / len(DEV), 4) if DEV else None,
        "by_repo": {r: {"resolved": by_repo.get(r, 0), "total": repo_tot.get(r, 0)}
                    for r in ("fastapi", "rich", "requests", "httpx")},
        "elapsed_s": {"p50": pctl(0.5), "p90": pctl(0.9), "max": durs[-1] if durs else 0},
        "failure_breakdown": {
            "unresolved": len(failed),
            "no_patch": {"n": len(nopatch), "pct_of_unresolved": round(100 * len(nopatch) / n_f, 1)},
            "tool_schema_error": {"n": len(schema_err),
                                  "pct_of_unresolved": round(100 * len(schema_err) / n_f, 1),
                                  "ids": sorted(schema_err)},
            "touched_gold_but_failed": {"n": len(gold_failed),
                                        "pct_of_unresolved": round(100 * len(gold_failed) / n_f, 1)},
            "patch_missed_all_gold_files": {"n": len(nogold_failed),
                                            "pct_of_unresolved": round(100 * len(nogold_failed) / n_f, 1)},
            "identical_call_streak_ge5": loop5,
        },
        "resolved_task_ids": sorted(resolved),
    }


def main() -> None:
    gold = gold_files()
    report = {"dev_tasks": len(DEV), "arms": {}}
    for arm in ARMS:
        rows = collect(arm)
        report["arms"][arm] = stats(arm, rows, gold)
    a = set(report["arms"]["base"]["resolved_task_ids"])
    b = set(report["arms"]["lora"]["resolved_task_ids"])
    report["paired"] = {
        "a_only": sorted(a - b),
        "b_only": sorted(b - a),
        "both": sorted(a & b),
        "delta_lora_minus_base": len(b) - len(a),
    }
    out = OUT / "paired91_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    # human summary
    for arm in ARMS:
        s = report["arms"][arm]
        print(f"\n=== ARM {arm.upper()} : {s['resolved']}/91 "
              f"({s['solve_rate']}) rows={s['tasks_with_rows']} missing={len(s['missing_tasks'])}")
        print("  by repo:", {r: f"{d['resolved']}/{d['total']}" for r, d in s["by_repo"].items()})
        print(f"  elapsed p50={s['elapsed_s']['p50']:.0f}s p90={s['elapsed_s']['p90']:.0f}s")
        fb = s["failure_breakdown"]
        print(f"  failures ({fb['unresolved']}): no_patch {fb['no_patch']['n']} "
              f"({fb['no_patch']['pct_of_unresolved']}%), schema_err {fb['tool_schema_error']['n']} "
              f"({fb['tool_schema_error']['pct_of_unresolved']}%), "
              f"touched_gold_failed {fb['touched_gold_but_failed']['n']} "
              f"({fb['touched_gold_but_failed']['pct_of_unresolved']}%), "
              f"missed_gold {fb['patch_missed_all_gold_files']['n']} "
              f"({fb['patch_missed_all_gold_files']['pct_of_unresolved']}%)")
    p = report["paired"]
    print(f"\npaired: A-only {len(p['a_only'])} | B-only {len(p['b_only'])} | both {len(p['both'])} | "
          f"delta(lora-base)={p['delta_lora_minus_base']}")
    print(f"\nreport written: {out}")


if __name__ == "__main__":
    main()
