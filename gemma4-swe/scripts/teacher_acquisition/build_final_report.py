#!/usr/bin/env python3
"""Build final pre-SFT acquisition report. Does not train."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median

PIPE = Path(__file__).resolve().parents[1]
OUT = PIPE / "data" / "teacher_acquisition_v1"
REPORTS = OUT / "reports"
CMP = OUT / "teacher_acquisition_compressed_v1"
PRES = OUT / "v3_preservation_v1"
FRESH = Path(__file__).resolve().parents[2] / "results" / "teacher_acquisition_v1" / "glm_fresh"


def _med(xs):
    return median(xs) if xs else None


def main() -> None:
    pool = json.loads((OUT / "acquisition_pool.json").read_text())
    causal = {}
    cp = REPORTS / "causal_validation.json"
    if cp.is_file():
        causal = json.loads(cp.read_text())
    csum = causal.get("summary") or {}

    # Eligible acquisition traces
    eligible = []
    for f in CMP.glob("*.json"):
        rec = json.loads(f.read_text())
        if rec.get("acquisition_eligible") or (rec.get("validation") or {}).get(
            "acquisition_eligible"
        ):
            eligible.append(rec)
        elif rec.get("v3_resolved") is False:
            # include with validation flags for counting
            eligible.append(rec)

    # Prefer validation file eligible list
    elig_ids = set(csum.get("eligible_tasks") or [])
    elig_recs = []
    for f in CMP.glob("*.json"):
        rec = json.loads(f.read_text())
        if f.stem in elig_ids or rec.get("acquisition_eligible"):
            elig_recs.append(rec)

    bands = Counter()
    repair = 0
    ratios = []
    raw_tools = []
    cmp_tools = []
    for rec in elig_recs:
        m = rec.get("metrics") or {}
        v = rec.get("validation") or {}
        band = v.get("feasibility_band") or m.get("feasibility_band")
        if not band:
            n = None
            if m.get("compressed"):
                n = m["compressed"].get("tool_calls")
            band = (
                "<=30"
                if (n or 99) <= 30
                else "31-40"
                if n <= 40
                else "41-50"
                if n <= 50
                else ">50"
            ) if n is not None else "unknown"
        bands[band] += 1
        if (m.get("preserved_repair_sequences") or 0) > 0:
            repair += 1
        if m.get("compression_ratio") is not None:
            ratios.append(m["compression_ratio"])
        if m.get("raw_tool_calls") is not None:
            raw_tools.append(m["raw_tool_calls"])
        if m.get("compressed_tool_calls") is not None:
            cmp_tools.append(m["compressed_tool_calls"])

    # Fresh mining stats if present
    fresh = {
        "attempted": 0,
        "attempt1": 0,
        "attempt2": 0,
        "attempt3": 0,
        "still_unsolved": [],
        "failure_classes": {},
    }
    prog = FRESH / "progress.json"
    mining = REPORTS / "fresh_mining_stats.json"
    if mining.is_file():
        fresh = json.loads(mining.read_text())
    elif prog.is_file():
        fresh["note"] = "progress.json present; run update_fresh_stats"

    n_pres = sum(1 for p in PRES.iterdir() if p.is_dir()) if PRES.is_dir() else 0

    n_acq = len(elig_recs)
    recommend = (
        n_acq >= 20
        and csum.get("schema_valid", 0) >= int(0.9 * max(n_acq, 1))
        and csum.get("causal_valid", 0) >= int(0.8 * max(n_acq, 1))
    )

    report = {
        "FROZEN_V3": {
            "total_DEVELOPMENT": 91,
            "PASS": pool.get("n_v3_pass"),
            "FAIL": pool.get("n_v3_fail"),
            "missing_eval": pool.get("n_missing_eval"),
        },
        "EXISTING_REAL_TEACHER_BANK": {
            "genuine_DEV_solves": pool.get("n_teacher_dev"),
            "teacher_PASS_intersect_v3_PASS": pool.get("n_teacher_pass_v3_pass"),
            "teacher_PASS_intersect_v3_FAIL": pool.get("n_teacher_pass_v3_fail"),
        },
        "FRESH_MINING": fresh,
        "FINAL_ACQUISITION_BANK": {
            "total_v3_FAIL_teacher_PASS_eligible": n_acq,
            "bands": dict(bands),
            "schema_valid": csum.get("schema_valid"),
            "causal_valid": csum.get("causal_valid"),
            "patch_preserved": csum.get("patch_preserved"),
            "hidden_resolved": csum.get("hidden_resolved"),
            "failed_test_repair_preserved": repair,
            "eligible_tasks": sorted(elig_ids) or [r.get("task_id") for r in elig_recs],
        },
        "COMPRESSION": {
            "median_raw_tools": _med(raw_tools),
            "median_compressed_tools": _med(cmp_tools),
            "median_compression_ratio": _med(ratios),
        },
        "PRESERVATION_BANK": {"n_v3_success_trajectories": n_pres},
        "RECOMMEND_TINY_SFT": recommend,
        "RECOMMENDATION": (
            "Enough for a tiny conservative SFT experiment on acquisition_eligible only, "
            "with v3_preservation replay mixed later — but do NOT start automatically."
            if recommend
            else "Bank still thin or validation weak; continue teacher mining / tighten compression before any SFT."
        ),
        "NO_SFT_STARTED": True,
    }
    (REPORTS / "final_acquisition_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    md = []
    md.append("# Teacher acquisition v1 — FINAL report (NO SFT)")
    md.append("")
    md.append("## FROZEN V3")
    md.append(f"- total DEVELOPMENT = 91")
    md.append(f"- PASS = **{report['FROZEN_V3']['PASS']}**")
    md.append(f"- FAIL = **{report['FROZEN_V3']['FAIL']}**")
    md.append("")
    md.append("## EXISTING REAL TEACHER BANK")
    md.append(f"- genuine DEV solves = **{report['EXISTING_REAL_TEACHER_BANK']['genuine_DEV_solves']}**")
    md.append(
        f"- teacher PASS ∩ v3 PASS = **{report['EXISTING_REAL_TEACHER_BANK']['teacher_PASS_intersect_v3_PASS']}**"
    )
    md.append(
        f"- teacher PASS ∩ v3 FAIL = **{report['EXISTING_REAL_TEACHER_BANK']['teacher_PASS_intersect_v3_FAIL']}**"
    )
    md.append("")
    md.append("## FRESH MINING")
    md.append(f"```json\n{json.dumps(fresh, indent=2)}\n```")
    md.append("")
    md.append("## FINAL ACQUISITION BANK")
    md.append(
        f"- total eligible `v3 FAIL → teacher PASS` = **{n_acq}**"
    )
    md.append(f"- bands: {dict(bands)}")
    md.append(f"- schema valid: {csum.get('schema_valid')}")
    md.append(f"- causal valid: {csum.get('causal_valid')}")
    md.append(f"- patch preserved: {csum.get('patch_preserved')}")
    md.append(f"- failed-test→repair preserved: {repair}")
    md.append("")
    md.append("## COMPRESSION")
    md.append(f"- median raw tools: {report['COMPRESSION']['median_raw_tools']}")
    md.append(f"- median compressed tools: {report['COMPRESSION']['median_compressed_tools']}")
    md.append(f"- median ratio: {report['COMPRESSION']['median_compression_ratio']}")
    md.append("")
    md.append("## PRESERVATION BANK")
    md.append(f"- v3 successful trajectories: **{n_pres}**")
    md.append("")
    md.append("## Recommendation")
    md.append(report["RECOMMENDATION"])
    md.append("")
    md.append("**Do not start SFT automatically.**")
    (REPORTS / "final_acquisition_report.md").write_text("\n".join(md) + "\n")
    print(json.dumps(report, indent=2)[:3000])


if __name__ == "__main__":
    main()
