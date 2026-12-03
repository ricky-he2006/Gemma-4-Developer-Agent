#!/usr/bin/env python3
"""Finalize acquisition pool from frozen v3 DEV matrix + existing teacher bank.

Filters compressed corpus to teacher PASS ∩ v3 FAIL only.
Populates v3_preservation_v1 for v3 PASS.
Does not train.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[1]
PROJ = PIPE.parent
OUT = PIPE / "data" / "teacher_acquisition_v1"
RAW = OUT / "teacher_acquisition_raw_v1"
CMP = OUT / "teacher_acquisition_compressed_v1"
PRES = OUT / "v3_preservation_v1"
REPORTS = OUT / "reports"
SPLIT = PROJ / "local_verify" / "split.json"
V3_SUMMARY = PROJ / "results" / "v3_dev_matrix" / "summary.jsonl"
V3_RESULTS = PROJ / "results" / "v3_dev_matrix"
HOLDOUT = {"rich_2943", "rich_3278", "rich_3468", "rich_4077"}
HELD = set(
    json.loads(
        (PIPE / "data" / "splits" / "clean_heldout.json").read_text(encoding="utf-8")
    )["tasks"]
)


def _load_v3() -> dict[str, dict]:
    rows = {}
    for line in V3_SUMMARY.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tid = r["instance_id"]
        rows[tid] = {
            "v3_resolved": bool(r.get("resolved")),
            "exit_code": r.get("exit_code"),
            "error": r.get("error"),
            "timeout": "timeout" in str(r.get("error") or "").lower()
            or r.get("exit_code") == -1,
            "raw": r,
        }
    return rows


def _teacher_dev_ids() -> set[str]:
    audit_path = REPORTS / "existing_bank_audit.json"
    if not audit_path.is_file():
        # fallback: raw dirs that are in dev
        split = json.loads(SPLIT.read_text(encoding="utf-8"))
        dev = set(split["dev"])
        return {p.name for p in RAW.iterdir() if p.is_dir() and p.name in dev}
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    return {
        t["task_id"]
        for t in audit["tasks"]
        if t.get("acquisition_split_ok") or t.get("split") == "dev"
    }


def main() -> None:
    if not V3_SUMMARY.is_file():
        raise SystemExit(f"missing {V3_SUMMARY}")

    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    dev = set(split["dev"])
    val = set(split["val"])
    v3 = _load_v3()

    # Stats from summary
    evaluated = [tid for tid in dev if tid in v3]
    missing = sorted(tid for tid in dev if tid not in v3)
    fail = sorted(
        tid
        for tid in evaluated
        if not v3[tid]["v3_resolved"]
        and tid not in val
        and tid not in HOLDOUT
        and tid not in HELD
    )
    # fail should already be subset of dev; exclude val/held/rich4 explicitly
    pass_tasks = sorted(tid for tid in evaluated if v3[tid]["v3_resolved"])

    teacher_dev = _teacher_dev_ids()
    teacher_pass_v3_pass = sorted(tid for tid in teacher_dev if tid in pass_tasks)
    teacher_pass_v3_fail = sorted(tid for tid in teacher_dev if tid in fail)
    uncovered = sorted(tid for tid in fail if tid not in teacher_dev)

    # Move compressed traces that are NOT teacher∩v3FAIL out of acquisition dir
    staging_pass = OUT / "staging" / "compressed_teacher_pass_v3_pass"
    staging_other = OUT / "staging" / "compressed_not_acquisition"
    staging_pass.mkdir(parents=True, exist_ok=True)
    staging_other.mkdir(parents=True, exist_ok=True)
    kept = []
    for f in list(CMP.glob("*.json")):
        tid = f.stem
        if tid in teacher_pass_v3_fail:
            kept.append(tid)
            rec = json.loads(f.read_text(encoding="utf-8"))
            rec["v3_resolved"] = False
            rec["acquisition_role"] = "teacher_pass_v3_fail"
            f.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        elif tid in teacher_pass_v3_pass:
            shutil.move(str(f), staging_pass / f.name)
        else:
            shutil.move(str(f), staging_other / f.name)

    # Preserve v3 successes
    PRES.mkdir(parents=True, exist_ok=True)
    for tid in pass_tasks:
        dest = PRES / tid
        dest.mkdir(parents=True, exist_ok=True)
        src_trace = V3_RESULTS / "traces" / f"trace_{tid}.json"
        src_log = V3_RESULTS / "logs" / f"{tid}.log"
        if src_trace.is_file():
            shutil.copy2(src_trace, dest / "trace.json")
        if src_log.is_file():
            shutil.copy2(src_log, dest / "agent.log")
        meta = {
            "task_id": tid,
            "source": "frozen_v3",
            "v3_resolved": True,
            "timeout": v3[tid]["timeout"],
            "exit_code": v3[tid]["exit_code"],
            "error": v3[tid]["error"],
        }
        (dest / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Per-task matrix dump
    matrix_rows = []
    for tid in sorted(dev):
        row = {
            "task_id": tid,
            "v3_evaluated": tid in v3,
            "v3_resolved": v3[tid]["v3_resolved"] if tid in v3 else None,
            "v3_failed": (not v3[tid]["v3_resolved"]) if tid in v3 else None,
            "timeout": v3[tid]["timeout"] if tid in v3 else None,
            "exit_code": v3[tid]["exit_code"] if tid in v3 else None,
            "error": v3[tid]["error"] if tid in v3 else None,
            "teacher_genuine": tid in teacher_dev,
            "in_acquisition_pool": tid in fail,
            "teacher_pass_v3_fail": tid in teacher_pass_v3_fail,
            "teacher_pass_v3_pass": tid in teacher_pass_v3_pass,
            "uncovered_v3_fail": tid in uncovered,
        }
        matrix_rows.append(row)
    (REPORTS / "v3_dev_matrix_table.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in matrix_rows), encoding="utf-8"
    )

    pool = {
        "description": (
            "DEVELOPMENT tasks where frozen v3 failed. "
            "Acquisition examples require genuine non-oracle teacher PASS on these."
        ),
        "n_dev": len(dev),
        "n_v3_evaluated": len(evaluated),
        "n_v3_fail": len(fail),
        "n_v3_pass": len(pass_tasks),
        "n_missing_eval": len(missing),
        "n_teacher_dev": len(teacher_dev),
        "n_teacher_pass_v3_pass": len(teacher_pass_v3_pass),
        "n_teacher_pass_v3_fail": len(teacher_pass_v3_fail),
        "n_already_covered_by_existing_bank": len(teacher_pass_v3_fail),
        "n_need_fresh_teacher": len(uncovered),
        "fail_tasks": fail,
        "pass_tasks": pass_tasks,
        "teacher_pass_v3_pass": teacher_pass_v3_pass,
        "teacher_pass_v3_fail": teacher_pass_v3_fail,
        "covered_by_bank": teacher_pass_v3_fail,
        "need_fresh_teacher": uncovered,
        "compressed_kept": sorted(kept),
        "missing_eval": missing,
    }
    (OUT / "acquisition_pool.json").write_text(json.dumps(pool, indent=2) + "\n")
    (REPORTS / "acquisition_pool.json").write_text(json.dumps(pool, indent=2) + "\n")

    # Run causal validation on remaining compressed
    subprocess.check_call([sys.executable, str(HERE / "validate_causal.py")], cwd=str(HERE))

    print(
        json.dumps(
            {
                "n_v3_pass": pool["n_v3_pass"],
                "n_v3_fail": pool["n_v3_fail"],
                "teacher_pass_v3_pass": pool["n_teacher_pass_v3_pass"],
                "teacher_pass_v3_fail": pool["n_teacher_pass_v3_fail"],
                "need_fresh_teacher": pool["n_need_fresh_teacher"],
                "compressed_kept": len(kept),
                "missing_eval": pool["n_missing_eval"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
