#!/usr/bin/env python3
"""Audit + ingest existing genuine teacher solves into teacher_acquisition_v1.

Does NOT modify source result trees or oracle datasets.
Does NOT train.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from compress import compress_messages  # noqa: E402
from schema import rewrite_messages_schema, validate_messages  # noqa: E402

# Reuse export helpers without rewriting them.
PIPE = HERE.parents[1]
PROJ = PIPE.parent
sys.path.insert(0, str(PIPE / "scripts"))
from export_glm_teacher_sft import (  # noqa: E402
    SYSTEM_MD,
    _hidden_resolved,
    _pick_solved_attempt,
    _problem,
    raw_to_messages,
)

SPLIT = PROJ / "local_verify" / "split.json"
GLM = PROJ / "results" / "glm53_nim_teacher_v2"
DS = PROJ / "results" / "deepseek_v41_teacher_v1"
OUT = PIPE / "data" / "teacher_acquisition_v1"
RAW = OUT / "teacher_acquisition_raw_v1"
CMP = OUT / "teacher_acquisition_compressed_v1"
REPORTS = OUT / "reports"
HOLDOUT = {"rich_2943", "rich_3278", "rich_3468", "rich_4077"}
BUDGET = (
    "Time budget: 4.5 minutes (270 s)  |  Tool call budget: 60  |  "
    "Turn budget: 100  |  Per-command timeout: 120 s"
)


def _load_split() -> tuple[set[str], set[str]]:
    raw = json.loads(SPLIT.read_text(encoding="utf-8"))
    return set(raw["dev"]), set(raw["val"])


def _copy_raw_attempt(src_att: Path, dest: Path, *, source: str, tid: str, role: str, el: dict) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    # Copy immutable artifacts; never alter originals.
    for name in (
        "raw_trajectory.jsonl",
        "eligibility.json",
        "metadata.json",
        "blind_final.diff",
        "final.diff",
        "curated_trajectory.json",
    ):
        p = src_att / name
        if p.is_file():
            shutil.copy2(p, dest / name)
    # Hidden eval reports if present.
    for sub in ("hidden_eval_blind", "hidden_eval", "hidden_eval_summary.json"):
        p = src_att / sub
        if p.is_file():
            shutil.copy2(p, dest / p.name)
        elif p.is_dir():
            target = dest / p.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(p, target)

    meta = {
        "task_id": tid,
        "source": source,
        "role": role,
        "attempt": src_att.name,
        "provenance": str(src_att),
        "eligibility": {
            "oracle_exposed": bool(el.get("oracle_exposed")),
            "no_gold_exposure": bool(el.get("no_gold_exposure", not el.get("oracle_exposed"))),
            "blind_resolved": el.get("blind_resolved"),
            "blind_feedback_resolved": el.get("blind_feedback_resolved"),
            "solution_eligible": el.get("solution_eligible"),
            "dataset_class": el.get("dataset_class") or role,
            "hidden_resolved": _hidden_resolved(src_att),
            "real_edit": el.get("real_edit"),
        },
        "immutable_raw": True,
        "note": "Copy of genuine teacher success. Do not edit; compress separately.",
    }
    (dest / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _messages_from_attempt(att: Path, tid: str) -> tuple[list[dict], dict, str]:
    system = SYSTEM_MD.read_text(encoding="utf-8")
    problem = _problem(tid)
    user = (
        f"{BUDGET}\n\nOffline environment: no network, no pip install. "
        f"Work only under /workspace.\n\nIssue:\n{problem}"
    )
    diff = ""
    for name in ("blind_final.diff", "final.diff"):
        dp = att / name
        if dp.is_file() and dp.stat().st_size > 10:
            diff = dp.read_text(encoding="utf-8", errors="replace")
            break
    messages, stats = raw_to_messages(
        att / "raw_trajectory.jsonl", system, user, final_diff=diff
    )
    return messages, stats, diff


def ingest_tree(root: Path, source: str, dev: set[str], val: set[str]) -> list[dict]:
    rows = []
    if not root.is_dir():
        return rows
    for tid_dir in sorted(root.iterdir()):
        if not tid_dir.is_dir() or tid_dir.name.startswith("_"):
            continue
        tid = tid_dir.name
        if tid in HOLDOUT:
            rows.append({"task_id": tid, "status": "skip_holdout", "source": source})
            continue
        picked = _pick_solved_attempt(tid_dir)
        if not picked:
            continue
        att, el, role = picked
        if el.get("oracle_exposed"):
            rows.append({"task_id": tid, "status": "reject_oracle_exposed", "source": source})
            continue
        hidden = _hidden_resolved(att)
        if hidden is False:
            rows.append({"task_id": tid, "status": "reject_hidden_fail", "source": source})
            continue

        raw_dir = RAW / tid
        _copy_raw_attempt(att, raw_dir, source=source, tid=tid, role=role, el=el)

        messages, export_stats, diff = _messages_from_attempt(att, tid)
        # Schema-normalized raw messages (still full length).
        messages_norm = rewrite_messages_schema(messages)
        (raw_dir / "messages_raw.json").write_text(
            json.dumps(
                {
                    "task_id": tid,
                    "source": source,
                    "role": role,
                    "messages": messages_norm,
                    "export_stats": export_stats,
                    "final_diff_chars": len(diff),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        compressed, cmeta = compress_messages(messages_norm)
        v_raw = validate_messages(messages_norm)
        v_cmp = validate_messages(compressed)

        split = "dev" if tid in dev else ("val" if tid in val else "other")
        # Acquisition corpus excludes val/holdout; still process for audit.
        acquisition_candidate = split == "dev" and tid not in HOLDOUT

        rec = {
            "task_id": tid,
            "source": source,
            "role": role,
            "split": split,
            "acquisition_split_ok": acquisition_candidate,
            "v3_resolved": None,  # filled after v3_dev_matrix
            "gold_exposed": bool(el.get("oracle_exposed")),
            "hidden_resolved": hidden if hidden is not None else True,
            "raw": cmeta["raw"],
            "compressed": cmeta["compressed"],
            "raw_tool_calls": cmeta["raw"]["tool_calls"],
            "compressed_tool_calls": cmeta["compressed"]["tool_calls"],
            "raw_model_turns": cmeta["raw"]["model_turns"],
            "compressed_model_turns": cmeta["compressed"]["model_turns"],
            "raw_reads": cmeta["raw"]["reads"],
            "compressed_reads": cmeta["compressed"]["reads"],
            "raw_searches": cmeta["raw"]["searches"],
            "compressed_searches": cmeta["compressed"]["searches"],
            "edits": cmeta["compressed"]["edits"],
            "pytest_calls": cmeta["compressed"]["pytest"],
            "submit_patch_present": cmeta["compressed"]["submit"] >= 1,
            "tool_schema_valid_raw": v_raw["ok"],
            "tool_schema_valid": v_cmp["ok"],
            "tool_schema_errors": v_cmp["errors"][:20],
            "compression_ratio": cmeta["compression_ratio_tools"],
            "estimated_student_budget_feasible": cmeta["estimated_student_feasible"],
            "preserved_repair_sequences": cmeta["preserved_repair_sequences"],
            "removal_examples": cmeta["removed"][:8],
        }

        if acquisition_candidate and v_cmp["ok"] and rec["edits"] >= 1 and rec["submit_patch_present"]:
            (CMP / f"{tid}.json").write_text(
                json.dumps(
                    {
                        "task_id": tid,
                        "source": source,
                        "role": role,
                        "split": "train",
                        "origin_split": split,
                        "gold_exposed": False,
                        "hidden_resolved": rec["hidden_resolved"],
                        "messages": compressed,
                        "metrics": rec,
                        "final_diff_chars": len(diff),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            rec["status"] = "ingested_acquisition"
        elif not acquisition_candidate:
            # Still keep compressed under staging for val bank audit, not acquisition.
            staging = OUT / "staging" / "compressed_non_acquisition"
            staging.mkdir(parents=True, exist_ok=True)
            (staging / f"{tid}.json").write_text(
                json.dumps({"task_id": tid, "source": source, "role": role, "messages": compressed, "metrics": rec}, indent=2)
                + "\n",
                encoding="utf-8",
            )
            rec["status"] = "ingested_non_acquisition_split"
        else:
            rec["status"] = "raw_ok_compressed_rejected"
            (OUT / "staging" / "rejected").mkdir(parents=True, exist_ok=True)
            (OUT / "staging" / "rejected" / f"{tid}.json").write_text(
                json.dumps(rec, indent=2) + "\n", encoding="utf-8"
            )

        rows.append(rec)
    return rows


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    CMP.mkdir(parents=True, exist_ok=True)
    dev, val = _load_split()

    rows: list[dict] = []
    rows.extend(ingest_tree(GLM, "glm_structured_teacher_v2", dev, val))
    rows.extend(ingest_tree(DS, "deepseek_agent_solve", dev, val))

    # Dedupe by task_id preferring GLM.
    by: dict[str, dict] = {}
    for r in rows:
        tid = r.get("task_id")
        if not tid or r.get("status", "").startswith("skip") or r.get("status", "").startswith("reject"):
            # keep audit row
            key = f"{tid}:{r.get('status')}"
            by[key] = r
            continue
        prev = by.get(tid)
        if prev is None:
            by[tid] = r
        elif prev.get("source") != "glm_structured_teacher_v2" and r.get("source") == "glm_structured_teacher_v2":
            by[tid] = r

    # Flatten for report: unique successes + skips
    successes = [r for r in by.values() if r.get("status", "").startswith("ingested") or r.get("status") == "raw_ok_compressed_rejected"]
    # Prefer unique task successes
    uniq = {}
    for r in rows:
        if r.get("gold_exposed"):
            continue
        if r.get("status") in {
            "ingested_acquisition",
            "ingested_non_acquisition_split",
            "raw_ok_compressed_rejected",
        }:
            tid = r["task_id"]
            if tid not in uniq or r.get("source") == "glm_structured_teacher_v2":
                uniq[tid] = r

    audit = {
        "n_rows": len(rows),
        "n_unique_genuine": len(uniq),
        "n_acquisition_split": sum(1 for r in uniq.values() if r.get("acquisition_split_ok")),
        "n_compressed_acquisition": sum(
            1 for r in uniq.values() if r.get("status") == "ingested_acquisition"
        ),
        "n_schema_valid": sum(1 for r in uniq.values() if r.get("tool_schema_valid")),
        "n_submit": sum(1 for r in uniq.values() if r.get("submit_patch_present")),
        "n_student_feasible": sum(
            1 for r in uniq.values() if r.get("estimated_student_budget_feasible")
        ),
        "by_source": {},
        "by_status": {},
        "tasks": sorted(uniq.values(), key=lambda r: r["task_id"]),
        "skips_rejects": [r for r in rows if str(r.get("status", "")).startswith(("skip", "reject"))],
        "note": (
            "v3_resolved still null until results/v3_dev_matrix completes. "
            "Acquisition corpus currently includes all DEV genuine solves; "
            "will filter to v3 FAIL after the matrix."
        ),
    }
    from collections import Counter

    audit["by_source"] = dict(Counter(r.get("source") for r in uniq.values()))
    audit["by_status"] = dict(Counter(r.get("status") for r in rows))

    # Distillability jsonl
    dpath = REPORTS / "distillability.jsonl"
    with dpath.open("w", encoding="utf-8") as fh:
        for r in sorted(uniq.values(), key=lambda x: x["task_id"]):
            fh.write(json.dumps(r) + "\n")

    (REPORTS / "existing_bank_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )

    # Metrics summary
    ratios = [r["compression_ratio"] for r in uniq.values() if r.get("compression_ratio") is not None]
    raw_tools = [r["raw_tool_calls"] for r in uniq.values()]
    cmp_tools = [r["compressed_tool_calls"] for r in uniq.values()]

    def med(xs):
        if not xs:
            return None
        xs = sorted(xs)
        return xs[len(xs) // 2]

    summary = {
        "unique_genuine": len(uniq),
        "acquisition_split_dev": audit["n_acquisition_split"],
        "compressed_written": audit["n_compressed_acquisition"],
        "median_raw_tools": med(raw_tools),
        "median_compressed_tools": med(cmp_tools),
        "median_compression_ratio": med(ratios),
        "schema_valid": audit["n_schema_valid"],
        "submit_patch": audit["n_submit"],
        "student_feasible": audit["n_student_feasible"],
        "repair_preserved_tasks": sum(
            1 for r in uniq.values() if (r.get("preserved_repair_sequences") or 0) > 0
        ),
    }
    (REPORTS / "existing_bank_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {REPORTS / 'existing_bank_audit.json'}")
    print(f"raw={RAW} compressed={CMP}")


if __name__ == "__main__":
    main()
