#!/usr/bin/env python3
"""Filter Super harvest for E4B-distillable wins and save concise teacher traces.

malformed_tool_calls counts true tool-schema / parse failures only.
Parallel tool batches (Super habit) are normalized into sequential
assistant+tool pairs so E4B can learn them; each parallel batch is noted
in provenance but does not auto-reject.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ELIGIBLE = OUT / "eligible_traces"
RESOLVED = OUT / "resolved_traces"
ELIGIBLE.mkdir(parents=True, exist_ok=True)
RESOLVED.mkdir(parents=True, exist_ok=True)


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def count_metrics(trace: dict) -> tuple[int, int, int, int]:
    """Return (total_turns, FileEditError, malformed_tool_calls, parallel_batches)."""
    steps = trace.get("steps") or []
    agent_steps = [s for s in steps if isinstance(s, dict) and s.get("source") == "agent"]
    turns = len(agent_steps)
    fee = 0
    malformed = 0
    parallel = 0
    for step in steps:
        if not isinstance(step, dict):
            continue
        calls = step.get("tool_calls") or []
        obs = (step.get("observation") or {}).get("content")
        msg = step.get("message") or ""
        if isinstance(msg, str) and ("<TOOLCALL>" in msg or "<tool_call>" in msg):
            malformed += 1
        if not calls:
            continue
        if len(calls) > 1:
            parallel += 1
        if obs is None:
            malformed += 1
            continue
        text = obs if isinstance(obs, str) else json.dumps(obs)
        if "FileEditError" in text or "old_string not found" in text:
            fee += 1
        if "INVALID_ARGUMENTS" in text or "MalformedToolCall" in text:
            malformed += 1
        # Parallel obs is often a single combined blob; still OK if present.
    return turns, fee, malformed, parallel


def to_messages(trace: dict, system_prompt: str) -> list[dict]:
    """Convert ATIF to chat messages; expand parallel tool batches sequentially."""
    messages = [{"role": "system", "content": system_prompt}]
    for step in trace.get("steps") or []:
        if not isinstance(step, dict):
            continue
        if step.get("source") == "user":
            messages.append({"role": "user", "content": step.get("message", "")})
            continue
        calls = step.get("tool_calls") or []
        obs = (step.get("observation") or {}).get("content")
        if calls:
            # Expand parallel calls into sequential assistant turns for E4B.
            for i, c in enumerate(calls):
                content = (step.get("message", "") or "") if i == 0 else ""
                messages.append(
                    {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": [
                            {
                                "id": c.get("tool_call_id"),
                                "type": "function",
                                "function": {
                                    "name": c.get("function_name"),
                                    "arguments": c.get("arguments"),
                                },
                            }
                        ],
                    }
                )
                # Observation content: if parallel, observation is usually one
                # blob for the batch; attach full obs only to the last call to
                # avoid duplicating huge payloads on every expanded turn.
                if obs is None:
                    continue
                tool_content = (
                    (obs if isinstance(obs, str) else json.dumps(obs))
                    if (len(calls) == 1 or i == len(calls) - 1)
                    else json.dumps(
                        {
                            "status": "ok",
                            "note": "parallel_batch_member",
                            "batch_size": len(calls),
                            "index": i,
                            "function_name": c.get("function_name"),
                        }
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": c.get("function_name"),
                        "tool_call_id": c.get("tool_call_id"),
                        "content": tool_content,
                    }
                )
        elif step.get("source") == "agent" and step.get("message"):
            messages.append(
                {"role": "assistant", "content": step["message"], "loss": False}
            )
    return messages


def main() -> None:
    audit = json.loads((OUT / "split_audit.json").read_text())
    dev = set(audit["dev91"])
    val = set(audit["val32"])
    assert not dev & val

    system_prompt = (OUT / "submission/prompts/baseline_solver.md").read_text()
    stats = []
    kept = []
    seen = set()

    for bundle in sorted(OUT.glob("teacher_c*")):
        tr_path = bundle / "results" / "task_results.jsonl"
        if not tr_path.is_file():
            continue
        manifest = json.loads((bundle / "manifest.pre_run.json").read_text())
        for line in tr_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row["instance_id"]
            assert tid in dev and tid not in val
            if tid in seen:
                continue
            seen.add(tid)
            path = bundle / "results" / "traces" / f"trace_{tid}.json"
            if not path.is_file() and row.get("trajectory_path"):
                path = bundle / "results" / row["trajectory_path"]
            turns = fee = malformed = parallel = None
            accepted = False
            if path.is_file():
                trace = json.loads(path.read_text())
                turns, fee, malformed, parallel = count_metrics(trace)
                accepted = (
                    bool(row.get("resolved"))
                    and malformed == 0
                    and fee <= 1
                    and turns <= 22
                )
                messages = to_messages(trace, system_prompt)
                record = {
                    "instance_id": tid,
                    "task_id": tid,
                    "split": "train",
                    "source": "nemotron_super_dev91_verified",
                    "messages": messages,
                    "provenance": {
                        "attempt_id": row.get("attempt_id"),
                        "evaluator_resolved": bool(row.get("resolved")),
                        "trajectory_path": str(path.relative_to(R)),
                        "trajectory_sha256": sha(path),
                        "evaluated_patch_sha256": row.get("evaluated_patch_sha256"),
                        "teacher_model": manifest.get("cloud_model_id"),
                        "total_turns": turns,
                        "FileEditError": fee,
                        "malformed_tool_calls": malformed,
                        "parallel_tool_batches": parallel,
                        "parallel_normalized_to_sequential": True,
                        "gold_exposed": False,
                        "task_split": "dev91",
                        "accepted": accepted,
                        "filter": {
                            "resolved": True,
                            "malformed_tool_calls": 0,
                            "FileEditError_max": 1,
                            "total_turns_max": 22,
                            "parallel_batches_ok_if_normalized": True,
                        },
                    },
                }
                # Always keep resolved concise traces for blend selection.
                if row.get("resolved"):
                    (RESOLVED / f"{tid}.json").write_text(json.dumps(record, indent=2))
                    shutil.copy2(path, RESOLVED / f"trace_{tid}.json")
                if accepted:
                    (ELIGIBLE / f"{tid}.json").write_text(json.dumps(record, indent=2))
                    shutil.copy2(path, ELIGIBLE / f"trace_{tid}.json")
                    kept.append(record)
            stats.append(
                {
                    "task_id": tid,
                    "resolved": bool(row.get("resolved")),
                    "exit_code": row.get("test_exit_code"),
                    "error": (row.get("error") or "")[:160],
                    "total_turns": turns,
                    "FileEditError": fee,
                    "malformed_tool_calls": malformed,
                    "parallel_tool_batches": parallel,
                    "accepted": accepted,
                    "shard": bundle.name,
                }
            )

    (OUT / "filter_audit.json").write_text(json.dumps(stats, indent=2))
    (OUT / "clean_teacher.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in kept)
    )
    summary = {
        "completed_tasks": len(stats),
        "resolved": sum(1 for s in stats if s["resolved"]),
        "eligible": len(kept),
        "eligible_task_ids": sorted(r["instance_id"] for r in kept),
        "eligible_turn_stats": {
            "min": min((r["provenance"]["total_turns"] for r in kept), default=None),
            "max": max((r["provenance"]["total_turns"] for r in kept), default=None),
            "mean": (
                round(
                    sum(r["provenance"]["total_turns"] for r in kept) / len(kept), 2
                )
                if kept
                else None
            ),
        },
        "filter": {
            "resolved": True,
            "malformed_tool_calls": 0,
            "FileEditError_max": 1,
            "total_turns_max": 22,
            "parallel_batches_normalized": True,
        },
        "val32_overlap": 0,
        "blend_hint": "~30% Super eligible + ~70% G001 Pass@8 for G001_rft_v2",
        "eligible_dir": str(ELIGIBLE.relative_to(R)),
        "resolved_dir": str(RESOLVED.relative_to(R)),
    }
    (OUT / "ELIGIBLE_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if len(stats) < 91:
        print(f"NOTE: incomplete harvest {len(stats)}/91", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
