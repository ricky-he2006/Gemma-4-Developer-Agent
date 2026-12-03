"""Filter Pass@6 harvest into short zero-error wins; materialize ATIF→SFT records."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

R = Path.cwd()
OUT = R / "experiments/exp_G003_crossrepo_rft"
sys_path_note = str(R / "gemma4-swe/scripts")
import sys

sys.path.insert(0, sys_path_note)
from sanitize_sft_tool_schema import process_record  # noqa: E402


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    system = (R / "submissions/exp_G001_sft82/prompts/baseline_solver.md").read_text()
    sys_sha = hashlib.sha256(system.encode()).hexdigest()
    held = set(json.loads((OUT / "split_audit.json").read_text())["val32"])
    held |= set(json.loads((OUT / "split_audit.json").read_text())["val38"])
    held |= set(json.loads((OUT / "split_audit.json").read_text())["clean_heldout"])
    held |= set(json.loads((R / "experiments/exp_G002_rft_v2_gate/gate_plan.json").read_text())["repo_disjoint_task_ids"])
    rev = {
        r["patch_sha256"]
        for r in json.loads((R / "gemma4-swe/data/improvement_program_v1/training_patch_revocations.json").read_text())[
            "patches"
        ]
    }
    records_dir = OUT / "pass6_accepted_records"
    records_dir.mkdir(exist_ok=True)
    stats = []
    for d in sorted(OUT.glob("results_pass6_k*_c*")):
        tr = d / "task_results.jsonl"
        if not tr.is_file():
            continue
        m = re.search(r"_k(\d+)_c(\d+)", d.name)
        rollout = int(m.group(1)) if m else -1
        for line in tr.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row.get("instance_id") or row.get("task_id")
            attempt_id = f"{d.name}:{tid}"
            base = {
                "task_id": tid,
                "rollout": rollout,
                "attempt_id": attempt_id,
                "resolved": bool(row.get("resolved")),
                "accepted": False,
            }
            if tid in held:
                base["rejection_reason"] = "heldout_or_ext16"
                stats.append(base)
                continue
            if not row.get("resolved"):
                base["rejection_reason"] = "not_resolved"
                stats.append(base)
                continue
            # Find trajectory
            trace = None
            for cand in [d / "traces" / f"trace_{tid}.json", d / "traces" / f"{tid}.json"]:
                if cand.is_file():
                    trace = cand
                    break
            if trace is None:
                # search
                hits = list((d / "traces").glob(f"*{tid}*")) if (d / "traces").exists() else []
                if hits:
                    trace = hits[0]
            if trace is None:
                base["rejection_reason"] = "missing_trajectory"
                stats.append(base)
                continue
            patch = None
            for cand in [d / "patches" / f"{tid}.patch", d / "patches" / f"{tid}.evaluated.patch"]:
                if cand.is_file():
                    patch = cand
                    break
            if patch is None and (d / "patches").exists():
                hits = list((d / "patches").glob(f"*{tid}*"))
                if hits:
                    patch = hits[0]
            patch_sha = row.get("evaluated_patch_sha256") or (sha(patch) if patch else None)
            if not patch_sha or patch_sha in rev:
                base["rejection_reason"] = "missing_or_revoked_patch"
                stats.append(base)
                continue
            trj = json.loads(trace.read_text())
            messages = [{"role": "system", "content": system}]
            tools = fee = malformed = 0
            submit = False
            steps = trj.get("steps") or trj.get("trajectory") or []
            for step in steps:
                if step.get("source") == "user":
                    messages.append({"role": "user", "content": step.get("message", "")})
                calls = step.get("tool_calls") or []
                if calls:
                    tools += len(calls)
                    malformed += sum(
                        c.get("function_name") not in {"run_command", "read_file", "edit_file", "submit_patch", "write_file", "get_status"}
                        for c in calls
                    )
                    # For training we only keep the four G001 tools; drop write_file/get_status traces as malformed for SFT compatibility
                    malformed += sum(c.get("function_name") in {"write_file", "get_status"} for c in calls)
                    obs = (step.get("observation") or {}).get("content")
                    malformed += int(len(calls) != 1 or obs is None)
                    tcs = [
                        {
                            "id": c.get("tool_call_id"),
                            "type": "function",
                            "function": {"name": c.get("function_name"), "arguments": c.get("arguments")},
                        }
                        for c in calls
                    ]
                    submit |= any(c["function"]["name"] == "submit_patch" for c in tcs)
                    messages.append({"role": "assistant", "content": step.get("message", ""), "tool_calls": tcs})
                    if len(calls) == 1 and obs is not None:
                        content = obs if isinstance(obs, str) else json.dumps(obs)
                        messages.append(
                            {
                                "role": "tool",
                                "name": calls[0].get("function_name"),
                                "tool_call_id": calls[0].get("tool_call_id"),
                                "content": content,
                            }
                        )
                        fee += int("FileEditError" in content or "old_string not found" in content)
                        malformed += int("INVALID_ARGUMENTS" in content or "MalformedToolCall" in content)
                elif step.get("source") == "agent" and step.get("message"):
                    messages.append({"role": "assistant", "content": step["message"]})
            record = {
                "instance_id": tid,
                "task_id": tid,
                "split": "train",
                "source": "swesmith_pass6_crossrepo",
                "final_patch_sha256": patch_sha,
                "messages": messages,
                "provenance": {
                    "attempt_id": attempt_id,
                    "rollout": rollout,
                    "trajectory_path": str(trace),
                    "trajectory_sha256": sha(trace),
                    "task_results_path": str(tr),
                    "evaluated_patch_path": str(patch) if patch else None,
                    "evaluated_patch_sha256": patch_sha,
                    "resolved": True,
                    "submit_patch_present": submit,
                    "total_tools": tools,
                    "FileEditError": fee,
                    "malformed_tool_calls": malformed,
                    "G001_prompt_sha256": sys_sha,
                    "gold_exposed": False,
                },
            }
            try:
                _, issues, _ = process_record(record, normalize=False)
                malformed += len(issues)
            except Exception:
                malformed += 1
            accepted = resolved = True
            accepted = tools <= 22 and fee == 0 and malformed == 0 and patch_sha not in rev
            base.update(
                {
                    "resolved": True,
                    "total_tools": tools,
                    "FileEditError": fee,
                    "malformed_tool_calls": malformed,
                    "patch_sha256": patch_sha,
                    "accepted": accepted,
                    "submit_patch_present": submit,
                }
            )
            if accepted:
                rec_path = records_dir / f"{d.name}__{tid}.json"
                rec_path.write_text(json.dumps(record))
                base["record_path"] = str(rec_path.relative_to(R))
            else:
                base["rejection_reason"] = "filter"
            stats.append(base)
    (OUT / "pass6_filter_audit.json").write_text(json.dumps(stats, indent=2))
    n_acc = sum(1 for s in stats if s.get("accepted"))
    n_tasks = len({s["task_id"] for s in stats if s.get("accepted")})
    print(json.dumps({"attempts": len(stats), "accepted": n_acc, "accepted_tasks": n_tasks}), flush=True)


if __name__ == "__main__":
    main()
