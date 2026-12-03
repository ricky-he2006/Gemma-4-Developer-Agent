"""Build G003 train.jsonl: all 82 G001 + short Pass@8 + short SWE-smith Pass@6 wins."""
from __future__ import annotations

import collections
import hashlib
import json
import shutil
import sys
from pathlib import Path

R = Path.cwd()
OUT = R / "experiments/exp_G003_crossrepo_rft"
sys.path.insert(0, str(R / "gemma4-swe/scripts"))
from sanitize_sft_tool_schema import process_record  # noqa: E402


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_held() -> set[str]:
    audit = json.loads((OUT / "split_audit.json").read_text())
    held = set(audit["val32"] + audit["val38"] + audit["clean_heldout"])
    gate = json.loads((R / "experiments/exp_G002_rft_v2_gate/gate_plan.json").read_text())
    held |= set(gate["repo_disjoint_task_ids"])
    return held


def materialize_pass8(system: str, sys_sha: str, held: set[str], rev: set[str], g001_tasks: set[str]):
    """All short clean Pass@8 wins (max 1/task), including tasks already in G001 (dedupe by patch later)."""
    stats = json.loads((R / "experiments/exp_G002_rft_v2/rollout_filter_audit.json").read_text())
    assert len(stats) == 728
    cands = []
    for s in stats:
        if not s.get("resolved"):
            continue
        if s["task_id"] in held:
            continue
        if s.get("FileEditError", 0) != 0 or s.get("malformed_tool_calls", 0) != 0:
            continue
        if (s.get("total_tools") or 999) > 22:
            continue
        if s.get("patch_sha256") in rev:
            continue
        cands.append(s)
    by = collections.defaultdict(list)
    for s in cands:
        by[s["task_id"]].append(s)
    selected = [sorted(xs, key=lambda s: (s["total_tools"], s["attempt_id"]))[0] for xs in by.values()]

    attempt_index = {}
    for d in sorted(Path("results/improvement_program_v1").glob("candidate_exp_G001_pass8_k*_c*")):
        tr = d / "results" / "task_results.jsonl"
        if not tr.is_file():
            continue
        for line in tr.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                attempt_index[row["attempt_id"]] = (d, row)

    rows = []
    for meta in selected:
        aid, tid = meta["attempt_id"], meta["task_id"]
        d, row = attempt_index[aid]
        path = d / "results" / "traces" / f"trace_{tid}.json"
        trace = json.loads(path.read_text())
        messages = [{"role": "system", "content": system}]
        tools = fee = malformed = 0
        submit = False
        for step in trace["steps"]:
            if step.get("source") == "user":
                messages.append({"role": "user", "content": step.get("message", "")})
            calls = step.get("tool_calls", [])
            if calls:
                tools += len(calls)
                malformed += sum(
                    c.get("function_name") not in {"run_command", "read_file", "edit_file", "submit_patch"} for c in calls
                )
                obs = step.get("observation", {}).get("content")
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
            "source": "G001_pass8_short",
            "final_patch_sha256": row["evaluated_patch_sha256"],
            "messages": messages,
            "provenance": {
                "attempt_id": aid,
                "trajectory_path": str(path),
                "trajectory_sha256": sha(path),
                "task_results_path": str(d / "results" / "task_results.jsonl"),
                "evaluated_patch_path": str(d / "results" / "patches" / f"{tid}.patch"),
                "evaluated_patch_sha256": row["evaluated_patch_sha256"],
                "resolved": True,
                "submit_patch_present": submit,
                "total_tools": tools,
                "FileEditError": fee,
                "malformed_tool_calls": malformed,
                "G001_prompt_sha256": sys_sha,
                "gold_exposed": False,
                "already_in_g001_tasks": tid in g001_tasks,
            },
        }
        _, issues, _ = process_record(record, normalize=False)
        malformed += len(issues)
        assert tools <= 22 and fee == 0 and malformed == 0
        rows.append(record)
    return rows


def materialize_swesmith(system: str, sys_sha: str, held: set[str], rev: set[str]):
    """Short clean Pass@6 wins from harvest_results."""
    audit_path = OUT / "pass6_filter_audit.json"
    assert audit_path.is_file(), "run filter_pass6.py first"
    stats = json.loads(audit_path.read_text())
    cands = [
        s
        for s in stats
        if s.get("accepted")
        and s["task_id"] not in held
        and s.get("patch_sha256") not in rev
        and (s.get("total_tools") or 999) <= 22
        and s.get("FileEditError", 0) == 0
        and s.get("malformed_tool_calls", 0) == 0
    ]
    by = collections.defaultdict(list)
    for s in cands:
        by[s["task_id"]].append(s)
    selected = [sorted(xs, key=lambda s: (s["total_tools"], s["attempt_id"]))[0] for xs in by.values()]
    rows = []
    for meta in selected:
        # Load pre-materialized record if filter wrote it
        if meta.get("record_path"):
            r = json.loads((R / meta["record_path"]).read_text())
        else:
            raise RuntimeError(f"missing record_path for {meta['attempt_id']}")
        for m in r["messages"]:
            if m.get("role") == "system":
                m["content"] = system
        r["provenance"]["G001_prompt_sha256"] = sys_sha
        _, issues, _ = process_record(r, normalize=False)
        assert not issues
        assert r["instance_id"] not in held
        rows.append(r)
    return rows


def main() -> None:
    held = load_held()
    system = (R / "submissions/exp_G001_sft82/prompts/baseline_solver.md").read_text()
    sys_sha = hashlib.sha256(system.encode()).hexdigest()
    original = json.loads((OUT / "unchanged_g001_hashes.json").read_text())
    assert sys_sha == original["prompts/baseline_solver.md"]
    rev = {
        r["patch_sha256"]
        for r in json.loads((R / "gemma4-swe/data/improvement_program_v1/training_patch_revocations.json").read_text())[
            "patches"
        ]
    }
    recovery_rows = []
    for n in ("source_patch_recovery/audit.json", "source_patch_legacy/audit.json"):
        p = R / "experiments/exp_G002_rft_v2" / n
        if p.exists():
            recovery_rows += json.loads(p.read_text())
    recovered = {r["source_path"]: r for r in recovery_rows}

    # G001 all 82
    g001_files = sorted(p for p in (R / "experiments/exp_G001_sft82/data").glob("*.json") if p.name != "manifest.json")
    assert len(g001_files) == 82
    g001_rows = []
    g001_tasks = set()
    for p in g001_files:
        r = json.loads(p.read_text())
        tid = r.get("instance_id") or r.get("task_id")
        assert tid not in held
        g001_tasks.add(tid)
        recovery = recovered.get(str(p.relative_to(R)))
        if recovery:
            if r.get("final_patch_sha256"):
                r["historical_patch_sha256"] = r["final_patch_sha256"]
            r["final_patch_sha256"] = recovery["patch_sha256"]
            r["patch_hash_recovery"] = recovery
        for m in r["messages"]:
            if m.get("role") == "system":
                m["content"] = system
        _, issues, _ = process_record(r, normalize=False)
        assert not issues
        r["source_provenance"] = {"source_path": str(p.relative_to(R)), "source_sha256": sha(p), "source_group": "G00182"}
        r["source"] = "G001_sft82_retention"
        g001_rows.append(r)
    assert len(g001_rows) == 82

    pass8_rows = materialize_pass8(system, sys_sha, held, rev, g001_tasks)
    swe_rows = materialize_swesmith(system, sys_sha, held, rev)

    # Deduplicate by patch hash; keep G00182 first, then Pass8, then SWE
    hashes = set()
    records = []
    dropped = collections.Counter()
    for group, rs in (("G00182", g001_rows), ("Pass8", pass8_rows), ("SWE", swe_rows)):
        for r in rs:
            h = r["final_patch_sha256"]
            if group != "G00182" and h in rev:
                dropped["revoked"] += 1
                continue
            if h in hashes:
                dropped[f"dup_{group}"] += 1
                continue
            # G001 may intentionally keep duplicate-task pairs (same or diff hash)
            if group == "G00182":
                hashes.add(h)
                records.append((group, r))
            else:
                hashes.add(h)
                records.append((group, r))
    # For G001, user wants all 82 — including duplicate hashes within G001.
    # Rebuild G001 without cross-hash collapse:
    records = [("G00182", r) for r in g001_rows]
    hashes = {r["final_patch_sha256"] for r in g001_rows}
    for group, rs in (("Pass8", pass8_rows), ("SWE", swe_rows)):
        for r in rs:
            h = r["final_patch_sha256"]
            if h in hashes or h in rev or r["instance_id"] in held:
                dropped[f"skip_{group}"] += 1
                continue
            hashes.add(h)
            records.append((group, r))

    assert sum(1 for g, _ in records if g == "G00182") == 82
    data = OUT / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir()
    files = []
    lines = []
    for i, (group, r) in enumerate(records):
        p = data / f"{i:04d}_{group}_{r['instance_id']}.json"
        p.write_text(json.dumps(r))
        files.append(
            {
                "path": str(p.relative_to(R)),
                "sha256": sha(p),
                "source_group": group,
                "instance_id": r["instance_id"],
                "final_patch_sha256": r["final_patch_sha256"],
            }
        )
        lines.append(json.dumps(r))
    (OUT / "train.jsonl").write_text("".join(x + "\n" for x in lines))
    summary = {
        "variant": "G003_crossrepo_rft",
        "G00182": 82,
        "pass8_short": sum(1 for g, _ in records if g == "Pass8"),
        "swe_short": sum(1 for g, _ in records if g == "SWE"),
        "total_training_traces": len(records),
        "unique_training_tasks": len({r["instance_id"] for _, r in records}),
        "heldout_overlap": 0,
        "ext16_overlap": 0,
        "system_prompt_sha256": sys_sha,
        "attempts_pass8": 728,
        "selected_new_traces": sum(1 for g, _ in records if g in {"Pass8", "SWE"}),
        "dropped": dict(dropped),
        "super_teacher": False,
        "rows": files,
    }
    (data / "manifest.json").write_text(json.dumps(summary, indent=2))
    (OUT / "DATASET_SUMMARY.json").write_text(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
