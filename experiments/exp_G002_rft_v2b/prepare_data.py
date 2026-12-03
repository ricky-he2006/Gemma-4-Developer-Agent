"""Build exp_G002_rft_v2b train set: ALL 82 G001 traces + short Pass@8 on NEW tasks only.

Fix vs v2 dilution:
- Do NOT collapse G001 by patch-hash (keep G00182 == 82).
- Append Pass@8 only for tasks absent from G001's unique task set.
- Filters: resolved, tools<=22, FileEditError==0, malformed==0, max 1/task, no Super.
"""
from __future__ import annotations

import collections
import hashlib
import json
import shutil
import sys
from pathlib import Path

R = Path.cwd()
OUT = R / "experiments/exp_G002_rft_v2b"
sys.path.insert(0, str(R / "gemma4-swe/scripts"))
from sanitize_sft_tool_schema import process_record  # noqa: E402


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name in (
        "split_audit.json",
        "protected_fingerprints.json",
        "unchanged_g001_hashes.json",
        "rollout_filter_audit.json",
    ):
        src = R / "experiments/exp_G002_rft_v2" / name
        dst = OUT / name
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)

    # Exact G001 LoRA recipe (byte-identical to G001 config).
    cfg_src = R / "experiments/exp_G001_sft82/config.yaml"
    cfg_dst = OUT / "config.yaml"
    if cfg_dst.is_symlink() or not cfg_dst.exists():
        if cfg_dst.exists() or cfg_dst.is_symlink():
            cfg_dst.unlink()
        shutil.copy2(cfg_src, cfg_dst)
    assert sha(cfg_dst) == sha(cfg_src)

    audit = json.loads((OUT / "split_audit.json").read_text())
    held = set(audit["val32"] + audit["val38"] + audit["clean_heldout"])
    dev = set(audit["dev91"])
    assert not held & dev
    system = (R / "submissions/exp_G001_sft82/prompts/baseline_solver.md").read_text()
    sys_sha = hashlib.sha256(system.encode()).hexdigest()
    original = json.loads((OUT / "unchanged_g001_hashes.json").read_text())
    assert sys_sha == original["prompts/baseline_solver.md"]
    rev = {
        r["patch_sha256"]
        for r in json.loads(
            (R / "gemma4-swe/data/improvement_program_v1/training_patch_revocations.json").read_text()
        )["patches"]
    }

    recovery_rows = []
    for audit_name in ("source_patch_recovery/audit.json", "source_patch_legacy/audit.json"):
        p = R / "experiments/exp_G002_rft_v2" / audit_name
        if p.exists():
            recovery_rows += json.loads(p.read_text())
    recovered = {r["source_path"]: r for r in recovery_rows}

    # --- G001: keep ALL 82 files (no internal patch-hash collapse) ---
    g001_files = sorted(
        p for p in (R / "experiments/exp_G001_sft82/data").glob("*.json") if p.name != "manifest.json"
    )
    assert len(g001_files) == 82, len(g001_files)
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
        elif not r.get("final_patch_sha256"):
            r["final_patch_sha256"] = f"missing_{tid}_{sha(p)}"
        for m in r["messages"]:
            if m.get("role") == "system":
                m["content"] = system
        _, issues, _ = process_record(r, normalize=False)
        assert not issues, (tid, issues[:2])
        r["source_provenance"] = {
            "source_path": str(p.relative_to(R)),
            "source_sha256": sha(p),
            "source_group": "G00182",
        }
        r["source"] = "G001_sft82_retention"
        g001_rows.append(r)
    assert len(g001_rows) == 82

    # --- Pass@8: new tasks only, tools<=22, fee==0, malformed==0, max1 ---
    stats = json.loads((OUT / "rollout_filter_audit.json").read_text())
    assert len(stats) == 728
    candidates = []
    for s in stats:
        if not s.get("resolved"):
            continue
        tid = s["task_id"]
        if tid in g001_tasks or tid in held or tid not in dev:
            continue
        if s.get("FileEditError", 0) != 0:
            continue
        if s.get("malformed_tool_calls", 0) != 0:
            continue
        tools = s.get("total_tools")
        if tools is None or tools > 22:
            continue
        if s.get("patch_sha256") in rev:
            continue
        candidates.append(s)

    by = collections.defaultdict(list)
    for s in candidates:
        by[s["task_id"]].append(s)
    selected_meta = []
    for tid, xs in by.items():
        xs = sorted(xs, key=lambda s: (s["total_tools"], s.get("FileEditError", 0), s["attempt_id"]))
        selected_meta.append(xs[0])
    selected_meta = sorted(selected_meta, key=lambda s: (s["total_tools"], s["attempt_id"]))

    attempt_index = {}
    for d in sorted(Path("results/improvement_program_v1").glob("candidate_exp_G001_pass8_k*_c*")):
        tr = d / "results" / "task_results.jsonl"
        if not tr.is_file():
            continue
        for line in tr.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            attempt_index[row["attempt_id"]] = (d, row)

    pass8_rows = []
    for meta in selected_meta:
        aid = meta["attempt_id"]
        tid = meta["task_id"]
        d, row = attempt_index[aid]
        path = d / "results" / "traces" / f"trace_{tid}.json"
        assert path.is_file()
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
                    c.get("function_name") not in {"run_command", "read_file", "edit_file", "submit_patch"}
                    for c in calls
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
            "source": "G001_pass8_onpolicy_new_task",
            "final_patch_sha256": row["evaluated_patch_sha256"],
            "messages": messages,
            "provenance": {
                "attempt_id": aid,
                "rollout": meta.get("rollout"),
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
            },
        }
        _, issues, _ = process_record(record, normalize=False)
        malformed += len(issues)
        assert tools <= 22 and fee == 0 and malformed == 0, (tid, tools, fee, malformed, issues[:2])
        assert row["evaluated_patch_sha256"] not in rev
        assert tid not in g001_tasks and tid in dev and tid not in held
        pass8_rows.append(record)

    # Keep Pass8 only if patch hash is not already present in the 82 G001 rows.
    g001_patches = {r["final_patch_sha256"] for r in g001_rows}
    pass8_kept = [r for r in pass8_rows if r["final_patch_sha256"] not in g001_patches]
    records = [("G00182", r) for r in g001_rows] + [("Pass8", r) for r in pass8_kept]
    assert sum(1 for g, _ in records if g == "G00182") == 82

    data = OUT / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir()
    files = []
    train_lines = []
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
        train_lines.append(json.dumps(r))
    (OUT / "train.jsonl").write_text("".join(x + "\n" for x in train_lines))

    for _, r in records:
        assert r["instance_id"] not in held

    summary = {
        "variant": "v2b_fix_dilution",
        "G00182": 82,
        "G001_unique_tasks": len(g001_tasks),
        "pass8_new_tasks_appended": len(pass8_kept),
        "pass8_new_task_ids": [r["instance_id"] for r in pass8_kept],
        "pass8_filter": {
            "resolved": True,
            "total_tools_max": 22,
            "FileEditError": 0,
            "malformed_tool_calls": 0,
            "max_per_task": 1,
            "only_tasks_absent_from_G001": True,
            "no_Super": True,
        },
        "total_training_traces": len(records),
        "unique_training_tasks": len({r["instance_id"] for _, r in records}),
        "heldout_overlap": 0,
        "system_prompt_sha256": sys_sha,
        "attempts": 728,
        "selected_new_traces": len(pass8_kept),
        "provenance_complete": True,
        "super_teacher": False,
        "rows": files,
    }
    (data / "manifest.json").write_text(json.dumps(summary, indent=2))
    (OUT / "DATASET_SUMMARY.json").write_text(
        json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2)
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
