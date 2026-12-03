#!/usr/bin/env python3
"""Launch sharded fail-fast Super harvest over dev91 (API only; no local GPU)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SUB = OUT / "submission"
MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
N_SHARDS = int(os.environ.get("SUPER_HARVEST_SHARDS", "6"))
RUNNER = OUT / "run_harvest_agent.py"


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    audit = json.loads((OUT / "split_audit.json").read_text())
    ids = list(audit["dev91"])
    val = set(audit["val32"])
    assert len(ids) == 91 and not set(ids) & val

    # Prompt integrity vs protected arm4_3
    for rel in ("prompts/system.md", "prompts/baseline_solver.md"):
        assert sha(SUB / rel) == sha(R / "submissions/e4b_ttc_arm4_3" / rel), rel

    procs = []
    for c in range(N_SHARDS):
        tasks = ids[c::N_SHARDS]
        if not tasks:
            continue
        bundle = OUT / f"teacher_c{c}"
        bundle.mkdir(exist_ok=True)
        results = bundle / "results"
        if results.exists() and any(results.iterdir()):
            print(f"SKIP nonempty {bundle}", flush=True)
            continue
        results.mkdir(parents=True, exist_ok=True)

        snaps = {}
        for t in tasks:
            p = R / "gemma-4-developer-agent/snapshots" / f"{t}.tgz"
            snaps[t] = {
                "path": str(p.relative_to(R)),
                "sha256": sha(p),
                "size": p.stat().st_size,
            }
        manifest = {
            "experiment_id": f"exp_SB_super_harvest_dev91_c{c}",
            "pre_run": True,
            "cloud_provider": "NVIDIA NIM",
            "cloud_model_id": MODEL,
            "base_model": MODEL,
            "checkpoint_sha256": None,
            "cloud_weights_accessible": False,
            "prompt_sha256": sha(SUB / "prompts/system.md"),
            "agent_config_sha256": sha(SUB / "agent.yaml"),
            "evaluation_config_sha256": sha(SUB / "eval_config.yaml"),
            "task_ids": tasks,
            "task_snapshots": snaps,
            "tool_policy_guard": None,
            "context_compaction": {
                "compaction_interval": 15,
                "token_threshold": 14336,
                "event_retention_size": 5,
                "overlap_size": 2,
            },
            "configuration_sha256": {
                str(p.relative_to(SUB)): sha(p) for p in SUB.rglob("*") if p.is_file()
            },
            "runner_sha256": sha(RUNNER),
            "split": "DEVELOPMENT",
            "gold_exposed_to_agent": False,
            "harvest_knobs": {
                "max_turns": 24,
                "max_tool_calls": 24,
                "max_tokens": 8192,
                "reasoning_effort": "low",
                "baseline_only": True,
                "arm4_3_prompts_untouched": True,
            },
        }
        man_path = bundle / "manifest.pre_run.json"
        man_path.write_text(json.dumps(manifest, indent=2))
        env = dict(os.environ)
        env.update(
            {
                "SUBMISSION_DIR": str(SUB),
                "RESULTS_DIR": str(results),
                "GEMMA_MODEL_NAME": MODEL,
                "EXPERIMENT_MANIFEST_PATH": str(man_path),
                "VLLM_API_BASE": "https://integrate.api.nvidia.com/v1",
                "NIM_HTTP_TIMEOUT": "180",
            }
        )
        log = open(bundle / "run.log", "w")
        p = subprocess.Popen(
            [str(R / ".venv/bin/python"), "-u", str(RUNNER), *tasks],
            cwd=R,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        procs.append((c, p, tasks))
        print(f"STARTED shard={c} n={len(tasks)} pid={p.pid}", flush=True)

    codes = []
    for c, p, tasks in procs:
        rc = p.wait()
        codes.append((c, rc, len(tasks)))
        print(f"DONE shard={c} rc={rc}", flush=True)
    print("HARVEST_EXIT_CODES", codes, flush=True)
    sys.exit(int(any(rc for _, rc, _ in codes)))


if __name__ == "__main__":
    main()
