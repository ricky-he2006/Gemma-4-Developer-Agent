#!/usr/bin/env python3
"""Run the one-time final clean-six gate on the frozen reproducible baseline."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"
PIPE = ROOT / "gemma4-swe"
PYTHON = ROOT / ".venv/bin/python"
OUT_ROOT = ROOT / "results/improvement_program_v1"
EXPECTED_ADAPTER = "addd2e593112725d2b212f6d9fc8bb341fcaad8b009f5859a18cc55042f4427e"
EXPECTED_PROMPT = "2be4cd43200c2d250bdaa1493280f467c88cb8730e0510dde6dd181b22340823"
EXPECTED_AGENT = "204a988536affa254e24b7f23c09a9ad419b4bf003ff199853f3ae967e186412"
EXPECTED_SAMPLING = "37cb84172ef5e5bb950c98d768aa0b46c9ea1e31cd1e4921098b00252fd2b7a0"
EXPECTED_EVAL = "17405614cbb32329706282fb073ccf794890191220334630cdd3e9b773788f4f"
SUBMISSION = ROOT / "submissions/repro_baseline_v1_guard_only_v1"
ADAPTER = ROOT / "results/improvement_program_v1/checkpoints/candidate_C_committed_ea90_pointer"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    holdout_doc = json.loads((PIPE / "data/splits/clean_heldout.json").read_text())
    tasks = holdout_doc.get("tasks", [])
    if len(tasks) != 6 or len(set(tasks)) != 6:
        raise SystemExit("clean held-out manifest must contain exactly six unique tasks")
    dev = set(json.loads((ROOT / "local_verify/split.json").read_text())["dev"])
    if set(tasks) & dev:
        raise SystemExit("clean held-out task overlaps DEVELOPMENT")

    required = [SUBMISSION / "agent.yaml", SUBMISSION / "prompts/system.md",
                SUBMISSION / "configs/sampling.yaml", SUBMISSION / "eval_config.yaml",
                ADAPTER / "adapter_model.safetensors", ADAPTER / "adapter_config.json"]
    if not all(p.is_file() for p in required):
        raise SystemExit("final candidate files are incomplete")
    hashes = {
        "adapter": sha(ADAPTER / "adapter_model.safetensors"),
        "prompt": sha(SUBMISSION / "prompts/system.md"),
        "agent": sha(SUBMISSION / "agent.yaml"),
        "sampling": sha(SUBMISSION / "configs/sampling.yaml"),
        "evaluation": sha(SUBMISSION / "eval_config.yaml"),
    }
    expected = {"adapter": EXPECTED_ADAPTER, "prompt": EXPECTED_PROMPT,
                "agent": EXPECTED_AGENT, "sampling": EXPECTED_SAMPLING,
                "evaluation": EXPECTED_EVAL}
    if hashes != expected:
        raise SystemExit(f"final gate candidate identity mismatch: {hashes}")

    docker = json.loads(subprocess.check_output(["docker", "inspect", "vllm-gemma"], text=True))[0]
    mount = next((m for m in docker["Mounts"] if m.get("Destination") == "/adapters/swe_lora"), None)
    if not mount or Path(mount["Source"]).resolve() != ADAPTER.resolve():
        raise SystemExit("live Gemma adapter mount differs from selected final candidate")
    port = docker.get("HostConfig", {}).get("PortBindings", {}).get("8000/tcp", [{}])[0].get("HostPort")
    if str(port) != "8000":
        raise SystemExit(f"unexpected live Gemma port mapping: {port}")
    live_hash = subprocess.check_output(
        ["docker", "exec", "vllm-gemma", "sha256sum", "/adapters/swe_lora/adapter_model.safetensors"],
        text=True,
    ).split()[0]
    if live_hash != EXPECTED_ADAPTER:
        raise SystemExit("live Gemma adapter bytes do not match final candidate")

    snapshots = {}
    for task_id in tasks:
        archive = PKG / "snapshots" / f"{task_id}.tgz"
        if not archive.is_file():
            raise SystemExit(f"missing clean held-out snapshot: {task_id}")
        snapshots[task_id] = {"path": str(archive.relative_to(ROOT)),
                              "sha256": sha(archive), "size": archive.stat().st_size}

    image = subprocess.check_output(["docker", "inspect", "vllm-gemma", "--format", "{{.Image}}"], text=True).strip()
    sandbox_image = subprocess.check_output(
        ["docker", "image", "inspect", "gemma4-sandbox:local", "--format", "{{.Id}}"], text=True
    ).strip()
    pip_freeze = subprocess.check_output([str(PYTHON), "-m", "pip", "freeze", "--all"], text=True)
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    evaluator = ROOT / ".venv/lib/python3.12/site-packages/swegemma/evaluate.py"
    verification = ROOT / ".venv/lib/python3.12/site-packages/swegemma/harness/verification.py"
    results_mod = ROOT / ".venv/lib/python3.12/site-packages/swegemma/results.py"

    experiment_id = f"final_clean_heldout_candidate_C_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{uuid.uuid4().hex[:8]}"
    exp_dir = OUT_ROOT / experiment_id
    exp_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "experiment_id": experiment_id,
        "created_utc": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        "candidate_label": "Candidate C selected final fallback",
        "purpose": "one-time clean six-task final held-out gate; no tuning afterward",
        "split": "CLEAN_FINAL_HELDOUT",
        "clean_heldout_manifest_sha256": sha_bytes((PIPE / "data/splits/clean_heldout.json").read_bytes()),
        "clean_heldout_task_ids": tasks,
        "task_ids": tasks,
        "base_model": "gemma-4-31b-it-qat-w4a16-ct",
        "base_model_identity": {
            "path": "models/gemma-4-31B-it-qat-w4a16-ct",
            "config_sha256": sha(ROOT / "models/gemma-4-31B-it-qat-w4a16-ct/config.json"),
            "weights_sha256": sha(ROOT / "models/gemma-4-31B-it-qat-w4a16-ct/model.safetensors"),
            "generation_config_sha256": sha(ROOT / "models/gemma-4-31B-it-qat-w4a16-ct/generation_config.json"),
        },
        "adapter_path": str(ADAPTER), "adapter_sha256": hashes["adapter"],
        "adapter_config_sha256": sha(ADAPTER / "adapter_config.json"),
        "prompt_sha256": hashes["prompt"], "agent_config_sha256": hashes["agent"],
        "sampling_config_sha256": hashes["sampling"], "evaluation_config_sha256": hashes["evaluation"],
        "submission_dir": str(SUBMISSION.relative_to(ROOT)),
        "runner_sha256": sha(ROOT / "local_verify/run_agent.py"),
        "evaluator_source_sha256": sha(evaluator),
        "evaluator_verification_source_sha256": sha(verification),
        "evaluator_results_source_sha256": sha(results_mod),
        "task_file_sha256": sha(PKG / "tasks.jsonl"),
        "git": {"commit": git_commit, "dirty": bool(git_status),
                "status_sha256": sha_bytes(git_status.encode())},
        "environment": {
            "python": sys.version, "platform": platform.platform(), "vllm_image_id": image,
            "evaluator_sandbox_image_id": sandbox_image,
            "python_environment_freeze_sha256": sha_bytes(pip_freeze.encode()),
            "vllm_host_config_sha256": sha_bytes(json.dumps(docker["HostConfig"], sort_keys=True).encode()),
            "vllm_environment_sha256": sha_bytes(json.dumps(docker["Config"].get("Env", []), sort_keys=True).encode()),
            "model_api_port": 8000, "container_command": docker["Config"]["Cmd"],
            "container_image": docker["Config"]["Image"],
        },
        "sampling": {"temperature": 0.1, "top_p": 0.95, "thinking_budget": 0,
                     "include_thoughts": False,
                     "seed": "UNKNOWN (vLLM command omits explicit seed; historical default is 0)"},
        "tool_schema": ["run_command", "read_file", "edit_file", "write_file", "get_status",
                        "submit_patch", "search_similar_code", "get_code_neighbors", "get_code_subgraph"],
        "timeout": {"task_minutes": 4.5, "command_seconds": 120, "max_tool_calls": 60, "max_turns": 100},
        "task_snapshots": snapshots,
        "selection_gold_informed": False,
        "evaluator": "gemma-4-developer-agent/swegemma.Evaluator; same-task TaskResult persisted by run_agent.py",
        "pre_run": True,
        "run_count_for_this_candidate": 1,
        "no_post_gate_tuning": True,
    }
    manifest_path = exp_dir / "manifest.pre_run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    results_dir = exp_dir / "results"
    env = os.environ.copy()
    env.pop("TOOL_POLICY_GUARD", None)
    env.pop("TASK_TYPE_ROUTING_PATH", None)
    env["SUBMISSION_DIR"] = str(SUBMISSION)
    env["RESULTS_DIR"] = str(results_dir)
    env["EXPERIMENT_MANIFEST_PATH"] = str(manifest_path)
    env["VLLM_PORT"] = "8000"
    env["VLLM_API_BASE"] = "http://127.0.0.1:8000/v1"
    start = time.time()
    completed = subprocess.run([str(PYTHON), str(ROOT / "local_verify/run_agent.py"), *tasks],
                               cwd=ROOT, env=env)
    rows_path = results_dir / "task_results.jsonl"
    rows = [json.loads(x) for x in rows_path.read_text().splitlines() if x.strip()] if rows_path.is_file() else []
    run_result = {"exit_code": completed.returncode, "wall_seconds": round(time.time() - start, 2),
                  "attempts": rows}
    (exp_dir / "run_result.json").write_text(json.dumps(run_result, indent=2) + "\n")
    subprocess.run([str(PYTHON), str(PIPE / "scripts/finalize_panel_provenance.py"),
                    str(exp_dir.relative_to(ROOT))], cwd=ROOT, check=True)
    print(json.dumps({"experiment_id": experiment_id, "exit_code": completed.returncode,
                      "completed_tasks": len(rows), "result_dir": str(exp_dir.relative_to(ROOT))}, indent=2))
    if completed.returncode:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
