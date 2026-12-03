"""Eval G001 and v2b on Codex's 16-task SWE-smith external panel (experiments/exp_G002_rft_v2_gate/)."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml
from adk_submission import validate_directory

R = Path.cwd()
GATE = R / "experiments/exp_G002_rft_v2_gate"
OUT = R / "experiments/exp_G003_crossrepo_rft"
PY = str(R / ".venv/bin/python")
BUDGETS = {"max_time_minutes": 3.0, "max_tool_calls": 24, "max_turns": 24, "timeout_seconds": 30}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wait_for_gpu(block_names=("vllm-e4b-rft-safety-gate",), poll_s=30):
    while True:
        names = set(subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).split())
        busy = [n for n in block_names if n in names]
        if not busy:
            # also wait until gate workers exit
            if not any("launch_external.py" in (p or "") for p in _pgrep()):
                return
        print(f"WAITING_GPU_GATE blocked_by={busy}", flush=True)
        time.sleep(poll_s)


def _pgrep():
    try:
        return subprocess.check_output(["pgrep", "-af", "launch_external|run_external"], text=True).splitlines()
    except subprocess.CalledProcessError:
        return []


def build_sub(name: str, adapter_name: str, adapter_path: Path, source: Path) -> Path:
    dest = R / "submissions" / name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("adapters"))
    bundle = dest / "adapters" / adapter_name
    bundle.mkdir(parents=True)
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(adapter_path / f, bundle / f)
    for p in (dest / "sub_agents").glob("*.yaml"):
        text = p.read_text()
        # rewrite whatever prior adapter pointer to ours
        import re

        text = re.sub(r"adapter:\s+\S+", f"adapter: {adapter_name}", text)
        p.write_text(text)
    cfg = yaml.safe_load((dest / "eval_config.yaml").read_text())
    # Four ADK keys only; timeout_seconds is the command timeout.
    cfg["evaluation"] = dict(BUDGETS)
    (dest / "eval_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    for p in (dest / "configs").glob("sampling*.yaml"):
        d = yaml.safe_load(p.read_text())
        d["temperature"] = 0.0
        d["max_output_tokens"] = 1024
        p.write_text(yaml.safe_dump(d, sort_keys=False))
    validate_directory(dest)
    print("ADK_VALIDATION=OK", name, flush=True)
    return dest


def start_dual_vllm(adapters: dict[str, Path], container="vllm-e4b-g001-v2b-gate", port=8010):
    try:
        image = json.loads(subprocess.check_output(["docker", "inspect", "vllm-e4b-rft-safety-gate"]))[0]["Config"]["Image"]
    except Exception:
        image = "d13ae7abc9fc"
    subprocess.run(["docker", "rm", "-f", container], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # staging bundle
    bundle = OUT / "serving_bundle_gate"
    if bundle.exists():
        shutil.rmtree(bundle)
    (bundle / "adapters").mkdir(parents=True)
    lora_args = []
    for name, path in adapters.items():
        dest = bundle / "adapters" / name
        shutil.copytree(path, dest, dirs_exist_ok=True)
        lora_args.append(f"{name}=/bundle/adapters/{name}")
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        container,
        "--gpus",
        "all",
        "--ipc",
        "host",
        "-p",
        f"{port}:8000",
        "-v",
        str(R / "models/gemma-4-E4B-it-qat-w4a16-ct") + ":/model:ro",
        "-v",
        str(bundle) + ":/bundle:ro",
        image,
        "/model",
        "--served-model-name",
        "gemma-4-e4b-it-qat-w4a16-ct",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--gpu-memory-utilization",
        "0.40",
        "--max-model-len",
        "32768",
        "--dtype",
        "bfloat16",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--enable-lora",
        "--max-loras",
        str(len(adapters)),
        "--max-lora-rank",
        "16",
        "--lora-modules",
        *lora_args,
    ]
    subprocess.run(cmd, check=True)
    p = subprocess.Popen(["docker", "logs", "-f", container], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.stdout is not None
    for line in p.stdout:
        if "Engine core initialization failed" in line:
            raise RuntimeError(line)
        if "Application startup complete" in line:
            break
    p.terminate()
    return container


def launch_panel(policy: str, adapter: str, submission: Path):
    rows = [json.loads(l) for l in (GATE / "repo_disjoint_tasks.jsonl").read_text().splitlines()]
    assert len(rows) == 16
    procs = []
    for c in range(3):
        tasks = rows[c::3]
        out = OUT / f"gate_{policy}_c{c}"
        if out.exists():
            shutil.rmtree(out)
        manifest = OUT / f"manifest_gate_{policy}_c{c}.json"
        d = {
            "experiment_id": f"gate_{policy}_c{c}",
            "pre_run": True,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "base_model": "gemma-4-e4b-it-qat-w4a16-ct",
            "adapter_sha256": sha(R / f"adapters/{adapter}/adapter_model.safetensors"),
            "prompt_sha256": {str(p.relative_to(submission)): sha(p) for p in (submission / "prompts").glob("*")},
            "agent_config_sha256": sha(submission / "agent.yaml"),
            "evaluation_config_sha256": sha(submission / "eval_config.yaml"),
            "task_ids": [r["instance_id"] for r in tasks],
            "task_snapshots": {
                r["instance_id"]: {"sha256": sha(R / "results/swesmith_distill/snapshots" / f'{r["instance_id"]}.tgz')}
                for r in tasks
            },
            "runner_sha256": sha(GATE / "run_external.py"),
            "corpus": "SWE-smith (not SWE-bench Verified/Lite)",
            "six_tools_only": True,
            "budgets": BUDGETS,
        }
        manifest.write_text(json.dumps(d, indent=2))
        env = {
            **os.environ,
            "SUBMISSION_DIR": str(submission),
            "RESULTS_DIR": str(out),
            "GEMMA_MODEL_NAME": d["base_model"],
            "VLLM_PORT": "8010",
            "EXPERIMENT_MANIFEST_PATH": str(manifest),
            "KAGGLE_SANDBOX_DIR": str(R / "gemma-4-developer-agent/sandbox"),
        }
        log = (OUT / f"run_gate_{policy}_c{c}.log").open("w")
        p = subprocess.Popen(
            [PY, str(GATE / "run_external.py"), *d["task_ids"]],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        procs.append(p)
    codes = [p.wait() for p in procs]
    print("GATE_EXIT", policy, codes, flush=True)
    return codes


def summarize(policy: str):
    rows = []
    for c in range(3):
        tr = OUT / f"gate_{policy}_c{c}" / "task_results.jsonl"
        if not tr.is_file():
            # nested results/
            tr = OUT / f"gate_{policy}_c{c}" / "results" / "task_results.jsonl"
        if not tr.is_file():
            continue
        for line in tr.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    n = len(rows)
    solved = sum(1 for r in rows if r.get("resolved"))
    (OUT / f"score_gate16_{policy}.txt").write_text(f"{solved}/{n}\n")
    print(f"GATE16_{policy}", f"{solved}/{n}", flush=True)
    return solved, n


def main():
    wait_for_gpu()
    source = R / "submissions/exp_G001_sft82"
    sub_g001 = build_sub("exp_repo16_g001", "exp_G001_e4b_sft82", R / "adapters/exp_G001_e4b_sft82", source)
    sub_g003 = build_sub("exp_repo16_g003", "exp_G003_crossrepo_rft", R / "adapters/exp_G003_crossrepo_rft", source)
    container = start_dual_vllm(
        {
            "exp_G001_e4b_sft82": R / "adapters/exp_G001_e4b_sft82",
            "exp_G003_crossrepo_rft": R / "adapters/exp_G003_crossrepo_rft",
        }
    )
    # Parallel 6-worker pattern (matches Codex launch_external), dual LoRA on :8010.
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(launch_panel, "g001", "exp_G001_e4b_sft82", sub_g001),
            ex.submit(launch_panel, "v2b", "exp_G003_crossrepo_rft", sub_g003),
        ]
        codes = []
        for f in concurrent.futures.as_completed(futs):
            codes += f.result()
    summarize("g001")
    summarize("g003")
    subprocess.run(["docker", "stop", container], check=False)
    sys.exit(int(any(codes)))


if __name__ == "__main__":
    main()
