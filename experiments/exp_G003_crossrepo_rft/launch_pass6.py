"""Pass@6 harvest on oracle-valid cross-repo SWE-smith tasks using G001 sampler."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

R = Path.cwd()
OUT = R / "experiments/exp_G003_crossrepo_rft"
PY = str(R / ".venv/bin/python")
SUB = R / "submissions/exp_G001_pass6_crossrepo"
ADAPTER = R / "adapters/exp_G001_e4b_sft82"
CONTAINER = "vllm-e4b-g001-pass6-crossrepo"
K = 6
WORKERS = 6


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def start_vllm() -> None:
    image = "d13ae7abc9fc"
    subprocess.run(["docker", "rm", "-f", CONTAINER], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        CONTAINER,
        "--gpus",
        "all",
        "--ipc",
        "host",
        "-p",
        "8010:8000",
        "-v",
        str(R / "models/gemma-4-E4B-it-qat-w4a16-ct") + ":/model:ro",
        "-v",
        str(ADAPTER) + ":/adapters/swe_lora:ro",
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
        "--lora-modules",
        "exp_G001_e4b_sft82=/adapters/swe_lora",
        "--max-lora-rank",
        "128",
    ]
    subprocess.run(cmd, check=True)
    p = subprocess.Popen(["docker", "logs", "-f", CONTAINER], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.stdout is not None
    for line in p.stdout:
        if "Engine core initialization failed" in line:
            raise RuntimeError(line)
        if "Application startup complete" in line:
            break
    p.terminate()
    print("VLLM_READY", CONTAINER, flush=True)


def run_job(k: int, c: int, task_ids: list[str]) -> int:
    out = OUT / f"results_pass6_k{k:02d}_c{c:02d}"
    if out.exists() and (out / "task_results.jsonl").is_file():
        n = sum(1 for l in (out / "task_results.jsonl").read_text().splitlines() if l.strip())
        if n >= len(task_ids):
            print("SKIP_DONE", out.name, n, flush=True)
            return 0
        # partial — refuse append; remove for clean redo of this chunk only if incomplete
        import shutil

        shutil.rmtree(out)
    manifest = OUT / f"manifest_pass6_k{k:02d}_c{c:02d}.json"
    rows = {json.loads(l)["instance_id"]: json.loads(l) for l in (OUT / "harvest_tasks.jsonl").read_text().splitlines() if l.strip()}
    d = {
        "experiment_id": f"g003_pass6_k{k:02d}_c{c:02d}",
        "pre_run": True,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "base_model": "gemma-4-e4b-it-qat-w4a16-ct",
        "adapter_sha256": sha(ADAPTER / "adapter_model.safetensors"),
        "prompt_sha256": {str(p.relative_to(SUB)): sha(p) for p in (SUB / "prompts").glob("*")},
        "agent_config_sha256": sha(SUB / "agent.yaml"),
        "evaluation_config_sha256": sha(SUB / "eval_config.yaml"),
        "task_ids": task_ids,
        "task_snapshots": {
            tid: {"sha256": sha(R / "results/swesmith_distill/snapshots" / f"{tid}.tgz")} for tid in task_ids
        },
        "runner_sha256": sha(OUT / "run_harvest_worker.py"),
        "corpus": "SWE-smith cross-repo Pass@6",
        "temperature": 0.75,
        "rollout": k,
        "chunk": c,
    }
    manifest.write_text(json.dumps(d, indent=2))
    env = {
        **os.environ,
        "SUBMISSION_DIR": str(SUB),
        "RESULTS_DIR": str(out),
        "GEMMA_MODEL_NAME": d["base_model"],
        "VLLM_PORT": "8010",
        "EXPERIMENT_MANIFEST_PATH": str(manifest),
        "TASKS_JSONL": str(OUT / "harvest_tasks.jsonl"),
        "KAGGLE_SANDBOX_DIR": str(R / "gemma-4-developer-agent/sandbox"),
    }
    log = (OUT / f"pass6_k{k:02d}_c{c:02d}.log").open("w")
    print("START", f"k{k:02d}_c{c:02d}", len(task_ids), flush=True)
    r = subprocess.run([PY, str(OUT / "run_harvest_worker.py"), *task_ids], env=env, stdout=log, stderr=subprocess.STDOUT)
    print("FINISH", f"k{k:02d}_c{c:02d}", "exit", r.returncode, flush=True)
    return r.returncode


def main() -> None:
    plan = json.loads((OUT / "harvest_plan.json").read_text())
    ids = plan["task_ids"]
    assert len(ids) >= 40
    subprocess.run([PY, str(OUT / "prepare_pass6_submission.py")], check=True, cwd=R)
    start_vllm()
    jobs = []
    for k in range(K):
        # shuffle per rollout for diversity; chunk across WORKERS
        order = list(ids)
        import random

        random.Random(1337 + k).shuffle(order)
        for c in range(WORKERS):
            chunk = order[c::WORKERS]
            if chunk:
                jobs.append((k, c, chunk))
    (OUT / "pass6_jobs.json").write_text(
        json.dumps({"K": K, "workers": WORKERS, "n_tasks": len(ids), "attempts": K * len(ids), "jobs": len(jobs)}, indent=2)
    )
    codes = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(run_job, k, c, chunk) for k, c, chunk in jobs]
        for f in as_completed(futs):
            codes.append(f.result())
    subprocess.run(["docker", "stop", CONTAINER], check=False)
    print("PASS6_DONE", codes, "failures", sum(1 for x in codes if x), flush=True)
    sys.exit(int(any(codes)))


if __name__ == "__main__":
    main()
