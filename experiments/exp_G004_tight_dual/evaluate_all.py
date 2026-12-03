#!/usr/bin/env python3
"""Eval exp_G004_tight_dual on val32 + ext16 with dual LoRA serving."""
from __future__ import annotations

import datetime
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

R = Path.cwd()
OUT = R / "experiments/exp_G004_tight_dual"
GATE = R / "experiments/exp_G002_rft_v2_gate"
PY = str(R / ".venv/bin/python")
os.environ["KAGGLE_SANDBOX_DIR"] = str(R / "gemma-4-developer-agent/sandbox")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def start_dual(adapters: dict[str, Path], stage1: str, container="vllm-e4b-g004-dual", port=8010) -> str:
    image = "d13ae7abc9fc"
    subprocess.run(["docker", "rm", "-f", container], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    bundle = OUT / "serving_bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    (bundle / "adapters").mkdir(parents=True)
    lora = []
    for name, path in adapters.items():
        dest = bundle / "adapters" / name
        shutil.copytree(path, dest, dirs_exist_ok=True)
        lora.append(f"{name}=/bundle/adapters/{name}")
    # Also mount stage1 at /adapters/swe_lora so run_provenanced_panel mount checks pass.
    stage1_path = adapters[stage1].resolve()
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
        "-v",
        str(stage1_path) + ":/adapters/swe_lora:ro",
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
        str(max(len(adapters), 2)),
        "--max-lora-rank",
        "128",
        "--logprobs-mode",
        "raw_logits",
        "--max-logprobs",
        "256",
        "--lora-modules",
        *lora,
    ]
    subprocess.run(cmd, check=True)
    p = subprocess.Popen(["docker", "logs", "-f", container], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.stdout
    for line in p.stdout:
        if "Engine core initialization failed" in line:
            raise RuntimeError(line)
        if "Application startup complete" in line:
            break
    p.terminate()
    return container


def probe_activation(adapters: list[str], port: int = 8010) -> dict:
    import time
    import urllib.request

    base = "gemma-4-e4b-it-qat-w4a16-ct"
    url = f"http://127.0.0.1:{port}/v1/completions"
    prompt = "def add(a, b):\n    return"

    def logits(model: str):
        payload = {
            "model": model,
            "prompt": prompt,
            "temperature": 0,
            "seed": 314159,
            "max_tokens": 1,
            "logprobs": 128,
            "return_tokens_as_token_ids": True,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.load(r)
        return d["choices"][0]["logprobs"]["top_logprobs"][0]

    a = logits(base)
    rows = []
    max_delta = 0.0
    for adapter in adapters:
        b = logits(adapter)
        common = set(a) & set(b)
        assert common
        delta = max(abs(a[t] - b[t]) for t in common)
        max_delta = max(max_delta, delta)
        rows.append({"adapter": adapter, "max_abs_delta": delta, "passed": delta > 0})
        assert delta > 0, (adapter, delta)
    report = {"rows": rows, "max_abs_delta_logit": max_delta, "activation_passed": True}
    (OUT / "activation_logit_report.json").write_text(json.dumps(report, indent=2))
    print("ACTIVATION_LOGIT_OK", json.dumps(report), flush=True)
    return report


def main() -> None:
    # Install SequentialAgent clean-tree reset between stages (prompts untouched).
    # Also expose sitecustomize via PYTHONPATH so panel subprocesses get the hook.
    sys.path.insert(0, str(OUT))
    os.environ["PYTHONPATH"] = str(OUT) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    from clean_tree_hook import install_clean_tree_hook

    install_clean_tree_hook()
    stage1 = json.loads((OUT / "stage1_choice.json").read_text())["adapter"]
    sub = R / "submissions/exp_G004_tight_dual"
    assert sub.exists()
    container = start_dual(
        {stage1: R / f"adapters/{stage1}", "e4b_onpolicy_v2": R / "adapters/e4b_onpolicy_v2"},
        stage1=stage1,
    )
    probe_activation([stage1, "e4b_onpolicy_v2"])
    refs = sorted(glob.glob("results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json"))
    panels = [json.load(open(f))["task_ids"] for f in refs]
    ps = []
    child_env = {**os.environ, "KAGGLE_SANDBOX_DIR": os.environ["KAGGLE_SANDBOX_DIR"], "PYTHONPATH": os.environ["PYTHONPATH"]}
    for i, ids in enumerate(panels):
        log = (OUT / f"val32_c{i}.log").open("w")
        cmd = [
            PY,
            "-c",
            "import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); "
            "d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",
            "--candidate",
            f"exp_G004_tight_dual_val32_c{i}",
            "--adapter",
            f"adapters/{stage1}",
            "--base-model",
            "gemma-4-e4b-it-qat-w4a16-ct",
            "--model-path",
            "models/gemma-4-E4B-it-qat-w4a16-ct",
            "--submission-dir",
            "submissions/exp_G004_tight_dual",
            "--server-port",
            "8010",
            "--container-name",
            container,
            "--selection-basis",
            "g004_dual_kaggle",
            "--execute",
            "--task-ids",
            *ids,
        ]
        ps.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=child_env))
    codes = [p.wait() for p in ps]
    dirs = sorted(glob.glob("results/improvement_program_v1/candidate_exp_G004_tight_dual_val32_c*"))
    if dirs:
        r = subprocess.run([PY, "experiments/eval_helper.py", "G004", *dirs], capture_output=True, text=True)
        (OUT / "score_val32.txt").write_text(r.stdout + r.stderr)
        print(r.stdout, flush=True)
    else:
        (OUT / "score_val32.txt").write_text("G004: no val32 result dirs\n")
        print("G004_VAL32_NO_DIRS", flush=True)

    rows = [json.loads(l) for l in (GATE / "repo_disjoint_tasks.jsonl").read_text().splitlines()]
    procs = []
    for c in range(3):
        tasks = rows[c::3]
        out = OUT / f"gate_c{c}"
        if out.exists():
            shutil.rmtree(out)
        manifest = OUT / f"manifest_gate_c{c}.json"
        d = {
            "experiment_id": f"g004_gate_c{c}",
            "pre_run": True,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "base_model": "gemma-4-e4b-it-qat-w4a16-ct",
            "adapter_sha256": sha(R / f"adapters/{stage1}/adapter_model.safetensors"),
            "prompt_sha256": {str(p.relative_to(sub)): sha(p) for p in (sub / "prompts").glob("*")},
            "agent_config_sha256": sha(sub / "agent.yaml"),
            "evaluation_config_sha256": sha(sub / "eval_config.yaml"),
            "task_ids": [r["instance_id"] for r in tasks],
            "task_snapshots": {
                r["instance_id"]: {"sha256": sha(R / "results/swesmith_distill/snapshots" / f'{r["instance_id"]}.tgz')}
                for r in tasks
            },
            "runner_sha256": sha(GATE / "run_external.py"),
            "corpus": "SWE-smith ext16",
        }
        manifest.write_text(json.dumps(d, indent=2))
        env = {
            **child_env,
            "SUBMISSION_DIR": str(sub),
            "RESULTS_DIR": str(out),
            "GEMMA_MODEL_NAME": d["base_model"],
            "VLLM_PORT": "8010",
            "EXPERIMENT_MANIFEST_PATH": str(manifest),
            "KAGGLE_SANDBOX_DIR": os.environ["KAGGLE_SANDBOX_DIR"],
        }
        log = (OUT / f"run_gate_c{c}.log").open("w")
        procs.append(
            subprocess.Popen([PY, str(GATE / "run_external.py"), *d["task_ids"]], env=env, stdout=log, stderr=subprocess.STDOUT)
        )
    gcodes = [p.wait() for p in procs]
    solved = n = 0
    ids = []
    for c in range(3):
        tr = OUT / f"gate_c{c}/task_results.jsonl"
        if tr.is_file():
            for line in tr.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                n += 1
                if row.get("resolved"):
                    solved += 1
                    ids.append(row.get("instance_id") or row.get("task_id"))
    (OUT / "score_gate16.txt").write_text(f"{solved}/{n}\nsolved={ids}\n")
    print("GATE16", f"{solved}/{n}", ids, flush=True)
    subprocess.run(["docker", "stop", container], check=False)
    sys.exit(int(any(codes) or any(gcodes)))


if __name__ == "__main__":
    main()
