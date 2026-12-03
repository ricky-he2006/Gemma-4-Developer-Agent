"""Eval G001 and/or v2b on full val32 under Kaggle-safe budgets. Does not kill Codex containers."""
from __future__ import annotations

import glob
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

R = Path.cwd()
OUT = R / "experiments/exp_G003_crossrepo_rft"
PY = str(R / ".venv/bin/python")


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def wait_for_gpu(block_names=("vllm-e4b-rft-safety-gate",), poll_s=30):
    """Wait until Codex gate container is gone. Never stop it ourselves."""
    while True:
        out = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True)
        names = set(out.split())
        busy = [n for n in block_names if n in names]
        if not busy:
            return
        print(f"WAITING_GPU blocked_by={busy}", flush=True)
        time.sleep(poll_s)


def start_vllm(container: str, adapter_name: str, adapter_path: Path, port: int = 8010) -> str:
    # Prefer the Pass8 image if present; else use the gate image id.
    images = subprocess.check_output(["docker", "images", "-q", "--filter", "reference=*vllm*"], text=True).split()
    # Fall back: inspect any existing gemma vllm image used previously
    try:
        image = json.loads(subprocess.check_output(["docker", "inspect", "vllm-e4b-rft-safety-gate"]))[0]["Config"]["Image"]
    except Exception:
        try:
            image = json.loads(subprocess.check_output(["docker", "inspect", "vllm-e4b-g001-pass8"]))[0]["Config"]["Image"]
        except Exception:
            # last known good from prior session
            image = "d13ae7abc9fc"
    subprocess.run(["docker", "rm", "-f", container], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
        str(adapter_path) + ":/adapters/swe_lora:ro",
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
        "--tensor-parallel-size",
        "1",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--enable-lora",
        "--lora-modules",
        f"{adapter_name}=/adapters/swe_lora",
        "--max-lora-rank",
        "128",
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


def run_val32(candidate: str, adapter_rel: str, submission: str, container: str, port: int = 8010):
    refs = sorted(glob.glob("results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json"))
    panels = [json.load(open(f))["task_ids"] for f in refs]
    assert len(panels) == 3 and len(set(sum(panels, []))) == 32
    ps = []
    for i, ids in enumerate(panels):
        log = (OUT / f"val32_{candidate}_c{i}.log").open("w")
        command = [
            PY,
            "-c",
            "import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); "
            "d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",
            "--candidate",
            f"{candidate}_val32_c{i}",
            "--adapter",
            adapter_rel,
            "--base-model",
            "gemma-4-e4b-it-qat-w4a16-ct",
            "--model-path",
            "models/gemma-4-E4B-it-qat-w4a16-ct",
            "--submission-dir",
            submission,
            "--server-port",
            str(port),
            "--container-name",
            container,
            "--selection-basis",
            "same_G001_val32_panel_temp0_kaggle_budgets",
            "--execute",
            "--task-ids",
            *ids,
        ]
        ps.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in ps]
    print("VAL32_EXIT_CODES", candidate, codes, flush=True)
    dirs = sorted(glob.glob(f"results/improvement_program_v1/candidate_{candidate}_val32_c*"))
    for i, d in enumerate(dirs):
        link = OUT / f"val32_{candidate}_c{i}"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to((R / d).resolve(), target_is_directory=True)
    r = subprocess.run([PY, "experiments/eval_helper.py", candidate, *dirs], capture_output=True, text=True)
    (OUT / f"score_val32_{candidate}.txt").write_text(r.stdout + r.stderr)
    print(r.stdout, flush=True)
    return codes, r.returncode


def assert_protected():
    for path, h in json.loads((OUT / "protected_fingerprints.json").read_text()).items():
        with (R / path).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == h, path
    print("PROTECTED_ARTIFACTS_UNCHANGED=YES", flush=True)


def main():
    models = sys.argv[1:] or ["g001", "v2b"]
    sys.path.insert(0, str(OUT))
    from build_submissions import build_g001_kaggle, build_v2b

    wait_for_gpu()
    assert_protected()
    failures = 0
    if "g001" in models:
        build_g001_kaggle()
        cname = "vllm-e4b-g001-val32-kaggle"
        start_vllm(cname, "exp_G001_e4b_sft82", R / "adapters/exp_G001_e4b_sft82")
        codes, rc = run_val32(
            "exp_G001_e4b_sft82_kaggle",
            "adapters/exp_G001_e4b_sft82",
            "submissions/exp_G001_e4b_sft82_kaggle",
            cname,
        )
        subprocess.run(["docker", "stop", cname], check=False)
        failures += int(any(codes) or rc)
    if "v2b" in models:
        build_v2b()
        cname = "vllm-e4b-g002-rft-v2b"
        start_vllm(cname, "exp_G003_crossrepo_rft", R / "adapters/exp_G003_crossrepo_rft")
        codes, rc = run_val32(
            "exp_G003_crossrepo_rft",
            "adapters/exp_G003_crossrepo_rft",
            "submissions/exp_G003_crossrepo_rft",
            cname,
        )
        subprocess.run(["docker", "stop", cname], check=False)
        failures += int(any(codes) or rc)
    assert_protected()
    sys.exit(failures)


if __name__ == "__main__":
    main()
