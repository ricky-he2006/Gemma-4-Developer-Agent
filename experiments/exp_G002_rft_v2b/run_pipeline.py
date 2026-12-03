"""Wait for Codex gate GPU, then prepare→train→ADK→val32→gate16 for v2b (+ G001 baselines).

Never kills vllm-e4b-rft-safety-gate or touches protected assets.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

R = Path.cwd()
OUT = R / "experiments/exp_G002_rft_v2b"
PY = str(R / ".venv/bin/python")
BLOCK = "vllm-e4b-rft-safety-gate"


def protected_ok() -> None:
    fp = json.loads((OUT / "protected_fingerprints.json").read_text())
    for path, h in fp.items():
        with (R / path).open("rb") as f:
            got = hashlib.file_digest(f, "sha256").hexdigest()
        assert got == h, path
    print("PROTECTED_ARTIFACTS_UNCHANGED=YES", flush=True)


def wait_gpu(poll_s: int = 45) -> None:
    """Never docker-stop Codex's container. Wait until it and its workers are gone."""
    workers_done_at = None
    while True:
        names = set(subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).split())
        try:
            procs = subprocess.check_output(["pgrep", "-af", "launch_external|run_external"], text=True)
        except subprocess.CalledProcessError:
            procs = ""
        gate_alive = BLOCK in names
        workers = ("launch_external" in procs) or ("run_external" in procs)
        if not gate_alive and not workers:
            print("GPU_FREE", flush=True)
            return
        if not workers and gate_alive:
            if workers_done_at is None:
                workers_done_at = time.time()
                print("GATE_WORKERS_DONE container_still_up (will NOT kill; waiting for Codex teardown)", flush=True)
            # Soft fallback: if Codex left an orphan server >20min after workers, stop waiting
            # only when GPU util is idle — still do not kill the named container here.
            elapsed = time.time() - workers_done_at
            try:
                util = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
            except Exception:
                util = "?"
            print(f"WAITING_ORPHAN_CONTAINER elapsed_s={elapsed:.0f} gpu={util}", flush=True)
            if elapsed > 1200:
                # Last resort: leave container running, but refuse to train on contended GPU.
                raise SystemExit(
                    "FATAL: Codex container still up >20min after workers; refusing to kill it. "
                    "Re-run train once vllm-e4b-rft-safety-gate is stopped."
                )
        else:
            workers_done_at = None
            print(f"WAITING_CODEX_GATE container={gate_alive} workers={bool(workers)}", flush=True)
        time.sleep(poll_s)


def main() -> None:
    protected_ok()
    print("PREPARE_DATA", flush=True)
    subprocess.run([PY, str(OUT / "prepare_data.py")], check=True, cwd=R)
    protected_ok()
    wait_gpu()
    protected_ok()
    print("TRAIN_V2B", flush=True)
    with (OUT / "train.log").open("w") as log:
        subprocess.run([PY, str(OUT / "train_rft.py")], cwd=R, stdout=log, stderr=subprocess.STDOUT, check=True)
    protected_ok()
    print("BUILD_SUBMISSIONS", flush=True)
    subprocess.run([PY, str(OUT / "build_submissions.py")], check=True, cwd=R)
    print("EVAL_VAL32_G001_AND_V2B", flush=True)
    subprocess.run([PY, str(OUT / "evaluate_val32.py"), "g001", "v2b"], check=True, cwd=R)
    print("EVAL_GATE16_G001_AND_V2B", flush=True)
    subprocess.run([PY, str(OUT / "evaluate_gate16.py")], check=True, cwd=R)
    protected_ok()
    print("V2B_PIPELINE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
