#!/usr/bin/env python3
"""Phase1 overnight: wait oracle → Pass@6 → prepare → train → val32 → ext16."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

R = Path.cwd()
OUT = R / "experiments/exp_G003_crossrepo_rft"
PY = str(R / ".venv/bin/python")
SANDBOX = str(R / "gemma-4-developer-agent/sandbox")


def protected_ok() -> None:
    fp = json.loads((OUT / "protected_fingerprints.json").read_text())
    for path, h in fp.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == h, path
    print("PROTECTED_OK", flush=True)


def run(cmd: list[str], log: Path | None = None) -> None:
    print("RUN", cmd, flush=True)
    env = {**os.environ, "KAGGLE_SANDBOX_DIR": SANDBOX}
    if log:
        with log.open("w") as f:
            r = subprocess.run(cmd, cwd=R, env=env, stdout=f, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(cmd, cwd=R, env=env)
    if r.returncode != 0:
        raise SystemExit(f"FAILED {cmd} -> {r.returncode}")


def wait_oracle() -> None:
    while not (OUT / "harvest_plan.json").exists():
        print("WAITING_ORACLE", flush=True)
        time.sleep(30)
    print("ORACLE_DONE", flush=True)
    print((OUT / "harvest_plan.json").read_text()[:500], flush=True)


def main() -> None:
    protected_ok()
    wait_oracle()
    run([PY, str(OUT / "expand_oracle_if_needed.py")], OUT / "expand_oracle.log")
    run([PY, str(OUT / "launch_pass6.py")], OUT / "pass6_launch.log")
    run([PY, str(OUT / "filter_pass6.py")], OUT / "filter_pass6.log")
    run([PY, str(OUT / "prepare_data.py")], OUT / "prepare_data.log")
    run([PY, str(OUT / "train_rft.py")], OUT / "train.log")
    run([PY, str(OUT / "build_submissions.py")], OUT / "build_sub.log")
    run([PY, str(OUT / "evaluate_val32.py"), "v2b"], OUT / "eval_val32.log")
    run([PY, str(OUT / "evaluate_gate16.py")], OUT / "eval_gate16.log")
    protected_ok()
    (OUT / "PHASE1_COMPLETE.json").write_text(json.dumps({"ok": True}))
    print("PHASE1_COMPLETE", flush=True)
    # Continue overnight ladder
    run([PY, str(R / "experiments/exp_G004_tight_dual/run_phase2.py")], R / "experiments/exp_G004_tight_dual/phase2.log")
    print("PHASE2_COMPLETE", flush=True)
    run([PY, str(R / "experiments/exp_G005_rft_gen2/run_phase3.py")], R / "experiments/exp_G005_rft_gen2/phase3.log")
    print("PHASE3_COMPLETE", flush=True)
    run([PY, str(R / "experiments/write_morning_brief.py")], R / "experiments/morning_brief_write.log")
    protected_ok()
    print("OVERNIGHT_LADDER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
