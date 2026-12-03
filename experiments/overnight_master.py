#!/usr/bin/env python3
"""Master overnight ladder: Phase0 locked → G003 → G004 → G005 → MORNING_BRIEF."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

R = Path.cwd()
PY = str(R / ".venv/bin/python")
SANDBOX = str(R / "gemma-4-developer-agent/sandbox")
LOG = R / "experiments/overnight_master.log"


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat()} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def protected_ok() -> None:
    fp = json.loads((R / "experiments/exp_G002_rft_v2/protected_fingerprints.json").read_text())
    for path, h in fp.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == h, path
    log(f"PROTECTED_OK n={len(fp)}")


def run(cmd: list[str], logfile: Path) -> None:
    log(f"RUN {' '.join(cmd)}")
    env = {**os.environ, "KAGGLE_SANDBOX_DIR": SANDBOX}
    with logfile.open("w") as f:
        r = subprocess.run(cmd, cwd=R, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        log(f"FAILED rc={r.returncode} log={logfile}")
        raise SystemExit(r.returncode)
    log(f"OK {logfile.name}")


def append_journal(text: str) -> None:
    p = R / "SANDBOX_JOURNAL.md"
    p.write_text(p.read_text() + text)


def phase1() -> None:
    # Ensure oracle running or done
    out = R / "experiments/exp_G003_crossrepo_rft"
    if not (out / "harvest_plan.json").exists() and not any(
        "select_and_oracle" in (l or "") for l in __import__("subprocess").check_output(["pgrep", "-af", "select_and_oracle"], text=True).splitlines()
        if True
    ):
        # restart oracle if needed
        subprocess.Popen(
            [PY, str(out / "select_and_oracle.py")],
            cwd=R,
            env={**os.environ, "KAGGLE_SANDBOX_DIR": SANDBOX},
            stdout=(out / "oracle.log").open("a"),
            stderr=subprocess.STDOUT,
        )
    run([PY, str(out / "overnight_ladder.py")], out / "phase1_master.log")


def phase2() -> None:
    run([PY, str(R / "experiments/exp_G004_tight_dual/run_phase2.py")], R / "experiments/exp_G004_tight_dual/phase2.log")


def phase3() -> None:
    run([PY, str(R / "experiments/exp_G005_rft_gen2/run_phase3.py")], R / "experiments/exp_G005_rft_gen2/phase3.log")


def morning_brief() -> None:
    run([PY, str(R / "experiments/write_morning_brief.py")], R / "experiments/morning_brief_write.log")


def main() -> None:
    protected_ok()
    append_journal(
        f"\n\n## {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} — Overnight master started\n"
        "- Phase0 anchors locked (G001/onpolicy/v2b val32+ext16).\n"
        "- Phase1 G003 crossrepo Pass@6 → train → eval queued.\n"
    )
    try:
        phase1()
    except Exception as e:
        log(f"PHASE1_ERROR {e}")
        append_journal(f"\nPhase1 error: {e}\n")
    protected_ok()
    try:
        phase2()
    except Exception as e:
        log(f"PHASE2_ERROR {e}")
        append_journal(f"\nPhase2 error: {e}\n")
    protected_ok()
    try:
        phase3()
    except Exception as e:
        log(f"PHASE3_ERROR {e}")
        append_journal(f"\nPhase3 error: {e}\n")
    protected_ok()
    try:
        morning_brief()
    except Exception as e:
        log(f"BRIEF_ERROR {e}")
    log("OVERNIGHT_MASTER_DONE")


if __name__ == "__main__":
    main()
