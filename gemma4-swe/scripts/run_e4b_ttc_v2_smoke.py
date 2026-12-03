#!/usr/bin/env python3
"""Launch the e4b_ttc_v2 10-task smoke as 3 chunk workers (concurrency 3).

Root-cause fixes over the v1 launcher:
  - Worker stdout/stderr are redirected to ABSOLUTE per-chunk log files
    that this script opens itself before Popen — no `LOGS=` shell variable
    scoping (the v1 bug that lost the c2/c3 logs and never launched c2/c3).
  - After spawning, the launcher verifies ALL 3 workers are alive and
    writing before it returns, printing each PID + log path.

All workers share the single E4B vLLM server on --server-port (default 8010,
env E4B_PORT). `vllm-spark` on port 8000 is never touched.

Usage:
    .venv/bin/python gemma4-swe/scripts/run_e4b_ttc_v2_smoke.py [--dry-run]
    .venv/bin/python gemma4-swe/scripts/run_e4b_ttc_v2_smoke.py --wait
Exit 0 = all workers launched (or --dry-run).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAG = "e4b_ttc_v2_smoke"
CHUNKS: dict[str, list[str]] = {
    "c1": ["rich_3905", "rich_3180", "rich_3718", "rich_3930"],
    "c2": ["rich_2725", "fastapi_14301", "fastapi_14303"],
    "c3": ["fastapi_11194", "fastapi_12942", "fastapi_14099"],
}
E4B_PORT = int(os.environ.get("E4B_PORT", "8010"))
CONTAINER_NAME = os.environ.get("E4B_CONTAINER", "vllm-e4b-ttc-v2")
SUBMISSION_DIR = ROOT / "submissions" / "e4b_ttc_v2"
MODEL_PATH = ROOT / "models" / "gemma-4-E4B-it-qat-w4a16-ct"
BASE_MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
PYTHON = ROOT / ".venv" / "bin" / "python"
PANEL = ROOT / "gemma4-swe" / "scripts" / "run_provenanced_panel.py"
LOGDIR = ROOT / "results" / "improvement_program_v1" / "e4b_ttc_v2_smoke_launcher"


def build_cmd(chunk: str) -> list[str]:
    return [
        str(PYTHON), str(PANEL),
        "--candidate", f"{TAG}_{chunk}",
        "--task-ids", *CHUNKS[chunk],
        "--submission-dir", str(SUBMISSION_DIR),
        "--base-model", BASE_MODEL,
        "--model-path", str(MODEL_PATH),
        "--server-port", str(E4B_PORT),
        "--container-name", CONTAINER_NAME,
        "--selection-basis", "task_ids_explicitly_provided",
        "--execute",
    ]


def tail(log: Path, n: int = 15) -> str:
    if not log.is_file():
        return "(no log file)"
    lines = log.read_text(errors="replace").splitlines()
    return "\n".join(lines[-n:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the 3 worker commands and exit")
    ap.add_argument("--wait", action="store_true",
                    help="block until all workers finish, then report exit codes")
    args = ap.parse_args()

    if not MODEL_PATH.is_dir():
        raise SystemExit(f"model path missing: {MODEL_PATH}")
    if not SUBMISSION_DIR.is_dir():
        raise SystemExit(f"submission dir missing: {SUBMISSION_DIR}")

    cmds = {c: build_cmd(c) for c in CHUNKS}
    print(f"server port: {E4B_PORT}  container: {CONTAINER_NAME}", flush=True)
    for c in CHUNKS:
        print(f"\n{c} ({len(CHUNKS[c])} tasks): {' '.join(cmds[c])}", flush=True)
    if args.dry_run:
        return

    LOGDIR.mkdir(parents=True, exist_ok=True)
    handles: dict[str, object] = {}
    procs: dict[str, subprocess.Popen] = {}
    for c in CHUNKS:
        log = LOGDIR / f"worker_{c}.log"
        handle = open(log, "wb")  # absolute path, owned by this script
        handles[c] = handle
        env = {**os.environ, "E4B_PORT": str(E4B_PORT)}
        procs[c] = subprocess.Popen(
            cmds[c], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
            env=env, start_new_session=True,
        )
        print(f"[launched] {c} pid={procs[c].pid} log={log}", flush=True)

    # Verify every worker is alive and actually writing before returning.
    deadline = time.monotonic() + 120
    started = {c: False for c in CHUNKS}
    while time.monotonic() < deadline:
        for c in CHUNKS:
            p = procs[c]
            if p.poll() is not None:
                print(f"[FAIL] {c} died early (exit {p.returncode})\n"
                      f"{tail(LOGDIR / f'worker_{c}.log')}", flush=True)
                for h in handles.values():
                    try:
                        h.close()
                    except Exception:
                        pass
                sys.exit(1)
            if not started[c] and (LOGDIR / f"worker_{c}.log").stat().st_size > 0:
                started[c] = True
        if all(started.values()):
            break
        time.sleep(2)

    if not all(started.values()):
        print(f"[WARN] not all workers wrote within 120s: {started}", flush=True)
    else:
        print("[ok] all 3 workers alive and writing", flush=True)

    if args.wait:
        codes = {}
        for c in CHUNKS:
            codes[c] = procs[c].wait()
        for h in handles.values():
            try:
                h.close()
            except Exception:
                pass
        print("\n=== worker exit codes ===", flush=True)
        for c in CHUNKS:
            print(f"  {c}: exit {codes[c]}", flush=True)
        if any(v != 0 for v in codes.values()):
            for c in CHUNKS:
                if codes[c] != 0:
                    print(f"\n--- tail {c} ---\n{tail(LOGDIR / f'worker_{c}.log')}",
                          flush=True)
            sys.exit(1)
        print("\nall workers finished cleanly", flush=True)


if __name__ == "__main__":
    main()
