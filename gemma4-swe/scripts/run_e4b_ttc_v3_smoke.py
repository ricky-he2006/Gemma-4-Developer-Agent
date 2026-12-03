#!/usr/bin/env python3
"""Launch the e4b_ttc_v3 smoke runs (single-agent + native skills).

Modes:
  --sanity : single-task sanity on rich_3718 (candidate e4b_ttc_v3_sanity),
             run in the foreground, blocking until done. Used to confirm
             the v2 90-128s generation gaps are gone before the full
             smoke (directive: <15s per turn).
  default  : the 10-task smoke as 3 chunk workers (concurrency 3), same
             launcher pattern as run_e4b_ttc_v2_smoke.py (absolute
             per-chunk log files opened by this script, alive-and-writing
             verification before returning).

All runs share the single E4B vLLM server on port 8010 (env E4B_PORT,
container vllm-e4b-ttc-v3). `vllm-spark` on port 8000 is never touched.

Usage:
    .venv/bin/python gemma4-swe/scripts/run_e4b_ttc_v3_smoke.py --sanity
    .venv/bin/python gemma4-swe/scripts/run_e4b_ttc_v3_smoke.py [--dry-run] [--wait]
Exit 0 = workers launched (or sanity task finished cleanly).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAG = "e4b_ttc_v3_smoke"
SANITY_TAG = "e4b_ttc_v3_sanity"
SANITY_TASKS = ["rich_3718"]
CHUNKS: dict[str, list[str]] = {
    "c1": ["rich_3905", "rich_3180", "rich_3718", "rich_3930"],
    "c2": ["rich_2725", "fastapi_14301", "fastapi_14303"],
    "c3": ["fastapi_11194", "fastapi_12942", "fastapi_14099"],
}
E4B_PORT = int(os.environ.get("E4B_PORT", "8010"))
CONTAINER_NAME = os.environ.get("E4B_CONTAINER", "vllm-e4b-ttc-v3")
SUBMISSION_DIR = ROOT / "submissions" / "e4b_ttc_v3"
MODEL_PATH = ROOT / "models" / "gemma-4-E4B-it-qat-w4a16-ct"
BASE_MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
PYTHON = ROOT / ".venv" / "bin" / "python"
PANEL = ROOT / "gemma4-swe" / "scripts" / "run_provenanced_panel.py"
LOGDIR = ROOT / "results" / "improvement_program_v1" / "e4b_ttc_v3_smoke_launcher"


def build_cmd(candidate: str, task_ids: list[str]) -> list[str]:
    return [
        str(PYTHON), str(PANEL),
        "--candidate", candidate,
        "--task-ids", *task_ids,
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
    ap.add_argument("--sanity", action="store_true",
                    help=f"run the single-task sanity on {SANITY_TASKS} "
                         f"(candidate {SANITY_TAG}) and block until done")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the worker commands and exit")
    ap.add_argument("--wait", action="store_true",
                    help="block until all workers finish, then report exit codes")
    args = ap.parse_args()

    if not MODEL_PATH.is_dir():
        raise SystemExit(f"model path missing: {MODEL_PATH}")
    if not SUBMISSION_DIR.is_dir():
        raise SystemExit(f"submission dir missing: {SUBMISSION_DIR}")

    if args.sanity:
        cmd = build_cmd(SANITY_TAG, SANITY_TASKS)
        print(f"sanity: {' '.join(cmd)}", flush=True)
        env = {**os.environ, "E4B_PORT": str(E4B_PORT)}
        rc = subprocess.call(cmd, cwd=ROOT, env=env)
        log = (ROOT / "results" / "improvement_program_v1" / SANITY_TAG
               / "results" / "logs" / f"{SANITY_TASKS[0]}.log")
        print(f"sanity exit={rc}  log={log}", flush=True)
        sys.exit(rc)

    cmds = {c: build_cmd(f"{TAG}_{c}", CHUNKS[c]) for c in CHUNKS}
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
        print(f"[FAIL] workers not all writing after 120s: "
              f"{[c for c in CHUNKS if not started[c]]}", flush=True)
        sys.exit(1)
    print("[ok] all workers alive and writing", flush=True)
    for h in handles.values():
        try:
            h.close()
        except Exception:
            pass

    if not args.wait:
        return

    for c in CHUNKS:
        rc = procs[c].wait()
        print(f"[done] {c} exit={rc}", flush=True)
    sys.exit(0 if all(p.returncode == 0 for p in procs.values()) else 1)


if __name__ == "__main__":
    main()
