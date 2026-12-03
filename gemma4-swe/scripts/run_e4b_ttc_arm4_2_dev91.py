#!/usr/bin/env python3
"""Launch the locked e4b_ttc_arm4_2 on the full 91-task dev panel (concurrency 3)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemma4-swe" / "scripts"))
import run_provenanced_panel as rpp  # noqa: E402

TAG = "e4b_ttc_arm4_2_dev91"
E4B_PORT = int(os.environ.get("E4B_PORT", "8010"))
CONTAINER_NAME = os.environ.get("E4B_CONTAINER", "vllm-e4b-ttc-v3")
SUBMISSION_DIR = ROOT / "submissions" / "e4b_ttc_arm4_2"
MODEL_PATH = ROOT / "models" / "gemma-4-E4B-it-qat-w4a16-ct"
BASE_MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
PYTHON = ROOT / ".venv" / "bin" / "python"
PANEL = ROOT / "gemma4-swe" / "scripts" / "run_provenanced_panel.py"
LOGDIR = ROOT / "results" / "improvement_program_v1" / "e4b_ttc_arm4_2_dev91_launcher"


def make_chunks() -> dict[str, list[str]]:
    tasks = sorted(rpp.DEV)
    assert len(tasks) == 91, f"Expected 91 DEV tasks, got {len(tasks)}"
    return {
        "c1": tasks[0::3],
        "c2": tasks[1::3],
        "c3": tasks[2::3],
    }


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
        "--selection-basis", "dev91_locked_panel",
        "--execute",
    ]


def tail(log: Path, n: int = 15) -> str:
    if not log.is_file():
        return "(no log file)"
    lines = log.read_text(errors="replace").splitlines()
    return "\n".join(lines[-n:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()

    if not MODEL_PATH.is_dir():
        raise SystemExit(f"model path missing: {MODEL_PATH}")
    if not SUBMISSION_DIR.is_dir():
        raise SystemExit(f"submission dir missing: {SUBMISSION_DIR}")

    chunks = make_chunks()
    cmds = {c: build_cmd(f"{TAG}_{c}", chunks[c]) for c in chunks}
    print(f"server port: {E4B_PORT}  container: {CONTAINER_NAME}  total_tasks={sum(len(v) for v in chunks.values())}", flush=True)
    for c in chunks:
        print(f"  {c}: {len(chunks[c])} tasks", flush=True)
    if args.dry_run:
        return

    LOGDIR.mkdir(parents=True, exist_ok=True)
    handles: dict[str, object] = {}
    procs: dict[str, subprocess.Popen] = {}
    for c in chunks:
        log = LOGDIR / f"worker_{c}.log"
        handle = open(log, "wb")
        handles[c] = handle
        env = {**os.environ, "E4B_PORT": str(E4B_PORT)}
        procs[c] = subprocess.Popen(
            cmds[c], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
            env=env, start_new_session=True,
        )
        print(f"[launched] {c} pid={procs[c].pid} log={log}", flush=True)

    deadline = time.monotonic() + 120
    started = {c: False for c in chunks}
    while time.monotonic() < deadline:
        for c in chunks:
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
              f"{[c for c in chunks if not started[c]]}", flush=True)
        sys.exit(1)
    print("[ok] all workers alive and writing", flush=True)
    for h in handles.values():
        try:
            h.close()
        except Exception:
            pass

    if not args.wait:
        return

    for c in chunks:
        rc = procs[c].wait()
        print(f"[done] {c} exit={rc}", flush=True)
    sys.exit(0 if all(p.returncode == 0 for p in procs.values()) else 1)


if __name__ == "__main__":
    main()
