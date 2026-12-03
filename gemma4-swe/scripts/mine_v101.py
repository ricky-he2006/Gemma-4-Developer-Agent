#!/usr/bin/env python3
"""Mine more real base rollouts. This process never starts training.

Round 1 is the 91-task development sweep already running in
results/v101_base_dev. When it exits, unfinished ids in that directory are
resumed there. Each later round is a fresh results directory containing only
development tasks that are still unresolved. Validation and the four Rich
tasks are never queued.

A new directory is a new sandbox session, so the re-roll is independent of
the earlier attempt. Submission 2's sampling file is not modified.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import traces_to_v10 as t10  # noqa: E402
import build_v101  # noqa: E402

PIPE = os.path.dirname(HERE)
PROJ = os.path.dirname(PIPE)
PY = os.path.join(PROJ, ".venv", "bin", "python")
RUNNER = os.path.join(PROJ, "local_verify", "run_agent.py")
SUBMISSION = os.path.join(PROJ, "submissions", "submission_2")
ROUND1 = os.path.join(PROJ, "results", "v101_base_dev")
MINE = os.path.join(PROJ, "results", "v101_mine")
OUT = os.path.join(PIPE, "data", "v101")
LOG = os.path.join(PIPE, "logs", "mine_v101.log")


def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def summary_ids(path, resolved_only=False):
    found = set()
    if not os.path.isfile(path):
        return found
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if resolved_only and not row.get("resolved"):
                continue
            found.add(row["instance_id"])
    return found


def dev_pool():
    dev, val = t10.load_split()
    pool = dev - val - t10.HOLDOUT
    leaked = pool & val or pool & t10.HOLDOUT
    if leaked:
        raise SystemExit(f"eval tasks leaked into the mine pool: {sorted(leaked)}")
    return pool


def resolved_anywhere(dirs):
    found = set()
    for src in dirs:
        found |= summary_ids(os.path.join(src, "summary.jsonl"), resolved_only=True)
    return found & dev_pool()


def wait_pid(pid):
    if pid <= 0:
        return
    log(f"waiting for round-1 pid {pid}")
    while True:
        try:
            os.kill(pid, 0)
        except OSError:
            log(f"round-1 pid {pid} has exited")
            return
        time.sleep(30)


def run_round(ids, results_dir):
    if not ids:
        log(f"no tasks for {results_dir}")
        return
    os.makedirs(results_dir, exist_ok=True)
    env = os.environ.copy()
    env["SUBMISSION_DIR"] = SUBMISSION
    env["RESULTS_DIR"] = results_dir
    log(f"launch {len(ids)} tasks -> {results_dir}")
    proc = subprocess.run(
        [PY, "-u", RUNNER, *sorted(ids)],
        cwd=PROJ,
        env=env,
        check=False,
    )
    log(f"round exit {proc.returncode} dir={results_dir}")
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--round1-pid", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=4)
    args = ap.parse_args()
    pool = dev_pool()
    log(f"mine pool {len(pool)} dev tasks; val and rich4 excluded")
    wait_pid(args.round1_pid)

    missing = sorted(pool - summary_ids(os.path.join(ROUND1, "summary.jsonl")))
    if missing:
        log(f"round 1 incomplete, resuming {len(missing)}")
        run_round(missing, ROUND1)

    for n in range(2, args.max_rounds + 1):
        dirs = [ROUND1] + [os.path.join(MINE, f"r{k}") for k in range(2, n)]
        done = resolved_anywhere(dirs)
        pending = sorted(pool - done)
        log(f"after {n - 1} round(s): resolved={len(done)} still_unresolved={len(pending)}")
        manifest = build_v101.write_set([d for d in dirs if os.path.isdir(d)], OUT)
        if manifest["train_ready"]:
            log("TRAIN_READY floors met; mining stops and training is not launched")
            return
        if not pending:
            log("no unresolved dev tasks left; training stays blocked until the floors are met")
            return
        run_round(pending, os.path.join(MINE, f"r{n}"))

    dirs = [ROUND1] + [
        os.path.join(MINE, f"r{k}")
        for k in range(2, args.max_rounds + 1)
        if os.path.isdir(os.path.join(MINE, f"r{k}"))
    ]
    manifest = build_v101.write_set(dirs, OUT)
    if manifest["train_ready"]:
        log("TRAIN_READY floors met after the last round; training is not launched")
    else:
        log("MINING_DONE " + manifest["train_blocked_reason"])


if __name__ == "__main__":
    main()
