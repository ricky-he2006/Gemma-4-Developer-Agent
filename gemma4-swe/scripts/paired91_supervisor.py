#!/usr/bin/env python3
"""Paired 91-task DEV benchmark supervisor: 31B base vs 31B + swe_lora.

Design (2026-11-22, per user directive):
  - Arm A: gemma-4-31b-it-qat-w4a16-ct BASE, submissions/paired91_base_v1
  - Arm B: same model + candidate_C_committed_ea90_pointer adapter,
           submissions/paired91_lora_v1
  - both arms: 8-tool scaffold (get_code_subgraph removed), identical prompt /
    sampling / eval_config, 4.5 min cap, concurrency 4 (four chunk workers)
  - ALL 91 frozen-scan DEVELOPMENT tasks; the 38 val tasks are never touched.

GPU constraint: the DGX Spark's 128 GB unified memory cannot hold the Qwen
27B "spark" server (~95 GB, container vllm-spark) and the 31B QAT benchmark
server (~90 GB) at once. This supervisor stops vllm-spark, runs the
benchmark, and ALWAYS restores vllm-spark (try/finally + signal handlers).

Run detached so the launching turn finishes before the spark server stops:
    setsid nohup .venv/bin/python gemma4-swe/scripts/paired91_supervisor.py \
        > results/improvement_program_v1/paired91_supervisor.log 2>&1 &

Early abort by a human:
    pkill -f paired91_supervisor.py && docker stop vllm-paired91 && docker start vllm-spark
(the supervisor's finally block would do the last two steps itself if it
survives the pkill, but do them explicitly to be safe).
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / ".venv/bin/python"
RUNNER = ROOT / "gemma4-swe/scripts/run_provenanced_panel.py"
REPORT = ROOT / "gemma4-swe/scripts/paired91_report.py"
OUT = ROOT / "results/improvement_program_v1"
LOGS = OUT / "paired91_logs"

MODEL = "gemma-4-31b-it-qat-w4a16-ct"
MODEL_PATH = ROOT / "models/gemma-4-31B-it-qat-w4a16-ct"
ADAPTER = ROOT / "results/improvement_program_v1/checkpoints/candidate_C_committed_ea90_pointer"
SUBS = {"base": ROOT / "submissions/paired91_base_v1",
        "lora": ROOT / "submissions/paired91_lora_v1"}
VLLM_IMAGE = "vllm/vllm-openai:nightly"
CONTAINER = "vllm-paired91"
PORT = 8010
SPARK = "vllm-spark"
DEV = sorted(json.loads((ROOT / "local_verify/split.json").read_text())["dev"])
CHUNKS = [DEV[i * 23:(i + 1) * 23] for i in range(4)]  # 23/23/23/22

LIVENESS_SECONDS = 12 * 60      # each chunk must show >=1 completed task
ARM_DEADLINE_SECONDS = 3.5 * 3600
SERVER_READY_SECONDS = 30 * 60
SPARK_STOP_DELAY = 180          # let the launching turn finish safely

_state = {"abort": False}


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, flush=True)


def docker(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def _handler(signum, frame):
    log(f"signal {signum} received; aborting after cleanup")
    _state["abort"] = True
    raise SystemExit(130)


def http_json(url: str, timeout: float = 3.0):
    with urllib.request.urlopen(url, timeout=timeout) as f:
        return json.load(f)


def declared_tools(agent_yaml: Path) -> list[str]:
    """Tool names declared under the top-level `tools:` block (comments ignored)."""
    out, in_tools = [], False
    for line in agent_yaml.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if re.match(r"^tools:\s*(#.*)?$", line):
            in_tools = True
            continue
        if in_tools:
            if s.startswith("- "):
                out.append(s[2:].split()[0])
            elif s and not s.startswith("#"):
                break
    return out


def preflight() -> None:
    checks = [
        ((MODEL_PATH / "model.safetensors").is_file(), "31B weights (model.safetensors)"),
        ((ADAPTER / "adapter_model.safetensors").is_file(), "adapter weights"),
        ((ADAPTER / "adapter_config.json").is_file(), "adapter config"),
        (PY.is_file(), ".venv python"),
        (RUNNER.is_file(), "panel runner"),
        (REPORT.is_file(), "report script"),
    ]
    for arm, sub in SUBS.items():
        for f in ("agent.yaml", "prompts/system.md", "configs/sampling.yaml", "eval_config.yaml"):
            checks.append(((sub / f).is_file(), f"{arm} scaffold {f}"))
        checks.append((("get_code_subgraph" not in declared_tools(sub / "agent.yaml")),
                       f"{arm} scaffold declares no get_code_subgraph "
                       f"({len(declared_tools(sub / 'agent.yaml'))} tools)"))
    if len(DEV) != 91:
        checks.append((False, f"dev split size {len(DEV)} != 91"))
    for ok, what in checks:
        log(f"preflight: {'OK ' if ok else 'FAIL'} {what}")
        if not ok:
            raise SystemExit(f"preflight failed: {what}")
    r = docker("image", "inspect", VLLM_IMAGE)
    if r.returncode:
        raise SystemExit("preflight failed: vllm image missing")
    r = docker("image", "inspect", "gemma4-sandbox:local")
    if r.returncode:
        raise SystemExit("preflight failed: gemma4-sandbox:local image missing")
    log("preflight: all checks passed")


def stop_spark() -> None:
    st = docker("inspect", SPARK, "--format", "{{.State.Status}").stdout.strip()
    if st != "running":
        log(f"spark server already stopped ({st})")
        return
    log("stopping vllm-spark (Qwen spark server; frees ~95 GB)")
    r = docker("stop", "--time", "30", SPARK)
    if r.returncode:
        raise SystemExit("failed to stop vllm-spark: " + r.stderr)
    log("vllm-spark stopped")


def start_31b() -> None:
    docker("rm", "-f", CONTAINER)
    cmd = ["docker", "run", "-d", "--name", CONTAINER, "--gpus", "all",
           "--ipc", "host", "--security-opt", "label=disable", "--shm-size", "8g",
           "-p", f"{PORT}:8000",
           "-v", f"{MODEL_PATH}:/model:ro",
           "-v", f"{ADAPTER}:/adapters/swe_lora:ro",
           VLLM_IMAGE,
           "/model", "--served-model-name", MODEL,
           "--host", "0.0.0.0", "--port", "8000",
           "--gpu-memory-utilization", "0.70",
           "--max-model-len", "32768",
           "--dtype", "bfloat16",
           "--tensor-parallel-size", "1",
           "--enable-auto-tool-choice",
           "--enable-lora", "--lora-modules", "swe_lora=/adapters/swe_lora",
           "--max-lora-rank", "128",
           "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
           "--max-num-seqs", "8"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("vLLM container failed to start: " + r.stderr)
    log("31B container starting; waiting for API (up to 30 min)")
    deadline = time.time() + SERVER_READY_SECONDS
    while time.time() < deadline:
        try:
            ids = [x["id"] for x in http_json(f"http://127.0.0.1:{PORT}/v1/models").get("data", [])]
            if MODEL in ids and "swe_lora" in ids:
                log(f"31B server ready: {ids}")
                return
        except Exception:
            pass
        if docker("inspect", CONTAINER, "--format", "{{.State.Status}").stdout.strip() != "running":
            raise SystemExit("31B container died during startup: " +
                             docker("logs", "--tail", "30", CONTAINER).stderr[-2000:])
        time.sleep(15)
    raise SystemExit("31B server did not become ready in time")


def chunk_dirs(arm: str, tag: str) -> list[Path]:
    return sorted(p for p in OUT.glob(f"candidate_paired91_{arm}_{tag}_*") if p.is_dir())


def completed_ids(arm: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for d in OUT.glob(f"candidate_paired91_{arm}_*"):
        s = d / "results" / "summary.jsonl"
        if not s.is_file():
            continue
        for line in s.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.setdefault(row.get("instance_id"), row)
    return rows


def run_chunk(arm: str, label: str, tasks: list[str], basis: str) -> subprocess.Popen:
    sub = SUBS[arm]
    cmd = [str(PY), str(RUNNER),
           "--candidate", label,
           "--base-model", MODEL,
           "--model-path", str(MODEL_PATH),
           "--submission-dir", str(sub),
           "--container-name", CONTAINER,
           "--server-port", str(PORT),
           "--selection-basis", basis,
           "--execute",
           "--task-ids", *tasks]
    if arm == "lora":
        cmd += ["--adapter", str(ADAPTER)]
    logfile = open(LOGS / f"{label}.out", "w")
    return subprocess.Popen(cmd, cwd=ROOT, stdout=logfile, stderr=subprocess.STDOUT)


def liveness_ok(arm: str, tag: str, proc: subprocess.Popen, done: bool) -> bool:
    d = chunk_dirs(arm, tag)
    if d:
        s = d[0] / "results" / "summary.jsonl"
        if s.is_file() and any(l.strip() for l in s.read_text().splitlines()):
            return True
    return done


def run_arm(arm: str) -> None:
    log(f"=== ARM {arm.upper()} starting (4 chunks, concurrency 4)")
    LOGS.mkdir(parents=True, exist_ok=True)
    procs: dict[int, subprocess.Popen] = {}
    for i, ch in enumerate(CHUNKS, 1):
        label = f"paired91_{arm}_c{i}"
        basis = (f"paired91 arm {arm} chunk {i}/4: contiguous slice "
                 f"[{i-1}*23:{i*23}] of sorted DEVELOPMENT task list")
        procs[i] = run_chunk(arm, label, ch, basis)
        log(f"arm {arm}: chunk {i} launched (pid {procs[i].pid}, {len(ch)} tasks)")
    start = time.time()
    # liveness gate
    time.sleep(LIVENESS_SECONDS)
    for i, p in procs.items():
        done = p.poll() is not None
        ok = liveness_ok(arm, f"c{i}", p, done)
        log(f"liveness arm {arm} chunk {i}: running={not done} progress={ok}")
        if not ok:
            raise SystemExit(f"arm {arm} chunk {i} made no progress in "
                             f"{LIVENESS_SECONDS//60} min; aborting (see paired91_logs)")
    # wait for completion with a hard deadline
    while any(p.poll() is None for p in procs.values()):
        if time.time() - start > ARM_DEADLINE_SECONDS:
            log(f"arm {arm}: deadline exceeded; proceeding with what we have")
            for p in procs.values():
                if p.poll() is None:
                    p.kill()
            break
        time.sleep(60)
    for i, p in procs.items():
        log(f"arm {arm}: chunk {i} exit={p.poll()}")
    # retry rounds for missing tasks (sequential, one process)
    for round_ in (1, 2):
        missing = [t for t in DEV if t not in completed_ids(arm)]
        if not missing:
            break
        log(f"arm {arm}: {len(missing)} tasks missing; retry round {round_}")
        label = f"paired91_{arm}_retry{round_}"
        p = run_chunk(arm, label, missing,
                      f"paired91 arm {arm} retry {round_}: tasks missing after chunks")
        p.wait()
        log(f"arm {arm}: retry {round_} exit={p.returncode}")
    got = len(completed_ids(arm))
    log(f"=== ARM {arm.upper()} complete: {got}/91 tasks have result rows")


def run_report() -> None:
    r = subprocess.run([str(PY), str(REPORT)], cwd=ROOT, capture_output=True, text=True)
    log("report script exit=%d\n%s\n%s" % (r.returncode, r.stdout[-3000:], r.stderr[-1500:]))


def restore_spark() -> None:
    st = docker("inspect", SPARK, "--format", "{{.State.Status}").stdout.strip()
    if st == "running":
        log("spark already running")
        return
    docker("start", SPARK)
    log("waiting for spark API (up to 30 min)")
    deadline = time.time() + SERVER_READY_SECONDS
    while time.time() < deadline:
        try:
            data = http_json("http://127.0.0.1:8000/v1/models")
            if any(x.get("id") == "spark" for x in data.get("data", [])):
                log("spark server restored and serving")
                return
        except Exception:
            pass
        time.sleep(15)
    log("FATAL: spark server not verified after restore; run: docker start vllm-spark")


def main() -> None:
    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)
    log("paired91 supervisor starting (pid %d)" % os.getpid())
    preflight()
    log("plan: stop spark at T+%ds; 31B server on port %d; arms base->lora; "
        "concurrency 4; report at the end; spark restored in finally" % (SPARK_STOP_DELAY, PORT))
    time.sleep(SPARK_STOP_DELAY)
    try:
        stop_spark()
        start_31b()
        run_arm("base")
        run_arm("lora")
        run_report()
    finally:
        docker("rm", "-f", CONTAINER)
        restore_spark()
    log("DONE")


if __name__ == "__main__":
    main()
