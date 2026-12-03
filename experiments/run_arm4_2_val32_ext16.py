#!/usr/bin/env python3
"""Score Kaggle-0.05 arm4_2 (no LoRA) on local /48: val32 + ext16, 24/24/3min/30s.

Does not mutate protected zips/adapters. Does not Kaggle-submit.
"""
from __future__ import annotations

import datetime
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "experiments"))
import run_frozen_g001_ladder as L

R = Path.cwd()
OUT = R / "experiments/exp_arm4_2_kaggle05_local48"
OUT.mkdir(exist_ok=True)
SRC = R / "submissions/e4b_ttc_arm4_2"
DEST_NAME = "exp_arm4_2_kaggle05_local48"
BUDGETS = {"max_time_minutes": 3.0, "max_tool_calls": 24, "max_turns": 24, "timeout_seconds": 30}
CONTAINER = "vllm-e4b-arm4-2"
os.environ["KAGGLE_SANDBOX_DIR"] = L.SANDBOX


def build() -> Path:
    import yaml
    from adk_submission import validate_directory

    dest = R / "submissions" / DEST_NAME
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(SRC, dest)
    # Budgets only — keep original 0.1 / 0.4 sampling (package identity).
    ec = yaml.safe_load((dest / "eval_config.yaml").read_text())
    ec["evaluation"] = dict(BUDGETS)
    (dest / "eval_config.yaml").write_text(yaml.safe_dump(ec, sort_keys=False))
    validate_directory(dest)
    print("ADK_VALIDATION=OK", DEST_NAME, flush=True)
    (OUT / "design.json").write_text(
        json.dumps(
            {
                "source_submission": str(SRC),
                "adapter": None,
                "kaggle_public": 0.05,
                "kaggle_note": "baseline-first 2-stage, no LoRA; also local dev91 12/91=13.2%",
                "protocol": "val32+ext16, 24/24/3min/30s (sampling unchanged 0.1/0.4)",
                "budgets": BUDGETS,
            },
            indent=2,
        )
    )
    return dest


def start_vllm_base(container: str, port: int = 8010) -> str:
    subprocess.run(["docker", "rm", "-f", container], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [
        "docker", "run", "-d", "--name", container, "--gpus", "all", "--ipc", "host",
        "-p", f"{port}:8000",
        "-v", str(R / "models/gemma-4-E4B-it-qat-w4a16-ct") + ":/model:ro",
        L.IMAGE, "/model",
        "--served-model-name", "gemma-4-e4b-it-qat-w4a16-ct",
        "--host", "0.0.0.0", "--port", "8000",
        "--gpu-memory-utilization", "0.40", "--max-model-len", "32768", "--dtype", "bfloat16",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--logprobs-mode", "raw_logits", "--max-logprobs", "256",
    ]
    subprocess.run(cmd, check=True)
    L._wait_ready(container)
    return container


def probe_base(port: int = 8010) -> dict:
    url = f"http://127.0.0.1:{port}/v1/completions"
    payload = {
        "model": "gemma-4-e4b-it-qat-w4a16-ct",
        "prompt": "def add(a, b):\n    return",
        "temperature": 0,
        "seed": 314159,
        "max_tokens": 1,
        "logprobs": 8,
        "return_tokens_as_token_ids": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    last = None
    for _ in range(12):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
            tok = next(iter(d["choices"][0]["logprobs"]["top_logprobs"][0]))
            report = {"base_ok": True, "sample_token": tok, "activation_passed": True, "note": "no adapter"}
            print("BASE_OK", json.dumps(report), flush=True)
            return report
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(5)
    raise RuntimeError(f"base probe failed: {last}")


def run_val32_no_adapter(label: str, submission: str, container: str, out: Path) -> dict:
    refs = sorted(glob.glob("results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json"))
    panels = [json.load(open(f))["task_ids"] for f in refs]
    assert len(panels) == 3
    env = {**os.environ, "KAGGLE_SANDBOX_DIR": L.SANDBOX}
    ps = []
    for i, ids in enumerate(panels):
        log = (out / f"val32_c{i}.log").open("w")
        cmd = [
            L.PY, "-c",
            "import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); "
            "d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",
            "--candidate", f"{label}_val32_c{i}",
            "--base-model", "gemma-4-e4b-it-qat-w4a16-ct",
            "--model-path", "models/gemma-4-E4B-it-qat-w4a16-ct",
            "--submission-dir", submission,
            "--server-port", "8010",
            "--container-name", container,
            "--selection-basis", f"{label}_kaggle05_local48",
            "--execute", "--task-ids", *ids,
        ]
        ps.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
    codes = [p.wait() for p in ps]
    dirs = sorted(glob.glob(f"results/improvement_program_v1/candidate_{label}_val32_c*"))
    r = subprocess.run([L.PY, "experiments/eval_helper.py", label, *dirs], capture_output=True, text=True)
    (out / "score_val32.txt").write_text(r.stdout + r.stderr)
    print(r.stdout, flush=True)
    m = re.search(r"resolved=(\d+)/32", r.stdout)
    solved = int(m.group(1)) if m else 0
    ids = []
    m2 = re.search(r"RESOLVED:\s*(\[.*\])", r.stdout)
    if m2:
        try:
            ids = json.loads(m2.group(1).replace("'", '"'))
        except Exception:
            pass
    return {"resolved": solved, "n": 32, "ids": ids, "text": r.stdout, "codes": codes}


def run_ext16_no_adapter(label: str, submission: Path, container: str, out: Path) -> dict:
    rows = [json.loads(l) for l in (L.GATE / "repo_disjoint_tasks.jsonl").read_text().splitlines()]
    ckpt = L.sha(R / "models/gemma-4-E4B-it-qat-w4a16-ct/model.safetensors")
    env_base = {**os.environ, "KAGGLE_SANDBOX_DIR": L.SANDBOX}
    procs = []
    for c in range(3):
        tasks = rows[c::3]
        gdir = out / f"gate_c{c}"
        if gdir.exists():
            shutil.rmtree(gdir)
        manifest = out / f"manifest_gate_c{c}.json"
        d = {
            "experiment_id": f"{label}_gate_c{c}",
            "pre_run": True,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "base_model": "gemma-4-e4b-it-qat-w4a16-ct",
            "checkpoint_sha256": ckpt,
            "prompt_sha256": {str(p.relative_to(submission)): L.sha(p) for p in (submission / "prompts").glob("*")},
            "agent_config_sha256": L.sha(submission / "agent.yaml"),
            "evaluation_config_sha256": L.sha(submission / "eval_config.yaml"),
            "task_ids": [r["instance_id"] for r in tasks],
            "task_snapshots": {
                r["instance_id"]: {"sha256": L.sha(R / "results/swesmith_distill/snapshots" / f'{r["instance_id"]}.tgz')}
                for r in tasks
            },
            "runner_sha256": L.sha(L.GATE / "run_external.py"),
            "corpus": "SWE-smith ext16",
        }
        manifest.write_text(json.dumps(d, indent=2))
        env = {
            **env_base,
            "SUBMISSION_DIR": str(submission),
            "RESULTS_DIR": str(gdir),
            "GEMMA_MODEL_NAME": d["base_model"],
            "VLLM_PORT": "8010",
            "EXPERIMENT_MANIFEST_PATH": str(manifest),
        }
        log = (out / f"run_gate_c{c}.log").open("w")
        procs.append(
            subprocess.Popen([L.PY, str(L.GATE / "run_external.py"), *d["task_ids"]], env=env, stdout=log, stderr=subprocess.STDOUT)
        )
    _ = [p.wait() for p in procs]
    solved = n = 0
    ids = []
    for c in range(3):
        tr = out / f"gate_c{c}/task_results.jsonl"
        if tr.is_file():
            for line in tr.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                n += 1
                if row.get("resolved"):
                    solved += 1
                    ids.append(row.get("instance_id") or row.get("task_id"))
    (out / "score_gate16.txt").write_text(f"{solved}/{n}\nsolved={ids}\n")
    print(f"ext16 {solved}/{n} solved={ids}", flush=True)
    return {"resolved": solved, "n": n or 16, "ids": ids}


def update_scorecard(v: dict, e: dict) -> None:
    # Full-schema card + MORNING_BRIEF via shared CPU lib (also refreshes complementarity).
    sys.path.insert(0, str(R / "experiments/scorecards"))
    import auto_update_on_completion as AU  # noqa: WPS001

    st = AU.load_state()
    # Force refresh even if a prior partial write raced
    st.setdefault("done", {}).pop("arm4_2", None)
    AU.maybe_update("arm4_2", OUT / "summary.json", st)
    _ = (v, e)  # resolved counts come from trajectory corpus, not these stubs


def main() -> None:
    L.assert_protected()
    sub = build()
    subprocess.run(
        ["docker", "rm", "-f", "vllm-e4b-clean59", "vllm-e4b-budget28", "vllm-e4b-g005-asym", CONTAINER],
        check=False,
    )
    c = start_vllm_base(CONTAINER)
    time.sleep(5)
    act = probe_base()
    (OUT / "activation.json").write_text(json.dumps(act, indent=2))
    v = run_val32_no_adapter(DEST_NAME, f"submissions/{DEST_NAME}", c, OUT)
    e = run_ext16_no_adapter(DEST_NAME, sub, c, OUT)
    subprocess.run(["docker", "stop", c], check=False)
    m = L.parse_metrics(v["text"])
    summary = {
        "candidate": DEST_NAME,
        "kaggle_public": 0.05,
        "val32": f"{v['resolved']}/32",
        "ext16": f"{e['resolved']}/16",
        "combined": f"{v['resolved'] + e['resolved']}/48",
        "right_file": m["rf"],
        "nonempty": m["ne"],
        "avg_tools": m["tools"],
        "solved_val32": v["ids"],
        "solved_ext16": e["ids"],
        "activation": act,
        "ADK_VALIDATION": "OK",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("ARM4_2_LOCAL48", json.dumps(summary, indent=2), flush=True)
    update_scorecard(v, e)
    entry = f"""

## {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} — arm4_2 Kaggle-0.05 local /48

- No LoRA SequentialAgent; budgets 24/24/3min/30s; sampling 0.1/0.4 unchanged
- **val32 {v['resolved']}/32** | **ext16 {e['resolved']}/16** | **combined {v['resolved'] + e['resolved']}/48**
- Kaggle public **0.05** | scorecard `experiments/scorecards/e4b_ttc_arm4_2.md`
- Solved val32: {v['ids']}
- Solved ext16: {e['ids']}
"""
    jp = R / "SANDBOX_JOURNAL.md"
    jp.write_text(jp.read_text() + entry)
    # refresh index row helpers already done; also touch README calibration note lightly via scorecard update
    L.assert_protected()


if __name__ == "__main__":
    main()
