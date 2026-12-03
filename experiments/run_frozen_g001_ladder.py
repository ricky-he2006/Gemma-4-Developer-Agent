#!/usr/bin/env python3
"""Zero-weight-drift ladder: syntax_guard → budget_28 → asymmetric dual. No train / no Kaggle."""
from __future__ import annotations

import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import yaml
from adk_submission import validate_directory

R = Path.cwd()
PY = str(R / ".venv/bin/python")
SANDBOX = str(R / "gemma-4-developer-agent/sandbox")
GATE = R / "experiments/exp_G002_rft_v2_gate"
G001_SRC = R / "submissions/exp_G001_sft82"
G001_ADAPTER = R / "adapters/exp_G001_e4b_sft82"
ONPOLICY = R / "adapters/e4b_onpolicy_v2"
IMAGE = "d13ae7abc9fc"
PROTECTED = {
    "submission.zip",
    "submission_e4b_best.zip",
    "submission_e4b_challenger.zip",
    "submissions/e4b_ttc_arm4_3_onpolicy_v2",
    "adapters/e4b_onpolicy_v2",
    "adapters/exp_G001_e4b_sft82",
}
os.environ["KAGGLE_SANDBOX_DIR"] = SANDBOX


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def assert_protected() -> None:
    fp = json.loads((R / "experiments/exp_G002_rft_v2/protected_fingerprints.json").read_text())
    assert all(sha(Path(p)) == h for p, h in fp.items())
    # Also ensure challenger zip hash unchanged unless we promote later.
    print("PROTECTED_OK", flush=True)


def clone_g001(dest_name: str, budgets: dict, adapter_name: str = "exp_G001_e4b_sft82") -> Path:
    dest = R / "submissions" / dest_name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(G001_SRC, dest, ignore=shutil.ignore_patterns("adapters"))
    bundle = dest / "adapters" / adapter_name
    bundle.mkdir(parents=True)
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(G001_ADAPTER / f, bundle / f)
    cfg = json.loads((bundle / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = "gemma-4-e4b-it-qat-w4a16-ct"
    (bundle / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for p in (dest / "sub_agents").glob("*.yaml"):
        text = p.read_text()
        text = re.sub(r"adapter:\s+\S+", f"adapter: {adapter_name}", text)
        p.write_text(text)
    ec = yaml.safe_load((dest / "eval_config.yaml").read_text())
    ec["evaluation"] = dict(budgets)
    (dest / "eval_config.yaml").write_text(yaml.safe_dump(ec, sort_keys=False))
    for p in (dest / "configs").glob("sampling*.yaml"):
        d = yaml.safe_load(p.read_text())
        d["temperature"] = 0.0
        d["top_p"] = 0.95
        p.write_text(yaml.safe_dump(d, sort_keys=False))
    # Prompt byte-identity vs G001 source
    for p in (dest / "prompts").glob("*.md"):
        assert p.read_bytes() == (G001_SRC / "prompts" / p.name).read_bytes(), p.name
    validate_directory(dest)
    print("ADK_VALIDATION=OK", dest_name, flush=True)
    return dest


def build_asymmetric(dest_name: str = "exp_G005_asymmetric_dual") -> Path:
    dest = R / "submissions" / dest_name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(G001_SRC, dest, ignore=shutil.ignore_patterns("adapters"))
    for name, src in (("exp_G001_e4b_sft82", G001_ADAPTER), ("e4b_onpolicy_v2", ONPOLICY)):
        bundle = dest / "adapters" / name
        bundle.mkdir(parents=True)
        for f in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copy2(src / f, bundle / f)
        cfg = json.loads((bundle / "adapter_config.json").read_text())
        cfg["base_model_name_or_path"] = "gemma-4-e4b-it-qat-w4a16-ct"
        (bundle / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for p in (dest / "sub_agents").glob("*.yaml"):
        text = p.read_text()
        if "baseline_solver" in p.name:
            text = re.sub(r"adapter:\s+\S+", "adapter: exp_G001_e4b_sft82", text)
        else:
            text = re.sub(r"adapter:\s+\S+", "adapter: e4b_onpolicy_v2", text)
        p.write_text(text)
    budgets = {"max_time_minutes": 3.0, "max_tool_calls": 26, "max_turns": 26, "timeout_seconds": 30}
    ec = yaml.safe_load((dest / "eval_config.yaml").read_text())
    ec["evaluation"] = dict(budgets)
    (dest / "eval_config.yaml").write_text(yaml.safe_dump(ec, sort_keys=False))
    for p in (dest / "configs").glob("sampling*.yaml"):
        d = yaml.safe_load(p.read_text())
        d["temperature"] = 0.0
        d["top_p"] = 0.95
        p.write_text(yaml.safe_dump(d, sort_keys=False))
    for p in (dest / "prompts").glob("*.md"):
        assert p.read_bytes() == (G001_SRC / "prompts" / p.name).read_bytes(), p.name
    validate_directory(dest)
    print("ADK_VALIDATION=OK", dest_name, flush=True)
    return dest


def start_vllm_single(container: str, adapter_name: str, adapter_path: Path, port: int = 8010) -> str:
    subprocess.run(["docker", "rm", "-f", container], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [
        "docker", "run", "-d", "--name", container, "--gpus", "all", "--ipc", "host",
        "-p", f"{port}:8000",
        "-v", str(R / "models/gemma-4-E4B-it-qat-w4a16-ct") + ":/model:ro",
        "-v", str(adapter_path.resolve()) + ":/adapters/swe_lora:ro",
        IMAGE, "/model",
        "--served-model-name", "gemma-4-e4b-it-qat-w4a16-ct",
        "--host", "0.0.0.0", "--port", "8000",
        "--gpu-memory-utilization", "0.40", "--max-model-len", "32768", "--dtype", "bfloat16",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--enable-lora", "--max-lora-rank", "128",
        "--logprobs-mode", "raw_logits", "--max-logprobs", "256",
        "--lora-modules", f"{adapter_name}=/adapters/swe_lora",
    ]
    subprocess.run(cmd, check=True)
    _wait_ready(container)
    return container


def start_vllm_dual(container: str, adapters: dict[str, Path], stage1: str, port: int = 8010) -> str:
    subprocess.run(["docker", "rm", "-f", container], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    bundle = R / "experiments/exp_G005_asymmetric_dual/serving_bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    (bundle / "adapters").mkdir(parents=True)
    lora = []
    for name, path in adapters.items():
        dest = bundle / "adapters" / name
        shutil.copytree(path, dest, dirs_exist_ok=True)
        lora.append(f"{name}=/bundle/adapters/{name}")
    cmd = [
        "docker", "run", "-d", "--name", container, "--gpus", "all", "--ipc", "host",
        "-p", f"{port}:8000",
        "-v", str(R / "models/gemma-4-E4B-it-qat-w4a16-ct") + ":/model:ro",
        "-v", str(bundle) + ":/bundle:ro",
        "-v", str(adapters[stage1].resolve()) + ":/adapters/swe_lora:ro",
        IMAGE, "/model",
        "--served-model-name", "gemma-4-e4b-it-qat-w4a16-ct",
        "--host", "0.0.0.0", "--port", "8000",
        "--gpu-memory-utilization", "0.40", "--max-model-len", "32768", "--dtype", "bfloat16",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--enable-lora", "--max-loras", "2", "--max-lora-rank", "128",
        "--logprobs-mode", "raw_logits", "--max-logprobs", "256",
        "--lora-modules", *lora,
    ]
    subprocess.run(cmd, check=True)
    _wait_ready(container)
    return container


def _wait_ready(container: str) -> None:
    p = subprocess.Popen(["docker", "logs", "-f", container], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.stdout
    for line in p.stdout:
        if "Engine core initialization failed" in line:
            raise RuntimeError(line)
        if "Application startup complete" in line:
            break
    p.terminate()


def probe_logits(adapters: list[str], port: int = 8010) -> dict:
    base = "gemma-4-e4b-it-qat-w4a16-ct"
    url = f"http://127.0.0.1:{port}/v1/completions"
    prompt = "def add(a, b):\n    return"

    def logits(model: str):
        payload = {
            "model": model, "prompt": prompt, "temperature": 0, "seed": 314159,
            "max_tokens": 1, "logprobs": 128, "return_tokens_as_token_ids": True,
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        )
        last = None
        for attempt in range(12):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.load(r)
                return d["choices"][0]["logprobs"]["top_logprobs"][0]
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(5)
        raise RuntimeError(f"logit probe failed for {model}: {last}")

    a = logits(base)
    rows = []
    max_delta = 0.0
    for adapter in adapters:
        b = logits(adapter)
        common = set(a) & set(b)
        assert common
        delta = max(abs(a[t] - b[t]) for t in common)
        max_delta = max(max_delta, delta)
        rows.append({"adapter": adapter, "max_abs_delta": delta, "passed": delta > 0})
        assert delta > 0, (adapter, delta)
    report = {"rows": rows, "max_abs_delta_logit": max_delta, "activation_passed": True}
    print("ACTIVATION_OK", json.dumps(report), flush=True)
    return report


def run_val32(label: str, submission: str, adapter_rel: str, container: str, out: Path, pythonpath: str | None = None) -> dict:
    refs = sorted(glob.glob("results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json"))
    panels = [json.load(open(f))["task_ids"] for f in refs]
    assert len(panels) == 3
    env = {**os.environ, "KAGGLE_SANDBOX_DIR": SANDBOX}
    if pythonpath:
        env["PYTHONPATH"] = pythonpath + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    ps = []
    for i, ids in enumerate(panels):
        log = (out / f"val32_c{i}.log").open("w")
        cmd = [
            PY, "-c",
            "import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); "
            "d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",
            "--candidate", f"{label}_val32_c{i}",
            "--adapter", adapter_rel,
            "--base-model", "gemma-4-e4b-it-qat-w4a16-ct",
            "--model-path", "models/gemma-4-E4B-it-qat-w4a16-ct",
            "--submission-dir", submission,
            "--server-port", "8010",
            "--container-name", container,
            "--selection-basis", f"{label}_frozen_g001",
            "--execute", "--task-ids", *ids,
        ]
        ps.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
    codes = [p.wait() for p in ps]
    dirs = sorted(glob.glob(f"results/improvement_program_v1/candidate_{label}_val32_c*"))
    r = subprocess.run([PY, "experiments/eval_helper.py", label, *dirs], capture_output=True, text=True)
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


def run_ext16(label: str, submission: Path, adapter_path: Path, container: str, out: Path, pythonpath: str | None = None) -> dict:
    rows = [json.loads(l) for l in (GATE / "repo_disjoint_tasks.jsonl").read_text().splitlines()]
    env_base = {**os.environ, "KAGGLE_SANDBOX_DIR": SANDBOX}
    if pythonpath:
        env_base["PYTHONPATH"] = pythonpath + (os.pathsep + env_base["PYTHONPATH"] if env_base.get("PYTHONPATH") else "")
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
            "adapter_sha256": sha(adapter_path / "adapter_model.safetensors"),
            "prompt_sha256": {str(p.relative_to(submission)): sha(p) for p in (submission / "prompts").glob("*")},
            "agent_config_sha256": sha(submission / "agent.yaml"),
            "evaluation_config_sha256": sha(submission / "eval_config.yaml"),
            "task_ids": [r["instance_id"] for r in tasks],
            "task_snapshots": {
                r["instance_id"]: {"sha256": sha(R / "results/swesmith_distill/snapshots" / f'{r["instance_id"]}.tgz')}
                for r in tasks
            },
            "runner_sha256": sha(GATE / "run_external.py"),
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
        procs.append(subprocess.Popen([PY, str(GATE / "run_external.py"), *d["task_ids"]], env=env, stdout=log, stderr=subprocess.STDOUT))
    gcodes = [p.wait() for p in procs]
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
    print("GATE16", f"{solved}/{n}", ids, flush=True)
    return {"resolved": solved, "n": n, "ids": ids, "codes": gcodes}


def maybe_promote(name: str, sub: Path, val: int, ext: int, act: dict) -> bool:
    total = val + ext
    ok = act.get("activation_passed") and val >= 3 and ext >= 4 and total > 7
    report = {"candidate": name, "val32": f"{val}/32", "ext16": f"{ext}/16", "combined": f"{total}/48", "promoted": ok}
    (R / "experiments" / f"promote_{name}.json").write_text(json.dumps(report, indent=2))
    if not ok:
        print("NO_PROMOTE", json.dumps(report), flush=True)
        return False
    out = R / "submission_e4b_challenger.zip"
    # Only overwrite challenger (allowed by promotion gate); never touch submission.zip / best.
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, filenames in os.walk(sub):
            for fn in sorted(filenames):
                full = Path(dirpath) / fn
                z.write(full, str(full.relative_to(sub)).replace("\\", "/"))
    h = sha(out)
    meta = {
        "file": "submission_e4b_challenger.zip",
        "sha256": h,
        "bytes": out.stat().st_size,
        "candidate": name,
        "combined": f"{total}/48",
        "val32": f"{val}/32",
        "ext16": f"{ext}/16",
        "ADK_VALIDATION": "OK",
        "max_abs_delta_logit": act.get("max_abs_delta_logit"),
    }
    (R / "experiments/challenger_current.json").write_text(json.dumps(meta, indent=2))
    print("PROMOTED", h, flush=True)
    return True


def parse_metrics(text: str) -> dict:
    out = {"rf": "—", "ne": "—", "tools": "—"}
    m = re.search(r"rf_all=\d+/32 \(([^)]+)\).*?non_empty=\d+/32 \(([^)]+)\).*?avg_tools=([0-9.]+)", text)
    if m:
        out = {"rf": m.group(1), "ne": m.group(2), "tools": m.group(3)}
    return out


def main() -> None:
    assert_protected()
    results = []

    # ---- 1) syntax guard ----
    out1 = R / "experiments/exp_G001_tool_syntax_guard"
    out1.mkdir(exist_ok=True)
    budgets24 = {"max_time_minutes": 3.0, "max_tool_calls": 24, "max_turns": 24, "timeout_seconds": 30}
    sub1 = clone_g001("exp_G001_tool_syntax_guard", budgets24)
    pp1 = str(out1)
    c1 = start_vllm_single("vllm-e4b-syntax-guard", "exp_G001_e4b_sft82", G001_ADAPTER)
    act1 = probe_logits(["exp_G001_e4b_sft82"])
    (out1 / "activation.json").write_text(json.dumps(act1, indent=2))
    v1 = run_val32("exp_G001_tool_syntax_guard", "submissions/exp_G001_tool_syntax_guard", "adapters/exp_G001_e4b_sft82", c1, out1, pp1)
    e1 = run_ext16("exp_G001_tool_syntax_guard", sub1, G001_ADAPTER, c1, out1, pp1)
    subprocess.run(["docker", "stop", c1], check=False)
    m1 = parse_metrics(v1["text"])
    results.append({
        "Candidate": "G001_tool_syntax_guard",
        "val32": f"{v1['resolved']}/32", "ext16": f"{e1['resolved']}/16",
        "Combined": f"{v1['resolved']+e1['resolved']}/48",
        "Right File %": m1["rf"], "Non-Empty %": m1["ne"], "Avg Tools": m1["tools"],
        "Gate Status": f"ADK_OK Δ={act1['max_abs_delta_logit']}",
        "Solved IDs": ", ".join(v1["ids"]) if v1["ids"] else "—",
        "val": v1["resolved"], "ext": e1["resolved"], "act": act1, "sub": sub1,
    })
    maybe_promote("exp_G001_tool_syntax_guard", sub1, v1["resolved"], e1["resolved"], act1)
    assert_protected()

    # ---- 2) budget 28 (with syntax guard if step1 >= 7/48) ----
    use_guard = (v1["resolved"] + e1["resolved"]) >= 7
    out2 = R / "experiments/exp_G001_budget_28"
    out2.mkdir(exist_ok=True)
    budgets28 = {"max_time_minutes": 3.5, "max_tool_calls": 28, "max_turns": 28, "timeout_seconds": 30}
    sub2 = clone_g001("exp_G001_budget_28", budgets28)
    pp2 = str(out1) if use_guard else None  # reuse syntax_guard sitecustomize
    (out2 / "design.json").write_text(json.dumps({"syntax_guard": use_guard, "budgets": budgets28}, indent=2))
    c2 = start_vllm_single("vllm-e4b-budget28", "exp_G001_e4b_sft82", G001_ADAPTER)
    act2 = probe_logits(["exp_G001_e4b_sft82"])
    (out2 / "activation.json").write_text(json.dumps(act2, indent=2))
    v2 = run_val32("exp_G001_budget_28", "submissions/exp_G001_budget_28", "adapters/exp_G001_e4b_sft82", c2, out2, pp2)
    e2 = run_ext16("exp_G001_budget_28", sub2, G001_ADAPTER, c2, out2, pp2)
    subprocess.run(["docker", "stop", c2], check=False)
    m2 = parse_metrics(v2["text"])
    results.append({
        "Candidate": "G001_budget_28" + ("+syntax" if use_guard else ""),
        "val32": f"{v2['resolved']}/32", "ext16": f"{e2['resolved']}/16",
        "Combined": f"{v2['resolved']+e2['resolved']}/48",
        "Right File %": m2["rf"], "Non-Empty %": m2["ne"], "Avg Tools": m2["tools"],
        "Gate Status": f"ADK_OK Δ={act2['max_abs_delta_logit']}; guard={use_guard}",
        "Solved IDs": ", ".join(v2["ids"]) if v2["ids"] else "—",
        "val": v2["resolved"], "ext": e2["resolved"], "act": act2, "sub": sub2,
    })
    maybe_promote("exp_G001_budget_28", sub2, v2["resolved"], e2["resolved"], act2)

    # ---- 3) asymmetric dual ----
    out3 = R / "experiments/exp_G005_asymmetric_dual"
    out3.mkdir(exist_ok=True)
    sub3 = build_asymmetric()
    pp3 = str(out3)
    c3 = start_vllm_dual(
        "vllm-e4b-g005-asym",
        {"exp_G001_e4b_sft82": G001_ADAPTER, "e4b_onpolicy_v2": ONPOLICY},
        stage1="exp_G001_e4b_sft82",
    )
    act3 = probe_logits(["exp_G001_e4b_sft82", "e4b_onpolicy_v2"])
    (out3 / "activation.json").write_text(json.dumps(act3, indent=2))
    v3 = run_val32("exp_G005_asymmetric_dual", "submissions/exp_G005_asymmetric_dual", "adapters/exp_G001_e4b_sft82", c3, out3, pp3)
    e3 = run_ext16("exp_G005_asymmetric_dual", sub3, G001_ADAPTER, c3, out3, pp3)
    subprocess.run(["docker", "stop", c3], check=False)
    m3 = parse_metrics(v3["text"])
    results.append({
        "Candidate": "G005_asymmetric_dual",
        "val32": f"{v3['resolved']}/32", "ext16": f"{e3['resolved']}/16",
        "Combined": f"{v3['resolved']+e3['resolved']}/48",
        "Right File %": m3["rf"], "Non-Empty %": m3["ne"], "Avg Tools": m3["tools"],
        "Gate Status": f"ADK_OK Δ={act3['max_abs_delta_logit']}",
        "Solved IDs": ", ".join(v3['ids']) if v3["ids"] else "—",
        "val": v3["resolved"], "ext": e3["resolved"], "act": act3, "sub": sub3,
    })
    maybe_promote("exp_G005_asymmetric_dual", sub3, v3["resolved"], e3["resolved"], act3)

    # Final brief
    chall = json.loads((R / "experiments/challenger_current.json").read_text())
    lines = [
        f"# Morning Brief — {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "Frozen-G001 zero-weight-drift ladder (syntax guard → budget_28 → asymmetric dual). No new LoRA train. No Kaggle upload.",
        "",
        f"Challenger zip sha256: `{chall.get('sha256')}` — candidate `{chall.get('candidate')}` — combined `{chall.get('combined')}`",
        "",
        "| Candidate | val32 | ext16 | Combined /48 | Right File % | Non-Empty % | Avg Tools | Mean Sec/Task | Gate Status | Solved IDs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        "| G001 baseline (locked) | 3/32 | 4/16 | 7/48 | 59.4% | 81.2% | 15.7 | — | ADK_OK Δ=0.375 | rich_4077, fastapi_14077, rich_3067 |",
    ]
    for r in results:
        lines.append(
            f"| {r['Candidate']} | {r['val32']} | {r['ext16']} | {r['Combined']} | {r['Right File %']} | {r['Non-Empty %']} | {r['Avg Tools']} | — | {r['Gate Status']} | {r['Solved IDs']} |"
        )
    # prior ladder leftovers
    lines += [
        "| G003_crossrepo_rft | 2/32 | 3/16 | 5/48 | 53.1% | 68.8% | 20.0 | — | prior | rich_4077, fastapi_14077 |",
        "| G004_tight_dual | 2/32 | 4/16 | 6/48 | 56.2% | 75.0% | 15.4 | — | prior | fastapi_14297, fastapi_14077 |",
        "",
        "## Decision",
        "- Promote only if val32≥3 AND ext16≥4 AND combined>7.",
        f"- Current challenger remains `{chall.get('candidate')}` @ `{chall.get('combined')}` sha `{chall.get('sha256')}`.",
        "",
    ]
    brief = "\n".join(lines)
    (R / "MORNING_BRIEF.md").write_text(brief)
    (R / "SANDBOX_JOURNAL.md").write_text(
        (R / "SANDBOX_JOURNAL.md").read_text()
        + f"\n\n## {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} — Frozen G001 ladder\n\n"
        + brief
        + "\n"
    )
    (R / "experiments/frozen_g001_ladder_results.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k not in {"act", "sub"}} for r in results], indent=2)
    )
    print(brief, flush=True)
    assert_protected()


if __name__ == "__main__":
    main()
