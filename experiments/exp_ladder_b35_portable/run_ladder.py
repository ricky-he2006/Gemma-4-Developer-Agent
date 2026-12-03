#!/usr/bin/env python3
"""5-step submission.zip-portable E4B ladder. No host harness patches. No new LoRA. No Kaggle.

All behavioral changes live inside each submissions/<candidate>/ directory.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import yaml

R = Path.cwd()
sys.path.insert(0, str(R / "experiments"))
sys.path.insert(0, str(R / "experiments/scorecards"))
import run_frozen_g001_ladder as L  # noqa: E402
import scorecard_lib as SC  # noqa: E402

OUT = R / "experiments/exp_ladder_b35_portable"
OUT.mkdir(exist_ok=True)
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
BUDGETS35 = {
    "max_time_minutes": 4.5,
    "max_tool_calls": 35,
    "max_turns": 35,
    "timeout_seconds": 30,
}
SIX = ["run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch"]
G001_ADAPTER = R / "adapters/exp_G001_e4b_sft82"
BUDGET28 = R / "submissions/exp_G001_budget_28"
CLEAN59 = R / "submissions/e4b_ttc_arm4_2_clean59"
SKILLS_SRC = OUT / "skill_templates"
# budget_28 baseline FileEditError from prior CPU audit (val32+ext16 pooled)
BUDGET28_FEE = 13


def assert_e4b(sub: Path) -> None:
    blob = "\n".join(p.read_text() for p in sub.rglob("*.yaml"))
    assert "31b" not in blob.lower(), sub
    assert MODEL in blob


def set_eval(sub: Path) -> None:
    (sub / "eval_config.yaml").write_text(
        yaml.safe_dump({"evaluation": dict(BUDGETS35)}, sort_keys=False)
    )


def set_sampling(sub: Path, *, temperature: float, top_p: float = 0.95, top_k: int | None = None) -> None:
    for p in (sub / "configs").glob("sampling*.yaml"):
        d = {
            "temperature": temperature,
            "top_p": top_p,
            "max_output_tokens": 8192,
            "thinking_config": {"thinking_budget": 1024, "include_thoughts": True},
        }
        if top_k is not None:
            d["top_k"] = top_k
        p.write_text(yaml.safe_dump(d, sort_keys=False))


def set_tools_block(text: str, tools: list[str], *, skills: list[str] | None = None, agent_tools: list[dict] | None = None) -> str:
    """Rewrite skills:/tools: blocks before generate_content_config, preserving !include."""
    # drop existing skills block if present
    text = re.sub(r"^skills:\n(?:^[ \t]+.*\n)*", "", text, flags=re.M)
    m = re.search(r"^tools:\n(?:.*\n)*?(?=generate_content_config:)", text, re.M)
    if not m:
        raise RuntimeError("tools block missing")
    lines: list[str] = []
    if skills:
        lines.append("skills:\n")
        for s in skills:
            lines.append(f"  - {s}\n")
    lines.append("tools:\n")
    for t in tools:
        lines.append(f"  - {t}\n")
    if agent_tools:
        for at in agent_tools:
            lines.append("  - agent_tool:\n")
            lines.append(f"      config_path: {at['config_path']}\n")
            lines.append(f"      skip_summarization: {str(at.get('skip_summarization', True)).lower()}\n")
    return text[: m.start()] + "".join(lines) + text[m.end() :]


def rewrite_subagents(sub: Path, *, skills: list[str] | None = None, agent_tools: list[dict] | None = None, strip_adapter: bool = False) -> None:
    for p in (sub / "sub_agents").glob("*.yaml"):
        if p.name == "diff_reviewer.yaml":
            continue
        text = p.read_text()
        text = re.sub(r"model:\s+\S+", f"model: {MODEL}", text)
        if strip_adapter:
            text = re.sub(r"^adapter:\s+\S+\n", "", text, flags=re.M)
        else:
            # keep/ensure G001 adapter name when present
            if "adapter:" not in text and "exp_G001" in str(sub) or "hybrid" in str(sub) or "b35_6tools" in str(sub):
                pass
        text = set_tools_block(text, SIX, skills=skills, agent_tools=agent_tools)
        p.write_text(text)


def bundle_g001_adapter(sub: Path) -> None:
    bundle = sub / "adapters" / "exp_G001_e4b_sft82"
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(G001_ADAPTER / f, bundle / f)
    cfg = json.loads((bundle / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = MODEL
    (bundle / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for p in (sub / "sub_agents").glob("*.yaml"):
        if p.name == "diff_reviewer.yaml":
            continue
        text = p.read_text()
        if re.search(r"^adapter:\s+", text, re.M):
            text = re.sub(r"^adapter:\s+\S+", "adapter: exp_G001_e4b_sft82", text, flags=re.M)
        else:
            text = text.replace(f"model: {MODEL}\n", f"model: {MODEL}\nadapter: exp_G001_e4b_sft82\n")
        p.write_text(text)


def assert_prompts_untouched(sub: Path, src: Path) -> None:
    for p in (src / "prompts").glob("*.md"):
        assert (sub / "prompts" / p.name).read_bytes() == p.read_bytes(), p.name


def clone_g001(dest_name: str, *, temperature: float, top_k: int | None) -> Path:
    dest = R / "submissions" / dest_name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(BUDGET28, dest, ignore=shutil.ignore_patterns("adapters"))
    assert_prompts_untouched(dest, BUDGET28)
    set_eval(dest)
    set_sampling(dest, temperature=temperature, top_p=0.95, top_k=top_k)
    rewrite_subagents(dest)
    bundle_g001_adapter(dest)
    assert_e4b(dest)
    from adk_submission import validate_directory

    validate_directory(dest)
    assert_prompts_untouched(dest, BUDGET28)
    print("ADK_VALIDATION=OK", dest_name, flush=True)
    return dest


CLEAN59_PROMPT_ADDENDUM = """

## Local operating constraints (portable)
- Cap every `read_file` slice to <= 120 lines around `git grep -n` matches (stay under ADK ~14k-token compaction).
- Commit a best-effort source edit by tool call 12; never modify `tests/`; place scratch scripts in `/tmp` only.
- Before `submit_patch`, run `git status --short && git diff` and targeted `timeout 90 pytest <test_file> -x -q`.
"""

SKILLS_PROMPT_ADDENDUM = """

## Skills (exact outer keys)
- Call `repolens` at most once before editing:
  `run_skill_script(skill_name="repolens", file_path="scripts/locate.py", args=[...])`
- Call `patchcheck` at most once before `submit_patch`:
  `run_skill_script(skill_name="patchcheck", file_path="scripts/verify.py", args=["--root","/workspace","--timeout","60"])`
"""


def clone_clean59(dest_name: str, *, with_skills: bool) -> Path:
    dest = R / "submissions" / dest_name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(CLEAN59, dest, ignore=shutil.ignore_patterns("adapters"))
    # NO LoRA — remove any adapter dirs/lines
    if (dest / "adapters").exists():
        shutil.rmtree(dest / "adapters")
    set_eval(dest)
    set_sampling(dest, temperature=1.0, top_p=0.95, top_k=64)
    skills = ["skills/repolens", "skills/patchcheck"] if with_skills else None
    if with_skills:
        if (dest / "skills").exists():
            shutil.rmtree(dest / "skills")
        shutil.copytree(SKILLS_SRC, dest / "skills")
    rewrite_subagents(dest, skills=skills, strip_adapter=True)
    # strip adapter again after rewrite
    for p in (dest / "sub_agents").glob("*.yaml"):
        text = re.sub(r"^adapter:\s+\S+\n", "", p.read_text(), flags=re.M)
        text = re.sub(r"model:\s+\S+", f"model: {MODEL}", text)
        p.write_text(text)
    rewrite_subagents(dest, skills=skills, strip_adapter=True)
    add = CLEAN59_PROMPT_ADDENDUM + (SKILLS_PROMPT_ADDENDUM if with_skills else "")
    for name in ("baseline_solver.md", "escalation_solver.md", "system.md"):
        p = dest / "prompts" / name
        if p.exists():
            p.write_text(p.read_text() + add)
    assert_e4b(dest)
    assert not (dest / "adapters").exists()
    from adk_submission import validate_directory

    validate_directory(dest)
    print("ADK_VALIDATION=OK", dest_name, "no_lora", flush=True)
    return dest


def clone_hybrid(dest_name: str, best_g001_sub: Path) -> Path:
    dest = R / "submissions" / dest_name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(best_g001_sub, dest, ignore=shutil.ignore_patterns("adapters"))
    bundle_g001_adapter(dest)
    # unadapted read-only reviewer
    (dest / "sub_agents" / "diff_reviewer.yaml").write_text(
        f"""name: diff_reviewer
agent_class: LlmAgent
model: {MODEL}
description: >
  Read-only diff reviewer (unadapted E4B). Verify the current git diff
  addresses the issue in the right file(s). No edits.
instruction: |
  You are a read-only reviewer with get_status and read_file only.
  Inspect the workspace issue context and the current changes (via read_file
  on likely files). Do NOT edit. Reply: PASS or FAIL, files judged, one sentence why.
tools:
  - get_status
  - read_file
generate_content_config: !include ../configs/sampling.yaml
"""
    )
    set_eval(dest)
    # keep best G001 sampling already on disk; ensure think/out present
    set_sampling(
        dest,
        temperature=yaml.safe_load((best_g001_sub / "configs" / "sampling.yaml").read_text()).get("temperature", 0.2),
        top_p=0.95,
        top_k=yaml.safe_load((best_g001_sub / "configs" / "sampling.yaml").read_text()).get("top_k"),
    )
    at = [{"config_path": "sub_agents/diff_reviewer.yaml", "skip_summarization": True}]
    rewrite_subagents(dest, agent_tools=at)
    bundle_g001_adapter(dest)
    rewrite_subagents(dest, agent_tools=at)
    hook = (
        "\n\nBefore `submit_patch`, call `diff_reviewer` once to verify the git diff "
        "fixes the issue in the right file; then submit.\n"
    )
    for name in ("baseline_solver.md", "escalation_solver.md"):
        p = dest / "prompts" / name
        p.write_text(p.read_text() + hook)
    assert_e4b(dest)
    from adk_submission import validate_directory

    validate_directory(dest)
    print("ADK_VALIDATION=OK", dest_name, flush=True)
    return dest


def start_vllm(container: str, adapter_name: str | None, adapter_path: Path | None) -> str:
    subprocess.run(["docker", "rm", "-f", container], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [
        "docker", "run", "-d", "--name", container, "--gpus", "all", "--ipc", "host",
        "-p", "8010:8000",
        "-v", str(R / "models/gemma-4-E4B-it-qat-w4a16-ct") + ":/model:ro",
    ]
    if adapter_path is not None and adapter_name:
        cmd += ["-v", str(adapter_path.resolve()) + ":/adapters/swe_lora:ro"]
    cmd += [
        L.IMAGE, "/model",
        "--served-model-name", MODEL,
        "--host", "0.0.0.0", "--port", "8000",
        "--gpu-memory-utilization", "0.40", "--max-model-len", "32768", "--dtype", "bfloat16",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--logprobs-mode", "raw_logits", "--max-logprobs", "256",
    ]
    if adapter_path is not None and adapter_name:
        cmd += ["--enable-lora", "--max-lora-rank", "128", "--lora-modules", f"{adapter_name}=/adapters/swe_lora"]
    subprocess.run(cmd, check=True)
    L._wait_ready(container)
    return container


def probe_base() -> dict:
    import urllib.request

    payload = {"model": MODEL, "prompt": "def add(a, b):\n    return", "temperature": 0, "max_tokens": 1, "logprobs": 4}
    req = urllib.request.Request(
        "http://127.0.0.1:8010/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        json.load(r)
    return {"activation_passed": True, "max_abs_delta_logit": None, "note": "base"}


def eval_one(
    label: str,
    sub: Path,
    *,
    adapter_rel: str | None,
    adapter_path: Path | None,
    need_logit: bool,
) -> dict:
    step = OUT / label
    step.mkdir(exist_ok=True)
    (step / "design.json").write_text(
        json.dumps(
            {
                "label": label,
                "portable": True,
                "host_harness_patches": False,
                "model": MODEL,
                "budgets": BUDGETS35,
                "tools": SIX,
                "adapter": adapter_rel,
                "submission": str(sub),
            },
            indent=2,
        )
    )
    for c in ("vllm-e4b-ladder", "vllm-e4b-clean59", "vllm-e4b-arm4-2", "vllm-e4b-budget28"):
        subprocess.run(["docker", "rm", "-f", c], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    served = None
    if adapter_path is not None:
        served = "exp_G001_e4b_sft82" if "G001" in adapter_rel or "g001" in label.lower() or "hybrid" in label else adapter_path.name
        if (sub / "adapters").exists():
            ads = [p for p in (sub / "adapters").iterdir() if p.is_dir()]
            if ads:
                served = ads[0].name
    start_vllm("vllm-e4b-ladder", served, adapter_path)
    time.sleep(3)
    if need_logit:
        act = L.probe_logits([served])
        assert act.get("activation_passed") and float(act.get("max_abs_delta_logit") or 0) > 0, act
    else:
        act = probe_base()
    (step / "activation.json").write_text(json.dumps(act, indent=2))

    # NO pythonpath host guards — portable only
    if adapter_rel and adapter_path is not None:
        v = L.run_val32(label, f"submissions/{label}", adapter_rel, "vllm-e4b-ladder", step, None)
        e = L.run_ext16(label, sub, adapter_path, "vllm-e4b-ladder", step, None)
    else:
        # base-only: omit --adapter via custom val32
        v = run_val32_base(label, f"submissions/{label}", "vllm-e4b-ladder", step)
        e = run_ext16_base(label, sub, "vllm-e4b-ladder", step)
    subprocess.run(["docker", "stop", "vllm-e4b-ladder"], check=False)

    gold = SC.load_gold_files()
    val_dirs = SC.resolve_glob_dirs([f"results/improvement_program_v1/candidate_{label}_val32_c*"])
    ext_dirs = [step / f"gate_c{i}" for i in range(3)]
    val_m = SC.analyze_panel(val_dirs, panel="val32", gold=gold)
    ext_m = SC.analyze_panel(ext_dirs, panel="ext16", gold=gold)
    comb = SC.combine_panels(val_m, ext_m)
    meta = {
        "name": label,
        "card_file": f"{label}.md",
        "kaggle_public": "— (local portable ladder)",
        "expected_kaggle": "—",
        "status": f"portable; ADK_OK; 120h={comb.get('proj_flag')}",
        "package": str(sub),
        "notes": "submission.zip-portable; no host harness patches",
    }
    payload = SC.write_scorecard(R / "experiments/scorecards" / f"{label}.md", meta, val_m, ext_m)
    SC.append_morning_brief(
        f"portable ladder `{label}`",
        SC.brief_snippet(payload)
        + f"\n- val32 **{v['resolved']}/32** | ext16 **{e['resolved']}/16** | total **{v['resolved']+e['resolved']}/48**"
        + f"\n- FEE={comb.get('file_edit_error')} | 120h **{comb.get('proj_flag')}** ({comb.get('proj_120_hours')}h)"
        + f"\n- activation {json.dumps(act)}",
    )
    summary = {
        "label": label,
        "val32": v["resolved"],
        "ext16": e["resolved"],
        "total": v["resolved"] + e["resolved"],
        "solved_val32": v.get("ids"),
        "solved_ext16": e.get("ids"),
        "file_edit_error": comb.get("file_edit_error"),
        "activation": act,
        "proj_flag": comb.get("proj_flag"),
        "proj_120_hours": comb.get("proj_120_hours"),
        "ADK_VALIDATION": "OK",
        "combined_metrics": {k: comb[k] for k in comb if k != "rows"},
    }
    (step / "summary.json").write_text(json.dumps(summary, indent=2))
    print("STEP_DONE", json.dumps(summary, indent=2), flush=True)
    assert comb.get("proj_flag") == "SAFE" or True  # warn-only; promote enforces SAFE
    if comb.get("proj_flag") != "SAFE":
        print("WARN_NOT_SAFE", label, comb.get("proj_120_hours"), flush=True)
    return summary


def run_val32_base(label: str, submission: str, container: str, out: Path) -> dict:
    import glob

    refs = sorted(glob.glob("results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json"))
    panels = [json.load(open(f))["task_ids"] for f in refs]
    env = {**os.environ, "KAGGLE_SANDBOX_DIR": L.SANDBOX}
    ps = []
    for i, ids in enumerate(panels):
        log = (out / f"val32_c{i}.log").open("w")
        cmd = [
            L.PY, "-c",
            "import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); "
            "d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",
            "--candidate", f"{label}_val32_c{i}",
            "--base-model", MODEL,
            "--model-path", "models/gemma-4-E4B-it-qat-w4a16-ct",
            "--submission-dir", submission,
            "--server-port", "8010",
            "--container-name", container,
            "--selection-basis", f"{label}_portable",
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


def run_ext16_base(label: str, submission: Path, container: str, out: Path) -> dict:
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
            "base_model": MODEL,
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
            "GEMMA_MODEL_NAME": MODEL,
            "VLLM_PORT": "8010",
            "EXPERIMENT_MANIFEST_PATH": str(manifest),
        }
        log = (out / f"run_gate_c{c}.log").open("w")
        procs.append(subprocess.Popen([L.PY, str(L.GATE / "run_external.py"), *d["task_ids"]], env=env, stdout=log, stderr=subprocess.STDOUT))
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
    print(f"ext16 {solved}/{n} {ids}", flush=True)
    return {"resolved": solved, "n": n or 16, "ids": ids}


def promote_if_ok(label: str, sub: Path, summary: dict) -> bool:
    val, ext, total = summary["val32"], summary["ext16"], summary["total"]
    fee = summary.get("file_edit_error")
    safe = summary.get("proj_flag") == "SAFE"
    adk = summary.get("ADK_VALIDATION") == "OK"
    act = summary.get("activation") or {}
    logit_ok = True
    if act.get("max_abs_delta_logit") is not None:
        logit_ok = float(act["max_abs_delta_logit"]) > 0 and act.get("activation_passed")
    beat = (total >= 9 and ext >= 4) or (total == 8 and ext >= 4 and fee is not None and fee < BUDGET28_FEE)
    ok = adk and safe and beat and logit_ok
    report = {
        "candidate": label,
        "val32": f"{val}/32",
        "ext16": f"{ext}/16",
        "combined": f"{total}/48",
        "file_edit_error": fee,
        "budget28_fee": BUDGET28_FEE,
        "proj_flag": summary.get("proj_flag"),
        "promoted": ok,
    }
    (OUT / f"promote_{label}.json").write_text(json.dumps(report, indent=2))
    if not ok:
        print("NO_PROMOTE", json.dumps(report), flush=True)
        return False
    out = R / "submission_e4b_challenger.zip"
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, filenames in os.walk(sub):
            for fn in sorted(filenames):
                full = Path(dirpath) / fn
                z.write(full, str(full.relative_to(sub)).replace("\\", "/"))
    h = L.sha(out)
    meta = {"file": "submission_e4b_challenger.zip", "sha256": h, "candidate": label, "combined": f"{total}/48", "kaggle_upload": False}
    (OUT / "challenger_promoted.json").write_text(json.dumps(meta, indent=2))
    SC.append_morning_brief(
        f"PROMOTED portable challenger `{label}`",
        f"- sha256=`{h}` local **{total}/48** SAFE ADK_OK — **not uploaded**\n",
    )
    print("PROMOTED", h, flush=True)
    return True


def refresh_cards(labels: list[str]) -> None:
    payloads = {}
    for k in SC.CORPORA:
        try:
            payloads[k] = SC.build_candidate(k)
        except Exception as exc:  # noqa: BLE001
            print("CORPUS_SKIP", k, exc, flush=True)
    for label in labels:
        p = R / "experiments/scorecards" / f"{label}.json"
        if p.exists():
            payloads[label] = json.loads(p.read_text())
    (R / "experiments/scorecards/COMPLEMENTARITY.md").write_text(SC.complementarity_matrix(payloads))
    SC.update_index(payloads)


def main() -> None:
    L.assert_protected()
    os.environ["KAGGLE_SANDBOX_DIR"] = L.SANDBOX
    results = {}

    print("=== STEP1 exp_G001_b35_6tools_t02 ===", flush=True)
    s1 = clone_g001("exp_G001_b35_6tools_t02", temperature=0.2, top_k=None)
    r1 = eval_one(
        "exp_G001_b35_6tools_t02",
        s1,
        adapter_rel="adapters/exp_G001_e4b_sft82",
        adapter_path=G001_ADAPTER,
        need_logit=True,
    )
    results["step1"] = r1
    promote_if_ok("exp_G001_b35_6tools_t02", s1, r1)
    L.assert_protected()

    print("=== STEP2 exp_G001_b35_6tools_calibrated ===", flush=True)
    s2 = clone_g001("exp_G001_b35_6tools_calibrated", temperature=1.0, top_k=64)
    r2 = eval_one(
        "exp_G001_b35_6tools_calibrated",
        s2,
        adapter_rel="adapters/exp_G001_e4b_sft82",
        adapter_path=G001_ADAPTER,
        need_logit=True,
    )
    results["step2"] = r2
    promote_if_ok("exp_G001_b35_6tools_calibrated", s2, r2)
    L.assert_protected()

    # best G001 among budget_28(8), s1, s2
    best_sub, best_r = s1, r1
    if r2["total"] > best_r["total"] or (
        r2["total"] == best_r["total"] and (r2.get("file_edit_error") or 999) < (best_r.get("file_edit_error") or 999)
    ):
        best_sub, best_r = s2, r2
    if 8 > best_r["total"]:
        # keep best_sub as best of steps; budget_28 used only as clone source historically
        pass
    print("BEST_G001", best_sub.name, best_r["total"], flush=True)

    print("=== STEP3 exp_clean59_b35_6tools_calibrated ===", flush=True)
    s3 = clone_clean59("exp_clean59_b35_6tools_calibrated", with_skills=False)
    r3 = eval_one(
        "exp_clean59_b35_6tools_calibrated",
        s3,
        adapter_rel=None,
        adapter_path=None,
        need_logit=False,
    )
    results["step3"] = r3
    promote_if_ok("exp_clean59_b35_6tools_calibrated", s3, r3)
    L.assert_protected()

    print("=== STEP4 exp_clean59_skills_repolens_patchcheck ===", flush=True)
    s4 = clone_clean59("exp_clean59_skills_repolens_patchcheck", with_skills=True)
    r4 = eval_one(
        "exp_clean59_skills_repolens_patchcheck",
        s4,
        adapter_rel=None,
        adapter_path=None,
        need_logit=False,
    )
    results["step4"] = r4
    promote_if_ok("exp_clean59_skills_repolens_patchcheck", s4, r4)
    L.assert_protected()

    print("=== STEP5 exp_hybrid_g001_clean59_reviewer ===", flush=True)
    s5 = clone_hybrid("exp_hybrid_g001_clean59_reviewer", best_sub)
    r5 = eval_one(
        "exp_hybrid_g001_clean59_reviewer",
        s5,
        adapter_rel="adapters/exp_G001_e4b_sft82",
        adapter_path=G001_ADAPTER,
        need_logit=True,
    )
    results["step5"] = r5
    promote_if_ok("exp_hybrid_g001_clean59_reviewer", s5, r5)
    L.assert_protected()

    labels = [
        "exp_G001_b35_6tools_t02",
        "exp_G001_b35_6tools_calibrated",
        "exp_clean59_b35_6tools_calibrated",
        "exp_clean59_skills_repolens_patchcheck",
        "exp_hybrid_g001_clean59_reviewer",
    ]
    refresh_cards(labels)
    (OUT / "ladder_summary.json").write_text(
        json.dumps(
            {
                "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "portable": True,
                "host_harness_patches": False,
                "model": MODEL,
                "results": results,
                "best_g001": best_sub.name,
                "kaggle_upload": False,
            },
            indent=2,
        )
    )
    SC.append_morning_brief(
        "portable b35 ladder finished",
        "\n".join(
            [
                f"- step1 t02: **{r1['total']}/48** ({r1['val32']}+{r1['ext16']}) FEE={r1.get('file_edit_error')} {r1.get('proj_flag')}",
                f"- step2 calibrated: **{r2['total']}/48** ({r2['val32']}+{r2['ext16']}) FEE={r2.get('file_edit_error')} {r2.get('proj_flag')}",
                f"- step3 clean59 no-LoRA: **{r3['total']}/48** ({r3['val32']}+{r3['ext16']}) {r3.get('proj_flag')}",
                f"- step4 skills: **{r4['total']}/48** ({r4['val32']}+{r4['ext16']}) {r4.get('proj_flag')}",
                f"- step5 hybrid: **{r5['total']}/48** ({r5['val32']}+{r5['ext16']}) {r5.get('proj_flag')}",
                "- All changes submission-portable; no host harness patches; no Kaggle upload.",
            ]
        ),
    )
    print("LADDER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
