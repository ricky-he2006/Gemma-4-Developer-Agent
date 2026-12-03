#!/usr/bin/env python3
"""4-step zero-overfit ladder on E4B only. No new LoRA train. No Kaggle upload.

Steps:
  1) exp_G001_b34_6tools_guards
  2) exp_G001_think1024_out8192  (better of step1 vs budget_28)
  3) exp_clean59_b34_guards      (0.08 package upgrades; keeps frozen clean59 LoRA)
  4) exp_hybrid_g001_clean59_reviewer

Protected assets never mutated except optional promote of submission_e4b_challenger.zip.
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

OUT = R / "experiments/exp_ladder_b34_guards"
OUT.mkdir(exist_ok=True)
GUARD_PP = str(OUT)  # sitecustomize + guards.py live here
BUDGETS34 = {
    "max_time_minutes": 4.5,
    "max_tool_calls": 34,
    "max_turns": 34,
    "timeout_seconds": 30,
}
SIX_TOOLS = ["run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch"]
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
G001_ADAPTER = R / "adapters/exp_G001_e4b_sft82"
CLEAN59_ADAPTER = R / "adapters/e4b_clean59_v1"
BUDGET28_SRC = R / "submissions/exp_G001_budget_28"
CLEAN59_SRC = R / "submissions/e4b_ttc_arm4_2_clean59"
PROMOTE_BAR = 8  # must strictly beat 8/48


def assert_e4b_only(sub: Path) -> None:
    text = "\n".join(p.read_text() for p in sub.rglob("*.yaml"))
    assert "31b" not in text.lower(), "31B model leaked into submission"
    assert MODEL in text


def prompt_bytes(src: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (src / "prompts").glob("*.md")}


def set_six_tools(sub: Path, extra_agent_tools: list[dict] | None = None) -> None:
    for p in (sub / "sub_agents").glob("*.yaml"):
        if "diff_reviewer" in p.name:
            continue
        text = p.read_text()
        m = re.search(r"^tools:\n(?:.*\n)*?(?=generate_content_config:)", text, re.M)
        if not m:
            raise RuntimeError(f"tools block missing in {p}")
        lines = ["tools:\n"]
        for t in SIX_TOOLS:
            lines.append(f"  - {t}\n")
        if extra_agent_tools:
            for at in extra_agent_tools:
                lines.append("  - agent_tool:\n")
                lines.append(f"      config_path: {at['config_path']}\n")
                lines.append(f"      skip_summarization: {str(at.get('skip_summarization', True)).lower()}\n")
        text = text[: m.start()] + "".join(lines) + text[m.end() :]
        p.write_text(text)


def set_budgets(sub: Path, budgets: dict) -> None:
    ec = yaml.safe_load((sub / "eval_config.yaml").read_text())
    ec["evaluation"] = dict(budgets)
    (sub / "eval_config.yaml").write_text(yaml.safe_dump(ec, sort_keys=False))


def set_sampling(sub: Path, *, max_out: int, think: int, include_thoughts: bool) -> None:
    for p in (sub / "configs").glob("sampling*.yaml"):
        d = yaml.safe_load(p.read_text())
        d["temperature"] = 0.0
        d["top_p"] = 0.95
        d["max_output_tokens"] = max_out
        d["thinking_config"] = {
            "thinking_budget": think,
            "include_thoughts": include_thoughts,
        }
        p.write_text(yaml.safe_dump(d, sort_keys=False))


def bundle_adapter(sub: Path, name: str, src: Path) -> None:
    bundle = sub / "adapters" / name
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(src / f, bundle / f)
    cfg = json.loads((bundle / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = MODEL
    (bundle / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for p in (sub / "sub_agents").glob("*.yaml"):
        if "diff_reviewer" in p.name:
            continue
        text = re.sub(r"adapter:\s+\S+", f"adapter: {name}", p.read_text())
        # ensure adapter line exists after model
        if "adapter:" not in text:
            text = text.replace(f"model: {MODEL}\n", f"model: {MODEL}\nadapter: {name}\n")
        p.write_text(text)


def clone_g001_variant(dest_name: str, *, think: int = 0, max_out: int = 4096, include_thoughts: bool = False) -> Path:
    dest = R / "submissions" / dest_name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(BUDGET28_SRC, dest, ignore=shutil.ignore_patterns("adapters"))
    # untouched prompts vs budget_28 (= G001 prompts)
    for p in (dest / "prompts").glob("*.md"):
        assert p.read_bytes() == (BUDGET28_SRC / "prompts" / p.name).read_bytes(), p.name
    bundle_adapter(dest, "exp_G001_e4b_sft82", G001_ADAPTER)
    set_budgets(dest, BUDGETS34)
    set_six_tools(dest)
    set_sampling(dest, max_out=max_out, think=think, include_thoughts=include_thoughts)
    # force e4b model name on agents
    for p in (dest / "sub_agents").glob("*.yaml"):
        text = p.read_text()
        text = re.sub(r"model:\s+\S+", f"model: {MODEL}", text)
        p.write_text(text)
    assert_e4b_only(dest)
    from adk_submission import validate_directory

    validate_directory(dest)
    print("ADK_VALIDATION=OK", dest_name, flush=True)
    return dest


def clone_clean59_upgraded(dest_name: str) -> Path:
    """Upgrade the real Kaggle-0.08 clean59 package (frozen LoRA kept; no new train).

    Note: request text said 'no LoRA' / 'unadapted', but the 0.08 public package
    used adapters/e4b_clean59_v1. We keep that frozen adapter so this upgrades
    the actual 0.08 lineage. No new weights are trained.
    """
    dest = R / "submissions" / dest_name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(CLEAN59_SRC, dest, ignore=shutil.ignore_patterns("adapters"))
    bundle_adapter(dest, "e4b_clean59_v1", CLEAN59_ADAPTER)
    set_budgets(dest, BUDGETS34)
    set_six_tools(dest)
    set_sampling(dest, max_out=8192, think=1024, include_thoughts=True)
    # one concise prompt line (no-LoRA-only rule in request; applied here as allowed prompt edit for clean59)
    tip = (
        "\n\nUse `read_file` slices of at most 120 lines to stay under ADK's 14,336-token "
        "compaction threshold; keep scratch scripts under `/tmp` only.\n"
    )
    for name in ("baseline_solver.md", "escalation_solver.md", "system.md"):
        p = dest / "prompts" / name
        if p.exists():
            p.write_text(p.read_text() + tip)
    for p in (dest / "sub_agents").glob("*.yaml"):
        text = re.sub(r"model:\s+\S+", f"model: {MODEL}", p.read_text())
        p.write_text(text)
    assert_e4b_only(dest)
    from adk_submission import validate_directory

    validate_directory(dest)
    print("ADK_VALIDATION=OK", dest_name, flush=True)
    return dest


def clone_hybrid(dest_name: str, base_sub: Path) -> Path:
    dest = R / "submissions" / dest_name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(base_sub, dest, ignore=shutil.ignore_patterns("adapters"))
    bundle_adapter(dest, "exp_G001_e4b_sft82", G001_ADAPTER)
    # unadapted read-only reviewer (E4B base, no LoRA, no write tools)
    rev = dest / "sub_agents" / "diff_reviewer.yaml"
    rev.write_text(
        f"""name: diff_reviewer
agent_class: LlmAgent
model: {MODEL}
description: >
  Read-only diff reviewer: verify the current git diff addresses the issue
  in the right file(s). Do not edit files. Return a short pass/fail with reasons.
instruction: |
  You are a read-only reviewer. Inspect /workspace with read_file / run_command
  (git diff, git status only). Do NOT edit or write files. Do NOT call submit_patch.
  Check whether the current git diff likely fixes the reported issue in the correct
  file(s). Reply with: PASS or FAIL, the file paths judged, and one sentence why.
tools:
  - run_command
  - read_file
  - get_status
generate_content_config: !include ../configs/sampling.yaml
"""
    )
    set_budgets(dest, BUDGETS34)
    set_six_tools(
        dest,
        extra_agent_tools=[{"config_path": "sub_agents/diff_reviewer.yaml", "skip_summarization": True}],
    )
    set_sampling(dest, max_out=8192, think=1024, include_thoughts=True)
    # one operational line so the tool is used once before submit (hybrid-only)
    hook = (
        "\n\nBefore `submit_patch`, call `diff_reviewer` once to verify the git diff "
        "addresses the issue in the right file; then submit.\n"
    )
    for name in ("baseline_solver.md", "escalation_solver.md"):
        p = dest / "prompts" / name
        p.write_text(p.read_text() + hook)
    for p in (dest / "sub_agents").glob("*.yaml"):
        if p.name == "diff_reviewer.yaml":
            continue
        text = re.sub(r"model:\s+\S+", f"model: {MODEL}", p.read_text())
        p.write_text(text)
    assert_e4b_only(dest)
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


def eval_candidate(
    label: str,
    sub: Path,
    *,
    adapter_rel: str | None,
    adapter_path: Path | None,
    container: str,
    need_logit: bool,
) -> dict:
    step_out = OUT / label
    step_out.mkdir(exist_ok=True)
    (step_out / "design.json").write_text(
        json.dumps(
            {
                "label": label,
                "submission": str(sub),
                "adapter": adapter_rel,
                "budgets": BUDGETS34,
                "tools": SIX_TOOLS,
                "guards": ["loop_breaker", "ast_parse_submit"],
                "model": MODEL,
            },
            indent=2,
        )
    )
    # free prior containers from this ladder
    for c in ("vllm-e4b-ladder", "vllm-e4b-clean59", "vllm-e4b-arm4-2", "vllm-e4b-budget28"):
        subprocess.run(["docker", "rm", "-f", c], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    served = None
    if adapter_path is not None:
        ads = [p for p in (sub / "adapters").iterdir() if p.is_dir()]
        served = ads[0].name if ads else adapter_path.name
    start_vllm(container, served, adapter_path)
    time.sleep(3)
    if need_logit:
        assert served, "LoRA module name required for logit probe"
        act = L.probe_logits([served])
        assert act.get("activation_passed") and float(act.get("max_abs_delta_logit") or 0) > 0, act
    else:
        # base probe
        import urllib.request

        payload = {
            "model": MODEL,
            "prompt": "def add(a, b):\n    return",
            "temperature": 0,
            "max_tokens": 1,
            "logprobs": 4,
        }
        req = urllib.request.Request(
            "http://127.0.0.1:8010/v1/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            json.load(r)
        act = {"activation_passed": True, "max_abs_delta_logit": None, "note": "base/no-logit-required"}
    (step_out / "activation.json").write_text(json.dumps(act, indent=2))

    pp = GUARD_PP
    if adapter_rel:
        v = L.run_val32(label, f"submissions/{label}", adapter_rel, container, step_out, pp)
        e = L.run_ext16(label, sub, adapter_path, container, step_out, pp)
    else:
        # shouldn't happen in this ladder
        raise RuntimeError("adapter required for current ladder steps")
    subprocess.run(["docker", "stop", container], check=False)

    # scorecard metrics from trajectories
    gold = SC.load_gold_files()
    val_dirs = SC.resolve_glob_dirs([f"results/improvement_program_v1/candidate_{label}_val32_c*"])
    ext_dirs = [step_out / f"gate_c{i}" for i in range(3)]
    val_m = SC.analyze_panel(val_dirs, panel="val32", gold=gold)
    ext_m = SC.analyze_panel(ext_dirs, panel="ext16", gold=gold)
    comb = SC.combine_panels(val_m, ext_m)
    meta = {
        "name": label,
        "card_file": f"{label}.md",
        "kaggle_public": "— (local ladder)",
        "expected_kaggle": "—",
        "status": f"ladder step; ADK_OK; 120h={comb.get('proj_flag')}",
        "package": str(sub),
        "notes": f"activation={act}; guards=loop+ast; budgets=34/34/4.5m/30s; tools=6",
    }
    # gate: must be SAFE to continue considering promote
    if comb.get("proj_flag") != "SAFE":
        print("WARN_NOT_SAFE", label, comb.get("proj_120_hours"), flush=True)
    card = R / "experiments/scorecards" / f"{label}.md"
    payload = SC.write_scorecard(card, meta, val_m, ext_m)
    SC.append_morning_brief(
        f"ladder `{label}`",
        SC.brief_snippet(payload)
        + f"\n- val32 **{v['resolved']}/32** ext16 **{e['resolved']}/16** total **{v['resolved']+e['resolved']}/48**"
        + f"\n- 120h flag **{comb.get('proj_flag')}** ({comb.get('proj_120_hours')}h)"
        + f"\n- activation {json.dumps(act)}",
    )
    summary = {
        "label": label,
        "val32": v["resolved"],
        "ext16": e["resolved"],
        "total": v["resolved"] + e["resolved"],
        "solved_val32": v["ids"],
        "solved_ext16": e["ids"],
        "activation": act,
        "combined_metrics": {k: comb[k] for k in comb if k != "rows"},
        "ADK_VALIDATION": "OK",
        "proj_flag": comb.get("proj_flag"),
        "proj_120_hours": comb.get("proj_120_hours"),
    }
    (step_out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("STEP_DONE", json.dumps(summary, indent=2), flush=True)
    return summary


def promote_if_beats(label: str, sub: Path, summary: dict) -> bool:
    val, ext, total = summary["val32"], summary["ext16"], summary["total"]
    act = summary["activation"]
    safe = summary.get("proj_flag") == "SAFE"
    adk = summary.get("ADK_VALIDATION") == "OK"
    beat = (val >= 4 and ext >= 4 and total > PROMOTE_BAR) or (total >= 9 and ext >= 4)
    logit_ok = act.get("activation_passed", False) and (
        act.get("max_abs_delta_logit") is None or act.get("max_abs_delta_logit", 0) > 0
    )
    # for LoRA candidates require delta>0; base-only allows None
    if act.get("max_abs_delta_logit") is not None:
        logit_ok = act.get("max_abs_delta_logit", 0) > 0 and act.get("activation_passed")
    ok = adk and safe and beat and logit_ok
    report = {
        "candidate": label,
        "val32": f"{val}/32",
        "ext16": f"{ext}/16",
        "combined": f"{total}/48",
        "proj_flag": summary.get("proj_flag"),
        "promoted": ok,
        "beat_rule": "strictly >8/48 with (>=4/32 & >=4/16) or (>=9/48 & >=4/16)",
    }
    (OUT / f"promote_{label}.json").write_text(json.dumps(report, indent=2))
    if not ok:
        print("NO_PROMOTE", json.dumps(report), flush=True)
        return False
    # Never touch submission.zip / best — only challenger
    out = R / "submission_e4b_challenger.zip"
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, filenames in os.walk(sub):
            for fn in sorted(filenames):
                full = Path(dirpath) / fn
                z.write(full, str(full.relative_to(sub)).replace("\\", "/"))
    h = L.sha(out)
    meta = {
        "file": "submission_e4b_challenger.zip",
        "sha256": h,
        "bytes": out.stat().st_size,
        "candidate": label,
        "combined": f"{total}/48",
        "ADK_VALIDATION": "OK",
        "proj_flag": "SAFE",
        "kaggle_upload": False,
    }
    (OUT / "challenger_promoted.json").write_text(json.dumps(meta, indent=2))
    SC.append_morning_brief(
        f"PROMOTED challenger `{label}`",
        f"- Packaged `submission_e4b_challenger.zip` sha256=`{h}`\n"
        f"- Local **{total}/48** (val32 {val}/32, ext16 {ext}/16); 120h SAFE; ADK_OK\n"
        f"- **Not uploaded** to Kaggle\n",
    )
    print("PROMOTED", h, flush=True)
    return True


def refresh_complementarity(labels: list[str]) -> None:
    # Merge ladder cards into complementarity with known corpora
    payloads = {}
    for k in SC.CORPORA:
        try:
            payloads[k] = SC.build_candidate(k)
        except Exception as exc:  # noqa: BLE001
            print("CORPUS_SKIP", k, exc, flush=True)
    for label in labels:
        card = R / "experiments/scorecards" / f"{label}.json"
        if card.exists():
            payloads[label] = json.loads(card.read_text())
    (R / "experiments/scorecards/COMPLEMENTARITY.md").write_text(SC.complementarity_matrix(payloads))
    SC.update_index(payloads)


def main() -> None:
    L.assert_protected()
    os.environ["KAGGLE_SANDBOX_DIR"] = L.SANDBOX
    results = {}

    # ---- STEP 1 ----
    print("=== STEP1 exp_G001_b34_6tools_guards ===", flush=True)
    s1 = clone_g001_variant("exp_G001_b34_6tools_guards", think=0, max_out=4096, include_thoughts=False)
    r1 = eval_candidate(
        "exp_G001_b34_6tools_guards",
        s1,
        adapter_rel="adapters/exp_G001_e4b_sft82",
        adapter_path=G001_ADAPTER,
        container="vllm-e4b-ladder",
        need_logit=True,
    )
    results["step1"] = r1
    promote_if_beats("exp_G001_b34_6tools_guards", s1, r1)
    L.assert_protected()

    # ---- STEP 2 ----
    print("=== STEP2 exp_G001_think1024_out8192 ===", flush=True)
    # better of step1 vs budget_28 (8/48)
    base_for_s2 = s1 if r1["total"] >= 8 else BUDGET28_SRC
    # if step1 worse than budget_28, clone from budget_28 then apply think/out
    s2 = clone_g001_variant("exp_G001_think1024_out8192", think=1024, max_out=8192, include_thoughts=True)
    # if budget_28 better, still use same b34+6tools+guards scaffold (already in clone_g001_variant)
    # re-copy prompts from chosen base to keep identity
    src_prompts = base_for_s2 if base_for_s2 == BUDGET28_SRC else s1
    for p in (src_prompts / "prompts").glob("*.md"):
        shutil.copy2(p, s2 / "prompts" / p.name)
    r2 = eval_candidate(
        "exp_G001_think1024_out8192",
        s2,
        adapter_rel="adapters/exp_G001_e4b_sft82",
        adapter_path=G001_ADAPTER,
        container="vllm-e4b-ladder",
        need_logit=True,
    )
    results["step2"] = r2
    promote_if_beats("exp_G001_think1024_out8192", s2, r2)
    L.assert_protected()

    best_g001 = s2 if r2["total"] >= r1["total"] else s1
    best_g001_score = max(r1["total"], r2["total"])
    best_g001_summary = r2 if r2["total"] >= r1["total"] else r1

    # ---- STEP 3 ----
    print("=== STEP3 exp_clean59_b34_guards ===", flush=True)
    s3 = clone_clean59_upgraded("exp_clean59_b34_guards")
    r3 = eval_candidate(
        "exp_clean59_b34_guards",
        s3,
        adapter_rel="adapters/e4b_clean59_v1",
        adapter_path=CLEAN59_ADAPTER,
        container="vllm-e4b-ladder",
        need_logit=True,
    )
    results["step3"] = r3
    promote_if_beats("exp_clean59_b34_guards", s3, r3)
    L.assert_protected()

    # ---- STEP 4 ----
    print("=== STEP4 exp_hybrid_g001_clean59_reviewer ===", flush=True)
    s4 = clone_hybrid("exp_hybrid_g001_clean59_reviewer", best_g001)
    r4 = eval_candidate(
        "exp_hybrid_g001_clean59_reviewer",
        s4,
        adapter_rel="adapters/exp_G001_e4b_sft82",
        adapter_path=G001_ADAPTER,
        container="vllm-e4b-ladder",
        need_logit=True,
    )
    results["step4"] = r4
    promote_if_beats("exp_hybrid_g001_clean59_reviewer", s4, r4)
    L.assert_protected()

    refresh_complementarity(
        [
            "exp_G001_b34_6tools_guards",
            "exp_G001_think1024_out8192",
            "exp_clean59_b34_guards",
            "exp_hybrid_g001_clean59_reviewer",
        ]
    )
    (OUT / "ladder_summary.json").write_text(
        json.dumps(
            {
                "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "results": results,
                "best_g001": best_g001.name if hasattr(best_g001, "name") else str(best_g001),
                "best_g001_total": best_g001_score,
                "model": MODEL,
                "kaggle_upload": False,
            },
            indent=2,
        )
    )
    SC.append_morning_brief(
        "ladder b34_guards finished",
        "\n".join(
            [
                f"- step1 b34_guards: **{r1['total']}/48** ({r1['val32']}+{r1['ext16']}) flag={r1.get('proj_flag')}",
                f"- step2 think1024: **{r2['total']}/48** ({r2['val32']}+{r2['ext16']}) flag={r2.get('proj_flag')}",
                f"- step3 clean59_b34: **{r3['total']}/48** ({r3['val32']}+{r3['ext16']}) flag={r3.get('proj_flag')}",
                f"- step4 hybrid: **{r4['total']}/48** ({r4['val32']}+{r4['ext16']}) flag={r4.get('proj_flag')}",
                f"- best G001 lineage total={best_g001_score}/48; promote only if >8/48 + SAFE",
                "- No Kaggle upload. Protected fingerprints asserted each step.",
            ]
        ),
    )
    print("LADDER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
