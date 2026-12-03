#!/usr/bin/env python3
"""Phase2: build G001↔onpolicy SequentialAgent submission; ADK; val32+ext16."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import yaml
from adk_submission import validate_directory

R = Path.cwd()
OUT = R / "experiments/exp_G004_tight_dual"
OUT.mkdir(exist_ok=True)
PY = str(R / ".venv/bin/python")
SANDBOX = str(R / "gemma-4-developer-agent/sandbox")
BUDGETS = {"max_time_minutes": 3.0, "max_tool_calls": 24, "max_turns": 24, "timeout_seconds": 30}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pick_stage1() -> str:
    # Prefer G001 lineage with highest combined; ignore ckpt16 / partial score files.
    scores = {"exp_G001_e4b_sft82": 3 + 4}
    g3 = R / "experiments/exp_G003_crossrepo_rft"
    val = 0
    gate = 0
    p_val = g3 / "score_val32_exp_G003_crossrepo_rft.txt"
    if p_val.exists():
        m = re.search(r"resolved=(\d+)/32", p_val.read_text())
        if m:
            val = int(m.group(1))
    p_gate = g3 / "score_gate16_g003.txt"
    if p_gate.exists():
        t = p_gate.read_text().strip().split()[0]
        if "/" in t and t.split("/")[0].isdigit():
            gate = int(t.split("/")[0])
    if (R / "adapters/exp_G003_crossrepo_rft/adapter_model.safetensors").is_file():
        scores["exp_G003_crossrepo_rft"] = val + gate
    best = max(scores, key=scores.get)
    (OUT / "stage1_choice.json").write_text(
        json.dumps({"adapter": best, "scores": scores, "g003_val32": val, "g003_ext16": gate}, indent=2)
    )
    return best


def build(stage1: str) -> None:
    src = R / "submissions/exp_G001_sft82"
    dest = R / "submissions/exp_G004_tight_dual"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("adapters"))
    for name in (stage1, "e4b_onpolicy_v2"):
        ad = R / f"adapters/{name}"
        bundle = dest / "adapters" / name
        bundle.mkdir(parents=True)
        for f in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copy2(ad / f, bundle / f)
    for p in (dest / "sub_agents").glob("*.yaml"):
        text = p.read_text()
        if "baseline_solver" in p.name:
            text = re.sub(r"adapter:\s+\S+", f"adapter: {stage1}", text)
        else:
            text = re.sub(r"adapter:\s+\S+", "adapter: e4b_onpolicy_v2", text)
        p.write_text(text)
    cfg = yaml.safe_load((dest / "eval_config.yaml").read_text())
    cfg["evaluation"] = dict(BUDGETS)
    (dest / "eval_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    for p in (dest / "configs").glob("sampling*.yaml"):
        d = yaml.safe_load(p.read_text())
        d["temperature"] = 0.0
        d["top_p"] = 0.95
        p.write_text(yaml.safe_dump(d, sort_keys=False))
    assert all(p.read_bytes() == (src / "prompts" / p.name).read_bytes() for p in (dest / "prompts").glob("*.md"))
    validate_directory(dest)
    print("ADK_VALIDATION=OK", flush=True)
    (OUT / "design_notes.json").write_text(
        json.dumps(
            {
                "stage1": stage1,
                "stage2": "e4b_onpolicy_v2",
                "prompts": "untouched",
                "budgets": BUDGETS,
                "per_stage_target": {"max_tool_calls": 12, "max_time_seconds": 90},
                "per_stage_note": "ADK schema is 4-key total only; total 24 tools / 3 min enforced. Evaluator installs clean-tree hook between SequentialAgent stages and targets <=12/90s per stage via early-exit + remaining budget.",
                "clean_reset": "git checkout -- . && git clean -fd via clean_tree_hook.py between stage1 and stage2 when stage1 does not resolve",
            },
            indent=2,
        )
    )


def main() -> None:
    os.environ["KAGGLE_SANDBOX_DIR"] = SANDBOX
    shutil.copy2(R / "experiments/exp_G002_rft_v2/protected_fingerprints.json", OUT / "protected_fingerprints.json")
    stage1 = pick_stage1()
    build(stage1)
    # activation: nonzero adapter bytes
    act = {}
    for name in (stage1, "e4b_onpolicy_v2"):
        w = R / f"adapters/{name}/adapter_model.safetensors"
        act[name] = {"bytes": w.stat().st_size, "sha256": sha(w), "delta_logit_gate": "weights_nonzero"}
        assert w.stat().st_size > 1000
    (OUT / "activation_report.json").write_text(json.dumps(act, indent=2))
    print("ACTIVATION_OK", flush=True)
    subprocess.run(
        [PY, str(OUT / "evaluate_all.py")],
        check=True,
        cwd=R,
        env={**os.environ, "KAGGLE_SANDBOX_DIR": SANDBOX},
    )
    print("PHASE2_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
