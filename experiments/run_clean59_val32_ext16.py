#!/usr/bin/env python3
"""Run Kaggle 0.08 clean59 through the same local /48 protocol as G001 challenger.

Bounds: 24 tools / 24 turns / 3 min / 30s. Full val32 + ext16.
Does not touch protected submission.zip / challenger / onpolicy / G001 adapters.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "experiments"))
import run_frozen_g001_ladder as L

R = Path.cwd()
OUT = R / "experiments/exp_clean59_kaggle08_local48"
OUT.mkdir(exist_ok=True)
SRC = R / "submissions/e4b_ttc_arm4_2_clean59"
ADAPTER = R / "adapters/e4b_clean59_v1"
DEST_NAME = "exp_clean59_kaggle08_local48"
BUDGETS = {"max_time_minutes": 3.0, "max_tool_calls": 24, "max_turns": 24, "timeout_seconds": 30}
os.environ["KAGGLE_SANDBOX_DIR"] = L.SANDBOX


def build() -> Path:
    import re
    import yaml
    from adk_submission import validate_directory

    dest = R / "submissions" / DEST_NAME
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(SRC, dest, ignore=shutil.ignore_patterns("adapters"))
    # Bundle frozen clean59 adapter into submission (do not modify adapters/e4b_clean59_v1 in place beyond read)
    bundle = dest / "adapters" / "e4b_clean59_v1"
    bundle.mkdir(parents=True)
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(ADAPTER / f, bundle / f)
    cfg = json.loads((bundle / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = "gemma-4-e4b-it-qat-w4a16-ct"
    (bundle / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for p in (dest / "sub_agents").glob("*.yaml"):
        text = re.sub(r"adapter:\s+\S+", "adapter: e4b_clean59_v1", p.read_text())
        p.write_text(text)
    ec = yaml.safe_load((dest / "eval_config.yaml").read_text())
    ec["evaluation"] = dict(BUDGETS)
    (dest / "eval_config.yaml").write_text(yaml.safe_dump(ec, sort_keys=False))
    for p in (dest / "configs").glob("sampling*.yaml"):
        d = yaml.safe_load(p.read_text())
        d["temperature"] = 0.0
        d["top_p"] = 0.95
        p.write_text(yaml.safe_dump(d, sort_keys=False))
    # Prompts unchanged vs clean59 source
    for p in (dest / "prompts").glob("*.md"):
        assert p.read_bytes() == (SRC / "prompts" / p.name).read_bytes(), p.name
    validate_directory(dest)
    print("ADK_VALIDATION=OK", DEST_NAME, flush=True)
    (OUT / "design.json").write_text(
        json.dumps(
            {
                "source_submission": str(SRC),
                "adapter": "e4b_clean59_v1",
                "kaggle_note": "0.08 public score submission lineage (arm4 clean59)",
                "protocol": "same as G001 challenger local 7/48: val32+ext16, 24/24/3min/30s",
                "budgets": BUDGETS,
            },
            indent=2,
        )
    )
    return dest


def main() -> None:
    L.assert_protected()
    sub = build()
    # Free any leftover vLLM
    subprocess.run(["docker", "rm", "-f", "vllm-e4b-budget28", "vllm-e4b-g005-asym", "vllm-e4b-clean59"], check=False)
    c = L.start_vllm_single("vllm-e4b-clean59", "e4b_clean59_v1", ADAPTER)
    import time

    time.sleep(5)
    act = L.probe_logits(["e4b_clean59_v1"])
    (OUT / "activation.json").write_text(json.dumps(act, indent=2))
    v = L.run_val32(
        DEST_NAME,
        f"submissions/{DEST_NAME}",
        "adapters/e4b_clean59_v1",
        c,
        OUT,
        pythonpath=None,
    )
    e = L.run_ext16(DEST_NAME, sub, ADAPTER, c, OUT, pythonpath=None)
    subprocess.run(["docker", "stop", c], check=False)
    m = L.parse_metrics(v["text"])
    summary = {
        "candidate": DEST_NAME,
        "val32": f"{v['resolved']}/32",
        "ext16": f"{e['resolved']}/16",
        "combined": f"{v['resolved']+e['resolved']}/48",
        "g001_baseline": "7/48",
        "budget28_note": "compare after budget28 finishes",
        "right_file": m["rf"],
        "nonempty": m["ne"],
        "avg_tools": m["tools"],
        "solved_val32": v["ids"],
        "solved_ext16": e["ids"],
        "activation": act,
        "ADK_VALIDATION": "OK",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("CLEAN59_LOCAL48", json.dumps(summary, indent=2), flush=True)
    # Journal
    from datetime import datetime, timezone

    entry = f"""

## {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} — clean59 Kaggle-0.08 local /48

- Same protocol as submitted G001 challenger (24/24/3min/30s, val32+ext16)
- Source: `submissions/e4b_ttc_arm4_2_clean59` + frozen `adapters/e4b_clean59_v1`
- **val32 {v['resolved']}/32** | **ext16 {e['resolved']}/16** | **combined {v['resolved']+e['resolved']}/48**
- Solved val32: {v['ids']}
- Solved ext16: {e['ids']}
- vs G001 local baseline **7/48**
"""
    jp = R / "SANDBOX_JOURNAL.md"
    jp.write_text(jp.read_text() + entry)
    # Full-schema scorecard + MORNING_BRIEF (CPU). Safe if auto_update poller also fires.
    try:
        sys.path.insert(0, str(R / "experiments/scorecards"))
        import auto_update_on_completion as AU  # noqa: WPS001

        st = AU.load_state()
        st.setdefault("done", {}).pop("clean59", None)
        AU.maybe_update("clean59", OUT / "summary.json", st)
    except Exception as exc:  # noqa: BLE001
        print("SCORECARD_UPDATE_WARN", exc, flush=True)
    L.assert_protected()
    # Promote only if beats 7/48 under the gate
    L.maybe_promote(DEST_NAME, sub, v["resolved"], e["resolved"], act)


if __name__ == "__main__":
    main()
