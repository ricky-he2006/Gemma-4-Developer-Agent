#!/usr/bin/env python3
"""Resume frozen ladder after syntax_guard completed (7/48 tie). Runs budget_28 + asymmetric dual."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

# Reuse helpers from the main ladder module.
sys.path.insert(0, str(Path.cwd() / "experiments"))
import run_frozen_g001_ladder as L

R = Path.cwd()
os.environ["KAGGLE_SANDBOX_DIR"] = L.SANDBOX


def main() -> None:
    L.assert_protected()
    results = []

    # Step1 already done
    out1 = R / "experiments/exp_G001_tool_syntax_guard"
    v1_txt = (out1 / "score_val32.txt").read_text()
    e1_txt = (out1 / "score_gate16.txt").read_text()
    import re

    v1 = int(re.search(r"resolved=(\d+)/32", v1_txt).group(1))
    e1 = int(e1_txt.strip().splitlines()[0].split("/")[0])
    act1 = json.loads((out1 / "activation.json").read_text())
    m1 = L.parse_metrics(v1_txt)
    ids1 = []
    m = re.search(r"RESOLVED:\s*(\[.*\])", v1_txt)
    if m:
        ids1 = json.loads(m.group(1).replace("'", '"'))
    results.append({
        "Candidate": "G001_tool_syntax_guard",
        "val32": f"{v1}/32", "ext16": f"{e1}/16", "Combined": f"{v1+e1}/48",
        "Right File %": m1["rf"], "Non-Empty %": m1["ne"], "Avg Tools": m1["tools"],
        "Gate Status": f"ADK_OK Δ={act1['max_abs_delta_logit']}",
        "Solved IDs": ", ".join(ids1) if ids1 else "—",
    })
    use_guard = (v1 + e1) >= 7
    print("RESUME_FROM_BUDGET28", {"syntax_guard": f"{v1}+{e1}", "use_guard": use_guard}, flush=True)

    # ---- budget 28 ----
    out2 = R / "experiments/exp_G001_budget_28"
    out2.mkdir(exist_ok=True)
    budgets28 = {"max_time_minutes": 3.5, "max_tool_calls": 28, "max_turns": 28, "timeout_seconds": 30}
    sub2 = L.clone_g001("exp_G001_budget_28", budgets28)
    pp2 = str(out1) if use_guard else None
    (out2 / "design.json").write_text(json.dumps({"syntax_guard": use_guard, "budgets": budgets28}, indent=2))
    subprocess.run(["docker", "rm", "-f", "vllm-e4b-budget28", "vllm-e4b-syntax-guard"], check=False)
    c2 = L.start_vllm_single("vllm-e4b-budget28", "exp_G001_e4b_sft82", L.G001_ADAPTER)
    # Wait a bit for LoRA settle
    import time
    time.sleep(5)
    act2 = L.probe_logits(["exp_G001_e4b_sft82"])
    (out2 / "activation.json").write_text(json.dumps(act2, indent=2))
    v2 = L.run_val32("exp_G001_budget_28", "submissions/exp_G001_budget_28", "adapters/exp_G001_e4b_sft82", c2, out2, pp2)
    e2 = L.run_ext16("exp_G001_budget_28", sub2, L.G001_ADAPTER, c2, out2, pp2)
    subprocess.run(["docker", "stop", c2], check=False)
    m2 = L.parse_metrics(v2["text"])
    results.append({
        "Candidate": "G001_budget_28" + ("+syntax" if use_guard else ""),
        "val32": f"{v2['resolved']}/32", "ext16": f"{e2['resolved']}/16",
        "Combined": f"{v2['resolved']+e2['resolved']}/48",
        "Right File %": m2["rf"], "Non-Empty %": m2["ne"], "Avg Tools": m2["tools"],
        "Gate Status": f"ADK_OK Δ={act2['max_abs_delta_logit']}; guard={use_guard}",
        "Solved IDs": ", ".join(v2["ids"]) if v2["ids"] else "—",
    })
    L.maybe_promote("exp_G001_budget_28", sub2, v2["resolved"], e2["resolved"], act2)

    # ---- asymmetric dual ----
    out3 = R / "experiments/exp_G005_asymmetric_dual"
    out3.mkdir(exist_ok=True)
    sub3 = L.build_asymmetric()
    pp3 = str(out3)
    c3 = L.start_vllm_dual(
        "vllm-e4b-g005-asym",
        {"exp_G001_e4b_sft82": L.G001_ADAPTER, "e4b_onpolicy_v2": L.ONPOLICY},
        stage1="exp_G001_e4b_sft82",
    )
    time.sleep(5)
    act3 = L.probe_logits(["exp_G001_e4b_sft82", "e4b_onpolicy_v2"])
    (out3 / "activation.json").write_text(json.dumps(act3, indent=2))
    v3 = L.run_val32("exp_G005_asymmetric_dual", "submissions/exp_G005_asymmetric_dual", "adapters/exp_G001_e4b_sft82", c3, out3, pp3)
    e3 = L.run_ext16("exp_G005_asymmetric_dual", sub3, L.G001_ADAPTER, c3, out3, pp3)
    subprocess.run(["docker", "stop", c3], check=False)
    m3 = L.parse_metrics(v3["text"])
    results.append({
        "Candidate": "G005_asymmetric_dual",
        "val32": f"{v3['resolved']}/32", "ext16": f"{e3['resolved']}/16",
        "Combined": f"{v3['resolved']+e3['resolved']}/48",
        "Right File %": m3["rf"], "Non-Empty %": m3["ne"], "Avg Tools": m3["tools"],
        "Gate Status": f"ADK_OK Δ={act3['max_abs_delta_logit']}",
        "Solved IDs": ", ".join(v3["ids"]) if v3["ids"] else "—",
    })
    L.maybe_promote("exp_G005_asymmetric_dual", sub3, v3["resolved"], e3["resolved"], act3)

    # Write brief via shared main tail logic
    import datetime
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
        + f"\n\n## {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} — Frozen G001 ladder (resumed)\n\n"
        + brief
        + "\n"
    )
    (R / "experiments/frozen_g001_ladder_results.json").write_text(json.dumps(results, indent=2))
    print(brief, flush=True)
    L.assert_protected()


if __name__ == "__main__":
    main()
