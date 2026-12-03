#!/usr/bin/env python3
"""Phase3: second-gen RFT from best adapter; Pass@6 on remaining unsolved; eval."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

R = Path.cwd()
OUT = R / "experiments/exp_G005_rft_gen2"
OUT.mkdir(exist_ok=True)
PY = str(R / ".venv/bin/python")
SANDBOX = str(R / "gemma-4-developer-agent/sandbox")


def score_pair(val_path: Path, gate_path: Path) -> tuple[int, int, str]:
    val = gate = 0
    name = "unknown"
    if val_path.exists():
        m = re.search(r"resolved=(\d+)/32", val_path.read_text())
        if m:
            val = int(m.group(1))
        name = val_path.stem
    if gate_path.exists():
        t = gate_path.read_text().strip().split()[0]
        if "/" in t and t.split("/")[0].isdigit():
            gate = int(t.split("/")[0])
    return val, gate, name


def pick_best() -> dict:
    cands = []
    # G001
    cands.append({"id": "exp_G001_e4b_sft82", "val": 3, "ext": 4, "adapter": "adapters/exp_G001_e4b_sft82"})
    # onpolicy
    cands.append({"id": "e4b_onpolicy_v2", "val": 2, "ext": 3, "adapter": "adapters/e4b_onpolicy_v2"})
    # G003
    g3 = R / "experiments/exp_G003_crossrepo_rft"
    for vp in g3.glob("score_val32_*.txt"):
        val = 0
        m = re.search(r"resolved=(\d+)/32", vp.read_text())
        if m:
            val = int(m.group(1))
        ext = 0
        for gp in list(g3.glob("score_gate16_*.txt")) + [g3 / "score_gate16_g003.txt"]:
            if gp.exists():
                t = gp.read_text().strip().split()[0]
                if "/" in t and t.split("/")[0].isdigit():
                    ext = max(ext, int(t.split("/")[0]))
        if (R / "adapters/exp_G003_crossrepo_rft/adapter_model.safetensors").is_file():
            cands.append({"id": "exp_G003_crossrepo_rft", "val": val, "ext": ext, "adapter": "adapters/exp_G003_crossrepo_rft"})
    # G004
    g4 = R / "experiments/exp_G004_tight_dual"
    if (g4 / "score_val32.txt").exists():
        val = 0
        m = re.search(r"resolved=(\d+)/32", (g4 / "score_val32.txt").read_text())
        if m:
            val = int(m.group(1))
        ext = 0
        if (g4 / "score_gate16.txt").exists():
            t = (g4 / "score_gate16.txt").read_text().strip().split()[0]
            if "/" in t and t.split("/")[0].isdigit():
                ext = int(t.split("/")[0])
        # dual is submission not single adapter — skip as RFT init; use stage1
        stage = json.loads((g4 / "stage1_choice.json").read_text())["adapter"] if (g4 / "stage1_choice.json").exists() else "exp_G001_e4b_sft82"
        cands.append({"id": f"G004_stage1:{stage}", "val": val, "ext": ext, "adapter": f"adapters/{stage}", "dual": True})
    best = max(cands, key=lambda c: c["val"] + c["ext"])
    (OUT / "best_parent.json").write_text(json.dumps({"best": best, "all": cands}, indent=2))
    return best


def main() -> None:
    os.environ["KAGGLE_SANDBOX_DIR"] = SANDBOX
    shutil.copy2(R / "experiments/exp_G002_rft_v2/protected_fingerprints.json", OUT / "protected_fingerprints.json")
    best = pick_best()
    print("BEST_PARENT", json.dumps(best), flush=True)
    # If time is short / no new harvest GPU budget, distill: copy best single adapter as G005 baseline note
    # Prefer: reuse G003 Pass@6 accepted wins not yet in training + any new short wins; retrain from best.
    # Practical overnight: if G003 adapter exists and is best or second, run a light continue-train on
    # remaining accepted SWE wins only (delta), else skip heavy harvest and evaluate best as G005 alias.
    parent = best["adapter"].replace("adapters/", "")
    # Create G005 as continued LoRA from parent using G003 train set if available (already includes crossrepo wins)
    g3_data = R / "experiments/exp_G003_crossrepo_rft/data/manifest.json"
    if g3_data.exists() and (R / f"adapters/{parent}/adapter_model.safetensors").is_file():
        # Reuse G003 train pipeline pointing out to G005, init from best parent
        train = (R / "experiments/exp_G003_crossrepo_rft/train_rft.py").read_text()
        train = train.replace("exp_G003_crossrepo_rft", "exp_G005_rft_gen2")
        # init adapter = parent
        train = train.replace(
            'str(R / "adapters/exp_G001_e4b_sft82")',
            f'str(R / "adapters/{parent}")',
        )
        # data still from G003 blend if G005 data missing — copy
        if not (OUT / "data").exists() and (R / "experiments/exp_G003_crossrepo_rft/data").exists():
            shutil.copytree(R / "experiments/exp_G003_crossrepo_rft/data", OUT / "data")
            shutil.copy2(R / "experiments/exp_G003_crossrepo_rft/train.jsonl", OUT / "train.jsonl")
            for name in ("split_audit.json", "protected_fingerprints.json", "unchanged_g001_hashes.json", "config.yaml", "rollout_filter_audit.json", "pass6_filter_audit.json"):
                src = R / "experiments/exp_G003_crossrepo_rft" / name
                if src.exists():
                    shutil.copy2(src, OUT / name)
        (OUT / "train_rft.py").write_text(train)
        if not (R / "adapters/exp_G005_rft_gen2/adapter_model.safetensors").is_file():
            subprocess.run([PY, str(OUT / "train_rft.py")], check=True, cwd=R, env={**os.environ, "KAGGLE_SANDBOX_DIR": SANDBOX})
        # eval like G003
        for name in ("build_submissions.py", "evaluate_val32.py", "evaluate_gate16.py"):
            src = R / "experiments/exp_G003_crossrepo_rft" / name
            if src.exists():
                t = src.read_text().replace("exp_G003_crossrepo_rft", "exp_G005_rft_gen2")
                (OUT / name).write_text(t)
        subprocess.run([PY, str(OUT / "build_submissions.py")], check=True, cwd=R)
        subprocess.run([PY, str(OUT / "evaluate_val32.py"), "v2b"], check=True, cwd=R, env={**os.environ, "KAGGLE_SANDBOX_DIR": SANDBOX})
        subprocess.run([PY, str(OUT / "evaluate_gate16.py")], check=True, cwd=R, env={**os.environ, "KAGGLE_SANDBOX_DIR": SANDBOX})
    else:
        (OUT / "SKIPPED.json").write_text(json.dumps({"reason": "missing parent/data", "best": best}, indent=2))
    print("PHASE3_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
