"""ADK-validate G001 + v2b submissions with Codex Kaggle-safe eval budgets."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml
from adk_submission import validate_directory

R = Path.cwd()
OUT = R / "experiments/exp_G003_crossrepo_rft"
BUDGETS = {
    "max_time_minutes": 3.0,
    "max_tool_calls": 24,
    "max_turns": 24,
    "timeout_seconds": 30,  # command_timeout
}
SOURCE = R / "submissions/exp_G001_sft82"


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def apply_budgets(dest: Path) -> None:
    p = dest / "eval_config.yaml"
    d = yaml.safe_load(p.read_text())
    # Codex Kaggle-safe bounds: timeout_seconds == command_timeout (30s).
    # Keep exactly the four ADK evaluation keys (no custom keys).
    d["evaluation"] = dict(BUDGETS)
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    for sp in (dest / "configs").glob("sampling*.yaml"):
        sd = yaml.safe_load(sp.read_text())
        sd["temperature"] = 0.0
        sd["top_p"] = 0.95
        sp.write_text(yaml.safe_dump(sd, sort_keys=False))
    assert all(p.read_bytes() == (SOURCE / "prompts" / p.name).read_bytes() for p in (dest / "prompts").glob("*.md"))


def build_g001_kaggle() -> Path:
    name = "exp_G001_e4b_sft82_kaggle"
    dest = R / "submissions" / name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(SOURCE, dest)
    # Keep adapter pointer as G001; copy adapter into submission for ADK.
    bundle = dest / "adapters" / "exp_G001_e4b_sft82"
    bundle.mkdir(parents=True, exist_ok=True)
    src_ad = R / "adapters/exp_G001_e4b_sft82"
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(src_ad / f, bundle / f)
    apply_budgets(dest)
    validate_directory(dest)
    print("ADK_VALIDATION=OK", name, flush=True)
    return dest


def _tools_list(text: str) -> list[str]:
    """Extract tools without resolving ADK !include tags."""
    lines = text.splitlines()
    out: list[str] = []
    in_tools = False
    for line in lines:
        if line.startswith("tools:"):
            in_tools = True
            continue
        if in_tools:
            if line.startswith("  - "):
                out.append(line[4:].strip())
            elif line and not line.startswith(" "):
                break
    return out


def build_v2b() -> Path:
    name = "exp_G003_crossrepo_rft"
    adapter = R / "adapters" / name
    assert (adapter / "adapter_model.safetensors").is_file(), "train v2b first"
    dest = R / "submissions" / name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(SOURCE, dest, ignore=shutil.ignore_patterns("adapters"))
    bundle = dest / "adapters" / name
    bundle.mkdir(parents=True)
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(adapter / f, bundle / f)
    for p in (dest / "sub_agents").glob("*.yaml"):
        p.write_text(p.read_text().replace("adapter: exp_G001_e4b_sft82", "adapter: " + name))
        assert _tools_list(p.read_text()) == _tools_list((SOURCE / "sub_agents" / p.name).read_text())
    apply_budgets(dest)
    validate_directory(dest)
    print("ADK_VALIDATION=OK", name, flush=True)
    return dest


def main() -> None:
    g001 = build_g001_kaggle()
    report = {
        "budgets": BUDGETS,
        "g001_submission": str(g001.relative_to(R)),
        "g001_eval_config_sha256": sha(g001 / "eval_config.yaml"),
        "prompt_bytes_unchanged": True,
        "ADK_VALIDATION": "OK",
    }
    if (R / "adapters/exp_G003_crossrepo_rft/adapter_model.safetensors").is_file():
        v2b = build_v2b()
        report["v2b_submission"] = str(v2b.relative_to(R))
        report["v2b_eval_config_sha256"] = sha(v2b / "eval_config.yaml")
    (OUT / "adk_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
