"""G001 sampler submission: untouched prompts, T=0.75, Kaggle budgets."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import yaml
from adk_submission import validate_directory

R = Path.cwd()
SRC = R / "submissions/exp_G001_sft82"
DST = R / "submissions/exp_G001_pass6_crossrepo"
BUDGETS = {
    "max_time_minutes": 3.0,
    "max_tool_calls": 24,
    "max_turns": 24,
    "timeout_seconds": 30,
}


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST)
    bundle = DST / "adapters" / "exp_G001_e4b_sft82"
    bundle.mkdir(parents=True, exist_ok=True)
    ad = R / "adapters/exp_G001_e4b_sft82"
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(ad / f, bundle / f)
    for p in (DST / "configs").glob("sampling*.yaml"):
        d = yaml.safe_load(p.read_text())
        d["temperature"] = 0.75
        d["top_p"] = 0.95
        p.write_text(yaml.safe_dump(d, sort_keys=False))
    cfg = yaml.safe_load((DST / "eval_config.yaml").read_text())
    cfg["evaluation"] = dict(BUDGETS)
    (DST / "eval_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    # prompts untouched vs G001
    assert all(p.read_bytes() == (SRC / "prompts" / p.name).read_bytes() for p in (DST / "prompts").glob("*.md"))
    validate_directory(DST)
    print("ADK_VALIDATION=OK", DST, flush=True)
    print("prompt_baseline_sha", sha(DST / "prompts/baseline_solver.md"), flush=True)


if __name__ == "__main__":
    main()
