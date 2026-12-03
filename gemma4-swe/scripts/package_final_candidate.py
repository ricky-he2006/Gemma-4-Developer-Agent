#!/usr/bin/env python3
"""Create and validate a fresh fallback submission package from an evaluated checkpoint."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
PIPE = ROOT / "gemma4-swe"
IMPROVEMENT = PIPE / "data/improvement_program_v1"
CHECKPOINT = ROOT / "results/improvement_program_v1/checkpoints/candidate_C_committed_ea90_pointer"
SOURCE = ROOT / "submissions/submission_lora_v3"
HELDOUT_RUN = ROOT / "results/improvement_program_v1/final_clean_heldout_candidate_C_20261113T043900Z_7141ef63"
EXPECTED = {
    "adapter_sha256": "addd2e593112725d2b212f6d9fc8bb341fcaad8b009f5859a18cc55042f4427e",
    "prompt_sha256": "2be4cd43200c2d250bdaa1493280f467c88cb8730e0510dde6dd181b22340823",
    "agent_config_sha256": "204a988536affa254e24b7f23c09a9ad419b4bf003ff199853f3ae967e186412",
    "sampling_config_sha256": "37cb84172ef5e5bb950c98d768aa0b46c9ea1e31cd1e4921098b00252fd2b7a0",
    "evaluation_config_sha256": "17405614cbb32329706282fb073ccf794890191220334630cdd3e9b773788f4f",
}
EXPECTED_MEMBERS = {
    "agent.yaml", "prompts/system.md", "configs/sampling.yaml", "eval_config.yaml",
    "adapters/swe_lora/adapter_config.json", "adapters/swe_lora/adapter_model.safetensors",
}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads((HELDOUT_RUN / "manifest.pre_run.json").read_text())
    finalized = json.loads((HELDOUT_RUN / "run_result.finalized.json").read_text())
    rows_path = HELDOUT_RUN / "results/task_results.jsonl"
    rows = [json.loads(x) for x in rows_path.read_text().splitlines() if x.strip()]
    if manifest.get("pre_run") is not True or manifest.get("split") != "CLEAN_FINAL_HELDOUT":
        raise SystemExit("refusing to package: selected candidate lacks the final-gate manifest")
    if len(rows) != 6 or len(manifest.get("task_ids", [])) != 6:
        raise SystemExit("refusing to package: final clean-six evaluation is incomplete")
    if finalized.get("exact_patch_linked_tasks") != 6:
        raise SystemExit("refusing to package: all clean-six patches are not attempt-linked")
    if manifest.get("adapter_sha256") != EXPECTED["adapter_sha256"]:
        raise SystemExit("final-gate checkpoint differs from the chosen candidate")
    if any(r.get("checkpoint_sha256") != EXPECTED["adapter_sha256"] or
           r.get("snapshot_sha256") != manifest["task_snapshots"][r["instance_id"]]["sha256"] or
           r.get("attempt_id") != f"{manifest['experiment_id']}:{r['instance_id']}:1" or
           r.get("patch_evaluator_same_call") is not True for r in rows):
        raise SystemExit("clean-six results do not bind to the exact candidate attempt/patch")

    source_files = {
        "agent.yaml": SOURCE / "agent.yaml",
        "prompts/system.md": SOURCE / "prompts/system.md",
        "configs/sampling.yaml": SOURCE / "configs/sampling.yaml",
        "eval_config.yaml": SOURCE / "eval_config.yaml",
    }
    for rel, path in source_files.items():
        if not path.is_file() or path.is_symlink():
            raise SystemExit(f"missing or symlinked source config: {rel}")
    config_hashes = {
        "prompt_sha256": sha(source_files["prompts/system.md"]),
        "agent_config_sha256": sha(source_files["agent.yaml"]),
        "sampling_config_sha256": sha(source_files["configs/sampling.yaml"]),
        "evaluation_config_sha256": sha(source_files["eval_config.yaml"]),
    }
    for key, expected_hash in config_hashes.items():
        if manifest.get(key) != expected_hash or expected_hash != EXPECTED[key]:
            raise SystemExit(f"final configuration mismatch for {key}")

    root = ROOT / "submissions/final_target_030_candidate_C_fallback_v1"
    archive = ROOT / "submissions/final_target_030_candidate_C_fallback_v1.zip"
    if root.exists() or archive.exists():
        raise SystemExit("refusing to overwrite an existing final package")
    root.mkdir(parents=True)
    for rel, src in source_files.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)

    adapter_dir = root / "adapters/swe_lora"
    adapter_dir.mkdir(parents=True)
    shutil.copy2(CHECKPOINT / "adapter_model.safetensors", adapter_dir / "adapter_model.safetensors")
    adapter_cfg = json.loads((CHECKPOINT / "adapter_config.json").read_text())
    original_cfg = json.loads((CHECKPOINT / "adapter_config.json").read_text())
    # The candidate identity is unchanged; only its non-portable training-machine path is normalized.
    adapter_cfg["base_model_name_or_path"] = "gemma-4-31b-it-qat-w4a16-ct"
    (adapter_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n")
    if {k: v for k, v in adapter_cfg.items() if k != "base_model_name_or_path"} != {
        k: v for k, v in original_cfg.items() if k != "base_model_name_or_path"
    }:
        raise SystemExit("adapter config normalization altered settings beyond the local base-model path")

    package_adapter_sha = sha(adapter_dir / "adapter_model.safetensors")
    if package_adapter_sha != EXPECTED["adapter_sha256"]:
        raise SystemExit("packaged adapter weights differ from the evaluated checkpoint")
    # Check local weight structure and non-zero LoRA content; this file has already been loaded by vLLM.
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt") as sf:
        keys = list(sf.keys())
        lora_keys = [k for k in keys if "lora" in k.lower()]
        if not lora_keys or not any(float(sf.get_tensor(k).abs().sum().item()) > 0 for k in lora_keys):
            raise SystemExit("adapter has no non-zero LoRA tensors")

    text_files = [root / "agent.yaml", root / "prompts/system.md", root / "configs/sampling.yaml",
                  root / "eval_config.yaml", adapter_dir / "adapter_config.json"]
    all_text = "\n".join(p.read_text(errors="replace") for p in text_files)
    if re.search(r"/home/[A-Za-z0-9_.-]+/", all_text):
        raise SystemExit("submission contains an absolute developer-machine path")
    if re.search(r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*['\"]?[A-Za-z0-9_./+=-]{24,}", all_text):
        raise SystemExit("submission text appears to contain a secret")
    if any(p.is_symlink() for p in root.rglob("*")):
        raise SystemExit("submission contains a symlink")

    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        if names != EXPECTED_MEMBERS:
            raise SystemExit(f"unexpected ZIP contents: {sorted(names)}")
        if z.testzip() is not None:
            raise SystemExit("ZIP integrity check failed")
        zip_adapter_hash = sha_bytes(z.read("adapters/swe_lora/adapter_model.safetensors"))
        if zip_adapter_hash != EXPECTED["adapter_sha256"]:
            raise SystemExit("ZIP adapter hash differs from evaluated checkpoint")
        zipped = {name: sha_bytes(z.read(name)) for name in names if not name.endswith(".safetensors")}
    if zipped["agent.yaml"] != EXPECTED["agent_config_sha256"] or \
       zipped["prompts/system.md"] != EXPECTED["prompt_sha256"] or \
       zipped["configs/sampling.yaml"] != EXPECTED["sampling_config_sha256"] or \
       zipped["eval_config.yaml"] != EXPECTED["evaluation_config_sha256"]:
        raise SystemExit("ZIP submission config hashes do not match the evaluated candidate")

    validation = {
        "submission_zip": str(archive.relative_to(ROOT)),
        "submission_directory": str(root.relative_to(ROOT)),
        "zip_sha256": sha(archive), "zip_bytes": archive.stat().st_size,
        "members": sorted(names), "zip_integrity": "PASS",
        "adapter_sha256": zip_adapter_hash, "adapter_config_sha256_in_zip": sha(adapter_dir / "adapter_config.json"),
        "adapter_config_normalization": "base_model_name_or_path set to the competition base model ID; all other settings byte-equivalent as JSON values",
        "prompt_sha256": zipped["prompts/system.md"], "agent_config_sha256": zipped["agent.yaml"],
        "sampling_config_sha256": zipped["configs/sampling.yaml"],
        "evaluation_config_sha256": zipped["eval_config.yaml"],
        "final_gate_experiment_id": manifest["experiment_id"],
        "final_gate_passes": sum(bool(r["resolved"]) for r in rows),
        "heldout_tasks": manifest["task_ids"],
        "developer_paths_or_secrets": "none detected",
        "symlinks": "none",
        "adapter_load_evidence": "same exact weight hash was mounted and loaded by the evaluated vLLM service",
        "readiness": "NOT READY TO SUBMIT: clean six-task final gate was 0/6",
    }
    out = IMPROVEMENT / "final_submission_validation.json"
    out.write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
