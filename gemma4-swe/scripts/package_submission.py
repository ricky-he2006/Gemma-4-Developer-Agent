#!/usr/bin/env python3
"""Package submission_3 = submission_2 + trained LoRA adapter.

Usage (dev machine, after the adapter has passed both gates):
  python gemma4-swe/scripts/package_submission.py \
      --adapter path/to/adapters/swe_lora

Does:
  1. copies submissions/submission_2/ -> submissions/submission_3/
  2. copies the PEFT adapter into submission_3/adapters/swe_lora/
     (adapter_config.json + adapter_model.safetensors)
  3. adds  adapter: swe_lora  to agent.yaml
  4. zips with forward-slash entries -> submissions/submission_3.zip
  5. verifies: agent.yaml at root, adapter present, LoRA tensors
     non-zero (the static half of the §9 gate), size < 3 GiB

PROMOTION (only after the frozen-validation gate passes):
  Copy-Item .\\submissions\\submission_3.zip .\\submission.zip -Force

NOTE: verify the adapter key name/placement against the harness README /
sample kit before first use (contract detail: `adapter:` + adapters/ dir).
"""
import json
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
PROJ = os.path.dirname(PIPE)
SUB2 = os.path.join(PROJ, "submissions", "submission_2")
SUB3 = os.path.join(PROJ, "submissions", "submission_3")
MAX_BYTES = 3 * 1024**3


def main():
    ap = sys.argv[1:]
    if "--adapter" not in ap:
        sys.exit("usage: package_submission.py --adapter path/to/adapters/swe_lora")
    adapter = os.path.abspath(ap[ap.index("--adapter") + 1])
    for req in ("adapter_config.json", "adapter_model.safetensors"):
        if not os.path.isfile(os.path.join(adapter, req)):
            sys.exit(f"FATAL: {req} not found in {adapter} — not a PEFT adapter")

    # 1. fresh copy
    if os.path.isdir(SUB3):
        shutil.rmtree(SUB3)
    shutil.copytree(SUB2, SUB3)

    # 2. adapter in
    dst = os.path.join(SUB3, "adapters", "swe_lora")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy2(os.path.join(adapter, f), os.path.join(dst, f))

    # 3. agent.yaml
    import yaml
    ypath = os.path.join(SUB3, "agent.yaml")
    with open(ypath, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["adapter"] = "swe_lora"
    with open(ypath, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    # 4. zip
    out = os.path.join(PROJ, "submissions", "submission_3.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, filenames in os.walk(SUB3):
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                z.write(full, os.path.relpath(full, SUB3).replace(os.sep, "/"))

    # 5. verify
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        assert "agent.yaml" in names, "agent.yaml not at zip root"
        assert any(n.startswith("adapters/swe_lora/") and n.endswith(
            ".safetensors") for n in names), "adapter missing from zip"
        total = sum(i.file_size for i in z.infolist())
        assert total <= MAX_BYTES, f"zip too big: {total/1e9:.2f} GB"
    # static §9 gate: LoRA tensors must not be zero
    from safetensors import safe_open
    with zipfile.ZipFile(out) as z, z.open(
            "adapters/swe_lora/adapter_model.safetensors") as f:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as t:
            shutil.copyfileobj(f, t)
            tmp = t.name
    try:
        s, n = 0.0, 0
        with safe_open(tmp, framework="pt") as sf:
            for k in sf.keys():
                if "lora" in k.lower():
                    s += float(sf.get_slice(k).get_flattened_data()
                               .abs().sum().item())
                    n += 1
        if n == 0 or s < 1e-6:
            sys.exit(f"FATAL: LoRA tensors zero/missing ({n} tensors, "
                     f"sum|W|={s:.2e}) — adapter-effect gate must pass "
                     "first. See eval/verify_adapter.py")
    finally:
        os.unlink(tmp)

    print(f"PASS: {out}  ({total/1e6:.0f} MB, {len(names)} entries, "
          f"{n} non-zero LoRA tensors)")
    print("This is NOT the submittable file until the frozen-validation")
    print("measurement beats the baseline. Promotion then is:")
    print("  Copy-Item .\\submissions\\submission_3.zip .\\submission.zip -Force")


if __name__ == "__main__":
    main()
