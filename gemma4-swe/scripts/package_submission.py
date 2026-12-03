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

    # 2. adapter in — rewrite base_model_name_or_path so Kaggle does not see
    # a Spark-absolute path (that can make LoRA load fail → ~0.00 public).
    dst = os.path.join(SUB3, "adapters", "swe_lora")
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(
        os.path.join(adapter, "adapter_model.safetensors"),
        os.path.join(dst, "adapter_model.safetensors"),
    )
    cfg_src = os.path.join(adapter, "adapter_config.json")
    with open(cfg_src, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["base_model_name_or_path"] = "gemma-4-31b-it-qat-w4a16-ct"
    with open(os.path.join(dst, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    # 3. agent.yaml — insert adapter ONLY on the real top-level model line.
    # A naive substring replace matched the comment
    #   "#   - single base model: gemma-4-31b-it-qat-w4a16-ct"
    # and put `adapter:` in the wrong place.
    ypath = os.path.join(SUB3, "agent.yaml")
    with open(ypath, encoding="utf-8") as f:
        lines = f.read().splitlines(keepends=True)
    if not any(l.startswith("adapter:") for l in lines):
        out_lines = []
        inserted = False
        for line in lines:
            out_lines.append(line)
            if (not inserted) and line.strip() == "model: gemma-4-31b-it-qat-w4a16-ct":
                out_lines.append("adapter: swe_lora\n")
                inserted = True
        if not inserted:
            sys.exit("FATAL: could not find top-level model line to attach adapter")
        with open(ypath, "w", encoding="utf-8") as f:
            f.writelines(out_lines)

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
                    s += float(sf.get_tensor(k).abs().sum().item())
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
