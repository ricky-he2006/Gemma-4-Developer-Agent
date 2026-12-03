"""Resume after successful train: ADK → val32(G001+v2b) → gate16(G001+v2b)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

R = Path.cwd()
OUT = R / "experiments/exp_G002_rft_v2b"
PY = str(R / ".venv/bin/python")


def protected_ok() -> None:
    for path, h in json.loads((OUT / "protected_fingerprints.json").read_text()).items():
        with (R / path).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == h, path
    print("PROTECTED_ARTIFACTS_UNCHANGED=YES", flush=True)


def main() -> None:
    assert (R / "adapters/exp_G002_rft_v2b/adapter_model.safetensors").is_file()
    protected_ok()
    print("BUILD_SUBMISSIONS", flush=True)
    subprocess.run([PY, str(OUT / "build_submissions.py")], check=True, cwd=R)
    print("EVAL_VAL32_G001_AND_V2B", flush=True)
    subprocess.run([PY, str(OUT / "evaluate_val32.py"), "g001", "v2b"], check=True, cwd=R)
    print("EVAL_GATE16_G001_AND_V2B", flush=True)
    subprocess.run([PY, str(OUT / "evaluate_gate16.py")], check=True, cwd=R)
    protected_ok()
    print("V2B_EVAL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
