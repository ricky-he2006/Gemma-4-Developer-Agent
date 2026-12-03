#!/usr/bin/env python3
"""Deterministic pre-submit verification: git diff --stat, py_compile, matching pytest / repro."""
import os
import pathlib
import subprocess
import sys

WS = pathlib.Path("/workspace")


def run(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 35) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=WS, capture_output=True, text=True, timeout=timeout, env=env)
    out = (p.stdout + "\n" + p.stderr).strip()
    return p.returncode, out[-1500:]


def main() -> int:
    rc_diff, diff_stat = run(["git", "diff", "--stat"])
    rc_files, files_out = run(["git", "diff", "--name-only", "--", "*.py"])
    py_files = [f.strip() for f in files_out.splitlines() if f.strip()]
    print(f"DIFF_STAT:\n{diff_stat or '(empty)'}")
    if not py_files:
        print("PY_COMPILE: skipped (no modified .py files)")
    else:
        rc_pyc, pyc_out = run(["python3", "-m", "py_compile", *py_files])
        print(f"PY_COMPILE: rc={rc_pyc} {pyc_out}")
        if rc_pyc != 0:
            return rc_pyc

    tests_dir = WS / "tests"
    matched: list[str] = []
    if tests_dir.is_dir() and py_files:
        stems = {pathlib.Path(f).stem.lower() for f in py_files if pathlib.Path(f).stem not in {"__init__", "utils", "models"}}
        for t in sorted(tests_dir.rglob("test_*.py")):
            name = t.stem.lower()
            if any(s in name for s in stems):
                matched.append(str(t.relative_to(WS)))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WS)
    if matched:
        rc_pt, pt_out = run(["timeout", "30", "python3", "-m", "pytest", *matched[:3], "-x", "-q", "--tb=short"], env=env)
        print(f"PYTEST({matched[:3]}): rc={rc_pt}\n{pt_out}")
        return rc_pt
    repro = pathlib.Path("/tmp/repro.py")
    if repro.is_file():
        rc_rp, rp_out = run(["timeout", "30", "python3", str(repro)], env=env)
        print(f"REPRO(/tmp/repro.py): rc={rc_rp}\n{rp_out}")
        return rc_rp
    print("VERIFY: no matching tests/test_*.py or /tmp/repro.py found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
