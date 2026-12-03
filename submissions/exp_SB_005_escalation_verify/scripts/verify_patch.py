#!/usr/bin/env python3
"""Pre-submit gate: non-empty diff, py_compile all changed .py, optional pytest discover."""
from __future__ import annotations
import pathlib, subprocess, sys

ROOT = pathlib.Path("/workspace")

def run(cmd: list[str], timeout: int = 60) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode, out
    except subprocess.TimeoutExpired as e:
        return 124, f"TIMEOUT: {e}"

def main() -> int:
    rc, diff = run(["git", "diff", "--name-only", "--", "*.py"])
    files = [ln.strip() for ln in diff.splitlines() if ln.strip().endswith(".py")]
    if not files:
        print("VERIFY_FAIL: empty_diff")
        return 2
    print("CHANGED:", ", ".join(files))
    rc, out = run(["python3", "-m", "py_compile", *files])
    if rc != 0:
        print("VERIFY_FAIL: py_compile")
        print(out[-2000:])
        return 3
    print("VERIFY_OK: py_compile")
    # Discover likely tests (never invent test_example.py)
    modules = sorted({pathlib.Path(f).stem for f in files})
    candidates = []
    tests = ROOT / "tests"
    if tests.is_dir():
        for m in modules:
            for p in tests.rglob(f"*{m}*.py"):
                candidates.append(str(p.relative_to(ROOT)))
            for p in tests.rglob(f"test_{m}.py"):
                candidates.append(str(p.relative_to(ROOT)))
    # de-dupe preserve order
    seen, uniq = set(), []
    for c in candidates:
        if c not in seen:
            seen.add(c); uniq.append(c)
    if uniq:
        test = uniq[0]
        print(f"VERIFY_TEST: {test}")
        rc, out = run(["timeout", "30", "python3", "-m", "pytest", test, "-x", "-q", "--tb=short"], timeout=45)
        print(out[-2000:])
        if rc != 0:
            print(f"VERIFY_FAIL: pytest_rc={rc}")
            return 4
        print("VERIFY_OK: pytest")
    else:
        print("VERIFY_WARN: no_test_discovered")
    print("VERIFY_PASS")
    return 0

if __name__ == "__main__":
    sys.exit(main())
