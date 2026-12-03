#!/usr/bin/env python3
"""Deterministic verification: compile check + targeted pytest + scratch check.

Usage (inside the eval sandbox, via the ADK skill `verify`):
    args: ["tests/test_panel.py", "--root", "/workspace"]
    args: ["--root", "/workspace"]          # derive test files from git diff

Stdlib only. Prints one-line JSON:
  {"diff_files": [...], "compile_ok": bool, "compile_errors": [...],
   "test_files": [...],
   "pytest": {"passed": bool|null, "failed": n, "errors": n,
              "passed_n": n, "tail": "..."}, "untracked": [...]}
Always exits 0 unless the script itself crashes.
"""
import argparse
import ast
import json
import os
import py_compile
import re
import subprocess
import sys

SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", "build", "dist"}
NOISE = ("__pycache__", ".pytest_cache", ".egg-info", ".coverage", ".ruff_cache")


def sh(args, timeout=90, cwd=None):
    try:
        r = subprocess.run(args, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout or "", r.stderr or ""
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        return 124, out, "timeout after %ss" % timeout
    except Exception as exc:
        return 1, "", str(exc)[:200]


def is_test_path(rel):
    parts = rel.split("/")
    return (
        any(p in ("tests", "test", "testing") for p in parts[:-1])
        or parts[-1].startswith("test_")
        or parts[-1].endswith("_test.py")
    )


def derive_tests(root, src_files):
    mods = [os.path.basename(f)[:-3] for f in src_files]
    tests = []
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if not (fn.startswith("test_") or fn.endswith("_test.py")):
                continue
            scanned += 1
            if scanned > 3000:
                break
            rel = os.path.relpath(os.path.join(dirpath, fn), root)
            stem = fn[:-3]
            if any(m in stem for m in mods if len(m) >= 3):
                tests.append(rel)
        if len(tests) >= 5:
            break
    return tests[:5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="*")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--root", default="/workspace")
    a = ap.parse_args()
    root = os.path.abspath(a.root)

    rc, out, _ = sh(["git", "-C", root, "diff", "--name-only", "HEAD"], timeout=10)
    changed = [x.strip() for x in out.splitlines() if x.strip()]
    rc2, out2, _ = sh(["git", "-C", root, "status", "--porcelain"], timeout=10)
    untracked = [
        x[3:].strip() for x in out2.splitlines()
        if x.startswith("??") and x[3:].strip()
    ]
    untracked = [u for u in untracked if not any(n in u for n in NOISE)]

    srcs = [c for c in changed if c.endswith(".py") and not is_test_path(c)]
    compile_errors = []
    for s in srcs:
        path = os.path.join(root, s)
        try:
            src = open(path, encoding="utf-8", errors="replace").read()
            ast.parse(src, filename=s)
        except SyntaxError as exc:
            compile_errors.append("%s:%s: %s" % (s, exc.lineno or 0, (exc.msg or str(exc))[:160]))
        except Exception as exc:
            try:
                py_compile.compile(path, doraise=True, cfile="/tmp/_swegmma_verify.pyc")
            except Exception as exc2:
                msg = str(exc2).strip().splitlines()
                compile_errors.append("%s: %s" % (s, (msg[-1] if msg else type(exc2).__name__)[:160]))

    tests = [os.path.relpath(os.path.abspath(t), root) for t in dict.fromkeys(a.tests) if t]
    if not tests:
        tests = [c for c in changed if c.endswith(".py") and is_test_path(c)]
    if not tests:
        tests = derive_tests(root, srcs)
    tests = [t for t in tests if os.path.exists(os.path.join(root, t))][:5]

    pytest = {"passed": None, "failed": 0, "errors": 0, "passed_n": 0, "tail": ""}
    if tests:
        rc, out, err = sh(
            ["python3", "-m", "pytest"] + tests +
            ["-q", "--tb=short", "-p", "no:cacheprovider"],
            timeout=a.timeout,
            cwd=root,
        )
        text = (out + "\n" + err)[-1500:]
        passed_n = re.findall(r"(\d+) passed", text)
        failed = re.findall(r"(\d+) failed", text)
        errors = re.findall(r"(\d+) error", text)
        pytest = {
            "passed": (rc == 0 and (int(passed_n[-1]) > 0 if passed_n else False)),
            "failed": int(failed[-1]) if failed else 0,
            "errors": int(errors[-1]) if errors else 0,
            "passed_n": int(passed_n[-1]) if passed_n else 0,
            "tail": text[-1200:],
        }

    print(json.dumps({
        "diff_files": changed,
        "compile_ok": not compile_errors,
        "compile_errors": compile_errors[:3],
        "test_files": tests,
        "pytest": pytest,
        "untracked": untracked[:10],
    }))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"error": "%s: %s" % (type(exc).__name__, exc)[:200]}))
        sys.exit(0)
