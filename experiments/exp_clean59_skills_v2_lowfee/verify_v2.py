#!/usr/bin/env python3
"""Compact pre-submit gate: ast.parse + twin-path + targeted pytest.

Stdout capped to <=40 lines. Always exits 0 unless the script itself crashes.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys

SKIP = {"__pycache__", ".pytest_cache", ".git", "build", "dist"}
NOISE = ("__pycache__", ".pytest_cache", ".egg-info", ".coverage")
MAX_LINES = 40


def sh(args, timeout=60, cwd=None):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout or "", r.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    except Exception as exc:
        return 1, "", str(exc)[:120]


def is_test(rel):
    parts = rel.split("/")
    return any(p in ("tests", "test", "testing") for p in parts[:-1]) or parts[-1].startswith("test_") or parts[-1].endswith("_test.py")


def modified_symbols(root, srcs):
    names = set()
    for s in srcs:
        path = os.path.join(root, s)
        try:
            tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if getattr(node, "name", None):
                    names.add(node.name)
    return sorted(names)[:12]


def twin_paths(root, names):
    """Flag parallel defs / overload / __all__ hits not in the current diff files."""
    flags = []
    for name in names:
        pats = [
            r"def[ \t]+%s\b" % re.escape(name),
            r"async[ \t]+def[ \t]+%s\b" % re.escape(name),
            r"@overload",
            r"__all__",
        ]
        for pat in pats[:3]:
            rc, out, _ = sh(["git", "-C", root, "grep", "-n", "-E", pat, "--", "*.py"], timeout=15)
            hits = [ln for ln in (out or "").splitlines() if ln.strip()][:6]
            if len(hits) > 1:
                flags.append("%s:%d_hits" % (name, len(hits)))
                break
        if name:
            rc, out, _ = sh(["git", "-C", root, "grep", "-n", "-E", r"__all__.*['\"]%s['\"]" % re.escape(name), "--", "*.py"], timeout=10)
            if (out or "").strip():
                flags.append("%s:__all__" % name)
    return flags[:8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="*")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--root", default="/workspace")
    a = ap.parse_args()
    root = os.path.abspath(a.root)

    _, out, _ = sh(["git", "-C", root, "diff", "--name-only", "HEAD"], timeout=10)
    changed = [x.strip() for x in out.splitlines() if x.strip()]
    _, st, _ = sh(["git", "-C", root, "status", "--porcelain"], timeout=10)
    untracked = [x[3:].strip() for x in st.splitlines() if x.startswith("??")]
    untracked = [u for u in untracked if not any(n in u for n in NOISE)][:6]
    srcs = [c for c in changed if c.endswith(".py") and not is_test(c)]
    tests_changed = [c for c in changed if is_test(c)]

    compile_errors = []
    for s in srcs:
        try:
            ast.parse(open(os.path.join(root, s), encoding="utf-8", errors="replace").read(), filename=s)
        except SyntaxError as exc:
            compile_errors.append("%s:%s:%s" % (s, exc.lineno or 0, (exc.msg or "")[:80]))

    names = modified_symbols(root, srcs)
    twins = twin_paths(root, names) if names else []

    tests = [os.path.relpath(os.path.abspath(t), root) for t in dict.fromkeys(a.tests) if t]
    if not tests:
        tests = tests_changed[:]
    if not tests and srcs:
        # light derive: test_<basename>
        for s in srcs[:3]:
            base = os.path.basename(s)[:-3]
            cand = "tests/test_%s.py" % base
            if os.path.exists(os.path.join(root, cand)):
                tests.append(cand)
    tests = [t for t in tests if os.path.exists(os.path.join(root, t))][:3]

    pytest_pass = None
    pytest_tail = ""
    if tests:
        # use timeout binary if present; else python -m pytest with our timeout
        rc, out, err = sh(
            ["timeout", str(a.timeout), "python3", "-m", "pytest"] + tests + ["-x", "-q", "--tb=line", "-p", "no:cacheprovider"],
            timeout=a.timeout + 5,
            cwd=root,
        )
        if rc == 127:  # no timeout binary
            rc, out, err = sh(
                ["python3", "-m", "pytest"] + tests + ["-x", "-q", "--tb=line", "-p", "no:cacheprovider"],
                timeout=a.timeout,
                cwd=root,
            )
        pytest_pass = rc == 0
        pytest_tail = (out + "\n" + err).strip().splitlines()[-3:]
        pytest_tail = " | ".join(pytest_tail)[:200]

    clean_diff = bool(srcs) and not tests_changed
    payload = {
        "compile_ok": not compile_errors,
        "compile_errors": compile_errors[:2],
        "srcs": srcs[:6],
        "tests": tests,
        "pytest_pass": pytest_pass,
        "twins": twins,
        "clean_src_diff": clean_diff,
        "untracked": untracked,
        "tail": pytest_tail,
    }
    if len(json.dumps(payload)) > 3500:
        payload["tail"] = ""
        payload["twins"] = payload["twins"][:3]
    text = json.dumps(payload, separators=(",", ":"))
    # Keep stdout to a single compact line (<=40 lines trivially).
    print(text[:3500])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"error": "%s:%s" % (type(exc).__name__, str(exc)[:160])}))
        sys.exit(0)
