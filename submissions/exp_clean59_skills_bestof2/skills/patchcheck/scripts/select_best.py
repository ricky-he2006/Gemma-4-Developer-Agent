#!/usr/bin/env python3
"""Pick best of /tmp/cand1.patch vs /tmp/cand2.patch and apply winner.

Scoring (higher better):
  +4  non-empty diff
  +4  no tests/ edits
  +4  all changed .py files ast.parse
  +3  pytest targeted pass (derived)
  +2  repro script pass (candN_repro.py) if --prefer-repro
  +1  smaller clean diff size (tie-break inverted into score via relative size)

Stdlib only. Always exit 0. Prints one-line JSON.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile


def sh(args, timeout=90, cwd=None):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout or "", r.stderr or ""
    except Exception as exc:
        return 1, "", str(exc)[:200]


def is_test_path(rel):
    parts = rel.replace("\\", "/").split("/")
    return (
        any(p in ("tests", "test", "testing") for p in parts[:-1])
        or parts[-1].startswith("test_")
        or parts[-1].endswith("_test.py")
    )


def patch_files(patch_text):
    files = []
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            files.append(line[6:].strip())
        elif line.startswith("+++ ") and not line.startswith("+++ /dev/null"):
            files.append(line[4:].strip())
    out = []
    for f in files:
        if f.startswith("b/"):
            f = f[2:]
        if f and f != "/dev/null":
            out.append(f)
    return out


def ast_ok(root, files):
    for rel in files:
        if not rel.endswith(".py"):
            continue
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            return False
        try:
            ast.parse(open(path, encoding="utf-8", errors="replace").read())
        except Exception:
            return False
    return True


def derive_tests(root, src_files):
    mods = [os.path.basename(f)[:-3] for f in src_files if f.endswith(".py")]
    tests = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in {"__pycache__", ".git", ".pytest_cache"} and not d.startswith(".")]
        for fn in filenames:
            if not (fn.startswith("test_") or fn.endswith("_test.py")):
                continue
            stem = fn[:-3]
            if any(m in stem for m in mods if len(m) >= 3):
                tests.append(os.path.relpath(os.path.join(dirpath, fn), root))
            if len(tests) >= 3:
                return tests
    return tests


def reset_workspace(root):
    sh(["git", "-C", root, "checkout", "--", "."], timeout=30)
    sh(["git", "-C", root, "clean", "-fd", "-e", "/tmp"], timeout=30)


def apply_patch(root, patch_path):
    reset_workspace(root)
    rc, out, err = sh(["git", "-C", root, "apply", "--whitespace=nowarn", patch_path], timeout=30)
    if rc != 0:
        rc, out, err = sh(["git", "-C", root, "apply", "--reject", "--whitespace=nowarn", patch_path], timeout=30)
    return rc == 0, (out + err)[:300]


def score_candidate(root, n, prefer_repro):
    patch_path = "/tmp/cand%d.patch" % n
    meta_path = "/tmp/cand%d.json" % n
    repro_path = "/tmp/cand%d_repro.py" % n
    info = {
        "n": n,
        "exists": os.path.isfile(patch_path),
        "empty": True,
        "tests_edit": False,
        "ast_ok": False,
        "pytest_ok": False,
        "repro_ok": False,
        "diff_bytes": 0,
        "score": -999,
        "files": [],
        "meta": {},
    }
    if not info["exists"]:
        return info
    patch = open(patch_path, encoding="utf-8", errors="replace").read()
    info["diff_bytes"] = len(patch.encode("utf-8", errors="replace"))
    info["empty"] = info["diff_bytes"] < 8
    if os.path.isfile(meta_path):
        try:
            info["meta"] = json.loads(open(meta_path, encoding="utf-8").read())
        except Exception:
            info["meta"] = {}
    if info["empty"]:
        return info
    files = patch_files(patch)
    info["files"] = files
    info["tests_edit"] = any(is_test_path(f) for f in files)
    ok_apply, _ = apply_patch(root, patch_path)
    if not ok_apply:
        info["score"] = -50
        reset_workspace(root)
        return info
    info["ast_ok"] = ast_ok(root, [f for f in files if not is_test_path(f)])
    # pytest
    tests = derive_tests(root, [f for f in files if f.endswith(".py") and not is_test_path(f)])
    if tests:
        cmd = ["python3", "-m", "pytest", "-x", "-q", "--tb=line"] + tests
        rc, out, err = sh(cmd, timeout=60, cwd=root)
        info["pytest_ok"] = rc == 0
    elif info["meta"].get("pytest_ok") is True:
        info["pytest_ok"] = True
    # repro
    if prefer_repro and os.path.isfile(repro_path):
        rc, out, err = sh(["python3", repro_path], timeout=30, cwd=root)
        info["repro_ok"] = rc == 0
    elif info["meta"].get("repro_ok") is True:
        info["repro_ok"] = True
    score = 0
    if not info["empty"]:
        score += 4
    if not info["tests_edit"]:
        score += 4
    if info["ast_ok"]:
        score += 4
    if info["pytest_ok"]:
        score += 3
    if prefer_repro and info["repro_ok"]:
        score += 6  # hard prioritize issue-specific repro
    elif info["repro_ok"]:
        score += 2
    # smaller diff bonus (cap)
    score += max(0, 2 - info["diff_bytes"] // 2000)
    info["score"] = score
    reset_workspace(root)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace")
    ap.add_argument("--prefer-repro", action="store_true")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    c1 = score_candidate(root, 1, a.prefer_repro)
    c2 = score_candidate(root, 2, a.prefer_repro)
    # choose
    winner = None
    if c1["score"] >= c2["score"] and c1["score"] > -10 and not c1["empty"]:
        winner = 1
    elif c2["score"] > -10 and not c2["empty"]:
        winner = 2
    elif c1["score"] > -10 and not c1["empty"]:
        winner = 1
    applied = False
    if winner is not None:
        applied, _ = apply_patch(root, "/tmp/cand%d.patch" % winner)
    # leave winner applied for submit_patch
    out = {
        "winner": winner,
        "applied": applied,
        "prefer_repro": bool(a.prefer_repro),
        "cand1": {k: c1[k] for k in c1 if k != "meta"},
        "cand2": {k: c2[k] for k in c2 if k != "meta"},
        "cand1_meta": c1.get("meta"),
        "cand2_meta": c2.get("meta"),
    }
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
