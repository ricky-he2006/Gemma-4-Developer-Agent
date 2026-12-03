#!/usr/bin/env python3
"""Repo localizer for edit_file-safe snippets (no line-number prefixes in code).

Usage:
    args: ["Symbol", "keyword", "--limit", "5", "--root", "/workspace"]

Stdout: plain text windows capped to <=90 lines. Line numbers appear ONLY in
'# FILE: <path> (lines <start>-<end>)' headers so old_string can be copied
verbatim into edit_file.
"""
from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys

SKIP_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".tox", ".eggs", "node_modules", "build", "dist", ".venv", "venv",
}
TEST_DIR_NAMES = {"tests", "test", "testing"}
MAX_FILES = 3000
MAX_OUT_LINES = 90
WINDOW = 40  # ~40 lines of code per window (plus header)


def is_test_path(rel: str) -> bool:
    parts = rel.split("/")
    return (
        any(p in TEST_DIR_NAMES for p in parts[:-1])
        or parts[-1].startswith("test_")
        or parts[-1].endswith("_test.py")
    )


def norm_queries(raw):
    out = []
    for a in raw:
        a = (a or "").strip()
        if not a:
            continue
        out.append(a)
        for part in a.replace(".", " ").replace("(", " ").replace("_", " ").split():
            if 3 <= len(part) <= 40 and part.isidentifier():
                out.append(part)
    seen, res = set(), []
    for q in out:
        if q.lower() not in seen:
            seen.add(q.lower())
            res.append(q)
    return res[:8]


def git_grep(root, queries):
    hits = []
    for q in queries:
        try:
            r = subprocess.run(
                ["git", "-C", root, "grep", "-n", "-I", "-E", q, "--", "*.py"],
                capture_output=True, text=True, timeout=20,
            )
        except Exception:
            continue
        for line in (r.stdout or "").splitlines():
            parts = line.split(":", 2)
            if len(parts) < 3:
                continue
            rel, ln = parts[0], parts[1]
            if is_test_path(rel):
                continue
            try:
                lineno = int(ln)
            except ValueError:
                continue
            hits.append((rel, lineno, q))
            if len(hits) >= 40:
                return hits
    return hits


def ast_symbols(root, queries):
    qset = set(queries)
    found = []
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            scanned += 1
            if scanned > MAX_FILES:
                return found
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, root)
            if is_test_path(rel):
                continue
            try:
                src = open(path, encoding="utf-8", errors="replace").read()
                tree = ast.parse(src)
            except Exception:
                continue
            for node in ast.walk(tree):
                name = getattr(node, "name", None)
                if not isinstance(name, str):
                    continue
                if name not in qset and not any(q in name for q in qset):
                    continue
                start = getattr(node, "lineno", 0) or 0
                end = getattr(node, "end_lineno", start) or start
                if start:
                    found.append((rel, start, end, name))
    return found


def find_tests(root, queries):
    tests = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if not (fn.startswith("test_") or fn.endswith("_test.py")):
                continue
            rel = os.path.relpath(os.path.join(dirpath, fn), root)
            try:
                body = open(os.path.join(dirpath, fn), encoding="utf-8", errors="replace").read()
            except Exception:
                continue
            if any(q in body for q in queries):
                tests.append(rel)
            if len(tests) >= 5:
                return tests
    return tests


def emit_window(root, rel, start, end, out_lines):
    path = os.path.join(root, rel)
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except Exception:
        return
    # center ~WINDOW lines around symbol, clamp
    mid = max(1, (start + end) // 2)
    half = WINDOW // 2
    a = max(1, mid - half)
    b = min(len(lines), a + WINDOW - 1)
    a = max(1, b - WINDOW + 1)
    header = "# FILE: %s (lines %d-%d)" % (rel, a, b)
    block = [header] + lines[a - 1 : b] + [""]
    if len(out_lines) + len(block) > MAX_OUT_LINES:
        remain = MAX_OUT_LINES - len(out_lines) - 1
        if remain < 3:
            return
        block = [header] + lines[a - 1 : a - 1 + remain - 1] + [""]
    out_lines.extend(block)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queries", nargs="+")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--root", default="/workspace")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    queries = norm_queries(a.queries)
    out_lines = []
    if not queries:
        print("# ERROR: no usable queries")
        return

    symbols = ast_symbols(root, queries)
    # rank by span size then name hit exactness
    symbols.sort(key=lambda t: (0 if t[3] in queries else 1, t[1]))
    seen_files = set()
    for rel, start, end, name in symbols:
        if rel in seen_files:
            continue
        seen_files.add(rel)
        emit_window(root, rel, start, end, out_lines)
        if len(seen_files) >= a.limit or len(out_lines) >= MAX_OUT_LINES - 5:
            break

    if not seen_files:
        for rel, lineno, _q in git_grep(root, queries):
            if rel in seen_files:
                continue
            seen_files.add(rel)
            emit_window(root, rel, lineno, lineno, out_lines)
            if len(seen_files) >= a.limit or len(out_lines) >= MAX_OUT_LINES - 5:
                break

    tests = find_tests(root, queries)
    if tests and len(out_lines) < MAX_OUT_LINES:
        out_lines.append("# TESTS: " + ", ".join(tests[:5]))

    # hard cap
    out_lines = out_lines[:MAX_OUT_LINES]
    sys.stdout.write("\n".join(out_lines) + ("\n" if out_lines else ""))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print("# ERROR: %s: %s" % (type(exc).__name__, str(exc)[:200]))
        sys.exit(0)
