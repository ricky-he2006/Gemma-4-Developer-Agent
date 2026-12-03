#!/usr/bin/env python3
"""Repo-agnostic bug localization: text search + ast symbol search + test mapping.

Usage (inside the eval sandbox, via the ADK skill `locate`):
    args: ["Symbol", "keyword", "--limit", "5", "--root", "/workspace"]

Stdlib only. Prints one compact JSON object. Always exits 0 unless the
script itself crashes. Output is kept under ~3500 chars to fit the
run_skill_script output budget.
"""
import argparse
import ast
import json
import os
import subprocess
import sys

SKIP_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".tox", ".eggs", "node_modules", "build", "dist", ".venv", "venv",
}
TEST_DIR_NAMES = {"tests", "test", "testing"}
MAX_FILES = 3000


def is_test_path(rel):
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


def text_search(root, queries, exclude_tests):
    cmd = ["grep", "-RIn", "--include=*.py", "-m", "2"]
    for q in queries:
        cmd.extend(["-e", q])
    cmd.append(root)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except Exception:
        return []
    hits = []
    for line in (r.stdout or "").splitlines():
        parts = line.split(":", 2)
        if len(parts) < 3:
            continue
        path = parts[0]
        rel = path[len(root) + 1:] if path.startswith(root + "/") else path
        if exclude_tests and is_test_path(rel):
            continue
        if not exclude_tests and not is_test_path(rel):
            continue
        snippet = parts[2].strip()
        if len(snippet) > 110:
            snippet = snippet[:110] + "..."
        hits.append("%s:%s:%s" % (rel, parts[1], snippet))
        if len(hits) >= 14:
            break
    return hits


def ast_symbols(root, queries):
    exact = {q for q in queries if q.isidentifier()}
    lower = {q.lower() for q in queries}
    substr = [q.lower() for q in queries if len(q) >= 4]
    found = {}
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            rel = os.path.relpath(os.path.join(dirpath, fn), root)
            if is_test_path(rel):
                continue
            scanned += 1
            if scanned > MAX_FILES:
                return found
            try:
                with open(os.path.join(dirpath, fn), encoding="utf-8", errors="replace") as fh:
                    tree = ast.parse(fh.read())
            except Exception:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    name = node.name
                    if name in exact:
                        score = 100
                    elif name.lower() in lower:
                        score = 80
                    elif any(q in name.lower() for q in substr):
                        score = 30
                    else:
                        continue
                    start = getattr(node, "lineno", 0) or 0
                    end = getattr(node, "end_lineno", start) or start
                    found.setdefault(rel, []).append((name, start, end, score))
    return found


def find_tests(root, queries, top_files):
    mods = [os.path.basename(f)[:-3] for f in top_files]
    strong, weak = [], []
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if not (fn.startswith("test_") or fn.endswith("_test.py")):
                continue
            scanned += 1
            if scanned > MAX_FILES:
                return strong[:5], weak[:5]
            rel = os.path.relpath(os.path.join(dirpath, fn), root)
            stem = fn[:-3]
            if any(m in stem for m in mods if len(m) >= 3):
                strong.append(rel)
            else:
                try:
                    with open(os.path.join(dirpath, fn), encoding="utf-8", errors="replace") as fh:
                        body = fh.read()
                except Exception:
                    continue
                if any(q in body for q in queries):
                    weak.append(rel)
            if len(strong) >= 5 and len(weak) >= 5:
                break
    return strong[:5], weak[:5]



def _print_matching_test_assertions(root, queries, max_lines=35):
    """Append-only footer: top-2 matching def test_* bodies (does not alter prior output)."""
    import ast as _ast
    tests = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if not (fn.startswith("test_") or fn.endswith("_test.py")):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, root)
            try:
                body = open(path, encoding="utf-8", errors="replace").read()
            except Exception:
                continue
            if not any(q in body for q in queries):
                continue
            try:
                tree = _ast.parse(body)
            except Exception:
                continue
            for node in tree.body:
                if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    start = getattr(node, "lineno", 1) or 1
                    end = getattr(node, "end_lineno", start) or start
                    lines = body.splitlines()[start - 1 : end]
                    tests.append((rel, node.name, lines))
            if len(tests) >= 8:
                break
        if len(tests) >= 8:
            break
    if not tests:
        return
    out = ["", "=== MATCHING TEST ASSERTIONS ==="]
    used = 2
    for rel, name, lines in tests[:2]:
        header = "# TEST: %s :: %s" % (rel, name)
        chunk = [header] + lines
        if used + len(chunk) > max_lines:
            remain = max_lines - used - 1
            if remain < 3:
                break
            chunk = [header] + lines[: remain - 1]
        out.extend(chunk)
        used = len(out)
        if used >= max_lines:
            break
    print("\n".join(out[:max_lines]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queries", nargs="+")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--root", default="/workspace")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    queries = norm_queries(a.queries)
    if not queries:
        print(json.dumps({"error": "no usable queries"}))
        return
    hits = text_search(root, queries, exclude_tests=True)
    symbols = ast_symbols(root, queries)
    ranked = sorted(
        symbols.items(),
        key=lambda kv: max(s[3] for s in kv[1]),
        reverse=True,
    )
    candidates = []
    for rel, syms in ranked[: a.limit]:
        syms_sorted = sorted(syms, key=lambda s: -s[3])[:4]
        candidates.append({
            "file": rel,
            "symbols": ["%s (%d-%d)" % (s[0], s[1], s[2]) for s in syms_sorted],
            "score": max(s[3] for s in syms),
        })
    top_files = [c["file"] for c in candidates]
    strong, weak = find_tests(root, queries, top_files)
    out = {
        "queries": queries,
        "candidates": candidates,
        "test_files": strong + [t for t in weak if t not in strong][: max(0, 3 - len(strong))],
        "hits": hits[:12],
    }
    text = json.dumps(out)
    if len(text) > 3500:
        out["hits"] = out["hits"][:5]
        text = json.dumps(out)
    print(text)
    try:
        _print_matching_test_assertions(root, queries, max_lines=35)
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(json.dumps({"error": "%s: %s" % (type(exc).__name__, exc)[:200]}))
        sys.exit(0)
