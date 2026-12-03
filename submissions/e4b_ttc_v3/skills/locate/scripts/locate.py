#!/usr/bin/env python3
"""Repo-agnostic bug localization v3.

Pipeline: ast symbol search -> promoted grep hits -> structural
fallback (shallow, on-disk-verified .py files) -> test mapping.

v3 guarantees (fix for v2's empty returns on 4/10 tasks):
  - `candidates` is NEVER empty as long as the repo has any .py file
  - every candidate path is verified to exist on disk before returning
  - `test_files` always returned (falls back to any test file found)
  - one line of JSON, kept under ~3500 chars, always exits 0

Usage (inside the eval sandbox, via the ADK skill `locate`):
    args: ["Symbol", "keyword", "--limit", "5", "--root", "/workspace"]
queries are optional; zero queries triggers the pure structural
fallback.

Stdlib only.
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
    if not queries:
        return []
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


def walk_py_files(root):
    """All .py files under root as (non_tests, tests) repo-relative paths."""
    non_tests, tests = [], []
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            scanned += 1
            if scanned > MAX_FILES:
                return non_tests, tests
            rel = os.path.relpath(os.path.join(dirpath, fn), root)
            (tests if is_test_path(rel) else non_tests).append(rel)
    return non_tests, tests


def structural_candidates(root, queries, limit, exclude):
    """Rank .py files without symbol evidence: filename keyword match,
    then shallow depth, then code size. Every returned path is verified
    on disk."""
    non_tests, tests = walk_py_files(root)
    pool = non_tests if non_tests else tests
    qlower = [q.lower() for q in queries if 3 <= len(q) <= 40]
    scored = []
    for rel in pool:
        if rel in exclude:
            continue
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            continue
        depth = rel.count("/")
        fn = os.path.basename(rel).lower()
        score = 0
        if any(q in fn for q in qlower):
            score += 100
        if depth <= 1:
            score += 4
        elif depth == 2:
            score += 2
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        score += min(3, size // 30000)
        scored.append((score, size, depth, rel))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]))
    return [rel for _, _, _, rel in scored[:limit]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queries", nargs="*")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--root", default="/workspace")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    limit = max(1, min(a.limit, 10))
    queries = norm_queries(a.queries)

    candidates = []
    seen = set()

    def add(rel, score, symbols=None):
        rel = (rel or "").strip()
        if not rel or rel in seen or rel.startswith("."):
            return
        if not os.path.isfile(os.path.join(root, rel)):
            return
        seen.add(rel)
        candidates.append(
            {"file": rel, "symbols": symbols or [], "score": score})

    hits = text_search(root, queries, exclude_tests=True)
    symbols = ast_symbols(root, queries) if queries else {}

    # 1) ast symbol matches, strongest first.
    ranked = sorted(
        symbols.items(), key=lambda kv: max(s[3] for s in kv[1]), reverse=True)
    for rel, syms in ranked:
        if len(candidates) >= limit:
            break
        syms_sorted = sorted(syms, key=lambda s: -s[3])[:4]
        add(rel, max(s[3] for s in syms),
            ["%s (%d-%d)" % (s[0], s[1], s[2]) for s in syms_sorted])

    # 2) promote grep text hits into candidates (fills remaining slots).
    for h in hits:
        if len(candidates) >= limit:
            break
        parts = h.split(":", 2)
        if len(parts) < 2:
            continue
        add(parts[0], 40)

    # 3) structural fallback so candidates is never empty.
    if len(candidates) < limit:
        for rel in structural_candidates(
                root, queries, limit - len(candidates), seen):
            add(rel, 10)
            if len(candidates) >= limit:
                break

    top_files = [c["file"] for c in candidates]
    strong, weak = find_tests(root, queries, top_files)
    test_files = strong + [
        t for t in weak if t not in strong][:max(0, 3 - len(strong))]
    if not test_files:
        _, tests = walk_py_files(root)
        test_files = tests[:3]

    out = {
        "queries": queries,
        "candidates": candidates,
        "test_files": test_files,
        "hits": hits[:12],
    }
    text = json.dumps(out)
    if len(text) > 3500:
        out["hits"] = out.get("hits", [])[:4]
        text = json.dumps(out)
    if len(text) > 3500:
        out.pop("hits", None)
        text = json.dumps(out)
    print(text)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(json.dumps({
            "error": "%s: %s" % (type(exc).__name__, exc)[:200],
            "queries": [], "candidates": [], "test_files": [], "hits": [],
        }))
        sys.exit(0)
