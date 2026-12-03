#!/usr/bin/env python3
"""Traceback/symbol-ranked localization. Same stdout schema as Step4 locate.py.

Prioritizes ClassName.method / func() / ExceptionName / file.py:line before
generic keywords. Stdlib only. Compact JSON (<=3500 chars).
"""
import argparse
import ast
import json
import os
import re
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


def extract_priority_tokens(raw_args):
    """Pull high-value identifiers from issue-like query strings first."""
    blob = " ".join(a for a in raw_args if a)
    pri = []
    # file.py:line stack refs
    for m in re.finditer(r"([\w./-]+\.py):(\d+)", blob):
        pri.append(m.group(1))
        pri.append("%s:%s" % (m.group(1), m.group(2)))
    # ClassName.method
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b", blob):
        pri.append("%s.%s" % (m.group(1), m.group(2)))
        pri.append(m.group(2))
        pri.append(m.group(1))
    # func( / name()
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", blob):
        pri.append(m.group(1))
    # Exception classes
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Warning|Fault))\b", blob):
        pri.append(m.group(1))
    # dotted module paths ending in symbol
    for m in re.finditer(r"\b([a-z_][a-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b", blob):
        pri.append(m.group(1).split(".")[-1])
    return pri


def norm_queries(raw):
    pri = extract_priority_tokens(raw)
    out = []
    for a in list(pri) + list(raw):
        a = (a or "").strip()
        if not a:
            continue
        out.append(a)
        # keep Class.method intact first; also split
        if "." in a and not a.endswith(".py") and ":" not in a:
            for part in a.split("."):
                if 2 <= len(part) <= 40 and (part.isidentifier() or part[0].isupper()):
                    out.append(part)
        for part in a.replace(".", " ").replace("(", " ").replace(":", " ").replace("/", " ").replace("_", " ").split():
            if part.lower() in {"py", "pyc", "pyi", "test", "tests"}:
                continue
            if 3 <= len(part) <= 40 and part.isidentifier():
                out.append(part)
    seen, res = set(), []
    for q in out:
        key = q.lower()
        if key not in seen:
            seen.add(key)
            res.append(q)
    # prefer priority tokens at front (already inserted first)
    return res[:10]


def text_search(root, queries, exclude_tests):
    cmd = ["grep", "-RIn", "--include=*.py", "-m", "2"]
    for q in queries:
        # strip file:line form to file for grep
        q2 = q.split(":")[0] if re.match(r".+\.py:\d+$", q) else q
        cmd.extend(["-e", q2])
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


def score_symbol(name, qual, queries):
    exact = {q for q in queries if q.isidentifier()}
    lower = {q.lower() for q in queries}
    dotted = {q for q in queries if "." in q and not q.endswith(".py")}
    score = 0
    if qual in dotted or name in exact:
        score = 100
    elif any(q.endswith("." + name) for q in dotted):
        score = 95
    elif name.lower() in lower:
        score = 80
    elif any(q.lower() in name.lower() for q in lower if len(q) >= 4):
        score = 30
    # boost exception-like names matching Error/Exception queries
    if score and any(q.endswith(("Error", "Exception")) and q.lower() == name.lower() for q in queries):
        score = max(score, 90)
    return score


def ast_symbols(root, queries):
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
            # prefer exact file.py:line query files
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
                    qual = name
                    start = getattr(node, "lineno", 0) or 0
                    end = getattr(node, "end_lineno", start) or start
                    score = score_symbol(name, qual, queries)
                    # class methods: Class.method
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        # walk parents unavailable; approximate via enclosing ClassDef search
                        pass
                    if score:
                        found.setdefault(rel, []).append((name, start, end, score))
                if isinstance(node, ast.ClassDef):
                    for ch in node.body:
                        if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            qual = "%s.%s" % (node.name, ch.name)
                            score = score_symbol(ch.name, qual, queries)
                            if score:
                                start = getattr(ch, "lineno", 0) or 0
                                end = getattr(ch, "end_lineno", start) or start
                                found.setdefault(rel, []).append((ch.name, start, end, score))
    # boost files named in file.py queries
    file_q = [q for q in queries if q.endswith(".py") or ".py:" in q]
    for fq in file_q:
        fpath = fq.split(":")[0]
        for rel in list(found.keys()):
            if rel.endswith(fpath) or rel == fpath or os.path.basename(rel) == os.path.basename(fpath):
                found[rel] = [(n, a, b, s + 20) for (n, a, b, s) in found[rel]]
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


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(json.dumps({"error": "%s: %s" % (type(exc).__name__, exc)[:200]}))
        sys.exit(0)
