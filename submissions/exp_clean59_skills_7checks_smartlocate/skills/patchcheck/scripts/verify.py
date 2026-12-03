#!/usr/bin/env python3
"""7-gate deterministic patchcheck. Stdlib only. Compact stdout (<=45 lines)."""
import argparse
import ast
import json
import os
import re
import subprocess
import sys

SKIP = {"__pycache__", ".pytest_cache", ".git", "build", "dist"}
NOISE = ("__pycache__", ".pytest_cache", ".egg-info", ".coverage", ".ruff_cache")
BUILTINS = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))
MAX_LINES = 45


def sh(args, timeout=90, cwd=None):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout or "", r.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    except Exception as exc:
        return 1, "", str(exc)[:160]


def is_test(rel):
    parts = rel.replace("\\", "/").split("/")
    return (
        any(p in ("tests", "test", "testing") for p in parts[:-1])
        or parts[-1].startswith("test_")
        or parts[-1].endswith("_test.py")
    )


def emit(lines):
    out = lines[:MAX_LINES]
    if len(lines) > MAX_LINES:
        out.append("...truncated %d lines" % (len(lines) - MAX_LINES))
    print("\n".join(out[:MAX_LINES]))


def mod_from_path(rel):
    if not rel.endswith(".py"):
        return None
    parts = rel[:-3].replace("\\", "/").split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts or any(not p.isidentifier() for p in parts):
        return None
    return ".".join(parts)


def changed_symbols(src, old_src=None):
    try:
        tree = ast.parse(src)
    except Exception:
        return []
    names = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
            if isinstance(node, ast.ClassDef):
                for ch in node.body:
                    if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        names.append("%s.%s" % (node.name, ch.name))
                        names.append(ch.name)
    return names


def undef_scan(path, rel):
    """Heuristic undefined Name loads in top-level functions/methods."""
    try:
        src = open(path, encoding="utf-8", errors="replace").read()
        tree = ast.parse(src, filename=rel)
    except SyntaxError:
        return []
    except Exception as exc:
        return ["%s: parse %s" % (rel, type(exc).__name__)]
    issues = []
    imports = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                imports.add(a.asname or a.name.split(".")[0])
    assigned_mod = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    assigned_mod |= imports | BUILTINS | {"self", "cls", "args", "kwargs"}

    def check_fn(fn, bound):
        local = set(bound)
        for n in ast.walk(fn):
            if isinstance(n, ast.arg):
                local.add(n.arg)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                local.add(n.id)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                if n.id not in local and n.id not in assigned_mod and not n.id.startswith("_"):
                    # skip likely attrs / common false positives
                    if n.id in ("True", "False", "None"):
                        continue
                    issues.append("%s:%s: possible undefined '%s'" % (rel, getattr(n, "lineno", 0), n.id))
                    if len(issues) >= 3:
                        return

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            check_fn(node, set())
        elif isinstance(node, ast.ClassDef):
            for ch in node.body:
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    check_fn(ch, {"self", "cls"})
        if len(issues) >= 3:
            break
    return issues[:3]


def twin_warn(root, rel, symbols):
    warns = []
    path = os.path.join(root, rel)
    try:
        body = open(path, encoding="utf-8", errors="replace").read()
    except Exception:
        return warns
    for sym in symbols[:8]:
        name = sym.split(".")[-1]
        pats = [
            r"^\s*def %s\b" % re.escape(name),
            r"^\s*async def %s\b" % re.escape(name),
            r"__all__\s*=",
            r"@overload",
        ]
        # sibling files with same def name
        rc, out, _ = sh(
            ["git", "-C", root, "grep", "-l", "-E", r"(def|async def) %s\b" % re.escape(name), "--", "*.py"],
            timeout=15,
        )
        sibs = [x.strip() for x in out.splitlines() if x.strip() and x.strip() != rel and not is_test(x.strip())]
        if len(sibs) >= 1:
            warns.append("twin:%s also in %s" % (name, ",".join(sibs[:2])))
        if "@overload" in body and ("def %s" % name) in body:
            warns.append("overload siblings for %s in %s" % (name, rel))
        if len(warns) >= 3:
            break
    return warns[:3]


def derive_tests_symbol(root, symbols, srcs):
    tests = []
    for sym in symbols[:12]:
        name = sym.split(".")[-1]
        if len(name) < 3:
            continue
        rc, out, _ = sh(["git", "-C", root, "grep", "-l", name, "--", "tests", "test"], timeout=20)
        for line in out.splitlines():
            rel = line.strip()
            if rel and is_test(rel) and rel not in tests:
                tests.append(rel)
            if len(tests) >= 5:
                return tests
    # fallback module-stem
    for s in srcs:
        stem = os.path.basename(s)[:-3]
        rc, out, _ = sh(["git", "-C", root, "grep", "-l", stem, "--", "tests"], timeout=15)
        for line in out.splitlines():
            rel = line.strip()
            if rel and rel not in tests:
                tests.append(rel)
            if len(tests) >= 5:
                return tests
    return tests[:5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="*")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--root", default="/workspace")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    lines = []

    rc, out, _ = sh(["git", "-C", root, "diff", "--name-only", "HEAD"], timeout=10)
    changed = [x.strip() for x in out.splitlines() if x.strip()]
    rc2, st, _ = sh(["git", "-C", root, "status", "--porcelain"], timeout=10)
    untracked = [x[3:].strip() for x in st.splitlines() if x.startswith("??") and x[3:].strip()]
    untracked = [u for u in untracked if not any(n in u for n in NOISE)]
    test_edits = [c for c in changed if is_test(c)]
    srcs = [c for c in changed if c.endswith(".py") and not is_test(c)]

    # Gate 1
    g1_ok = True
    if not changed:
        lines.append("G1 FAIL: empty git diff")
        g1_ok = False
    if test_edits:
        lines.append("G1 FAIL: tests/ edits: %s" % ",".join(test_edits[:3]))
        g1_ok = False
    if untracked:
        lines.append("G1 FAIL: untracked in /workspace (move to /tmp): %s" % ",".join(untracked[:4]))
        g1_ok = False
    if g1_ok:
        lines.append("G1 OK: workspace+tests guard")

    # Gate 2 ast.parse + tab/space
    compile_errs = []
    for s in srcs:
        path = os.path.join(root, s)
        try:
            src = open(path, encoding="utf-8", errors="replace").read()
            if "\t" in src and re.search(r"^ +", src, re.M):
                compile_errs.append("%s: mixed tabs/spaces" % s)
            ast.parse(src, filename=s)
        except SyntaxError as exc:
            compile_errs.append("%s:%s:%s" % (s, exc.lineno or 0, (exc.msg or str(exc))[:80]))
        except Exception as exc:
            compile_errs.append("%s:%s" % (s, type(exc).__name__))
    if compile_errs:
        lines.append("G2 FAIL: " + " | ".join(compile_errs[:3]))
    else:
        lines.append("G2 OK: ast.parse")

    # Gate 3 undefined scan
    undef = []
    for s in srcs[:6]:
        undef.extend(undef_scan(os.path.join(root, s), s))
    if undef:
        lines.append("G3 WARN: " + " | ".join(undef[:3]))
    else:
        lines.append("G3 OK: undef scan")

    # Gate 4 import smoke
    import_errs = []
    for s in srcs[:6]:
        mod = mod_from_path(s)
        if not mod:
            continue
        # package roots often need path; try file load via runpy-ish importlib
        code = (
            "import importlib.util,sys; "
            "p=%r; "
            "spec=importlib.util.spec_from_file_location('_chk', p); "
            "m=importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(m)" % os.path.join(root, s)
        )
        rc, out, err = sh(["python3", "-c", code], timeout=20, cwd=root)
        if rc != 0:
            msg = (err or out).strip().splitlines()
            import_errs.append("%s:%s" % (s, (msg[-1] if msg else "import_fail")[:80]))
    if import_errs:
        lines.append("G4 FAIL: " + " | ".join(import_errs[:2]))
    else:
        lines.append("G4 OK: import smoke")

    # symbols for gates 5/6
    symbols = []
    for s in srcs:
        try:
            src = open(os.path.join(root, s), encoding="utf-8", errors="replace").read()
            symbols.extend(changed_symbols(src))
        except Exception:
            pass
    # also from diff hunks
    rc, diff, _ = sh(["git", "-C", root, "diff", "-U0", "HEAD", "--", "*.py"], timeout=15)
    for m in re.finditer(r"^\+\s*(?:async\s+)?def\s+(\w+)|^\+\s*class\s+(\w+)", diff, re.M):
        symbols.append(m.group(1) or m.group(2))
    symbols = list(dict.fromkeys([s for s in symbols if s]))[:20]

    # Gate 5 pytest
    tests = [os.path.relpath(os.path.abspath(t), root) for t in dict.fromkeys(a.tests) if t]
    if not tests:
        tests = derive_tests_symbol(root, symbols, srcs)
    tests = [t for t in tests if os.path.exists(os.path.join(root, t))][:5]
    if not tests:
        lines.append("G5 WARN: no tests indexed")
        pytest_ok = None
    else:
        rc, out, err = sh(
            ["timeout", str(a.timeout), "python3", "-m", "pytest"] + tests + ["-x", "-q", "--tb=short", "-p", "no:cacheprovider"],
            timeout=a.timeout + 5,
            cwd=root,
        )
        text = (out + "\n" + err).strip()
        pytest_ok = rc == 0
        if pytest_ok:
            lines.append("G5 OK: pytest %s" % ",".join(tests[:3]))
        else:
            lines.append("G5 FAIL: pytest rc=%s files=%s" % (rc, ",".join(tests[:3])))
            # short traceback (<=8 lines)
            tb = [ln for ln in text.splitlines() if ln.strip()][-8:]
            lines.extend(tb)

    # Gate 6 twin/parallel
    twins = []
    for s in srcs[:4]:
        twins.extend(twin_warn(root, s, symbols))
    if twins:
        lines.append("G6 WARN: " + " | ".join(twins[:3]))
    else:
        lines.append("G6 OK: twin scan")

    # Gate 7 wipe guard
    rc, num, _ = sh(["git", "-C", root, "diff", "--numstat", "HEAD"], timeout=10)
    wipes = []
    for line in num.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        a, d, f = parts
        if a == "-" or d == "-":
            continue
        try:
            add, delete = int(a), int(d)
        except ValueError:
            continue
        if is_test(f) or not f.endswith(".py"):
            continue
        if delete > 40 and add < 3:
            wipes.append("%s +%d/-%d" % (f, add, delete))
    if wipes:
        lines.append("G7 WARN: accidental wipe? " + " | ".join(wipes[:2]))
    else:
        lines.append("G7 OK: wipe guard")

    # compact summary JSON last line
    summary = {
        "ok": g1_ok and not compile_errs and not import_errs and (pytest_ok in (True, None)),
        "diff_files": changed[:8],
        "tests": tests[:5],
        "gates": {
            "g1": g1_ok,
            "g2": not compile_errs,
            "g3": not undef,
            "g4": not import_errs,
            "g5": pytest_ok,
            "g6": not twins,
            "g7": not wipes,
        },
    }
    lines.append("SUMMARY " + json.dumps(summary, separators=(",", ":")))
    emit(lines)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"error": "%s: %s" % (type(exc).__name__, exc)[:200]}))
        sys.exit(0)
