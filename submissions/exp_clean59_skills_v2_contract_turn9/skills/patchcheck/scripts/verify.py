#!/usr/bin/env python3
"""Deterministic verification: compile + clean-diff + pytest + twin/contract checks.

Usage (inside the eval sandbox, via the ADK skill `verify`):
    args: ["tests/test_panel.py", "--root", "/workspace"]
    args: ["--root", "/workspace"]          # derive test files from git diff

Stdlib only. Prints one-line JSON (plus human-readable twin/contract notices
on stderr / as JSON fields when triggered). Always exits 0 unless the script
itself crashes.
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

DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][\w]*)\s*\(", re.M)
CLASS_RE = re.compile(r"^\s*class\s+([A-Za-z_][\w]*)\s*[\(:]", re.M)
QUOTE_RE = re.compile(r"""(['"])(?:(?!\1).|\\\1)*\1""")
EXC_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception))\b")
HTTP_RE = re.compile(r"\b(?:status(?:_code)?\s*[=:]\s*)?(?:HTTP\s*)?([1-5]\d{2})\b")
ISSUE_CANDIDATES = (
    "ISSUE_TEXT",
    "issue.txt",
    "problem.txt",
    "PROBLEM_STATEMENT",
    "problem_statement.txt",
    "/tmp/issue.txt",
    "/tmp/problem_statement.txt",
)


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


def modified_names_from_diff(diff_text):
    """Names of defs/classes touched by a hunk (added/removed/context lines).

    Body-only edits often leave `def name` as a context line; still count it.
    """
    names = set()
    hunk_has_change = False
    hunk_names = set()

    def flush():
        nonlocal hunk_has_change, hunk_names
        if hunk_has_change:
            names.update(hunk_names)
        hunk_has_change = False
        hunk_names = set()

    for line in diff_text.splitlines():
        if line.startswith("@@"):
            flush()
            continue
        if line.startswith("diff --git") or line.startswith("index ") or line.startswith("---") or line.startswith("+++"):
            flush()
            continue
        if line.startswith("+") or line.startswith("-") or line.startswith(" "):
            body = line[1:]
            if line.startswith("+") or line.startswith("-"):
                if not (line.startswith("+++") or line.startswith("---")):
                    hunk_has_change = True
            for rx in (DEF_RE, CLASS_RE):
                m = rx.search(body)
                if m:
                    hunk_names.add(m.group(1))
                    # also collect from +/- even without needing flush logic
                    if line.startswith("+") or line.startswith("-"):
                        names.add(m.group(1))
    flush()
    return sorted(names)


def touched_new_lines(diff_text):
    """Set of (path, new_lineno) for added lines; primary = nearest enclosing def above changes."""
    touched = set()
    primary_defs = set()  # (path, lineno) nearest def/class above each change
    path = None
    new_line = 0
    hunk_paths_lines = []  # (path, lineno, text, is_change)

    def flush_hunk():
        nonlocal hunk_paths_lines
        last_def = None
        for p, ln, text, ch in hunk_paths_lines:
            if DEF_RE.search(text) or CLASS_RE.search(text):
                last_def = (p, ln)
            if ch and last_def is not None:
                primary_defs.add(last_def)
        hunk_paths_lines = []

    for line in diff_text.splitlines():
        if line.startswith("diff --git"):
            flush_hunk()
            m = re.search(r" b/(\S+)", line)
            path = m.group(1) if m else None
            new_line = 0
        elif line.startswith("@@"):
            flush_hunk()
            m = re.search(r"\+(\d+)", line)
            new_line = int(m.group(1)) if m else 0
        elif line.startswith("+") and not line.startswith("+++"):
            if path:
                touched.add((path, new_line))
                hunk_paths_lines.append((path, new_line, line[1:], True))
            new_line += 1
        elif line.startswith("-") and not line.startswith("---"):
            if path:
                hunk_paths_lines.append((path, new_line, line[1:], True))
        elif line.startswith("\\"):
            continue
        else:
            if path:
                hunk_paths_lines.append((path, new_line, line[1:] if line.startswith(" ") else line, False))
            new_line += 1
    flush_hunk()
    return touched, primary_defs


def twin_parallel_check(root, names, diff_text):
    """For each modified name, git-grep siblings not touched in the diff."""
    siblings = []
    if not names:
        return {
            "triggered": False,
            "notice": "",
            "modified_names": [],
            "untouched_siblings": [],
        }
    touched, primary_defs = touched_new_lines(diff_text)
    for name in names:
        patterns = [
            r"^[[:space:]]*def %s\b" % re.escape(name),
            r"^[[:space:]]*async def %s\b" % re.escape(name),
            r"@overload",
            r"__all__",
        ]
        hits = []
        for pat in patterns:
            rc, out, _err = sh(
                ["git", "-C", root, "grep", "-n", "-E", pat, "--", "*.py"],
                timeout=20,
            )
            if rc not in (0, 1):
                continue
            for line in (out or "").splitlines():
                if not line or line.startswith("Binary"):
                    continue
                if pat in ("@overload", r"__all__") and name not in line:
                    continue
                hits.append(line.strip())
        seen = set()
        for hit in hits:
            parts = hit.split(":", 2)
            if len(parts) < 3:
                continue
            path, lno_s, body = parts[0], parts[1], parts[2]
            try:
                lno = int(lno_s)
            except ValueError:
                continue
            key = (path, lno, body.strip()[:80])
            if key in seen:
                continue
            seen.add(key)
            if (path, lno) in touched or (path, lno) in primary_defs:
                continue
            siblings.append({"name": name, "hit": hit[:240]})
    triggered = bool(siblings)
    notice = ""
    if triggered:
        lines = ["TWIN/PARALLEL PATH CHECK: sibling definitions/exports not touched in git diff:"]
        for s in siblings[:20]:
            lines.append("  - [%s] %s" % (s["name"], s["hit"]))
        notice = "\n".join(lines)
        print(notice, file=sys.stderr)
    return {
        "triggered": triggered,
        "notice": notice,
        "modified_names": names,
        "untouched_siblings": siblings[:20],
    }


def load_issue_text(root):
    chunks = []
    env = os.environ.get("ISSUE_TEXT") or os.environ.get("PROBLEM_STATEMENT")
    if env:
        chunks.append(env)
    for rel in ISSUE_CANDIDATES:
        path = rel if rel.startswith("/") else os.path.join(root, rel)
        if os.path.isfile(path):
            try:
                chunks.append(open(path, encoding="utf-8", errors="replace").read()[:20000])
            except OSError:
                pass
    # Common ADK / harness drop locations
    for path in ("/tmp/ISSUE_TEXT", "/tmp/problem.txt", os.path.join(root, ".swegemma_issue.txt")):
        if os.path.isfile(path):
            try:
                chunks.append(open(path, encoding="utf-8", errors="replace").read()[:20000])
            except OSError:
                pass
    return "\n".join(chunks)


def extract_contract_tokens(text):
    """Quoted strings, *Error/*Exception names, HTTP status codes from issue/tests."""
    if not text:
        return {"strings": [], "exceptions": [], "status_codes": []}
    strings = []
    for m in QUOTE_RE.finditer(text):
        raw = m.group(0)[1:-1]
        if 3 <= len(raw) <= 120 and not raw.startswith("http"):
            # skip pure paths / imports noise
            if re.search(r"[A-Za-z]", raw):
                strings.append(raw)
    # prefer distinctive strings
    strings = sorted(set(strings), key=len, reverse=True)[:30]
    exceptions = sorted(set(EXC_RE.findall(text)))
    codes = sorted(set(HTTP_RE.findall(text)))
    return {"strings": strings, "exceptions": exceptions, "status_codes": codes}


def issue_contract_check(root, diff_text, pytest_tail=""):
    issue = load_issue_text(root)
    source = issue
    if not source.strip():
        source = pytest_tail or ""
        source_kind = "pytest_output"
    else:
        source_kind = "issue_prompt"
        if pytest_tail:
            source = source + "\n" + pytest_tail
            source_kind = "issue_prompt+pytest"
    tokens = extract_contract_tokens(source)
    # Only flag tokens that look like contracts (exceptions always; status codes;
    # quoted strings that appear near Error/assert/match language in source)
    expected_exc = tokens["exceptions"]
    expected_codes = tokens["status_codes"]
    expected_strs = []
    for s in tokens["strings"]:
        # keep strings that appear in raise/assert/match context nearby in source
        if re.search(r"(raise|assert|match|message|detail|ValueError|TypeError|HTTPException).{0,80}%s" % re.escape(s[:40]), source, re.I | re.S):
            expected_strs.append(s)
        elif any(k in s.lower() for k in ("error", "must", "expected", "invalid", "required", "missing")):
            expected_strs.append(s)
    expected_strs = expected_strs[:12]

    # Modified lines only (added lines in diff)
    added = "\n".join(
        ln[1:] for ln in diff_text.splitlines()
        if ln.startswith("+") and not ln.startswith("+++")
    )
    missing = []
    for exc in expected_exc:
        if exc not in added and exc not in diff_text:
            # only flag if issue clearly expects raising/catching it
            if re.search(r"(raise|except|pytest\.raises|match).{0,40}%s" % re.escape(exc), source):
                missing.append({"kind": "exception", "token": exc})
    for code in expected_codes:
        if code not in added:
            # require status-like context
            if re.search(r"(status|HTTP|code).{0,30}%s|%s.{0,30}(status|HTTP)" % (code, code), source, re.I):
                missing.append({"kind": "status_code", "token": code})
    for s in expected_strs:
        if s not in added:
            missing.append({"kind": "error_string", "token": s[:160]})

    triggered = bool(missing)
    notice = ""
    if triggered:
        lines = [
            "ISSUE CONTRACT & ERROR-STRING CHECK: expected tokens missing from modified lines (source=%s):"
            % source_kind
        ]
        for m in missing[:20]:
            lines.append("  - [%s] %r" % (m["kind"], m["token"]))
        notice = "\n".join(lines)
        print(notice, file=sys.stderr)
    return {
        "triggered": triggered,
        "notice": notice,
        "source_kind": source_kind,
        "expected": {
            "exceptions": expected_exc,
            "status_codes": expected_codes,
            "strings": expected_strs,
        },
        "missing": missing[:20],
    }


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

    # Clean-diff: flag tests/ edits
    test_edits = [c for c in changed if is_test_path(c)]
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
            ["-x", "-q", "--tb=short", "-p", "no:cacheprovider"],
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

    rc_d, diff_text, _ = sh(["git", "-C", root, "diff", "HEAD"], timeout=15)
    if rc_d not in (0, 1):
        diff_text = ""
    names = modified_names_from_diff(diff_text)
    twin = twin_parallel_check(root, names, diff_text)
    # Mine assertions via pytest -vv when ISSUE_TEXT is absent
    contract_source_tail = pytest.get("tail") or ""
    if tests and not load_issue_text(root).strip():
        _rc_vv, out_vv, err_vv = sh(
            ["python3", "-m", "pytest"] + tests +
            ["-vv", "--tb=short", "-p", "no:cacheprovider", "-x"],
            timeout=min(a.timeout, 45),
            cwd=root,
        )
        contract_source_tail = ((out_vv or "") + "\n" + (err_vv or ""))[-2500:]
    contract = issue_contract_check(root, diff_text, pytest_tail=contract_source_tail)

    print(json.dumps({
        "diff_files": changed,
        "clean_diff": (not test_edits),
        "test_edits": test_edits[:10],
        "compile_ok": not compile_errors,
        "compile_errors": compile_errors[:3],
        "test_files": tests,
        "pytest": pytest,
        "untracked": untracked[:10],
        "twin_parallel_check": twin,
        "issue_contract_check": {
            "triggered": contract["triggered"],
            "notice": contract["notice"],
            "source_kind": contract["source_kind"],
            "missing": contract["missing"],
            "expected_summary": {
                "exceptions": contract["expected"]["exceptions"][:10],
                "status_codes": contract["expected"]["status_codes"][:10],
                "strings": contract["expected"]["strings"][:8],
            },
        },
    }))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"error": "%s: %s" % (type(exc).__name__, exc)[:200]}))
        sys.exit(0)
