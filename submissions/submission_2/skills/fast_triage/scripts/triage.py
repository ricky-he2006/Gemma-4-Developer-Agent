#!/usr/bin/env python3
"""Fast repo triage: keywords -> candidate files, symbols, line hits, tests.
Pure stdlib, finishes in <5 s.  Usage: python3 /tmp/t.py KW1 KW2 [--test NAME]
"""
import os, re, sys, time

W = os.environ.get("TRIAGE_ROOT", "/workspace")
argv = sys.argv[1:]
test_kw = None
if "--test" in argv:
    test_kw = argv[argv.index("--test") + 1]
    argv = [a for a in argv if a != "--test" and a != test_kw]
kws = [a for a in argv if a][:6]
t0 = time.time()
files = {}
for root, dirs, fs in os.walk(W):
    dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", "build", "dist"}]
    if time.time() - t0 > 4:
        break
    for f in fs:
        if f.endswith(".py"):
            files[os.path.relpath(os.path.join(root, f), W)] = os.path.join(root, f)
scored = []
for rel, full in files.items():
    try:
        src = open(full, encoding="utf-8", errors="ignore").read()
    except OSError:
        continue
    n = sum(src.count(k) for k in kws)
    if n:
        scored.append((n, rel))
scored.sort(key=lambda x: (-x[0], x[1]))
top = scored[:12]
print(f"TRIAGE kws={kws} files={len(files)} t={time.time() - t0:.1f}s")
print("TOP FILES")
for n, rel in top:
    print(f"  {n:3d}  {rel}")
print("SYMBOLS")
for n, rel in top[:6]:
    try:
        for i, ln in enumerate(open(files[rel], encoding="utf-8", errors="ignore"), 1):
            m = re.match(r"(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)", ln.strip())
            if m and any(k in m.group(2) for k in kws):
                print(f"  {rel}:{i}  {m.group(1)} {m.group(2)}")
    except OSError:
        pass
print("LINE HITS")
for n, rel in top[:4]:
    shown = 0
    try:
        for i, ln in enumerate(open(files[rel], encoding="utf-8", errors="ignore"), 1):
            s = ln.strip()
            if s and any(k in s for k in kws):
                print(f"  {rel}:{i}  {s[:90]}")
                shown += 1
                if shown >= 4:
                    break
    except OSError:
        pass
tk = kws + ([test_kw] if test_kw else [])
tests = []
for rel, full in files.items():
    if not any(p in {"tests", "test", "testing"} for p in rel.split(os.sep)):
        continue
    try:
        n = sum(open(full, encoding="utf-8", errors="ignore").read().count(k) for k in tk)
    except OSError:
        continue
    if n:
        tests.append((n, rel))
tests.sort(key=lambda x: (-x[0], x[1]))
print("TESTS")
for n, rel in tests[:8]:
    print(f"  {n:3d}  {rel}")
