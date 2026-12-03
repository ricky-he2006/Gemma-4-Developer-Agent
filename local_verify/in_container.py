#!/usr/bin/env python3
"""Phase-2 (Container B) verification replica, runs INSIDE the sandbox.

Mirrors swegemma's verify_task sequence (HARNESS_README.md §8.2):
  1. extract snapshot into /workspace (snapshot carries git history to base_commit)
  2. baseline commit ("eval_baseline")
  3. install editable package + repo test-deps from /wheels (sandbox/setup.py)
  4. apply agent patch (4-pass resilient git apply, then GNU patch fallbacks)
  5. reset protected test/runner-config files touched by the agent patch
  6. apply test_patch
  7. refresh pytest.ini/conftest (setup.py --fast-path)
  8. hermetic pytest on the test_patch target files with JUnit XML
  9. resolved = exit 0 AND junit valid AND every test function defined by
     test_patch explicitly passed (not skipped/failed/errored)

Inputs (mounted):
  /data/tasks.jsonl   task definitions
  /data/snapshot.tgz  repo snapshot for the task
  /data/patch.diff    agent patch (empty file = baseline mode)
Outputs (mounted to /out):
  report.json, junit.xml, pytest.log
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

WS = Path("/workspace")
WHEELS = Path("/wheels")
SETUP_PY = Path("/sandbox/setup.py")
OUT = Path("/out")

RUNNER_CONFIGS = {
    "conftest.py", "pytest.ini", "pyproject.toml", "tox.ini", "setup.cfg",
    ".pytest.ini", "sitecustomize.py", "usercustomize.py",
    "_swegemma_stubs.py",
}


def sh(cmd, timeout=900, env_extra=None):
    """Run a command list (or bash -c string). Return (exit_code, combined_output)."""
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    if isinstance(cmd, str):
        args = ["/bin/bash", "-c", cmd]
    else:
        args = cmd
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, env=env)
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode, out
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else e.stdout or "") + \
              ((e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else e.stderr or "")
        return -1, out + "\n[TIMEOUT]"


def load_task(task_id: str) -> dict:
    with open("/data/tasks.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            t = json.loads(line)
            if t.get("instance_id") == task_id:
                return t
    sys.exit(f"ERROR: task {task_id} not found in /data/tasks.jsonl")


def extract_snapshot(task: dict) -> None:
    """Extract snapshot tgz into /workspace, locating the git repo root."""
    snap = Path("/data/snapshot.tgz")
    if not snap.exists():
        sys.exit(f"ERROR: snapshot missing: {snap} (expected {task['repo'].split('/')[1]}_{task['instance_id'].rsplit('_', 1)[-1]}.tgz)")
    staging = Path(tempfile.mkdtemp(prefix="snap_"))
    with tarfile.open(snap, "r:gz") as tf:
        tf.extractall(staging, filter="data")
    # locate the git root: staging itself, its single child, or depth-2 search
    if (staging / ".git").exists():
        repo_root = staging
    else:
        children = [p for p in staging.iterdir() if not p.name.startswith(".")]
        if len(children) == 1 and (children[0] / ".git").exists():
            repo_root = children[0]
        else:
            found = None
            for git in staging.rglob(".git"):
                if git.is_dir() or git.is_file():
                    found = git.parent
                    break
            if found is None:
                sys.exit("ERROR: no .git found inside snapshot archive")
            repo_root = found
    WS.mkdir(parents=True, exist_ok=True)
    for entry in WS.iterdir():
        if entry.name != ".keep":
            shutil.rmtree(entry, ignore_errors=True) if entry.is_dir() else entry.unlink(missing_ok=True)
    for entry in repo_root.iterdir():
        shutil.move(str(entry), str(WS / entry.name))
    shutil.rmtree(staging, ignore_errors=True)
    if not (WS / ".git").exists():
        sys.exit("ERROR: /workspace/.git missing after extraction")


def git(*args, timeout=300):
    return sh(["git", "-C", str(WS), *args], timeout=timeout)


def baseline_commit() -> None:
    git("config", "user.email", "agent@eval")
    git("config", "user.name", "Agent")
    git("add", "-A", timeout=600)
    rc, out = git("commit", "-m", "eval_baseline", "--allow-empty", "-q", timeout=600)
    if rc != 0:
        sys.exit(f"ERROR: baseline commit failed: {out}")


def install_deps(repo: str) -> str:
    """Full sandbox/setup.py run (slow path: resolves this repo's wheels)."""
    rc, out = sh([sys.executable, str(SETUP_PY), repo], timeout=1800)
    if rc != 0:
        # non-fatal: harness tolerates setup failures (|| true), but report them
        print(f"WARNING: setup.py rc={rc}\n{out[-2000:]}", file=sys.stderr)
    return out


def patch_files(patch_text: str) -> list[str]:
    """Repo-relative paths touched by a unified diff (a/ and b/ sides)."""
    paths = set()
    for line in patch_text.splitlines():
        m = re.match(r"^(?:---|\+\+\+) (?:a|b)/(.+)$", line)
        if m:
            p = m.group(1).strip()
            if p and p != "/dev/null":
                paths.add(p)
    return sorted(paths)


def apply_patch_ladder(patch_path: Path, label: str) -> bool:
    """Resilient apply: git apply with progressive flags, then GNU patch -p1/-p0."""
    attempts = [
        ["git", "-C", str(WS), "apply", "--unsafe-paths", str(patch_path)],
        ["git", "-C", str(WS), "apply", "--unsafe-paths", "-3", str(patch_path)],
        ["git", "-C", str(WS), "apply", "--unsafe-paths",
         "--ignore-space-change", "--ignore-whitespace", str(patch_path)],
        ["git", "-C", str(WS), "apply", "--unsafe-paths", "--recount", str(patch_path)],
        ["patch", "-p1", "--batch", "--forward", "-l", "-i", str(patch_path)],
        ["patch", "-p0", "--batch", "--forward", "-l", "-i", str(patch_path)],
    ]
    for i, cmd in enumerate(attempts, 1):
        rc, out = sh(cmd, timeout=600)
        if rc == 0:
            print(f"[{label}] applied on attempt {i}: {' '.join(cmd[:3])} ...", file=sys.stderr)
            return True
    print(f"[{label}] FAILED all apply attempts:\n{out[-2000:]}", file=sys.stderr)
    return False


def is_protected_test_path(p: str) -> bool:
    name = p.split("/")[-1]
    parts = p.split("/")
    if name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")):
        return True
    if name.endswith(".py") and any(d in ("tests", "test", "testing") for d in parts[:-1]):
        return True
    return False


def is_runner_config(p: str) -> bool:
    name = p.split("/")[-1]
    return name in RUNNER_CONFIGS or name.endswith(".pth")


def reset_protected(test_patch_text: str, agent_patch_text: str) -> None:
    tp_files = set(patch_files(test_patch_text))
    ap_files = set(patch_files(agent_patch_text))
    protected = set(tp_files)
    protected |= {p for p in ap_files if is_protected_test_path(p)}
    protected |= {p for p in ap_files if is_runner_config(p)}
    protected = sorted(protected)
    if not protected:
        return
    # harness uses `... || true` — failures here are non-fatal
    sh(["git", "-C", str(WS), "checkout", "HEAD", "--", *protected], timeout=300)
    sh(["git", "-C", str(WS), "clean", "-f", "--", *protected], timeout=300)
    print(f"[reset] protected files: {protected}", file=sys.stderr)


def required_test_functions(test_patch_text: str) -> set[str]:
    fns = set()
    for line in test_patch_text.splitlines():
        if line.startswith("+"):
            m = re.match(r"^\+async def (test_\w+)|^\+def (test_\w+)", line)
            if m:
                fns.add(m.group(1) or m.group(2))
    return fns


def run_pytest(targets: list[str]) -> tuple[int, str]:
    junit = OUT / "junit.xml"
    cmd = (
        f"cd {WS} && PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -m pytest "
        + " ".join(targets)
        + f" --junitxml={junit} -p no:anyio -p no:inline-snapshot "
        + "-p no:inline_snapshot -o timeout=0 "
        + '-o python_classes="Test* *Test" -q'
    )
    rc, out = sh(cmd, timeout=1800)
    (OUT / "pytest.log").write_text(out, encoding="utf-8", errors="replace")
    return rc, out


def parse_junit(junit: Path) -> dict:
    """Return {total, passed, failed, errored, skipped, cases: {id: status}}."""
    result = {"total": 0, "passed": 0, "failed": 0, "errored": 0, "skipped": 0, "cases": {}}
    if not junit.exists():
        return result
    try:
        root = ET.parse(junit).getroot()
    except ET.ParseError:
        return result
    suites = [root] if root.tag == "testsuite" else root.iter("testsuite")
    for suite in suites:
        for tc in suite.iter("testcase"):
            cid = f"{tc.get('classname', '')}::{tc.get('name', '')}"
            status = "passed"
            if tc.find("failure") is not None:
                status = "failed"
            elif tc.find("error") is not None:
                status = "errored"
            elif tc.find("skipped") is not None:
                status = "skipped"
            result["total"] += 1
            result[status] += 1
            result["cases"][cid] = status
    return result


def main() -> int:
    task_id = sys.argv[1] if len(sys.argv) > 1 else None
    if not task_id:
        sys.exit("usage: in_container.py <task_id>")
    OUT.mkdir(parents=True, exist_ok=True)
    task = load_task(task_id)
    repo = task["repo"]
    test_patch_text = task.get("test_patch", "")

    patch_file = Path("/data/patch.diff")
    agent_patch = patch_file.read_text(encoding="utf-8") if patch_file.exists() else ""
    mode = "oracle" if os.environ.get("VERIFY_MODE") == "oracle" else (
        "baseline" if not agent_patch.strip() else "agent")

    extract_snapshot(task)
    baseline_commit()
    install_deps(repo)

    if agent_patch.strip():
        p = OUT / "agent_patch.diff"
        if not agent_patch.endswith("\n"):
            agent_patch += "\n"
        p.write_text(agent_patch, encoding="utf-8")
        if not apply_patch_ladder(p, "agent"):
            report = {"task": task_id, "resolved": False, "mode": mode,
                      "error": "failed to apply agent patch"}
            (OUT / "report.json").write_text(json.dumps(report, indent=2))
            return 1

    reset_protected(test_patch_text, agent_patch)

    tp = OUT / "test_patch.diff"
    if test_patch_text and not test_patch_text.endswith("\n"):
        test_patch_text += "\n"
    tp.write_text(test_patch_text, encoding="utf-8")
    if not apply_patch_ladder(tp, "test"):
        report = {"task": task_id, "resolved": False, "mode": mode,
                  "error": "failed to apply test_patch"}
        (OUT / "report.json").write_text(json.dumps(report, indent=2))
        return 1

    # refresh pytest.ini / conftest (harness re-runs fast-path before pytest)
    sh([sys.executable, str(SETUP_PY), "--fast-path", repo], timeout=300)

    targets = [p for p in patch_files(test_patch_text)
               if p.endswith(".py") and is_protected_test_path(p)]
    if not targets:
        sys.exit("ERROR: no test target files found in test_patch")
    print(f"[pytest] targets: {targets}", file=sys.stderr)
    rc, out = run_pytest(targets)

    junit = parse_junit(OUT / "junit.xml")
    required = sorted(required_test_functions(test_patch_text))
    # map required functions -> junit case ids whose test name starts with fn
    missing, not_passed = [], []
    for fn in required:
        hits = [(cid, st) for cid, st in junit["cases"].items()
                if cid.split("::")[-1].startswith(fn)]
        if not hits:
            missing.append(fn)
        elif any(st != "passed" for _, st in hits):
            not_passed.append((fn, {cid: st for cid, st in hits}))

    resolved = (
        rc == 0
        and junit["total"] > 0
        and junit["failed"] == 0
        and junit["errored"] == 0
        and not missing
        and not not_passed
    )
    report = {
        "task": task_id,
        "repo": repo,
        "mode": mode,
        "resolved": resolved,
        "pytest_exit_code": rc,
        "junit": {k: junit[k] for k in ("total", "passed", "failed", "errored", "skipped")},
        "required_functions": required,
        "required_missing": missing,
        "required_not_passed": not_passed,
        "patch_chars": len(agent_patch),
        "targets": targets,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: report[k] for k in
                      ("task", "mode", "resolved", "pytest_exit_code", "junit")}, indent=2))
    return 0 if resolved else 2


if __name__ == "__main__":
    sys.exit(main())
