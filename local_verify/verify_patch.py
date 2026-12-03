#!/usr/bin/env python3
"""Local Phase-2 patch verification — NO model required.

Reproduces the competition's Container B scoring exactly (apply patch ->
reset protected files -> apply test_patch -> hermetic pytest -> JUnit XML
check) inside a Docker container built from the competition's public
sandbox image. This is how you iterate on patches locally instead of
re-uploading to Kaggle.

Modes per task:
  --oracle    verify the GOLD patch from tasks.jsonl (pipeline sanity: must resolve)
  --baseline  no agent patch (sanity: must FAIL — proves the tests are live)
  --patch F   verify any candidate diff (from Kaggle, a local agent, or hand-made)

Usage:
  python local_verify/verify_patch.py --list
  python local_verify/verify_patch.py fastapi_15661 --oracle
  python local_verify/verify_patch.py fastapi_15661 --baseline
  python local_verify/verify_patch.py fastapi_15661 --patch my_fix.diff
  python local_verify/verify_patch.py --all --oracle --limit 5

Exit codes: 0 = resolved as expected, 1 = resolved opposite of expected,
            2 = infrastructure/apply failure.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT / "gemma-4-developer-agent"
IMAGE = "gemma4-sandbox:local"
RESULTS = ROOT / "results" / "local_verify"


def docker(*args, timeout=1800) -> tuple[int, str, str]:
    try:
        p = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout or "", p.stderr or ""
    except FileNotFoundError:
        sys.exit("ERROR: docker not found on PATH — install Docker Desktop first.")
    except subprocess.TimeoutExpired:
        return -1, "", "docker command timed out"


def docker_available() -> bool:
    rc, _, _ = docker("version", "--format", "{{.Server.Version}}", timeout=30)
    return rc == 0


def ensure_image() -> None:
    rc, _, _ = docker("image", "inspect", IMAGE)
    if rc == 0:
        return
    print(f"Building {IMAGE} (one-time, ~2-5 min)...", flush=True)
    rc, out, err = docker("build", "-f", str(HERE / "Dockerfile.local"),
                          "-t", IMAGE, str(PKG))
    if rc != 0:
        sys.exit(f"docker build failed:\n{err[-3000:]}")
    print("Image ready.", flush=True)


def read_tasks() -> list[dict]:
    tasks = []
    with open(PKG / "tasks.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                tasks.append(json.loads(line))
    return tasks


def load_task(task_id: str) -> dict:
    for t in read_tasks():
        if t["instance_id"] == task_id:
            return t
    sys.exit(f"ERROR: task {task_id} not found in tasks.jsonl")


def snapshot_path(task: dict) -> Path:
    return PKG / "snapshots" / f"{task['repo'].split('/')[1]}_{task['instance_id'].rsplit('_', 1)[-1]}.tgz"


def run_one(task_id: str, mode: str, patch_text: str) -> dict | None:
    task = load_task(task_id)
    snap = snapshot_path(task)
    if not snap.exists():
        print(f"  {task_id}: MISSING SNAPSHOT {snap.name} — skipped")
        return None

    outdir = RESULTS / task_id
    if outdir.exists():
        shutil.rmtree(outdir)
    data = outdir / "_data"
    data.mkdir(parents=True)
    (data / "patch.diff").write_text(patch_text, encoding="utf-8")

    cmd = [
        "run", "--rm", "--name", f"g4v_{task_id}",
        "-e", f"VERIFY_MODE={mode}",
        "-v", f"{PKG / 'wheels'}:/wheels:ro",
        "-v", f"{PKG / 'tasks.jsonl'}:/data/tasks.jsonl:ro",
        "-v", f"{PKG / 'sandbox' / 'setup.py'}:/sandbox/setup.py:ro",
        "-v", f"{snap}:/data/snapshot.tgz:ro",
        "-v", f"{data / 'patch.diff'}:/data/patch.diff:ro",
        "-v", f"{HERE / 'in_container.py'}:/opt/verify/in_container.py:ro",
        "-v", f"{outdir}:/out",
        IMAGE, "python3", "/opt/verify/in_container.py", task_id,
    ]
    print(f"  {task_id} ({mode}) running...", flush=True)
    rc, out, err = docker(*cmd)

    report_file = outdir / "report.json"
    if not report_file.exists():
        print(f"  {task_id}: NO REPORT — container rc={rc}\n{out[-1500:]}\n{err[-1500:]}", file=sys.stderr)
        return None
    report = json.loads(report_file.read_text(encoding="utf-8"))
    return report


def summarize(report: dict, expected_resolved: bool | None) -> tuple[str, int]:
    """Return (human_line, exit_code) for one report."""
    task = report.get("task", "?")
    resolved = report.get("resolved")
    if "error" in report:
        return f"{task}: INFRA FAIL — {report['error']}", 2
    junit = report.get("junit", {})
    line = (f"{task}: resolved={resolved}  pytest_exit={report.get('pytest_exit_code')}  "
            f"junit={junit.get('total')}t/{junit.get('passed')}p/{junit.get('failed')}f/"
            f"{junit.get('errored')}e/{junit.get('skipped')}s  patch={report.get('patch_chars')}chars")
    if report.get("required_missing"):
        line += f"  MISSING_TESTS={report['required_missing']}"
    if report.get("required_not_passed"):
        line += f"  NOT_PASSED={[f for f, _ in report['required_not_passed']]}"
    if expected_resolved is None:
        return line, (0 if resolved else 1)
    ok = (resolved == expected_resolved)
    tag = "PASS" if ok else "MISMATCH"
    return f"{line}  [{tag} expected resolved={expected_resolved}]", (0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="*", help="task id(s), e.g. fastapi_15661")
    ap.add_argument("--list", action="store_true", help="list available tasks and exit")
    ap.add_argument("--all", action="store_true", help="run every task (combine with --repo/--limit)")
    ap.add_argument("--repo", help="only tasks of this repo (fastapi|rich|requests|httpx)")
    ap.add_argument("--limit", type=int, help="cap number of tasks to run")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--oracle", action="store_true", help="verify the gold patch (must resolve)")
    mode.add_argument("--baseline", action="store_true", help="no agent patch (must fail)")
    mode.add_argument("--patch", type=str, help="path to a candidate diff to verify")
    args = ap.parse_args()

    if args.list:
        for t in read_tasks():
            print(f"{t['instance_id']:<16} {t['repo']:<16} base={t['base_commit'][:10]}")
        return

    if not (args.tasks or args.all):
        ap.error("provide task id(s) or --all")
    if not (args.oracle or args.baseline or args.patch):
        ap.error("pick a mode: --oracle, --baseline, or --patch FILE")

    if not docker_available():
        sys.exit("ERROR: Docker daemon not reachable. Start Docker Desktop and retry.")
    ensure_image()

    tasks = read_tasks()
    if args.repo:
        tasks = [t for t in tasks if t["repo"].startswith(args.repo)]
    if args.tasks:
        wanted = set(args.tasks)
        tasks = [t for t in tasks if t["instance_id"] in wanted]
        missing = wanted - {t["instance_id"] for t in tasks}
        if missing:
            sys.exit(f"ERROR: unknown task(s): {sorted(missing)}")
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        sys.exit("ERROR: no tasks matched")

    if args.patch:
        patch_text = Path(args.patch).read_text(encoding="utf-8")
        mode_name, expected = "agent", None
    elif args.oracle:
        mode_name, expected = "oracle", True
    else:
        mode_name, expected = "baseline", False

    codes: list[int] = []
    print(f"Running {len(tasks)} task(s), mode={mode_name} ...")
    for t in tasks:
        patch_text = t["patch"] if args.oracle else ("" if args.baseline else patch_text)
        report = run_one(t["instance_id"], mode_name, patch_text)
        if report is None:
            codes.append(2)
            continue
        line, code = summarize(report, expected)
        print(line, flush=True)
        codes.append(code)

    ok = sum(1 for c in codes if c == 0)
    print(f"\n== {ok}/{len(codes)} as expected ==  (artifacts under results/local_verify/<task>/)")
    sys.exit(0 if all(c == 0 for c in codes) else 1)


if __name__ == "__main__":
    main()
