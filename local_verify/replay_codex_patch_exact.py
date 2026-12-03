#!/usr/bin/env python3
"""Re-evaluate an immutable Codex patch against its exact captured snapshot.

This is evaluator-only: it never launches a solver and writes to a fresh output
directory. The task's gold test patch is mounted only into the isolated
evaluator container.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "gemma-4-developer-agent"
HERE = ROOT / "local_verify"
IMAGE = "gemma4-sandbox:local"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_root", type=Path, help="Codex run directory with manifest and snapshots/")
    ap.add_argument("task_id")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--output-root", type=Path, required=True, help="fresh, nonexistent result directory")
    args = ap.parse_args()

    run_root = args.run_root.resolve()
    out = args.output_root.resolve()
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output directory: {out}")
    run_manifest_path = run_root / "manifest.json"
    task_dir = run_root / args.task_id / f"attempt_{args.attempt}"
    snapshot = run_root / "snapshots" / f"{args.task_id}.tgz"
    patch = task_dir / "final.diff"
    source_metadata = task_dir / "metadata.json"
    for p in (run_manifest_path, snapshot, patch, source_metadata):
        if not p.is_file():
            raise SystemExit(f"required exact-run artifact missing: {p}")
    source_run = json.loads(run_manifest_path.read_text())
    source_meta = json.loads(source_metadata.read_text())
    if args.task_id not in source_run.get("tasks", []):
        raise SystemExit("task is not named in source pre-run manifest")
    if source_meta.get("task_id") != args.task_id or source_meta.get("attempt") != args.attempt:
        raise SystemExit("metadata task/attempt mismatch")
    source_task_snapshot = source_run.get("task_snapshots", {}).get(args.task_id, {})
    expected_snapshot_sha = source_meta.get("snapshot_archive_sha256") or source_task_snapshot.get("snapshot_sha256")
    if expected_snapshot_sha != sha(snapshot):
        raise SystemExit("captured snapshot hash does not match the attempt metadata")
    if source_meta.get("base_commit") != source_task_snapshot.get("base_commit"):
        raise SystemExit("base commit does not match the pre-run manifest")

    expected_patch_sha = None
    v2_audit = ROOT / "gemma4-swe" / "data" / "improvement_program_v1" / "codex_teacher_batch_v2_audit.json"
    if v2_audit.is_file():
        for row in json.loads(v2_audit.read_text()).get("tasks", []):
            if row.get("task_id") == args.task_id and row.get("attempt_id") == source_meta.get("attempt_id"):
                expected_patch_sha = row.get("patch_sha256")
                break
    if expected_patch_sha and expected_patch_sha != sha(patch):
        raise SystemExit("captured patch hash does not match the audit record")

    task = None
    with (PKG / "tasks.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("instance_id") == args.task_id:
                task = row
                break
    if task is None:
        raise SystemExit("task not found")
    split = json.loads((HERE / "split.json").read_text())
    if args.task_id not in set(split["dev"]) - set(split["val"]):
        raise SystemExit("refusing non-DEVELOPMENT task")

    out.mkdir(parents=True)
    data = out / "data"
    wheels = out / "runtime_wheels"
    evaluator_out = out / "evaluator"
    data.mkdir()
    wheels.mkdir()
    evaluator_out.mkdir()
    task_jsonl = data / "tasks.jsonl"
    # Test/gold patch is passed only to the evaluator-side input, never a solver.
    task_jsonl.write_text(json.dumps(task) + "\n")
    patch_copy = data / "patch.diff"
    shutil.copy2(patch, patch_copy)

    wheel_sources = [PKG / "wheels", HERE / "offline_wheels", run_root / "runtime_wheels"]
    for src in wheel_sources:
        if not src.is_dir():
            continue
        for wheel in src.glob("*.whl"):
            dst = wheels / wheel.name
            if dst.exists() and sha(dst) != sha(wheel):
                raise SystemExit(f"wheel filename collision with different contents: {wheel.name}")
            if not dst.exists():
                shutil.copy2(wheel, dst)

    image = docker("image", "inspect", "--format", "{{.Id}}", IMAGE)
    if image.returncode:
        raise SystemExit(f"evaluator image unavailable: {image.stderr[-1000:]}")
    image_id = image.stdout.strip()
    evaluator = HERE / "codex_teacher_evaluator.py"
    original_evaluator = HERE / "in_container.py"
    setup = PKG / "sandbox" / "setup.py"
    manifest = {
        "replay_id": f"exact_patch_replay_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{uuid.uuid4().hex[:8]}",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_run_root": str(run_root),
        "source_experiment_id": source_meta.get("experiment_id"),
        "source_attempt_id": source_meta.get("attempt_id"),
        "task_id": args.task_id,
        "split": "DEVELOPMENT",
        "base_commit": source_meta["base_commit"],
        "snapshot_sha256": sha(snapshot),
        "patch_sha256": sha(patch),
        "patch_bytes": patch.stat().st_size,
        "teacher_rerun": False,
        "gold_or_test_patch_passed_to_solver": False,
        "gold_or_test_patch_passed_to_evaluator": True,
        "evaluator_image_id": image_id,
        "evaluator_sha256": sha(evaluator),
        "original_evaluator_sha256": sha(original_evaluator),
        "setup_sha256": sha(setup),
        "runtime_wheels": [
            {"filename": p.name, "sha256": sha(p)} for p in sorted(wheels.glob("*.whl"))
        ],
        "pre_evaluation_manifest": True,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    docker_args = [
        "run", "--rm", "--name", f"g4patchreplay_{uuid.uuid4().hex[:10]}",
        "-e", "VERIFY_MODE=agent",
        "-v", f"{wheels}:/wheels:ro",
        "-v", f"{task_jsonl}:/data/tasks.jsonl:ro",
        "-v", f"{setup}:/sandbox/setup.py:ro",
        "-v", f"{snapshot}:/data/snapshot.tgz:ro",
        "-v", f"{patch_copy}:/data/patch.diff:ro",
        "-v", f"{original_evaluator}:/opt/verify/original_evaluator.py:ro",
        "-v", f"{evaluator}:/opt/verify/codex_teacher_evaluator.py:ro",
        "-v", f"{evaluator_out}:/out",
        IMAGE, "python3", "/opt/verify/codex_teacher_evaluator.py", args.task_id,
    ]
    started = time.monotonic()
    result = docker(*docker_args)
    elapsed = time.monotonic() - started
    (out / "docker.stdout.log").write_text(result.stdout)
    (out / "docker.stderr.log").write_text(result.stderr)
    report_path = evaluator_out / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else None
    final = {
        "replay_id": manifest["replay_id"],
        "task_id": args.task_id,
        "source_attempt_id": source_meta.get("attempt_id"),
        "snapshot_sha256": manifest["snapshot_sha256"],
        "patch_sha256": manifest["patch_sha256"],
        "docker_exit_code": result.returncode,
        "runtime_seconds": elapsed,
        "evaluator_report": report,
    }
    (out / "result.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final, indent=2))
    return 0 if report and report.get("resolved") else 1


if __name__ == "__main__":
    raise SystemExit(main())
