#!/usr/bin/env python3
"""Replay a provenance-complete candidate patch on its exact recorded snapshot.

Evaluator-only. Uses failure_matrix.json plus a pre-run manifest to bind task,
attempt, checkpoint, snapshot and patch. Writes to a fresh directory and never
launches a model.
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
MATRIX = ROOT / "gemma4-swe/data/improvement_program_v1/failure_matrix.json"
IMAGE = "gemma4-sandbox:local"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment_root", type=Path)
    ap.add_argument("task_id")
    ap.add_argument("--output-root", type=Path, required=True)
    args = ap.parse_args()
    exp = args.experiment_root.resolve()
    out = args.output_root.resolve()
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output directory: {out}")

    manifest_path = exp / "manifest.pre_run.json"
    if not manifest_path.is_file():
        raise SystemExit(f"pre-run manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    tid = args.task_id
    if tid not in manifest.get("task_ids", []):
        raise SystemExit("task is not in the experiment's pre-run task list")
    if manifest.get("split") != "DEVELOPMENT" or tid in set(manifest.get("clean_heldout_task_ids", [])):
        raise SystemExit("refusing non-DEVELOPMENT or held-out task")

    row = next((x for x in json.loads(MATRIX.read_text())["rows"] if x["task_id"] == tid), None)
    candidate = (row or {}).get("candidate_C_full_development", {})
    if candidate.get("experiment_id") != manifest.get("experiment_id"):
        raise SystemExit("failure-matrix task record is not from this experiment")
    snapshot_record = manifest.get("task_snapshots", {}).get(tid, {})
    snapshot = ROOT / candidate["snapshot_path"]
    patch = exp / candidate["final_patch_path"]
    if not snapshot.is_file() or not patch.is_file():
        raise SystemExit("exact recorded snapshot or patch file is missing")
    if sha(snapshot) != snapshot_record.get("sha256") or sha(snapshot) != candidate.get("snapshot_sha256"):
        raise SystemExit("snapshot hash does not match both pre-run and task audit records")
    if sha(patch) != candidate.get("final_patch_sha256"):
        raise SystemExit("patch hash does not match failure-matrix record")
    if candidate.get("checkpoint_sha256") != manifest.get("adapter_sha256"):
        raise SystemExit("task checkpoint hash does not match pre-run adapter hash")
    if candidate.get("attempt_id") != f"{manifest['experiment_id']}:{tid}:1":
        raise SystemExit("attempt identifier does not match the experiment/task")
    if candidate.get("exact_same_attempt_patch_evaluator_binding") is not True:
        raise SystemExit("source result does not prove same-attempt patch/evaluator binding")
    if candidate.get("evaluator_resolved") is not False:
        raise SystemExit("this replay path is intended for recorded baseline failures only")

    task = None
    with (PKG / "tasks.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            t = json.loads(line)
            if t.get("instance_id") == tid:
                task = t
                break
    if task is None:
        raise SystemExit("task inventory entry is missing")
    split = json.loads((HERE / "split.json").read_text())
    if tid not in set(split["dev"]) - set(split["val"]):
        raise SystemExit("refusing non-DEVELOPMENT task")

    out.mkdir(parents=True)
    data, wheels, evaluator_out = out / "data", out / "runtime_wheels", out / "evaluator"
    data.mkdir(); wheels.mkdir(); evaluator_out.mkdir()
    task_jsonl = data / "tasks.jsonl"
    task_jsonl.write_text(json.dumps(task) + "\n")
    patch_copy = data / "patch.diff"
    shutil.copy2(patch, patch_copy)
    for src in (PKG / "wheels", HERE / "offline_wheels"):
        for wheel in src.glob("*.whl"):
            dst = wheels / wheel.name
            if dst.exists() and sha(dst) != sha(wheel):
                raise SystemExit(f"wheel filename collision: {wheel.name}")
            if not dst.exists(): shutil.copy2(wheel, dst)

    image = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE], capture_output=True, text=True)
    if image.returncode:
        raise SystemExit(f"evaluator image unavailable: {image.stderr[-1000:]}")
    evaluator, original = HERE / "codex_teacher_evaluator.py", HERE / "in_container.py"
    setup = PKG / "sandbox/setup.py"
    replay_id = f"candidate_patch_replay_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{uuid.uuid4().hex[:8]}"
    replay_manifest = {
        "replay_id": replay_id,
        "source_experiment_id": manifest["experiment_id"],
        "source_manifest_sha256": sha(manifest_path),
        "source_attempt_id": candidate["attempt_id"],
        "task_id": tid,
        "split": "DEVELOPMENT",
        "checkpoint_sha256": candidate["checkpoint_sha256"],
        "base_commit": task["base_commit"],
        "snapshot_path": candidate["snapshot_path"],
        "snapshot_sha256": sha(snapshot),
        "patch_path": str(patch.relative_to(exp)),
        "patch_sha256": sha(patch),
        "original_evaluator_resolved": False,
        "gold_or_test_patch_passed_to_solver": False,
        "gold_or_test_patch_passed_to_evaluator": True,
        "evaluator_image_id": image.stdout.strip(),
        "setup_sha256": sha(setup),
        "evaluator_sha256": sha(evaluator),
        "original_evaluator_sha256": sha(original),
        "runtime_wheels": [{"filename": p.name, "sha256": sha(p)} for p in sorted(wheels.glob("*.whl"))],
        "pre_evaluation_manifest": True,
    }
    (out / "manifest.json").write_text(json.dumps(replay_manifest, indent=2) + "\n")
    container_name = f"g4candidatepatch_{uuid.uuid4().hex[:10]}"
    cmd = ["docker", "run", "--rm", "--name", container_name,
        "-e", "VERIFY_MODE=agent", "-v", f"{wheels}:/wheels:ro",
        "-v", f"{task_jsonl}:/data/tasks.jsonl:ro", "-v", f"{setup}:/sandbox/setup.py:ro",
        "-v", f"{snapshot}:/data/snapshot.tgz:ro", "-v", f"{patch_copy}:/data/patch.diff:ro",
        "-v", f"{original}:/opt/verify/original_evaluator.py:ro",
        "-v", f"{evaluator}:/opt/verify/codex_teacher_evaluator.py:ro",
        "-v", f"{evaluator_out}:/out", IMAGE, "python3", "/opt/verify/codex_teacher_evaluator.py", tid]
    start = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - start
    (out / "docker.stdout.log").write_text(proc.stdout)
    (out / "docker.stderr.log").write_text(proc.stderr)
    report_path = evaluator_out / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else None
    result = {"replay_id": replay_id, "task_id": tid, "source_attempt_id": candidate["attempt_id"],
        "snapshot_sha256": sha(snapshot), "patch_sha256": sha(patch), "docker_exit_code": proc.returncode,
        "runtime_seconds": elapsed, "evaluator_report": report}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if report and report.get("resolved") else 1


if __name__ == "__main__":
    raise SystemExit(main())
