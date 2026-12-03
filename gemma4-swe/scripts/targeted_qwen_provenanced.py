#!/usr/bin/env python3
"""One-attempt, sequential, provenance-pinned Qwen acquisition runs.

This uses the already configured local Qwen deployment. It never starts,
stops, or reconfigures that service. The immutable experiment manifest is
written before the first model request; each task gets a fresh evaluator
process and output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"
OUT_ROOT = ROOT / "results" / "improvement_program_v1"
TARGETS = ["rich_3518", "rich_3521", "rich_2725", "rich_3063", "rich_3718",
           "fastapi_5624", "fastapi_15589", "rich_3296", "requests_7433", "requests_6589",
           "rich_3944", "rich_4076"]
BASELINE = OUT_ROOT / "candidate_C_full_development_audit.json"
ACQ = ROOT / "gemma4-swe/data/improvement_program_v1/acquisition_reclassification_repro_baseline_v1.json"
OLD_QWEN = ROOT / "results/qwen_teacher_clean/pilot_tasks.json"
TEACHER = ROOT / "submissions/qwen_teacher"
ATTEMPT = ROOT / "local_verify/qwen_provenanced_attempt.py"
PYTHON = ROOT / ".venv/bin/python"
EVAL_CONFIG = OUT_ROOT / "qwen_teacher_12m_eval_config.yaml"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def canonical_digest(value) -> str:
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def docker_identity() -> dict:
    import docker

    c = docker.from_env().containers.get("vllm-spark")
    attrs = c.attrs
    if attrs["State"]["Status"] != "running":
        raise RuntimeError("approved local Qwen service is not already running")
    cmd = attrs["Config"].get("Cmd") or []
    if "nvidia/Qwen3.8-27B-NVFP4" not in cmd or "spark" not in cmd:
        raise RuntimeError("vllm-spark does not match the approved Qwen deployment")
    ref_path = "/root/.cache/huggingface/hub/models--nvidia--Qwen3.8-27B-NVFP4/refs/main"
    revision_result = c.exec_run(["cat", ref_path], demux=False)
    revision = revision_result.output.decode("utf-8", "replace").strip()
    if revision_result.exit_code != 0 or len(revision) != 40 or any(ch not in "0123456789abcdef" for ch in revision):
        raise RuntimeError("could not resolve immutable Qwen model revision from the existing local cache")
    snapshot_path = f"/root/.cache/huggingface/hub/models--nvidia--Qwen3.8-27B-NVFP4/snapshots/{revision}"
    snapshot_result = c.exec_run(["test", "-d", snapshot_path])
    if snapshot_result.exit_code != 0:
        raise RuntimeError("the resolved local Qwen model snapshot directory is missing")
    # Do not persist container environment values, which could contain secrets.
    identity = {
        "container_id": c.id,
        "status": attrs["State"]["Status"],
        "image_id": attrs["Image"],
        "image_tag": attrs["Config"].get("Image"),
        "command": cmd,
        "model_id": "nvidia/Qwen3.8-27B-NVFP4",
        "served_name": "spark",
        "weight_revision": revision,
        "model_cache_ref_path": ref_path,
        "model_snapshot_path": snapshot_path,
    }
    identity["deployment_sha256"] = canonical_digest(identity)
    return identity


def snapshot_path_for(task_id: str) -> Path:
    direct = PKG / "snapshots" / f"{task_id}.tgz"
    if not direct.is_file():
        raise RuntimeError(f"expected standalone task snapshot missing: {direct}")
    return direct


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="execute the configured targets sequentially")
    parser.add_argument("--task", choices=TARGETS, help="run exactly one task from a fresh manifest")
    parser.add_argument("--selection-gold-informed", action="store_true",
                        help="mark selection based on evaluator-only locator/patch-shape analysis")
    args = parser.parse_args()
    selected_ids = [args.task] if args.task else TARGETS

    # Import canonical harness task loader and the project's split definition.
    sys.path.insert(0, str(ROOT / "gemma4-swe/scripts"))
    from swegemma.models.task import load_tasks
    from swegemma.deduplication import resolve_task_snapshot_paths
    from traces_to_v10 import HOLDOUT, load_split

    dev, val = load_split()
    old_pilot = set(json.loads(OLD_QWEN.read_text())["tasks"])
    acquisition = json.loads(ACQ.read_text())
    acquisition_ids = {x["task_id"] for x in acquisition["true_acquisition_tasks"]}
    baseline = json.loads(BASELINE.read_text())
    baseline_rows = {x["task_id"]: x for x in baseline["tasks"]}
    if baseline.get("checkpoint_sha256") != "addd2e593112725d2b212f6d9fc8bb341fcaad8b009f5859a18cc55042f4427e":
        raise RuntimeError("Candidate C baseline identity changed")
    clean_six = {
        json.loads(line)["instance_id"]
        for line in (ROOT / "results/clean_heldout_v3/summary.jsonl").read_text().splitlines()
        if line.strip()
    }
    tasks = {t.instance_id: t for t in load_tasks(PKG / "tasks.jsonl")}
    for task_id in selected_ids:
        if task_id not in dev or task_id in val or task_id in HOLDOUT or task_id in clean_six:
            raise RuntimeError(f"non-DEVELOPMENT or held-out task rejected: {task_id}")
        if task_id in old_pilot or task_id in acquisition_ids:
            raise RuntimeError(f"task has prior Qwen/acquisition data; rejecting duplicate: {task_id}")
        row = baseline_rows.get(task_id)
        if not row or row["evaluator_resolved"]:
            raise RuntimeError(f"task is not a Candidate C DEVELOPMENT failure: {task_id}")
        if task_id not in tasks:
            raise RuntimeError(f"task absent from canonical task inventory: {task_id}")

    # Fixed, isolated teacher budget; existing project files are unchanged.
    config_text = "evaluation:\n  max_time_minutes: 12\n  max_tool_calls: 80\n  max_turns: 120\n  timeout_seconds: 120\n"
    if EVAL_CONFIG.exists() and EVAL_CONFIG.read_text() != config_text:
        raise RuntimeError("refusing to overwrite a different isolated Qwen config")
    EVAL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    if not EVAL_CONFIG.exists():
        EVAL_CONFIG.write_text(config_text)

    experiment_id = "qwen_local_targeted_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = OUT_ROOT / experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)
    deployment = docker_identity()
    source_tools = sorted((Path(sys.prefix) / "lib/python3.12/site-packages/swegemma/tools").glob("*.py"))
    snapshot_rows = {}
    for task_id in selected_ids:
        task = tasks[task_id]
        p = snapshot_path_for(task_id).resolve()
        resolved, base_path, patch_path = resolve_task_snapshot_paths(PKG / "snapshots", task_id, task.repo)
        if resolved.resolve() != p or base_path is not None or patch_path is not None:
            raise RuntimeError(f"snapshot resolution is not the expected exact standalone archive for {task_id}")
        snapshot_rows[task_id] = {
            "path": str(p),
            "sha256": sha_file(p),
            "bytes": p.stat().st_size,
            "repo": task.repo,
            "base_commit": task.base_commit,
            "task_statement_sha256": sha_bytes(task.problem_statement.encode()),
            "split": "DEVELOPMENT",
            "baseline_attempt_id": baseline_rows[task_id]["attempt_id"],
            "baseline_snapshot_sha256": baseline_rows[task_id]["snapshot_sha256"],
            "baseline_checkpoint_sha256": baseline["checkpoint_sha256"],
        }
        if snapshot_rows[task_id]["sha256"] != snapshot_rows[task_id]["baseline_snapshot_sha256"]:
            raise RuntimeError(f"teacher task snapshot differs from Candidate C baseline: {task_id}")

    # Only an HTTP health GET is issued here; no model-completion request occurs
    # until after the manifest has been durably written.
    manifest = {
        "experiment_id": experiment_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "new independent Qwen teacher attempts for Candidate C failures",
        "selection_gold_informed": bool(args.selection_gold_informed),
        "selection_basis": (
            "evaluator-only corrected-locator gold Recall@5 gain and small single-file gold-shape category; no gold content or filenames passed to solver"
            if args.selection_gold_informed else
            "baseline failure and task problem statement only"
        ),
        "gold_oracle_passed_to_agent": False,
        "teacher_source": "already-running project-approved local vLLM service",
        "teacher_deployment": deployment,
        "teacher_deployment_sha256": deployment["deployment_sha256"],
        "task_ids": selected_ids,
        "planned_target_queue": TARGETS,
        "task_snapshots": snapshot_rows,
        "attempt_policy": {"attempts_per_task": 1, "fresh_process_per_task": True, "feedback_between_tasks": False, "concurrency": 1},
        "agent_budget": {"max_time_minutes": 12, "max_tool_calls": 80, "max_turns": 120, "timeout_seconds": 120},
        "evaluation_config_path": str(EVAL_CONFIG.resolve()),
        "evaluation_config_sha256": sha_file(EVAL_CONFIG),
        "submission_dir": str(TEACHER.resolve()),
        "agent_yaml_sha256": sha_file(TEACHER / "agent.yaml"),
        "prompt_sha256": sha_file(TEACHER / "prompts/system.md"),
        "sampling_config_sha256": sha_file(TEACHER / "configs/sampling.yaml"),
        "runner_sha256": sha_file(ATTEMPT),
        "orchestrator_sha256": sha_file(Path(__file__).resolve()),
        "tool_schema_sources": {str(p): sha_file(p) for p in source_tools},
        "harness_git_commit": git("rev-parse", "HEAD"),
        "working_tree_status_sha256": sha_bytes(git("status", "--porcelain=v1", "-uall").encode()),
        "environment": {"python": sys.version, "platform": sys.platform, "cwd": str(ROOT)},
        "results_dir": str(run_dir.resolve()),
        "baseline": "repro_baseline_v1 Candidate C",
        "baseline_checkpoint_sha256": baseline["checkpoint_sha256"],
    }
    manifest_path = run_dir / "manifest.pre_run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest_digest = sha_file(manifest_path)
    (run_dir / "manifest.sha256").write_text(manifest_digest + "  manifest.pre_run.json\n")
    shutil.copyfile(Path(__file__).resolve(), run_dir / "orchestrator.source.py")
    shutil.copyfile(ATTEMPT, run_dir / "qwen_attempt.source.py")

    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=10) as response:
            health = {"http_status": response.status, "body": response.read(2048).decode("utf-8", "replace")}
    except Exception as exc:
        (run_dir / "run_result.json").write_text(json.dumps({"status": "service_unavailable", "health_error": str(exc)}, indent=2) + "\n")
        raise SystemExit("Qwen health check failed; no inference requests were made")

    run_ids = selected_ids
    if not args.run and not args.task:
        print(json.dumps({"manifest": str(manifest_path), "manifest_sha256": manifest_digest,
                          "health": health, "task_ids": TARGETS}, indent=2))
        return

    results = []
    for task_id in run_ids:
        task_dir = run_dir / task_id / "attempt_1"
        task_dir.mkdir(parents=True, exist_ok=False)
        # Persist the start record immediately before launching model inference.
        start = {"task_id": task_id, "attempt_id": f"{experiment_id}:{task_id}:1",
                 "started_at_utc": datetime.now(timezone.utc).isoformat(),
                 "manifest_sha256": manifest_digest, "snapshot_sha256": snapshot_rows[task_id]["sha256"],
                 "teacher_deployment_sha256": deployment["deployment_sha256"], "health": health}
        (task_dir / "attempt.pre_run.json").write_text(json.dumps(start, indent=2) + "\n")
        env = os.environ.copy()
        env.update({"EXPERIMENT_MANIFEST_PATH": str(manifest_path),
                    "RESULTS_DIR": str(task_dir / "eval_results"), "SUBMISSION_DIR": str(TEACHER),
                    "EVAL_CONFIG_PATH": str(EVAL_CONFIG), "TEACHER_MODEL": "spark", "VLLM_PORT": "8000"})
        command = [str(PYTHON), "-u", str(ATTEMPT), task_id]
        log_path = task_dir / "stdout.log"
        t0 = time.monotonic()
        timed_out = False
        returncode = None
        with log_path.open("wb") as log:
            try:
                proc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      check=False, timeout=16 * 60)
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
        result_path = task_dir / "eval_results" / "task_result.json"
        row = json.loads(result_path.read_text()) if result_path.is_file() else None
        end = {"task_id": task_id, "attempt_id": start["attempt_id"],
               "finished_at_utc": datetime.now(timezone.utc).isoformat(),
               "wall_seconds": round(time.monotonic() - t0, 2), "process_returncode": returncode,
               "timed_out": timed_out, "task_result_present": row is not None,
               "resolved": row.get("resolved") if row else None,
               "patch_sha256": row.get("patch_sha256") if row else None,
               "trajectory_sha256": row.get("trajectory_sha256") if row else None}
        (task_dir / "attempt.result.json").write_text(json.dumps(end, indent=2) + "\n")
        results.append(end)
        print(json.dumps(end), flush=True)
        if timed_out or returncode != 0 or row is None:
            # One attempt only; preserve evidence and proceed to the next
            # independent task without feeding this failure into its context.
            continue
    final = {"experiment_id": experiment_id, "manifest_sha256": manifest_digest,
             "status": "completed", "health": health, "attempt_results": results}
    (run_dir / "run_result.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
