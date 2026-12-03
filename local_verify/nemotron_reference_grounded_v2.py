#!/usr/bin/env python3
"""Run one isolated, provenance-pinned GLM teacher attempt on a DEV task.

The wrapper writes and hashes the pre-run manifest before starting inference,
copies the exact standalone task snapshot into the experiment directory, and
captures the attempt's trajectory, patch, and evaluator result together.
The public production reference patch is explicitly supplied. Private tests stay evaluator-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "gemma-4-developer-agent"
PY = ROOT / ".venv" / "bin" / "python"
ATTEMPT_DRIVER = ROOT / "local_verify" / "glm_run_agent.py"
SOURCE_SUBMISSION = ROOT / "submissions" / "nemotron_reference_teacher_grounded_v2"
PROXY_SCRIPT = ROOT / "local_verify" / "nemotron_ultra_proxy_v1.py"
DEV_AUDIT = ROOT / "results" / "improvement_program_v1" / "candidate_C_full_development_audit.json"
TARGET_POOL = ROOT / "gemma4-swe" / "data" / "improvement_program_v1" / "acquisition_target_pool_v2_corrected_eval.json"
OUT_ROOT = ROOT / "results" / "improvement_program_v1"
PROXY_URL = "http://127.0.0.1:8900/health"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value) -> str:
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_snapshot_tree(archive: Path) -> dict:
    """Hash all archive members in order; reject unsafe paths and duplicates."""
    rows = []
    seen = set()
    with tarfile.open(archive, "r:gz") as tf:
        for member in sorted(tf.getmembers(), key=lambda x: x.name):
            name = member.name
            if name.startswith("/") or ".." in Path(name).parts:
                raise RuntimeError(f"unsafe snapshot member: {name}")
            if name in seen:
                raise RuntimeError(f"duplicate snapshot member: {name}")
            seen.add(name)
            if member.isfile():
                stream = tf.extractfile(member)
                if stream is None:
                    raise RuntimeError(f"unreadable snapshot member: {name}")
                data = stream.read()
                rows.append({"path": name, "kind": "file", "size": len(data), "sha256": sha_bytes(data)})
            elif member.isdir():
                rows.append({"path": name, "kind": "directory"})
            elif member.issym() or member.islnk():
                rows.append({"path": name, "kind": "link", "target": member.linkname})
            else:
                raise RuntimeError(f"unsupported snapshot member type: {name}")
    return {"member_count": len(rows), "tree_sha256": canonical_sha(rows), "members": rows}


def endpoint_health() -> tuple[dict | None, bool]:
    try:
        with urllib.request.urlopen(PROXY_URL, timeout=3) as r:
            body = r.read(4096).decode("utf-8", "replace")
            return {"http_status": r.status, "body": body}, False
    except Exception:
        return None, False


def validate_trace(trace_path: Path) -> dict:
    """Strict competition tool schema check and lightweight causal checks."""
    if not trace_path.is_file():
        return {"valid": False, "error": "trajectory_missing", "tool_calls": 0}
    trace = read_json(trace_path)
    steps = trace.get("steps") if isinstance(trace, dict) else None
    if not isinstance(steps, list):
        return {"valid": False, "error": "steps_missing", "tool_calls": 0}

    schema = {
        "run_command": ({"command": str}, {}),
        "read_file": ({"filepath": str}, {"start_line": int, "end_line": int}),
        "edit_file": ({"filepath": str, "old_string": str, "new_string": str}, {"allow_multiple": bool}),
        "write_file": ({"filepath": str, "content": str}, {}),
        "get_status": ({}, {}), "submit_patch": ({}, {}),
        "search_similar_code": ({"query": str}, {"k": int}),
        "get_code_neighbors": ({"node": str}, {"edge_type": str, "max_neighbors": int}),
        "get_code_subgraph": ({"nodes": list}, {}),
    }
    issues = []
    calls = []
    for si, step in enumerate(steps):
        for ti, tc in enumerate(step.get("tool_calls") or []):
            if not isinstance(tc, dict):
                issues.append({"step": si, "call": ti, "error": "tool_call_not_object"})
                continue
            name = tc.get("function_name") or tc.get("name")
            args = tc.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    issues.append({"step": si, "call": ti, "tool": name, "error": "malformed_arguments_json"})
                    continue
            if not isinstance(args, dict):
                issues.append({"step": si, "call": ti, "tool": name, "error": "arguments_not_object"})
                continue
            calls.append({"name": name, "arguments": args, "step": si})
            if name not in schema:
                issues.append({"step": si, "call": ti, "tool": name, "error": "unknown_tool"})
                continue
            required, optional = schema[name]
            unknown = set(args) - set(required) - set(optional)
            missing = set(required) - set(args)
            if unknown:
                issues.append({"step": si, "call": ti, "tool": name, "error": "unknown_fields", "fields": sorted(unknown)})
            if missing:
                issues.append({"step": si, "call": ti, "tool": name, "error": "missing_required_fields", "fields": sorted(missing)})
            for key, value in args.items():
                typ = required.get(key, optional.get(key))
                if typ and (not isinstance(value, typ) or (typ is int and isinstance(value, bool))):
                    issues.append({"step": si, "call": ti, "tool": name, "error": "wrong_field_type", "field": key})
            if name == "edit_file" and (not args.get("old_string") or "new_string" not in args):
                issues.append({"step": si, "call": ti, "tool": name, "error": "invalid_edit_content"})
    observations = []
    for si, step in enumerate(steps):
        obs = step.get("observation")
        if isinstance(obs, dict):
            observations.append({"step": si, "tool": (obs.get("extra") or {}).get("tool_name"), "content": obs.get("content")})
    edited = any(c["name"] in {"edit_file", "write_file"} for c in calls)
    submitted_steps = [c["step"] for c in calls if c["name"] == "submit_patch"]
    edit_steps = [c["step"] for c in calls if c["name"] in {"edit_file", "write_file"}]
    causal = bool(edited and submitted_steps and min(edit_steps) <= max(submitted_steps))
    return {
        "valid": not issues, "issues": issues, "tool_calls": len(calls),
        "edited": edited, "submit_patch": bool(submitted_steps),
        "edit_steps": edit_steps, "submit_steps": submitted_steps,
        "causal_heuristic_valid": causal,
        "tool_names": [c["name"] for c in calls],
        "observations": observations,
    }


def ensure_proxy(run_dir: Path) -> tuple[subprocess.Popen | None, dict]:
    health, _ = endpoint_health()
    if health:
        raise RuntimeError("GLM proxy is already running outside this experiment; refusing because its request log cannot be isolated and bound to this run")
    proxy_log_dir = run_dir / "proxy_logs"
    proxy_log_dir.mkdir(parents=True)
    log_path = run_dir / "proxy.stdout.log"
    env = os.environ.copy()
    env.update({
        "GLM_NIM_PROXY_LOGDIR": str(proxy_log_dir),
        "GLM_NIM_MAX_INFLIGHT": "1",
        "GLM_NIM_RPM": "8",
        "GLM_NIM_QUEUE_TIMEOUT": "120",
        "GLM_NIM_MAX_RETRIES": "0",
    })
    log_file = log_path.open("wb")
    proc = subprocess.Popen([str(PY), "-u", str(PROXY_SCRIPT)], cwd=ROOT,
                            env=env, stdout=log_file, stderr=subprocess.STDOUT,
                            start_new_session=True)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        health, _ = endpoint_health()
        if health:
            return proc, health
        if proc.poll() is not None:
            raise RuntimeError(f"isolated GLM proxy exited with code {proc.returncode}; inspect {log_path}")
        time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"isolated GLM proxy health timeout; inspect {log_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--run", action="store_true", help="perform the one teacher attempt; without this, prepare the manifest only")
    ap.add_argument("--max-minutes", type=int, default=12)
    ap.add_argument("--max-tool-calls", type=int, default=80)
    ap.add_argument("--process-timeout-seconds", type=int, default=960)
    ap.add_argument("--selection-gold-informed", action="store_true")
    args = ap.parse_args()
    if not PY.is_file():
        raise SystemExit(f"project Python not found: {PY}")
    if args.max_minutes < 1 or args.max_minutes > 20 or args.max_tool_calls < 1 or args.max_tool_calls > 120:
        raise SystemExit("refusing unsafe/unbounded teacher budget")

    baseline = read_json(DEV_AUDIT)
    baseline_rows = {r["task_id"]: r for r in baseline["tasks"]}
    pool = read_json(TARGET_POOL)
    target_rows = {r["task_id"]: r for r in pool["tasks"]}
    if args.task not in target_rows or args.task not in baseline_rows:
        raise SystemExit("task is not in the corrected Candidate C DEVELOPMENT target pool")
    if target_rows[args.task].get("baseline_outcome") != "FAIL" or baseline_rows[args.task].get("evaluator_resolved"):
        raise SystemExit("task is not a verified current-baseline failure")
    if target_rows[args.task].get("verified_competition_schema_teacher_pass"):
        raise SystemExit("task already has a verified competition-schema teacher PASS")

    sys.path.insert(0, str(ROOT / "gemma4-swe" / "scripts"))
    from traces_to_v10 import HOLDOUT, load_split
    from swegemma.models.task import load_tasks
    from swegemma.deduplication import resolve_task_snapshot_paths

    dev, val = load_split()
    if args.task not in dev or args.task in val or args.task in HOLDOUT:
        raise SystemExit("refusing non-DEVELOPMENT/validation/Rich4 task")
    clean_path = ROOT / "gemma4-swe" / "data" / "splits" / "clean_heldout.json"
    clean = read_json(clean_path)
    clean_ids = set(clean if isinstance(clean, list) else clean.get("task_ids", clean.get("tasks", [])))
    if args.task in clean_ids:
        raise SystemExit("refusing clean six-task held-out task")
    canonical = {t.instance_id: t for t in load_tasks(PKG / "tasks.jsonl")}
    if args.task not in canonical:
        raise SystemExit("task missing from canonical inventory")

    task = canonical[args.task]
    snapshot = PKG / "snapshots" / f"{args.task}.tgz"
    resolved, base_path, patch_path = resolve_task_snapshot_paths(PKG / "snapshots", args.task, task.repo)
    if not snapshot.is_file() or resolved.resolve() != snapshot.resolve() or base_path is not None or patch_path is not None:
        raise SystemExit("task does not resolve to the exact standalone snapshot archive")
    snapshot_sha = sha_file(snapshot)
    if snapshot_sha != baseline_rows[args.task].get("snapshot_sha256"):
        raise SystemExit("task snapshot hash differs from the exact Candidate C baseline snapshot")
    snapshot_tree = verify_snapshot_tree(snapshot)
    if any(any(token in Path(row["path"]).name.casefold() for token in ("test_patch", "gold_patch", "oracle"))
           for row in snapshot_tree["members"]):
        raise SystemExit("snapshot archive contains a gold/oracle-named file; refusing solver exposure")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_id = f"nemotron_reference_grounded_v2_{args.task}_{stamp}"
    run_dir = OUT_ROOT / experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)
    snapshot_dir = run_dir / "task_snapshot"
    snapshot_dir.mkdir()
    snapshot_copy = snapshot_dir / snapshot.name
    shutil.copyfile(snapshot, snapshot_copy)
    if sha_file(snapshot_copy) != snapshot_sha:
        raise SystemExit("copied task snapshot hash mismatch")

    solver_copy = run_dir / "solver_submission"
    shutil.copytree(SOURCE_SUBMISSION, solver_copy, symlinks=False)
    eval_config = {
        "evaluation": {
            "max_time_minutes": args.max_minutes,
            "max_tool_calls": args.max_tool_calls,
            "max_turns": min(args.max_tool_calls + 20, 140),
            "timeout_seconds": 120,
        }
    }
    (solver_copy / "eval_config.yaml").write_text(
        "evaluation:\n"
        f"  max_time_minutes: {args.max_minutes}\n"
        f"  max_tool_calls: {args.max_tool_calls}\n"
        f"  max_turns: {eval_config['evaluation']['max_turns']}\n"
        "  timeout_seconds: 120\n", encoding="utf-8")

    files_to_hash = [
        SOURCE_SUBMISSION / "agent.yaml", SOURCE_SUBMISSION / "prompts" / "system.md",
        SOURCE_SUBMISSION / "configs" / "sampling.yaml", solver_copy / "eval_config.yaml",
        ATTEMPT_DRIVER, PROXY_SCRIPT, ROOT / "gemma4-swe" / "scripts" / "teacher_metadata.py",
        PKG / "tasks.jsonl", PKG / "HARNESS_README.md", Path(__file__).resolve(),
    ]
    file_hashes = {str(p.relative_to(ROOT)): sha_file(p) for p in files_to_hash}
    task_baseline = baseline_rows[args.task]
    manifest = {
        "experiment_id": experiment_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "single fresh GLM-5.3 competition-schema teacher attempt on a repro_baseline_v1 DEVELOPMENT failure",
        "task_id": args.task,
        "attempt_id": f"{experiment_id}:{args.task}:attempt_1",
        "task_classification": "DEVELOPMENT",
        "selection_gold_informed": bool(args.selection_gold_informed),
        "selection_basis": "public reference-supervised demonstration on a DEVELOPMENT training task; production reference patch supplied",
        "gold_or_test_patch_passed_to_agent": True,
        "reference_patch_passed_to_agent": True,
        "test_patch_passed_to_agent": False,
        "data_role": "ORACLE_REFERENCE_SUPERVISED_TEACHER",
        "reference_patch_sha256": "220362059c5d67af8dd870e1306ffd6f5f18a3fc4d0d5a8d5989ecfe35652b26",
        "oracle_assistance": True,
        "teacher": {
            "provider": "NVIDIA NIM via approved local GLM proxy",
            "requested_model": MODEL,
            "remote_weight_revision_or_hash": "unavailable from managed endpoint; response model field will be recorded",
        "sampling_config_text": (SOURCE_SUBMISSION / "configs" / "sampling.yaml").read_text(encoding="utf-8"),
            "reasoning_effort": "max",
            "proxy_script_sha256": sha_file(PROXY_SCRIPT),
            "concurrency": 1,
        },
        "task_snapshot": {
            "original_path": str(snapshot.resolve()),
            "run_copy_path": str(snapshot_copy.resolve()),
            "archive_sha256": snapshot_sha,
            "snapshot_tree_sha256": snapshot_tree["tree_sha256"],
            "snapshot_member_count": snapshot_tree["member_count"],
            "repo": task.repo,
            "base_commit": task.base_commit,
            "task_statement_sha256": sha_bytes(task.problem_statement.encode()),
            "baseline_attempt_id": task_baseline.get("attempt_id"),
            "baseline_checkpoint_sha256": baseline.get("checkpoint_sha256"),
            "baseline_snapshot_sha256": task_baseline.get("snapshot_sha256"),
        },
        "attempt_policy": {"attempts_per_task": 1, "fresh_context": True, "prior_attempt_feedback": False},
        "budget": {"max_time_minutes": args.max_minutes, "max_tool_calls": args.max_tool_calls,
                   "max_turns": eval_config["evaluation"]["max_turns"], "tool_timeout_seconds": 120,
                   "process_timeout_seconds": args.process_timeout_seconds},
        "tool_schema_source": "gemma-4-developer-agent/HARNESS_README.md",
        "tool_schema_sha256": file_hashes["gemma-4-developer-agent/HARNESS_README.md"],
        "source_hashes": file_hashes,
        "source_submission_path": str(SOURCE_SUBMISSION.resolve()),
        "isolated_submission_path": str(solver_copy.resolve()),
        "isolated_submission_agent_yaml_sha256": sha_file(solver_copy / "agent.yaml"),
        "isolated_prompt_sha256": sha_file(solver_copy / "prompts" / "system.md"),
        "isolated_sampling_sha256": sha_file(solver_copy / "configs" / "sampling.yaml"),
        "isolated_eval_config_sha256": sha_file(solver_copy / "eval_config.yaml"),
        "harness_git_commit": git("rev-parse", "HEAD"),
        "working_tree_status_sha256": sha_bytes(git("status", "--porcelain=v1", "-uall").encode()),
        "environment": {"python": sys.version, "platform": sys.platform, "cwd": str(ROOT)},
        "results_dir": str((run_dir / "attempt_1").resolve()),
        "baseline_name": "repro_baseline_v1 Candidate C",
        "baseline_full_dev_score_after_corrected_replay": "22/91",
    }
    manifest_path = run_dir / "manifest.pre_run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest_sha = sha_file(manifest_path)
    (run_dir / "manifest.sha256").write_text(f"{manifest_sha}  manifest.pre_run.json\n")
    shutil.copyfile(Path(__file__).resolve(), run_dir / "orchestrator.source.py")
    shutil.copyfile(ATTEMPT_DRIVER, run_dir / "glm_run_agent.source.py")

    if not args.run:
        print(json.dumps({"status": "prepared_only", "experiment_id": experiment_id,
                          "manifest_path": str(manifest_path), "manifest_sha256": manifest_sha,
                          "task_id": args.task, "snapshot_sha256": snapshot_sha}, indent=2))
        return

    attempt_dir = run_dir / "attempt_1"
    attempt_dir.mkdir(exist_ok=False)
    start = {
        "task_id": args.task, "attempt_id": manifest["attempt_id"],
        "manifest_sha256": manifest_sha, "snapshot_sha256": snapshot_sha,
        "checkpoint_identity": MODEL, "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (attempt_dir / "attempt.pre_run.json").write_text(json.dumps(start, indent=2) + "\n")

    proxy_proc = None
    proxy_health = None
    exit_code = None
    timed_out = False
    t0 = time.monotonic()
    try:
        proxy_proc, proxy_health = ensure_proxy(run_dir)
        env = os.environ.copy()
        env.update({
            "SUBMISSION_DIR": str(solver_copy),
            "RESULTS_DIR": str(attempt_dir / "eval_results"),
            "TASK_SNAPSHOTS_DIR": str(snapshot_dir),
            "TEACHER_MODEL": MODEL,
        })
        with (attempt_dir / "stdout.log").open("wb") as logf:
            try:
                proc = subprocess.run([str(PY), "-u", str(ATTEMPT_DRIVER), args.task],
                                      cwd=ROOT, env=env, stdout=logf,
                                      stderr=subprocess.STDOUT, check=False,
                                      timeout=args.process_timeout_seconds)
                exit_code = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
        eval_dir = attempt_dir / "eval_results"
        summary = eval_dir / "summary.jsonl"
        row = None
        if summary.is_file():
            for line in summary.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    if item.get("instance_id") == args.task:
                        row = item
        safe = args.task.replace("/", "__")
        patch_path = eval_dir / "patches" / f"{safe}.patch"
        trace_path = eval_dir / "traces" / f"trace_{args.task}.json"
        hidden_path = eval_dir / "hidden_eval" / f"{safe}.json"
        schema = validate_trace(trace_path)
        patch_sha = sha_file(patch_path) if patch_path.is_file() else None
        trace_sha = sha_file(trace_path) if trace_path.is_file() else None
        hidden = read_json(hidden_path) if hidden_path.is_file() else None
        evaluator_bound = bool(
            row is not None and hidden is not None and
            hidden.get("instance_id") == args.task and
            hidden.get("resolved") == row.get("resolved") and
            patch_path.is_file() and trace_path.is_file()
        )
        request_rows = []
        api_log = run_dir / "proxy_logs" / "api_log.jsonl"
        if api_log.is_file():
            for line in api_log.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    request_rows.append(json.loads(line))
        result = {
            "task_id": args.task, "attempt_id": manifest["attempt_id"],
            "manifest_sha256": manifest_sha, "snapshot_sha256": snapshot_sha,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "process_returncode": exit_code, "process_timeout": timed_out,
            "wall_seconds": round(time.monotonic() - t0, 2), "proxy_health": proxy_health,
            "evaluator_row": row, "evaluator_hidden_result": hidden,
            "evaluator_bound_to_attempt_outputs": evaluator_bound,
            "evaluator_resolved": bool(row and row.get("resolved")),
            "patch_path": str(patch_path), "patch_sha256": patch_sha,
            "patch_bytes": patch_path.stat().st_size if patch_path.is_file() else None,
            "trajectory_path": str(trace_path), "trajectory_sha256": trace_sha,
            "tool_schema_validation": schema,
            "causal_trajectory_heuristic_valid": schema.get("causal_heuristic_valid", False),
            "api_request_count": len(request_rows), "api_requests": request_rows,
            "remote_returned_models": sorted({str(r.get("model")) for r in request_rows}),
            "teacher_checkpoint_hash": None,
            "preservation_or_acquisition_eligible": False,
            "data_role": "ORACLE_REFERENCE_SUPERVISED_TEACHER",
            "reference_supervised_execution_pass": bool(evaluator_bound and row and row.get("resolved") and schema.get("valid") and schema.get("submit_patch")),
            "training_approved": False,
            "eligibility_note": "remote NVIDIA NIM weight revision/hash is not exposed; managed model identity is recorded by request/response name only",
        }
        (attempt_dir / "attempt.result.json").write_text(json.dumps(result, indent=2) + "\n")
        run_result = {"experiment_id": experiment_id, "manifest_sha256": manifest_sha,
                      "status": "completed", "attempt_results": [result]}
        (run_dir / "run_result.json").write_text(json.dumps(run_result, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in (
            "task_id", "attempt_id", "evaluator_resolved", "evaluator_bound_to_attempt_outputs",
            "patch_sha256", "patch_bytes", "tool_schema_validation",
            "causal_trajectory_heuristic_valid", "api_request_count",
            "preservation_or_acquisition_eligible")}, indent=2))
    finally:
        if proxy_proc is not None and proxy_proc.poll() is None:
            proxy_proc.terminate()
            try:
                proxy_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proxy_proc.kill()
                proxy_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
