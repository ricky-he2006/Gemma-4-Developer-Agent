#!/usr/bin/env python3
"""Create immutable pre-run provenance and launch a DEV diagnostic panel."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"
PIPE = ROOT / "gemma4-swe"
PYTHON = ROOT / ".venv/bin/python"
SUB = ROOT / "submissions/submission_lora_v3"
OUT_ROOT = ROOT / "results/improvement_program_v1"
DEV = set(json.loads((ROOT / "local_verify/split.json").read_text())["dev"])
DIAGNOSTIC_PANEL = [
    # paired both-pass and base-only wins
    "requests_7309", "requests_7427", "rich_3894",
    "fastapi_14372", "requests_7315", "rich_3905",
    # paired v3-only wins
    "fastapi_14303", "rich_3718", "rich_3930", "rich_4076",
    # other historical v3 wins
    "rich_2725", "rich_3006", "rich_3063", "rich_3480",
    # known difficult policy/RCA failures
    "fastapi_14258", "fastapi_13920",
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tree_fingerprint(path: Path) -> dict:
    entries = []
    for p in sorted(path.rglob("*")):
        if p.is_file():
            entries.append({"path": str(p.relative_to(path)), "size": p.stat().st_size, "sha256": sha(p)})
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(payload).hexdigest(), "files": entries}


def _agent_tools(submission: Path) -> list[str]:
    """Tools actually declared by the submission's agent.yaml (provenance)."""
    tools, in_block = [], False
    for line in (submission / "agent.yaml").read_text(encoding="utf-8").splitlines():
        if re.match(r"^tools:\s*$", line):
            in_block = True
            continue
        if in_block:
            m = re.match(r"^\s+-\s+(\S+)\s*$", line)
            if m:
                tools.append(m.group(1))
            elif line.strip():
                break
    return tools


def git_state() -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    return {"commit": commit, "dirty": bool(status), "status_sha256": hashlib.sha256(status.encode()).hexdigest()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--adapter", type=Path, help="omit for unadapted base-model evaluation")
    ap.add_argument("--base-model", default="gemma-4-31b-it-qat-w4a16-ct")
    ap.add_argument("--model-path", type=Path, default=ROOT / "models/gemma-4-31B-it-qat-w4a16-ct")
    ap.add_argument("--submission-dir", type=Path, default=SUB,
                    help="immutable submission scaffold/config directory for this candidate")
    ap.add_argument("--task-ids", nargs="*",
                    help="exact DEVELOPMENT task IDs for a targeted scaffold comparison")
    ap.add_argument("--server-port", type=int, default=8000,
                    help="host port mapped to the candidate vLLM server")
    ap.add_argument("--container-name", default="vllm-gemma",
                    help="Docker container serving this candidate (default: vllm-gemma)")
    ap.add_argument("--full-development", action="store_true",
                    help="evaluate all canonical DEVELOPMENT tasks instead of the diagnostic panel")
    ap.add_argument("--resume-from", type=Path,
                    help="continue an interrupted full-DEVELOPMENT run in a fresh immutable bundle")
    ap.add_argument("--task-type-routing", type=Path,
                    help="inject issue-only task-family workflow profiles for a scaffold ablation")
    ap.add_argument("--tool-policy-guard", action="store_true",
                    help="enable manifest-hashed duplicate-call guard")
    ap.add_argument("--tool-policy-nudge", action="store_true",
                    help="replay exact cached read-only results with a progress notice after two repeats")
    ap.add_argument("--semantic-search-rescue", action="store_true",
                    help="add existing semantic code candidates after repeated empty exact-symbol searches")
    ap.add_argument("--compact-duplicate-results", action="store_true",
                    help="return compact notices after two identical successful read-only results")
    ap.add_argument("--block-empty-search-repeats", action="store_true",
                    help="block only exact read-only searches after two successful empty results")
    ap.add_argument("--empty-search-streak-guard", action="store_true",
                    help="pause grep/rg/find after eight consecutive empty results until read/edit")
    ap.add_argument("--stalled-investigation-checkpoint", action="store_true",
                    help="add one progress checkpoint after 150s without a successful edit")
    ap.add_argument("--post-edit-checkpoint", action="store_true",
                    help="reinforce focused-test/one-repair workflow after an accepted edit")
    ap.add_argument("--python-syntax-preflight", action="store_true",
                    help="run a sandbox-local Python AST parse after successful Python edits")
    ap.add_argument("--repeated-file-outline", action="store_true",
                    help="add a task-local Python symbol outline after three reads of one source file")
    ap.add_argument("--normalize-read-range-args", action="store_true",
                    help="repair only the exact trailing-quote read_file range-key typo observed in traces")
    ap.add_argument("--explicit-edit-schema", action="store_true",
                    help="append an exact task-neutral top-level argument example to edit_file schema")
    ap.add_argument("--range-read-recovery", action="store_true",
                    help="normalize the exact range-key typo and block identical successful ranges after two reads")
    ap.add_argument("--context-compaction-interval", type=int, default=15,
                    help="ADK event-compaction interval (default 15)")
    ap.add_argument("--context-token-threshold", type=int, default=14336,
                    help="ADK event-compaction token threshold (default 14336)")
    ap.add_argument("--context-event-retention", type=int, default=5,
                    help="number of recent events retained during compaction (default 5)")
    ap.add_argument("--context-overlap", type=int, default=2,
                    help="event overlap retained around compaction (default 2)")
    ap.add_argument("--locator-hints", type=Path,
                    help="inject issue/snapshot-only ranked file hints from a hash-bound JSON profile")
    ap.add_argument("--selection-gold-informed", action="store_true",
                    help="record that offline gold/evaluator information influenced task selection (never passed to solver)")
    ap.add_argument("--selection-basis", default="task_ids_explicitly_provided",
                    help="short provenance note for targeted task selection")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if args.context_compaction_interval < 1 or args.context_token_threshold < 1:
        raise SystemExit("context compaction interval and token threshold must be positive")
    if args.context_event_retention < 0 or args.context_overlap < 0:
        raise SystemExit("context event retention and overlap must be non-negative")
    verifier_source = ROOT / ".venv/lib/python3.12/site-packages/swegemma/harness/verification.py"
    if not verifier_source.is_file():
        raise SystemExit("Swegemma verification source is missing; refusing evaluation")
    verifier_text = verifier_source.read_text(encoding="utf-8")
    # Check the executable safeguards, not the rendered error string: that
    # string is split across adjacent Python literals in some Swegemma builds.
    editable_install = "await asyncio.to_thread(install_editable_package, docker, eval_id)"
    required_verifier_guards = (
        "importlib.util.find_spec",
        "sys.exit(0 if p.is_relative_to(w) else 31)",
        "'PYTHONPATH=/workspace/src:/workspace python3 -c '",
        "f'cd /workspace && PYTHONPATH=/workspace/src:/workspace ",
    )
    if verifier_text.count(editable_install) < 2 or not all(
        marker in verifier_text for marker in required_verifier_guards
    ):
        raise SystemExit(
            "Swegemma evaluator lacks the workspace-source import guard; "
            "refusing to create an evaluation manifest or run tasks"
        )
    if sum((args.tool_policy_guard, args.tool_policy_nudge, args.semantic_search_rescue,
            args.compact_duplicate_results, args.block_empty_search_repeats,
            args.empty_search_streak_guard, args.stalled_investigation_checkpoint,
            args.post_edit_checkpoint, args.python_syntax_preflight,
            args.repeated_file_outline, args.normalize_read_range_args,
            args.range_read_recovery, args.explicit_edit_schema)) > 1:
        raise SystemExit("choose at most one tool-policy intervention")
    if args.resume_from and not args.full_development:
        raise SystemExit("--resume-from requires --full-development")
    if args.full_development and args.task_ids:
        raise SystemExit("--task-ids cannot be combined with --full-development")
    if args.locator_hints and (args.tool_policy_guard or args.tool_policy_nudge or args.semantic_search_rescue
                               or args.compact_duplicate_results or args.block_empty_search_repeats
                               or args.empty_search_streak_guard or args.stalled_investigation_checkpoint
                               or args.post_edit_checkpoint or args.python_syntax_preflight
                               or args.repeated_file_outline or args.normalize_read_range_args
                               or args.range_read_recovery or args.explicit_edit_schema):
        raise SystemExit("locator-hint experiment must isolate that intervention")
    if args.locator_hints and args.task_type_routing:
        raise SystemExit("locator hints and task-type routing must be evaluated separately")
    if args.task_ids:
        panel = args.task_ids
        if len(panel) != len(set(panel)) or not set(panel) <= DEV:
            raise SystemExit("target task IDs must be unique canonical DEVELOPMENT tasks")
    else:
        panel = sorted(DEV) if args.full_development else DIAGNOSTIC_PANEL
    adapter = args.adapter.resolve() if args.adapter else None
    model_path = args.model_path.resolve()
    submission = args.submission_dir.resolve()
    for required in (submission / "agent.yaml", submission / "prompts/system.md",
                     submission / "configs/sampling.yaml", submission / "eval_config.yaml"):
        if not required.is_file():
            raise SystemExit(f"submission config missing: {required}")
    routing = args.task_type_routing.resolve() if args.task_type_routing else None
    if routing:
        routing_doc = json.loads(routing.read_text())
        if routing_doc.get("gold_or_test_patch_read_for_labels") is not False:
            raise SystemExit("routing file is not certified as issue-only")
        if not set(panel) <= set(routing_doc.get("profiles", {})):
            raise SystemExit("routing profiles do not cover every panel task")
    locator_hints = args.locator_hints.resolve() if args.locator_hints else None
    if locator_hints:
        locator_doc = json.loads(locator_hints.read_text())
        if locator_doc.get("gold_or_test_patch_read") is not False:
            raise SystemExit("locator hints are not certified gold/test-patch-free")
        if not set(panel) <= set(locator_doc.get("profiles", {})):
            raise SystemExit("locator hints do not cover every panel task")
    weights = adapter / "adapter_model.safetensors" if adapter else model_path / "model.safetensors"
    config = adapter / "adapter_config.json" if adapter else model_path / "config.json"
    if not weights.is_file() or not config.is_file():
        raise SystemExit("checkpoint weights/config missing; refusing evaluation")
    weight_hash = sha(weights)
    docker = json.loads(subprocess.check_output(["docker", "inspect", args.container_name], text=True))[0]
    mount = next((m for m in docker["Mounts"] if m.get("Destination") == "/adapters/swe_lora"), None)
    if adapter and (not mount or Path(mount["Source"]).resolve() != adapter):
        raise SystemExit("live vLLM adapter mount does not match requested adapter path")
    mapped_port = docker.get("HostConfig", {}).get("PortBindings", {}).get("8000/tcp", [{}])[0].get("HostPort")
    if str(mapped_port) != str(args.server_port):
        raise SystemExit(f"live vLLM host port {mapped_port} does not match requested port {args.server_port}")
    model_mount = next((m for m in docker["Mounts"] if m.get("Destination") == "/model"), None)
    if not model_mount or Path(model_mount["Source"]).resolve() != model_path:
        raise SystemExit("live base model mount differs from requested model path")
    if args.base_model not in docker["Config"]["Cmd"]:
        raise SystemExit("live served model name differs from requested model")
    live_hash = subprocess.check_output(
        ["docker", "exec", args.container_name, "sha256sum", ("/adapters/swe_lora/adapter_model.safetensors" if adapter else "/model/model.safetensors")], text=True
    ).split()[0]
    if live_hash != weight_hash:
        raise SystemExit("live adapter bytes do not match requested adapter hash")
    continuation = None
    if args.resume_from:
        prior_dir = args.resume_from.resolve()
        prior_manifest_path = prior_dir / "manifest.pre_run.json"
        if not prior_manifest_path.is_file():
            raise SystemExit("resume source has no pre-run manifest")
        prior = json.loads(prior_manifest_path.read_text())
        if prior.get("split") != "DEVELOPMENT" or set(prior.get("task_ids", [])) != DEV:
            raise SystemExit("resume source is not a full canonical DEVELOPMENT run")
        if (prior.get("checkpoint_sha256") or prior.get("adapter_sha256")) != weight_hash:
            raise SystemExit("resume source checkpoint differs from requested checkpoint")
        prior_rows_path = prior_dir / "results" / "task_results.jsonl"
        if not prior_rows_path.is_file():
            raise SystemExit("resume source has no exact task result rows")
        prior_rows = [json.loads(line) for line in prior_rows_path.read_text().splitlines() if line.strip()]
        completed = {r.get("instance_id") for r in prior_rows}
        if None in completed or len(completed) != len(prior_rows) or not completed <= DEV:
            raise SystemExit("resume source task rows are malformed or outside DEVELOPMENT")
        if set(prior.get("task_snapshots", {})) != DEV:
            raise SystemExit("resume source snapshot manifest is incomplete")
        panel = sorted(DEV - completed)
        if not panel:
            raise SystemExit("resume source already contains all DEVELOPMENT task rows")
        continuation = {"experiment_id": prior.get("experiment_id"),
                        "manifest_path": str(prior_manifest_path.relative_to(ROOT)),
                        "manifest_sha256": sha(prior_manifest_path),
                        "completed_task_ids": sorted(completed),
                        "completed_result_rows": len(prior_rows)}
    if not set(panel) <= DEV:
        raise SystemExit("panel contains non-DEVELOPMENT tasks")
    if set(panel) & set(json.loads((ROOT / "gemma4-swe/data/splits/clean_heldout.json").read_text())["tasks"]):
        raise SystemExit("clean held-out overlap; refusing evaluation")

    exp_id = f"candidate_{args.candidate}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{uuid.uuid4().hex[:8]}"
    exp_dir = OUT_ROOT / exp_id
    exp_dir.mkdir(parents=True, exist_ok=False)
    snapshots = {}
    for tid in panel:
        snap = PKG / "snapshots" / f"{tid}.tgz"
        if not snap.is_file():
            raise SystemExit(f"missing exact evaluation snapshot {snap}")
        snapshots[tid] = {"path": str(snap.relative_to(ROOT)), "sha256": sha(snap), "size": snap.stat().st_size}
    image = subprocess.check_output(["docker", "inspect", args.container_name, "--format", "{{.Image}}"], text=True).strip()
    sandbox_image_id = subprocess.check_output(
        ["docker", "image", "inspect", "gemma4-sandbox:local", "--format", "{{.Id}}"], text=True
    ).strip()
    venv_freeze = subprocess.check_output([str(PYTHON), "-m", "pip", "freeze", "--all"], text=True)
    # Dirty/untracked harness files cannot be recovered from a commit hash alone.
    # Preserve the exact executable sources and submission text before launching.
    source_paths = [ROOT / "local_verify/run_agent.py", Path(__file__).resolve(),
                    PIPE / "scripts/finalize_panel_provenance.py",
                    ROOT / ".venv/lib/python3.12/site-packages/swegemma/evaluate.py",
                    verifier_source,
                    ROOT / ".venv/lib/python3.12/site-packages/swegemma/results.py"]
    source_paths.extend((ROOT / "local_verify").glob("tool_policy_*.py"))
    source_snapshot = {}
    for source_path in source_paths:
        relative = source_path.relative_to(ROOT)
        destination = exp_dir / "code_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source_path.read_bytes())
        source_snapshot[str(relative)] = sha(destination)
    for source_path in sorted(submission.rglob("*")):
        if source_path.is_file() and "adapters" not in source_path.relative_to(submission).parts:
            destination = exp_dir / "submission_config_snapshot" / source_path.relative_to(submission)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source_path.read_bytes())
    (exp_dir / "environment.freeze.txt").write_text(venv_freeze)
    manifest = {
        "experiment_id": exp_id, "created_utc": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        "candidate_label": args.candidate,
        "code_snapshot_sha256": source_snapshot,
        "purpose": ("full DEVELOPMENT baseline matrix continuation" if continuation else
                    "full DEVELOPMENT baseline matrix" if args.full_development else
                    "targeted DEVELOPMENT scaffold/tool-policy comparison" if args.task_ids else
                    "DEVELOPMENT diagnostic checkpoint panel"),
        "base_model": args.base_model,
        "checkpoint_sha256": weight_hash,
        "base_model_identity": {
            "path": str(model_path.relative_to(ROOT)),
            "config_sha256": sha(model_path / "config.json"),
            "weights_sha256": sha(model_path / "model.safetensors"),
            "generation_config_sha256": sha(model_path / "generation_config.json"),
        },
        "adapter_path": str(adapter) if adapter else None, "adapter_sha256": weight_hash if adapter else None,
        "adapter_config_sha256": sha(config) if adapter else None, "prompt_sha256": sha(submission / "prompts/system.md"),
        "agent_config_sha256": sha(submission / "agent.yaml"),
        "sampling_config_sha256": sha(submission / "configs/sampling.yaml"),
        "evaluation_config_sha256": sha(submission / "eval_config.yaml"),
        "submission_dir": str(submission.relative_to(ROOT)),
        "submission_configuration_files": {
            str(p.relative_to(submission)): sha(p)
            for p in sorted(submission.rglob("*"))
            if p.is_file() and "adapters" not in p.relative_to(submission).parts
        },
        "runner_sha256": sha(ROOT / "local_verify/run_agent.py"),
        "evaluator_source_sha256": sha(ROOT / ".venv/lib/python3.12/site-packages/swegemma/evaluate.py"),
        "evaluator_verification_source_sha256": sha(ROOT / ".venv/lib/python3.12/site-packages/swegemma/harness/verification.py"),
        "evaluator_workspace_import_guard": True,
        "evaluator_results_source_sha256": sha(ROOT / ".venv/lib/python3.12/site-packages/swegemma/results.py"),
        "task_file_sha256": sha(PKG / "tasks.jsonl"), "git": git_state(),
        "environment": {"python": sys.version, "platform": platform.platform(), "vllm_image_id": image,
                        "evaluator_sandbox_image_id": sandbox_image_id,
                        "python_environment_freeze_sha256": hashlib.sha256(venv_freeze.encode()).hexdigest(),
                        "vllm_host_config_sha256": hashlib.sha256(json.dumps(docker["HostConfig"], sort_keys=True).encode()).hexdigest(),
                        "vllm_environment_sha256": hashlib.sha256(json.dumps(docker["Config"].get("Env", []), sort_keys=True).encode()).hexdigest(),
                        "model_api_port": args.server_port,
                        "container_command": docker["Config"]["Cmd"], "container_image": docker["Config"]["Image"]},
        "sampling": {"temperature": 0.1, "top_p": 0.95, "thinking_budget": 0,
                     "include_thoughts": False, "seed": "UNKNOWN (vLLM command omits explicit seed; recorded default in historical logs is 0)"},
        "tool_schema": _agent_tools(submission),
        "timeout": {"task_minutes": 4.5, "command_seconds": 120, "max_tool_calls": 60, "max_turns": 100},
        "context_compaction": {
            "compaction_interval": args.context_compaction_interval,
            "overlap_size": args.context_overlap,
            "token_threshold": args.context_token_threshold,
            "event_retention_size": args.context_event_retention,
        },
        "task_ids": panel, "split": "DEVELOPMENT",
        "selection_gold_informed": bool(args.selection_gold_informed),
        "selection_basis": args.selection_basis,
        "task_type_routing": ({"path": str(routing.relative_to(ROOT)), "sha256": sha(routing),
                               "statement_only": True} if routing else None),
        "locator_hints": ({"path": str(locator_hints.relative_to(ROOT)), "sha256": sha(locator_hints),
                           "generation_basis": "problem statement + exact task snapshot only",
                           "gold_or_test_patch_read": False} if locator_hints else None),
        "tool_policy_guard": ({"enabled": True,
                               "path": ("local_verify/tool_policy_edit_schema.py" if args.explicit_edit_schema else
                                        "local_verify/tool_policy_read_range_recovery.py" if args.range_read_recovery else
                                        "local_verify/tool_policy_read_range_normalizer.py" if args.normalize_read_range_args else
                                        "local_verify/tool_policy_file_outline.py" if args.repeated_file_outline else
                                        "local_verify/tool_policy_python_syntax.py" if args.python_syntax_preflight else
                                        "local_verify/tool_policy_post_edit_checkpoint.py" if args.post_edit_checkpoint else
                                        "local_verify/tool_policy_stall_checkpoint.py" if args.stalled_investigation_checkpoint else
                                        "local_verify/tool_policy_empty_streak.py" if args.empty_search_streak_guard else
                                        "local_verify/tool_policy_empty_search_guard.py" if args.block_empty_search_repeats else
                                        "local_verify/tool_policy_compact.py" if args.compact_duplicate_results else
                                        "local_verify/tool_policy_semantic_rescue.py" if args.semantic_search_rescue
                                        else "local_verify/tool_policy_nudge.py" if args.tool_policy_nudge
                                        else "local_verify/tool_policy_guard.py"),
                               "sha256": sha(ROOT / ("local_verify/tool_policy_edit_schema.py" if args.explicit_edit_schema else
                                                    "local_verify/tool_policy_read_range_recovery.py" if args.range_read_recovery else
                                                    "local_verify/tool_policy_read_range_normalizer.py" if args.normalize_read_range_args else
                                                    "local_verify/tool_policy_file_outline.py" if args.repeated_file_outline else
                                                    "local_verify/tool_policy_python_syntax.py" if args.python_syntax_preflight else
                                                    "local_verify/tool_policy_post_edit_checkpoint.py" if args.post_edit_checkpoint else
                                                    "local_verify/tool_policy_stall_checkpoint.py" if args.stalled_investigation_checkpoint else
                                                    "local_verify/tool_policy_empty_streak.py" if args.empty_search_streak_guard else
                                                    "local_verify/tool_policy_empty_search_guard.py" if args.block_empty_search_repeats else
                                                    "local_verify/tool_policy_compact.py" if args.compact_duplicate_results else
                                                    "local_verify/tool_policy_semantic_rescue.py" if args.semantic_search_rescue
                                                    else "local_verify/tool_policy_nudge.py" if args.tool_policy_nudge
                                                    else "local_verify/tool_policy_guard.py")),
                               "mode": ("append_explicit_edit_file_top_level_schema_example"
                                        if args.explicit_edit_schema else
                                        "normalize_exact_range_typos_then_block_exact_range_after_two_reads"
                                        if args.range_read_recovery else
                                        "normalize_exact_trailing_quote_read_range_keys_and_decimal_strings"
                                        if args.normalize_read_range_args else
                                        "task_local_ast_outline_plus_issue_title_source_matches_after_three_reads"
                                        if args.repeated_file_outline else
                                        "sandbox_local_ast_parse_after_successful_python_edit"
                                        if args.python_syntax_preflight else
                                        "procedural_checkpoint_after_successful_edit_and_first_focused_test_failure"
                                        if args.post_edit_checkpoint else
                                        "one_time_progress_checkpoint_after_150_seconds_without_successful_edit"
                                        if args.stalled_investigation_checkpoint else
                                        "suppress_grep_rg_find_after_8_consecutive_empty_results_until_read_or_edit"
                                        if args.empty_search_streak_guard else
                                        "block_exact_repeat_after_two_successful_empty_read_only_commands"
                                        if args.block_empty_search_repeats else
                                        "compact_duplicate_successful_read_only_result_after_two_identical_calls"
                                        if args.compact_duplicate_results else
                                        "cached_duplicate_result_plus_semantic_search_after_repeated_empty_query"
                                        if args.semantic_search_rescue else
                                        "cached_result_plus_progress_nudge_after_two_calls"
                                        if args.tool_policy_nudge else "block_after_two_identical_calls"),
                               "identical_call_allowance": 2,
                               "read_only_command_prefixes": ["grep", "rg", "find", "cat", "head", "tail", "nl", "git status", "git diff", "git show"]}
                              if (args.tool_policy_guard or args.tool_policy_nudge or args.semantic_search_rescue
                                  or args.compact_duplicate_results or args.block_empty_search_repeats
                                  or args.empty_search_streak_guard or args.stalled_investigation_checkpoint
                                  or args.post_edit_checkpoint or args.python_syntax_preflight
                                  or args.repeated_file_outline or args.normalize_read_range_args
                                  or args.range_read_recovery or args.explicit_edit_schema) else None),
        "selection_outcome_informed": not args.full_development,
        "task_snapshots": snapshots,
        "evaluator": "gemma-4-developer-agent/swegemma.Evaluator; evaluator source hash recorded above",
        "pre_run": True,
    }
    if continuation:
        manifest["continuation_of"] = continuation
        # Fail closed if anything that defines the inference experiment drifted.
        prior_manifest_path = args.resume_from.resolve() / "manifest.pre_run.json"
        prior = json.loads(prior_manifest_path.read_text())
        for field in ("base_model", "base_model_identity", "adapter_sha256", "adapter_config_sha256",
                      "prompt_sha256", "agent_config_sha256", "sampling_config_sha256",
                      "evaluation_config_sha256", "runner_sha256", "evaluator_source_sha256",
                      "evaluator_verification_source_sha256", "evaluator_results_source_sha256",
                      "environment", "sampling", "tool_schema", "timeout", "task_file_sha256",
                      "submission_dir", "tool_policy_guard", "task_type_routing", "context_compaction"):
            if manifest.get(field) != prior.get(field):
                raise SystemExit(f"resume experiment drift in {field}; refusing continuation")
        if manifest.get("locator_hints") != prior.get("locator_hints"):
            raise SystemExit("resume experiment drift in locator_hints; refusing continuation")
        for tid in panel:
            if manifest["task_snapshots"].get(tid) != prior["task_snapshots"].get(tid):
                raise SystemExit(f"resume task snapshot drift for {tid}; refusing continuation")
    manifest["verification_runtime_sha256"] = sha(ROOT / "experiments/exp_G001_verify_fix/verification_runtime.py")
    manifest["experiment_agent_sha256"] = sha(ROOT / "experiments/exp_G001_verify_fix/run_fixed_agent.py")
    manifest["experiment_panel_sha256"] = sha(Path(__file__))
    (exp_dir / "manifest.pre_run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not args.execute:
        print(exp_dir)
        return
    results_dir = exp_dir / "results"
    env = os.environ.copy()
    env["SUBMISSION_DIR"] = str(submission)
    env["GEMMA_MODEL_NAME"] = args.base_model
    env["RESULTS_DIR"] = str(results_dir)
    env["EXPERIMENT_MANIFEST_PATH"] = str(exp_dir / "manifest.pre_run.json")
    env["VLLM_PORT"] = str(args.server_port)
    env["VLLM_API_BASE"] = f"http://127.0.0.1:{args.server_port}/v1"
    if routing:
        env["TASK_TYPE_ROUTING_PATH"] = str(routing)
    if locator_hints:
        env["LOCATOR_HINTS_PATH"] = str(locator_hints)
    if (args.tool_policy_guard or args.tool_policy_nudge or args.semantic_search_rescue
            or args.compact_duplicate_results or args.block_empty_search_repeats or args.empty_search_streak_guard
            or args.stalled_investigation_checkpoint or args.post_edit_checkpoint
            or args.python_syntax_preflight or args.repeated_file_outline or args.normalize_read_range_args
            or args.range_read_recovery or args.explicit_edit_schema):
        env["TOOL_POLICY_GUARD"] = "1"
    command = [str(PYTHON), str(ROOT / "experiments/exp_G001_verify_fix/run_fixed_agent.py"), *panel]
    start = time.time()
    completed = subprocess.run(command, cwd=ROOT, env=env)
    post = {"exit_code": completed.returncode, "wall_seconds": round(time.time() - start, 2), "attempts": []}
    summary = results_dir / "summary.jsonl"
    rows = [json.loads(s) for s in summary.read_text().splitlines() if s.strip()] if summary.exists() else []
    for row in rows:
        tid = row["instance_id"]
        task_dir = results_dir / tid
        files = []
        for p in (results_dir / "traces" / f"trace_{tid}.json",
                  results_dir / "patches" / f"{tid}.patch",
                  results_dir / "logs" / f"{tid}.log"):
            if p.is_file():
                files.append({"path": str(p.relative_to(exp_dir)), "sha256": sha(p)})
        post["attempts"].append({**row, "task_id": tid, "attempt_id": f"{exp_id}:{tid}:1", "files": files,
                                 "snapshot_sha256": snapshots.get(tid, {}).get("sha256"),
                                 "checkpoint_sha256": weight_hash})
    (exp_dir / "run_result.json").write_text(json.dumps(post, indent=2) + "\n")
    subprocess.run([str(PYTHON), str(PIPE / "scripts/finalize_panel_provenance.py"),
                    str(exp_dir.relative_to(ROOT))], cwd=ROOT, check=True)
    print(json.dumps({"experiment_id": exp_id, "exit_code": completed.returncode,
                      "completed_tasks": len(rows), "results": str(exp_dir.relative_to(ROOT))}, indent=2))
    if completed.returncode:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
