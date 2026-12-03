"""Run submission_2 through the swegemma harness against the public tasks.

Gemma is served separately (vLLM on http://127.0.0.1:8000/v1). This process
only drives the agent and the sandbox.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"
AGENT = Path(os.environ.get("SUBMISSION_DIR", ROOT / "submissions" / "submission_2"))
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results" / "agent_eval_r3"))
MODEL_NAME = os.environ.get("GEMMA_MODEL_NAME", "gemma-4-31b-it-qat-w4a16-ct")
VLLM_PORT = int(os.environ.get("VLLM_PORT", "8000"))
API_BASE = os.environ.get("VLLM_API_BASE", f"http://127.0.0.1:{VLLM_PORT}/v1")


def main() -> None:
    # Evaluation without a pre-run identity is not admissible evidence. The
    # dedicated runner creates this immutable manifest before this process is
    # launched; direct invocations must prepare the same contract first.
    manifest_value = os.environ.get("EXPERIMENT_MANIFEST_PATH")
    if not manifest_value:
        sys.exit("FATAL: EXPERIMENT_MANIFEST_PATH is required; use the provenanced run harness")
    manifest_path = Path(manifest_value).resolve()
    if not manifest_path.is_file():
        sys.exit(f"FATAL: missing pre-run experiment manifest: {manifest_path}")
    run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required_manifest = ("experiment_id", "prompt_sha256",
                         "agent_config_sha256", "evaluation_config_sha256",
                         "task_ids", "task_snapshots", "pre_run")
    missing_manifest = [k for k in required_manifest if not run_manifest.get(k)]
    if missing_manifest or run_manifest.get("pre_run") is not True:
        sys.exit(f"FATAL: incomplete or post-run experiment manifest: {missing_manifest}")
    if not (run_manifest.get("cloud_provider") == "NVIDIA NIM" and run_manifest.get("cloud_model_id") == MODEL_NAME):
        sys.exit("FATAL: checkpoint identity missing")
    if run_manifest.get("base_model") != MODEL_NAME:
        sys.exit("FATAL: requested model differs from manifest")
    guard_config = run_manifest.get("tool_policy_guard") or {}
    guard_enabled = os.environ.get("TOOL_POLICY_GUARD") == "1"
    if guard_enabled != bool(guard_config.get("enabled")):
        sys.exit("FATAL: tool-policy guard environment does not match pre-run manifest")
    if guard_enabled:
        guard_relative = guard_config.get("path")
        if guard_relative not in {
            "local_verify/tool_policy_guard.py",
            "local_verify/tool_policy_nudge.py",
            "local_verify/tool_policy_semantic_rescue.py",
            "local_verify/tool_policy_compact.py",
            "local_verify/tool_policy_empty_search_guard.py",
            "local_verify/tool_policy_empty_streak.py",
            "local_verify/tool_policy_stall_checkpoint.py",
            "local_verify/tool_policy_post_edit_checkpoint.py",
            "local_verify/tool_policy_python_syntax.py",
            "local_verify/tool_policy_file_outline.py",
            "local_verify/tool_policy_read_range_normalizer.py",
            "local_verify/tool_policy_read_range_recovery.py",
            "local_verify/tool_policy_edit_schema.py",
        }:
            sys.exit("FATAL: unapproved tool-policy module in pre-run manifest")
        guard_path = ROOT / guard_relative
        guard_sha = hashlib.sha256(guard_path.read_bytes()).hexdigest()
        if guard_config.get("sha256") != guard_sha:
            sys.exit("FATAL: tool-policy guard code hash mismatch")
    requested = {a for a in sys.argv[1:] if not a.startswith("-")}
    if requested and not requested <= set(run_manifest["task_ids"]):
        sys.exit("FATAL: requested tasks are not covered by the pre-run manifest")
    if RESULTS.exists() and any(RESULTS.iterdir()):
        sys.exit(f"FATAL: refusing to append to existing result directory: {RESULTS}")

    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("LITELLM_TELEMETRY", "False")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")

    import litellm
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from adk_submission.discovery import discover_declared_models
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.evaluate import Evaluator
    from swegemma.harness.verification import extract_test_files_from_patch, strip_protected_files_from_patch
    from swegemma.models.task import load_tasks

    guarded_tool_stats = None
    if guard_enabled:
        guard_module = Path(run_manifest["tool_policy_guard"]["path"]).stem
        if guard_module == "tool_policy_edit_schema":
            from tool_policy_edit_schema import install_tool_policy_guard, tool_policy_stats
        elif guard_module == "tool_policy_nudge":
            from tool_policy_nudge import install_tool_policy_guard, tool_policy_stats
        elif guard_module == "tool_policy_semantic_rescue":
            from tool_policy_semantic_rescue import install_tool_policy_guard, tool_policy_stats
        elif guard_module == "tool_policy_compact":
            from tool_policy_compact import install_tool_policy_guard, tool_policy_stats
        elif guard_module == "tool_policy_empty_search_guard":
            from tool_policy_empty_search_guard import install_tool_policy_guard, tool_policy_stats
        elif guard_module == "tool_policy_empty_streak":
            from tool_policy_empty_streak import install_tool_policy_guard, tool_policy_stats
        elif guard_module == "tool_policy_stall_checkpoint":
            from tool_policy_stall_checkpoint import install_tool_policy_guard, tool_policy_stats
        elif guard_module == "tool_policy_post_edit_checkpoint":
            from tool_policy_post_edit_checkpoint import install_tool_policy_guard, tool_policy_stats
        elif guard_module == "tool_policy_python_syntax":
            from tool_policy_python_syntax import install_tool_policy_guard, tool_policy_stats
        elif guard_module == "tool_policy_file_outline":
            from tool_policy_file_outline import install_tool_policy_guard, tool_policy_stats
        elif guard_module == "tool_policy_read_range_normalizer":
            from tool_policy_read_range_normalizer import install_tool_policy_guard, tool_policy_stats
        elif guard_module == "tool_policy_read_range_recovery":
            from tool_policy_read_range_recovery import install_tool_policy_guard, tool_policy_stats
        else:
            from tool_policy_guard import install_tool_policy_guard, tool_policy_stats
        install_tool_policy_guard()
        guarded_tool_stats = tool_policy_stats

    context_compaction = run_manifest.get("context_compaction") or {
        "compaction_interval": 15,
        "overlap_size": 2,
        "token_threshold": 14336,
        "event_retention_size": 5,
    }
    if (not isinstance(context_compaction.get("compaction_interval"), int)
            or context_compaction["compaction_interval"] < 1
            or not isinstance(context_compaction.get("token_threshold"), int)
            or context_compaction["token_threshold"] < 1
            or not isinstance(context_compaction.get("event_retention_size"), int)
            or context_compaction["event_retention_size"] < 0
            or not isinstance(context_compaction.get("overlap_size"), int)
            or context_compaction["overlap_size"] < 0):
        sys.exit("FATAL: invalid event-compaction settings in pre-run manifest")

    litellm.drop_params = True

    declared_models = discover_declared_models(AGENT)
    if declared_models != {MODEL_NAME}:
        sys.exit(f"submission must declare only {MODEL_NAME}, found {declared_models}")
    declared = MODEL_NAME
    adapters = discover_adapters(AGENT)
    from adk_submission.registry import ModelRegistry
    from google.adk.models.lite_llm import LiteLlm
    from dotenv import dotenv_values
    cloud_key = os.environ.get("NVIDIA_API_KEY") or dotenv_values(ROOT / ".env").get("NVIDIA_API_KEY")
    if not cloud_key: sys.exit("NVIDIA_API_KEY missing")
    models = ModelRegistry()
    # NIM smoke knobs: max_tokens=16384 + thinking kwargs (untouched arm4_3 prompts).
    enable_thinking = os.environ.get("NIM_ENABLE_THINKING", "1") != "0"
    models.register(
        MODEL_NAME,
        LiteLlm(
            model="openai/" + MODEL_NAME,
            api_base="https://integrate.api.nvidia.com/v1",
            api_key=cloud_key,
            timeout=int(os.environ.get("NIM_HTTP_TIMEOUT", "300")),
            num_retries=2,
            max_tokens=16384,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": enable_thinking,
                    "medium_effort": True,
                }
            },
        ),
    )

    raw = yaml.safe_load((AGENT / "eval_config.yaml").read_text(encoding="utf-8"))
    section = raw.get("evaluation", raw)
    limits, gen_constraints = build_submission_limits()
    tasks = load_tasks(PKG / "tasks.jsonl")
    # Optional, provenance-recorded task-family routing ablation. Profiles are
    # built from issue text only and contain no evaluator/gold fields.
    routing_value = os.environ.get("TASK_TYPE_ROUTING_PATH")
    routing_profiles = {}
    if routing_value:
        routing_path = Path(routing_value).resolve()
        recorded_routing = run_manifest.get("task_type_routing") or {}
        if not recorded_routing.get("statement_only"):
            sys.exit("FATAL: task routing is not present in the pre-run manifest")
        routing_hash = hashlib.sha256(routing_path.read_bytes()).hexdigest()
        if recorded_routing.get("sha256") != routing_hash:
            sys.exit("FATAL: task routing profile hash mismatch")
        routing_doc = json.loads(routing_path.read_text(encoding="utf-8"))
        if routing_doc.get("gold_or_test_patch_read_for_labels") is not False:
            sys.exit("FATAL: task routing profiles are not certified issue-only")
        routing_profiles = routing_doc.get("profiles", {})
    elif run_manifest.get("task_type_routing"):
        sys.exit("FATAL: manifest requires task routing profiles")
    locator_value = os.environ.get("LOCATOR_HINTS_PATH")
    locator_profiles = {}
    if locator_value:
        locator_path = Path(locator_value).resolve()
        recorded_locator = run_manifest.get("locator_hints") or {}
        if recorded_locator.get("gold_or_test_patch_read") is not False:
            sys.exit("FATAL: locator hints are not certified gold/test-patch-free")
        locator_hash = hashlib.sha256(locator_path.read_bytes()).hexdigest()
        if recorded_locator.get("sha256") != locator_hash:
            sys.exit("FATAL: locator hint profile hash mismatch")
        locator_doc = json.loads(locator_path.read_text())
        if locator_doc.get("gold_or_test_patch_read") is not False:
            sys.exit("FATAL: locator source profile is not certified gold/test-patch-free")
        locator_profiles = locator_doc.get("profiles", {})
    elif run_manifest.get("locator_hints"):
        sys.exit("FATAL: manifest requires locator hints")
    if locator_profiles and routing_profiles:
        sys.exit("FATAL: locator hints and task routing cannot be combined")
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    if only:
        wanted = set(only)
        tasks = [t for t in tasks if t.instance_id in wanted]
        missing = wanted - {t.instance_id for t in tasks}
        if missing:
            sys.exit(f"unknown task(s): {', '.join(sorted(missing))}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / "summary.jsonl"
    task_results_path = RESULTS / "task_results.jsonl"
    done = set()
    if summary_path.exists():
        for line in summary_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["instance_id"])
    if done:
        tasks = [t for t in tasks if t.instance_id not in done]
        print(f"resume: skipping {len(done)} finished tasks, {len(tasks)} left",
              flush=True)
    config = EvalConfig(
        tasks_path=PKG / "tasks.jsonl",
        snapshots_dir=PKG / "snapshots",
        results_dir=RESULTS,
        submission_dir=AGENT,
        models=models,
        image="gemma4-sandbox:local",
        sandbox="docker",
        timeout_seconds=int(section.get("timeout_seconds", 120)),
        max_time_minutes=float(section.get("max_time_minutes", 4.5)),
        max_tool_calls=int(section.get("max_tool_calls", 60)),
        max_turns=int(section.get("max_turns", 100)),
        limits=limits,
        generation_constraints=gen_constraints,
        adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(
            min_tokens=2048, ttl_seconds=1800, cache_intervals=10
        ),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=context_compaction["compaction_interval"],
            overlap_size=context_compaction["overlap_size"],
            token_threshold=context_compaction["token_threshold"],
            event_retention_size=context_compaction["event_retention_size"],
        ),
        graph_dir=str(PKG / "graphs"),
        embeddings_dir=str(PKG / "embeddings"),
        wheels_dir=PKG / "wheels",
        verbose=False,
        display_mode="quiet",
    )
    # Untouched arm4_3 smoke: do NOT install verify_fix runtime hooks.
    evaluator = Evaluator(config)
    print(
        f"tasks={len(tasks)} submission={AGENT} results={RESULTS} "
        f"model={MODEL_NAME} adapters={list(adapters.adapters) if adapters else []} "
        f"api={API_BASE}",
        flush=True,
    )
    resolved = 0

    async def run_all() -> None:
        nonlocal resolved
        for idx, task in enumerate(tasks, start=1):
            print(f"[{idx}/{len(tasks)}] {task.instance_id} starting", flush=True)
            if routing_profiles:
                profile = routing_profiles.get(task.instance_id)
                if not profile:
                    sys.exit(f"FATAL: missing task type profile for {task.instance_id}")
                statement_hash = hashlib.sha256(task.problem_statement.encode()).hexdigest()
                if profile.get("problem_statement_sha256") != statement_hash:
                    sys.exit(f"FATAL: task type profile statement mismatch for {task.instance_id}")
                routed_task = replace(task, problem_statement=(
                    "Investigation profile (heuristic from this issue statement and repository; "
                    "revise it if code evidence disagrees):\n"
                    f"Family: {profile['primary_family']}\n"
                    f"Estimated scope: {profile['estimated_difficulty']} (uncertain heuristic)\n"
                    f"Suggested workflow: {profile['workflow_profile']}\n\n"
                    "Task:\n" + task.problem_statement
                ))
            elif locator_profiles:
                profile = locator_profiles.get(task.instance_id)
                if not profile:
                    sys.exit(f"FATAL: missing locator hints for {task.instance_id}")
                statement_hash = hashlib.sha256(task.problem_statement.encode()).hexdigest()
                snap_hash = (run_manifest.get("task_snapshots", {}).get(task.instance_id) or {}).get("sha256")
                if profile.get("problem_statement_sha256") != statement_hash:
                    sys.exit(f"FATAL: locator statement mismatch for {task.instance_id}")
                if profile.get("snapshot_sha256") != snap_hash:
                    sys.exit(f"FATAL: locator snapshot mismatch for {task.instance_id}")
                sections = []
                for label, key in (("IMPLEMENTATION candidates", "implementation"),
                                   ("TEST candidates", "tests"),
                                   ("DOC/EXAMPLE candidates", "docs_examples")):
                    paths = profile.get(key) or []
                    if paths:
                        sections.append(label + ":\n" + "\n".join(f"- {path}" for path in paths))
                excerpts = []
                for excerpt in profile.get("source_excerpts") or []:
                    path = excerpt.get("path")
                    start = excerpt.get("start_line")
                    end = excerpt.get("end_line")
                    content = excerpt.get("text")
                    if path and isinstance(start, int) and isinstance(end, int) and isinstance(content, str):
                        excerpts.append(f"{path}:{start}-{end}\n```python\n{content}\n```")
                hint = (
                    "Gold-free locator suggestions generated from this issue statement and exact task snapshot. "
                    "They are heuristic candidates, not evidence that a listed file is defective. Verify behavior "
                    "in implementation code; inspect tests or documentation when the task calls for them.\n\n"
                    + "\n\n".join(sections) + "\n\n"
                )
                if excerpts:
                    hint += (
                        "Matching source excerpts from the exact base snapshot follow. They are context only; "
                        "verify the current file and use exact text before editing.\n\n"
                        + "\n\n".join(excerpts) + "\n\n"
                    )
                routed_task = replace(task, problem_statement=hint + "Task:\n" + task.problem_statement)
            else:
                routed_task = task
            result = await evaluator.evaluate_task(
                task=routed_task, task_index=idx, total_tasks=len(tasks)
            )
            # Persist both the generated patch and the exact evaluator-effective
            # patch immediately after this task. TaskResult.agent_patch is the
            # same input passed to verify_task; protected test/config paths are
            # stripped there before application, so record that exact effective
            # byte string separately as the evaluated patch.
            safe_id = task.instance_id.replace("/", "__")
            patches_dir = RESULTS / "patches"
            patches_dir.mkdir(parents=True, exist_ok=True)
            generated_patch = result.agent_patch or ""
            target_test_files = (
                list(task.test_files)
                if task.test_files
                else extract_test_files_from_patch(task.test_patch)
            )
            evaluated_patch = (
                strip_protected_files_from_patch(
                    generated_patch, extra_protected_paths=target_test_files
                )
                if not (task.repo.startswith("test/mock_repo") and task.base_commit == "123456")
                else generated_patch
            )
            generated_path = patches_dir / f"{safe_id}.generated.patch"
            evaluated_path = patches_dir / f"{safe_id}.patch"
            generated_path.write_text(generated_patch, encoding="utf-8")
            evaluated_path.write_text(evaluated_patch, encoding="utf-8")

            def digest(data: bytes) -> str:
                return hashlib.sha256(data).hexdigest()

            trace_path = Path(result.trace_json_path) if result.trace_json_path else None
            if trace_path and not trace_path.is_absolute():
                trace_path = RESULTS / trace_path
            if trace_path and not trace_path.is_file():
                trace_path = None
            run_manifest_path = os.environ.get("EXPERIMENT_MANIFEST_PATH")
            attempt_id = None
            snapshot_sha256 = None
            checkpoint_sha256 = None
            if run_manifest_path:
                current_manifest = json.loads(Path(run_manifest_path).read_text(encoding="utf-8"))
                attempt_id = f"{current_manifest['experiment_id']}:{task.instance_id}:1"
                snapshot_sha256 = (current_manifest.get("task_snapshots", {}).get(task.instance_id) or {}).get("sha256")
                checkpoint_sha256 = current_manifest.get("checkpoint_sha256") or current_manifest.get("adapter_sha256")
            task_result_record = {
                "instance_id": task.instance_id,
                "attempt_id": attempt_id,
                "resolved": bool(result.resolved),
                "test_exit_code": result.test_exit_code,
                "error": result.error,
                "agent_patch_size": len(generated_patch),
                "evaluator_patch_size": len(evaluated_patch),
                "generated_patch_path": str(generated_path.relative_to(RESULTS)),
                "generated_patch_sha256": digest(generated_patch.encode("utf-8")),
                "evaluated_patch_path": str(evaluated_path.relative_to(RESULTS)),
                "evaluated_patch_sha256": digest(evaluated_patch.encode("utf-8")),
                "trajectory_path": str(trace_path.relative_to(RESULTS)) if trace_path else None,
                "trajectory_sha256": digest(trace_path.read_bytes()) if trace_path else None,
                "snapshot_sha256": snapshot_sha256,
                "checkpoint_sha256": checkpoint_sha256,
                "cloud_model_id": MODEL_NAME,
                "patch_evaluator_same_call": True,
            }
            if guarded_tool_stats:
                task_result_record["tool_policy_guard"] = guarded_tool_stats(task.instance_id)
            with task_results_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(task_result_record) + "\n")
            ok = bool(result.resolved)
            resolved += int(ok)
            row = {
                "instance_id": task.instance_id,
                "resolved": ok,
                "exit_code": result.test_exit_code,
                "patch_chars": len(result.agent_patch or ""),
                "tool_calls": result.tool_calls,
                "duration_seconds": round(float(result.duration_seconds or 0), 1),
                "error": (result.error or "")[:500],
            }
            with summary_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(
                f"[{idx}/{len(tasks)}] {task.instance_id} "
                f"resolved={ok} exit={result.test_exit_code} "
                f"patch={row['patch_chars']} tools={result.tool_calls} "
                f"dur={row['duration_seconds']}s  running {resolved}/{idx}",
                flush=True,
            )

    asyncio.run(run_all())
    print(f"DONE resolved={resolved}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
