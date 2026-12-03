"""Run the qwen_teacher submission through the swegemma harness.

Clone of local_verify/run_agent.py for the isolated Qwen teacher
experiment: identical flow, but the model name is the local vLLM model
("spark" by default, TEACHER_MODEL env var) instead of the Gemma model,
and the defaults point at submissions/qwen_teacher and
results/qwen_teacher.

This process does not modify run_agent.py, submission_2, or any existing
results. The vLLM server must already be running on 127.0.0.1:8000
(served separately; see the pilot supervisor for health checks).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "gemma-4-developer-agent"
MODEL_NAME = os.environ.get("TEACHER_MODEL", "spark")
AGENT = Path(os.environ.get("SUBMISSION_DIR", ROOT / "submissions" / "qwen_teacher"))
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results" / "qwen_teacher" / "default"))
API_BASE = "http://127.0.0.1:8000/v1"


def main() -> None:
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
    from swegemma.models.task import load_tasks

    litellm.drop_params = True

    declared_models = discover_declared_models(AGENT)
    if declared_models != {MODEL_NAME}:
        sys.exit(f"submission must declare only {MODEL_NAME}, found {declared_models}")
    declared = MODEL_NAME
    adapters = discover_adapters(AGENT)
    server = VllmServer(
        VllmConfig(model=MODEL_NAME, host="127.0.0.1", port=8000),
        adapter_manifest=adapters,
    )
    models = server.create_model_registry(
        aliases=[declared, MODEL_NAME],
        model_prefix="openai/",
        api_key="EMPTY",
    )

    raw = yaml.safe_load((AGENT / "eval_config.yaml").read_text(encoding="utf-8"))
    section = raw.get("evaluation", raw)
    limits, gen_constraints = build_submission_limits()
    tasks = load_tasks(PKG / "tasks.jsonl")
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    if only:
        wanted = set(only)
        tasks = [t for t in tasks if t.instance_id in wanted]
        missing = wanted - {t.instance_id for t in tasks}
        if missing:
            sys.exit(f"unknown task(s): {', '.join(sorted(missing))}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / "summary.jsonl"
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
        tasks_path=ROOT / "gemma-4-developer-agent" / "tasks.jsonl",
        snapshots_dir=ROOT / "gemma-4-developer-agent" / "snapshots",
        results_dir=RESULTS,
        submission_dir=AGENT,
        models=models,
        image="gemma4-sandbox:local",
        sandbox="docker",
        timeout_seconds=int(section.get("timeout_seconds", 120)),
        max_time_minutes=float(section.get("max_time_minutes", 9)),
        max_tool_calls=int(section.get("max_tool_calls", 80)),
        max_turns=int(section.get("max_turns", 120)),
        limits=limits,
        generation_constraints=gen_constraints,
        adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(
            min_tokens=2048, ttl_seconds=1800, cache_intervals=10
        ),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15,
            overlap_size=2,
            token_threshold=14336,
            event_retention_size=5,
        ),
        graph_dir=str(ROOT / "gemma-4-developer-agent" / "graphs"),
        embeddings_dir=str(ROOT / "gemma-4-developer-agent" / "embeddings"),
        wheels_dir=ROOT / "gemma-4-developer-agent" / "wheels",
        verbose=False,
        display_mode="quiet",
    )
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
            result = await evaluator.evaluate_task(
                task=task, task_index=idx, total_tasks=len(tasks)
            )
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
            # Per-attempt artifacts so each attempt dir is self-contained:
            # final diff (agent patch) + hidden test-patch evaluation result.
            safe = task.instance_id.replace("/", "__")
            patches_dir = RESULTS / "patches"
            patches_dir.mkdir(parents=True, exist_ok=True)
            (patches_dir / f"{safe}.patch").write_text(
                result.agent_patch or "", encoding="utf-8"
            )
            hidden_dir = RESULTS / "hidden_eval"
            hidden_dir.mkdir(parents=True, exist_ok=True)
            (hidden_dir / f"{safe}.json").write_text(json.dumps({
                "instance_id": task.instance_id,
                "resolved": ok,
                "test_exit_code": result.test_exit_code,
                "error": result.error,
                "test_output": result.test_output or "",
                "trace_json_path": (
                    str(result.trace_json_path)
                    if getattr(result, "trace_json_path", None) else None
                ),
            }, indent=2), encoding="utf-8")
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
