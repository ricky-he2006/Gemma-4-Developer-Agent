"""Run the glm_teacher submission through the swegemma harness.

Clone of local_verify/qwen_run_agent.py for the GLM-5.3 / NVIDIA NIM
teacher experiment: identical flow, but the model is the remote
OpenAI-compatible NIM endpoint (z-ai/glm-5.3) reached through the local
rate-limiting passthrough proxy at 127.0.0.1:8900 (see
local_verify/glm_nim_proxy.py), instead of the local vLLM "spark" model.

Provider-specific settings for GLM-5.3 (verified against the live
endpoint by gemma4-swe/scripts/glm_nim_api_test.py):
  - extra_body.reasoning_effort="max"  -> strongest server-side thinking
  - temperature=0.2, max_output_tokens=32768 (see
    submissions/glm_teacher/configs/sampling.yaml; 1M-token context)
  - generous per-request timeout (NIM latency on big contexts)
  - relaxed context compaction (14k threshold is overkill at 1M ctx)

The NVIDIA API key is NOT read here: the proxy holds it. This process
does not modify run_agent.py, qwen_run_agent.py, submission_2, or any
existing results. The proxy must already be running on 127.0.0.1:8900.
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
TASKS_JSONL = Path(os.environ["TASKS_JSONL"]) if os.environ.get("TASKS_JSONL") else (PKG / "tasks.jsonl")
TASK_SNAPSHOTS = Path(os.environ["TASK_SNAPSHOTS_DIR"]) if os.environ.get("TASK_SNAPSHOTS_DIR") else (PKG / "snapshots")
MODEL_NAME = os.environ.get("TEACHER_MODEL", "z-ai/glm-5.3")
AGENT = Path(os.environ.get("SUBMISSION_DIR", ROOT / "submissions" / "glm_teacher"))
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results" / "glm53_nim_teacher" / "default"))
PROXY_PORT = int(os.environ.get("GLM_NIM_PROXY_PORT", "8900"))
API_BASE = f"http://127.0.0.1:{PROXY_PORT}/v1"


def install_nim_reasoning_dedupe() -> None:
    """Keep only ``reasoning_content`` on outgoing assistant messages.

    The NVIDIA NIM endpoint's serde model aliases ``reasoning`` to
    ``reasoning_content``: an assistant message carrying BOTH keys
    deserializes as a duplicate field (HTTP 400 "duplicate field
    `reasoning_content`"). adk_submission's install_litellm_reasoning_patch
    mirrors ``reasoning_content`` -> ``reasoning`` for the local vLLM
    teacher; for NIM we canonicalize to the single ``reasoning_content``
    key (verified accepted by the endpoint).

    Two layers (both needed):
      1. Replace generation._normalize_reasoning_message with a NIM-safe
         version that never adds ``reasoning``. Every wrapper installed by
         install_litellm_reasoning_patch calls that module global at call
         time, so this neutralizes the mirror at all layers — including
         wrappers re-installed later (apply_thinking_config_to_model calls
         install_litellm_reasoning_patch again during agent construction,
         which re-wraps _get_completion_inputs ON TOP of layer 2 and
         re-mirrors after the pop).
      2. Re-wrap the module-level ``_get_completion_inputs`` as a final
         canonicalization stop, and flag it _adk_submission_reasoning_patched
         so no future re-install wraps it again.
    """
    try:
        import adk_submission.resolvers.generation as _gen

        if not getattr(_gen._normalize_reasoning_message, "_glm_nim_safe", False):
            def _nim_safe_normalize(msg):
                items = msg if isinstance(msg, list) else [msg]
                for m in items:
                    if not isinstance(m, dict):
                        continue
                    rc, r = m.get("reasoning_content"), m.get("reasoning")
                    if rc in (None, "") and r not in (None, ""):
                        m.pop("reasoning", None)
                        m["reasoning_content"] = r
                    else:
                        m.pop("reasoning", None)
                return msg

            _nim_safe_normalize._glm_nim_safe = True  # type: ignore[attr-defined]
            _gen._normalize_reasoning_message = _nim_safe_normalize
    except ImportError:
        pass

    from google.adk.models import lite_llm

    def _canonicalize(messages):
        if not isinstance(messages, list):
            if os.environ.get("GLM_DEDUPE_DEBUG"):
                print(f"[nim-dedupe] _canonicalize: NOT a list: "
                      f"{type(messages).__name__}", file=sys.stderr, flush=True)
            return messages
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if "reasoning" not in msg and "reasoning_content" not in msg:
                continue
            r, rc = msg.get("reasoning"), msg.get("reasoning_content")
            if r in (None, ""):
                if msg.pop("reasoning", None) is not None:
                    _dbg["stripped"] += 1
            elif rc in (None, ""):
                msg.pop("reasoning", None)
                msg["reasoning_content"] = r
                _dbg["stripped"] += 1
            else:
                if msg.pop("reasoning", None) is not None:
                    _dbg["stripped"] += 1
        return messages

    fn = lite_llm._get_completion_inputs
    if getattr(fn, "_glm_nim_reasoning_dedupe", False):
        return

    _dbg = {"calls": 0, "stripped": 0}

    async def _dedupe_get_completion_inputs(*args, **kwargs):
        res = await fn(*args, **kwargs)
        if isinstance(res, tuple) and res:
            msgs = res[0]
            _dbg["calls"] += 1
            n0 = _dbg["stripped"]
            res = (_canonicalize(msgs), *res[1:])
            if os.environ.get("GLM_DEDUPE_DEBUG"):
                for i, m in enumerate(msgs or []):
                    if isinstance(m, dict) and m.get("role") == "assistant":
                        print(f"[nim-dedupe] call#{_dbg['calls']} after "
                              f"msg[{i}] keys={sorted(m)} list_id={id(msgs)} "
                              f"dict_id={id(m)} stripped={_dbg['stripped'] - n0}",
                              file=sys.stderr, flush=True)
        return res

    _dedupe_get_completion_inputs._glm_nim_reasoning_dedupe = True  # type: ignore[attr-defined]
    # Flag so adk_submission's re-installs skip wrapping this again.
    _dedupe_get_completion_inputs._adk_submission_reasoning_patched = True  # type: ignore[attr-defined]
    lite_llm._get_completion_inputs = _dedupe_get_completion_inputs


def main() -> None:
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("LITELLM_TELEMETRY", "False")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")

    import litellm
    from adk_submission import VllmConfig, VllmServer
    from adk_submission.discovery import discover_declared_models
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.evaluate import Evaluator
    from swegemma.models.task import load_tasks

    # Public reference patches contain literal Python/f-string braces. ADK's
    # instruction interpolation otherwise treats these as session variables.
    # Preserve the complete supplied instruction without changing code bytes.
    from google.adk.utils import instructions_utils
    original_inject = instructions_utils.inject_session_state

    async def inject_reference_instruction(template, readonly_context):
        if "Supplied public production reference patch\n```diff\n" in template:
            return template
        return await original_inject(template, readonly_context)

    instructions_utils.inject_session_state = inject_reference_instruction

    litellm.drop_params = True

    # Layered after adk_submission's reasoning patch (installed at
    # import time): NIM rejects the mirrored ``reasoning`` key.
    install_nim_reasoning_dedupe()

    declared_models = discover_declared_models(AGENT)
    if declared_models != {MODEL_NAME}:
        sys.exit(f"submission must declare only {MODEL_NAME}, found {declared_models}")
    declared = MODEL_NAME
    # No adapters: the teacher is the raw NIM model.
    server = VllmServer(VllmConfig(model=MODEL_NAME, host="127.0.0.1",
                                   port=PROXY_PORT), adapter_manifest=None)
    models = server.create_model_registry(
        aliases=[declared, MODEL_NAME],
        model_prefix="openai/",
        api_key="EMPTY",  # the proxy injects the real NVIDIA key
    )

    # Provider-specific generation args for GLM-5.3 via NIM. The
    # generation resolver deep-copies _additional_args when it applies
    # the (absent) thinking config, so these values survive.
    for alias in models.list_available():
        m = models.get(alias)
        if not hasattr(m, "_additional_args"):
            continue
        extra = dict(m._additional_args or {})
        extra_body = dict(extra.get("extra_body") or {})
        extra_body.setdefault(
            "reasoning_effort", os.environ.get("GLM_REASONING_EFFORT", "max")
        )
        extra["extra_body"] = extra_body
        extra.setdefault("timeout", 2400)  # NIM latency on large contexts
        m._additional_args = extra

    raw = yaml.safe_load((AGENT / "eval_config.yaml").read_text(encoding="utf-8"))
    section = raw.get("evaluation", raw)
    limits, gen_constraints = build_submission_limits()
    tasks = load_tasks(TASKS_JSONL)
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
        tasks_path=TASKS_JSONL,
        snapshots_dir=TASK_SNAPSHOTS,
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
        adapter_manifest=None,
        context_cache_config=ContextCacheConfig(
            min_tokens=2048, ttl_seconds=1800, cache_intervals=10
        ),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15,
            overlap_size=2,
            # 1M-token GLM context: compact at 64k instead of 14k to keep
            # more of the conversation intact for trajectory quality.
            token_threshold=65536,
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
        f"model={MODEL_NAME} api={API_BASE} (proxy -> NVIDIA NIM)",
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

    asyncio.run(run_all())
    print(f"DONE resolved={resolved}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
