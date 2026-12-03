#!/usr/bin/env python3
"""Unit test for the e4b_ttc_v3 ADK skills (locate + verify) in a live sandbox.

Provisions ONE gemma4-sandbox:local container exactly like
swegemma.harness.agent_runner.run_agent_sandbox does for rich_3905
(wheels, snapshot, git exclude, editable install, test deps, workspace
test config, baseline commit), compiles submissions/e4b_ttc_v3 through
the real adk_submission compiler with the real AdkSandboxCodeExecutor,
wraps the skill toolset with the harness sanitizer, and drives both
run_skill_script tools exactly the way the ADK runtime would.

v3-specific checks (vs v2):
  - the compiled agent is a SINGLE agent: no sub_agents (v2's Localizer
    sub-agent is gone)
  - locate with NO queries (args=["--limit","5","--root","/workspace"])
    still returns non-empty candidates with on-disk-verified paths and
    populated test_files — this is the fix for v2's empty returns on
    4/10 tasks (rich_3180, rich_3930, rich_2725, fastapi_14301)

Plus the standard checks:
  - submission declares only the E4B model, no adapters
  - locate (with queries): status success, one-line JSON, non-empty
    candidates whose files exist on disk, test_files populated, < 30s
  - verify: status success, one-line JSON with compile_ok/pytest keys,
    diff_files empty on the clean tree, < 90s
  - Turn-1 prefill against the live E4B server (compiled system prompt
    + live workspace tree), first chunk reported (target < 15s)

Usage:
    .venv/bin/python gemma4-swe/scripts/unit_test_v3_skills.py [--skip-prefill]
Exit code 0 = all checks passed.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"
SUBMISSION = ROOT / "submissions" / "e4b_ttc_v3"
TASK_ID = "rich_3905"
MODEL_NAME = "gemma-4-e4b-it-qat-w4a16-ct"
MODEL_PORT = int(os.environ.get("E4B_PORT", "8010"))
IMAGE = "gemma4-sandbox:local"
RESULTS_DIR = ROOT / "results" / "e4b_ttc_v3_skill_unit_test"

# Same env guards as local_verify/run_agent.py (set before litellm import).
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LITELLM_TELEMETRY", "False")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

FAILURES: list[str] = []
TIMINGS: dict[str, float] = {}


def check(label: str, ok: bool, detail: str = "") -> bool:
    mark = "PASS" if ok else "FAIL"
    suffix = f"  [{detail}]" if detail else ""
    print(f"  [{mark}] {label}{suffix}", flush=True)
    if not ok:
        FAILURES.append(f"{label}: {detail}")
    return ok


class _AgentStub:
    def __init__(self, code_executor):
        self.code_executor = code_executor


class _InvocationStub:
    def __init__(self, agent):
        self.agent = agent


class _ToolContextStub:
    """Minimal ToolContext: run_skill_script only needs invocation_id and
    the fallback code-executor path _invocation_context.agent.code_executor."""

    def __init__(self, code_executor):
        self.invocation_id = "v3-skill-unit-test"
        self._invocation_context = _InvocationStub(_AgentStub(code_executor))


def find_skill_script_tools(agent):
    """Find every run_skill_script tool reachable under the compiled agent.

    Returns list of (skill_names, tool) where skill_names is the set of
    skill names owned by the toolset that exposes the tool (or set() if
    the tool sits directly on an agent).
    """
    found: list[tuple[set, object]] = []

    def walk(obj):
        tools = getattr(obj, "tools", None)
        if not isinstance(tools, (list, tuple)):
            return
        for item in tools:
            inner = getattr(item, "agent", None)
            if inner is not None:
                walk(inner)
                continue
            inner_tools = getattr(item, "_tools", None)
            if isinstance(inner_tools, (list, tuple)):
                names = set(getattr(item, "_skills", {}) or {})
                for sub in inner_tools:
                    if getattr(sub, "name", None) == "run_skill_script":
                        found.append((names, sub))
                continue
            if getattr(item, "name", None) == "run_skill_script":
                found.append((set(), item))

    walk(agent)
    return found


def parse_json_line(text: str) -> dict | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


async def run_locate_case(locate_tool, tool_ctx, args, label, sandbox_exec):
    """Drive one locate run_skill_script call and run the standard checks.
    Returns (parsed_json, candidates) or (None, []) on hard failure."""
    t0 = time.perf_counter()
    res = await locate_tool.run_async(
        args={
            "skill_name": "locate",
            "file_path": "scripts/locate.py",
            "args": args,
        },
        tool_context=tool_ctx,
    )
    dt = time.perf_counter() - t0
    TIMINGS[label + "_s"] = dt
    status = res.get("status") if isinstance(res, dict) else None
    check(f"{label}: status == success", status == "success",
          f"status={status} stderr={(res or {}).get('stderr', '')[:300]!r}")
    data = parse_json_line((res or {}).get("stdout", ""))
    check(f"{label}: stdout is one-line JSON", isinstance(data, dict),
          (res or {}).get("stdout", "")[:200])
    candidates = (data or {}).get("candidates", [])
    check(f"{label}: candidates non-empty", len(candidates) > 0,
          f"{len(candidates)} candidates")
    if candidates:
        paths = [c.get("file", "") for c in candidates[:5]]
        probe = " && ".join(f"test -f /workspace/{p}" for p in paths if p)
        r = await sandbox_exec(
            DOCKER, SID, f"{probe} && echo ALL_EXIST" if probe else "echo NO",
            timeout=60)
        out = getattr(r, "stdout", str(r))
        check(f"{label}: candidate files exist on disk",
              "ALL_EXIST" in str(out), str(out)[:200])
    check(f"{label}: test_files populated",
          len((data or {}).get("test_files", [])) > 0,
          str((data or {}).get("test_files", [])))
    check(f"{label}: finished < 30s", dt < 30, f"{dt:.1f}s")
    print(f"  {label} sample: {json.dumps(candidates[:2])[:400]}", flush=True)
    return data, candidates


DOCKER = None
SID = None


async def run_all(skip_prefill: bool) -> int:
    global DOCKER, SID
    import litellm
    import yaml
    litellm.drop_params = True

    from adk_submission import (
        VllmConfig,
        VllmServer,
        compile_submission,
        discover_adapters,
    )
    from adk_submission.discovery import discover_declared_models
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.context import SwegemmaContext
    from swegemma.harness.agent_runner import (
        _wrap_skill_toolset_tools,
        build_workspace_tree_command,
        resolve_swegemma_adapter,
    )
    from swegemma.harness.container_setup import (
        extract_snapshot,
        install_editable_package,
        install_test_dependencies,
        setup_baseline_commit,
        setup_container_wheels,
        setup_git_exclude,
        setup_workspace_test_config,
    )
    from swegemma.models.task import load_tasks
    from swegemma.sandbox import (
        AdkSandboxCodeExecutor,
        sandbox_exec,
        sandbox_start,
        sandbox_stop,
    )
    from swegemma.sandbox.docker import ContainerConfig, ContainerManager

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("== 1. submission sanity ==", flush=True)
    declared = discover_declared_models(SUBMISSION)
    check(f"declared models == {{{MODEL_NAME}}}", declared == {MODEL_NAME},
          str(sorted(str(d) for d in declared)))
    adapters = discover_adapters(SUBMISSION)
    adapter_count = len(getattr(adapters, "adapters", {}) or {})
    check("no adapters declared (plain base model)", adapter_count == 0,
          f"{adapters!r} ({adapter_count} adapters)")

    server = VllmServer(
        VllmConfig(model=MODEL_NAME, host="127.0.0.1", port=MODEL_PORT),
        adapter_manifest=adapters,
    )
    models = server.create_model_registry(
        aliases=[MODEL_NAME], model_prefix="openai/", api_key="EMPTY",
    )
    check("model registry built", bool(models), str(type(models)))

    raw = yaml.safe_load((SUBMISSION / "eval_config.yaml").read_text(encoding="utf-8"))
    section = raw.get("evaluation", raw)
    limits, gen_constraints = build_submission_limits()
    config = EvalConfig(
        tasks_path=PKG / "tasks.jsonl",
        snapshots_dir=PKG / "snapshots",
        results_dir=RESULTS_DIR,
        submission_dir=SUBMISSION,
        models=models,
        image=IMAGE,
        sandbox="docker",
        timeout_seconds=int(section.get("timeout_seconds", 120)),
        max_time_minutes=float(section.get("max_time_minutes", 4.5)),
        max_tool_calls=int(section.get("max_tool_calls", 60)),
        max_turns=int(section.get("max_turns", 100)),
        limits=limits,
        generation_constraints=gen_constraints,
        adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(
            min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15, overlap_size=2,
            token_threshold=14336, event_retention_size=5),
        graph_dir=str(PKG / "graphs"),
        embeddings_dir=str(PKG / "embeddings"),
        wheels_dir=PKG / "wheels",
        verbose=False,
        display_mode="quiet",
    )

    tasks = load_tasks(PKG / "tasks.jsonl")
    task = next((t for t in tasks if t.instance_id == TASK_ID), None)
    check(f"task {TASK_ID} found", task is not None)
    if task is None:
        return 1

    print("== 2. provision sandbox container ==", flush=True)
    cmd_timeout = getattr(config.harness, "command_timeout_seconds", None) or 300
    docker = ContainerManager(
        ContainerConfig(image=IMAGE, timeout_seconds=cmd_timeout))
    t0 = time.perf_counter()
    sid = await sandbox_start(docker)
    DOCKER, SID = docker, sid
    print(f"  container started: {sid[:12]}...", flush=True)
    setup_failed = False
    try:
        await asyncio.to_thread(setup_container_wheels, docker, sid, config)
        print("  wheels done", flush=True)
        await asyncio.to_thread(
            extract_snapshot, docker, sid, PKG / "snapshots" / f"{TASK_ID}.tgz")
        print("  snapshot extracted", flush=True)
        await asyncio.to_thread(setup_git_exclude, docker, sid)
        await asyncio.to_thread(install_editable_package, docker, sid)
        print("  editable install done", flush=True)
        await asyncio.to_thread(
            install_test_dependencies, docker, sid, task.repo, config=config)
        print("  test deps installed", flush=True)
        await asyncio.to_thread(
            setup_workspace_test_config, docker, sid, repo=task.repo)
        await asyncio.to_thread(setup_baseline_commit, docker, sid, "baseline")
        print("  baseline commit done", flush=True)
    except Exception as exc:
        setup_failed = True
        print(f"  [FAIL] provisioning error: {type(exc).__name__}: {exc}",
              flush=True)
    TIMINGS["provision_s"] = time.perf_counter() - t0
    check("provisioning completed", not setup_failed,
          f"{TIMINGS['provision_s']:.1f}s")
    if setup_failed:
        await sandbox_stop(docker, sid)
        return 1

    try:
        print("== 3. compile submission + wrap skill tools ==", flush=True)
        context = SwegemmaContext(
            docker_manager=docker,
            container_id=sid,
            problem_statement=task.problem_statement,
            hints_text=getattr(task, "hints_text", "") or "",
            task=task,
            repo=task.repo,
            graph_dir=config.graph_dir,
            embeddings_dir=config.embeddings_dir,
            budget=config.budget,
            harness=config.harness,
        )
        tools = context.create_tools()
        script_timeout = (
            getattr(config.harness, "command_timeout_seconds", None) or 300)
        code_executor = AdkSandboxCodeExecutor(
            sandbox=context.sandbox,
            timeout_seconds=script_timeout,
            start_time=context.task_start_time,
            max_time_minutes=config.budget.time_minutes,
            budget_check_fn=context.check_budget,
        )
        agent = compile_submission(
            submission_dir=SUBMISSION,
            tool_registry=tools,
            model_registry=models,
            code_executor=code_executor,
            script_timeout=script_timeout,
            limits=limits,
            generation_constraints=gen_constraints,
            adapter_manifest=config.adapter_manifest,
            adapter_resolver_fn=lambda base, info: resolve_swegemma_adapter(
                base, info, models),
        )
        _wrap_skill_toolset_tools(agent)
        check("agent compiled", agent is not None,
              f"{type(agent).__name__}")
        instruction = getattr(agent, "instruction", "") or ""
        check("agent instruction non-empty", bool(instruction.strip()),
              f"{len(instruction)} chars")

        sub_agents = getattr(agent, "sub_agents", None) or []
        check("v3 is a single agent (no sub_agents)", len(sub_agents) == 0,
              str([getattr(s, "name", str(s)) for s in sub_agents])[:200])

        skill_tools = find_skill_script_tools(agent)
        locate_entry = next(
            ((names, t) for names, t in skill_tools if "locate" in names), None)
        verify_entry = next(
            ((names, t) for names, t in skill_tools if "verify" in names), None)
        check("locate run_skill_script found", locate_entry is not None,
              str(sorted(n for n, _ in skill_tools if n)))
        check("verify run_skill_script found", verify_entry is not None,
              str(sorted(n for n, _ in skill_tools if n)))
        if locate_entry is None or verify_entry is None:
            return 1

        tool_ctx = _ToolContextStub(code_executor)
        _, locate_tool = locate_entry

        print("== 4. run_skill_script: locate (with queries) ==", flush=True)
        await run_locate_case(
            locate_tool, tool_ctx,
            ["Panel", "fit", "--limit", "5", "--root", "/workspace"],
            "locate_queries", sandbox_exec)

        print("== 4b. run_skill_script: locate (NO queries — v2 failure "
              "mode) ==", flush=True)
        await run_locate_case(
            locate_tool, tool_ctx,
            ["--limit", "5", "--root", "/workspace"],
            "locate_noquery", sandbox_exec)

        print("== 5. run_skill_script: verify ==", flush=True)
        _, verify_tool = verify_entry
        find_r = await sandbox_exec(
            docker, sid,
            "find /workspace/tests -name 'test_*.py' 2>/dev/null | head -1 || "
            "find /workspace -maxdepth 3 -name 'test_*.py' 2>/dev/null | head -1",
            timeout=60)
        find_out = str(getattr(find_r, "stdout", find_r)).strip()
        test_file = find_out.splitlines()[0].strip() if find_out else ""
        check("test file found in sandbox", bool(test_file),
              repr(test_file[:120]))
        if not test_file:
            return 1
        t0 = time.perf_counter()
        res = await verify_tool.run_async(
            args={
                "skill_name": "verify",
                "file_path": "scripts/verify.py",
                "args": [test_file, "--root", "/workspace"],
            },
            tool_context=tool_ctx,
        )
        dt = time.perf_counter() - t0
        TIMINGS["verify_s"] = dt
        status = res.get("status") if isinstance(res, dict) else None
        check("verify status == success", status == "success",
              f"status={status} stderr={(res or {}).get('stderr', '')[:300]!r}")
        data = parse_json_line((res or {}).get("stdout", ""))
        check("verify stdout is one-line JSON", isinstance(data, dict),
              (res or {}).get("stdout", "")[:200])
        if isinstance(data, dict):
            check("verify has compile_ok", "compile_ok" in data,
                  json.dumps(data)[:200])
            check("verify has pytest block",
                  isinstance(data.get("pytest"), dict)
                  and "passed" in data.get("pytest", {}),
                  json.dumps(data.get("pytest"))[:200])
            check("verify diff_files empty on clean tree",
                  data.get("diff_files") == [], str(data.get("diff_files")))
        check("verify finished < 90s", dt < 90, f"{dt:.1f}s")
        print(f"  verify sample: {json.dumps((data or {}).get('pytest', {}))[:300]}",
              flush=True)

        if not skip_prefill:
            print("== 6. Turn-1 prefill vs live E4B server ==", flush=True)
            tree = await sandbox_exec(
                docker, sid, build_workspace_tree_command(), timeout=120)
            tree_text = str(getattr(tree, "stdout", tree))
            check("workspace tree captured", bool(tree_text.strip()),
                  f"{len(tree_text)} chars")
            t0 = time.perf_counter()
            first_chunk_s = None
            first_token_s = None
            try:
                import requests
                url = f"http://127.0.0.1:{MODEL_PORT}/v1/chat/completions"
                body = {
                    "model": MODEL_NAME,
                    "stream": True,
                    "temperature": 0.1,
                    "top_p": 0.95,
                    "max_tokens": 16,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [
                        {"role": "system",
                         "content": instruction},
                        {"role": "user",
                         "content":
                         f"Workspace tree:\n{tree_text}\n\n"
                         "Reply with the single word: ready"},
                    ],
                }
                with requests.post(
                        url, json=body, stream=True, timeout=300,
                        headers={"Authorization": "Bearer EMPTY"}) as r:
                    r.raise_for_status()
                    for line in r.iter_lines(decode_unicode=True):
                        if not line or not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        if first_chunk_s is None:
                            first_chunk_s = time.perf_counter() - t0
                        try:
                            chunk = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices") or []
                        delta = (choices[0].get("delta") or {}) if choices else {}
                        if delta.get("content") and first_token_s is None:
                            first_token_s = time.perf_counter() - t0
            except Exception as exc:
                check("prefill request", False,
                      f"{type(exc).__name__}: {exc}")
                first_chunk_s = None
            if first_chunk_s is not None:
                TIMINGS["prefill_first_chunk_s"] = first_chunk_s
                TIMINGS["prefill_first_token_s"] = (
                    first_token_s if first_token_s is not None else
                    first_chunk_s)
                check("Turn-1 prefill < 15s (first chunk)",
                      first_chunk_s < 15,
                      f"first_chunk={first_chunk_s:.1f}s "
                      f"first_token={first_token_s:.1f}s")

        print("== 7. stop sandbox ==", flush=True)
        await sandbox_stop(docker, sid)
        print("  sandbox stopped", flush=True)
    finally:
        try:
            await sandbox_stop(docker, sid)
        except Exception:
            pass

    print("== summary ==", flush=True)
    for key in ("provision_s", "locate_queries_s", "locate_noquery_s",
                "verify_s", "prefill_first_chunk_s", "prefill_first_token_s"):
        if key in TIMINGS:
            print(f"  {key} = {TIMINGS[key]:.1f}s", flush=True)
    if FAILURES:
        print(f"\nRESULT: FAIL ({len(FAILURES)} failed checks)", flush=True)
        for f in FAILURES:
            print(f"  - {f}", flush=True)
        return 1
    print("\nRESULT: PASS", flush=True)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-prefill", action="store_true",
                    help="skip the live E4B prefill measurement")
    args = ap.parse_args()
    sys.exit(asyncio.run(run_all(skip_prefill=args.skip_prefill)))


if __name__ == "__main__":
    main()
