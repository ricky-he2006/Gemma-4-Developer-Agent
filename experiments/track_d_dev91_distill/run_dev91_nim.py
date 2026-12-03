#!/usr/bin/env python3
"""Track D: Diff-guided Nemotron-3-Ultra-550B rollouts on unsolved dev91 tasks via NVIDIA NIM."""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"
sys.path.insert(0, str(ROOT / "gemma4-swe" / "scripts"))
import run_spark_onpolicy_distill as rsd

OUT_DIR = ROOT / "experiments" / "track_d_dev91_distill"
OUT_JSONL = OUT_DIR / "dev91_nim_clean.jsonl"
SNAP_DIR = PKG / "snapshots"
TRAIN_SPLIT = ROOT / "gemma4-swe" / "data" / "splits" / "train.jsonl"
VAL_SPLIT = ROOT / "gemma4-swe" / "data" / "splits" / "validation.jsonl"
SUBMISSION_DIR = ROOT / "submissions" / "nemotron_ultra_teacher_arm4_2"


def extract_hint_from_patch(patch: str) -> str:
    files = re.findall(r"^(?:--- a/|\+\+\+ b/)(\S+)", patch or "", re.M)
    files = sorted({f for f in files if f != "/dev/null"})
    hunks = re.findall(r"^@@ -\d+(?:,\d+)? \+(\d+(?:,\d+)?) @@(.*)$", patch or "", re.M)
    return (
        "\n\n<teacher_hint>\n"
        "Be concise and decisive (target 8–14 tool calls total). "
        "Do 1 `run_command` grep to locate the target line, 1 `read_file` with `start_line`/`end_line` around the target (do NOT paginate whole files), "
        "at most 1–2 quick `/tmp/repro.py` checks (do NOT loop on repro), apply `edit_file`, verify with `pytest` via `run_command`, and call `submit_patch`. "
        "Do NOT mention any hint or diff.\n"
        f"Target files: {', '.join(files)}\n"
        f"Approx hunk lines: {'; '.join(f'line {ln} {ctx.strip()}' for ln, ctx in hunks[:6])}\n"
        "</teacher_hint>"
    )


async def main_async() -> None:
    import dataclasses
    from adk_submission.resolvers.generation import install_litellm_reasoning_patch
    from adk_submission import ModelRegistry, discover_adapters
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps.app import EventsCompactionConfig
    from google.adk.models.lite_llm import LiteLlm
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.evaluate import Evaluator
    from swegemma.models.task import Task

    val_ids = {json.loads(l)["instance_id"] for l in VAL_SPLIT.read_text().splitlines() if l.strip()}
    already_v2 = {json.loads(l)["instance_id"] for l in (ROOT / "gemma4-swe/data/e4b_onpolicy_v2_merged.jsonl").read_text().splitlines() if l.strip()}

    run_dir = OUT_DIR / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    tasks_jsonl = OUT_DIR / "dev91_unsolved_tasks.jsonl"

    tasks: list[Task] = []
    task_map: dict[str, dict] = {}
    with tasks_jsonl.open("w", encoding="utf-8") as fh:
        for line in TRAIN_SPLIT.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            iid = d["instance_id"]
            assert iid not in val_ids
            if iid in already_v2:
                continue
            if not (SNAP_DIR / f"{iid}.tgz").is_file():
                continue
            row = dict(d)
            row["problem_statement"] = (d.get("problem_statement", "") + extract_hint_from_patch(d.get("patch", "")))
            fh.write(json.dumps(row) + "\n")
            task_fields = {f.name for f in dataclasses.fields(Task)}
            tasks.append(Task(**{k: row[k] for k in row if k in task_fields}))
            task_map[iid] = d

    print(f"Loaded {len(tasks)} unsolved dev91 tasks for NIM teacher rollout", flush=True)

    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key and (ROOT / ".env").is_file():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.startswith("NVIDIA_API_KEY="):
                api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not api_key:
        raise SystemExit("NVIDIA_API_KEY missing")

    install_litellm_reasoning_patch()
    models = ModelRegistry()
    models.register(
        "nvidia/nemotron-3-ultra-550b-a55b",
        LiteLlm(
            model="openai/nvidia/nemotron-3.5-super-vl-120b-a12b",
            api_base="https://integrate.api.nvidia.com/v1",
            api_key=api_key,
            num_retries=6,
            timeout=120,
        ),
    )
    adapters = discover_adapters(SUBMISSION_DIR)
    raw = yaml.safe_load((SUBMISSION_DIR / "eval_config.yaml").read_text())
    section = raw.get("evaluation", raw)
    limits, gen_constraints = build_submission_limits()

    config = EvalConfig(
        tasks_path=tasks_jsonl,
        snapshots_dir=SNAP_DIR,
        results_dir=run_dir,
        submission_dir=SUBMISSION_DIR,
        models=models,
        image="gemma4-sandbox:local",
        sandbox="docker",
        timeout_seconds=int(section.get("timeout_seconds", 120)),
        max_time_minutes=float(section.get("max_time_minutes", 8.0)),
        max_tool_calls=int(section.get("max_tool_calls", 50)),
        max_turns=int(section.get("max_turns", 55)),
        limits=limits,
        generation_constraints=gen_constraints,
        adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5,
        ),
        wheels_dir=PKG / "wheels",
        verbose=False,
        display_mode="quiet",
    )
    evaluator = Evaluator(config)

    done_ids: set[str] = set()
    summary_path = OUT_DIR / "summary.jsonl"
    if summary_path.is_file():
        for line in summary_path.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["instance_id"])
    pending = [t for t in tasks if t.instance_id not in done_ids]
    print(f"Pending: {len(pending)} (done: {len(done_ids)})", flush=True)

    sem = asyncio.Semaphore(2)
    lock = asyncio.Lock()
    stats = {"done": 0, "resolved": 0, "kept": 0}

    async def worker(idx: int, task: Task) -> None:
        async with sem:
            res = await evaluator.evaluate_task(task=task, task_index=idx, total_tasks=len(pending))
            ok = bool(res.resolved)
            trace_path = run_dir / "traces" / f"trace_{task.instance_id}.json"
            sft_rec = None
            gate_reason = "not_resolved"
            if ok:
                sft_rec, gate_reason = rsd.trace_to_sft_record(trace_path, task_map[task.instance_id], res.agent_patch or "")
                if sft_rec is not None:
                    sft_rec["source"] = "nemotron_dev91_diffguided"
            row = {
                "instance_id": task.instance_id,
                "resolved": ok,
                "gate": gate_reason,
                "exit_code": res.test_exit_code,
                "tool_calls": res.tool_calls,
                "duration_s": round(float(res.duration_seconds or 0), 1),
            }
            async with lock:
                stats["done"] += 1
                stats["resolved"] += int(ok)
                with summary_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(row) + "\n")
                if sft_rec is not None:
                    with OUT_JSONL.open("a", encoding="utf-8") as of:
                        of.write(json.dumps(sft_rec) + "\n")
                    stats["kept"] += 1
                print(
                    f"[{stats['done']}/{len(pending)}] {task.instance_id} resolved={ok} gate={gate_reason} tools={res.tool_calls} dur={row['duration_s']}s",
                    flush=True,
                )

    await asyncio.gather(*(worker(i, t) for i, t in enumerate(pending, 1)))
    print(f"DONE dev91_nim: resolved={stats['resolved']}/{len(pending)} kept={stats['kept']}", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
