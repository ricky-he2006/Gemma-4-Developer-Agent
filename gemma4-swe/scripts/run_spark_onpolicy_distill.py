#!/usr/bin/env python3
"""On-policy teacher distillation on external SWE-smith tasks via vllm-spark (port 8000).

Uses the exact e4b_ttc_arm4_2 Stage 1 baseline_solver prompt and 4-tool schema
(run_command, read_file, edit_file, submit_patch) inside Container-A, and grades
every submitted patch in Container-B via swegemma.evaluate.Evaluator.

Only traces passing ALL strict gates are written to gemma4-swe/data/e4b_onpolicy_sft_v2.jsonl:
  - evaluator_resolved == True
  - 0 no-op edit_file calls (old_string != new_string)
  - 0 INVALID_ARGUMENTS errors
  - >= 1 run_command call + non-empty submit_patch
  - 0 overlap with train.jsonl (dev91) or validation.jsonl (val38)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"
TASK_INDEX = ROOT / "gemma4-swe" / "data" / "improvement_program_v1" / "external_swesmith_task_linkage_v1" / "task_index.json"
TRAIN_SPLIT = ROOT / "gemma4-swe" / "data" / "splits" / "train.jsonl"
VAL_SPLIT = ROOT / "gemma4-swe" / "data" / "splits" / "validation.jsonl"
SUBMISSION_DIR = ROOT / "submissions" / "nemotron_ultra_teacher_arm4_2"
DISTILL_DIR = ROOT / "results" / "swesmith_distill"
REPO_CACHE = ROOT / ".cache" / "swesmith_repos"
SNAP_DIR = DISTILL_DIR / "snapshots"
OUT_JSONL = ROOT / "gemma4-swe" / "data" / "e4b_onpolicy_diffguided_v1.jsonl"

COMPETITION_KEYWORDS = ("fastapi", "tiangolo", "textualize", "encode__httpx", "psf__requests", "requests__requests")

SUPPORTED_REPO_MAP = {
    "pytest-dev__iniconfig": "pytest-dev/iniconfig",
    "pygments__pygments": "pygments/pygments",
    "pallets__click": "pallets/click",
    "jawah__charset_normalizer": "jawah/charset_normalizer",
}


def map_supported_repo(raw_repo: str) -> str | None:
    for key, clean_repo in SUPPORTED_REPO_MAP.items():
        if key in raw_repo:
            return clean_repo
    return None


def load_blocked_ids() -> set[str]:
    blocked: set[str] = set()
    for p in (TRAIN_SPLIT, VAL_SPLIT):
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    blocked.add(json.loads(line)["instance_id"])
    return blocked


def load_external_candidates(limit: int, sanity: bool = False) -> list[dict]:
    blocked = load_blocked_ids()
    candidates: list[dict] = []
    seen: set[str] = set()

    # Prefer pure-Python / lightweight repos first for sanity and fast Container-B grading
    preferred_order = [
        "pytest-dev__iniconfig", "pygments__pygments", "pallets__markupsafe",
        "pallets__click", "jawah__charset_normalizer", "encode__starlette",
        "pydantic__pydantic",
    ]

    def accept(d: dict) -> bool:
        iid = d["instance_id"]
        raw_repo = d.get("repo", "")
        if iid in blocked or iid in seen:
            return False
        blob = f"{iid} {raw_repo}".lower()
        if any(k in blob for k in COMPETITION_KEYWORDS):
            return False
        clean_repo = map_supported_repo(raw_repo)
        if not clean_repo:
            return False
        f2p = d.get("FAIL_TO_PASS") or []
        if not f2p or len(f2p) > 200:
            return False
        seen.add(iid)
        d = dict(d)
        d["git_repo"] = raw_repo
        d["repo"] = clean_repo
        return d

    if TASK_INDEX.is_file():
        idx = json.loads(TASK_INDEX.read_text(encoding="utf-8"))
        # Sort so preferred repos come first
        items = list(idx.values())
        def rank(v: dict) -> tuple[int, str]:
            r = v["definition"].get("repo", "")
            for i, pref in enumerate(preferred_order):
                if pref in r:
                    return (i, v["definition"]["instance_id"])
            return (len(preferred_order), v["definition"]["instance_id"])
        for v in sorted(items, key=rank):
            d = accept(v["definition"])
            if d:
                candidates.append(d)

    # Top up from SWE-bench/SWE-smith-py if needed
    if len(candidates) < limit:
        from datasets import load_dataset
        ds = load_dataset("SWE-bench/SWE-smith-py", split="train", streaming=True)
        for row in ds:
            d = accept(row)
            if d:
                candidates.append(d)
                if len(candidates) >= limit * 2:
                    break

    # Round-robin interleave across repos (with deterministic shuffle per repo)
    import random
    from collections import defaultdict
    rng = random.Random(42)
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for c in candidates:
        by_repo[c["repo"]].append(c)
    for bucket in by_repo.values():
        rng.shuffle(bucket)
    interleaved: list[dict] = []
    repo_keys = sorted(by_repo.keys())
    while len(interleaved) < limit and any(by_repo[k] for k in repo_keys):
        for k in repo_keys:
            if by_repo[k]:
                interleaved.append(by_repo[k].pop(0))
                if len(interleaved) >= limit:
                    break
    return interleaved[:limit]


def build_snapshot(repo: str, instance_id: str) -> Path | None:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    dest = SNAP_DIR / f"{instance_id}.tgz"
    if dest.is_file() and dest.stat().st_size > 1000:
        return dest

    REPO_CACHE.mkdir(parents=True, exist_ok=True)
    slug = repo.split("/")[-1]
    repo_dir = REPO_CACHE / slug
    url = f"https://github.com/{repo}.git"

    if not repo_dir.is_dir():
        p = subprocess.run(
            ["git", "clone", "--bare", "--filter=blob:none", url, str(repo_dir)],
            capture_output=True, text=True, timeout=180,
        )
        if p.returncode != 0:
            print(f"[snap] clone failed for {repo}: {p.stderr[-300:]}", flush=True)
            return None

    # Fetch the specific instance_id branch
    p = subprocess.run(
        ["git", "fetch", "--depth=1", "origin", f"refs/heads/{instance_id}:refs/heads/{instance_id}"],
        cwd=repo_dir, capture_output=True, text=True, timeout=120,
    )
    if p.returncode != 0:
        print(f"[snap] fetch failed for {instance_id}: {p.stderr[-300:]}", flush=True)
        return None

    with tempfile.TemporaryDirectory(prefix="swesmith_snap_") as td:
        td_path = Path(td)
        tree_tar = td_path / "tree.tar"
        with open(tree_tar, "wb") as f:
            subprocess.run(
                ["git", "archive", "--format=tar", f"refs/heads/{instance_id}"],
                cwd=repo_dir, stdout=f, check=True,
            )
        work = td_path / "repo"
        work.mkdir()
        subprocess.run(["tar", "-xf", str(tree_tar), "-C", str(work)], check=True)
        subprocess.run(["git", "init", "-q"], cwd=work, check=True)
        subprocess.run(["git", "config", "user.email", "agent@eval"], cwd=work, check=True)
        subprocess.run(["git", "config", "user.name", "Agent"], cwd=work, check=True)
        subprocess.run(["git", "add", "-A"], cwd=work, check=True)
        subprocess.run(["git", "commit", "-q", "-m", f"snapshot {instance_id}"], cwd=work, check=True)
        tmp = dest.with_suffix(".tgz.partial")
        with tarfile.open(tmp, "w:gz") as tf:
            tf.add(work, arcname=".")
        tmp.replace(dest)
    return dest


_FETCHED_MAIN: set[str] = set()


def get_test_patch(repo: str, instance_id: str, test_files: list[str]) -> str:
    slug = repo.split("/")[-1]
    repo_dir = REPO_CACHE / slug
    if not repo_dir.is_dir():
        return ""
    if slug not in _FETCHED_MAIN:
        subprocess.run(
            ["git", "fetch", "--depth=1", "origin", "refs/heads/main:refs/heads/main"],
            cwd=repo_dir, capture_output=True, text=True, timeout=120,
        )
        _FETCHED_MAIN.add(slug)
    p = subprocess.run(
        ["git", "diff", f"refs/heads/{instance_id}", "refs/heads/main", "--", *test_files],
        cwd=repo_dir, capture_output=True, text=True, timeout=60,
    )
    return p.stdout if p.returncode == 0 else ""


def reverse_patch(snap_tgz: Path, bug_patch: str) -> str:
    if not bug_patch or not snap_tgz.is_file():
        return ""
    with tempfile.TemporaryDirectory(prefix="rev_") as td:
        td_path = Path(td)
        subprocess.run(["tar", "-xzf", str(snap_tgz), "-C", str(td_path)], check=True)
        p = subprocess.run(["git", "apply", "-R", "-"], input=bug_patch, text=True, cwd=td_path, capture_output=True)
        if p.returncode != 0:
            return ""
        return subprocess.check_output(["git", "diff"], cwd=td_path, text=True)


def extract_teacher_hint(snap_tgz: Path, bug_patch: str) -> str:
    """Build a diff-guided <teacher_hint> block from the reversed gold diff."""
    gold_diff = reverse_patch(snap_tgz, bug_patch)
    if not gold_diff.strip():
        return ""
    return (
        "\n\n<teacher_hint>\n"
        "Reference diff:\n"
        f"```diff\n{gold_diff[:6000]}\n```\n"
        "Be concise and decisive (target 8-14 tool calls total). Do 1 `run_command` "
        "grep to locate the target line, 1 `read_file` with `start_line`/`end_line` "
        "around the target (do NOT paginate whole files), at most 1-2 quick `/tmp/repro.py` "
        "checks (do NOT loop on repro), apply `edit_file`, verify with `pytest` via "
        "`run_command`, and call `submit_patch`. Do NOT mention any hint or diff.\n"
        "</teacher_hint>"
    )


def trace_to_sft_record(trace_path: Path, task_dict: dict, patch_text: str) -> tuple[dict | None, str]:
    """Convert a swegemma SessionTrace into an OpenAI messages SFT record if all gates pass."""
    if not trace_path.is_file():
        return None, "missing_trace"
    tr = json.loads(trace_path.read_text(encoding="utf-8"))
    steps = tr.get("steps") or []

    # Check tool calls & gates
    run_cmds = 0
    read_files = 0
    submit_count = 0
    noop_edits = 0
    invalid_args = 0
    budget_exceeded = 0
    mentions_hint = False

    system_prompt = (SUBMISSION_DIR / "prompts" / "baseline_solver.md").read_text(encoding="utf-8").strip()
    messages = [{"role": "system", "content": system_prompt}]

    call_idx = 0
    for s in steps:
        src = s.get("source")
        if src == "user":
            msg_text = s.get("message") or ""
            msg_text = re.sub(r"\n*<teacher_hint>.*?</teacher_hint>", "", msg_text, flags=re.S).strip()
            if msg_text:
                messages.append({"role": "user", "content": msg_text})
            continue

        tcs = s.get("tool_calls") or []
        obs = s.get("observation")
        msg_text = s.get("message") or ""
        if msg_text and re.search(r"\b(hint|reference diff|gold)\b", msg_text, re.I):
            mentions_hint = True

        if tcs:
            oai_tcs = []
            for tc in tcs:
                call_idx += 1
                fn_name = tc.get("function_name") or tc.get("name") or ""
                args = tc.get("arguments")
                if isinstance(args, str):
                    try:
                        args_dict = json.loads(args)
                    except Exception:
                        args_dict = {}
                else:
                    args_dict = args or {}

                if fn_name == "run_command":
                    run_cmds += 1
                elif fn_name == "read_file":
                    read_files += 1
                elif fn_name == "submit_patch":
                    submit_count += 1
                elif fn_name == "edit_file":
                    if args_dict.get("old_string") == args_dict.get("new_string"):
                        noop_edits += 1

                oai_tcs.append({
                    "id": f"call_{call_idx}",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": args_dict},
                })
            messages.append({
                "role": "assistant",
                "content": msg_text,
                "tool_calls": oai_tcs,
            })
            if obs is not None:
                obs_content = obs.get("content") if isinstance(obs, dict) else str(obs)
                if "INVALID_ARGUMENTS" in str(obs_content):
                    invalid_args += 1
                if "BudgetExceeded" in str(obs_content):
                    budget_exceeded += 1
                messages.append({
                    "role": "tool",
                    "name": oai_tcs[-1]["function"]["name"],
                    "tool_call_id": oai_tcs[-1]["id"],
                    "content": str(obs_content),
                })
        elif msg_text:
            messages.append({"role": "assistant", "content": msg_text})

    if noop_edits > 0:
        return None, f"noop_edits={noop_edits}"
    if invalid_args > 0:
        return None, f"invalid_args={invalid_args}"
    if budget_exceeded > 0:
        return None, f"budget_exceeded={budget_exceeded}"
    if mentions_hint:
        return None, "mentions_hint"
    if run_cmds < 2:
        return None, f"lt2_run_command({run_cmds})"
    if read_files < 1:
        return None, "no_read_file"
    if submit_count < 1 or not patch_text.strip():
        return None, "empty_submit_patch"

    return {
        "instance_id": task_dict["instance_id"],
        "repo": task_dict["repo"],
        "source": "nemotron_ultra_diffguided_arm4_2",
        "messages": messages,
    }, "ok"


async def run_batch(args: argparse.Namespace) -> None:
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("LITELLM_TELEMETRY", "False")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")

    import litellm
    import yaml
    from adk_submission import ModelRegistry, discover_adapters
    from adk_submission.resolvers.generation import install_litellm_reasoning_patch
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.evaluate import Evaluator
    from swegemma.models.task import Task

    class SwesmithTask(Task):
        def __init__(self, test_files_override: tuple[str, ...] = (), **kwargs):
            object.__setattr__(self, "_test_files_override", tuple(test_files_override))
            super().__init__(**kwargs)

        @property
        def test_files(self) -> list[str]:
            if getattr(self, "_test_files_override", ()):
                return list(self._test_files_override)
            return super().test_files

    litellm.drop_params = True

    candidates = load_external_candidates(args.limit, sanity=args.sanity)
    print(f"Selected {len(candidates)} external SWE-smith candidates (0 dev91/val38 overlap)", flush=True)

    run_dir = DISTILL_DIR / ("sanity_diff10" if args.sanity else "full_diff")
    run_dir.mkdir(parents=True, exist_ok=True)
    sandbox_link = run_dir / "sandbox"
    if not sandbox_link.exists():
        sandbox_link.symlink_to(PKG / "sandbox")
    tasks_jsonl = run_dir / "tasks.jsonl"

    tasks: list[Task] = []
    task_map: dict[str, dict] = {}
    with tasks_jsonl.open("w", encoding="utf-8") as fh:
        for d in candidates:
            snap = build_snapshot(d["git_repo"], d["instance_id"])
            if snap is None:
                continue
            f2p = d.get("FAIL_TO_PASS") or []
            test_files = sorted({p.split("::")[0] for p in f2p if p.split("::")[0].endswith(".py")})
            if not test_files:
                test_files = sorted({p.split("::")[0] for p in f2p})
            test_patch = get_test_patch(d["git_repo"], d["instance_id"], test_files)
            hint_block = extract_teacher_hint(snap, d.get("patch", ""))
            row = {
                "instance_id": d["instance_id"],
                "repo": d["repo"],
                "base_commit": "HEAD",
                "patch": d.get("patch", ""),
                "test_patch": test_patch,
                "problem_statement": (d.get("problem_statement", "") + hint_block),
                "FAIL_TO_PASS": f2p,
                "PASS_TO_PASS": d.get("PASS_TO_PASS", []),
            }
            fh.write(json.dumps({**row, "test_files": test_files}) + "\n")
            tasks.append(SwesmithTask(test_files_override=tuple(test_files), **row))
            task_map[d["instance_id"]] = d

    print(f"Built/cached {len(tasks)} snapshots; starting evaluation (concurrency={args.concurrency})", flush=True)

    adapters = discover_adapters(SUBMISSION_DIR)
    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key and (ROOT / ".env").is_file():
        for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
            if line.startswith("NVIDIA_API_KEY="):
                api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not api_key:
        raise SystemExit("NVIDIA_API_KEY not found in environment or .env")
    install_litellm_reasoning_patch()
    models = ModelRegistry()
    models.register(
        "nvidia/nemotron-3-ultra-550b-a55b",
        LiteLlm(
            model="openai/nvidia/nemotron-3-ultra-550b-a55b",
            api_base="https://integrate.api.nvidia.com/v1",
            api_key=api_key,
            num_retries=6,
            timeout=120,
        ),
    )
    raw = yaml.safe_load((SUBMISSION_DIR / "eval_config.yaml").read_text(encoding="utf-8"))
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
        max_time_minutes=float(section.get("max_time_minutes", 5.0)),
        max_tool_calls=int(section.get("max_tool_calls", 40)),
        max_turns=int(section.get("max_turns", 80)),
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

    # Resume support
    done_ids: set[str] = set()
    summary_path = run_dir / "summary.jsonl"
    if summary_path.is_file():
        for line in summary_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["instance_id"])
    pending = [t for t in tasks if t.instance_id not in done_ids]
    print(f"Pending tasks: {len(pending)} (already done: {len(done_ids)})", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = {"done": 0, "resolved": 0, "kept": 0}

    async def worker(idx: int, task: Task) -> None:
        async with sem:
            res = await evaluator.evaluate_task(task=task, task_index=idx, total_tasks=len(pending))
            ok = bool(res.resolved)
            trace_path = run_dir / "traces" / f"trace_{task.instance_id.replace('/', '__')}.json"
            sft_rec = None
            gate_reason = "not_resolved"
            if ok:
                sft_rec, gate_reason = trace_to_sft_record(trace_path, task_map[task.instance_id], res.agent_patch or "")
            row = {
                "instance_id": task.instance_id,
                "resolved": ok,
                "gate": gate_reason,
                "exit_code": res.test_exit_code,
                "patch_chars": len(res.agent_patch or ""),
                "tool_calls": res.tool_calls,
                "duration_s": round(float(res.duration_seconds or 0), 1),
                "error": res.error,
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
                    f"[{stats['done']}/{len(pending)}] {task.instance_id} "
                    f"resolved={ok} gate={gate_reason} tools={res.tool_calls} "
                    f"patch={len(res.agent_patch or '')}B dur={row['duration_s']}s",
                    flush=True,
                )

    await asyncio.gather(*(worker(i, t) for i, t in enumerate(pending, 1)))
    print(f"DONE: {stats}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true", help="Run 10-task shuffled sanity check")
    ap.add_argument("--limit", type=int, default=450, help="Max tasks to select")
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent sandboxes")
    args = ap.parse_args()
    if args.sanity:
        args.limit = 10
    asyncio.run(run_batch(args))


if __name__ == "__main__":
    main()
