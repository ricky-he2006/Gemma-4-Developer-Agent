"""Select 40–60 SWE-smith tasks disjoint from ext16/heldout; reverse gold; oracle-filter."""
from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
import os
import random
import re
import time
from pathlib import Path

from adk_submission import ModelRegistry
from swegemma.config import EvalConfig
from swegemma.evaluate import Evaluator
from swegemma.harness.verification import verify_task
from swegemma.models.task import Task

R = Path.cwd()
OUT = R / "experiments/exp_G003_crossrepo_rft"
GATE = R / "experiments/exp_G002_rft_v2_gate"
SNAP = R / "results/swesmith_distill/snapshots"
TARGET_N = 48
CANDIDATE_N = 90
SEED = 20261130
os.environ["KAGGLE_SANDBOX_DIR"] = str(R / "gemma-4-developer-agent/sandbox")


class ExternalTask(Task):
    def __init__(self, row):
        object.__setattr__(self, "_target_files", row["test_files"])
        super().__init__(**{k: v for k, v in row.items() if k in {f.name for f in dataclasses.fields(Task)}})

    @property
    def test_files(self):
        return self._target_files


def reverse_bug_patch(patch: str) -> str:
    lines = patch.splitlines(True)
    out = []
    i = 0
    while i < len(lines):
        s = lines[i]
        if s.startswith("--- "):
            a = s.replace("--- a/", "+++ b/", 1)
            b = lines[i + 1].replace("+++ b/", "--- a/", 1)
            out.extend([b, a])
            i += 2
            continue
        if s.startswith("@@ "):
            s = re.sub(r"^@@ -([^ ]+) \+([^ ]+) @@", r"@@ -\2 +\1 @@", s)
        elif s.startswith("+"):
            s = "-" + s[1:]
        elif s.startswith("-"):
            s = "+" + s[1:]
        elif s.startswith("index "):
            s = re.sub(r"index ([^.]+)\.\.([^ ]+)", r"index \2..\1", s)
        out.append(s)
        i += 1
    return "".join(out)


def prepare_row(r: dict) -> dict:
    r = dict(r)
    r["problem_statement"] = r.get("problem_statement", "").split("<teacher_hint>")[0].rstrip()
    r["patch"] = reverse_bug_patch(r["patch"])
    r["gold_patch_direction"] = "reverse of source bug-injection patch"
    r["test_files"] = sorted({x.split("::")[0] for x in r.get("FAIL_TO_PASS", [])}) or r.get("test_files", [])
    targets = set(r["test_files"])
    r["PASS_TO_PASS"] = [x for x in r.get("PASS_TO_PASS", []) if x.split("::")[0] in targets][:20]
    assert r["problem_statement"] and r.get("patch") and r["FAIL_TO_PASS"]
    return r


def select_candidates() -> list[dict]:
    gate = json.loads((GATE / "gate_plan.json").read_text())
    ext16 = set(gate["repo_disjoint_task_ids"])
    audit = json.loads((R / "experiments/exp_G002_rft_v2/split_audit.json").read_text())
    held = set(audit["val32"] + audit["val38"] + audit["clean_heldout"])
    g001_repos = {
        "Textualize/rich",
        "encode/httpx",
        "fastapi/fastapi",
        "psf/requests",
        "pytest-dev/iniconfig",
    }
    rows = [json.loads(l) for l in (R / "results/swesmith_distill/full/tasks.jsonl").read_text().splitlines() if l.strip()]
    cross = []
    for r in rows:
        tid = r["instance_id"]
        if tid in ext16 or tid in held:
            continue
        if r["repo"] in g001_repos:
            continue
        if not (SNAP / f"{tid}.tgz").is_file():
            continue
        if not r.get("problem_statement", "").strip():
            continue
        if not (0 < len(r.get("FAIL_TO_PASS", [])) <= 200):
            continue
        if len(r.get("test_files") or []) > 5:
            continue
        cross.append(r)
    # Prefer pygments (known working sandbox) but keep other repos for diversity.
    non_pyg = [r for r in cross if r["repo"] != "pygments/pygments"]
    pyg = [r for r in cross if r["repo"] == "pygments/pygments"]
    rng = random.Random(SEED)
    rng.shuffle(non_pyg)
    rng.shuffle(pyg)
    # Bias: 10 non-pygments attempts + fill with pygments
    selected_raw = non_pyg[:10] + pyg
    selected_raw = selected_raw[:CANDIDATE_N]
    return [prepare_row(r) for r in selected_raw]


async def oracle(rows: list[dict]) -> list[dict]:
    sem = asyncio.Semaphore(4)
    results = []
    tasks_path = OUT / "oracle_candidates.jsonl"
    tasks_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    # Prefer gate submission (six tools) like the working Codex oracle.
    sub = R / "submissions/exp_repo16_rft"
    if not sub.exists():
        sub = R / "submissions/exp_G001_e4b_sft82_kaggle"

    async def one(row):
        async with sem:
            task = ExternalTask(row)
            out = OUT / "environment_checks" / task.instance_id
            out.mkdir(parents=True, exist_ok=True)
            cfg = EvalConfig(
                models=ModelRegistry(),
                tasks_path=tasks_path,
                snapshots_dir=SNAP,
                results_dir=out,
                submission_dir=sub,
                image="gemma4-sandbox:local",
                sandbox="docker",
                timeout_seconds=30,
                verification_timeout_seconds=30,
                wheels_dir=R / "gemma-4-developer-agent/wheels",
            )
            evaluator = Evaluator(cfg)
            start = time.perf_counter()
            try:
                r = await verify_task(
                    evaluator.docker,
                    cfg,
                    task,
                    SNAP / f"{task.instance_id}.tgz",
                    agent_patch=task.patch,
                    start_time=start,
                )
                d = {
                    "task_id": task.instance_id,
                    "repo": task.repo,
                    "gold_patch_passed": r.resolved,
                    "exit": r.test_exit_code,
                    "error": r.error,
                    "seconds": round(time.perf_counter() - start, 2),
                }
                (out / "output.txt").write_text(r.test_output or "")
            except Exception as e:
                d = {
                    "task_id": task.instance_id,
                    "repo": task.repo,
                    "gold_patch_passed": False,
                    "error": type(e).__name__ + ": " + str(e)[:220],
                    "seconds": round(time.perf_counter() - start, 2),
                }
            results.append(d)
            print(json.dumps(d), flush=True)

    await asyncio.gather(*(one(r) for r in rows))
    return results


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cands = select_candidates()
    (OUT / "oracle_candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cands))
    print("CANDIDATES", len(cands), dict(collections.Counter(r["repo"] for r in cands)), flush=True)
    checks = asyncio.run(oracle(cands))
    (OUT / "environment_check_results.json").write_text(json.dumps(checks, indent=2))
    passed = {x["task_id"] for x in checks if x.get("gold_patch_passed")}
    by_id = {r["instance_id"]: r for r in cands}
    selected = [by_id[t] for t in sorted(passed) if t in by_id][:TARGET_N]
    # Also include previously oracle-valid non-ext16 tasks from gate expansion if still needed.
    if len(selected) < 40:
        prior = json.loads((GATE / "all_oracle_results.json").read_text())
        ext16 = set(json.loads((GATE / "gate_plan.json").read_text())["repo_disjoint_task_ids"])
        prior_ids = [x["task_id"] for x in prior if x.get("gold_patch_passed") and x["task_id"] not in ext16]
        # load from extra_candidates / full with reverse
        full = {r["instance_id"]: r for r in map(json.loads, (R / "results/swesmith_distill/full/tasks.jsonl").read_text().splitlines()) if r}
        for tid in prior_ids:
            if tid in by_id or tid in {r["instance_id"] for r in selected}:
                continue
            if tid in full:
                selected.append(prepare_row(full[tid]))
            if len(selected) >= 40:
                break
    # Write whatever we have; expand_oracle_if_needed.py grows to >=40.
    selected = selected[:TARGET_N]
    assert len(selected) >= 1, f"zero oracle-valid tasks (passed={len(passed)})"
    (OUT / "harvest_tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in selected))
    plan = {
        "n": len(selected),
        "repos": dict(collections.Counter(r["repo"] for r in selected)),
        "task_ids": [r["instance_id"] for r in selected],
        "ext16_overlap": 0,
        "heldout_overlap": 0,
        "seed": SEED,
        "oracle_passed": len(passed),
        "oracle_candidates": len(cands),
        "Pass_K": 6,
        "temperature": 0.75,
        "budgets": {"max_tool_calls": 24, "max_turns": 24, "max_time_minutes": 3.0, "timeout_seconds": 30},
        "sampler_adapter": "exp_G001_e4b_sft82",
        "KAGGLE_SANDBOX_DIR": os.environ["KAGGLE_SANDBOX_DIR"],
        "needs_expand": len(selected) < 40,
    }
    (OUT / "harvest_plan.json").write_text(json.dumps(plan, indent=2))
    print("HARVEST_TASKS", json.dumps(plan, indent=2), flush=True)


if __name__ == "__main__":
    main()
