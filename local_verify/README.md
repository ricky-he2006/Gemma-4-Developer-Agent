# Local testing for the Gemma 4 Developer Agent

Goal: iterate on patches **without** re-uploading to Kaggle for every check.

## What runs where

| Layer | Where | Needs | What it checks |
|---|---|---|---|
| **L0 — structural check** | this machine | PyYAML only | submission parses, `!include` resolves, single-model rule, tools valid, gen-config in bounds |
| **L1 — Phase-2 verifier** (this folder) | this machine + Docker | Docker Desktop | the **scoring** half: does a given patch actually pass the hidden tests, exactly as Container B would score it |
| **L2 — full agent run** (Phase 1 + 2) | DGX Spark (Linux) | Kaggle wheelhouse (41 wheels) + Gemma 4 server + `swegemma` Evaluator | the **whole** loop: prompt quality, tool usage, time-per-task, solved % |

L1 is the workhorse for day-to-day: a patch check takes ~1–3 min (setup.py dep install dominates), vs a full Kaggle round-trip.

## L1 usage

```powershell
# one-time: checks Docker, builds gemma4-sandbox:local (~2-5 min)
python local_verify\verify_patch.py fastapi_15661 --oracle

# pipeline sanity — gold patch from tasks.jsonl MUST resolve
python local_verify\verify_patch.py fastapi_15661 --oracle

# sanity — no patch MUST fail (proves the tests are live)
python local_verify\verify_patch.py fastapi_15661 --baseline

# verify a candidate patch (from Kaggle submission.parquet, a local run, or hand-made)
python local_verify\verify_patch.py fastapi_15661 --patch D:\path\to\my_fix.diff

# batch sanity across tasks (e.g. after touching the verifier itself)
python local_verify\verify_patch.py --all --oracle --repo rich --limit 5

# list tasks
python local_verify\verify_patch.py --list
```

Artifacts land in `results\local_verify\<task_id>\`: `report.json`, `junit.xml`, `pytest.log`.
Exit code 0 = resolved as expected; 1 = opposite; 2 = infra/apply failure.

### What it replicates (from `HARNESS_README.md` §8.2)

1. fresh snapshot at `base_commit` → `/workspace` (snapshot carries the git history)
2. `eval_baseline` commit
3. editable install + repo test-deps from `gemma-4-developer-agent/wheels` via `sandbox/setup.py`
4. agent patch applied with the same 6-step resilient ladder (git apply flags → GNU patch -p1/-p0)
5. protected reset: `test_patch` files + agent-touched test files + runner configs → `git checkout HEAD` + `git clean -f`
6. `test_patch` applied
7. `setup.py --fast-path` refresh (pytest.ini / conftest.py)
8. hermetic run: `PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -m pytest <targets> --junitxml=... -p no:anyio -o timeout=0 -o python_classes="Test* *Test" -q`
9. `resolved` = exit 0 AND JUnit valid (no failures/errors, >0 passed) AND every `test_*` function defined by `test_patch` explicitly passed (parametrized cases count by name prefix)

### Known deltas vs the real harness (honest list)

- The competition image may have a *pre-baked* site-packages; here deps come from the public `wheels/` + `setup.py` slow path (the public Dockerfile flow). If a task's tests need a dep missing from `wheels/`, it fails here and would likely fail on Kaggle too — but spot-check a Kaggle run if results disagree.
- Single fresh container per task (no warm pooling) — slightly slower, no state leakage.
- L1 verifies **patches**, not agent behavior. Prompt/tool/timing behavior needs L2 (or Kaggle smoke runs).

## Using L1 to attack the timeout risk

Timeouts don't zero a task (the harness still extracts the working-tree diff at timeout — README §8.1), but an unvalidated half-finished patch usually fails. To find out where our 30 min actually goes:

1. Run the same task a few times via L2/Kaggle and record from the trace/logs:
   - time to first `edit_file` (exploration burn)
   - time spent in TEST loops (test duration vs iteration count)
   - final action: `submit_patch` vs timeout
2. If exploration dominates → tighten the LOCATE/UNDERSTAND budget in `prompts/system.md` (the midpoint deadline already enforces first-edit by ~15 min).
3. If test runs dominate → instruct narrower pytest targets (`-k`, specific file) or skip the "broader relevant suite" step.
4. The `--baseline` mode also tells you which tasks have slow/heavy test files up front — those are the ones to watch.

## L2 — full agent run (follow-up)

Requires, on a Linux box (DGX Spark is ideal: enough memory to serve 31B):

1. Kaggle wheelhouse dataset `metric/gemma-4-developer-agent-wheelhouse` (41 wheels: `swegemma`, `adk-submission`, `adk-eval-core`, vLLM, ADK, …) — `kaggle datasets download` then the notebook's wheelhouse-install cell.
2. Gemma 4 31B weights served by vLLM with `tool_call_parser='gemma4'` (same flags as the notebook's cell 4).
3. `swegemma eval --tasks tasks.jsonl --snapshots-dir snapshots --submission-dir submission --sandbox subprocess --task-id <id> --max-time-minutes 30 --max-tool-calls 100`
4. Compare `results/<run>/traces/*.json` durations against the midpoint deadline above.
