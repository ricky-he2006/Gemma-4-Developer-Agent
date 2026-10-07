# Eval protocol — how we measure and what we optimize

Target: >0.20 resolution on ~120 hidden tasks, without blowing the global
12-hour budget. Public evidence says prompt-only plateaus around 0.06–0.12,
so this protocol is built to support the LoRA/training loop, not just prompt
tweaks.

## 1. The split (do this once, never change it)

```
python local_verify/make_split.py   ->  local_verify/split.json
```

~90 dev / ~39 val, stratified by repo (fastapi/rich/requests/httpx).
**Hard rule:** anything we tune against — prompts, skills, eval budgets,
LoRA data selection — uses DEV tasks only. Val is scored at most once per
candidate before the Kaggle submission decision. Reusing val = overfitting
the gate.

## 2. Per-run record (every agent run, dev or val)

Store one JSON per run under `runs/<run_label>/<task_id>.json`:

```json
{
  "task_id": "fastapi_15661",
  "submission": "submission_2",
  "resolved": true,
  "runtime_seconds": 142.0,
  "tool_calls": 11,
  "first_edit_seconds": 47.0,
  "files_read": ["httpx/_urls.py"],
  "edits": 1,
  "test_commands": ["python3 -m pytest tests/test_urls.py::test_x -x -q"],
  "context_tokens_peak": 18234,
  "duplicate_calls": 0,
  "patch_chars": 812,
  "submitted": true,
  "failure_category": null
}
```

Sources: L2 harness traces (`results/<run>/traces/*.json` — ATIF steps, token
usage) parsed into this shape; L1 patch checks fill `resolved`/`patch_chars`
only. `first_edit_seconds` and `duplicate_calls` are computed from the trace
step list (first `edit_file`/`write_file` step; same tool+args repeated).

## 3. Failure taxonomy (assign exactly one, most upstream wins)

| Category | Definition | How to detect |
|---|---|---|
| `LOCALIZATION` | edit never touched the gold-changed file | trace: no edit_file on gold file (gold known from tasks.jsonl `patch`) |
| `UNDERSTANDING` | right file, wrong change | edit on gold file but resolved=false |
| `NO_EDIT` | finished without any edit | trace has no edit_file/write_file |
| `WRONG_EDIT` | edit applied, tests show different behavior than gold | L1: our patch fails tests gold passes |
| `TEST_SELECTION` | fix is fine, ran wrong/no test, never validated | trace: no pytest on the target test file |
| `REGRESSION` | target test passes in L1 but a PASS_TO_PASS-style neighbor broke | L1 junit: >0 failures among non-target tests (when run) |
| `TIMEOUT` | session hit the time cap before submit | harness `time_out` flag / no final action |
| `CONTEXT_OVERFLOW` | late-turn errors / compaction thrash | trace: repeated model errors or truncated tool_calls |
| `TOOL_LOOP` | >=3 identical tool calls in a row | trace step diff |

A score of "8/39" is useless without this; "12 LOCALIZATION, 7 WRONG_EDIT,
5 TIMEOUT, 3 NO_EDIT" tells us exactly what to build next. After every eval
round, recompute the category histogram before changing anything.

## 4. Submission gate (before spending a Kaggle submission)

A candidate may use its one daily submission only if, on VAL:

```
pass rate        >= 0.25
mean runtime     <  3.0 min
p95 runtime      <= 4.5 min
submitted rate   >= 95%   (every task ends in submit_patch or a non-empty tree)
```

Plus: no regression vs the previous best candidate on dev.
Otherwise it does not ship — local gate first, Kaggle is expensive.

## 5. Milestones (development gates, not promises)

| Stage | Val goal | What it buys |
|---|---:|---|
| submission_1 (control: analyzer, 30 min) | 10–15% | runtime baseline |
| submission_2 (single agent + triage, 4.5 min) | 15–20% | localization + speed |
| + SWE LoRA (gold-trajectory SFT) | 22–30% | crosses 0.20 |
| + failure-trained LoRA | 25–35% | repair + generalization |
| + optional 1-call critic | 30%+ | only if it clears +3 val points |

## 6. Training data pipeline (next milestone — needs the model server)

From every dev task we can extract, with NO model in the loop:

| Objective | Input | Target (from tasks.jsonl) |
|---|---|---|
| Localization | problem_statement | files/symbols in `patch` |
| Edit generation | problem + read files | `patch` |
| Test selection | problem + patch | target pytest command (test files from `test_patch`) |
| Stopping | passing junit + diff | `submit_patch` call |

Trajectory construction: oracle paths (triage -> read gold file range ->
edit -> targeted test -> submit) generated programmatically from the gold
data, then **failure-driven augmentation**: each real failed run becomes a
(correct) trajectory contrast — failed prefix -> corrected continuation.
Training itself runs on the DGX Spark (LoRA r=16, ~110–220 MB, fits the
competition's 3 GiB adapter budget); adapters are dropped into
`submission/adapters/<name>/` and referenced via `adapter:` on the agent.
