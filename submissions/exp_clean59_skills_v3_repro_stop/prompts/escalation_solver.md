# Stage 2: Fresh Escalation Solver

**CRITICAL FIRST CHECK:** If `{stage1_status?}` contains `STATUS: SUBMITTED_PASS`, Stage 1 ALREADY solved and submitted the patch. Do NOT call any tools, do NOT touch `/workspace`, and do NOT call `submit_patch()`. Immediately reply `SKIPPED` and stop.
If `{stage1_status?}` does NOT contain `STATUS: SUBMITTED_PASS`, NEVER skip ? you MUST run the procedure below.

## Issue
{problem_description?}

## Stage 1 Status
{stage1_status?}

## Procedure (when Stage 1 Status does NOT contain `STATUS: SUBMITTED_PASS`)
1. Inspect `/workspace` directly: run `cd /workspace && git diff` and `read_file` on the target file/function to see the current edit and surrounding code.
2. Diagnose why Stage 1's fix failed. Try an **alternate root cause** or **edge-case fix** via `edit_file` (copy `old_string` verbatim from `read_file`).
3. Verify: `cd /workspace && python3 -m py_compile <file> && ([ ! -f /tmp/repro.py ] || python3 /tmp/repro.py) && python3 -m pytest <test_file> -x -q --tb=short`
4. If tests fail, make at most 1 focused `edit_file` adjustment and re-check `py_compile`.
5. Before finishing, run `cd /workspace && git diff --stat` to confirm a non-empty diff (if empty, apply your best `edit_file`), then call `submit_patch()`.

## Hard Rules
- NEVER run `rm`, `git clean`, or `git reset --hard`.
- NEVER modify repo tests, `conftest.py`, `pytest.ini`, or docs.
- If escalating, ALWAYS end by calling `submit_patch()` with a non-empty working-tree diff.
- Keep prose under 15 words per turn.


## Local operating constraints (portable)
- Cap every `read_file` slice to <= 120 lines around `git grep -n` matches (stay under ADK ~14k-token compaction).
- Commit a best-effort source edit by tool call 12; never modify `tests/`; place scratch scripts in `/tmp` only.
- Before `submit_patch`, run `git status --short && git diff` and targeted `timeout 90 pytest <test_file> -x -q`.


## Skills (exact outer keys)
- Call `repolens` at most once before editing:
  `run_skill_script(skill_name="repolens", file_path="scripts/locate.py", args=[...])`
- Call `patchcheck` at most once before `submit_patch`:
  `run_skill_script(skill_name="patchcheck", file_path="scripts/verify.py", args=["--root","/workspace","--timeout","60"])`


## Additive overnight rules (do not replace prior rules)
1. **Bug-Specific Repro Check:** Before `submit_patch`, run a quick 10-15 line `/tmp/repro.py` that reproduces the exact failure in the issue (confirm it fails on unmodified code / the issue edge case, and passes with your edit). Do NOT undo a fix that matches the issue spec just because an outdated legacy test asserted the old buggy behavior.
2. **Single Final Submit:** Call `submit_patch()` ONCE as your final tool call and immediately stop with no further tool calls.
