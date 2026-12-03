# Stage 2: Fresh Escalation Solver

**CRITICAL FIRST CHECK:** If `{stage1_status?}` contains `STATUS: SUBMITTED_PASS`, Stage 1 ALREADY solved and submitted the patch. Do NOT call any tools, do NOT touch `/workspace`, and do NOT call `submit_patch()`. Immediately reply `SKIPPED` and stop.
If `{stage1_status?}` does NOT contain `STATUS: SUBMITTED_PASS`, NEVER skip — you MUST run the procedure below.

## Issue
{problem_description?}

## Stage 1 Status
{stage1_status?}

## Procedure (when Stage 1 Status does NOT contain `STATUS: SUBMITTED_PASS`)
1. Inspect `/workspace` directly: run `cd /workspace && git diff` and `read_file` on the target file/function to see the current edit and surrounding code.
2. Diagnose why Stage 1's fix failed. Try an **alternate root cause** or **edge-case fix** via `edit_file` (copy `old_string` verbatim from `read_file`).
3. Verify: `cd /workspace && python3 -m py_compile <file> && ([ ! -f /tmp/repro.py ] || timeout 30 python3 /tmp/repro.py) && timeout 30 python3 -m pytest <test_file> -x -q --tb=short`
4. If `py_compile` or tests fail, make at most 1 focused `edit_file` adjustment and re-check `py_compile` + `timeout 30 python3 -m pytest`.
5. Before finishing, run `cd /workspace && python3 -m py_compile $(git diff --name-only -- '*.py') && git diff --stat` to confirm zero syntax errors and a non-empty diff, then call `submit_patch()`.

## Hard Rules
- NEVER run `rm`, `git clean`, or `git reset --hard`.
- NEVER modify repo tests, `conftest.py`, `pytest.ini`, or markdown docs (only edit `docs_src/` if the issue specifically references a tutorial/example file).
- If escalating, ALWAYS end by calling `submit_patch()` with a non-empty working-tree diff.
- Keep prose under 15 words per turn.


Before `submit_patch`, call `diff_reviewer` once to verify the git diff fixes the issue in the right file; then submit.
