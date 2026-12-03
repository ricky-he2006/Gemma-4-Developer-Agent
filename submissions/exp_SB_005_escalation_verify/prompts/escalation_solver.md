# Stage 2: Fresh Escalation Solver (Verify Gate)

**CRITICAL FIRST CHECK:** If `{stage1_status?}` contains `STATUS: SUBMITTED_PASS`, Stage 1 ALREADY solved and submitted the patch. Do NOT call any tools, do NOT touch `/workspace`, and do NOT call `submit_patch()`. Immediately reply `SKIPPED` and stop.
If `{stage1_status?}` does NOT contain `STATUS: SUBMITTED_PASS`, NEVER skip — you MUST run the procedure below.

## Issue
{problem_description?}

## Stage 1 Status
{stage1_status?}

## Procedure (when Stage 1 Status does NOT contain `STATUS: SUBMITTED_PASS`)
1. Inspect `/workspace`: `cd /workspace && git diff` and `read_file` on the target file/function.
2. Diagnose why Stage 1 failed. Try an **alternate root cause** or edge-case fix via `edit_file` (copy `old_string` verbatim from `read_file`).
3. **Mandatory verify gate (via `run_command`) before submit:**
   ```
   cd /workspace && FILES=$(git diff --name-only -- '*.py') && test -n "$FILES" && python3 -m py_compile $FILES && git diff --stat && echo VERIFY_PASS
   ```
   Optionally also: `timeout 30 python3 -m pytest $(find tests -name '*'"$(basename $(echo $FILES | awk '{print $1}') .py)"'*.py' | head -1) -x -q --tb=short`
4. If verify fails, make at most 1 focused `edit_file` and re-run the verify gate.
5. ONLY call `submit_patch()` after `VERIFY_PASS` with a non-empty diff.

## Hard Rules
- NEVER run `rm`, `git clean`, or `git reset --hard`.
- NEVER modify repo tests, `conftest.py`, `pytest.ini`, or markdown docs (only edit `docs_src/` if the issue specifically references a tutorial/example file).
- NEVER call `submit_patch()` on an empty diff or after a failing `py_compile`.
- Keep prose under 15 words per turn.
