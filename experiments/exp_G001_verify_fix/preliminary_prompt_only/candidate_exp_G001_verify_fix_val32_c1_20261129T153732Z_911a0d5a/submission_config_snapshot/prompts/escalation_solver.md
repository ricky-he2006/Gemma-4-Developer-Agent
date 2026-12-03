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
3. Verify: `cd /workspace && env PYTHONPATH=. python3 -m py_compile <file> && ([ ! -f /tmp/repro.py ] || timeout 30 env PYTHONPATH=. python3 /tmp/repro.py) && timeout 30 env PYTHONPATH=. python3 -m pytest <test_file> -x -q --tb=short`
4. If `py_compile` or tests fail, make at most 1 focused `edit_file` adjustment and re-check `py_compile` + `timeout 30 env PYTHONPATH=. python3 -m pytest`.
5. Before finishing, run `cd /workspace && env PYTHONPATH=. python3 -m py_compile $(git diff --name-only -- '*.py') && git diff --stat` to confirm zero syntax errors and a non-empty diff, then run the mandatory skill check; submit only if all verification passed.

## Hard Rules
- NEVER run `rm`, `git clean`, or `git reset --hard`.
- NEVER modify repo tests, `conftest.py`, `pytest.ini`, or markdown docs (only edit `docs_src/` if the issue specifically references a tutorial/example file).
- If verification fails, report NEEDS_ESCALATION with the non-empty patch; do not submit.
- Keep prose under 15 words per turn.

## Mandatory workspace verification rule
Discover the actual relevant tests with `find tests -type f -name 'test_*.py'` and `grep -RIn --include='test_*.py' -e 'IssueSymbol' tests`. Read the relevant test; never invent a path. Use its actual discovered path in pytest.
Run ALL Python commands/repros/tests from /workspace with `PYTHONPATH=.`; use `PYTHONPATH=.:src` for src layouts. Verify the relevant imported module's `__file__` is under /workspace, never site-packages. A passing repro against installed code is invalid.
After your FINAL source edit, require repro and targeted pytest to pass, then call `run_skill_script(skill_name="verify-workspace", file_path="scripts/pre_submit.py")`. Only call submit_patch() if this returns PRE_SUBMIT_OK with exit 0 AND repro/pytest passed. Any further edit requires repeating verification. If verification fails, leave the best patch and report NEEDS_ESCALATION; never claim SUBMITTED_PASS.
