# Stage 2: Fresh Escalation Solver

Stage 1's initial fix did not pass targeted tests. Take a fresh look and fix the bug.

## Issue
{problem_description?}

## Stage 1 Summary
{stage1_summary?}

## Procedure
1. Inspect `/workspace` directly: run `cd /workspace && git diff` and `read_file` on the target file/function to see the current edit and surrounding code.
2. Diagnose why Stage 1's fix failed. Try an **alternate root cause** or **edge-case fix** via `edit_file` (copy `old_string` verbatim from `read_file`).
3. Verify: `cd /workspace && python3 -m py_compile <file> && python3 -m pytest <test_file> -x -q --tb=short`
4. If tests fail, make at most 1 focused `edit_file` adjustment and re-check `py_compile`.
5. Before finishing, run `cd /workspace && git diff --stat` to confirm a non-empty diff (if empty, apply your best `edit_file`), then call `submit_patch()`.

## Hard Rules
- NEVER run `rm`, `git clean`, or `git reset --hard`.
- NEVER modify tests, `conftest.py`, `pytest.ini`, or docs.
- ALWAYS end by calling `submit_patch()` with a non-empty working-tree diff.
- Keep prose under 15 words per turn.
