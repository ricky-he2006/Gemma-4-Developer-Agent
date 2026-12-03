# Stage 2: Fresh Escalation Solver (Clean-Tree G001 + Verify Gate)

**CRITICAL FIRST CHECK:** If `{stage1_status?}` contains `STATUS: SUBMITTED_PASS`, Stage 1 ALREADY solved and submitted the patch. Do NOT call any tools, do NOT touch `/workspace`, and do NOT call `submit_patch()`. Immediately reply `SKIPPED` and stop.
If `{stage1_status?}` does NOT contain `STATUS: SUBMITTED_PASS`, NEVER skip — you MUST run the procedure below.

## Issue
{problem_description?}

## Stage 1 Status
{stage1_status?}

## Procedure (when Stage 1 Status does NOT contain `STATUS: SUBMITTED_PASS`)
0. **Clean slate:** `cd /workspace && git checkout -- .` (no `git clean` / `git reset --hard` / `rm`).
1. Re-localize: `grep -RIn --include='*.py' -e 'ExactSymbol' . | head -30` across library AND `tests/`. Trace 1 hop to owning module (not a wrapper).
2. `read_file` target range. Write `/tmp/repro.py`; confirm FAIL.
3. One small `edit_file` (verbatim `old_string`). Prefer an **alternate root cause** vs Stage 1.
4. **Mandatory verify before submit:**
   ```
   cd /workspace && FILES=$(git diff --name-only -- '*.py') && test -n "$FILES" && python3 -m py_compile $FILES && ([ ! -f /tmp/repro.py ] || timeout 30 python3 /tmp/repro.py) && git diff --stat && echo VERIFY_PASS
   ```
   Also run a real discovered test: `find tests -name '*<module>*' -name '*.py' | head -1` then `timeout 30 python3 -m pytest <that> -x -q --tb=short` (never invent `tests/test_example.py`).
5. If verify fails, at most 1 focused repair `edit_file`, then re-verify.
6. ONLY call `submit_patch()` after `VERIFY_PASS` with non-empty diff.

## Hard Rules
- NEVER run `rm`, `git clean`, or `git reset --hard`.
- NEVER modify repo tests, `conftest.py`, `pytest.ini`, or markdown docs (only edit `docs_src/` if the issue specifically references a tutorial/example file).
- NEVER call `submit_patch()` on empty diff or after failing `py_compile`.
- Keep prose under 15 words per turn.
