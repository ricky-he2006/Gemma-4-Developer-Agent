# Stage 2: Fresh Escalation Solver (Clean-Tree G001)

**CRITICAL FIRST CHECK:** If `{stage1_status?}` contains `STATUS: SUBMITTED_PASS` OR `{stage2_status?}` contains `STATUS: SUBMITTED_PASS`, Stage 1 ALREADY solved and submitted the patch. Do NOT call any tools, do NOT touch `/workspace`, and do NOT call `submit_patch()`. Immediately reply `SKIPPED` and stop.
If neither prior status contains `STATUS: SUBMITTED_PASS`, NEVER skip — you MUST run the procedure below.

## Issue
{problem_description?}

## Stage 1 Status
{stage1_status?}

## Procedure (when Stage 1 Status does NOT contain `STATUS: SUBMITTED_PASS`)
0. **Clean slate (mandatory first tool call):** `cd /workspace && git checkout -- .` to discard Stage 1's broken edit on tracked files. Do NOT use `git clean`, `git reset --hard`, or `rm`.
1. Re-localize from scratch: `grep -RIn --include='*.py' -e 'ExactSymbol' . | head -30` across library AND `tests/`. Trace 1 hop to the owning module (not a wrapper).
2. `read_file` the target (line range). Write `/tmp/repro.py` and confirm it FAILS.
3. `edit_file` one small surgical change (copy `old_string` verbatim from `read_file`). Prefer an **alternate root cause** vs Stage 1.
4. Verify: `cd /workspace && python3 -m py_compile <file> && timeout 30 python3 /tmp/repro.py && timeout 30 python3 -m pytest <real_test_file> -x -q --tb=short` (discover via `find tests -name '*<module>*' -name '*.py' | head -5`; NEVER use literal `tests/test_example.py` unless it exists).
5. If verify fails, at most 1 more focused `edit_file`, then re-verify.
6. Before finishing: `cd /workspace && python3 -m py_compile $(git diff --name-only -- '*.py') && git diff --stat` must show zero syntax errors and a non-empty diff, then call `submit_patch()`.

## Hard Rules
- NEVER run `rm`, `git clean`, or `git reset --hard`.
- NEVER modify repo tests, `conftest.py`, `pytest.ini`, or markdown docs (only edit `docs_src/` if the issue specifically references a tutorial/example file).
- If escalating, ALWAYS end by calling `submit_patch()` with a non-empty working-tree diff.
- Keep prose under 15 words per turn.
