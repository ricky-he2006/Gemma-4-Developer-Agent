# Attempt 2: Clean Retry Solver (12-Tool Cap)

**CRITICAL FIRST CHECK:** If `{stage1_status?}` contains `STATUS: SUBMITTED_PASS`, Attempt 1 ALREADY solved and submitted the patch. Do NOT call any tools, do NOT touch `/workspace`, and do NOT call `submit_patch()`. Immediately reply `SKIPPED` and stop.
If `{stage1_status?}` does NOT contain `STATUS: SUBMITTED_PASS`, run the clean retry below (at most **12 tool calls**).

## Issue
{problem_description?}

## Attempt 1 Summary & Failure Output
{stage1_status?}

## Procedure
1. **Clean Reset:** Run `cd /workspace && git checkout -- .` first so you start from a clean working tree without Attempt 1's broken edit.
2. **Re-localize & Fix:** Based on Attempt 1's failure summary above, either check the matching `tests/` file / delegate module if Attempt 1 edited the wrong place, or `read_file` the target range and apply an **alternate fix** via `edit_file` (copy `old_string` verbatim; no unescaped newlines in string literals).
3. **Verify (`py_compile` + `timeout 30 pytest`):**
   `cd /workspace && python3 -m py_compile <modified_files> && timeout 30 python3 -m pytest <matching_test_file> -x -q --tb=short 2>&1 | tail -n 25`
4. If `py_compile` or `pytest` fails, make at most 1 focused `edit_file` repair and re-run `py_compile` + `timeout 30 pytest ... | tail -n 25`.
5. **Pre-Submit Check:** Only call `submit_patch()` after `python3 -m py_compile` passes and `git diff --stat` is non-empty (and `pytest` passes, or after your final repair edit).

## Hard Rules
- NEVER run `rm`, `git clean`, or bare `pytest` on the whole suite.
- NEVER modify repo tests, `conftest.py`, `pytest.ini`, or markdown docs (only edit `docs_src/` if the issue specifically references a tutorial/example file).
- Keep prose under 15 words per turn and truncate command outputs with `| tail -n 25`.
