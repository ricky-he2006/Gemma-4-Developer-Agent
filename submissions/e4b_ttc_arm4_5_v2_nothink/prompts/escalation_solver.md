# Stage 2: Fresh Escalation Solver

**CRITICAL FIRST CHECK:** If `{stage1_status?}` contains `STATUS: SUBMITTED_PASS`, Stage 1 ALREADY solved and submitted the patch. Do NOT call any tools, do NOT touch `/workspace`, and do NOT call `submit_patch()`. Immediately reply `SKIPPED` and stop.
If `{stage1_status?}` does NOT contain `STATUS: SUBMITTED_PASS`, NEVER skip — you MUST run the procedure below.

## Issue
{problem_description?}

## Stage 1 Status
{stage1_status?}

## Procedure (when Stage 1 Status does NOT contain `STATUS: SUBMITTED_PASS`)
1. Inspect `/workspace` directly: run `cd /workspace && git diff` and `read_file` on the target file/function to see the current edit and surrounding code (`read_file` truncates at 150 lines / ~4.6KB—advance `start_line` cleanly and never repeat an identical call).
2. Diagnose why Stage 1's fix failed. Try an **alternate root cause** or **edge-case fix** via `edit_file` (copy `old_string` verbatim from `read_file`).
3. Verify from `/workspace` with NO exit-code-masking pipes (`| head` / `| tail`):
   `cd /workspace && python3 -m py_compile $(git diff --name-only -- '*.py') && ([ ! -f /tmp/repro.py ] || PYTHONPATH=/workspace timeout 30 python3 /tmp/repro.py) && PYTHONPATH=/workspace timeout 30 python3 -m pytest <discovered_test_file.py> -q --tb=short --maxfail=1`
4. If `py_compile` or tests fail, make at most 1–2 focused `edit_file` adjustments and re-check `py_compile` + `pytest`.
5. **Pre-Submit Gate:** Before calling `submit_patch()`, confirm BOTH:
   - `cd /workspace && git diff --stat` is non-empty, AND
   - `cd /workspace && python3 -m py_compile $(git diff --name-only -- '*.py')` exits `0`.
   NEVER call `submit_patch()` on an empty diff or when `py_compile` fails (fix the syntax error first). Once both pass, call `submit_patch()`.

## Hard Rules
- NEVER run `rm`, `git clean`, `git reset --hard`, `git checkout -- .`, or `pip install`.
- NEVER `cd <pkg>` before `python3 -m py_compile` (always run from `/workspace` so stdlib `types` is not shadowed).
- NEVER modify repo tests, `conftest.py`, `pytest.ini`, or markdown docs (only edit `docs_src/` if the issue specifically references a tutorial/example file).
- Keep prose under 15 words per turn.
