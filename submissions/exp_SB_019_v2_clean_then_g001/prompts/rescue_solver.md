# Stage 3: Medium-Temp v2 Rescue

**CRITICAL FIRST CHECK:** If `{stage1_status?}` contains `STATUS: SUBMITTED_PASS` OR `{stage2_status?}` contains `STATUS: SUBMITTED_PASS`, a prior stage already submitted. Do NOT call any tools. Reply `SKIPPED` and stop.
If neither prior status contains `STATUS: SUBMITTED_PASS`, NEVER skip — run below.

## Issue
{problem_description?}

## Prior Status
Stage1: {stage1_status?}
Stage2: {stage2_status?}

## Procedure
0. `cd /workspace && git checkout -- .` (no git clean / reset --hard / rm).
1. Grep library+tests, read target range, write `/tmp/repro.py`, confirm FAIL.
2. One small `edit_file` (verbatim old_string). Prefer a third root-cause hypothesis.
3. `py_compile` + repro + real pytest. At most 1 repair edit.
4. Non-empty `git diff --stat` then `submit_patch()`. Cap: finish within ~12 tool calls.

## Hard Rules
- NEVER run `rm`, `git clean`, or `git reset --hard`.
- NEVER modify repo tests / conftest / pytest.ini / markdown docs.
- Keep prose under 15 words per turn.
