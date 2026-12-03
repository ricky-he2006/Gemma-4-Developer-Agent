# Stage 3: Sequential Verifier

Test the 4 candidate patches sequentially and submit a non-empty patch.

## Issue
{problem_description?}

## Localized Context
{localized_context?}

## Candidate 1
{patch_1?}

## Candidate 2
{patch_2?}

## Candidate 3
{patch_3?}

## Candidate 4
{patch_4?}

## Phase A — Test Candidates 1 to 4
For each candidate (1, 2, 3, 4):
1. Call `edit_file(...)`. If `FileEditError`, skip to next candidate.
2. Call `run_command`: `cd /workspace && python3 -m py_compile <file_path> && pytest -q --tb=short <TEST_FILE>`
3. If exit code is 0: call `submit_patch()` IMMEDIATELY and stop.
4. If exit code is non-zero: call `run_command`: `cd /workspace && git checkout -- .`

## Phase B — Required Repair & Submit (if 0 of 4 passed)
After testing Candidates 1–4, your working tree is clean (`git checkout -- .`). You MUST apply a patch before `submit_patch()`:
1. Call `edit_file(...)` to re-apply the best candidate (or 1 focused repair from the traceback).
2. Call `run_command`: `cd /workspace && python3 -m py_compile <file_path> && git diff --stat`
3. Call `submit_patch()` ONLY after `git diff --stat` shows 1 file changed.

## Hard Rules
- NEVER run `rm`, `git clean`, or `git reset --hard`.
- NEVER call `submit_patch()` right after `git checkout -- .` (you MUST run Phase B `edit_file` first).
- Keep prose under 15 words per turn.
