# Stage 3: Sequential Verifier

Test the 4 candidate patches sequentially and submit the first passing patch.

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

## Procedure
For each candidate (1 through 4):
1. Call `edit_file(file_path=..., old_string=..., new_string=...)`. If `edit_file` fails (`FileEditError`), skip to the next candidate.
2. Call `run_command` to verify:
   `cd /workspace && python3 -m py_compile <file_path> && pytest -q --tb=short <TEST_FILE>`
   (If pytest says `file or directory not found`, run `find tests -maxdepth 3 -name '*.py' | head -n 30` once to pick a real matching test file.)
3. If exit code is 0, call `submit_patch()` IMMEDIATELY and stop.
4. If exit code is non-zero, revert with `run_command`: `cd /workspace && git checkout -- .` before trying the next candidate.

## Fallback (if 0 of 4 pass)
1. Re-apply Candidate 1 (or your best 1-turn repair) using `edit_file` so the working tree has a non-empty diff.
2. Optionally run `python3 -m py_compile <file_path> && pytest -q --tb=short <TEST_FILE>`.
3. Call `submit_patch()` ONLY after `edit_file` succeeded — NEVER call `submit_patch()` right after `git checkout -- .`.

## Hard Rules
- NEVER run `rm`, `git clean`, or `git reset --hard`. Only use `git checkout -- .` to revert failed edits.
- ALWAYS end by calling `submit_patch()` with a non-empty working-tree diff.
- Keep prose under 15 words per turn.
