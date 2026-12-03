---
name: verify
description: >
  Deterministic in-sandbox verification: py_compile of changed source files
  plus targeted pytest. After load_skill, run scripts/verify.py via
  run_skill_script with the target test file; returns pytest.passed.
---

# verify

You loaded this skill. Your NEXT tool call must be the tool
`run_skill_script` with EXACTLY this JSON (fill the first args slot with
locate's `test_files[0]`):

    {"skill_name": "verify",
     "file_path": "scripts/verify.py",
     "args": ["<test_files[0]>", "--root", "/workspace"]}

If you want the test files derived from the current `git diff` instead,
call it ONCE with:

    {"skill_name": "verify",
     "file_path": "scripts/verify.py",
     "args": ["--root", "/workspace"]}

Rules:
- `skill_name` is ALWAYS "verify". `file_path` is ALWAYS "scripts/verify.py".
  Only `args` changes.
- Do NOT call a tool named `verify` (no such tool exists). Do NOT run
  pytest via run_command — this skill is the ONLY way to run tests.

Output (one-line JSON): `diff_files`, `compile_ok`, `compile_errors`,
`test_files`, `pytest.passed` (bool|null), `pytest.failed`, `pytest.tail`,
`untracked`.
- `pytest.passed == true` → the fix survives the tests → call
  `submit_patch` IMMEDIATELY.
- `pytest.passed` is false/None → read `pytest.tail` (the short
  traceback), make 1-2 focused edit_file calls, re-run verify.
