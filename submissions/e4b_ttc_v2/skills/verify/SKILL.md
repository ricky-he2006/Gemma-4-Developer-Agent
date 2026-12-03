---
name: verify
description: >
  Deterministic in-sandbox verification: py_compile of changed source files
  plus targeted pytest. Run scripts/verify.py via run_skill_script with the
  target test file (or no test file to derive from the git diff).
---

# verify

Runs `scripts/verify.py` inside the sandbox (cwd `/workspace`).

Invocation (exactly this shape):

    run_skill_script(
      skill_name="verify",
      file_path="scripts/verify.py",
      args=["tests/test_panel.py", "--root", "/workspace"],
    )

- omit the first element (pass only `["--root", "/workspace"]`) to derive
  the test files from the current `git diff`
- output: one-line JSON with `diff_files`, `compile_ok`,
  `compile_errors`, `test_files`, `pytest.passed` (bool|null),
  `pytest.failed`, `pytest.errors`, `pytest.passed_n`, `pytest.tail`,
  `untracked`
- `pytest.passed == true` means the candidate fix survives the tests
- always exits 0 unless the script itself crashes
