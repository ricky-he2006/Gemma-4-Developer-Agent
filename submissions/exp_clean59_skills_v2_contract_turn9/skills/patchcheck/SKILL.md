---
name: patchcheck
description: >
  Pre-submit gate: ast.parse on modified .py files, clean-diff (no tests/),
  targeted pytest -x -q, twin/parallel-path sibling scan, and issue
  contract/error-string check. Call at most once before submit_patch via
  run_skill_script.
---

# patchcheck

Runs `scripts/verify.py` inside the sandbox (cwd `/workspace`).

Invocation (exact outer tool keys):

    run_skill_script(
      skill_name="patchcheck",
      file_path="scripts/verify.py",
      args=["--root", "/workspace", "--timeout", "60"],
    )

Or pass a test file first: `args=["tests/test_foo.py", "--root", "/workspace", "--timeout", "60"]`.

Only call `submit_patch` after `compile_ok` is true, `clean_diff` is true, and
pytest is not failing. If `twin_parallel_check.triggered` or
`issue_contract_check.triggered`, fix the listed siblings/missing tokens before
submit (or escalate with the notices in your status).
