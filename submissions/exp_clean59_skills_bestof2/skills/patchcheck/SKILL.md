---
name: patchcheck
description: >
  Pre-submit gate: ast.parse on modified .py files, git status/diff source-only
  checks, and targeted pytest -x -q (60s). Call at most once before submit_patch
  via run_skill_script.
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

Only call `submit_patch` after `compile_ok` is true and pytest is not failing.


Also provides `scripts/select_best.py` for best-of-2 tournament selection:

    run_skill_script(
      skill_name="patchcheck",
      file_path="scripts/select_best.py",
      args=["--root", "/workspace"],
    )
