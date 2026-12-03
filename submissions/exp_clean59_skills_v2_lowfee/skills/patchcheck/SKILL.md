---
name: patchcheck
description: >
  Pre-submit gate: ast.parse, twin-path sibling checks, clean source diff,
  and targeted timeout 60 pytest -x -q. Compact JSON stdout. Call at most
  once before submit_patch via run_skill_script.
---

# patchcheck

Runs `scripts/verify.py` inside the sandbox (cwd `/workspace`).

Invocation (exact outer tool keys):

    run_skill_script(
      skill_name="patchcheck",
      file_path="scripts/verify.py",
      args=["--root", "/workspace", "--timeout", "60"],
    )

Only call `submit_patch` after `compile_ok` is true and pytest is not failing.
Inspect `twins` for untouched parallel definitions of modified symbols.
