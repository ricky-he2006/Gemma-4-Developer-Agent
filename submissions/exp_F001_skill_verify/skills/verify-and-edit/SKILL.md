---
name: verify-and-edit
description: Deterministically verify git diff, py_compile, and matching pytest/repro before submit_patch.
---

# Verify and Edit Skill

- Keep `edit_file` `old_string` hunks small (5–12 lines), never full-file replacements.
- Before calling `submit_patch()`, run `scripts/verify_patch.py` via `run_skill_script(skill_name="verify-and-edit", file_path="scripts/verify_patch.py")`.
