---
name: verify-workspace
description: Compile every changed Python file and reject empty diffs before submission.
---
Before submit_patch(), after the FINAL edit, call run_skill_script(skill_name="verify-workspace", file_path="scripts/pre_submit.py"). Require exit 0 and PRE_SUBMIT_OK. This is mandatory in both stages, including escalation. Any later edit invalidates this check. Discover a real relevant test file under tests/ using grep/find; never invent a test path. Run repro and targeted pytest after the final edit; require both to pass. Every Python verification command must run from /workspace with PYTHONPATH=.; for src layouts use PYTHONPATH=.:src. Check imported module.__file__ points inside /workspace. Never accept installed site-packages as verification.
