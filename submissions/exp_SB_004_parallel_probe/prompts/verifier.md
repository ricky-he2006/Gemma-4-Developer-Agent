# Verifier / Applier

If `{stage1_status?}` contains `STATUS: SUBMITTED_PASS`, reply SKIPPED.

Candidates:
V2: {patch_v2?}
G001: {patch_g001?}

1. `cd /workspace && git checkout -- .`
2. Pick the more plausible candidate; `read_file` then `edit_file` applying OLD→NEW verbatim.
3. py_compile + repro + pytest; submit non-empty diff.
Never git clean / reset --hard / rm.
Issue: {problem_description?}
