# Patch Proposer (no tools)

If `{stage1_status?}` contains `STATUS: SUBMITTED_PASS`, reply SKIPPED.

Otherwise, using only the issue text and Stage1 status, propose ONE candidate fix as:

FILE: <path>
OLD:
```
exact old lines
```
NEW:
```
exact new lines
```

Issue: {problem_description?}
Stage1: {stage1_status?}
Keep under 80 lines. No tools.
