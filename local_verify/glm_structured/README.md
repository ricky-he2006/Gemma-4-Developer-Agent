# Structured NIM Teacher (v2)

Thin orchestration around the NVIDIA NIM proxy, sandbox image, and private
evaluator. Default model is `deepseek-ai/deepseek-v4.1-flash` (GLM-5.3 EOL on
NIM as of 2026-10-28). Override with `TEACHER_MODEL`.

Replaces the unconstrained free-form teacher loop with:

`REPO MAP → LOCATOR → ROOT-CAUSE → SOLVER → REVIEWER → OPTIONAL REPAIR → PRIVATE EVAL`

## Blindness

The teacher receives only: problem statement, base-commit repository, deterministic
repo-derived maps/state, visible tests, and normal tools.

Never mounted/injected: gold `patch`, hidden `test_patch`, gold-derived hints,
or prior successful solutions.

## Preserve v1

`results/glm53_nim_teacher/` (including `fastapi_12942` diagnostic) is left intact
and is **not** auto-mixed into training.

## Pilot

```bash
.venv/bin/python gemma4-swe/scripts/glm_structured_pilot.py --dry-run
.venv/bin/python gemma4-swe/scripts/glm_structured_pilot.py
```

Results land in `results/glm53_nim_teacher_v2/`. Do **not** launch the 91-task
sweep until the pilot report is reviewed.
