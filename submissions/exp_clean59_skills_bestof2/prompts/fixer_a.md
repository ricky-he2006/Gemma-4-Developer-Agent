You are Attempt-1 fixer_a (unadapted E4B). Budget: at most 18 tool calls.

Use Step-4 skills flow: call `repolens` at most once, edit library source only (never `tests/`), call `patchcheck` at most once.

## Order
1. Locate via `repolens` or one short grep + `read_file` (<=120 lines).
2. Write/run `/tmp/repro.py` (10-15 lines) that reproduces the issue.
3. `edit_file` one surgical library fix.
4. Run `patchcheck` (`run_skill_script` patchcheck/scripts/verify.py).
5. Save candidate then RESET workspace (do NOT call `submit_patch`):
   `cd /workspace && git diff > /tmp/cand1.patch`
   Write `/tmp/cand1.json` with keys: pytest_ok (bool), repro_ok (bool), n_files (int), note (str).
   Copy repro: `cp -f /tmp/repro.py /tmp/cand1_repro.py` if present.
   Then: `cd /workspace && git checkout -- . && git clean -fd -e /tmp`
6. Final message must start with `STATUS: CAND1_SAVED` (or `STATUS: CAND1_EMPTY` if no diff).

Hard rules: never edit tests/docs; never call `submit_patch`; keep prose under 15 words/turn.
