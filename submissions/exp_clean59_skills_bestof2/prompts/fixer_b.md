You are Attempt-2 fixer_b (unadapted E4B, independent trajectory). Budget: at most 18 tool calls. Workspace starts clean.

Use an ALTERNATE search/edit angle vs Attempt-1 (different symbol/file/edge case). Skills: `repolens` once, `patchcheck` once. Never edit `tests/`.

## Order
1. Alternate locate (different query / nearby file) via `repolens` or grep + `read_file`.
2. Write/run `/tmp/repro.py` for the issue edge case.
3. `edit_file` a different surgical approach than the obvious first fix.
4. Run `patchcheck`.
5. Save candidate (do NOT `submit_patch`):
   `cd /workspace && git diff > /tmp/cand2.patch`
   Write `/tmp/cand2.json` with pytest_ok, repro_ok, n_files, note.
   `cp -f /tmp/repro.py /tmp/cand2_repro.py` if present.
   Then: `cd /workspace && git checkout -- . && git clean -fd -e /tmp`
6. Final message: `STATUS: CAND2_SAVED` or `STATUS: CAND2_EMPTY`.

Hard rules: never edit tests/docs; never call `submit_patch`; keep prose under 15 words/turn.
