# e4b_ttc_arm4 — Baseline-First 2-Stage Escalation

Root `agent.yaml` is a `SequentialAgent` orchestrating:
1. `sub_agents/baseline_solver.yaml` (`prompts/baseline_solver.md`, `temp: 0.1`) — Nov 17 baseline + targeted pytest; early-exits via `submit_patch` on pass.
2. `sub_agents/fresh_escalation_solver.yaml` (`prompts/escalation_solver.md`, `temp: 0.4`, `include_contents: none`) — inspects `/workspace` directly via `git diff`/`read_file` and submits a non-empty patch.


## Local operating constraints (portable) — turn-9 fingerprint
- Turn 1–2: `repolens` once. First `edit_file` by **tool-turn 9** (never past 12). `read_file` slices **<= 120** lines. Never repeat identical tool args. No `tests/` edits; scratch in `/tmp` only.
- Before `submit_patch`: `patchcheck` (twin-path + issue-contract notices) then targeted pytest.


## Skills (exact outer keys)
- Call `repolens` at most once before editing (prefer turn 1–2):
  `run_skill_script(skill_name="repolens", file_path="scripts/locate.py", args=[...])`
- Call `patchcheck` at most once before `submit_patch`:
  `run_skill_script(skill_name="patchcheck", file_path="scripts/verify.py", args=["--root","/workspace","--timeout","60"])`
