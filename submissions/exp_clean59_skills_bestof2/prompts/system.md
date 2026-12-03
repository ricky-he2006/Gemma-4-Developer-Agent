# e4b_ttc_arm4 — Baseline-First 2-Stage Escalation

Root `agent.yaml` is a `SequentialAgent` orchestrating:
1. `sub_agents/baseline_solver.yaml` (`prompts/baseline_solver.md`, `temp: 0.1`) — Nov 17 baseline + targeted pytest; early-exits via `submit_patch` on pass.
2. `sub_agents/fresh_escalation_solver.yaml` (`prompts/escalation_solver.md`, `temp: 0.4`, `include_contents: none`) — inspects `/workspace` directly via `git diff`/`read_file` and submits a non-empty patch.


## Local operating constraints (portable)
- Cap every `read_file` slice to <= 120 lines around `git grep -n` matches (stay under ADK ~14k-token compaction).
- Commit a best-effort source edit by tool call 12; never modify `tests/`; place scratch scripts in `/tmp` only.
- Before `submit_patch`, run `git status --short && git diff` and targeted `timeout 90 pytest <test_file> -x -q`.


## Skills (exact outer keys)
- Call `repolens` at most once before editing:
  `run_skill_script(skill_name="repolens", file_path="scripts/locate.py", args=[...])`
- Call `patchcheck` at most once before `submit_patch`:
  `run_skill_script(skill_name="patchcheck", file_path="scripts/verify.py", args=["--root","/workspace","--timeout","60"])`
