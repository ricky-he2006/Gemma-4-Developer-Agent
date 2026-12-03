# e4b_ttc_arm4 — Baseline-First 2-Stage Escalation

Root `agent.yaml` is a `SequentialAgent` orchestrating:
1. `sub_agents/baseline_solver.yaml` (`prompts/baseline_solver.md`, `temp: 0.1`) — Nov 17 baseline + targeted pytest; early-exits via `submit_patch` on pass.
2. `sub_agents/fresh_escalation_solver.yaml` (`prompts/escalation_solver.md`, `temp: 0.4`, `include_contents: none`) — inspects `/workspace` directly via `git diff`/`read_file` and submits a non-empty patch.


Use `read_file` slices of at most 120 lines to stay under ADK's 14,336-token compaction threshold; keep scratch scripts under `/tmp` only.
