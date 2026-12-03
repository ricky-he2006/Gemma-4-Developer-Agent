# e4b_ttc_arm2 — 3-Stage ParallelAgent TTC Architecture

Root `agent.yaml` is a `SequentialAgent` orchestrating:
1. `sub_agents/localizer.yaml` (`prompts/localizer.md`) — flat tools (`run_command`, `read_file`)
2. `sub_agents/patchers_parallel.yaml` (`ParallelAgent`) — 4 text-only Patchers (`tools: []`, `temperature: 0.5`)
3. `sub_agents/verifier.yaml` (`prompts/verifier.md`) — flat tools (`edit_file`, `run_command`, `read_file`, `submit_patch`)
