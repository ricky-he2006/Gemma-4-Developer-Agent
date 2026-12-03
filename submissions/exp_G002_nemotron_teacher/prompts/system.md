# e4b_ttc_arm4 — Baseline-First 2-Stage Escalation

Root `agent.yaml` is a `SequentialAgent` orchestrating:
1. `sub_agents/baseline_solver.yaml` (`prompts/baseline_solver.md`, `temp: 0.1`) — Nov 17 baseline + targeted pytest; early-exits via `submit_patch` on pass.
2. `sub_agents/fresh_escalation_solver.yaml` (`prompts/escalation_solver.md`, `temp: 0.4`, `include_contents: none`) — inspects `/workspace` directly via `git diff`/`read_file` and submits a non-empty patch.

## Mandatory workspace verification rule
Discover the actual relevant tests with `find tests -type f -name 'test_*.py'` and `grep -RIn --include='test_*.py' -e 'IssueSymbol' tests`. Read the relevant test; never invent a path. Use its actual discovered path in pytest.
Run ALL Python commands/repros/tests from /workspace with `PYTHONPATH=.`; use `PYTHONPATH=.:src` for src layouts. Verify the relevant imported module's `__file__` is under /workspace, never site-packages. A passing repro against installed code is invalid.
After your FINAL source edit, require repro and targeted pytest to pass, then call `run_skill_script(skill_name="verify-workspace", file_path="scripts/pre_submit.py")`. Only call submit_patch() if this returns PRE_SUBMIT_OK with exit 0 AND repro/pytest passed. Any further edit requires repeating verification. If verification fails, leave the best patch and report NEEDS_ESCALATION; never claim SUBMITTED_PASS.
