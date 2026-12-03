# CPU Diff: clean59 (0.08 LB) vs arm4_2 (0.05 LB)

Sources: `/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/e4b_ttc_arm4_2_clean59` vs `/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/e4b_ttc_arm4_2` (Kaggle-aligned mirrors: `exp_clean59_kaggle08_local48`, `exp_arm4_2_kaggle05_local48`).

## What made clean59 generalize to 0.08
- **Same prompt/tool architecture as arm4_2** (baseline→escalation SequentialAgent, repro-first gate, 4 flat tools in original package).
- **Only package-level delta vs arm4_2:** `adapter: e4b_clean59_v1` on both sub-agents (LoRA). Prompts/`agent.yaml`/`eval_config` in the original dirs are otherwise identical.
- **Local panels (known):** clean59 **0/32 + 4/16 = 4/48** ↔ public **0.08**; arm4_2 **3/32 + 3/16 = 6/48** ↔ public **0.05**.
- **Preserve for generalization:** clean59's **ext16 4/16** solve set and the core prompt/repro-first/submit contract — not arm4_2's higher val32/local /48 ranking.

## Kaggle-aligned mirror deltas (`*_local48`)
| Knob | clean59 kaggle08 | arm4_2 kaggle05 |
|---|---|---|
| budgets | 24/24/3.0min/30s | 24/24/3.0min/30s |
| baseline temperature | 0.0 | 0.1 |
| tools | 4 (no write_file/get_status) | 4 |
| adapter | e4b_clean59_v1 | none |

## Original dir deltas (`e4b_ttc_arm4_2_clean59` vs `e4b_ttc_arm4_2`)
| Knob | clean59 | arm4_2 |
|---|---|---|
| adapter | **e4b_clean59_v1** | none |
| prompts | identical | identical |
| sampling | T=0.1 / esc T=0.4 / 4096 / no thoughts | same |
| eval (repo original) | 60/100/5.0/120 | same |

Generated: 2026-12-02T13:22:29.452713+00:00
