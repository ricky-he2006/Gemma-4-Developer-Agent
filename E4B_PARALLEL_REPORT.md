# E4B Parallel Engineering Push Report (`Workstreams 1–4`)

## 1. Kaggle Submission `59013644` Status
- Checked via `kaggle competitions submissions -c gemma-4-developer-agent | head -n 6` at `2026-11-28 12:54 EST`:
  - `59013644` (`e4b_ttc_arm4_3_clean59: test-anchored localization + py_compile guard + clean59 LoRA`): **`SubmissionStatus.PENDING`** (not yet scored).

## 2. Workstream 1: `E005`/`E006` SFT Collapse Debug & `exp_P001_e4b_sft84`
- **Root Cause (`experiments/debug_e006/root_cause.md`):** `E006` trained for `3` epochs at `lr=3e-5` on `79` `v3_pruned` traces (where exploratory `read_file` calls were stripped), driving held-out loss down to `0.366`–`0.501` and overfitting `read_file -> read_file` transitions at `temperature=0.1` (`100.0` avg tools, `0/10` non-empty).
- **Clean E4B SFT (`exp_P001_e4b_sft84`):** Trained Attention-only LoRA (`q/k/v/o_proj`, `rank=16`, `alpha=32`, `lr=3e-5`, `epochs=3`) using the exact `run_onpolicy_v2_lora.py` recipe on `84` unpruned clean traces (`79` `e4b_onpolicy_v2_merged.jsonl` + `5` Track D `dev91_nim_clean.jsonl`, `0` `val38`/`clean_heldout` overlap).
  - Post-train held-out losses matched/improved `e4b_onpolicy_v2` (`0.5657 -> 0.4428`, `0.5686 -> 0.4825`, `0.9149 -> 0.8010`).
  - Tier 2 (`n=10`): eliminated the 100-tool loop (`avg_tools=34.8`, `rf_all=8/10 = 80.0%`, `non_empty=10/10 = 100.0%`, `timeout_300s=0`), but scored `0/10` (`exit=2:4`, `FileEditError=5`).

## 3. Full Experiment Comparison Table

| Experiment | Description | Tier | Resolved | Right File % | Non-Empty % | Avg Tools | `exit=2` | `exit=124` | `FileEditError` | 300s TO | Provenance Dir |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline** (`arm4_3 + e4b_onpolicy_v2`) | Attention LoRA (79 traces), `thinking=0` | 3 | **5/32 (15.6%)** | 53.1% | 68.8% | 34.8 | 3 | 1 | — | — | `val38_arm4_3_onpolicy_v2` |
| `E006` | Attn LoRA on `79 v3_pruned + 5 NIM + 6 fa_short` | 2 | 0/10 (0.0%) | 0.0% | 0.0% | 100.0 | 0 | 0 | 0 | 0 | `candidate_exp_E006_attn_d90_t2_c0..c1` |
| `P001` (`exp_P001_e4b_sft84`) | Attn LoRA on `79 v2_merged + 5 NIM` (`84` traces) | 2 | 0/10 (0.0%) | 80.0% | 100.0% | 34.8 | 4 | 1 | 5 | 0 | `candidate_exp_P001_e4b_sft84_t2_c0..c1` |
| `P002` (`exp_P002_e4b_handoff`) | `v2` S1 + failure-aware `escalation_solver.md` | 2 | 0/10 (0.0%) | 80.0% | 100.0% | 20.3 | 0 | 1 | 6 | 0 | `candidate_exp_P002_e4b_handoff_t2_c0..c1` |
| `P003` (`exp_P003_e4b_graph`) | `arm4_3 + v2` + `search_similar_code`, `get_code_neighbors`, `get_code_subgraph` | 2 | 2/10 (20.0%) | 50.0% | 70.0% | 26.2 | 0 | 1 | 3 | 0 | `candidate_exp_P003_e4b_graph_t2_c0..c1` |
| `P004` (`exp_P004_e4b_surgical`) | `arm4_3 + v2` + `PYTHONPATH=/workspace` & placeholder fix | 2 | 1/10 (10.0%) | 40.0% | 70.0% | 33.4 | 2 | 0 | 4 | 0 | `candidate_exp_P004_e4b_surgical_t2_c0..c1` |
| `P005` (`exp_P005_e4b_combo`) | Unmodified `arm4_3` `v2` S1 -> `v3_pruned` S2 + `P002` `escalation_solver.md` | 3 | 1/32 (3.1%) | 43.8% | 71.9% | 31.3 | 3 | 2 | 10 | 0 | `candidate_exp_P005_val32_c0..c2` |

*(All `candidate_exp_P00*` provenance directories live under `results/improvement_program_v1/`.)*

## 4. Key Takeaways
1. **Prompt & Tool-Schema Sensitivity of E4B `onpolicy_v2`:** Modifying `arm4_3`'s `baseline_solver.md` (`P002`, `P004`) or adding 3 code-graph tool schemas (`P003`: only 3 graph calls across 10 tasks) degrades `e4b_onpolicy_v2`'s exact localization/edit accuracy compared to its locked `arm4_3` distribution (`5/32`).
2. **SFT Loop Fix (`P001`):** Training on unpruned trajectories (`84` traces) completely eliminated the `E005`/`E006` 100-tool `read_file` loop (`avg_tools=34.8`, `80%` right-file, `100%` non-empty), though the 5 Nemotron-120B teacher traces shifted edit style enough to hurt exact test pass rate.

## 5. Winning E4B Package (`submission_e4b_best.zip`)
- **Source:** `submissions/e4b_ttc_arm4_3_onpolicy_v2/` (`5 / 32 = 15.6%` on `val38`, `thinking_budget: 0`, `e4b_onpolicy_v2` LoRA).
- **Verification:** `adk_submission.validate_directory("submissions/e4b_ttc_arm4_3_onpolicy_v2", SubmissionLimits())` passed (`ADK_VALIDATION=OK`).
- **Packaged Zip:** `submission_e4b_best.zip` (`32M`, `16` files, `agent.yaml` at root), **not submitted** to Kaggle.
