# Overnight Autonomous Research Report (`gemma4-swe`)

**Target Quality Gates:**
- Full `val38` (32 non-heldout tasks) Resolved: **>= 8 / 32 (25.0%)** *(not yet reached; best verified remains **5 / 32 = 15.6%**)*
- Non-empty patches: **>= 85%**
- Avg tool calls: **<= 25**
- `exit=2`: **<= 1**
- 300s timeouts: **<= 3**

## Known Baselines (Read-Only Reference)
- `arm4_3 + e4b_onpolicy_v2` (`thinking=0`): **5 / 32 (15.6%)** (`fastapi_14077`, `fastapi_14297`, `fastapi_14463`, `fastapi_14616`, `rich_3471`), rf_all=53.1%, non_empty=68.8%, avg_tools=34.8, exit=2:3, exit=124:1.
- `arm4_3 + e4b_onpolicy_v3_pruned` (`thinking=0`): **3 / 32 (9.4%)** (`rich_4077`, `rich_3882`, `rich_3067`), rf_all=65.6%, non_empty=78.1%, avg_tools=27.9, exit=2:3, exit=124:2, timeout_300s=5.
- Theoretical union of `v2` and `v3_pruned`: **8 / 32 (25.0%)** with 0% overlap.

## Fixed Tier-2 Diagnostic Slice (10 Tasks: 5 FastAPI + 5 Rich)
`fastapi_14077`, `fastapi_14297`, `rich_3471`, `rich_4077`, `rich_3882`, `rich_3067`, `fastapi_15588`, `fastapi_14306`, `rich_4006`, `rich_3468`
*(Both `onpolicy_v2` and `v3_pruned` score `3/10` on this slice.)*

## Experiment Ledger

| ID | Hypothesis | Tier | Resolved | Right File % | Non-Empty % | Avg Tools | `exit=2` | `exit=124` | 300s TO | Provenance Dir | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `E001` | 0.6/0.4 linear merge (`e4b_v2_v3_merged`) on `arm4_3` | 3 | `3/32` (9.4%) | 62.5% | 87.5% | 32.6 | 3 | 2 | 7 | `candidate_candidate_val38_arm4_3_v2v3merged_c0..c2` | REJECT (bridges `v2`+`v3`, diluted) |
| `E002` | Multi-adapter routing (`v3_pruned` S1 -> `v2` S2) | 2 | `1/10` (10.0%) | 70.0% | 90.0% | 19.2 | 1 | 1 | 0 | `candidate_exp_E002_multiadapter_t2_c0..c1` | REJECT (S1 submitted early, S2 ran 0/10) |
| `E003` | PEFT TIES merge (`0.6 v2 + 0.4 v3_pruned`, density=0.5) | 2 | `0/10` (0.0%) | 80.0% | 100.0% | 17.0 | 1 | 1 | 0 | `candidate_exp_E003_ties_t2_c0..c1` | REJECT (80% rf, 0% solve — sparsification hurt logic) |
| `E004` | Track B: Anti-loop sampling (`freq_pen=0.25`, `temp=0.15`) + surgical prompt fix on `v2` | 2 | `2/10` (20.0%) | 70.0% | 80.0% | 34.2 | 1 | 0 | 0 | `candidate_exp_E004_antiloop_v2_t2_c0..c1` | REJECT (`freq_pen` hurt `edit_file` exact-match) |
| `E005` | Track C: Full-Linear LoRA (MLP+Attn, 111 mixed-pacing traces, `lr=2e-5`) | 2 | `0/10` (0.0%) | 0.0% | 0.0% | 98.5 | 0 | 0 | 0 | `candidate_exp_E005_mlp_mixed_t2_c0..c1` | REJECT (degenerate `run_command`/`read_file` loop) |
| `E006` | Track C2: Attn-only LoRA (`q/k/v/o_proj`, 90 traces: `79 v3_pruned + 5 NIM + 6 fa_short`, `lr=3e-5`) | 2 | `0/10` (0.0%) | 0.0% | 0.0% | 100.0 | 0 | 0 | 0 | `candidate_exp_E006_attn_d90_t2_c0..c1` | REJECT (degenerate `read_file` loop) |
| `E007` | Track E1: `v2` S1 -> `v3_pruned` S2 + Stage-1 `submit_patch` gate + `freq_pen=0.12` | 2 | `1/10` (10.0%) | 60.0% | 80.0% | 36.1 | 1 | 1 | 0 | `candidate_exp_E007_v2_then_v3_t2_c0..c1` | REJECT (`FileEditError=5` from `freq_pen=0.12`) |
| `E008` | Track E1-clean: `v2` S1 -> `v3_pruned` S2 + Stage-1 `submit_patch` gate (no `freq_pen`) | 2 | `2/10` (20.0%) | **90.0%** | **100.0%** | 31.0 | 0 | 1 | 0 | `candidate_exp_E008_v2_clean_then_v3_t2_c0..c1` | PROMOTE to Tier 3 |
| `E008` | Track E1-clean (Tier 3 full `val38`, 32/32) | 3 | `3/32` (9.4%) | 56.2% | 65.6% | 32.0 | 1 | 1 | 0 | `candidate_exp_E008_val32_c0..c2` | REJECT vs `v2` baseline (`5/32`) |
| `E009` | Track E2: `arm4_3 + e4b_onpolicy_v2` with `thinking_budget: 128` | 2 | `1/10` (10.0%) | 70.0% | 90.0% | 24.4 | 1 | 1 | 0 | `candidate_exp_E009_think128_v2_t2_c0..c1` | REJECT (`thinking=0`-trained LoRA needs `thinking=0`) |

## Track D Distillation Output (`experiments/track_d_dev91_distill/`)
- Ran diff-guided NVIDIA NIM teacher rollouts (`nvidia/nemotron-3.5-super-vl-120b-a12b`, `concurrency=2`) across all `64` unsolved `dev91` tasks (`0` overlap with `validation.jsonl` or `clean_heldout.json`).
- Completed `64/64` tasks: `resolved=7/64`, `kept=5` clean SFT traces (`dev91_nim_clean.jsonl`: `fastapi_15589`, `requests_7315`, `fastapi_14258`, `fastapi_12942`, `rich_3905`).

## Key Scientific Findings
1. **Why LoRA Weight Merging (`E001` Linear, `E003` TIES) Failed:** Both preserved localization (`62.5%–80.0%` right-file) and patch emission (`87.5%–100%` non-empty), but averaging or sparsifying LoRA deltas corrupted exact token-level `edit_file` (`old_string`/`new_string`) precision.
2. **Why `frequency_penalty` (`E004`, `E007`) Hurts Code Editing:** Even `0.12` `frequency_penalty` penalizes repeated variable/syntax tokens in `edit_file` `old_string` blocks, spiking `FileEditError` (`4–5` per 10 tasks) and breaking `fastapi_14297`/`rich_3471`.
3. **Why Stage-1 `submit_patch` Gate (`E008`) Improved Reliability Without Beating `v2`:** Removing `frequency_penalty` and gating `submit_patch` in Stage 1 yielded `90.0%` right-file, `100.0%` non-empty, `0` `exit=2`, and `0` 300s timeouts on Tier 2, and eliminated `300s` timeouts on Tier 3 (`0` timeouts), but Stage-1 prompt gating disrupted `onpolicy_v2`'s baseline solve rhythm (`5/32 -> 3/32`).
4. **Why `E005` & `E006` SFT Runs Collapsed into 100-Tool Loops:** Both newly trained LoRAs (`E005` MLP+Attn and `E006` Attn-only) overfitted to repetitive `read_file`/`run_command` loops (`98.5–100.0` avg tools, `0%` edits), indicating `train_lora.py` needs stronger regularization / early stopping or on-policy RL/rejection sampling rather than 3-epoch SFT on mixed-length traces.

## Kaggle Status & Packaged Winning Submission
- **Kaggle `59013644`** (`e4b_ttc_arm4_3_clean59`): still `SubmissionStatus.PENDING` as of `2026-11-28 05:37 EST` (not submitted to Kaggle during this session).
- **Best Verified Submission Packaged (`submission.zip`):** `submissions/e4b_ttc_arm4_3_onpolicy_v2/` (`5 / 32 = 15.6%` on `val38`, `thinking_budget: 0`, `e4b_onpolicy_v2` LoRA, `32M`, 16 files, `adk_submission.validate_directory` = `OK`).
- **Did NOT run `kaggle competitions submit`** — left `submission.zip` verified on disk for manual review.
