# E4B Controlled Fix Push Report (`F001`–`F003`)

**Baseline Reference:** `submissions/e4b_ttc_arm4_3_onpolicy_v2/` (`arm4_3 + e4b_onpolicy_v2`, `thinking_budget: 0`):
- Full `val38` (`n=32`): **`5 / 32 (15.6%)`** (`fastapi_14077`, `fastapi_14297`, `fastapi_14463`, `fastapi_14616`, `rich_3471`)
- Fixed Tier-2 10-task slice (`5` FastAPI + `5` Rich): **`3 / 10 (30.0%)`** (`fastapi_14077`, `fastapi_14297`, `rich_3471`)

---

## 1. Tiered Funnel Results (`F001`–`F003` vs. Baseline)

| Candidate | Hypothesis | Tier | Resolved | Right File (All) | Non-Empty % | Avg Tools | `exit=2` | `exit=124` | `FileEditError` | 300s TO | Provenance Dir (`results/improvement_program_v1/`) | Funnel Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Baseline** (`arm4_3 + e4b_onpolicy_v2`) | 79-trace Attn LoRA, unmodified `arm4_3` | 3 | **5/32 (15.6%)** *(3/10 T2)* | 53.1% | 68.8% | 34.8 | 3 | 1 | — | — | `val38_arm4_3_onpolicy_v2` (`candidate_val38_arm4_3_v2_*`) | **Retained Winner** |
| **`F001`** (`exp_F001_skill_verify`) | ADK `skills/verify-and-edit` + `verify_patch.py` | 1 | 0/1 (0.0%) | — | 0.0% | 54.0 | 0 | 0 | — | 1 | `candidate_exp_F001_skill_verify_t1_20261128T210029Z_0b6d7d99` | — |
| **`F001`** (`exp_F001_skill_verify`) | ADK `skills/verify-and-edit` + `verify_patch.py` | 2 | 0/10 (0.0%) | **80.0%** | **100.0%** | 27.4 | 2 | 0 | 3 | 0 | `candidate_exp_F001_skill_verify_t2_c0..c1` (`6d554945`, `4c149846`) | **Stop at Tier 2** (`< 3/10`) |
| **`F002`** (`exp_F002_state_anchor`) | 1-line `STATE:` anchor after edit/test | 2 | 2/10 (20.0%) (`rich_4077`, `fastapi_14077`) | 70.0% | 90.0% | 28.1 | 2 | 1 | 3 | 0 | `candidate_exp_F002_state_anchor_t2_c0..c1` (`55b016cb`, `1bd42485`) | **Stop at Tier 2** (`< 3/10`) |
| **`F003`** (`exp_F003_onpolicy_v4`) | Clean `0-FEE, 0-SyntaxError` SFT (`38` traces, `2` ep, `lr=2e-5`) | 2 | 1/10 (10.0%) (`fastapi_14077`) | 60.0% | 80.0% | **18.1** | **0** | 1 | **2** | 0 | `candidate_exp_F003_onpolicy_v4_t2_c0..c1` (`bf4b8db5`, `ecf8415a`) | **Stop at Tier 2** (`< 3/10`) |

---

## 2. Track Details & Findings
1. **Track 1 (`F001`, `submissions/exp_F001_skill_verify/`):**
   - `adk_submission.validate_directory` passed (`F001_VALID=OK`) with `skills/verify-and-edit/SKILL.md` and `scripts/verify_patch.py`.
   - Lifted localization (`80.0%` right-file) and patch emission (`100.0%` non-empty) with `0` 300s timeouts on Tier 2, but `e4b_onpolicy_v2` was not trained on `run_skill_script` and never called it on Tier 1, scoring `0/10` on Tier 2.
2. **Track 2 (`F002`, `submissions/exp_F002_state_anchor/`):**
   - Adding only the 1-line `STATE:` anchor (`F002_VALID=OK`) unlocked `rich_4077` alongside `fastapi_14077` (`2/10 = 20.0%`), cut `avg_tools` (`34.8 -> 28.1`), hit `90.0%` non-empty, and `0` 300s timeouts, but missed `fastapi_14297` and `rich_3471`.
3. **Track 3 (`F003`, `adapters/exp_F003_e4b_onpolicy_v4/`):**
   - `task-2349` (`arm4_3 + e4b_onpolicy_v2` on `dev91`) completed `91/91`: `9/91 (9.9%)` overall, `4/64 (6.2%)` unseen `dev91`, yielding `3` clean unseen `dev91` SFT traces (`rich_3905`, `rich_3006`, `requests_7315`).
   - Filtering `e4b_onpolicy_v2_merged.jsonl` + `3` new unseen `dev91` wins for `0` `FileEditError` and `0` `SyntaxError` yielded **`38` clean traces** (`malformed=0`, `val38_overlap=0`).
   - Training Attention-only LoRA (`rank=16`, `lr=2e-5`, `epochs=2`) cleanly eliminated loops (`avg_tools=18.1`, `exit=2:0`, `FileEditError:2`, `timeout_300s:0`), but `38` traces (`16` gradient steps) was slightly under-powered compared to `79` traces (`1/10` vs `3/10` on Tier 2).
4. **Track 4 (Combo & Challenger Gate):**
   - Since none of `F001` (`0/10`), `F002` (`2/10`), or `F003` (`1/10`) matched or beat the `3/10` (`5/32`) baseline on Tier 2, no `exp_F004_combo` Tier-3 run or `submission_e4b_challenger.zip` was created. `submission.zip` and `submission_e4b_best.zip` remain untouched.

---

## 3. Kaggle Submission `59013644` Status
- Checked via `kaggle competitions submissions -c gemma-4-developer-agent | head -n 5` at `2026-11-28 17:33 EST`:
  - `59013644` (`e4b_ttc_arm4_3_clean59`): **`SubmissionStatus.PENDING`** (not submitted during this push).
