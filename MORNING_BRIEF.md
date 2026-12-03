# Morning Brief — 2026-11-30 17:13 UTC

## Kaggle submission (user-ordered)
- Local artifact: `submission_e4b_challenger.zip`
- sha256: `4d7c43c6c2bd6a298f5754e27c0238bb7fc34bb108d099a7c7ac6983bfd564c6`
- Candidate: bounded G001 (`exp_G001_e4b_sft82_kaggle`, 24/24/3min/30s) = **7/48**
- Uploaded as required filename `submission.zip` via `/tmp` copy; **repo `submission.zip` untouched**
- Kaggle ref: **59165460** @ `2026-11-30 15:59:42.840000` — status **PENDING** (still pending at brief time)
- Message includes sha256 prefix `4d7c43c6`
- No further auto-uploads. G003/G004 did not beat 7/48.

## Comparison table

| Candidate | val32 | ext16 | Combined /48 | Right File % | Non-Empty % | Avg Tools | Mean Sec/Task | Gate Status | Solved IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| G001 (challenger) | 3/32 | 4/16 | 7/48 | 59.4% | 81.2% | 15.7 | — | ADK_OK + Δlogit=0.375; Kaggle ref 59165460 PENDING | rich_4077, fastapi_14077, rich_3067 |
| onpolicy_v2 (bounded) | 2/32 | 3/16 | 5/48 | 50.0% | 71.9% | 18.1 | — | ADK_OK | fastapi_14616, rich_3067 |
| G002_rft_v2b | 0/32 | 3/16 | 3/48 | 25.0% | 43.8% | 19.4 | — | ADK_OK | — |
| G003_crossrepo_rft (final/22) | 2/32 | 3/16 | 5/48 | 53.1% | 68.8% | 20.0 | — | ADK_OK + Δlogit=0.5625; no promote (5/48 < 7/48) | rich_4077, fastapi_14077 |
| G003 ckpt-16 (0.75x) | 0/32 | — | 0/48* | 40.6% | 62.5% | 20.1 | — | val32 only; worse than final | — |
| G004_tight_dual (G001→clean→onpolicy) | 2/32 | 4/16 | 6/48 | 56.2% | 75.0% | 15.4 | — | ADK_OK + max|Δlogit|=0.6875; no promote (val32 2<3; 6/48≤7/48) | fastapi_14297, fastapi_14077 |

## Decision
- **Best local combined under Kaggle budgets: G001 at 7/48** (also the submitted challenger).
- G003 final 2/32+3/16=5/48; ckpt-16 0/32 — no promote.
- G004 dual 2/32+4/16=6/48 — matches ext16 of G001 but loses on val32; no promote / no overwrite of challenger zip.
- Challenger sha256 confirmed: `4d7c43c6c2bd6a298f5754e27c0238bb7fc34bb108d099a7c7ac6983bfd564c6`

## Safety
- Protected assets fingerprints unchanged.
- No additional Kaggle submits after the single user-ordered G001 upload.


## 2026-11-30T19:43:16Z — scorecard schema audit + 120h projection

CPU-only scorecard schema audit (GPU jobs untouched).

| Candidate | Local | Mean Sec/Task | 120h proj | Flag | Kaggle |
|---|---:|---:|---:|---|---|
| G001 sft82 (submitted challenger) | 7/48 | 126.8 | 4.23h | **SAFE** | PENDING (ref 59165460) |
| G001 budget_28 (local promote) | 8/48 | 152.6 | 5.09h | **SAFE** | not submitted |
| e4b_ttc_arm4_3_onpolicy_v2 | 5/48 | 123.5 | 4.12h | **SAFE** | 0.01 |
| e4b_ttc_arm4_2_clean59 | 0/12 | 109.5 | 3.65h | **SAFE** | 0.08 |
| e4b_ttc_arm4_2 | 0/0 | — | —h | **NO_DATA** | 0.05 |

- Full cards + JSON under `experiments/scorecards/`.
- Complementarity: `experiments/scorecards/COMPLEMENTARITY.md`.
- Auto-update poller running for clean59 + arm4_2 → scorecards + MORNING_BRIEF on completion.
- All completed candidates currently **SAFE** on 120-task serial projection (<9.5h).


## 2026-11-30T20:19:47Z — scorecard auto-update `e4b_ttc_arm4_2_clean59`

- Candidate: `e4b_ttc_arm4_2_clean59`
- Local: val32 **0/32** | ext16 **4/16** | Total **4/48**
- RF 68.8% | NE 95.8% | FEE 14 | Timeout/Exit≠0 21 | Avg tools 13.0
- Mean Sec/Task 131.6 → **120-task serial 4.39h (SAFE)**
- Kaggle public: **0.08** | Expected: **0.08 (matches observed public)**
- Solved val32: —
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/e4b_ttc_arm4_2_clean59.md`


## 2026-11-30T20:19:58Z — scorecard auto-update `e4b_ttc_arm4_2_clean59`

- Candidate: `e4b_ttc_arm4_2_clean59`
- Local: val32 **0/32** | ext16 **4/16** | Total **4/48**
- RF 68.8% | NE 95.8% | FEE 14 | Timeout/Exit≠0 44 | Avg tools 13.0
- Mean Sec/Task 131.6 → **120-task serial 4.39h (SAFE)**
- Kaggle public: **0.08** | Expected: **0.08 (matches observed public)**
- Solved val32: —
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/e4b_ttc_arm4_2_clean59.md`


## 2026-11-30T21:04:49Z — scorecard auto-update `e4b_ttc_arm4_2`

- Candidate: `e4b_ttc_arm4_2`
- Local: val32 **3/32** | ext16 **3/16** | Total **6/48**
- RF 65.6% | NE 89.6% | FEE 15 | Timeout/Exit≠0 17 | Avg tools 13.1
- Mean Sec/Task 100.2 → **120-task serial 3.34h (SAFE)**
- Kaggle public: **0.05** | Expected: **0.05 (matches observed public)**
- Solved val32: fastapi_14360, fastapi_14616, fastapi_14077
- Solved ext16: pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/e4b_ttc_arm4_2.md`


## 2026-11-30T21:04:58Z — scorecard auto-update `e4b_ttc_arm4_2`

- Candidate: `e4b_ttc_arm4_2`
- Local: val32 **3/32** | ext16 **3/16** | Total **6/48**
- RF 65.6% | NE 89.6% | FEE 15 | Timeout/Exit≠0 42 | Avg tools 13.1
- Mean Sec/Task 100.2 → **120-task serial 3.34h (SAFE)**
- Kaggle public: **0.05** | Expected: **0.05 (matches observed public)**
- Solved val32: fastapi_14360, fastapi_14616, fastapi_14077
- Solved ext16: pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/e4b_ttc_arm4_2.md`

## 2026-11-30T21:16:32Z — local panels split (val32 ≠ ext16 ≠ Kaggle)

| Candidate | val32 (fastapi/rich) | ext16 (SWE-smith) | Total /48 | Kaggle | Expected |
|---|---:|---:|---:|---|---|
| e4b_ttc_arm4_2 | **3/32** | **3/16** | **6/48** | **0.05** | 0.05 (observed); refresh after /48 |
| e4b_ttc_arm4_2_clean59 | **0/32** | **4/16** | **4/48** | **0.08** | 0.08 (observed); refresh after /48 |
| e4b_ttc_arm4_3_onpolicy_v2 | **2/32** | **3/16** | **5/48** | **0.01** | 0.01 (matches bounded 5/48) |
| G001 sft82 (submitted challenger) | **3/32** | **4/16** | **7/48** | **PENDING (ref 59165460)** | ~0.05–0.08 (guess vs onpolicy 0.01 / clean59 0.08) |
| G001 budget_28 (local promote) | **4/32** | **4/16** | **8/48** | **not submitted** | ≥ G001 PENDING (~0.05–0.08+) |

- val32 and ext16 are disjoint panels; Kaggle public is a third hidden set.
- clean59: 0/32 + 4/16 = 4/48 ↔ public 0.08
- arm4_2: 3/32 + 3/16 = 6/48 ↔ public 0.05
- G001 submitted: 3/32 + 4/16 = 7/48 ↔ PENDING 59165460


## 2026-11-30T22:43:56Z — portable ladder `exp_G001_b35_6tools_t02`

- Candidate: `exp_G001_b35_6tools_t02`
- Local: val32 **0/32** | ext16 **4/16** | Total **4/48**
- RF 56.2% | NE 87.5% | FEE 17 | Timeout/Exit≠0 18 | Avg tools 13.2
- Mean Sec/Task 190.7 → **120-task serial 6.36h (SAFE)**
- Kaggle public: **— (local portable ladder)** | Expected: **—**
- Solved val32: —
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_G001_b35_6tools_t02.md`
- val32 **0/32** | ext16 **4/16** | total **4/48**
- FEE=17 | 120h **SAFE** (6.3557721414499815h)
- activation {"rows": [{"adapter": "exp_G001_e4b_sft82", "max_abs_delta": 0.25, "passed": true}], "max_abs_delta_logit": 0.25, "activation_passed": true}


## 2026-12-01T00:00:54Z — portable ladder `exp_G001_b35_6tools_calibrated`

- Candidate: `exp_G001_b35_6tools_calibrated`
- Local: val32 **3/32** | ext16 **3/16** | Total **6/48**
- RF 59.4% | NE 87.5% | FEE 20 | Timeout/Exit≠0 22 | Avg tools 14.0
- Mean Sec/Task 209.0 → **120-task serial 6.97h (SAFE)**
- Kaggle public: **— (local portable ladder)** | Expected: **—**
- Solved val32: fastapi_14616, fastapi_9555, fastapi_14077
- Solved ext16: pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_G001_b35_6tools_calibrated.md`
- val32 **3/32** | ext16 **3/16** | total **6/48**
- FEE=20 | 120h **SAFE** (6.968135776950254h)
- activation {"rows": [{"adapter": "exp_G001_e4b_sft82", "max_abs_delta": 0.375, "passed": true}], "max_abs_delta_logit": 0.375, "activation_passed": true}


## 2026-12-01T01:05:33Z — portable ladder `exp_clean59_b35_6tools_calibrated`

- Candidate: `exp_clean59_b35_6tools_calibrated`
- Local: val32 **1/32** | ext16 **4/16** | Total **5/48**
- RF 68.8% | NE 85.4% | FEE 20 | Timeout/Exit≠0 15 | Avg tools 14.1
- Mean Sec/Task 181.5 → **120-task serial 6.05h (SAFE)**
- Kaggle public: **— (local portable ladder)** | Expected: **—**
- Solved val32: fastapi_14077
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_b35_6tools_calibrated.md`
- val32 **1/32** | ext16 **4/16** | total **5/48**
- FEE=20 | 120h **SAFE** (6.049914563198884h)
- activation {"activation_passed": true, "max_abs_delta_logit": null, "note": "base"}


## 2026-12-01T02:10:49Z — portable ladder `exp_clean59_skills_repolens_patchcheck`

- Candidate: `exp_clean59_skills_repolens_patchcheck`
- Local: val32 **4/32** | ext16 **4/16** | Total **8/48**
- RF 71.9% | NE 93.8% | FEE 22 | Timeout/Exit≠0 12 | Avg tools 13.9
- Mean Sec/Task 179.7 → **120-task serial 5.99h (SAFE)**
- Kaggle public: **— (local portable ladder)** | Expected: **—**
- Solved val32: fastapi_14463, fastapi_14360, rich_3278, fastapi_14077
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__d07lvn63, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_skills_repolens_patchcheck.md`
- val32 **4/32** | ext16 **4/16** | total **8/48**
- FEE=22 | 120h **SAFE** (5.990876092844539h)
- activation {"activation_passed": true, "max_abs_delta_logit": null, "note": "base"}


## 2026-12-01T03:35:39Z — portable ladder `exp_hybrid_g001_clean59_reviewer`

- Candidate: `exp_hybrid_g001_clean59_reviewer`
- Local: val32 **3/32** | ext16 **4/16** | Total **7/48**
- RF 62.5% | NE 91.7% | FEE 18 | Timeout/Exit≠0 25 | Avg tools 14.8
- Mean Sec/Task 223.7 → **120-task serial 7.46h (SAFE)**
- Kaggle public: **— (local portable ladder)** | Expected: **—**
- Solved val32: fastapi_14463, fastapi_14616, fastapi_14077
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_hybrid_g001_clean59_reviewer.md`
- val32 **3/32** | ext16 **4/16** | total **7/48**
- FEE=18 | 120h **SAFE** (7.457608329421944h)
- activation {"rows": [{"adapter": "exp_G001_e4b_sft82", "max_abs_delta": 0.25, "passed": true}], "max_abs_delta_logit": 0.25, "activation_passed": true}


## 2026-12-01T03:35:40Z — portable b35 ladder finished

- step1 t02: **4/48** (0+4) FEE=17 SAFE
- step2 calibrated: **6/48** (3+3) FEE=20 SAFE
- step3 clean59 no-LoRA: **5/48** (1+4) SAFE
- step4 skills: **8/48** (4+4) SAFE
- step5 hybrid: **7/48** (3+4) SAFE
- All changes submission-portable; no host harness patches; no Kaggle upload.


## 2026-12-01T13:34:28Z — BANKED Step4 No-LoRA 8/48 challenger

- Packaged `submission_e4b_challenger.zip` from `submissions/exp_clean59_skills_repolens_patchcheck/`
- Local **4/32 + 4/16 = 8/48** | FileEditError **22** | Mean Sec/Task **179.7** | 120h **5.99h (SAFE)**
- sha256=`ba0ba4c6b1349937f1eb29cad9baa10c7a738acc5a82f093494aeaec98223ff4`
- ADK_VALIDATION=OK; no LoRA; **not uploaded** to Kaggle
- `submission.zip` / `submission_e4b_best.zip` untouched


## 2026-12-01T14:46:38Z — `exp_clean59_skills_v2_lowfee` local /48

- Candidate: `exp_clean59_skills_v2_lowfee`
- Local: val32 **2/32** | ext16 **3/16** | Total **5/48**
- RF 59.4% | NE 89.6% | FEE 23 | Timeout/Exit≠0 15 | Avg tools 15.4
- Mean Sec/Task 187.7 → **120-task serial 6.26h (SAFE)**
- Kaggle public: **— (local; banked challenger lineage)** | Expected: **aim beat Step4 FEE while keeping >=8/48**
- Solved val32: fastapi_14463, fastapi_14077
- Solved ext16: pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_skills_v2_lowfee.md`
- Step4 FEE baseline: **22**
- Kept banked Step4 challenger: **8/48** FEE 22; v2 got **2/32+3/16=5/48** FEE=23 flag=SAFE (no overwrite)
- No Kaggle upload executed.


## 2026-12-01T14:52:44Z — Kaggle upload (user-authorized)

- Candidate: `exp_clean59_skills_repolens_patchcheck` (No-LoRA **8/48**, FEE 22, 5.99h SAFE)
- sha256 verified: `ba0ba4c6b1349937f1eb29cad9baa10c7a738acc5a82f093494aeaec98223ff4`
- Staged via `/tmp/submission.zip` only; **repo `submission.zip` / `submission_e4b_best.zip` untouched**
- Kaggle ref: **59211382** @ `2026-12-01 14:52:36.053000` — status **PENDING**
- Message: `exp_clean59_skills_repolens_patchcheck no-LoRA 8/48 SAFE [ba0ba4c6]`
- Note after submit: **0 submissions remaining today**
- Prior G001 ref 59165460 now shows COMPLETE publicScore **0.03**


## 2026-12-01T15:14:39Z — Phase1 Kaggle re-submit attempt

- sha256 verified OK: `ba0ba4c6b1349937f1eb29cad9baa10c7a738acc5a82f093494aeaec98223ff4`
- Staged `/tmp/submission.zip`; Kaggle CLI returned **400 Bad Request** (CreateSubmission)
- Existing queue entry already present: ref **59211382** @ `2026-12-01 14:52:36.053000` PENDING — same candidate/message `[ba0ba4c6]`
- Interpretation: daily quota already used by 59211382; no new Ref created
- Repo `submission.zip` / `submission_e4b_best.zip` / Step4 dir untouched


## 2026-12-01T15:16:18Z — Phase1 banked Step4 re-submit attempt (today's slot)

- sha256 verified OK: `ba0ba4c6b1349937f1eb29cad9baa10c7a738acc5a82f093494aeaec98223ff4`
- Staged `cp -f submission_e4b_challenger.zip /tmp/submission.zip`; Kaggle CLI **400 CreateSubmission** (daily quota)
- Today's queue entry already holding the slot: Ref **59211382** @ `2026-12-01 14:52:36.053000` — status **PENDING**
- Message: `exp_clean59_skills_repolens_patchcheck no-LoRA 8/48 SAFE [ba0ba4c6]`
- Repo `submission.zip` / `submission_e4b_best.zip` / control dir / adapters untouched
- Phase2: launching 4 no-LoRA skills ablations (no auto-upload)


## 2026-12-01T16:15:53Z — ablation `exp_clean59_skills_b28`

- Candidate: `exp_clean59_skills_b28`
- Local: val32 **1/32** | ext16 **4/16** | Total **5/48**
- RF 62.5% | NE 83.3% | FEE 20 | Timeout/Exit≠0 26 | Avg tools 12.5
- Mean Sec/Task 166.7 → **120-task serial 5.56h (SAFE)**
- Kaggle public: **— (local ablation; no auto-upload)** | Expected: **—**
- Solved val32: fastapi_14463
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_skills_b28.md`


## 2026-12-01T17:19:52Z — ablation `exp_clean59_skills_t02`

- Candidate: `exp_clean59_skills_t02`
- Local: val32 **2/32** | ext16 **3/16** | Total **5/48**
- RF 65.6% | NE 89.6% | FEE 22 | Timeout/Exit≠0 19 | Avg tools 14.4
- Mean Sec/Task 177.3 → **120-task serial 5.91h (SAFE)**
- Kaggle public: **— (local ablation; no auto-upload)** | Expected: **—**
- Solved val32: fastapi_14463, fastapi_14077
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_skills_t02.md`


## 2026-12-01T18:20:16Z — ablation `exp_clean59_skills_repolens_tests`

- Candidate: `exp_clean59_skills_repolens_tests`
- Local: val32 **1/32** | ext16 **4/16** | Total **5/48**
- RF 65.6% | NE 91.7% | FEE 20 | Timeout/Exit≠0 10 | Avg tools 14.5
- Mean Sec/Task 174.1 → **120-task serial 5.80h (SAFE)**
- Kaggle public: **— (local ablation; no auto-upload)** | Expected: **—**
- Solved val32: fastapi_14463
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_skills_repolens_tests.md`


## 2026-12-01T18:26:11Z — ablation `exp_clean59_skills_auditor`

- Candidate: `exp_clean59_skills_auditor`
- Local: val32 **0/32** | ext16 **0/16** | Total **0/48**
- RF 0.0% | NE 0.0% | FEE 0 | Timeout/Exit≠0 0 | Avg tools 0.0
- Mean Sec/Task — → **120-task serial —h (NO_DATA)**
- Kaggle public: **— (local ablation; no auto-upload)** | Expected: **—**
- Solved val32: —
- Solved ext16: —
- Scorecard: `experiments/scorecards/exp_clean59_skills_auditor.md`


## 2026-12-01T18:26:11Z — skills ablations comparison

| Candidate | val32 | ext16 | Total /48 | FEE | Mean Sec | 120h | Flag |
|---|---:|---:|---:|---:|---:|---:|---|
| `exp_clean59_skills_repolens_patchcheck` | 4/32 | 4/16 | **8/48** | 22 | 179.7 | 5.99h | SAFE |
| `exp_clean59_skills_b28` | 1/32 | 4/16 | **5/48** | 20 | 166.7 | 5.56h | SAFE |
| `exp_clean59_skills_t02` | 2/32 | 3/16 | **5/48** | 22 | 177.3 | 5.91h | SAFE |
| `exp_clean59_skills_repolens_tests` | 1/32 | 4/16 | **5/48** | 20 | 174.1 | 5.80h | SAFE |
| `exp_clean59_skills_auditor` | 0/32 | 0/16 | **0/48** | 0 | — | None | NO_DATA |

- Best: `exp_clean59_skills_repolens_patchcheck` 8/48 FEE=22; promoted=False


## 2026-12-01T20:18:32Z — ablation `exp_clean59_skills_auditor`

- Candidate: `exp_clean59_skills_auditor`
- Local: val32 **0/64** | ext16 **3/16** | Total **3/80**
- RF 35.9% | NE 57.5% | FEE 21 | Timeout/Exit≠0 17 | Avg tools 10.0
- Mean Sec/Task 190.2 → **120-task serial 6.34h (SAFE)**
- Kaggle public: **— (local ablation; no auto-upload)** | Expected: **—**
- Solved val32: —
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__d07lvn63, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_skills_auditor.md`


## 2026-12-01T20:18:32Z — skills ablations comparison (Test D re-run)

| Candidate | val32 | ext16 | Total /48 | FEE | Mean Sec | 120h | Flag |
|---|---:|---:|---:|---:|---:|---:|---|
| `exp_clean59_skills_repolens_patchcheck` | 4/32 | 4/16 | **8/48** | 22 | 179.7 | 5.99h | SAFE |
| `exp_clean59_skills_b28` | 1/32 | 4/16 | **5/48** | 20 | 166.7 | 5.56h | SAFE |
| `exp_clean59_skills_t02` | 2/32 | 3/16 | **5/48** | 22 | 177.3 | 5.91h | SAFE |
| `exp_clean59_skills_repolens_tests` | 1/32 | 4/16 | **5/48** | 20 | 174.1 | 5.80h | SAFE |
| `exp_clean59_skills_auditor` | 0/32 | 3/16 | **3/48** | 21 | 190.2 | 6.34h | SAFE |

- Best: `exp_clean59_skills_repolens_patchcheck` 8/48 FEE=22; promoted=False
- Test D note: first pass crashed on `adapter: none` (ADK AdapterNotFoundError); re-ran with adapter key omitted (true no-LoRA).


## 2026-12-01T20:35:57Z — Phase2 skills ablations complete (no promote)

### Results vs Step4 control (`8/48`, FEE=22, SAFE)
| Candidate | val32 | ext16 | Total /48 | FEE | Mean Sec | 120h | Flag |
|---|---:|---:|---:|---:|---:|---:|---|
| `exp_clean59_skills_repolens_patchcheck` (Step4 control) | 4/32 | 4/16 | **8/48** | 22 | 179.7 | 5.99h | SAFE |
| `exp_clean59_skills_b28` (TEST A tighter pacing) | 1/32 | 4/16 | **5/48** | 20 | 166.7 | 5.56h | SAFE |
| `exp_clean59_skills_t02` (TEST B T=0.2) | 2/32 | 3/16 | **5/48** | 22 | 177.3 | 5.91h | SAFE |
| `exp_clean59_skills_repolens_tests` (TEST C test assertions) | 1/32 | 4/16 | **5/48** | 20 | 174.1 | 5.80h | SAFE |
| `exp_clean59_skills_auditor` (TEST D patch_auditor) | 0/32 | 3/16 | **3/48** | 21 | 190.2 | 6.34h | SAFE |

- **Promotion gate:** none passed (need ≥9/48 with ext16≥4, or 8/48 with FEE<22 + ext16≥4). Best remains Step4.
- `submission_e4b_challenger.zip` unchanged sha256=`ba0ba4c6b1349937f1eb29cad9baa10c7a738acc5a82f093494aeaec98223ff4`
- No auto Kaggle upload.
- Control `submissions/exp_clean59_skills_repolens_patchcheck/` tree sha untouched; repo `submission.zip` / `submission_e4b_best.zip` / adapters untouched.
- TEST D note: first pass crashed (`adapter: none` → AdapterNotFoundError); re-ran with adapter key omitted (true no-LoRA E4B) → **0/32+3/16=3/48**.

### Phase1 slot
- Today's Kaggle slot: Ref **59211382** PENDING (`ba0ba4c6`); re-submit attempts returned 400 quota.


## 2026-12-02T01:10:27Z — overnight `exp_clean59_skills_v3_repro_stop`

- Candidate: `exp_clean59_skills_v3_repro_stop`
- Local: val32 **2/32** | ext16 **1/16** | Total **3/48**
- RF 59.4% | NE 95.8% | FEE 22 | Timeout/Exit≠0 13 | Avg tools 15.0
- Mean Sec/Task 187.5 → **120-task serial 6.25h (SAFE)**
- Kaggle public: **— (local overnight; no upload)** | Expected: **—**
- Solved val32: fastapi_14463, fastapi_14077
- Solved ext16: pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_skills_v3_repro_stop.md`


## 2026-12-02T02:31:50Z — 7checks overnight queued (waiting for EXP2)

- Prior overnight EXP2 still owns GPU; 7checks runner polling every 60s (no interrupt).
- Packages: `exp_clean59_skills_7checks` → `..._smartlocate` → `..._b40`.
- Skills-only upgrades; Step4 prompts/agent/sampling frozen; no LoRA / no Kaggle.


## 2026-12-02T02:33:37Z — overnight `exp_clean59_skills_bestof2`

- Candidate: `exp_clean59_skills_bestof2`
- Local: val32 **2/32** | ext16 **2/16** | Total **4/48**
- RF 46.9% | NE 81.2% | FEE 24 | Timeout/Exit≠0 20 | Avg tools 25.4
- Mean Sec/Task 261.0 → **120-task serial 8.70h (SAFE)**
- Kaggle public: **— (local overnight; no upload)** | Expected: **—**
- Solved val32: fastapi_14463, fastapi_14077
- Solved ext16: pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_skills_bestof2.md`


## 2026-12-02T02:33:37Z — overnight EXP3 skipped

- EXP1=3/48 SAFE; EXP2=4/48 SAFE — combine gate not met


## 2026-12-02T02:33:37Z — overnight skills experiments comparison

| Candidate | val32 | ext16 | Total /48 | FEE | Mean Sec | 120h | Flag |
|---|---:|---:|---:|---:|---:|---:|---|
| `exp_clean59_skills_repolens_patchcheck` | 4/32 | 4/16 | **8/48** | 22 | 179.7 | 5.99h | SAFE |
| `exp_clean59_skills_v3_repro_stop` | 2/32 | 1/16 | **3/48** | 22 | 187.5 | 6.25h | SAFE |
| `exp_clean59_skills_bestof2` | 2/32 | 2/16 | **4/48** | 24 | 261.0 | 8.70h | SAFE |

- Best: `exp_clean59_skills_repolens_patchcheck` 8/48 FEE=22; promoted=False
- Gate: promote only if >=9/48 with ext16>=4 and SAFE<=9.5h; no Kaggle upload


## 2026-12-02T03:42:45Z — 7checks `exp_clean59_skills_7checks`

- Candidate: `exp_clean59_skills_7checks`
- Local: val32 **3/32** | ext16 **4/16** | Total **7/48**
- RF 68.8% | NE 91.7% | FEE 18 | Timeout/Exit≠0 14 | Avg tools 14.4
- Mean Sec/Task 180.0 → **120-task serial 6.00h (SAFE)**
- Kaggle public: **— (local 7checks overnight; no upload)** | Expected: **—**
- Solved val32: fastapi_14463, fastapi_9555, fastapi_14077
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_skills_7checks.md`


## 2026-12-02T04:51:59Z — 7checks `exp_clean59_skills_7checks_smartlocate`

- Candidate: `exp_clean59_skills_7checks_smartlocate`
- Local: val32 **3/32** | ext16 **4/16** | Total **7/48**
- RF 65.6% | NE 91.7% | FEE 15 | Timeout/Exit≠0 12 | Avg tools 15.1
- Mean Sec/Task 181.4 → **120-task serial 6.05h (SAFE)**
- Kaggle public: **— (local 7checks overnight; no upload)** | Expected: **—**
- Solved val32: fastapi_14463, rich_4077, fastapi_14297
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_skills_7checks_smartlocate.md`


## 2026-12-02T06:03:17Z — 7checks `exp_clean59_skills_7checks_b40`

- Candidate: `exp_clean59_skills_7checks_b40`
- Local: val32 **1/32** | ext16 **3/16** | Total **4/48**
- RF 65.6% | NE 89.6% | FEE 24 | Timeout/Exit≠0 16 | Avg tools 15.3
- Mean Sec/Task 190.6 → **120-task serial 6.35h (SAFE)**
- Kaggle public: **— (local 7checks overnight; no upload)** | Expected: **—**
- Solved val32: fastapi_14077
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_skills_7checks_b40.md`


## 2026-12-02T06:03:17Z — 7checks overnight comparison

| Candidate | val32 | ext16 | Total /48 | FEE | Mean Sec | 120h | Flag |
|---|---:|---:|---:|---:|---:|---:|---|
| `exp_clean59_skills_repolens_patchcheck` | 4/32 | 4/16 | **8/48** | 22 | 179.7 | 5.99h | SAFE |
| `exp_clean59_skills_7checks` | 3/32 | 4/16 | **7/48** | 18 | 180.0 | 6.00h | SAFE |
| `exp_clean59_skills_7checks_smartlocate` | 3/32 | 4/16 | **7/48** | 15 | 181.4 | 6.05h | SAFE |
| `exp_clean59_skills_7checks_b40` | 1/32 | 3/16 | **4/48** | 24 | 190.6 | 6.35h | SAFE |

- Best: `exp_clean59_skills_repolens_patchcheck` 8/48 FEE=22; promoted=False
- Gate: >=9/48+ext16>=4 OR 8/48+ext16>=4+FEE<22; SAFE<=9.5h; no Kaggle upload
- prompts/agent/sampling untouched vs Step4 for all three packages


## 2026-12-02T13:22:51Z — CPU diff clean59(0.08) vs arm4_2(0.05)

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

- Built `submissions/exp_clean59_v2_noskills/` (no LoRA, no skills, 6tools, b28, T=0.2+thoughts). Launching local val32+ext16.


## 2026-12-02T14:14:34Z — `exp_clean59_v2_noskills`

- Candidate: `exp_clean59_v2_noskills`
- Local: val32 **1/32** | ext16 **4/16** | Total **5/48**
- RF 68.8% | NE 95.8% | FEE 13 | Timeout/Exit≠0 15 | Avg tools 12.5
- Mean Sec/Task 141.1 → **120-task serial 4.70h (SAFE)**
- Kaggle public: **— (upload only if gate)** | Expected: **hope >= clean59 0.08 if gate**
- Solved val32: rich_4077
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_v2_noskills.md`


## 2026-12-02T14:14:34Z — `exp_clean59_v2_noskills` no upload

| Candidate | val32 | ext16 | Total /48 | FEE | 120h | Flag |
|---|---:|---:|---:|---:|---:|---|
| clean59 (0.08 LB local) | 0/32 | 4/16 | **4/48** | — | — | SAFE |
| `exp_clean59_v2_noskills` | 1/32 | 4/16 | **5/48** | 13 | 4.70h | SAFE |

- Gate requires >=6/48 with ext16>=4 SAFE; got 5/48 ext16=4/16


## 2026-12-02T16:21:21Z — `exp_clean59_lora_b28_6tools`

- Candidate: `exp_clean59_lora_b28_6tools`
- Local: val32 **1/32** | ext16 **4/16** | Total **5/48**
- RF 75.0% | NE 93.8% | FEE 13 | Timeout/Exit≠0 17 | Avg tools 11.2
- Mean Sec/Task 155.7 → **120-task serial 5.19h (SAFE)**
- Kaggle public: **— (today slot upload decision)** | Expected: **—**
- Solved val32: fastapi_14360
- Solved ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg
- Scorecard: `experiments/scorecards/exp_clean59_lora_b28_6tools.md`


## 2026-12-02T16:21:24Z — today Kaggle slot upload

| Candidate | val32 | ext16 | Total /48 | FEE | 120h | Flag |
|---|---:|---:|---:|---:|---:|---|
| `exp_clean59_v2_noskills` | 1/32 | 4/16 | **5/48** | 13 | 4.70h | SAFE |
| `exp_clean59_lora_b28_6tools` | 1/32 | 4/16 | **5/48** | 13 | 5.19h | SAFE |
| **uploaded** | — | — | **exp_clean59_v2_noskills** | — | — | ref=59211382 |

- packaged `/tmp/submission_final_today.zip` sha256=`9d4ab779eddd6a1036103c06e673e38d2e6596337f2730f2b8daad44e323b0c9`
- message: `exp_clean59_v2_noskills noLoRA 6tools b28 T02 5/48 SAFE [9d4ab779]`
- submit_rc=1; Ref **59211382** @ `2026-12-01 14:52:36.053000`
- queue head:
```
Warning: Looks like you're using an outdated `kaggle` version (installed: 2.2.4), please consider upgrading to the latest version (2.2.5)
     ref  fileName        date                        description                                                                                   status                     publicScore  privateScore  
--------  --------------  --------------------------  --------------------------------------------------------------------------------------------  -------------------------  -----------  ------------  
59211382  submission.zip  2026-12-01 14:52:36.053000  exp_clean59_skills_repolens_patchcheck no-LoRA 8/48 SAFE [ba0ba4c6]                           SubmissionStatus.COMPLETE  0.03                       
59165460  submission.zip  2026-11-30 15:59:42.840000  exp_G001_e4b_sft82_kaggle (24/24/3min/30s): val32 3/32 + ext16 4/16 = 7/48 [sha256:4d7c43c6]  SubmissionStatus.COMPLETE  0.03                       
59081265  submission.zip  2026-11-29 02:52:49.507000  e4b_ttc_arm4_3_onpolicy_v2: 79 clean on-policy traces on arm4_3, val32 5/32 (15.6%)           SubmissionStatus.COMPLETE  0.01                       
59013644  submission.zip  2026-11-27 17:54:43.647000  e4b_ttc_arm4_3_clean59: test-anchored localization + py_compile guard + clean59 LoRA          SubmissionStatus.COMPLETE  0.08                       
58916077  submission.zip  2026-11-26 00:05:28.523000  e4b_ttc_arm4_2: baseline-first 2-stage repro-gate (dev91 13.2%)                               SubmissionStatus.COMPLETE  0.05                       
58184258  submission.zip  2026-11-10 03:16:07.830000  Message                                                                                       SubmissionStatus.COMPLETE  0.01                       
58149778  submission.zip  2026-11-09 03:26:18.100000  Message                                                                                       SubmissionStatus.COMPLETE  0.01                       
```
- protected assets + `exp_clean59_v2_noskills/` untouched


## 2026-12-02T17:09:07Z — today Kaggle slot (retry OK after filename 400)

### Local comparison
| Candidate | val32 | ext16 | Total /48 | FEE | 120h | Flag |
|---|---:|---:|---:|---:|---:|---|
| `exp_clean59_v2_noskills` | 1/32 | 4/16 | **5/48** | 13 | 4.70h | SAFE |
| `exp_clean59_lora_b28_6tools` (Δlogit=0.375) | 1/32 | 4/16 | **5/48** | 13 | 5.19h | SAFE |

- LoRA candidate tied 5/48 (did not hit >=6/48 gate) → uploaded **v2_noskills** fallback.
- Package `/tmp/submission_final_today.zip` sha256=`9d4ab779eddd6a1036103c06e673e38d2e6596337f2730f2b8daad44e323b0c9`
- First CLI attempt with non-`submission.zip` filename returned **400**; restaged as `/tmp/submission.zip` and resubmitted.
- Kaggle Ref **59263492** @ `2026-12-02 17:08:59.473000` — status **PENDING**
- Message: `exp_clean59_v2_noskills noLoRA 6tools b28 T02 5/48 SAFE [9d4ab779]`
- Protected assets + `exp_clean59_v2_noskills/` + adapters untouched; repo `submission.zip`/`challenger` unchanged.
