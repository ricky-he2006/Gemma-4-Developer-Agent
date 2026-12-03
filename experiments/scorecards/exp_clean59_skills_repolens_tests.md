# Scorecard: `exp_clean59_skills_repolens_tests`

_Generated 2026-12-01T18:20:16Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **1/32** | |
| Local ext16 | **4/16** | |
| Local Total /48 | **5/48** | |
| Kaggle public | **— (local ablation; no auto-upload)** | no-LoRA ablation; ADK_OK; 120h=SAFE |
| Expected Kaggle | **—** | |
| Combined Mean Sec/Task | 174.1 | |
| Projected 120-Task Serial Hours | 5.80 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **1/32** |
| Right File % | 65.6% |
| Non-Empty % | 90.6% |
| FileEditError count | 11 |
| Timeout / Exit≠0 count | 7 |
| Avg Tools | 14.8 |
| Mean Sec/Task | 174.1 |
| Projected 120-Task Serial Hours | 5.80 (**SAFE**) |
| Solved IDs | fastapi_14463 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **4/16** |
| Right File % | — |
| Non-Empty % | 93.8% |
| FileEditError count | 9 |
| Timeout / Exit≠0 count | 3 |
| Avg Tools | 14.1 |
| Mean Sec/Task | 174.2 |
| Projected 120-Task Serial Hours | 5.81 (**SAFE**) |
| Solved IDs | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **5/48** |
| Right File % | 65.6% |
| Non-Empty % | 91.7% |
| FileEditError count | 20 |
| Timeout / Exit≠0 count | 10 |
| Avg Tools | 14.5 |
| Mean Sec/Task | 174.1 |
| Projected 120-Task Serial Hours | 5.80 (**SAFE**) |

**Solved (split):**

val32: fastapi_14463  
ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/exp_clean59_skills_repolens_tests

## Notes

single-variable ablation vs Step4 skills control
