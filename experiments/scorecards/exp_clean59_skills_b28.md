# Scorecard: `exp_clean59_skills_b28`

_Generated 2026-12-01T16:15:53Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **1/32** | |
| Local ext16 | **4/16** | |
| Local Total /48 | **5/48** | |
| Kaggle public | **— (local ablation; no auto-upload)** | no-LoRA ablation; ADK_OK; 120h=SAFE |
| Expected Kaggle | **—** | |
| Combined Mean Sec/Task | 166.7 | |
| Projected 120-Task Serial Hours | 5.56 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **1/32** |
| Right File % | 62.5% |
| Non-Empty % | 81.2% |
| FileEditError count | 13 |
| Timeout / Exit≠0 count | 18 |
| Avg Tools | 12.6 |
| Mean Sec/Task | 163.5 |
| Projected 120-Task Serial Hours | 5.45 (**SAFE**) |
| Solved IDs | fastapi_14463 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **4/16** |
| Right File % | — |
| Non-Empty % | 87.5% |
| FileEditError count | 7 |
| Timeout / Exit≠0 count | 8 |
| Avg Tools | 12.2 |
| Mean Sec/Task | 172.9 |
| Projected 120-Task Serial Hours | 5.76 (**SAFE**) |
| Solved IDs | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **5/48** |
| Right File % | 62.5% |
| Non-Empty % | 83.3% |
| FileEditError count | 20 |
| Timeout / Exit≠0 count | 26 |
| Avg Tools | 12.5 |
| Mean Sec/Task | 166.7 |
| Projected 120-Task Serial Hours | 5.56 (**SAFE**) |

**Solved (split):**

val32: fastapi_14463  
ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/exp_clean59_skills_b28

## Notes

single-variable ablation vs Step4 skills control
