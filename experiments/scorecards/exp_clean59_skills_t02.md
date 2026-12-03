# Scorecard: `exp_clean59_skills_t02`

_Generated 2026-12-01T17:19:52Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **2/32** | |
| Local ext16 | **3/16** | |
| Local Total /48 | **5/48** | |
| Kaggle public | **— (local ablation; no auto-upload)** | no-LoRA ablation; ADK_OK; 120h=SAFE |
| Expected Kaggle | **—** | |
| Combined Mean Sec/Task | 177.3 | |
| Projected 120-Task Serial Hours | 5.91 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **2/32** |
| Right File % | 65.6% |
| Non-Empty % | 90.6% |
| FileEditError count | 16 |
| Timeout / Exit≠0 count | 12 |
| Avg Tools | 15.0 |
| Mean Sec/Task | 177.1 |
| Projected 120-Task Serial Hours | 5.90 (**SAFE**) |
| Solved IDs | fastapi_14463, fastapi_14077 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **3/16** |
| Right File % | — |
| Non-Empty % | 87.5% |
| FileEditError count | 6 |
| Timeout / Exit≠0 count | 7 |
| Avg Tools | 13.2 |
| Mean Sec/Task | 177.7 |
| Projected 120-Task Serial Hours | 5.92 (**SAFE**) |
| Solved IDs | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **5/48** |
| Right File % | 65.6% |
| Non-Empty % | 89.6% |
| FileEditError count | 22 |
| Timeout / Exit≠0 count | 19 |
| Avg Tools | 14.4 |
| Mean Sec/Task | 177.3 |
| Projected 120-Task Serial Hours | 5.91 (**SAFE**) |

**Solved (split):**

val32: fastapi_14463, fastapi_14077  
ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/exp_clean59_skills_t02

## Notes

single-variable ablation vs Step4 skills control
