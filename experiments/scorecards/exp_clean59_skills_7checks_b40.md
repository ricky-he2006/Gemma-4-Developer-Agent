# Scorecard: `exp_clean59_skills_7checks_b40`

_Generated 2026-12-02T06:03:17Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **1/32** | |
| Local ext16 | **3/16** | |
| Local Total /48 | **4/48** | |
| Kaggle public | **— (local 7checks overnight; no upload)** | skills-only no-LoRA; ADK_OK; 120h=SAFE |
| Expected Kaggle | **—** | |
| Combined Mean Sec/Task | 190.6 | |
| Projected 120-Task Serial Hours | 6.35 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **1/32** |
| Right File % | 65.6% |
| Non-Empty % | 90.6% |
| FileEditError count | 16 |
| Timeout / Exit≠0 count | 12 |
| Avg Tools | 14.8 |
| Mean Sec/Task | 188.6 |
| Projected 120-Task Serial Hours | 6.29 (**SAFE**) |
| Solved IDs | fastapi_14077 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **3/16** |
| Right File % | — |
| Non-Empty % | 87.5% |
| FileEditError count | 8 |
| Timeout / Exit≠0 count | 4 |
| Avg Tools | 16.3 |
| Mean Sec/Task | 194.7 |
| Projected 120-Task Serial Hours | 6.49 (**SAFE**) |
| Solved IDs | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **4/48** |
| Right File % | 65.6% |
| Non-Empty % | 89.6% |
| FileEditError count | 24 |
| Timeout / Exit≠0 count | 16 |
| Avg Tools | 15.3 |
| Mean Sec/Task | 190.6 |
| Projected 120-Task Serial Hours | 6.35 (**SAFE**) |

**Solved (split):**

val32: fastapi_14077  
ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/exp_clean59_skills_7checks_b40

## Notes

prompts/agent/sampling untouched vs Step4; skills scripts only (+eval for b40)
