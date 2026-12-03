# Scorecard: `exp_clean59_skills_7checks`

_Generated 2026-12-02T03:42:45Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **3/32** | |
| Local ext16 | **4/16** | |
| Local Total /48 | **7/48** | |
| Kaggle public | **— (local 7checks overnight; no upload)** | skills-only no-LoRA; ADK_OK; 120h=SAFE |
| Expected Kaggle | **—** | |
| Combined Mean Sec/Task | 180.0 | |
| Projected 120-Task Serial Hours | 6.00 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **3/32** |
| Right File % | 68.8% |
| Non-Empty % | 93.8% |
| FileEditError count | 10 |
| Timeout / Exit≠0 count | 10 |
| Avg Tools | 14.6 |
| Mean Sec/Task | 173.1 |
| Projected 120-Task Serial Hours | 5.77 (**SAFE**) |
| Solved IDs | fastapi_14463, fastapi_9555, fastapi_14077 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **4/16** |
| Right File % | — |
| Non-Empty % | 87.5% |
| FileEditError count | 8 |
| Timeout / Exit≠0 count | 4 |
| Avg Tools | 13.9 |
| Mean Sec/Task | 193.6 |
| Projected 120-Task Serial Hours | 6.45 (**SAFE**) |
| Solved IDs | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **7/48** |
| Right File % | 68.8% |
| Non-Empty % | 91.7% |
| FileEditError count | 18 |
| Timeout / Exit≠0 count | 14 |
| Avg Tools | 14.4 |
| Mean Sec/Task | 180.0 |
| Projected 120-Task Serial Hours | 6.00 (**SAFE**) |

**Solved (split):**

val32: fastapi_14463, fastapi_9555, fastapi_14077  
ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/exp_clean59_skills_7checks

## Notes

prompts/agent/sampling untouched vs Step4; skills scripts only (+eval for b40)
