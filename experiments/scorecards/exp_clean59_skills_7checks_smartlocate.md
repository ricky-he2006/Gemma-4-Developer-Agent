# Scorecard: `exp_clean59_skills_7checks_smartlocate`

_Generated 2026-12-02T04:51:59Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **3/32** | |
| Local ext16 | **4/16** | |
| Local Total /48 | **7/48** | |
| Kaggle public | **— (local 7checks overnight; no upload)** | skills-only no-LoRA; ADK_OK; 120h=SAFE |
| Expected Kaggle | **—** | |
| Combined Mean Sec/Task | 181.4 | |
| Projected 120-Task Serial Hours | 6.05 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **3/32** |
| Right File % | 65.6% |
| Non-Empty % | 96.9% |
| FileEditError count | 8 |
| Timeout / Exit≠0 count | 8 |
| Avg Tools | 14.4 |
| Mean Sec/Task | 169.9 |
| Projected 120-Task Serial Hours | 5.66 (**SAFE**) |
| Solved IDs | fastapi_14463, rich_4077, fastapi_14297 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **4/16** |
| Right File % | — |
| Non-Empty % | 81.2% |
| FileEditError count | 7 |
| Timeout / Exit≠0 count | 4 |
| Avg Tools | 16.6 |
| Mean Sec/Task | 204.4 |
| Projected 120-Task Serial Hours | 6.81 (**SAFE**) |
| Solved IDs | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **7/48** |
| Right File % | 65.6% |
| Non-Empty % | 91.7% |
| FileEditError count | 15 |
| Timeout / Exit≠0 count | 12 |
| Avg Tools | 15.1 |
| Mean Sec/Task | 181.4 |
| Projected 120-Task Serial Hours | 6.05 (**SAFE**) |

**Solved (split):**

val32: fastapi_14463, rich_4077, fastapi_14297  
ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/exp_clean59_skills_7checks_smartlocate

## Notes

prompts/agent/sampling untouched vs Step4; skills scripts only (+eval for b40)
