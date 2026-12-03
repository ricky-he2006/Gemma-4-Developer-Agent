# Scorecard: `exp_clean59_skills_v3_repro_stop`

_Generated 2026-12-02T01:10:27Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **2/32** | |
| Local ext16 | **1/16** | |
| Local Total /48 | **3/48** | |
| Kaggle public | **— (local overnight; no upload)** | no-LoRA overnight; ADK_OK; 120h=SAFE |
| Expected Kaggle | **—** | |
| Combined Mean Sec/Task | 187.5 | |
| Projected 120-Task Serial Hours | 6.25 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **2/32** |
| Right File % | 59.4% |
| Non-Empty % | 93.8% |
| FileEditError count | 12 |
| Timeout / Exit≠0 count | 8 |
| Avg Tools | 14.7 |
| Mean Sec/Task | 176.2 |
| Projected 120-Task Serial Hours | 5.87 (**SAFE**) |
| Solved IDs | fastapi_14463, fastapi_14077 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **1/16** |
| Right File % | — |
| Non-Empty % | 100.0% |
| FileEditError count | 10 |
| Timeout / Exit≠0 count | 5 |
| Avg Tools | 15.6 |
| Mean Sec/Task | 210.2 |
| Projected 120-Task Serial Hours | 7.01 (**SAFE**) |
| Solved IDs | pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **3/48** |
| Right File % | 59.4% |
| Non-Empty % | 95.8% |
| FileEditError count | 22 |
| Timeout / Exit≠0 count | 13 |
| Avg Tools | 15.0 |
| Mean Sec/Task | 187.5 |
| Projected 120-Task Serial Hours | 6.25 (**SAFE**) |

**Solved (split):**

val32: fastapi_14463, fastapi_14077  
ext16: pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/exp_clean59_skills_v3_repro_stop

## Notes

additive on Step4 skills control; E4B base only
