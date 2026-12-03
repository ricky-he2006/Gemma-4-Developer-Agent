# Scorecard: `exp_clean59_skills_auditor`

_Generated 2026-12-01T20:35:57Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **0/32** | |
| Local ext16 | **3/16** | |
| Local Total /48 | **3/48** | |
| Kaggle public | **— (local ablation; no auto-upload)** | no-LoRA ablation; ADK_OK; 120h=SAFE; re-run after adapter:none fix |
| Expected Kaggle | **—** | |
| Combined Mean Sec/Task | 190.2 | |
| Projected 120-Task Serial Hours | 6.34 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **0/32** |
| Right File % | 71.9% |
| Non-Empty % | 93.8% |
| FileEditError count | 16 |
| Timeout / Exit≠0 count | 12 |
| Avg Tools | 17.7 |
| Mean Sec/Task | 197.6 |
| Projected 120-Task Serial Hours | 6.59 (**SAFE**) |
| Solved IDs | — |

### ext16

| Metric | Value |
|---|---|
| Resolved | **3/16** |
| Right File % | — |
| Non-Empty % | 100.0% |
| FileEditError count | 5 |
| Timeout / Exit≠0 count | 5 |
| Avg Tools | 14.7 |
| Mean Sec/Task | 175.4 |
| Projected 120-Task Serial Hours | 5.85 (**SAFE**) |
| Solved IDs | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__d07lvn63, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **3/48** |
| Right File % | 71.9% |
| Non-Empty % | 95.8% |
| FileEditError count | 21 |
| Timeout / Exit≠0 count | 17 |
| Avg Tools | 16.7 |
| Mean Sec/Task | 190.2 |
| Projected 120-Task Serial Hours | 6.34 (**SAFE**) |

**Solved (split):**

val32: —  
ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__d07lvn63, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

submissions/exp_clean59_skills_auditor

## Notes

single-variable ablation vs Step4; first pass AdapterNotFoundError on adapter:none; re-ran with key omitted
