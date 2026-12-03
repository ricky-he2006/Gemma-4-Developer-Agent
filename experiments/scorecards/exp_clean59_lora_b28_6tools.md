# Scorecard: `exp_clean59_lora_b28_6tools`

_Generated 2026-12-02T16:21:21Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **1/32** | |
| Local ext16 | **4/16** | |
| Local Total /48 | **5/48** | |
| Kaggle public | **— (today slot upload decision)** | clean59 LoRA + 6tools + b28; ADK_OK; 120h=SAFE |
| Expected Kaggle | **—** | |
| Combined Mean Sec/Task | 155.7 | |
| Projected 120-Task Serial Hours | 5.19 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **1/32** |
| Right File % | 75.0% |
| Non-Empty % | 96.9% |
| FileEditError count | 9 |
| Timeout / Exit≠0 count | 12 |
| Avg Tools | 11.1 |
| Mean Sec/Task | 154.0 |
| Projected 120-Task Serial Hours | 5.13 (**SAFE**) |
| Solved IDs | fastapi_14360 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **4/16** |
| Right File % | — |
| Non-Empty % | 87.5% |
| FileEditError count | 4 |
| Timeout / Exit≠0 count | 5 |
| Avg Tools | 11.3 |
| Mean Sec/Task | 159.0 |
| Projected 120-Task Serial Hours | 5.30 (**SAFE**) |
| Solved IDs | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **5/48** |
| Right File % | 75.0% |
| Non-Empty % | 93.8% |
| FileEditError count | 13 |
| Timeout / Exit≠0 count | 17 |
| Avg Tools | 11.2 |
| Mean Sec/Task | 155.7 |
| Projected 120-Task Serial Hours | 5.19 (**SAFE**) |

**Solved (split):**

val32: fastapi_14360  
ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/exp_clean59_lora_b28_6tools

## Notes

preserves e4b_clean59_v1; no skills; no new training
