# Scorecard: `exp_clean59_v2_noskills`

_Generated 2026-12-02T14:14:34Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **1/32** | |
| Local ext16 | **4/16** | |
| Local Total /48 | **5/48** | |
| Kaggle public | **— (upload only if gate)** | no-LoRA no-skills 6tools b28 T0.2; ADK_OK; 120h=SAFE |
| Expected Kaggle | **hope >= clean59 0.08 if gate** | |
| Combined Mean Sec/Task | 141.1 | |
| Projected 120-Task Serial Hours | 4.70 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **1/32** |
| Right File % | 68.8% |
| Non-Empty % | 100.0% |
| FileEditError count | 9 |
| Timeout / Exit≠0 count | 9 |
| Avg Tools | 12.8 |
| Mean Sec/Task | 144.4 |
| Projected 120-Task Serial Hours | 4.81 (**SAFE**) |
| Solved IDs | rich_4077 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **4/16** |
| Right File % | — |
| Non-Empty % | 87.5% |
| FileEditError count | 4 |
| Timeout / Exit≠0 count | 6 |
| Avg Tools | 12.0 |
| Mean Sec/Task | 134.6 |
| Projected 120-Task Serial Hours | 4.49 (**SAFE**) |
| Solved IDs | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **5/48** |
| Right File % | 68.8% |
| Non-Empty % | 95.8% |
| FileEditError count | 13 |
| Timeout / Exit≠0 count | 15 |
| Avg Tools | 12.5 |
| Mean Sec/Task | 141.1 |
| Projected 120-Task Serial Hours | 4.70 (**SAFE**) |

**Solved (split):**

val32: rich_4077  
ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/exp_clean59_v2_noskills

## Notes

clone of e4b_ttc_arm4_2_clean59 minus adapter; +6tools +b28 +T0.2 thoughts
