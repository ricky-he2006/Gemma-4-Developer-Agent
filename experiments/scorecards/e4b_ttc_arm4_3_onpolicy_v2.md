# Scorecard: `e4b_ttc_arm4_3_onpolicy_v2`

_Generated 2026-12-01T14:46:38Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **2/32** | |
| Local ext16 | **3/16** | |
| Local Total /48 | **5/48** | |
| Kaggle public | **0.01** | scored |
| Expected Kaggle | **0.01 (matches bounded 5/48)** | |
| Combined Mean Sec/Task | 123.5 | |
| Projected 120-Task Serial Hours | 4.12 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **2/32** |
| Right File % | 50.0% |
| Non-Empty % | 71.9% |
| FileEditError count | 4 |
| Timeout / Exit≠0 count | 17 |
| Avg Tools | 18.1 |
| Mean Sec/Task | 121.9 |
| Projected 120-Task Serial Hours | 4.06 (**SAFE**) |
| Solved IDs | fastapi_14616, rich_3067 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **3/16** |
| Right File % | — |
| Non-Empty % | 62.5% |
| FileEditError count | 3 |
| Timeout / Exit≠0 count | 10 |
| Avg Tools | 18.5 |
| Mean Sec/Task | 126.7 |
| Projected 120-Task Serial Hours | 4.22 (**SAFE**) |
| Solved IDs | pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **5/48** |
| Right File % | 50.0% |
| Non-Empty % | 68.8% |
| FileEditError count | 7 |
| Timeout / Exit≠0 count | 27 |
| Avg Tools | 18.2 |
| Mean Sec/Task | 123.5 |
| Projected 120-Task Serial Hours | 4.12 (**SAFE**) |

**Solved (split):**

val32: fastapi_14616, rich_3067  
ext16: pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

Protected `submissions/e4b_ttc_arm4_3_onpolicy_v2` + `adapters/e4b_onpolicy_v2`. Loose bar 5/32 was budget-inflated.

## Notes

Optimize under 24/24/3/30; do not chase loose 5/32.
