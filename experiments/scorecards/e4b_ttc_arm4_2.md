# Scorecard: `e4b_ttc_arm4_2`

_Generated 2026-12-01T14:46:38Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **3/32** | |
| Local ext16 | **3/16** | |
| Local Total /48 | **6/48** | |
| Kaggle public | **0.05** | queued behind clean59 |
| Expected Kaggle | **0.05 (observed); refresh after /48** | |
| Combined Mean Sec/Task | 100.2 | |
| Projected 120-Task Serial Hours | 3.34 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **3/32** |
| Right File % | 65.6% |
| Non-Empty % | 93.8% |
| FileEditError count | 13 |
| Timeout / Exit≠0 count | 12 |
| Avg Tools | 13.7 |
| Mean Sec/Task | 102.1 |
| Projected 120-Task Serial Hours | 3.40 (**SAFE**) |
| Solved IDs | fastapi_14360, fastapi_14616, fastapi_14077 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **3/16** |
| Right File % | — |
| Non-Empty % | 81.2% |
| FileEditError count | 2 |
| Timeout / Exit≠0 count | 5 |
| Avg Tools | 12.1 |
| Mean Sec/Task | 96.2 |
| Projected 120-Task Serial Hours | 3.21 (**SAFE**) |
| Solved IDs | pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **6/48** |
| Right File % | 65.6% |
| Non-Empty % | 89.6% |
| FileEditError count | 15 |
| Timeout / Exit≠0 count | 17 |
| Avg Tools | 13.1 |
| Mean Sec/Task | 100.2 |
| Projected 120-Task Serial Hours | 3.34 (**SAFE**) |

**Solved (split):**

val32: fastapi_14360, fastapi_14616, fastapi_14077  
ext16: pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

No-LoRA SequentialAgent; local clone `exp_arm4_2_kaggle05_local48`; budgets 24/24/3/30, sampling 0.1/0.4.

## Notes

dev91 12/91=13.2% is a different panel.
