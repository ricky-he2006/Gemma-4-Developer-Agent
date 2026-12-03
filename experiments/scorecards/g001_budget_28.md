# Scorecard: `G001 budget_28 (local promote)`

_Generated 2026-12-01T14:46:38Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **4/32** | |
| Local ext16 | **4/16** | |
| Local Total /48 | **8/48** | |
| Kaggle public | **not submitted** | local promote only |
| Expected Kaggle | **≥ G001 PENDING (~0.05–0.08+)** | |
| Combined Mean Sec/Task | 152.6 | |
| Projected 120-Task Serial Hours | 5.09 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **4/32** |
| Right File % | 56.2% |
| Non-Empty % | 75.0% |
| FileEditError count | 11 |
| Timeout / Exit≠0 count | 19 |
| Avg Tools | 18.2 |
| Mean Sec/Task | 153.6 |
| Projected 120-Task Serial Hours | 5.12 (**SAFE**) |
| Solved IDs | fastapi_14463, fastapi_14360, rich_4077, fastapi_14077 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **4/16** |
| Right File % | — |
| Non-Empty % | 81.2% |
| FileEditError count | 2 |
| Timeout / Exit≠0 count | 7 |
| Avg Tools | 18.1 |
| Mean Sec/Task | 150.5 |
| Projected 120-Task Serial Hours | 5.02 (**SAFE**) |
| Solved IDs | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **8/48** |
| Right File % | 56.2% |
| Non-Empty % | 77.1% |
| FileEditError count | 13 |
| Timeout / Exit≠0 count | 26 |
| Avg Tools | 18.1 |
| Mean Sec/Task | 152.6 |
| Projected 120-Task Serial Hours | 5.09 (**SAFE**) |

**Solved (split):**

val32: fastapi_14463, fastapi_14360, rich_4077, fastapi_14077  
ext16: pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

`submissions/exp_G001_budget_28` — 28/28/3.5min/30s + frozen G001 LoRA.

## Notes

Beat 7/48 → 8/48; promoted local challenger zip only.
