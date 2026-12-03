# Scorecard: `exp_clean59_skills_v2_lowfee`

_Generated 2026-12-01T14:46:38Z (CPU audit). Protocol: local val32+ext16 unless noted._

## Headline

| Metric | Value | Notes |
|---|---|---|
| Local val32 | **2/32** | |
| Local ext16 | **3/16** | |
| Local Total /48 | **5/48** | |
| Kaggle public | **— (local; banked challenger lineage)** | ADK_OK; 120h=SAFE; no LoRA |
| Expected Kaggle | **aim beat Step4 FEE while keeping >=8/48** | |
| Combined Mean Sec/Task | 187.7 | |
| Projected 120-Task Serial Hours | 6.26 | **SAFE** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |

### val32

| Metric | Value |
|---|---|
| Resolved | **2/32** |
| Right File % | 59.4% |
| Non-Empty % | 87.5% |
| FileEditError count | 16 |
| Timeout / Exit≠0 count | 11 |
| Avg Tools | 15.8 |
| Mean Sec/Task | 191.0 |
| Projected 120-Task Serial Hours | 6.37 (**SAFE**) |
| Solved IDs | fastapi_14463, fastapi_14077 |

### ext16

| Metric | Value |
|---|---|
| Resolved | **3/16** |
| Right File % | — |
| Non-Empty % | 93.8% |
| FileEditError count | 7 |
| Timeout / Exit≠0 count | 4 |
| Avg Tools | 14.8 |
| Mean Sec/Task | 181.2 |
| Projected 120-Task Serial Hours | 6.04 (**SAFE**) |
| Solved IDs | pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

### Total /48

| Metric | Value |
|---|---|
| Resolved | **5/48** |
| Right File % | 59.4% |
| Non-Empty % | 89.6% |
| FileEditError count | 23 |
| Timeout / Exit≠0 count | 15 |
| Avg Tools | 15.4 |
| Mean Sec/Task | 187.7 |
| Projected 120-Task Serial Hours | 6.26 (**SAFE**) |

**Solved (split):**

val32: fastapi_14463, fastapi_14077  
ext16: pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Package

/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/submissions/exp_clean59_skills_v2_lowfee

## Notes

v2 low-FEE: locate no lineno prefixes; turn-9 edit discipline; twin-path patchcheck
