# Local vs Kaggle scorecards

Local panels are **different**:
- **val32** — 32 tasks, `fastapi` + `rich` (held-out)
- **ext16** — 16 tasks, SWE-smith repo-disjoint (`pygments` / `click` / `charset_normalizer`)
- **Total /48** — val32 + ext16 (no overlap)
- **Kaggle public** — third hidden panel (not the same as either local panel)

Full metrics live in each card + matching `.json`.

| Candidate | val32 | ext16 | Total /48 | Mean Sec/Task | 120h proj | Flag | Kaggle | Expected | Card |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| `e4b_ttc_arm4_2` | **3/32** | **3/16** | **6/48** | 100.2 | 3.34h | **SAFE** | **0.05** | 0.05 (observed); refresh after /48 | [e4b_ttc_arm4_2.md](e4b_ttc_arm4_2.md) |
| `e4b_ttc_arm4_2_clean59` | **0/32** | **4/16** | **4/48** | 131.6 | 4.39h | **SAFE** | **0.08** | 0.08 (observed); refresh after /48 | [e4b_ttc_arm4_2_clean59.md](e4b_ttc_arm4_2_clean59.md) |
| `e4b_ttc_arm4_3_onpolicy_v2` | **2/32** | **3/16** | **5/48** | 123.5 | 4.12h | **SAFE** | **0.01** | 0.01 (matches bounded 5/48) | [e4b_ttc_arm4_3_onpolicy_v2.md](e4b_ttc_arm4_3_onpolicy_v2.md) |
| `G001 sft82 (submitted challenger)` | **3/32** | **4/16** | **7/48** | 126.8 | 4.23h | **SAFE** | **PENDING (ref 59165460)** | ~0.05–0.08 (guess vs onpolicy 0.01 / clean59 0.08) | [g001_challenger.md](g001_challenger.md) |
| `G001 budget_28 (local promote)` | **4/32** | **4/16** | **8/48** | 152.6 | 5.09h | **SAFE** | **not submitted** | ≥ G001 PENDING (~0.05–0.08+) | [g001_budget_28.md](g001_budget_28.md) |

## Solved IDs (split by panel)

| Candidate | val32 solved | ext16 solved |
|---|---|---|
| `e4b_ttc_arm4_2` | fastapi_14360, fastapi_14616, fastapi_14077 | pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |
| `e4b_ttc_arm4_2_clean59` | — | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |
| `e4b_ttc_arm4_3_onpolicy_v2` | fastapi_14616, rich_3067 | pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |
| `G001 sft82 (submitted challenger)` | rich_4077, fastapi_14077, rich_3067 | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |
| `G001 budget_28 (local promote)` | fastapi_14463, fastapi_14360, rich_4077, fastapi_14077 | pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg |

## Calibration notes

- SAFE ≤ 9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK > 11.0h for projected 120-task serial wall-clock.
- Public LB ≠ linear map of local panels; clean59 0/32+4/16=4/48 → 0.08 while arm4_2 3/32+3/16=6/48 → 0.05.
- Complementarity: [COMPLEMENTARITY.md](COMPLEMENTARITY.md)
