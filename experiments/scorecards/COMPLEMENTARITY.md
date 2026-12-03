# Per-task complementarity & overlap (CPU)

_Generated 2026-12-02T06:03:17Z_

## Solved task_ids by candidate

### `exp_clean59_skills_repolens_patchcheck` — total 8
- val32 (4): fastapi_14463, fastapi_14360, rich_3278, fastapi_14077
- ext16 (4): pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__d07lvn63, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

### `exp_clean59_skills_7checks` — total 7
- val32 (3): fastapi_14463, fastapi_9555, fastapi_14077
- ext16 (4): pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

### `exp_clean59_skills_7checks_smartlocate` — total 7
- val32 (3): fastapi_14463, rich_4077, fastapi_14297
- ext16 (4): pygments__pygments.27649ebb.func_basic__y2fy7fb3, pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

### `exp_clean59_skills_7checks_b40` — total 4
- val32 (1): fastapi_14077
- ext16 (3): pygments__pygments.27649ebb.func_basic__y2fy7fb3, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg

## Pairwise |A ∩ B| / |A ∪ B|

| A | B | overlap | union | Jaccard |
|---|---|---:|---:|---:|
| exp_clean59_skills_repolens_patchcheck | exp_clean59_skills_7checks | 5 | 10 | 0.50 |
| exp_clean59_skills_repolens_patchcheck | exp_clean59_skills_7checks_smartlocate | 4 | 11 | 0.36 |
| exp_clean59_skills_repolens_patchcheck | exp_clean59_skills_7checks_b40 | 4 | 8 | 0.50 |
| exp_clean59_skills_7checks | exp_clean59_skills_7checks_smartlocate | 5 | 9 | 0.56 |
| exp_clean59_skills_7checks | exp_clean59_skills_7checks_b40 | 4 | 7 | 0.57 |
| exp_clean59_skills_7checks_smartlocate | exp_clean59_skills_7checks_b40 | 3 | 8 | 0.38 |

## Selection-slot coverage (no-LoRA × LoRA)

| no-LoRA | LoRA | |A∪B| | |A∩B| | unique_A | unique_B |
|---|---|---:|---:|---:|---:|