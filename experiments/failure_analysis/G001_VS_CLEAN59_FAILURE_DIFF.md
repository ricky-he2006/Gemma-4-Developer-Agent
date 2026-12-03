# G001 vs clean59 Failure Diff (CPU / read-only)

_Generated from completed local val32+ext16 trajectory logs & scorecards. No GPU/eval processes touched._

Sources: `experiments/scorecards/{e4b_ttc_arm4_2_clean59,g001_challenger,g001_budget_28,e4b_ttc_arm4_2}.md` + corpora in `scorecard_lib.CORPORA`.

## 1. Unseen-Repo (`ext16`) & `val32` Complementarity Matrix

### Solved `task_id` lists

| Candidate | val32 solved | ext16 solved | Total |
|---|---|---|---:|
| **clean59** (4/48, LB 0.08) | — (0) | pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg, pygments__pygments.27649ebb.func_basic__y2fy7fb3 (4) | 4/48 |
| **G001 submitted** (7/48, LB PENDING ref 59165460) | fastapi_14077, rich_3067, rich_4077 (3) | pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg, pygments__pygments.27649ebb.func_basic__y2fy7fb3 (4) | 7/48 |
| **budget_28** (8/48, LB not submitted) | fastapi_14077, fastapi_14360, fastapi_14463, rich_4077 (4) | pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg, pygments__pygments.27649ebb.func_basic__y2fy7fb3 (4) | 8/48 |
| **arm4_2** (6/48, LB 0.05) | fastapi_14077, fastapi_14360, fastapi_14616 (3) | pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg (3) | 6/48 |

**Exact lists:**

- **clean59**
  - val32 (0): `—`
  - ext16 (4): `pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg, pygments__pygments.27649ebb.func_basic__y2fy7fb3`
- **G001 submitted**
  - val32 (3): `fastapi_14077, rich_3067, rich_4077`
  - ext16 (4): `pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg, pygments__pygments.27649ebb.func_basic__y2fy7fb3`
- **budget_28**
  - val32 (4): `fastapi_14077, fastapi_14360, fastapi_14463, rich_4077`
  - ext16 (4): `pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg, pygments__pygments.27649ebb.func_basic__y2fy7fb3`
- **arm4_2**
  - val32 (3): `fastapi_14077, fastapi_14360, fastapi_14616`
  - ext16 (3): `pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg`

### Pairwise overlap / union (full /48 solve sets)

| A | B | |A ∩ B| | |A ∪ B| | Jaccard |
|---|---|---:|---:|---:|
| clean59 | G001 submitted | 4 | 7 | 0.57 |
| clean59 | budget_28 | 4 | 8 | 0.50 |
| clean59 | arm4_2 | 3 | 7 | 0.43 |
| G001 submitted | budget_28 | 6 | 9 | 0.67 |
| G001 submitted | arm4_2 | 4 | 9 | 0.44 |
| budget_28 | arm4_2 | 5 | 9 | 0.56 |

### ext16 identity check vs clean59

- clean59 ext16 (4): `pallets__click.fde47b4b.pr_2555, pygments__pygments.27649ebb.func_basic__hhmo7irk, pygments__pygments.27649ebb.func_basic__uv24jeqg, pygments__pygments.27649ebb.func_basic__y2fy7fb3`
- G001 ext16 ∩ clean59 = **4/4** — G001 solved the **same** 4 ext16 tasks (no new unseen-repo solves).
- budget_28 ext16 ∩ clean59 = **4/4** — budget_28 also solved the **same** 4 ext16 tasks (no new unseen-repo solves).
- arm4_2 ext16 ∩ clean59 = **3/4** — arm4_2 missed `pygments__...y2fy7fb3` (clean59/G001/budget_28 all solve it).

**Implication:** All local complementarity of G001/budget_28 over clean59 is **val32-only**. Pairing clean59 with either LoRA candidate does **not** expand ext16 coverage beyond clean59’s 4.

## 2. Failure-Mode Breakdown Across All 48 Tasks

Mutually exclusive buckets for **unsolved** tasks only. Priority: Timeout/Turn Cap (no `submit_patch` tool call) → Empty Diff → Wrong File → Right File Syntax/Edit → Right File Logic Miss.

| Bucket | clean59 | G001 submitted | budget_28 |
|---|---:|---:|---:|
| Right File - Logic Miss | 16 | 10 | 11 |
| Right File - Syntax/Edit Error | 4 | 3 | 1 |
| Wrong File | 6 | 4 | 4 |
| Empty Diff | 0 | 0 | 0 |
| Timeout / Turn Cap | 18 | 24 | 24 |
| **Unsolved total** | **44** | **41** | **40** |
| Solved | 4 | 7 | 8 |

### Per-candidate unsolved membership

**clean59**

- `Right File - Logic Miss` (16): fastapi_14297, fastapi_14360, fastapi_14419, fastapi_14455, fastapi_14463, fastapi_14583, pygments__pygments.27649ebb.combine_file__3cy6f464, pygments__pygments.27649ebb.combine_file__5xyqjwea, pygments__pygments.27649ebb.combine_file__7z1dwaqp, pygments__pygments.27649ebb.combine_file__gmjqtq8y, pygments__pygments.27649ebb.combine_file__hsvifuvs, pygments__pygments.27649ebb.combine_file__i3d5fuml, pygments__pygments.27649ebb.func_basic__qjbbq1no, rich_3468, rich_3506, rich_4006
- `Right File - Syntax/Edit Error` (4): fastapi_13713, fastapi_14077, pygments__pygments.27649ebb.func_basic__bvcaqo4u, rich_3942
- `Wrong File` (6): fastapi_14487, fastapi_14962, fastapi_9555, rich_2943, rich_3535, rich_4077
- `Empty Diff` (0): —
- `Timeout / Turn Cap` (18): fastapi_11355, fastapi_14246, fastapi_14306, fastapi_14616, fastapi_14986, fastapi_15588, fastapi_15800, jawah__charset_normalizer.1fdd6463.pr_378, pygments__pygments.27649ebb.combine_file__av4fggvx, pygments__pygments.27649ebb.func_basic__d07lvn63, pygments__pygments.27649ebb.func_basic__l0w8mf0u, rich_3061, rich_3067, rich_3278, rich_3471, rich_3772, rich_3882, rich_3934

**G001 submitted**

- `Right File - Logic Miss` (10): fastapi_14455, fastapi_15588, pygments__pygments.27649ebb.combine_file__3cy6f464, pygments__pygments.27649ebb.combine_file__hsvifuvs, pygments__pygments.27649ebb.func_basic__bvcaqo4u, rich_3471, rich_3506, rich_3934, rich_3942, rich_4006
- `Right File - Syntax/Edit Error` (3): pygments__pygments.27649ebb.func_basic__d07lvn63, pygments__pygments.27649ebb.func_basic__l0w8mf0u, pygments__pygments.27649ebb.func_basic__qjbbq1no
- `Wrong File` (4): fastapi_14487, fastapi_14583, fastapi_9555, rich_3468
- `Empty Diff` (0): —
- `Timeout / Turn Cap` (24): fastapi_11355, fastapi_13713, fastapi_14246, fastapi_14297, fastapi_14306, fastapi_14360, fastapi_14419, fastapi_14463, fastapi_14616, fastapi_14962, fastapi_14986, fastapi_15800, jawah__charset_normalizer.1fdd6463.pr_378, pygments__pygments.27649ebb.combine_file__5xyqjwea, pygments__pygments.27649ebb.combine_file__7z1dwaqp, pygments__pygments.27649ebb.combine_file__av4fggvx, pygments__pygments.27649ebb.combine_file__gmjqtq8y, pygments__pygments.27649ebb.combine_file__i3d5fuml, rich_2943, rich_3061, rich_3278, rich_3535, rich_3772, rich_3882

**budget_28**

- `Right File - Logic Miss` (11): fastapi_14297, pygments__pygments.27649ebb.combine_file__gmjqtq8y, pygments__pygments.27649ebb.combine_file__hsvifuvs, pygments__pygments.27649ebb.combine_file__i3d5fuml, pygments__pygments.27649ebb.func_basic__bvcaqo4u, pygments__pygments.27649ebb.func_basic__qjbbq1no, rich_3061, rich_3278, rich_3471, rich_3506, rich_3934
- `Right File - Syntax/Edit Error` (1): rich_4006
- `Wrong File` (4): fastapi_14246, fastapi_14487, fastapi_9555, rich_3468
- `Empty Diff` (0): —
- `Timeout / Turn Cap` (24): fastapi_11355, fastapi_13713, fastapi_14306, fastapi_14419, fastapi_14455, fastapi_14583, fastapi_14616, fastapi_14962, fastapi_14986, fastapi_15588, fastapi_15800, jawah__charset_normalizer.1fdd6463.pr_378, pygments__pygments.27649ebb.combine_file__3cy6f464, pygments__pygments.27649ebb.combine_file__5xyqjwea, pygments__pygments.27649ebb.combine_file__7z1dwaqp, pygments__pygments.27649ebb.combine_file__av4fggvx, pygments__pygments.27649ebb.func_basic__d07lvn63, pygments__pygments.27649ebb.func_basic__l0w8mf0u, rich_2943, rich_3067, rich_3535, rich_3772, rich_3882, rich_3942

### Failure-mode takeaways

- **Largest bucket for all three:** `Timeout / Turn Cap` before `submit_patch` (clean59 **18** / G001 **24** / budget_28 **24**). Many of these leave a partial workspace patch, but never call `submit_patch`.
- **Next:** `Right File - Logic Miss` (clean59 **16** / G001 **10** / budget_28 **11**) — gold file touched, tests still fail.
- **Wrong File** stays material (clean59 **6** / G001 **4** / budget_28 **4**), e.g. clean59 `rich_4077` → `console.py` instead of `file_proxy.py`.
- **Syntax/Edit Error** is smaller once Timeout is primary (clean59 **4** / G001 **3** / budget_28 **1**), but mid-run `FileEditError` still appears on some submitted fails (e.g. clean59 `fastapi_14077`).
- **Empty Diff = 0** in this mutual-exclusive scheme: every empty workspace outcome also hit time/turn ceiling, so it lands in Timeout / Turn Cap.

## 3. Head-to-Head Diff Analysis (`G001`/`budget_28` Wins vs. `clean59` Wins)

### Scoreboard

- **G001 wins over clean59** (3): `fastapi_14077, rich_3067, rich_4077`
- **budget_28 wins over clean59** (4): `fastapi_14077, fastapi_14360, fastapi_14463, rich_4077`
- **clean59 wins over G001**: `—` — **none** (clean59’s 4 ext16 are subset of G001).
- **clean59 wins over budget_28**: `—` — **none**.
- **G001-only vs budget_28**: `rich_3067`
- **budget_28-only vs G001**: `fastapi_14360`, `fastapi_14463`

### Task-level narratives

#### `fastapi_14077`

- Outcomes: clean59=`Right File - Syntax/Edit Error` · G001=`SOLVED` · budget_28=`SOLVED`
- **clean59:** Edited the right files (`exception_handlers.py`, `openapi/utils.py`) but hit a mid-run `FileEditError` and submitted `status_code="422"` (string) instead of int `422`; tests failed.
- **G001:** Same two-file target, clean edits to `status_code=422` (int) with 0 FileEditErrors → resolved.
- **budget_28:** Also resolved with int `422` on `exception_handlers.py` (after a transient SyntaxError from a bad import edit that was repaired).

#### `rich_4077`

- Outcomes: clean59=`Wrong File` · G001=`SOLVED` · budget_28=`SOLVED`
- **clean59:** Mis-localized to `rich/console.py` (broadened `except ValueError`→`Exception` on `isatty`) and never touched gold `rich/file_proxy.py`; system-nudged but did not recover.
- **G001:** Immediately hypothesized `file_proxy.py`, added `FileProxy.isatty()` delegating to the underlying file → resolved in 12 tools.
- **budget_28:** Same correct localization to `file_proxy.py` + `isatty()` implementation → resolved.

#### `rich_3067`

- Outcomes: clean59=`Timeout / Turn Cap` · G001=`SOLVED` · budget_28=`Timeout / Turn Cap`
- **clean59:** Chased URL/tilde logic in wrong file `rich/style.py`, burned reads, hit 3.0 min timeout with no `submit_patch`.
- **G001:** Found tilde allowance belongs in `rich/highlighter.py` regex URL pattern; surgical edit + submit → resolved.
- **budget_28:** Burned all 28 turns / 17 `read_file`s exploring without any edit; empty diff + turn cap (regression vs G001).

#### `fastapi_14360`

- Outcomes: clean59=`Right File - Logic Miss` · G001=`Timeout / Turn Cap` · budget_28=`SOLVED`
- **clean59:** Right file `fastapi/dependencies/utils.py` but incomplete alias/`processed_keys` logic change → tests fail (Logic Miss).
- **G001:** Spent 18 reads / 24 turns without landing a durable patch; exceeded turns budget with empty diff.
- **budget_28:** Extra budget + focused edits on alias key handling in `dependencies/utils.py` → resolved (unique budget_28 win).

#### `fastapi_14463`

- Outcomes: clean59=`Right File - Logic Miss` · G001=`Timeout / Turn Cap` · budget_28=`SOLVED`
- **clean59:** Right file `fastapi/openapi/utils.py` but incorrect response-schema merge logic → Logic Miss.
- **G001:** Edited openapi utils (`deep_dict_update`→`update`) then hit 3.0 min timeout before a correct submit.
- **budget_28:** Added `import copy` and correct deep-copy / merge handling in `openapi/utils.py` → resolved (unique budget_28 win).

### clean59 exclusive wins

None against G001 or budget_28 on this /48 panel. clean59’s LB edge (0.08) is **not** explained by unique local solves here — it is the same 4 ext16 tasks, with **0** val32.

## 4. Actionable Takeaway for Tonight's 7:00 PM EST Submission Window

### Recommendation: **pair `clean59` (0.08 LB) + `budget_28` (8/48)** for the two Kaggle slots

**Why this pairing (from task-level overlap + failure modes only):**

1. **Widest local coverage among clean59×LoRA pairs:** `clean59 ∪ budget_28 = 8` unique solves vs `clean59 ∪ G001 = 7`. budget_28 strictly supersets clean59 and adds the two extra val32 fixes (`fastapi_14360`, `fastapi_14463`) that submitted G001 missed.
2. **ext16 is identical** across clean59 / G001 / budget_28 — slot diversity will **not** come from unseen-repo tasks. Keep clean59 as the public-LB anchor (0.08 observed); use budget_28 as the local-coverage challenger.
3. **Do not prefer arm4_2 as the no-LoRA slot over clean59** for LB: arm4_2 is 6/48 locally but only **0.05** public, and its ext16 is a **subset** of clean59 (misses `y2fy7fb3`).
4. **Submitted G001 (7/48, ref 59165460) is dominated locally by budget_28** except for `rich_3067`. If only one LoRA slot remains, budget_28 is the better challenger; accepting the `rich_3067` miss is cheaper than losing both fastapi extras.

### Still-unaddressed pattern after current ladder / 5-step work

- **Primary residual:** `Timeout / Turn Cap` before submit — **24/40** unsolved on budget_28 (and 24/41 on G001) vs **18/44** on clean59. Extra turns unlocked `fastapi_14360`/`14463` but did **not** shrink the unfinished-trajectory mass; `rich_3067` even regresses empty on budget_28.
- **Secondary residual:** `Right File - Logic Miss` (**11** on budget_28, **16** on clean59) — gold file often found; semantics still wrong. Budget lengthening alone does not clear this.
- **Tertiary:** Wrong-file localization on a sticky rich/fastapi subset (**4–6** tasks) — not solved by the current promote path.

**Tonight:** ship **clean59 + budget_28**. Do not burn the window waiting on another LoRA that only reshuffles Timeout↔Logic Miss; any further gain needs earlier submit discipline and/or a targeted locator/logic fix, not another blanket budget bump.

---

### Appendix: data roots (read-only)

- clean59 val32: `results/improvement_program_v1/candidate_exp_clean59_kaggle08_local48_val32_c*`
- clean59 ext16: `experiments/exp_clean59_kaggle08_local48/gate_c{0,1,2}`
- G001 val32: `results/improvement_program_v1/candidate_exp_G001_e4b_sft82_kaggle_val32_c*`
- G001 ext16: `experiments/exp_G002_rft_v2b/gate_g001_c{0,1,2}`
- budget_28 val32: `results/improvement_program_v1/candidate_exp_G001_budget_28_val32_c*`
- budget_28 ext16: `experiments/exp_G001_budget_28/gate_c{0,1,2}`
- arm4_2 val32/ext16: `results/.../candidate_exp_arm4_2_kaggle05_local48_val32_c*` + `experiments/exp_arm4_2_kaggle05_local48/gate_c*`

