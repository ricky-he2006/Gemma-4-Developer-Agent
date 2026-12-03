# E4B Failure Deep Dive (`arm4_3 + e4b_onpolicy_v2` on `val38`, 5/32 = 15.6%)

**Audited Run:** `submissions/e4b_ttc_arm4_3_onpolicy_v2/` (`val38_arm4_3_onpolicy_v2`, `32` non-heldout `val38` tasks: `5` passing, `27` failing).
**Method:** 8 parallel read-only Gemini Flash subagents (1 control group on the 5 passing runs + 7 groups across all 27 failed runs), inspecting trajectories, patches, logs, and `task_results.jsonl` without feeding gold patches into recommendations.

---

## 1. Failure Taxonomy Summary (27 Failed Tasks)

| Category | Count | % of 27 Failures | Exact Task IDs |
|---|---:|---:|---|
| **`A_WRONG_FILE`** | **6** | **22.2%** | `fastapi_11355`, `fastapi_14246`, `rich_3067`, `rich_3535`, `rich_4077`, `rich_3468` |
| **`B_EMPTY_PATCH_LOOP`** | **5** | **18.5%** | `fastapi_15800`, `fastapi_14487`, `fastapi_14455`, `fastapi_14986`, `rich_2943` |
| **`C_EDIT_MECHANICS`** | **5** | **18.5%** | `rich_4006`, `rich_3772`, `rich_3278`, `fastapi_14360`, `fastapi_14583` |
| **`E_PREMATURE_SUBMIT`** | **5** | **18.5%** | `rich_3934`, `fastapi_14419`, `rich_3061`, `rich_3942`, `rich_3506` |
| **`D_LOGIC_EDGE_CASE`** | **3** | **11.1%** | `fastapi_15588`, `fastapi_9555`, `rich_3882` |
| **`F_COMPACTION_AMNESIA`** | **3** | **11.1%** | `fastapi_14962`, `fastapi_14306`, `fastapi_13713` |
| **Total** | **27** | **100.0%** | — |

---

## 2. Pass vs. Fail Behavioral Contrast

| Behavioral Signal | 5 Passing Tasks (Control) | 27 Failing Tasks |
|---|---|---|
| **Turns to Localization (grep hit / target read)** | **3.2** grep hit / **6.6** target read (4/5 hit on Turn 1–2) | Frequently stalled by literal `ExactSymbol` / `head - N` / truncated 150-line reads |
| **Turns to First Edit** | **10.6** avg (4/5 edited on Turn 7–8) | **20.5** avg among 21 tasks that edited; **6/27 (22.2%) never edited** |
| **Wrote `/tmp/repro.py`** | **5/5 (100%)** | **19/27 (70.4%)** |
| **`FileEditError` Rate** | **1/5 (20.0%)** tasks (2 no-op errors total) | **11/27 (40.7%)** tasks (**24** `FileEditError`s total) |
| **Empty Patch Rate** | **0/5 (0.0%)** (avg `4.8` changed lines) | **10/27 (37.0%)** (`0`-byte patches) |
| **Stage 2 Escalation Ran** | **0/5 (0.0%)** | Rarely triggered cleanly; when triggered, often inherited broken/empty state or re-submitted |

---

## 3. Full 27-Task Diagnostic Ledger

| Task ID | Category | `first_divergence_turn` | Tools | 1-Sentence Root Cause |
|---|---|---|---:|---|
| `fastapi_11355` | `A_WRONG_FILE` | Step 13 (`read_file` `utils.py` 1–100) | 61 | Repeatedly re-read lines 1–100 of `fastapi/dependencies/utils.py` 18 times instead of following `evaluate_forwardref` into `fastapi/_compat/`, then blindly patched `get_typed_annotation`. |
| `fastapi_14246` | `A_WRONG_FILE` | Step 6 (`read_file` `openapi/models.py`) | 24 | Ran literal `ExactSymbol` greps, guessed `fastapi/openapi/models.py` instead of `openapi/utils.py`/`_compat/`, and submitted after a missing-file pytest error. |
| `rich_3067` | `A_WRONG_FILE` | Step 3 (`grep -e 'URL' ./rich`) | 34 | Case-sensitive grep for `'URL'` locked onto `rich/style.py`, where it patched an unrelated fallback branch despite its pre-edit repro already passing. |
| `rich_3535` | `A_WRONG_FILE` | Step 6 (`read_file` `rich/highlighter.py`) | 60 | Guessed `rich/highlighter.py` after broken `head - 20` greps, then burned 60 tool calls on JSON-escaping errors and `/tmp/repro.py` `SyntaxError`s. |
| `rich_4077` | `A_WRONG_FILE` | Turn 9 / Step 13 (`edit_file` `rich/console.py`) | 18 | Read `rich/file_proxy.py` and saw `FileProxy` lacked `isatty()`, yet edited `Console.is_terminal` in `rich/console.py` and submitted despite failing repro and pytest. |
| `rich_3468` | `A_WRONG_FILE` | Step 6 (`read_file` `rich/file_proxy.py`) | 29 | Guessed `rich/file_proxy.py` after empty `'BrokenPipe'` grep without checking `rich/console.py`, looped on `edit_file` indentation, and submitted without a repro. |
| `fastapi_15800` | `B_EMPTY_PATCH_LOOP` | Step 11 (`edit_file` `fastapi/applications.py`) | 37 | Matching large multi-line `Doc()`/signature blocks caused 5 `FileEditError`s and 2 missing-param errors, trapping it in a read/edit loop until the 300s timeout. |
| `fastapi_14487` | `B_EMPTY_PATCH_LOOP` | Turn 5 / Step 6 (`cat > /tmp/repro.py`) | 66 | Fixated on creating/running an identical runtime `/tmp/repro.py` 24 times for a docs task without ever searching `docs/` or `docs_src/`. |
| `fastapi_14455` | `B_EMPTY_PATCH_LOOP` | Turn 4 / Step 7 (`read_file` `oauth2.py` 1–100) | 29 | Looped on duplicate truncated reads of `security/oauth2.py`, `security/base.py`, and `openapi/models.py` without grepping `openapi/utils.py`, then submitted empty. |
| `fastapi_14986` | `B_EMPTY_PATCH_LOOP` | Turn 3 / Step 6 (`read_file` `openapi/utils.py` 1–100) | 64 | Broken `head - 10` greps and unpaginated 150-line reads missed `applications.py`/`openapi/docs.py`, trapping it in a file-header read loop across 6 compactions. |
| `rich_2943` | `B_EMPTY_PATCH_LOOP` | Step 3 (`grep -e 'hashed cache'`) | 31 | Searched verbatim PR-title wording (`'hashed cache'`) and looped on 150-line headers; even after finding `Style.clear_meta_and_links`, never read past line 150. |
| `rich_4006` | `C_EDIT_MECHANICS` | Step 13 (`edit_file` `rich/cells.py`) | 13 | Edited `_split_text` instead of `split_graphemes` and spliced a duplicate `while True:` loop via a mismatched `old_string` boundary, causing `exit=124` timeout. |
| `rich_3772` | `C_EDIT_MECHANICS` | Step 31 (`edit_file` `rich/traceback.py`) | 28 | Partial `edit_file` replacement left trailing kwargs and an unmatched `)`, and the agent ignored `syntax_preflight`/`py_compile` `SyntaxError` before submitting. |
| `rich_3278` | `C_EDIT_MECHANICS` | Step 9 (`edit_file` `rich/ansi.py`) | 52 | Located `re_ansi` in `rich/ansi.py` but failed all 10 `edit_file` calls due to triple-quote/backslash escaping (`8` `FileEditError`s) until the 300s timeout. |
| `fastapi_14360` | `C_EDIT_MECHANICS` | Turn 35 / Step 52 (`edit_file` `dependencies/utils.py`) | 53 | Failed to paginate past line 150 to `request_params_to_args`, then closed `Dependant(...)` early in `get_flat_dependant`, leaving orphaned kwargs (`SyntaxError`, 5 `FileEditError`s). |
| `fastapi_14583` | `C_EDIT_MECHANICS` | Step 6 (`read_file` `tests/test_get_model_definitions...`) | 11 | Latched onto a test file and burned the 300s timeout on 4 huge `edit_file` attempts (`3` `FileEditError`s from double-escaping `\f` in a full-file `old_string`). |
| `rich_3934` | `E_PREMATURE_SUBMIT` | Step 11 (`edit_file` `rich/live.py`) | 12 | Speculatively edited `get_renderable()` without reproducing or reading `tests/test_live.py`, then ignored its own failing repro and submitted prematurely. |
| `fastapi_14419` | `E_PREMATURE_SUBMIT` | Turn 1 / Step 3 (`grep -e 'ExactSymbol'`) | 12 | Cargo-culted literal `ExactSymbol` grep, made an incomplete edit to `Dependant.cache_key`, ignored failing `/tmp/repro.py` and missing `tests/test_example.py`, and submitted on `py_compile`. |
| `rich_3061` | `E_PREMATURE_SUBMIT` | Step 21 (`read_file` `rich/style.py`) | 19 | Abandoned `rich/text.py` after literal grep for `'extend_tabs'` missed, escalated to `fresh_escalation_solver`, which saw missing `rich/test_style.py` and submitted 0 bytes. |
| `rich_3942` | `E_PREMATURE_SUBMIT` | Step 11 (`edit_file` `rich/default_styles.py`) | 30 | Guessed invalid bgcolor `'black2'`, corrupted `Markdown` docstring in `rich/markdown.py`, and called `submit_patch` after trivial instantiation checks without `pytest`. |
| `rich_3506` | `E_PREMATURE_SUBMIT` | Step 11 (`cat > /tmp/repro.py`) | 18 | Mocked `_split_cells` locally without importing `rich.segment.Segment`, issued a no-op `edit_file` (`FileEditError`), ignored `tests/test_example.py` exit 4, and submitted 0 bytes. |
| `fastapi_15588` | `D_LOGIC_EDGE_CASE` | Step 9 (`edit_file` `fastapi/sse.py`) | 64 | Dropped the existing null-byte check on `id`, omitted newline validation on `event`, and looped on a `/tmp/repro.py` testing `data` without running `tests/test_sse.py`. |
| `fastapi_9555` | `D_LOGIC_EDGE_CASE` | Step 30 (`edit_file` `dependencies/utils.py`) | 26 | Unwrapped `call` in `solve_dependencies` (bypassing `@cache` decorators) instead of fixing `Dependant` async/generator detection, and submitted after repro/pytest failed. |
| `rich_3882` | `D_LOGIC_EDGE_CASE` | Step 47 (`edit_file` `rich/prompt.py`) | 42 | Invented a nonexistent `Console.is_markup_enabled()` method, printed `str(error.message)` without enabling markup, and verified only against a fabricated `MockConsole`. |
| `fastapi_14962` | `F_COMPACTION_AMNESIA` | Turn 7 / Step 13 (`read_file` `utils.py` 1–100) | 44 | Context compactions (steps 20->21, 34->35, 46->48) erased prior findings on `serialize_response`/`jsonable_encoder` in `routing.py`, causing wrong-site edits in `request_response`. |
| `fastapi_14306` | `F_COMPACTION_AMNESIA` | Turn 11 / Step 15 (`edit_file` `exceptions.py`) | 64 | Context compaction right after a `FileEditError` erased its multi-file plan, trapping it in a 48-step `read_file` loop and submitting an incomplete patch missing `routing.py`. |
| `fastapi_13713` | `F_COMPACTION_AMNESIA` | Step 15 (`edit_file` `applications.py`) | 56 | Duplicated its own `FastAPI.__init__` insertion (`SyntaxError`), never ran `/tmp/repro.py`, and lost state across 5 compactions in a 41-`read_file` loop without wiring `openapi()`. |

---

## 4. Background `dev91` (`task-2349`) & Kaggle `59013644` Status
- **Kaggle `59013644`:** Still **`SubmissionStatus.PENDING`** as of `2026-11-28 15:50 EST`.
- **Background `dev91` (`task-2349`, `arm4_3 + e4b_onpolicy_v2`):** Currently at **`48 / 91`** tasks (`4/48 = 8.3%` overall; **`2 / 29 (6.9%)`** on unseen `dev91` tasks not in `e4b_onpolicy_v2_merged.jsonl`). Note: `task-2349` is still running the remaining `43` tasks; once it completes, the newly solved unseen `dev91` traces can be inspected for `onpolicy_v4`.

---

## 5. Top 3 Highest-Leverage, 100% Kaggle-Portable Fixes

1. **On-Policy `onpolicy_v4` SFT on Short, Verified, Anti-Loop Traces (Addresses `A`, `B`, `C`, `E` — up to 21 / 27 failures, 77.8%):**
   - **Why:** Our empirical tests (`P002`–`P005`) showed `e4b_onpolicy_v2` is tightly coupled to `arm4_3`'s prompt/tool distribution — prompt edits at inference time degrade localization (`70% -> 40%`), whereas `onpolicy_v2` itself only failed because its 79 training traces included noisy `35–69` tool runs with `FileEditError`s and `tests/test_example.py` artifacts.
   - **Fix:** Combine the cleanest `<= 25`-tool traces from `e4b_onpolicy_v2_merged.jsonl` + newly solved unseen `dev91` traces from `task-2349` (once finished) + clean `10–20` tool `arm4_3` rollouts, filtering out any trace containing `FileEditError`, `SyntaxError`, or `tests/test_example.py`, and train Attention-only LoRA (`rank=16`, `lr=2e-5`, `epochs=2`, matching `config_e4b_onpolicy_v3_pruned.yaml` to avoid `E006`'s 3-epoch `read_file` overfit).
   - **Concrete Tier-2 Test Plan:** Train `exp_P006_e4b_onpolicy_v4`, serve on `vllm-e4b-ttc-v3` (port `8010`), run the fixed 10-task Tier-2 slice (`5` FastAPI + `5` Rich) inside unmodified `arm4_3`, and promote to Tier 3 (`32` `val38` tasks) if it scores `>= 4/10` with `avg_tools <= 25` and `FileEditError <= 2`.

2. **ADK `skills/` Verification & Small-Hunk Edit Skill (Addresses `C_EDIT_MECHANICS`, `E_PREMATURE_SUBMIT` — 10 / 27 failures, 37.0%):**
   - **Why:** `adk_submission/discovery.py` natively supports ADK `skills/` (`SKILL.md` directories) in Kaggle submissions without modifying `arm4_3`'s core `baseline_solver.md` prompt. Across `val38`, `40.7%` of failing runs hit `FileEditError` (often from full-file `old_string`s or double-escaped `\f`/`\"`) and `18.5%` submitted after `tests/test_example.py` exit code 4 or `py_compile` `SyntaxError`.
   - **Fix:** Bundle a lightweight `skills/verify-and-edit/SKILL.md` instructing small `5–12` line `old_string` hunks and real `tests/test_*.py` discovery (`find tests -name '*<module>*'`) rather than literal `tests/test_example.py`.

3. **Compaction-Resilient State Anchor in `eval_config.yaml` / `escalation_solver.md` (Addresses `F_COMPACTION_AMNESIA`, `B_EMPTY_PATCH_LOOP` — 8 / 27 failures, 29.6%):**
   - **Why:** In `fastapi_14962`, `fastapi_14306`, `fastapi_13713`, and `fastapi_14986`, context compaction (~14k tokens) erased target file paths and line numbers, restarting 1–150 `read_file` loops.
   - **Fix:** Require emitting a compact 1-line state marker (`STATE: target=<path>:<lines> | edited=<Y/N> | pytest=<pass/fail>`) before/after `edit_file` in `onpolicy_v4` training traces so post-compaction turns retain exact coordinates.
