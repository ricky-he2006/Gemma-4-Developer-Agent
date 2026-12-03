# Solve vs Near-Miss Autopsy (CPU / read-only)

_Generated from trajectory logs + generated diffs. No vLLM/PyTorch/Docker evals; `run_ladder.py` untouched; protected assets untouched. Output path only._

**Primary corpus:** `g001_budget_28` (8/48) — val32 under `results/improvement_program_v1/candidate_exp_G001_budget_28_val32_c*` + ext16 under `experiments/exp_G001_budget_28/gate_c{0,1,2}`.  
**Failure buckets** follow `experiments/failure_analysis/G001_VS_CLEAN59_FAILURE_DIFF.md` (budget_28: 11 Logic Miss / 24 Timeout).  
**Turn definition:** 1-indexed count of ATIF steps that contain ≥1 `tool_calls` entry (“tool-turn”). Compaction = any step with `prompt_tokens > 14,336`.

---

## PART 1 — Ladder Status & Tonight’s Upload Candidate

### `exp_ladder_b35_portable` (Steps 1–5)

| Step | Candidate | val32 | ext16 | /48 | 120h | Flag | Promote |
|---|---|---:|---:|---:|---:|---|---|
| 1 | `exp_G001_b35_6tools_t02` | 0/32 | 4/16 | **4/48** | 6.36h | SAFE | NO |
| 2 | `exp_G001_b35_6tools_calibrated` | 3/32 | 3/16 | **6/48** | 6.97h | SAFE | NO |
| 3 | `exp_clean59_b35_6tools_calibrated` | 1/32 | 4/16 | **5/48** | 6.05h | SAFE | NO |
| 4 | `exp_clean59_skills_repolens_patchcheck` | 4/32 | 4/16 | **8/48** | 5.99h | SAFE | NO (FEE=22 > budget_28 FEE=13) |
| 5 | `exp_hybrid_g001_clean59_reviewer` | 3/32 *(in flight)* | — | — | — | — | running; **do not touch** |

### Baselines

| Candidate | val32 | ext16 | /48 | 120h | Flag | Notes |
|---|---:|---:|---:|---:|---|---|
| **`g001_budget_28`** | 4/32 | **4/16** | **8/48** | **5.09h** | **SAFE** | Local G001 LoRA promote; not submitted |
| **`e4b_ttc_arm4_2_clean59`** | 0/32 | **4/16** | **4/48** | 4.39h | SAFE | Kaggle public **0.08** |
| G001 sft82 challenger | 3/32 | 4/16 | 7/48 | 4.23h | SAFE | Kaggle PENDING ref 59165460 |

### Tonight’s submission-slot holder

Gate: max `/48` among candidates with `ext16 ≥ 4/16` and `120h_flag == SAFE (≤ 9.5h)`.

| Contender | /48 | ext16 | 120h | SAFE? |
|---|---:|---:|---:|---|
| **`g001_budget_28`** | **8** | 4/16 | **5.09h** | YES |
| **`exp_clean59_skills_repolens_patchcheck`** | **8** | 4/16 | 5.99h | YES |

**Tie on `/48` at 8.** Both clear `ext16≥4` and SAFE.  
**Slot pick:** `g001_budget_28` — same peak score, **tighter 120h projection (5.09 vs 5.99)**, already the designated local G001 promote.  
`clean59_skills` is the equal-score no-LoRA alternate (different solves: +`rich_3278`, +`d07lvn63`; misses `rich_4077` / `click.pr_2555` vs budget_28).

No completed b35 step beat 8/48. Step 5 hybrid not finished — excluded from tonight’s pick.

---

## PART 2 — Contrasting Solved vs Near-Misses (`budget_28`)

### 1. Solved-Task Behavioral Fingerprint (8 solves)

| task_id | First `edit_file` (tool-turn) | Total tool calls | `pytest` before `submit_patch` | ADK compaction (>14,336)? |
|---|---:|---:|---|---|
| `fastapi_14077` | 5 | 25 | **Yes** | No (max 12,246) |
| `fastapi_14360` | 9 | 11 | **No pytest at all**; no `submit_patch` (harness harvested workspace) | No (12,728) |
| `fastapi_14463` | 6 | 11 | **Yes** | No (10,972) |
| `rich_4077` | 8 | 18 | No explicit `submit_patch`; **pytest before end = Yes** | No (10,370) |
| `pygments__…y2fy7fb3` | 4 | 15 | **Yes** | **Yes** (max 14,644) |
| `pallets__click…pr_2555` | 4 | 14 | **Yes** (submit×2) | No (8,827) |
| `pygments__…hhmo7irk` | 6 | 14 | No `submit_patch`; **pytest before end = Yes** | No (8,434) |
| `pygments__…uv24jeqg` | 8 | 20 | No `submit_patch`; **pytest before end = Yes** | No (8,849) |

**Solved fingerprint:** first edit at tool-turn **4–9** (median **6**); mean **16.0** tools; **7/8** ran `pytest` before finish; compaction rare (**1/8**). Contrast: near-miss timeouts often first-edit **>15** or **never**.

---

### 2. Autopsy — 11 `Right File - Logic Miss` (closest to flipping)

| task_id | Tag | Evidence (diff vs prompt/gold) |
|---|---|---|
| `fastapi_14297` | **Contract / Error-String / Signature Mismatch** | Right `fastapi/_compat/v2.py::serialize_sequence_value`. Agent unwraps `Optional[Sequence]` via `Union` but sets `origin_type = non_none_args[0]` instead of gold `get_origin(union_arg) or union_arg`. Near-miss (~0.74 similarity). |
| `pygments__…gmjqtq8y` | **Contract / Error-String / Signature Mismatch** | Touched `terminal256.py` EscapeSequence but only whitespace / `+ 10` formatting — no semantic ANSI-code fix. Pytest green on agent `test_example` yet wrong vs expected colors. |
| `pygments__…hsvifuvs` | **Incomplete Parallel Path** | Prompt: fix **IniLexer and SystemdLexer** `analyse_text`. Agent only rewrote `IniLexer.analyse_text`; SystemdLexer untouched. |
| `pygments__…i3d5fuml` | **Contract / Error-String / Signature Mismatch** | Edited `lexers/__init__.py::guess_lexer` with broken `and`/`or` precedence + ad-hoc `@LANG` scoring; not the Ragel/ANTLR analyse contracts. |
| `pygments__…bvcaqo4u` | **Contract / Error-String / Signature Mismatch** | Right `groff.py::_define_colors` (None-skip + `bgr`→`rgb`) still mismatches gold ordering/format expectations. |
| `pygments__…qjbbq1no` | **Post-Compaction Edit Drift** | Prompt = `VelocityLexer.analyse_text`; after `prompt_tokens=15,028` agent edited **`ErbLexer.analyse_text`** in the same file and wrongly added `self`. |
| `rich_3061` | **Post-Compaction Edit Drift** | Late first edit at turn **17**; max prompt 14,727. Partial reinvent of `extend_tabs` without gold `Span.extend`; further edit after threshold. |
| `rich_3278` | **Contract / Error-String / Signature Mismatch** | Right `rich/ansi.py` regex. Gold adds `(?:\x1b[0-?])\|`; agent mutated the existing class. (`clean59_skills` later solved this.) |
| `rich_3471` | **Contract / Error-String / Signature Mismatch** | Right `append_tokens` but `if style:`→`if style is not None:` instead of gold `content = strip_control_codes(content)`. |
| `rich_3506` | **Contract / Error-String / Signature Mismatch** | Right `_split_cells` double-width branch rewritten incorrectly vs gold cut logic. |
| `rich_3934` | **Incomplete Parallel Path** | Only `rich/live.py` (wrong init `ValueError` + deleted `_alt_screen`). Gold needs `live.py` stop-guard on `last_render_height` **and** `live_render.py::last_render_height`. |

#### Tag counts (Section 2)

| Tag | n |
|---|---:|
| **Contract / Error-String / Signature Mismatch** | **7** |
| Incomplete Parallel Path | 2 |
| Post-Compaction Edit Drift | 2 |
| Unverified Edit (no targeted pytest) | **0** *(all 11 ran ≥1 `pytest`, usually `tests/test_example.py`)* |

---

### 3. Autopsy — 24 `Timeout / Turn Cap`

Exclusive split priority: **(a) zero-edit → (b) late-edit (first `edit_file` after turn 15) → (c) post-submit / identical-tool loops (≥3 identical calls or ≥2 `submit_patch`) → residual**.

#### (a) Zero-edit timeouts — **7/24** (never called `edit_file`)

| task_id | tools | notes |
|---|---:|---|
| `fastapi_14306` | 26 | 24× `read_file` thrash; compaction |
| `jawah__charset_normalizer…pr_378` | 26 | read/repro loops; compaction |
| `pygments__…3cy6f464` | 28 | **28× identical greps** (pure thrash) |
| `pygments__…d07lvn63` | 28 | 15× same `read_file` markup.py; *(clean59_skills later solved)* |
| `rich_3067` | 28 | regression vs G001-24; style/text reads only |
| `rich_3772` | 1 | early session timeout |
| `rich_3882` | 5 | early session timeout |

**5/7** also show ≥3 identical tool repeats (read/grep thrashing).

#### (b) Late-edit timeouts — **5/24** (first `edit_file` after turn 15)

| task_id | first_edit | tools | notes |
|---|---:|---:|---|
| `fastapi_11355` | 19 | 22 | turn-cap; repeated reads |
| `fastapi_14419` | 16 | 21 | compaction; edit at/after threshold |
| `fastapi_14455` | 16 | 25 | compaction; no submit |
| `pygments__…7z1dwaqp` | 20 | 23 | compaction |
| `rich_3535` | 17 | 27 | turn-cap; multiple post-threshold edits |

#### (c) Post-submit / tool loops — **9/24** (early edit ≤15, but identical-call loops; **0** had repeated `submit_patch` — loops are read/edit, never finish-submit)

`fastapi_13713`, `fastapi_14583`, `fastapi_14962`, `fastapi_15588`, `fastapi_15800`, `pygments__…av4fggvx`, `pygments__…l0w8mf0u`, `rich_2943`, `rich_3942`

Examples: `fastapi_14583` 8× identical `edit_file` + 7× identical `read_file`; `l0w8mf0u` 7× identical edit; `av4fggvx` 5× identical edit after compaction.

#### Residual (early edit, no ≥3 identical loop) — **3/24**

`fastapi_14616` (first_edit=8), `fastapi_14986` (5), `pygments__…5xyqjwea` (13) — edited but burned remaining turns/time without `submit_patch` (often post-compaction drift).

#### Section 3 counts

| Bucket | n | Share of 24 |
|---|---:|---:|
| (a) Zero-edit | **7** | 29% |
| (b) Late-edit (>15) | **5** | 21% |
| (c) Tool loops (no submit) | **9** | 38% |
| Residual early-edit no-loop | 3 | 12% |
| **(a)+(b) = no early durable edit** | **12** | **50%** |
| Compaction on timeout set | 17 | 71% |

---

### 4. Top 2 Concrete, Zero-Overfit Fixes for Tomorrow’s Final Slot

Driven strictly by Section 2–3 counts. No G001 sensitive prompt-text edits.

#### Fix A — `G001` LoRA leader (`budget_28` / frozen `exp_G001_e4b_sft82`)

**Highest-yield lever:** `eval_config.yaml` **anti-thrash tool policy** (not prompt text):  
(1) **identical-call breaker** after 2 duplicate successful `read_file`/`run_command`/`edit_file` signatures, and  
(2) **edit deadline** — if no successful `edit_file` by tool-turn **12**, force escalation / stop read-only exploration.

**Why (counts):** Timeouts are **24/40** unsolved vs Logic Miss **11**. Exclusive (a)+(b)+(c) = **21/24** timeouts. Solved tasks edit by turn **≤9**; zero-edit+late-edit alone = **12** tasks. Extra turn budget already failed to clear this mass (`rich_3067` empty at 28). Cross-adapter reviewer (ladder Step 5) is the alternate listed lever but is still in flight and not yet proven above 8/48 — policy against thrash is the count-maximal, prompt-safe fix.

#### Fix B — `clean59` no-LoRA generalist

**Highest-yield lever:** extend the existing **`patchcheck` skill** (already in `exp_clean59_skills_repolens_patchcheck`) with a **pre-submit contract/twin-path checklist**:  
- Prompt-mentioned sibling symbols must appear in the diff (`IniLexer`↔`SystemdLexer`, `live.py`↔`live_render.py`, `@overload`/`__all__`/`docs_src` when named).  
- Diff must change non-whitespace semantics matching prompt error/status/default tokens.

**Why (counts):** Section 2 is dominated by **Contract mismatch (7/11)** + **Incomplete Parallel Path (2/11)** = **9/11** near-flips — these already found the right file and ran pytest, so they are the closest /48 gains. Skills already lifted clean59 **4→8/48** and uniquely flipped budget_28 Logic-Miss `rich_3278` + Timeout `d07lvn63`; twin/contract patchcheck is the natural next increment without a LoRA.

---

## Appendix — Solve-set contrast (upload-relevant)

| task_id | budget_28 | clean59_skills |
|---|---|---|
| `fastapi_14077` | SOLVED | SOLVED |
| `fastapi_14360` | SOLVED | SOLVED |
| `fastapi_14463` | SOLVED | SOLVED |
| `rich_4077` | SOLVED | — |
| `rich_3278` | Logic Miss | **SOLVED** |
| `click.pr_2555` | SOLVED | — |
| `pygments…d07lvn63` | Timeout (zero-edit) | **SOLVED** |
| `pygments…y2fy7fb3/hhmo7irk/uv24jeqg` | SOLVED | SOLVED |

Union of the two 8/48 candidates covers **10** distinct local solves — complementarity for a dual-slot strategy, not for a single zip.
