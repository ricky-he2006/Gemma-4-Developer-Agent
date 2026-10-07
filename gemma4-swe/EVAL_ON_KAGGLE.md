# Free L2 evaluation on the Kaggle "Getting Started" notebook

The competition's Getting Started notebook runs the REAL harness — vLLM
tp=4 (LoRA enabled, `max_lora_rank=128`), the wheelhouse, the code graphs,
swegemma Phase 1 (agent) + Phase 2 (pytest verification) — against the 129
PUBLIC tasks, using budgets read from the agent's `eval_config.yaml`.
We hold the gold patches for those tasks locally, so every run is
self-scorable. **No official submission slot is consumed.** Only GPU-hours
(counted against the daily L4x4 allowance, not the 12h eval window).

## Recipe

1. **Copy & Edit** the Getting Started notebook.
2. **Add your agent as an input**: Notebook Settings → Add Input →
   Files → upload `submission_2.zip` (Kaggle auto-unzips inputs).
   Note the input path shown in the Inputs panel
   (`/kaggle/input/<you>/<slug>/...`).
3. **Point the agent dir at it** — find the cell that sets
   `AGENT_DIR = Path('/kaggle/working/sample_submission')` and change it
   to the unzipped input path (agent.yaml must be at that path's root —
   our zip satisfies that).
4. **Choose the task subset** — find
   `SAMPLE_TASKS = tasks[:2]` and replace with ONE of:

   Pilot (~25 min GPU, sanity-check the wiring):
   ```python
   SAMPLE_TASKS = tasks[:5]
   ```

   Frozen validation split — the promotion-gate measurement (~3 h GPU):
   ```python
   VAL_IDS = {
       "fastapi_11355", "fastapi_13713", "fastapi_14077", "fastapi_14246",
       "fastapi_14297", "fastapi_14306", "fastapi_14360", "fastapi_14419",
       "fastapi_14455", "fastapi_14463", "fastapi_14487", "fastapi_14583",
       "fastapi_14616", "fastapi_14851", "fastapi_14962", "fastapi_14986",
       "fastapi_15588", "fastapi_15745", "fastapi_15800", "fastapi_9555",
       "requests_6592", "requests_6757", "requests_7328", "requests_7502",
       "rich_2943", "rich_3061", "rich_3067", "rich_3278", "rich_3468",
       "rich_3471", "rich_3506", "rich_3535", "rich_3772", "rich_3882",
       "rich_3934", "rich_3942", "rich_4006", "rich_4077",
   }
   SAMPLE_TASKS = [t for t in tasks if t["instance_id"] in VAL_IDS]
   ```

5. **Run** (vLLM startup ~15 min, then 4.5 min/task worst case).
   Results land in `/kaggle/working/results/`.
6. **Score it** — add a final cell to dump the per-task results:
   ```python
   import json, pathlib
   rd = pathlib.Path('/kaggle/working/results')
   for p in sorted(rd.rglob('*')):
       if p.is_file() and p.suffix in ('.json', '.jsonl', '.txt'):
           print('=' * 20, p, '=' * 20)
           print(p.read_text()[:2000])
   ```
   (First run: inspect the actual result schema, then refine into a
   resolved-count / timing table. The gold data for cross-checking is
   in `data/splits/validation.jsonl` in this repo.)

## Rules that still apply

- The 38 validation tasks above are the FROZEN holdout: runs on them are
  go/no-go measurements only — never used to change prompts, data, or the
  adapter. Use the dev split (91 tasks, `data/splits/train.jsonl`) for
  iteration and debugging runs.
- Dev runs: swap `VAL_IDS` for the dev list (or `tasks[:20]`) freely.
- GPU budget: Kaggle notebooks cap at 12 h; the daily L4x4 allowance is
  typically ~20 h. A full 38-task run ≈ 3 h — fits comfortably; don't
  queue a dev run and the validation run in the same day unless the
  allowance is confirmed.

## What this replaces

- L2 on the DGX Spark (still valid, but the notebook IS the production
  serving config — prefer it).
- The Spark remains the LoRA **training** machine; its `verify_adapter.py`
  live gate can also run against this notebook's vLLM serve if you
  expose the port (otherwise do the live gate in a throwaway notebook
  cell calling the same OpenAI-compatible endpoint).
