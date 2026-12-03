# Root Cause Analysis: `E005` & `E006` 100-Tool Loop Collapse

## Observed Symptom
- `E005` (MLP+Attn LoRA, 111 traces) and `E006` (Attn-only LoRA, 90 traces) both scored `0/10` on Tier 2 with `0/10` non-empty patches and `98.5`–`100.0` avg tool calls.
- Trajectory inspection (`fastapi_14077`, `rich_4077`, `rich_3471`) shows valid Gemma-4 tool-call syntax (`function_name`, `arguments`), **not** a formatting or schema bug:
  - `fastapi_14077`: called `read_file(fastapi/dependencies/utils.py)` ~95 times consecutively.
  - `rich_4077`: called `read_file(rich/console.py, start_line=1001, end_line=1000)` ~97 times consecutively.
  - `rich_3471`: called `read_file(rich/text.py, start_line=1020, end_line=1030)` ~95 times consecutively.

## Root Cause
1. **Over-training on pruned `read_file` transitions (`3` epochs at `lr=3e-5`):**
   - `E006` trained on `79` `v3_pruned` traces (avg `11.4` tools, where exploratory `read_file`s were stripped) + `5` NIM traces + `6` short FastAPI traces for `3` full epochs (`69` steps), driving held-out loss down to `0.366`–`0.501` (vs `0.482`–`0.603` on `e4b_onpolicy_v3_pruned`).
   - At `temperature=0.1` (near-greedy), once a `read_file` returned a non-matching range or partial view, the overfitted attention LoRA assigned highest probability to repeating `read_file` rather than transitioning to `edit_file`.
2. **Data-distribution fix for `exp_P001_e4b_sft84`:**
   - Use the **unpruned** `e4b_onpolicy_v2_merged.jsonl` (`79` traces, avg `35.2` tools, which produced our `5/32` baseline) + the `5` new clean `dev91_nim_clean.jsonl` traces (`84` traces total), with `epochs: 2` (instead of `3`) and `lr: 2.0e-5` to prevent greedy `read_file` loop overfitting.
