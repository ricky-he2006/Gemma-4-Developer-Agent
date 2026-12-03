# exp_G002_rft_v2b results

## Dataset
- G00182=82 (100% retention), Pass8 new short wins=5, Super=0, heldout=0, total=87
- Pass8 IDs: rich_2725, rich_3470, rich_3518, fastapi_14372, requests_6644
- Usable under max_len 8192: 48/87

## LoRA
- init: adapters/exp_G001_e4b_sft82
- rank 16, alpha 32, q/k/v/o_proj, max_len 8192
- out: adapters/exp_G002_rft_v2b/

## Eval budgets
max_tool_calls=24, max_turns=24, max_time_minutes=3, timeout_seconds=30
ADK_VALIDATION=OK

## Scores
- G001 val32: 3/32
- v2b val32: 0/32
- G001 gate16: 4/16
- v2b gate16: 3/16
- Decision: REJECT
