# SB_015 complementary-localization SFT (queued)

- Pool: `pool_ids.json` (21 FEE-free traces, 0 val32/heldout overlap).
- Recipe target: Attention-only LoRA r16/a32, lr=2e-5, epochs=2 (match G001/onpolicy_v2; avoid E006 3-ep collapse).
- Do NOT train until SB_001/005 evals finish and GPU is free.
- Never include val32 / clean_heldout IDs.
