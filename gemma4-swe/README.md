# gemma4-swe — Trajectory-Distilled SWE LoRA pipeline

Post-training + evaluation pipeline for the Gemma 4 Developer Agent
competition. Goal: >0.20 resolution on ~120 hidden tasks inside the global
12-hour budget, by fine-tuning `gemma-4-31b-it-qat-w4a16-ct` on
**efficient agent trajectories** — not on issue→patch pairs.

## Pipeline status (spec § -> file)

| § | Item | State |
|---|---|---|
| 2 | Baseline preserved | `submissions/submission_2/` + `submission_2.zip` (the current prompt-only best). Its official Kaggle score is the baseline row. `submissions/submission_1` = older analyzer control. |
| 3 | Frozen split | `local_verify/split.json` (91 dev / 38 val, stratified, deterministic) → materialized to `data/splits/{train,validation}.jsonl` by `scripts/make_splits.py`. **Val never used for training or tuning.** |
| 4,5A,6 | Oracle trajectories from dev tasks | `scripts/build_trajectories.py` — parses each gold patch, unpacks the real snapshot, and emits the exact harness interaction (triage → read → edit → targeted test → submit) with REAL tool outputs where producible (triage, file reads, submit size) and flagged simulated outputs elsewhere (pytest, edit diff). Trains on `train` split ONLY — val gold never enters training data. |
| 5C | Failure classification | `scripts/classify_failures.py` — consumes run records (`runs/<label>/*.json`, see `local_verify/eval_protocol.md`) or L2 trace dirs; emits the 9-category histogram + corrective-trajectory candidates. |
| 5B | Historical repo mining | NEXT — needs network + clones of fastapi/requests/httpx/rich. |
| 7 | Triage skill | `submissions/submission_2/skills/fast_triage/` (also inlined in the prompt). |
| 8 | LoRA training | `train/train_lora.py` + `train/config.yaml` — completion-only loss (assistant tokens only), auto-detected target modules, rank/alpha/dropout/lr/epochs from config, bf16, grad checkpointing, resume. **Runs on the DGX Spark.** |
| 9 | Adapter-effect gate | `eval/verify_adapter.py` — base vs adapter on fixed greedy prompts; fails loudly if the adapter is a no-op (guards the zeroed-LoRA vLLM bug). **Runs on the Spark.** |
| 13 | Ablations A–E | `eval/` runner reuses the L2 harness (Spark + Kaggle wheelhouse). Not built until training exists. |
| 14 | Promotion gates | `local_verify/eval_protocol.md` — val ≥0.25, p95 ≤4.5 min, timeout ≈0, submitted ≈100%. |

## Required before training (the three external inputs)

1. **Machine** — the DGX Spark (Linux, 128 GB unified): enough for bf16 31B
   + LoRA with gradient checkpointing at small batch.
2. **Weights** — Gemma 4 31B on that machine (competition QAT variant or
   bf16 base; the trainer takes a `model_path`).
3. **Wheelhouse** — Kaggle dataset
   `metric/gemma-4-developer-agent-wheelhouse` (41 wheels incl. vLLM, ADK,
   swegemma) for the L2 eval runs; `kaggle datasets download` it.

## Run order (once the machine is ready)

```bash
# 0. CPU-side, any machine (already runnable here):
python scripts/make_splits.py
python scripts/build_trajectories.py                 # dev trajectories only
python scripts/classify_failures.py --runs runs      # as data accumulates

# 1. Spark: serve the base model (vLLM, same flags as the Kaggle notebook),
#    then train:
python train/train_lora.py --config train/config.yaml --data data/trajectories
# 2. Gate: adapter must measurably change outputs before anything else
python eval/verify_adapter.py --base-url http://127.0.0.1:8000/v1 \
    --base-model gemma-4-31b-it-qat-w4a16-ct --adapter-model swe_lora
# 3. L2 eval: submission_3 = submission_2 + adapters/swe_lora (adapter: swe_lora)
#    run the frozen validation split; compare vs baseline per protocol.
```

## Rules (from the protocol, non-negotiable)

- Validation gold is never used to build training trajectories.
- Every simulated tool output in a trajectory is listed in that
  trajectory's `metrics.simulated_outputs`.
- A candidate only ships to Kaggle if it passes the promotion gate on the
  frozen validation split.
- No RL in this phase; DPO/GRPO only after SFT clears the gate.
