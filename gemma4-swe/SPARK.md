# SPARK runbook — training the `swe_lora` adapter

One machine (DGX Spark, Linux aarch64, 128 GB unified), one goal:
a PEFT adapter in `adapters/swe_lora/` that measurably changes the
base model's SWE behavior, verified by two automated gates.

## 0. Pre-conditions (check before anything else)

| Input | Where it comes from |
|---|---|
| This repo | GitHub clone — must contain `data/trajectories/*.json` (91 train trajectories, built on the dev machine by `scripts/build_trajectories.py`) |
| Gemma 4 31B checkpoint | competition QAT variant (`gemma-4-31b-it-qat-w4a16-ct`) → set `--qat`; or plain bf16 base → no flag. If you only have the Kaggle notebook input, get the checkpoint files onto the Spark first (kaggle download / rsync). |
| Python deps | torch + transformers are assumed present (vLLM env). Add: `pip install peft safetensors pyyaml` (plus `bitsandbytes` only if `--qat`). |

## 1. Pre-flight (minutes, not hours)

```bash
cd gemma4-swe
python train/probe_model.py --model-path /path/to/gemma-4-31b \
    [--qat] \
    --sample data/trajectories/fastapi_15588.json
```

It must print: checkpoint loads, ≥4 real LoRA target modules, memory
projection <120 GB, and a rendered trajectory sample with a nonzero
loss-bearing token count. **Read the rendered sample** — if the tool
calls do not look like what the harness emits, set
`RENDER_TOOLCALLS = "inline"` at the top of `train/train_lora.py` and
re-probe. Only then is training trustworthy.

## 2. Train

```bash
python train/train_lora.py --config train/config.yaml \
    --model-path /path/to/gemma-4-31b [--qat] \
    --data data/trajectories \
    --out adapters/swe_lora
```

- 91 trajectories, batch 1 × grad_accum 8, ~1.5 epochs → a few hours.
- Watch the first log line: `trainable params: ... (X%)` — X must be
  nonzero and small (<5%). If it is 0.00%, target modules were wrong.
- Intermittent OOM at step 1: set `grad_accum: 16`, `epochs: 1`.
- Crash/resume: re-run with `--resume <checkpoint dir>`.

## 3. Gate A — adapter is real (static, no server)

```bash
python eval/verify_adapter.py --adapter-path adapters/swe_lora
```

Fails loudly if the LoRA tensors are zero or missing.

## 4. Gate B — adapter is effective when served (live)

Serve base + adapter with vLLM (same flags as the Kaggle notebook,
plus the adapter registered):

```bash
vllm serve /path/to/gemma-4-31b \
    --served-model-name gemma-4-31b-it-qat-w4a16-ct \
    --enable-lora --lora-modules swe_lora=/abs/path/adapters/swe_lora \
    --max-lora-rank 128 --max-model-len 32768 \
    --tool-call-parser gemma4 --tensor-parallel-size 1
```

```bash
python eval/verify_adapter.py --adapter-path adapters/swe_lora \
    --base-url http://127.0.0.1:8000/v1 \
    --base-model gemma-4-31b-it-qat-w4a16-ct \
    --adapter-model swe_lora
```

Must end in `GATE PASSED`. Identical outputs + zero logprob delta is the
zeroed-LoRA signature — stop, fix serving, do not proceed.

## 5. Ship the artifact

```bash
git add adapters/swe_lora && git commit -m "swe_lora v1" && git push
```

When the promotion gate passes, package submission_3 (submission_2 +
`adapters/swe_lora` + `adapter:` key) on the dev machine, then refresh the
root `submission.zip` — Kaggle requires the upload to be named exactly
`submission.zip` (see the CONVENTION note in `make_zip.py`).

(or `rsync` the directory back to the dev machine.) Then:
- L2 eval on the frozen validation split (submission_3 =
  submission_2 + `adapters/swe_lora`), compared against the submission_2
  baseline per `local_verify/eval_protocol.md`.
- Only if the promotion gate passes (val ≥0.25, p95 ≤4.5 min, timeouts
  ≈0, ~100% submitted) does anything get zipped for Kaggle.

## 6. If it underperforms

- `scripts/classify_failures.py --runs runs` on the L2 trace records →
  histogram tells you WHICH behavior to retrain (localization vs edit
  quality vs stopping).
- Levers in order: more/better trajectories (historical mining §5B,
  corrective pairs from failures) > rank 16→32 > epochs 1.5→2 >
  learning rate within 5e-5..2e-4.
- Do NOT touch the frozen validation split to fix numbers.
