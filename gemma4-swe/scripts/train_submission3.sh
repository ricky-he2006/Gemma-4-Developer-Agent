#!/usr/bin/env bash
# Submission 3: LoRA on the current agent format, then package.
set -uo pipefail
ROOT="/home/rickyhe2006/Documents/Gemma-4-Developer-Agent"
REPO="$ROOT/gemma4-swe"
PY="$ROOT/.venv/bin/python"
cd "$REPO"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
mkdir -p logs

if docker ps --format '{{.Names}}' | grep -qx vllm-gemma; then
  docker stop vllm-gemma
  docker rm vllm-gemma || true
fi

if [[ -d adapters/swe_lora && ! -d adapters/swe_lora_v1 ]]; then
  mv adapters/swe_lora adapters/swe_lora_v1
fi

echo "training $(date --iso-8601=seconds)"
"$PY" train/train_lora.py --config train/config.yaml \
  --model-path "$ROOT/models/gemma-4-31B-it-qat-w4a16-ct" --qat \
  --data data/trajectories --out adapters/swe_lora
RC=$?
echo "TRAIN_EXIT=$RC"
if [[ $RC -ne 0 ]]; then
  echo "train_failed_rc_$RC" > logs/status.txt
  exit "$RC"
fi

"$PY" eval/verify_adapter.py --adapter-path adapters/swe_lora \
  | tee logs/gate_a_v3.log
"$PY" scripts/package_submission.py --adapter "$REPO/adapters/swe_lora"
echo "packaged $(date --iso-8601=seconds)"
echo "done_v3" > logs/status.txt
