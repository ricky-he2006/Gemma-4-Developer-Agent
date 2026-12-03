#!/usr/bin/env bash
# Start a dedicated vLLM for CAT r32 / soft merges AFTER Codex container is stopped.
# Does NOT kill Codex — caller must confirm GPU free and optionally stop container manually
# only if Codex run_m001_m002 has fully exited.
set -euo pipefail
ROOT=/home/rickyhe2006/Documents/Gemma-4-Developer-Agent
NAME=${1:-vllm-e4b-sandbox}
PORT=${2:-8010}
ADAPTER_HOST=${3:-$ROOT/adapters/exp_SB_003_cat_r32}
ADAPTER_NAME=${4:-exp_SB_003_cat_r32}

if ps aux | grep -E 'run_provenanced|exp_M001|exp_M002|/tmp/run_m001_m002' | grep -v grep >/dev/null; then
  echo "REFUSING: Codex GPU jobs still active"
  exit 2
fi

# Prefer reusing existing container if it already serves needed modules
if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "Container $NAME already running"
  exit 0
fi

# If Codex container still up but idle, leave it — caller decides.
docker run -d --name "$NAME" --gpus all \
  -p ${PORT}:8000 \
  -v "$ROOT/models/gemma-4-E4B-it-qat-w4a16-ct:/model:ro" \
  -v "$ADAPTER_HOST:/adapters/target:ro" \
  -v "$ROOT/adapters/e4b_onpolicy_v2:/adapters/v2:ro" \
  -v "$ROOT/adapters/exp_G001_e4b_sft82:/adapters/g001:ro" \
  vllm/vllm-openai:latest \
  /model \
  --served-model-name gemma-4-e4b-it-qat-w4a16-ct \
  --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.45 \
  --max-model-len 32768 \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --enable-lora \
  --lora-modules ${ADAPTER_NAME}=/adapters/target e4b_onpolicy_v2=/adapters/v2 exp_G001_e4b_sft82=/adapters/g001 \
  --max-lora-rank 128

echo "Started $NAME on port $PORT"
