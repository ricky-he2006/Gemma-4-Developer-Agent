#!/usr/bin/env bash
# Immediate probe -> train -> Gate A (vLLM must already be down).
set -uo pipefail

ROOT="/home/rickyhe2006/Documents/Gemma-4-Developer-Agent"
REPO="$ROOT/gemma4-swe"
PY="$ROOT/.venv/bin/python"
CHECKPOINT="$ROOT/models/gemma-4-31B-it-qat-w4a16-ct"
LOG_DIR="$REPO/logs"
mkdir -p "$LOG_DIR"
cd "$REPO"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

stamp() { echo "$*" >"$LOG_DIR/status.txt"; echo "[$(date '+%F %T')] STATUS: $*"; }

# Real daytime server only (comm=/docker name). Never match our own argv text.
if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx vllm-spark \
   || ps -eo comm= | grep -qx 'VLLM::EngineCore' \
   || ps -eo args= | grep -E '^(/usr/bin/python3|/usr/local/bin/python) .*/vllm serve' >/dev/null; then
  stamp "aborted_vllm_up"
  echo "FATAL: vLLM still running — refuse to load model"
  exit 2
fi

if [[ "${SKIP_PROBE:-0}" != "1" ]]; then
  stamp "probing"
  "$PY" train/probe_model.py --model-path "$CHECKPOINT" --qat \
    --sample data/trajectories/fastapi_15589.json \
    >"$LOG_DIR/probe_model.log" 2>&1
  echo "PROBE_EXIT=$?" >>"$LOG_DIR/probe_model.log"

  if ! grep -q "READY TO TRAIN" "$LOG_DIR/probe_model.log"; then
    stamp "probe_failed"
    exit 1
  fi
else
  log_skip() { echo "[$(date '+%F %T')] SKIP_PROBE=1 — using prior READY TO TRAIN"; }
  log_skip
  if ! grep -q "READY TO TRAIN" "$LOG_DIR/probe_model.log"; then
    stamp "probe_failed"
    echo "FATAL: SKIP_PROBE set but no prior READY TO TRAIN"
    exit 1
  fi
fi

stamp "training"
START=$(date +%s)
set +e
"$PY" train/train_lora.py --config train/config.yaml \
  --model-path "$CHECKPOINT" --qat \
  --data data/trajectories --out adapters/swe_lora \
  >"$LOG_DIR/train_lora.log" 2>&1
RC=$?
set -e
echo "TRAIN_EXIT=$RC START=$START END=$(date +%s)" >>"$LOG_DIR/train_lora.log"

# Treat CUDA OOM strings OR kernel OOM-killer (exit 137) as OOM.
is_oom() {
  [[ $RC -eq 137 ]] || grep -qiE "out of memory|CUDA out of memory|torch.OutOfMemoryError|Killed" "$LOG_DIR/train_lora.log"
}

if [[ $RC -ne 0 ]] && is_oom; then
  if grep -q '^MAX_LEN = 16384' train/train_lora.py; then
    stamp "oom_retry_maxlen_8192"
    sed -i 's/^MAX_LEN = 16384/MAX_LEN = 8192/' train/train_lora.py
    set +e
    "$PY" train/train_lora.py --config train/config.yaml \
      --model-path "$CHECKPOINT" --qat \
      --data data/trajectories --out adapters/swe_lora \
      >>"$LOG_DIR/train_lora.log" 2>&1
    RC=$?
    set -e
    echo "TRAIN_EXIT_RETRY1=$RC" >>"$LOG_DIR/train_lora.log"
  fi
fi

if [[ $RC -ne 0 ]] && is_oom; then
  if grep -q 'grad_accum: 8' train/config.yaml; then
    stamp "oom_retry_grad_accum_16"
    sed -i 's/grad_accum: 8/grad_accum: 16/' train/config.yaml
    set +e
    "$PY" train/train_lora.py --config train/config.yaml \
      --model-path "$CHECKPOINT" --qat \
      --data data/trajectories --out adapters/swe_lora \
      >>"$LOG_DIR/train_lora.log" 2>&1
    RC=$?
    set -e
    echo "TRAIN_EXIT_RETRY2=$RC" >>"$LOG_DIR/train_lora.log"
  fi
fi

if [[ $RC -ne 0 ]]; then
  stamp "train_failed_rc_$RC"
  exit "$RC"
fi

stamp "gate_a"
"$PY" eval/verify_adapter.py --adapter-path adapters/swe_lora \
  >"$LOG_DIR/gate_a.log" 2>&1
if grep -q "STATIC OK" "$LOG_DIR/gate_a.log"; then
  stamp "done_ok"
  exit 0
fi
stamp "gate_a_failed"
exit 1
