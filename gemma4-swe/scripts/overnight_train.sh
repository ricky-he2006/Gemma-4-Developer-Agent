#!/usr/bin/env bash
# Wait until daytime vLLM is down, then probe + train + Gate A.
# Does NOT kill vLLM. Polls every 15 minutes per SPARK hard rules.
# Allowed OOM mitigations (in order): MAX_LEN 16384->8192, then grad_accum 8->16.
set -euo pipefail

ROOT="/home/rickyhe2006/Documents/Gemma-4-Developer-Agent"
REPO="$ROOT/gemma4-swe"
PY="$ROOT/.venv/bin/python"
CHECKPOINT="$ROOT/models/gemma-4-31B-it-qat-w4a16-ct"
LOG_DIR="$REPO/logs"
mkdir -p "$LOG_DIR"
MASTER="$LOG_DIR/overnight_$(date +%Y%m%d).log"
TRAIN_LOG="$LOG_DIR/train_lora.log"
PROBE_LOG="$LOG_DIR/probe_model.log"
GATE_LOG="$LOG_DIR/gate_a.log"
STATUS="$LOG_DIR/status.txt"

exec >>"$MASTER" 2>&1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
stamp() { echo "$*" >"$STATUS"; log "STATUS: $*"; }

vllm_up() {
  # Real daytime server only (comm=/docker name). Never match our own argv text.
  docker ps --format '{{.Names}}' 2>/dev/null | grep -qx vllm-spark \
    || ps -eo comm= | grep -qx 'VLLM::EngineCore' \
    || ps -eo args= | grep -E '^(/usr/bin/python3|/usr/local/bin/python) .*/vllm serve' >/dev/null
}

log "overnight_train starting; waiting for vLLM to stop"
stamp "waiting_for_vllm"
while vllm_up; do
  log "vLLM still up — sleeping 15m (will not kill it)"
  sleep 900
done
log "vLLM confirmed DOWN — beginning probe"
stamp "probing"

cd "$REPO"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Keep intentional OOM mitigation MAX_LEN=8192 if already applied.
log "MAX_LEN=$(grep -E '^MAX_LEN = ' train/train_lora.py | head -1)"

"$PY" train/probe_model.py --model-path "$CHECKPOINT" --qat \
  --sample data/trajectories/fastapi_15589.json \
  | tee "$PROBE_LOG"

if ! grep -q "READY TO TRAIN" "$PROBE_LOG"; then
  stamp "probe_failed"
  log "FATAL: probe did not print READY TO TRAIN — see $PROBE_LOG"
  exit 1
fi
log "probe OK — starting training"
stamp "training"

run_train() {
  "$PY" train/train_lora.py --config train/config.yaml \
    --model-path "$CHECKPOINT" --qat \
    --data data/trajectories --out adapters/swe_lora \
    2>&1 | tee "$TRAIN_LOG"
}

START_TS=$(date +%s)
set +e
run_train
TRAIN_RC=$?
set -e

# Treat CUDA OOM strings OR kernel OOM-killer (exit 137) as OOM.
is_oom() {
  [[ $TRAIN_RC -eq 137 ]] || grep -qiE "out of memory|CUDA out of memory|torch.OutOfMemoryError|Killed" "$TRAIN_LOG"
}

# OOM mitigation 1: MAX_LEN 16384 -> 8192 (only allowed training adjustment)
if [[ $TRAIN_RC -ne 0 ]] && is_oom; then
  if grep -q '^MAX_LEN = 16384' train/train_lora.py; then
    log "OOM detected — applying allowed fix #1: MAX_LEN 16384 -> 8192"
    stamp "oom_retry_maxlen_8192"
    sed -i 's/^MAX_LEN = 16384/MAX_LEN = 8192/' train/train_lora.py
    set +e
    run_train
    TRAIN_RC=$?
    set -e
  fi
fi

# OOM mitigation 2: grad_accum 8 -> 16 in config.yaml
if [[ $TRAIN_RC -ne 0 ]] && is_oom; then
  if grep -q 'grad_accum: 8' train/config.yaml; then
    log "OOM detected — applying allowed fix #2: grad_accum 8 -> 16"
    stamp "oom_retry_grad_accum_16"
    sed -i 's/grad_accum: 8/grad_accum: 16/' train/config.yaml
    set +e
    run_train
    TRAIN_RC=$?
    set -e
  fi
fi

END_TS=$(date +%s)
log "training exit=$TRAIN_RC wall_minutes=$(( (END_TS-START_TS)/60 ))"

if [[ $TRAIN_RC -ne 0 ]]; then
  stamp "train_failed_rc_$TRAIN_RC"
  log "FATAL: training failed — see $TRAIN_LOG"
  exit "$TRAIN_RC"
fi

stamp "gate_a"
"$PY" eval/verify_adapter.py --adapter-path adapters/swe_lora \
  2>&1 | tee "$GATE_LOG"

if ! grep -q "STATIC OK" "$GATE_LOG"; then
  stamp "gate_a_failed"
  log "FATAL: Gate A did not print STATIC OK — see $GATE_LOG"
  exit 1
fi

stamp "done_ok"
log "Gate A STATIC OK — DONE"
log "DONE"
