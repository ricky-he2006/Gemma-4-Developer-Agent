#!/usr/bin/env bash
# Wait until daytime vLLM is down, then probe + LoRA on all verified GLM
# teacher solves (blind_independent + blind_feedback_assisted, hidden-pass).
# Does NOT kill vLLM. Polls every 15 minutes.
set -euo pipefail

ROOT="/home/rickyhe2006/Documents/Gemma-4-Developer-Agent"
REPO="$ROOT/gemma4-swe"
PY="$ROOT/.venv/bin/python"
CHECKPOINT="$ROOT/models/gemma-4-31B-it-qat-w4a16-ct"
DATA="$REPO/data/glm_teacher_v2_pristine"
OUT_ADAPTER="$REPO/adapters/swe_lora_glm_v2"
CONFIG="$REPO/train/config_glm_v2.yaml"
LOG_DIR="$REPO/logs"
mkdir -p "$LOG_DIR" "$OUT_ADAPTER"
MASTER="$LOG_DIR/overnight_glm_v2_$(date +%Y%m%d).log"
TRAIN_LOG="$LOG_DIR/train_lora_glm_v2.log"
PROBE_LOG="$LOG_DIR/probe_model_glm_v2.log"
GATE_LOG="$LOG_DIR/gate_a_glm_v2.log"
STATUS="$LOG_DIR/status_glm_v2.txt"

exec >>"$MASTER" 2>&1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
stamp() { echo "$*" >"$STATUS"; log "STATUS: $*"; }

vllm_up() {
  docker ps --format '{{.Names}}' 2>/dev/null | grep -qx vllm-spark \
    || ps -eo comm= | grep -qx 'VLLM::EngineCore' \
    || ps -eo args= | grep -E '^(/usr/bin/python3|/usr/local/bin/python) .*/vllm serve' >/dev/null
}

log "overnight_train_glm_v2 starting; waiting for vLLM to stop"
stamp "waiting_for_vllm"
while vllm_up; do
  log "vLLM still up — sleeping 15m (will not kill it)"
  sleep 900
done
log "vLLM confirmed DOWN"

cd "$REPO"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Refresh export in case teacher results updated.
log "exporting pristine GLM teacher SFT set"
"$PY" scripts/export_glm_teacher_sft.py --out "$DATA"
N_TRAIN=$("$PY" -c "import json;print(json.load(open('$DATA/manifest.json'))['n_train'])")
log "train trajectories=$N_TRAIN"
if [[ "${N_TRAIN:-0}" -lt 5 ]]; then
  stamp "export_too_small"
  log "FATAL: need >=5 train trajectories, got $N_TRAIN"
  exit 1
fi

# Probe needs any one sample with messages.
SAMPLE=$(ls "$DATA"/*.json | grep -v manifest | head -1)
stamp "probing"
"$PY" train/probe_model.py --model-path "$CHECKPOINT" --qat \
  --sample "$SAMPLE" \
  | tee "$PROBE_LOG"

if ! grep -q "READY TO TRAIN" "$PROBE_LOG"; then
  stamp "probe_failed"
  log "FATAL: probe did not print READY TO TRAIN — see $PROBE_LOG"
  exit 1
fi
log "probe OK — starting training -> $OUT_ADAPTER"
stamp "training"

run_train() {
  "$PY" train/train_lora.py --config "$CONFIG" \
    --model-path "$CHECKPOINT" --qat \
    --data "$DATA" --out "$OUT_ADAPTER" \
    2>&1 | tee "$TRAIN_LOG"
}

START_TS=$(date +%s)
set +e
run_train
TRAIN_RC=$?
set -e

is_oom() {
  [[ $TRAIN_RC -eq 137 ]] || grep -qiE "out of memory|CUDA out of memory|torch.OutOfMemoryError|Killed" "$TRAIN_LOG"
}

if [[ $TRAIN_RC -ne 0 ]] && is_oom; then
  if grep -q 'grad_accum: 8' "$CONFIG"; then
    log "OOM — bumping grad_accum 8 -> 16 in $CONFIG"
    stamp "oom_retry_grad_accum_16"
    sed -i 's/grad_accum: 8/grad_accum: 16/' "$CONFIG"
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
"$PY" eval/verify_adapter.py --adapter-path "$OUT_ADAPTER" \
  2>&1 | tee "$GATE_LOG"

if ! grep -q "STATIC OK" "$GATE_LOG"; then
  stamp "gate_a_failed"
  log "FATAL: Gate A did not print STATIC OK — see $GATE_LOG"
  exit 1
fi

stamp "done_ok"
log "Gate A STATIC OK — DONE (adapter=$OUT_ADAPTER)"
log "DONE"
