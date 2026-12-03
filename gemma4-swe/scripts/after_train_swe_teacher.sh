#!/usr/bin/env bash
# After overnight Gemma LoRA finishes AND daytime vLLM (vllm-spark) is down:
#   1) docker-serve SWE-agent-LM-32B on :8010
#   2) structured teacher on unsolved tasks -> results/swe_agent_lm_teacher_v1
# Does NOT kill daytime vLLM; waits until it is already gone.
set -euo pipefail

ROOT="/home/rickyhe2006/Documents/Gemma-4-Developer-Agent"
REPO="$ROOT/gemma4-swe"
PY="$ROOT/.venv/bin/python"
MODEL="$ROOT/models/SWE-agent-LM-32B"
STATUS_TRAIN="$REPO/logs/status_glm_v2.txt"
STATUS="$REPO/logs/status_swe_teacher.txt"
LOG="$REPO/logs/swe_teacher_$(date +%Y%m%d).log"
PORT="${SWE_TEACHER_PORT:-8010}"
RESULTS="$ROOT/results/swe_agent_lm_teacher_v1"
NAME="vllm-swe-teacher"

mkdir -p "$REPO/logs" "$RESULTS"
exec >>"$LOG" 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
stamp() { echo "$*" >"$STATUS"; log "STATUS: $*"; }

daytime_vllm_up() {
  docker ps --format '{{.Names}}' 2>/dev/null | grep -qx vllm-spark \
    || ps -eo comm= | grep -qx 'VLLM::EngineCore'
}

log "after_train_swe_teacher: wait for overnight done_ok + daytime vLLM down"
stamp "waiting_for_train_and_vllm"
while true; do
  TRAIN_OK=0
  [[ -f "$STATUS_TRAIN" ]] && grep -qx 'done_ok' "$STATUS_TRAIN" && TRAIN_OK=1
  if [[ $TRAIN_OK -eq 1 ]] && ! daytime_vllm_up; then
    break
  fi
  log "train=$(cat "$STATUS_TRAIN" 2>/dev/null || echo missing) daytime_vllm=$(daytime_vllm_up && echo up || echo down) — sleep 15m"
  sleep 900
done

if [[ ! -f "$MODEL/config.json" ]]; then
  stamp "model_missing"
  log "FATAL: missing $MODEL — prefetch first"
  exit 1
fi

# Build unsolved list (no blind / feedback solve in glm v2 results).
UNSOLVED="$RESULTS/_unsolved.json"
stamp "listing_unsolved"
"$PY" - <<PY
import json
from pathlib import Path
root = Path("$ROOT/results/glm53_nim_teacher_v2")
holdout = {"rich_2943", "rich_3278", "rich_3468", "rich_4077"}
summary = root / "glm_structured_summary.json"
tasks = []
if summary.is_file():
    recs = json.loads(summary.read_text()).get("tasks") or []
    if recs and isinstance(recs[0], dict):
        tasks = [r["task"] for r in recs if r.get("task")]
if not tasks:
    tasks = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("_") and "_" in p.name)
unsolved = []
for tid in tasks:
    if tid in holdout:
        continue
    solved = False
    tj = root / tid / "task.json"
    if tj.is_file():
        rec = json.loads(tj.read_text())
        if rec.get("solved_attempt") or rec.get("blind_feedback_resolved_attempt"):
            solved = True
    if not solved and (root / tid).is_dir():
        for att in (root / tid).glob("attempt_*"):
            elp = att / "eligibility.json"
            if not elp.is_file():
                continue
            el = json.loads(elp.read_text())
            if el.get("blind_resolved") or el.get("blind_feedback_resolved"):
                solved = True
                break
    if not solved:
        unsolved.append(tid)
Path("$UNSOLVED").write_text(json.dumps({"n": len(unsolved), "tasks": unsolved}, indent=2))
print("unsolved", len(unsolved))
PY

stamp "serving_swe_teacher"
docker rm -f "$NAME" 2>/dev/null || true
docker run -d --rm --name "$NAME" --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p "${PORT}:8000" \
  -v "$MODEL:/model:ro" \
  vllm/vllm-openai:nightly \
  --model /model \
  --served-model-name swe-agent-lm-32b \
  --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
log "docker $NAME started on :$PORT"

for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
    log "SWE teacher vLLM ready"
    break
  fi
  if [[ $i -eq 180 ]]; then
    stamp "vllm_timeout"
    docker logs "$NAME" 2>&1 | tail -40
    exit 1
  fi
  sleep 10
done

stamp "sweeping"
cd "$ROOT"
export TEACHER_MODEL="swe-agent-lm-32b"
export GLM_NIM_BASE="http://127.0.0.1:${PORT}/v1"
# Map ensure_proxy no-op: point health at local vLLM by skipping proxy start.
# Use a tiny wrapper that skips proxy via env the pilot already checks... 
# Easiest: patch PROXY_HEALTH temporarily via env is hard — call sweep with
# monkeypatch through python -c importing after setting pilot.PROXY_HEALTH.

mapfile -t ONLY_ARR < <("$PY" -c "import json;print('\n'.join(json.load(open('$UNSOLVED'))['tasks']))")
log "unsolved count=${#ONLY_ARR[@]}"

"$PY" -u - <<'PY'
import os, sys, json, urllib.request
from pathlib import Path
ROOT = Path("/home/rickyhe2006/Documents/Gemma-4-Developer-Agent")
sys.path.insert(0, str(ROOT / "gemma4-swe" / "scripts"))
import glm_structured_pilot as pilot

PORT = os.environ.get("SWE_TEACHER_PORT", "8010")
# Redirect proxy health check to local SWE vLLM models endpoint.
pilot.PROXY_HEALTH = f"http://127.0.0.1:{PORT}/v1/models"
_orig = pilot.ensure_proxy
def ensure_proxy(*, restart=False, rpm=20, inflight=10):
    try:
        with urllib.request.urlopen(pilot.PROXY_HEALTH, timeout=10) as r:
            if r.status == 200:
                pilot.log(f"local SWE-agent-LM healthy on :{PORT} — skip NIM proxy")
                return
    except Exception as e:
        pilot.log(f"SWE vLLM not healthy yet: {e!r}")
        raise
pilot.ensure_proxy = ensure_proxy

# Rebuild argv for sweep.main
unsolved = json.loads(Path("/home/rickyhe2006/Documents/Gemma-4-Developer-Agent/results/swe_agent_lm_teacher_v1/_unsolved.json").read_text())["tasks"]
sys.argv = [
    "glm_structured_sweep.py",
    "--model", "swe-agent-lm-32b",
    "--root-dir", str(ROOT / "results" / "swe_agent_lm_teacher_v1"),
    "--full-public",
    "--until-solved",
    "--burst", "2",
    "--max-attempts", "0",
    "--concurrency", "1",
    "--rpm", "20",
    "--inflight", "1",
    "--skip-preflight",
    "--only", *unsolved,
]
import glm_structured_sweep as sweep
sweep.main()
PY

stamp "done_ok"
log "SWE teacher sweep complete -> $RESULTS"
# leave container up for inspection; user can docker rm -f vllm-swe-teacher
