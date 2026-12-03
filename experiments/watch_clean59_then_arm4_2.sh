#!/usr/bin/env bash
# After clean59 local /48 finishes, score arm4_2 (Kaggle 0.05) on the same protocol.
set -euo pipefail
cd /home/rickyhe2006/Documents/Gemma-4-Developer-Agent
export KAGGLE_SANDBOX_DIR="$PWD/gemma-4-developer-agent/sandbox"
LOG=experiments/watch_clean59_then_arm4_2.log
exec > >(tee -a "$LOG") 2>&1
echo "WATCHER_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"

while [[ ! -f experiments/exp_clean59_kaggle08_local48/summary.json ]]; do
  echo "waiting_clean59 $(date -u +%H:%M:%S)"
  sleep 60
done
echo "CLEAN59_DONE"
cat experiments/exp_clean59_kaggle08_local48/summary.json

# Full-schema scorecard + MORNING_BRIEF (CPU); also refreshes complementarity
.venv/bin/python -u experiments/scorecards/auto_update_on_completion.py --once
echo "CLEAN59_SCORECARD_FULL_SCHEMA_OK"

# Ensure clean59 vLLM is gone before arm4_2
docker rm -f vllm-e4b-clean59 2>/dev/null || true
# Do not start if arm4_2 already scored
if [[ -f experiments/exp_arm4_2_kaggle05_local48/summary.json ]]; then
  echo "ARM4_2_ALREADY_SCORED"
  cat experiments/exp_arm4_2_kaggle05_local48/summary.json
  exit 0
fi

echo "STARTING_ARM4_2_LOCAL48"
.venv/bin/python -u experiments/run_arm4_2_val32_ext16.py
echo "ARM4_2_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
