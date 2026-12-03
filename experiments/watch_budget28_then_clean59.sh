#!/usr/bin/env bash
# After budget_28 finishes, stop ladder before G005 and run clean59 local /48 first.
set -euo pipefail
cd /home/rickyhe2006/Documents/Gemma-4-Developer-Agent
export KAGGLE_SANDBOX_DIR="$PWD/gemma-4-developer-agent/sandbox"
LOG=experiments/watch_budget28_then_clean59.log
exec > >(tee -a "$LOG") 2>&1
echo "WATCHER_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Wait for budget28 ext16 score
while [[ ! -f experiments/exp_G001_budget_28/score_gate16.txt ]]; do
  echo "waiting_budget28_ext16 $(date -u +%H:%M:%S)"
  sleep 30
done
echo "BUDGET28_EXT16_DONE"
cat experiments/exp_G001_budget_28/score_val32.txt | head -2
cat experiments/exp_G001_budget_28/score_gate16.txt

# Stop resume ladder so it does NOT start G005 yet
if pgrep -f 'resume_frozen_g001_from_budget28.py' >/dev/null; then
  echo "STOPPING_RESUME_BEFORE_G005"
  pkill -f 'resume_frozen_g001_from_budget28.py' || true
  sleep 2
fi
# Also stop any early G005 vLLM if it raced ahead
docker rm -f vllm-e4b-g005-asym 2>/dev/null || true
docker stop vllm-e4b-budget28 2>/dev/null || true
docker rm -f vllm-e4b-budget28 2>/dev/null || true

echo "STARTING_CLEAN59_LOCAL48"
.venv/bin/python -u experiments/run_clean59_val32_ext16.py
echo "CLEAN59_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "NEXT: G005 can be run manually after review"
