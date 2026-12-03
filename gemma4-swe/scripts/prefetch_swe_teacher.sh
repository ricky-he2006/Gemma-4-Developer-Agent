#!/usr/bin/env bash
# Disk-only prefetch of SWE-agent-LM-32B (no GPU). Safe while vLLM/train run.
set -euo pipefail
ROOT="/home/rickyhe2006/Documents/Gemma-4-Developer-Agent"
DEST="$ROOT/models/SWE-agent-LM-32B"
LOG="$ROOT/gemma4-swe/logs/prefetch_swe_teacher.log"
mkdir -p "$DEST" "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
echo "[$(date '+%F %T')] prefetch start -> $DEST"
hf download SWE-bench/SWE-agent-LM-32B --local-dir "$DEST"
echo "[$(date '+%F %T')] prefetch DONE"
ls -lh "$DEST" | head
du -sh "$DEST"
