#!/usr/bin/env python3
"""Keep the bounded Codex sweep resumable across provider quota resets.

Only provider rate limits cause a scheduled restart. Per-task solver attempts
remain capped at three in codex_teacher_sweep.py. Other infrastructure errors
stop for inspection rather than creating a retry loop.
"""
from datetime import datetime, timedelta
from pathlib import Path
import json
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/codex_teacher'


def main():
    workers = sys.argv[1] if len(sys.argv) > 1 else '6'
    while True:
        proc = subprocess.run([sys.executable, '-u', str(ROOT / 'local_verify/codex_teacher_sweep.py'),
                               '--workers', workers], cwd=ROOT)
        subprocess.run([sys.executable, str(ROOT / 'local_verify/codex_teacher_finalize.py')], cwd=ROOT)
        state_path = OUT / 'sweep_status.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if state.get('complete'):
            print('Development sweep complete; no training was started.', flush=True)
            return 0
        if not state.get('paused_for_provider_limit'):
            print(f'Sweep stopped for review (exit={proc.returncode}): {state.get("errors", {})}', flush=True)
            return proc.returncode or 1
        when = state.get('retry_at')
        retry_at = datetime.fromisoformat(when) if when else datetime.now(ZoneInfo('America/New_York')) + timedelta(minutes=5)
        print(f'Provider limit reached; preserving progress and resuming at {retry_at.isoformat()}.', flush=True)
        while datetime.now(retry_at.tzinfo) < retry_at:
            time.sleep(min(60, max(1, (retry_at - datetime.now(retry_at.tzinfo)).total_seconds())))


if __name__ == '__main__':
    raise SystemExit(main())
