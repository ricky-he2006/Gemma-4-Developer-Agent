#!/usr/bin/env python3
"""Run only if finish_pipeline exited before completing train+eval. Safe no-op if already done."""
from pathlib import Path
import subprocess, sys, os
R=Path.cwd(); out=R/'experiments/exp_G002_rft_v2'; py=str(R/'.venv/bin/python')
if (out/'score.txt').exists() and (R/'adapters/exp_G002_rft_v2/adapter_model.safetensors').exists():
    print('ALREADY_COMPLETE'); sys.exit(0)
# Require full 728
import glob,json
rows=[json.loads(l) for f in glob.glob('results/improvement_program_v1/candidate_exp_G001_pass8_k*_c*/results/task_results.jsonl') for l in open(f) if l.strip()]
if len(rows)<728:
    print('INCOMPLETE_PASS8', len(rows)); sys.exit(2)
print('TAKEOVER_PREPARE'); subprocess.run([py,str(out/'prepare_data.py')],check=True,cwd=R)
if not (R/'adapters/exp_G002_rft_v2/adapter_model.safetensors').exists():
    print('TAKEOVER_TRAIN')
    with (out/'train.log').open('w') as log:
        subprocess.run([py,str(out/'train_rft.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)
print('TAKEOVER_EVAL'); subprocess.run([py,str(out/'evaluate_rft.py')],cwd=R,check=True)
print('TAKEOVER_DONE')
