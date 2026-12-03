"""Continue only after the complete 728-attempt harvest; no polling loop."""
from pathlib import Path
import os,select,psutil,subprocess,json,sys
R=Path.cwd();out=R/'experiments/exp_G002_rft_v2';py=str(R/'.venv/bin/python')
parents=[p for p in psutil.process_iter(['cmdline']) if len(p.info['cmdline'] or [])>1 and p.info['cmdline'][1]=='experiments/exp_G002_rft_v2/harvest_pass8.py']
assert len(parents)==1,'Expected exactly one active Pass@8 collector'
try:
 fd=os.pidfd_open(parents[0].pid)
 print('WAITING_FOR_FULL_HARVEST',parents[0].pid,flush=True);select.select([fd],[],[]);os.close(fd)
except ProcessLookupError:pass
# Preparation fails closed unless every dev task has exactly eight attempts.
print('PREPARING_FILTERED_RFT_DATA',flush=True)
subprocess.run([py,str(out/'prepare_data.py')],check=True,cwd=R)
subprocess.run(['docker','stop','vllm-e4b-g001-pass8'],check=True)
print('STARTING_RFT_TRAINING',flush=True)
with (out/'train.log').open('w') as log:subprocess.run([py,str(out/'train_rft.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)
print('STARTING_VAL32_EVALUATION',flush=True)
subprocess.run([py,str(out/'evaluate_rft.py')],cwd=R,check=True)
summary=json.loads((out/'data/manifest.json').read_text());summary.pop('rows',None);(out/'final_data_summary.json').write_text(json.dumps(summary,indent=2));print('RFT_PIPELINE_COMPLETE',flush=True)
