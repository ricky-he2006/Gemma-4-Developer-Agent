"""Sequence existing training, teacher repair collection, and expanded training."""
import json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/improvement_program_v1'
OUT=BASE/'overnight_training_sequence_service_v4'
OUT.mkdir(exist_ok=False)
def status(stage,**extra):
 (OUT/'status.json').write_text(json.dumps(dict(stage=stage,**extra),indent=2))
status('waiting_for_first_training_and_teacher_recovery')
while True:
 first=BASE/'e4b_reference_resume590_service_v2/result.json'
 recovery=BASE/'overnight_teacher_recovery_v1/status.json'
 if first.exists() and recovery.exists() and json.loads(recovery.read_text())['stage']!='running':break
 if not Path('/proc/3530218').exists() and not first.exists():
  status('first_training_stopped_checkpoint_recovery_required');raise SystemExit(1)
 time.sleep(20)
rows=json.loads((BASE/'overnight_teacher_recovery_v1/results.json').read_text())
status('preparing_recovered_workflows')
for row in rows:
 if not row['private_pass'] or not row.get('attempt_result'):continue
 target=ROOT/'gemma4-swe/data/improvement_program_v1/reference_teacher_training_bank_v1'/row['task_id']
 if target.exists():continue
 with (OUT/(row['task_id']+'.log')).open('w') as log:
  subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'gemma4-swe/scripts/prepare_reference_teacher_training_v1.py'),'--run',str(Path(row['attempt_result']).parents[1]),'--output',str(target)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
status('expanded_training_running')
with (OUT/'expanded_training.log').open('w') as log:
 p=subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'gemma4-swe/scripts/train_reference_all_verified_v3.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
status('complete' if p.returncode==0 else 'expanded_training_stopped',returncode=p.returncode)
