import json,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/improvement_program_v1/rich_recovery_queue_v2'
OUT.mkdir(exist_ok=False)
status=ROOT/'results/improvement_program_v1/nemotron_reference_teacher_bank_v1/status.json'
while json.loads(status.read_text())['stage']=='running':time.sleep(10)
rows=[]
for task,driver in [('rich_3043',ROOT/'results/improvement_program_v1/nemotron_reference_teacher_bank_v1/rich_3043/driver.py'),('rich_3470',ROOT/'local_verify/nemotron_rich3470_compact_retry_v1.py')]:
 (OUT/'status.json').write_text(json.dumps({'stage':'running','task_id':task}))
 with (OUT/(task+'.log')).open('w') as log:
  p=subprocess.run([str(ROOT/'.venv/bin/python'),str(driver),'--task',task,'--run','--max-minutes','8','--max-tool-calls','40','--process-timeout-seconds','660','--selection-gold-informed'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 rows.append({'task_id':task,'process_returncode':p.returncode})
 (OUT/'results.json').write_text(json.dumps(rows,indent=2))
(OUT/'status.json').write_text(json.dumps({'stage':'complete_pending_review'}))
