"""One bounded reference-guided repair attempt per failed collected task."""
import json,re,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/improvement_program_v1'
OUT=BASE/'overnight_teacher_recovery_v1'
OUT.mkdir(exist_ok=False)
latest={}
for name in ['nemotron_reference_teacher_bank_v1','nemotron_reference_teacher_bank_v3_resume','nemotron_reference_teacher_remaining27_v1']:
 for row in json.loads((BASE/name/'results.json').read_text())['rows']:latest[row['task_id']]=(row,BASE/name/row['task_id'])
rows=[]
for task,(row,folder) in latest.items():
 if row['private_pass']:continue
 target=OUT/task;target.mkdir();submission=target/'submission';shutil.copytree(folder/'submission',submission)
 prompt=submission/'prompts/system.md'
 prompt.write_text('Focused reference-guided retry. The supplied public reference is the target behavior. Inspect changed functions, implement it, and run existing targeted tests after editing. Investigate actual failures. Inspect the final diff for undefined helpers and unintended changes. Discover test paths before using them. Use direct pytest commands without pipelines. Reserve time for submit_patch. After relevant tests pass, submit once rather than expanding unrelated tests.\n\n'+prompt.read_text())
 source=(folder/'driver.py').read_text();source=source.replace(str(folder/'submission'),str(submission));source=re.sub(r'http://127.0.0.1:890[0-3]/health','http://127.0.0.1:8904/health',source);source=source.replace('"GLM_NIM_RPM": "8"','"GLM_NIM_RPM": "4"')
 driver=target/'driver.py';driver.write_text(source)
 (OUT/'status.json').write_text(json.dumps({'stage':'running','task_id':task,'completed':len(rows)}))
 with (target/'run.log').open('w') as log:
  result=subprocess.run([str(ROOT/'.venv/bin/python'),str(driver),'--task',task,'--run','--max-minutes','8','--max-tool-calls','40','--process-timeout-seconds','660','--selection-gold-informed'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 runs=sorted(BASE.glob('nemotron_reference_grounded_v2_'+task+'_*'));f=runs[-1]/'attempt_1/attempt.result.json' if runs else None
 data=json.loads(f.read_text()) if f and f.exists() else {}
 rows.append({'task_id':task,'returncode':result.returncode,'private_pass':data.get('evaluator_resolved') is True,'attempt_result':str(f) if f else None})
 (OUT/'results.json').write_text(json.dumps(rows,indent=2))
 if len(rows)>=3 and all(r['returncode']!=0 for r in rows[-3:]):
  (OUT/'status.json').write_text(json.dumps({'stage':'service_or_runner_failure','completed':len(rows)}));break
else:(OUT/'status.json').write_text(json.dumps({'stage':'complete','completed':len(rows)}))
