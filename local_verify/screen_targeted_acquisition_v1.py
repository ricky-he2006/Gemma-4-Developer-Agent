"""Freeze current-prompt baseline failures and preservation successes."""
import json,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/improvement_program_v1/targeted_acquisition_screen_v1';OUT.mkdir(exist_ok=False)
plan=json.loads((ROOT/'gemma4-swe/data/improvement_program_v1/targeted_acquisition_after_repair_v1_screen.json').read_text());name='vllm-gemma-acquisition-screen-v1'
old=json.loads(subprocess.check_output(['docker','inspect','vllm-gemma-runtime-aligned-eval-v1']))[0];args=list(old['Config']['Cmd']);args[args.index('--gpu-memory-utilization')+1]='0.18'
if '--max-num-seqs' in args:args[args.index('--max-num-seqs')+1]='1'
command=['docker','run','-d','--name',name,'--gpus','all','--ipc','host','--security-opt','label=disable','--shm-size','8g','-p','8002:8000']
assert not any(n.startswith('vllm-gemma') for n in subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()),'Owned runtime already active'
for mount in old['Mounts']:command+=['-v',mount['Source']+':'+mount['Destination']+(':ro' if not mount['RW'] else '')]
command += [old['Image']]+args
(OUT/'manifest.pre_launch.json').write_text(json.dumps({'plan':plan,'runtime_command':command,'shared_gpu_timing_caveat':True},indent=2));subprocess.run(command,check=True)
for _ in range(180):
 try:
  with urllib.request.urlopen('http://127.0.0.1:8002/v1/models',timeout=3) as response:models=json.load(response)
  if 'gemma-4-e4b-it-qat-w4a16-ct' in {m['id'] for m in models['data']}:break
 except Exception:pass
 time.sleep(5)
else:raise RuntimeError('Baseline runtime unavailable')
(OUT/'status.json').write_text(json.dumps({'stage':'evaluating_baseline','task_ids':plan['task_ids']}))
command=[str(ROOT/'.venv/bin/python'),str(ROOT/'gemma4-swe/scripts/run_provenanced_panel.py'),'--candidate','E4B_targeted_acquisition_screen_v1','--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',str(ROOT/'models/gemma-4-E4B-it-qat-w4a16-ct'),'--container-name',name,'--server-port','8002','--submission-dir',str(ROOT/'submissions/e4b_tool_protocol_prompt_v1'),'--task-ids',*plan['task_ids'],'--selection-basis','Verify current-prompt baseline failure before acquisition SFT and capture own preservation successes','--execute']
with (OUT/'evaluation.log').open('w') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
run=next((ROOT/'results/improvement_program_v1').glob('candidate_E4B_targeted_acquisition_screen_v1_*'));rows=json.loads((run/'run_result.finalized.json').read_text())['tasks'];solved={r['task_id'] for r in rows if r.get('evaluator_resolved')}
review={'run':str(run.relative_to(ROOT)),'acquisition_train_ids':[t for t in plan['acquisition_candidates'] if t not in solved],'acquisition_holdout_ids':[t for t in plan['acquisition_holdout_candidates'] if t not in solved],'preservation_success_ids':[t for t in plan['preservation_candidates'] if t in solved],'all_success_ids':sorted(solved),'training_started':False}
(OUT/'review.json').write_text(json.dumps(review,indent=2));(OUT/'status.json').write_text(json.dumps({'stage':'complete_pending_dataset_review'}))
