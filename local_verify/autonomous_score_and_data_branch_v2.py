"""Evaluate a local milestone, preserve artifacts, and audit external fallback."""
import hashlib,json,math,subprocess,time,urllib.parse,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/improvement_program_v1';OUT=BASE/'autonomous_score_and_data_branch_v2';OUT.mkdir(exist_ok=False)
REVIEW=BASE/'targeted_acquisition_autonomous_eval_v1/review.json'
def status(stage,**extra):(OUT/'status.json').write_text(json.dumps(dict(stage=stage,**extra),indent=2))
status('waiting_for_targeted_evaluation')
while not REVIEW.exists():
 state=subprocess.check_output(['systemctl','--user','show','gemma-targeted-acquisition-eval-v1','--property=ActiveState','--value'],text=True).strip()
 if state not in {'active','activating'}:status('blocked_targeted_stage_failed');raise SystemExit(1)
 time.sleep(20)
review=json.loads(REVIEW.read_text());trained=review['results']['trained'];base=review['results']['control']
# A small internal panel cannot establish the 0.30 milestone.
if trained['solved']>base['solved'] and not any(trained.get('errors',[])):
 manifest=json.loads((BASE/'targeted_acquisition_candidate_v1/manifest.pre_run.json').read_text());train=set(manifest['train_task_ids']);dev=set(json.loads((ROOT/'local_verify/split.json').read_text())['dev'])
 tasks=[]
 for record_path in (ROOT/'gemma4-swe/data/improvement_program_v1/reference_teacher_training_bank_v1').glob('*/workflow.json'):
  record=json.loads(record_path.read_text());tid=record['task_id']
  if tid in dev:tasks.append(tid)
 tasks=sorted(set(tasks))
 assert len(tasks)>=25
 status('evaluating_broad_untrained_development',task_ids=tasks)
 args=[str(ROOT/'.venv/bin/python'),str(ROOT/'gemma4-swe/scripts/run_provenanced_panel.py'),'--candidate','E4B_targeted_local_milestone_v1','--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',str(ROOT/'models/gemma-4-E4B-it-qat-w4a16-ct'),'--container-name','vllm-gemma-targeted-acquisition-eval-v1','--server-port','8002','--submission-dir',str(ROOT/'submissions/e4b_targeted_acquisition_evaluation_v1'),'--adapter',str(ROOT/'submissions/e4b_targeted_acquisition_evaluation_v1/adapters/swe_lora'),'--task-ids',*tasks,'--selection-basis','Repository-stratified untrained DEVELOPMENT local milestone; not Kaggle score prediction','--execute']
 with (OUT/'broad_evaluation.log').open('w') as log:subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
 run=next(BASE.glob('candidate_E4B_targeted_local_milestone_v1_*'));rows=json.loads((run/'run_result.finalized.json').read_text())['tasks'];solves=sum(bool(r['evaluator_resolved']) for r in rows);score=solves/len(rows)
 unseen=[r for r in rows if r['task_id'] not in train]
 unseen_score=sum(bool(r['evaluator_resolved']) for r in unseen)/len(unseen) if unseen else None
 (OUT/'local_milestone.json').write_text(json.dumps({'solved':solves,'tasks':len(rows),'local_solve_fraction':score,'untrained_task_count':len(unseen),'untrained_solve_fraction':unseen_score,'kaggle_score_established':False,'source_run':str(run)},indent=2))
 if unseen_score is not None and unseen_score>0.30:
  adapter=ROOT/'submissions/e4b_targeted_acquisition_evaluation_v1/adapters/swe_lora/adapter_model.safetensors'
  status('local_milestone_pass_candidate_preserved',local_solve_fraction=score,adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),submission_approved=False);(OUT/'candidate_preserved.json').write_text(json.dumps({'untrained_solve_fraction':unseen_score,'adapter_sha256':hashlib.sha256(adapter.read_bytes()).hexdigest(),'submission_approved':False}))
status('fetching_external_workflows')
# Published public source is pinned. No competition data is sent to this service.
source='SWE-bench/SWE-smith-trajectories';metadata_url='https://huggingface.co/api/datasets/'+source
with urllib.request.urlopen(metadata_url,timeout=30) as response:metadata=json.load(response)
(OUT/'external_source_metadata.json').write_text(json.dumps({'dataset':source,'revision':metadata.get('sha'),'license':metadata.get('cardData',{}).get('license')},indent=2))
url='https://datasets-server.huggingface.co/rows?'+urllib.parse.urlencode({'dataset':source,'config':'default','split':'tool','offset':0,'length':100})
with urllib.request.urlopen(url,timeout=60) as response:data=response.read()
(OUT/'external_100_workflows.json').write_bytes(data)
rows=json.loads(data)['rows'];valid_names={'run_command','read_file','edit_file','write_file','submit_patch','get_status','search_similar_code','get_code_neighbors','get_code_subgraph'};native=0;unknown=set()
for item in rows:
 record=item['row'];messages=json.loads(record['messages']) if isinstance(record['messages'],str) else record['messages'];names={c['function']['name'] for m in messages for c in m.get('tool_calls',[])};unknown.update(names-valid_names)
 if names and names<=valid_names and record.get('resolved') is True:native+=1
status('external_data_downloaded_requires_compatibility_gate',rows=len(rows),native_schema_candidates=native,unknown_source_tools=sorted(unknown),data_sha256=hashlib.sha256(data).hexdigest(),external_training_started=False,reason='Tool conversion, task snapshot provenance, licensing and overlap must be verified before external SFT')
