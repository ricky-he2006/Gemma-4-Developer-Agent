"""Evaluate a local milestone, preserve artifacts, and audit external fallback."""
import hashlib,json,math,subprocess,time,urllib.parse,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/improvement_program_v1';OUT=BASE/'autonomous_score_and_data_branch_v4';OUT.mkdir(exist_ok=False)
REVIEW=BASE/'targeted_full_context_autonomous_eval_v4/review.json'
def status(stage,**extra):(OUT/'status.json').write_text(json.dumps(dict(stage=stage,**extra),indent=2))
status('waiting_for_targeted_evaluation')
while not REVIEW.exists():
 state=subprocess.check_output(['systemctl','--user','show','gemma-targeted-full-context-eval-v4','--property=ActiveState','--value'],text=True).strip()
 if state not in {'active','activating'}:status('blocked_targeted_stage_failed');raise SystemExit(1)
 time.sleep(20)
review=json.loads(REVIEW.read_text());trained=review['results']['trained'];base=review['results']['control']
# A small internal panel cannot establish the 0.30 milestone.
if trained['solved']>base['solved'] and not any(trained.get('errors',[])):
 manifest=json.loads((BASE/'targeted_acquisition_candidate_v4_full_context/manifest.pre_run.json').read_text());train=set(manifest['train_task_ids']);dev=set(json.loads((ROOT/'local_verify/split.json').read_text())['dev'])
 tasks=[]
 for record_path in (ROOT/'gemma4-swe/data/improvement_program_v1/reference_teacher_training_bank_v1').glob('*/workflow.json'):
  record=json.loads(record_path.read_text());tid=record['task_id']
  if tid in dev:tasks.append(tid)
 tasks=sorted(set(tasks))
 assert len(tasks)>=25
 status('evaluating_broad_untrained_development',task_ids=tasks)
 args=[str(ROOT/'.venv/bin/python'),str(ROOT/'gemma4-swe/scripts/run_provenanced_panel.py'),'--candidate','E4B_targeted_local_milestone_v1','--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',str(ROOT/'models/gemma-4-E4B-it-qat-w4a16-ct'),'--container-name','vllm-gemma-targeted-full-context-eval-v4','--server-port','8002','--submission-dir',str(ROOT/'submissions/e4b_targeted_full_context_evaluation_v4'),'--adapter',str(ROOT/'submissions/e4b_targeted_full_context_evaluation_v4/adapters/swe_lora'),'--task-ids',*tasks,'--selection-basis','Repository-stratified untrained DEVELOPMENT local milestone; not Kaggle score prediction','--execute']
 with (OUT/'broad_evaluation.log').open('w') as log:subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
 run=next(BASE.glob('candidate_E4B_targeted_local_milestone_v1_*'));rows=json.loads((run/'run_result.finalized.json').read_text())['tasks'];solves=sum(bool(r['evaluator_resolved']) for r in rows);score=solves/len(rows)
 unseen=[r for r in rows if r['task_id'] not in train]
 unseen_score=sum(bool(r['evaluator_resolved']) for r in unseen)/len(unseen) if unseen else None
 (OUT/'local_milestone.json').write_text(json.dumps({'solved':solves,'tasks':len(rows),'local_solve_fraction':score,'untrained_task_count':len(unseen),'untrained_solve_fraction':unseen_score,'kaggle_score_established':False,'source_run':str(run)},indent=2))
 if unseen_score is not None and unseen_score>0.30:
  adapter=ROOT/'submissions/e4b_targeted_full_context_evaluation_v4/adapters/swe_lora/adapter_model.safetensors'
  status('local_milestone_pass_candidate_preserved',local_solve_fraction=score,adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),submission_approved=False);(OUT/'candidate_preserved.json').write_text(json.dumps({'untrained_solve_fraction':unseen_score,'adapter_sha256':hashlib.sha256(adapter.read_bytes()).hexdigest(),'submission_approved':False}))
status('local_branch_complete_external_conversion_pending',external_audit='gemma4-swe/data/improvement_program_v1/external_swesmith_all_v1/compatibility_report.json')
