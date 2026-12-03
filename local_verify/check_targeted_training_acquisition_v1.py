"""Training-task learning diagnostic, explicitly not generalization."""
import json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/improvement_program_v1';OUT=BASE/'targeted_training_acquisition_check_v1';OUT.mkdir(exist_ok=False)
split=json.loads((BASE/'autonomous_targeted_experiment_v1/split.json').read_text());tasks=split['acquisition_train_ids'];assert len(tasks)==4
(OUT/'manifest.pre_run.json').write_text(json.dumps({'task_ids':tasks,'training_exposed':True,'purpose':'whether reference acquisition training was learned','generalization_claimed':False},indent=2))
adapter=ROOT/'submissions/e4b_targeted_full_context_evaluation_v4/adapters/swe_lora'
common=[str(ROOT/'.venv/bin/python'),str(ROOT/'gemma4-swe/scripts/run_provenanced_panel.py'),'--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',str(ROOT/'models/gemma-4-E4B-it-qat-w4a16-ct'),'--container-name','vllm-gemma-targeted-full-context-eval-v4','--server-port','8002','--task-ids',*tasks,'--selection-basis','Acquisition TRAIN tasks: learning diagnostic, not generalization','--execute']
for phase,scaffold in [('control',ROOT/'submissions/e4b_tool_protocol_prompt_v1'),('trained',ROOT/'submissions/e4b_targeted_full_context_evaluation_v4')]:
 (OUT/'status.json').write_text(json.dumps({'stage':'evaluating_'+phase}))
 args=common+['--candidate','E4B_targeted_train_diagnostic_'+phase+'_v1','--submission-dir',str(scaffold)]
 if phase=='trained':args+=['--adapter',str(adapter)]
 with (OUT/(phase+'.log')).open('w') as log:subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
report={}
for phase in ['control','trained']:
 run=next(BASE.glob('candidate_E4B_targeted_train_diagnostic_'+phase+'_v1_*'));rows=json.loads((run/'run_result.finalized.json').read_text())['tasks'];report[phase]={'solved':sum(bool(row['evaluator_resolved']) for row in rows),'tasks':[{'task_id':row['task_id'],'pass':row['evaluator_resolved'],'error':row.get('evaluator_error')} for row in rows]}
(OUT/'review.json').write_text(json.dumps({'training_task_results':report,'generalization_claimed':False},indent=2));(OUT/'status.json').write_text(json.dumps({'stage':'complete_pending_diagnosis'}))
