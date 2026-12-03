"""Persistent, gated preparation and training of targeted acquisition candidate."""
import hashlib,json,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/improvement_program_v1';OUT=BASE/'autonomous_targeted_experiment_v1';OUT.mkdir(exist_ok=False)
DATA=ROOT/'gemma4-swe/data/improvement_program_v1/autonomous_targeted_dataset_v1';DATA.mkdir(exist_ok=False)
PY=ROOT/'.venv/bin/python'
def status(stage,**extra):(OUT/'status.json').write_text(json.dumps({'stage':stage,**extra},indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
status('waiting_for_baseline_screen')
review=BASE/'targeted_acquisition_screen_v1/review.json'
while not review.exists():
 state=subprocess.check_output(['systemctl','--user','show','gemma-targeted-acquisition-screen-v1','--property=ActiveState','--value'],text=True).strip()
 if state not in {'active','activating'}:status('blocked_baseline_screen_failed');raise SystemExit(1)
 time.sleep(15)
plan=json.loads(review.read_text());acquisition=plan['acquisition_train_ids'];holdout=plan['acquisition_holdout_ids'];pres=plan['preservation_success_ids']
if len(acquisition)<2 or not holdout or len(pres)<2:
 status('insufficient_verified_acquisition_or_preservation',screen=plan);raise SystemExit(1)
# Reserve one actual baseline win. Existing reserved DEVELOPMENT tasks stay out.
pres_train=pres[:-1];pres_hold=pres[-1:]
selection={'train_ids':acquisition+pres_train,'evaluation_ids':holdout+pres_hold,'acquisition_train_ids':acquisition,'preservation_train_ids':pres_train,'acquisition_holdout_ids':holdout,'preservation_holdout_ids':pres_hold}
assert not set(selection['train_ids'])&set(selection['evaluation_ids'])
(OUT/'split.json').write_text(json.dumps(selection,indent=2))
for task in acquisition+holdout:
 source=ROOT/'gemma4-swe/data/improvement_program_v1/reference_teacher_training_bank_v1'/task/'workflow.json';assert source.exists();target=DATA/task;target.mkdir();shutil.copyfile(source,target/'workflow.json')
sys.path.insert(0,str(ROOT/'gemma4-swe/scripts'))
from traces_to_v10 import atif_to_messages
from sanitize_sft_tool_schema import process_record
run=ROOT/plan['run'];final_path=run/'run_result.finalized.json';final=json.loads(final_path.read_text())
for task in pres:
 row=next(r for r in final['tasks'] if r['task_id']==task)
 assert row['evaluator_resolved'] and row['patch_evaluator_same_run'] and row['attempt_snapshot_checkpoint_match']
 trace=run/row['trajectory_path'];patch=run/row['final_patch_path'];assert sha(trace)==row['trajectory_sha256'] and sha(patch)==row['final_patch_sha256']
 messages,_=atif_to_messages(json.loads(trace.read_text()))
 for m in messages:
  if m['role']=='assistant':m['loss']=bool(m.get('tool_calls'));m['content']='' if m.get('tool_calls') else m.get('content','')
 _,errors,_=process_record({'messages':messages},normalize=False)
 assert not errors,errors
 record={'task_id':task,'messages':messages,'data_role':'BASELINE_PRESERVATION','provenance':{'source_manifest':str((run/'manifest.pre_run.json').relative_to(ROOT)),'manifest_sha256':sha(run/'manifest.pre_run.json'),'source_result':str(final_path.relative_to(ROOT)),'source_result_sha256':sha(final_path),'raw_trajectory_path':str(trace.relative_to(ROOT)),'raw_trajectory_sha256':sha(trace),'patch_path':str(patch.relative_to(ROOT)),'patch_sha256':sha(patch)}}
 target=DATA/task;target.mkdir();(target/'workflow.json').write_text(json.dumps(record,indent=2))
status('preparing_corrected_training')
source=(ROOT/'gemma4-swe/scripts/train_runtime_aligned_pilot_v1.py').read_text().replace("OUT = ROOT / 'results/improvement_program_v1/e4b_runtime_aligned_pilot_v1'","OUT = ROOT / 'results/improvement_program_v1/targeted_acquisition_candidate_v1'").replace("DATA = ROOT / 'gemma4-swe/data/improvement_program_v1/reference_teacher_training_bank_v1'","DATA = ROOT / 'gemma4-swe/data/improvement_program_v1/autonomous_targeted_dataset_v1'")
source=source.replace("record['data_role'] == 'ORACLE_REFERENCE_SUPERVISED_TEACHER'","record['data_role'] in {'ORACLE_REFERENCE_SUPERVISED_TEACHER','BASELINE_PRESERVATION'}")
a=source.index('        teacher_result =');b=source.index("        messages = record['messages']",a)
source=source[:a]+'''        if record['data_role']=='BASELINE_PRESERVATION':
            result_path=ROOT/provenance['source_result']
            assert sha(result_path)==provenance['source_result_sha256']
            verified=next(r for r in json.loads(result_path.read_text())['tasks'] if r['task_id']==record['task_id'])
            assert verified['evaluator_resolved'] and verified['patch_evaluator_same_run'] and verified['attempt_snapshot_checkpoint_match']
            assert sha(ROOT/provenance['raw_trajectory_path'])==provenance['raw_trajectory_sha256']
            assert sha(ROOT/provenance['patch_path'])==provenance['patch_sha256']
        else:
            teacher_result=json.loads((source_manifest.parent/'attempt_1/attempt.result.json').read_text())
            assert teacher_result['evaluator_resolved'] and teacher_result['evaluator_bound_to_attempt_outputs']
            assert sha(Path(teacher_result['patch_path']))==provenance['patch_sha256']
            assert sha(Path(teacher_result['trajectory_path']))==provenance['raw_trajectory_sha256']
'''+source[b:]
source=source.replace("schemas = trainer._strip_tool_descriptions(trainer._runtime_tool_schemas())","schemas = trainer._runtime_tool_schemas()")
source=source.replace("ROOT/'gemma4-swe/data/improvement_program_v1/agent_tool_knowledge_v1.md'","ROOT/'submissions/e4b_tool_protocol_prompt_v1/prompts/system.md'")
a=source.index('    candidates.sort(');b=source.index('    assert evaluation',a)
source=source[:a]+'''    split=json.loads((ROOT/'results/improvement_program_v1/autonomous_targeted_experiment_v1/split.json').read_text())
    train_rows=[row for row in candidates if row[2][0][0].split('@')[0] in split['train_ids']]
    eval_rows=[row for row in candidates if row[2][0][0].split('@')[0] in split['evaluation_ids']]
    actual_train={row[2][0][0].split('@')[0] for row in train_rows}
    assert set(split['acquisition_train_ids'])<=actual_train,'A selected acquisition workflow does not fit intact'
    assert set(split['preservation_train_ids'])<=actual_train,'A selected preservation workflow does not fit intact'
    assert len(eval_rows)==len(split['evaluation_ids'])
    chosen=train_rows+eval_rows
    train=[sample for row in train_rows for sample in row[2]]
    evaluation=[sample for row in eval_rows for sample in row[2] if 'edit_file' in tokenizer.decode([x for x in sample[2] if x!=-100])][:8]
'''+source[b:]
source=source.replace("'scope':'runtime_aligned_small_pilot'","'scope':'targeted_acquisition_with_own_preservation'")
script=OUT/'train_candidate.py';script.write_text(source)
# Generated training script imports its sibling module and assumes repository root.
source=script.read_text().replace('ROOT = Path(__file__).resolve().parents[2]','ROOT = Path('+repr(str(ROOT))+')');source=source.replace('    from chunked_training_sdpa_v1 import install',"    import sys\n    sys.path.insert(0,str(ROOT/'gemma4-swe/scripts'))\n    from chunked_training_sdpa_v1 import install");script.write_text(source)
subprocess.run(['docker','stop','vllm-gemma-acquisition-screen-v1'],check=True)
status('training_targeted_candidate')
with (OUT/'training.log').open('w') as log:result=subprocess.run([str(PY),'-u',str(script)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
if result.returncode:status('candidate_training_failed_requires_review',returncode=result.returncode);raise SystemExit(1)
status('candidate_trained_pending_autonomous_evaluation')
