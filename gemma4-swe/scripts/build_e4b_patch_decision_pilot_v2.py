#!/usr/bin/env python3
"""Build a small exact-run teacher/student pilot, preserving all old holdouts."""
import hashlib,importlib.util,json,sys,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';O=D/'e4b_patch_decision_pilot_v2';sys.path.insert(0,str(R/'gemma4-swe/scripts'));sys.path.insert(0,str(R/'gemma4-swe/scripts/teacher_acquisition'))
from traces_to_v10 import atif_to_messages
from sanitize_sft_tool_schema import process_record
from validate_causal import causal_check
from transformers import AutoTokenizer
S=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(S);S.loader.exec_module(tr)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# These assignments are fixed before any student training.
acq_train=['fastapi_11194','rich_3006'];acq_hold=['fastapi_14361','requests_7315','rich_3894']
pres_train=['fastapi_14303','fastapi_14786','rich_3905'];pres_hold=['fastapi_14301','fastapi_14492','fastapi_14794']
old=json.loads((D/'sft_candidate4_expanded_acquisition_v1/split_manifest.json').read_text());reserved=set(old['acquisition_internal_holdout_ids'])|set(old['preservation_internal_holdout_ids'])
assert not reserved & set(acq_train+pres_train)
assert len(set(acq_train+acq_hold+pres_train+pres_hold))==11
baseline=json.loads((D/'e4b_full_development_baseline_v1_result.json').read_text());wins=set(baseline['solved_task_ids']);assert not set(acq_train+acq_hold)&wins;assert set(pres_train+pres_hold)<=wins
heldout=set(json.loads((R/'gemma4-swe/data/splits/clean_heldout.json').read_text())['tasks']);assert not heldout&set(acq_train+acq_hold+pres_train+pres_hold)
source=json.loads((D/'e4b_patch_learning_sources_v1.json').read_text());by={(r['kind'],r['task_id']):r for r in source['rows']}
if O.exists():raise SystemExit('Refusing dataset overwrite')
O.mkdir();(O/'train').mkdir();(O/'acquisition_internal_holdout').mkdir();(O/'preservation_internal_holdout').mkdir()
tok=AutoTokenizer.from_pretrained(R/'models/gemma-4-E4B-it-qat-w4a16-ct',local_files_only=True);schemas=tr._strip_tool_descriptions(tr._runtime_tool_schemas());prompt=(R/'submissions/e4b_base_same_scaffold_v1/prompts/system.md').read_text();prepared=[]
for kind,tids,split in [('acquisition',acq_train,'train'),('acquisition',acq_hold,'acquisition_internal_holdout'),('preservation',pres_train,'train')]:
 for tid in tids:
  row=by[kind,tid];assert row['eligible_for_further_curation'],row['errors'];trace=R/row['source_trace'];messages,calls=atif_to_messages(json.loads(trace.read_text()));assert sha(trace)==row['trace_sha256']
  # Strip only the workspace tree from legitimate task input; never clip tool evidence.
  messages=tr._fit_context(messages,10**9)
  # Remove only byte-identical repeated reads of the same file within an unchanged state.
  kept=[];seen=set();epoch=0;removed=[];i=0
  while i<len(messages):
   m=messages[i];cs=m.get('tool_calls') or []
   if len(cs)==1 and i+1<len(messages) and messages[i+1].get('role')=='tool':
    fn=cs[0]['function'];a=fn['arguments'];a=json.loads(a) if isinstance(a,str) else a;name=fn['name'];obs=messages[i+1].get('content','');sig=(epoch,a.get('filepath'),obs)
    if name=='read_file' and sig in seen:
     removed.append({'source_message_index':i,'reason':'identical recorded read result for same file without intervening mutation'});i+=2;continue
    if name=='read_file':seen.add(sig)
    if name in ['edit_file','write_file','run_command']:epoch+=1 # conservatively assume shell can mutate
   kept.append(m);i+=1
  record={'task_id':tid,'split':'train' if split=='train' else 'internal_holdout','messages':kept};record,issues,n=process_record(record,normalize=True);assert not issues,issues;assert causal_check(record['messages'])['ok']
  assert record['messages'][0]['content'].rstrip('\n')==prompt.rstrip('\n');record['messages'][0]['content']=prompt
  ids,mask=tr.render_messages(tok,record['messages'],False,schemas)
  if split=='train':assert len(ids)<=8192,(tid,len(ids))
  provenance={'task_id':tid,'task_split':'DEVELOPMENT','training_kind':kind,'attempt_id':row['attempt_id'],'evaluator_attempt_id':row['attempt_id'],'snapshot_fingerprint':row['snapshot_sha256'],'checkpoint_sha256':row['checkpoint_sha256'],'trajectory_sha256':row['trace_sha256'],'final_patch_sha256':row['patch_sha256'],'evaluator_patch_sha256':row['patch_sha256'],'evaluator_result':'PASS','baseline_result':'FAIL' if kind=='acquisition' else 'PASS','tool_schema_valid':True,'causal_valid':True,'patch_provenance_valid':True,'submit_patch_present':True,'gold_exposed':False,'oracle_assisted':False,'malformed_tool_calls':0,'training_eligible':split=='train','source_teacher':'frozen_candidate_C_31B' if kind=='acquisition' else 'E4B_own_success','no_gold_attestation_basis':'captured original solver-visible ATIF and sandbox tool trace from canonical baseline harness; no teacher rewrite or gold-derived patch reconstruction','source_trace_path':row['source_trace'],'source_patch_path':row['source_patch'],'evaluator_replay_path':row['evaluator_replay'],'student_baseline_checkpoint_sha256':baseline['checkpoint_sha256'],'safe_schema_normalizations':n,'removed_redundant_reads':removed}
  record['provenance']=provenance;p=O/split/(tid+'.json');p.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n');prepared.append({'task_id':tid,'split':split,'kind':kind,'path':str(p.relative_to(O)),'sha256':sha(p),'tokens':len(ids),'loss_tokens':sum(mask),'removed_reads':len(removed)})
manifest={'dataset':'e4b_patch_decision_pilot_v2','purpose':'small learning/generalization pilot, not a 0.30 claim','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'provenance_complete':True,'student_baseline_checkpoint_sha256':baseline['checkpoint_sha256'],'acquisition_train':acq_train,'acquisition_internal_holdout':acq_hold,'preservation_train':pres_train,'preservation_internal_holdout':pres_hold,'historical_holdouts_excluded_from_training':sorted(reserved),'known_unstable_baseline_task_excluded_from_acquisition':['requests_7309'],'semantic_rejections':['fastapi_14372'],'semantic_rejection_report':'e4b_teacher_patch_semantic_review_v1.json','gold_oracle_rows':0,'malformed_tool_calls':0,'whole_tool_observations_preserved':True,'max_train_tokens':8192,'records':prepared}
(O/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');train_manifest={'provenance_complete':True,'dataset':'e4b_patch_decision_pilot_v2','baseline_checkpoint_sha256':baseline['checkpoint_sha256'],'rows':[r for r in prepared if r['split']=='train'],'root_manifest_sha256':sha(O/'dataset_manifest.json')};(O/'train/manifest.json').write_text(json.dumps(train_manifest,indent=2)+'\n')
# Eval-only preservation IDs never need to enter the training directory.
(O/'preservation_internal_holdout/manifest.json').write_text(json.dumps({'task_ids':pres_hold,'baseline_run':baseline['run'],'training_allowed':False},indent=2)+'\n')
gate={'gate_id':'e4b_patch_decision_pilot_v2','status':'ready','scope':'small_pilot_only','dataset_path':str((O/'train').resolve()),'dataset_manifest_sha256':sha(O/'train/manifest.json'),'baseline_checkpoint_sha256':baseline['checkpoint_sha256'],'no_oracle':True,'old_holdouts_protected':True,'training_task_ids':acq_train+pres_train,'evaluation_task_ids':acq_hold+pres_hold,'holdout_disjoint':True,'reason':'2 exact C-teacher acquisitions plus 3 exact E4B preservation traces; exploratory learning pilot with separate unseen task gates; no large-SFT approval'};(O/'eligibility_gate.json').write_text(json.dumps(gate,indent=2)+'\n');print(json.dumps({'dataset':str(O),'records':prepared,'gate':gate},indent=2))
