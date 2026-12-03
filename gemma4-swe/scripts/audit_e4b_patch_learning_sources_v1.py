#!/usr/bin/env python3
"""Read-only strict audit of exact-run C teacher and E4B preservation traces."""
import hashlib,json,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'gemma4-swe/scripts'));sys.path.insert(0,str(R/'gemma4-swe/scripts/teacher_acquisition'))
from traces_to_v10 import atif_to_messages
from sanitize_sft_tool_schema import process_record
from validate_causal import causal_check
D=R/'gemma4-swe/data/improvement_program_v1';E=R/'results/improvement_program_v1/candidate_E4B_full_development_baseline_v1_20261117T013736Z_a7b69a8f'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
score=json.loads((D/'e4b_full_development_baseline_v1_result.json').read_text());matrix=json.loads((D/'failure_matrix.json').read_text());by={r['task_id']:r for r in matrix['rows']};rows=[]
for kind,tids in [('acquisition',score['lost_wins']),('preservation',score['solved_task_ids'])]:
 for tid in tids:
  if kind=='acquisition':
   source=by[tid]['candidate_C_full_development'];P=R/'results/improvement_program_v1'/source['bundle'];corrected=R/'results/improvement_program_v1/candidateC_full_development_exact_revalidation_v1'/f'{tid}.json';replay=json.loads(corrected.read_text());evaluator_pass=replay.get('corrected_resolved') is True
  else:P=E;replay=None;evaluator_pass=True
  pre=json.loads((P/'manifest.pre_run.json').read_text());results=[json.loads(s) for s in (P/'results/task_results.jsonl').read_text().splitlines() if s.strip()];rr=next(r for r in results if r['instance_id']==tid)
  trace=P/'results'/rr['trajectory_path'];patch=P/'results'/rr['evaluated_patch_path'];snap=R/pre['task_snapshots'][tid]['path'];errors=[]
  for label,actual,expected in [('trace',sha(trace),rr['trajectory_sha256']),('patch',sha(patch),rr['evaluated_patch_sha256']),('snapshot',sha(snap),rr['snapshot_sha256'])]:
   if actual!=expected:errors.append(label+'_hash_mismatch')
  checkpoint=pre.get('checkpoint_sha256') or pre.get('adapter_sha256')
  if checkpoint!=rr['checkpoint_sha256']:errors.append('checkpoint_mismatch')
  if not rr.get('patch_evaluator_same_call'):errors.append('missing_same_attempt_binding')
  if replay and (replay['patch_sha256']!=sha(patch) or replay['snapshot_sha256']!=sha(snap) or replay['attempt_id']!=rr['attempt_id']):errors.append('exact_replay_binding_mismatch')
  if not evaluator_pass:errors.append('private_evaluator_not_pass')
  data=json.loads(trace.read_text());messages,calls=atif_to_messages(data)
  # This converter assumes one observation per tool call. Fail closed on multi-call steps.
  if any(len(s.get('tool_calls') or [])>1 for s in data.get('steps',[])):errors.append('multi_call_step_needs_explicit_response_binding')
  record={'task_id':tid,'messages':messages};normalized,issues,n=process_record(record,normalize=True);causal=causal_check(normalized['messages'])
  errors.extend('schema:'+i['error'] for i in issues);errors.extend('causal:'+e for e in causal['errors'])
  if not patch.stat().st_size:errors.append('empty_patch')
  rows.append({'task_id':tid,'kind':kind,'source_bundle':str(P.relative_to(R)),'source_trace':str(trace.relative_to(R)),'source_patch':str(patch.relative_to(R)),'trace_sha256':sha(trace),'patch_sha256':sha(patch),'snapshot_sha256':sha(snap),'checkpoint_sha256':checkpoint,'attempt_id':rr['attempt_id'],'evaluator_replay':str(corrected.relative_to(R)) if replay else None,'calls':len(calls),'schema_normalizations':n,'eligible_for_further_curation':not errors,'errors':errors})
report={'purpose':'source audit only; no dataset or training approval','rows':rows,'acquisition_survivors':sum(r['eligible_for_further_curation'] and r['kind']=='acquisition' for r in rows),'preservation_survivors':sum(r['eligible_for_further_curation'] and r['kind']=='preservation' for r in rows),'old_teacher_bank_not_used':'old summary rows include no_gold=false; not accepted by inference from labels','heldout_touched':False}
(D/'e4b_patch_learning_sources_v1.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
