#!/usr/bin/env python3
"""Finalize paired prompt results automatically, without authorizing training."""
import json,statistics,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';E=R/'results/improvement_program_v1';J=E/'e4b_tool_knowledge_ablation_v1';known={'run_command','read_file','edit_file','write_file','get_status','submit_patch','search_similar_code','get_code_neighbors','get_code_subgraph'}
def collect(root):
 final=json.loads((root/'run_result.finalized.json').read_text());rows=[]
 for row in final['tasks']:
  assert row['patch_evaluator_same_run'] and row['attempt_snapshot_checkpoint_match'];trace=json.loads((root/row['trajectory_path']).read_text());calls=[c for step in trace['steps'] for c in step.get('tool_calls',[])];unknown=[c['function_name'] for c in calls if c['function_name'] not in known];rows.append({'task_id':row['task_id'],'resolved':row['evaluator_resolved'],'timeout':'timeout' in (row.get('evaluator_error') or '').lower(),'tools':row['tool_calls'],'submitted':row['submit_patch_count']>0,'malformed_edits':row['malformed_edit_calls'],'unknown_functions':unknown,'attempt_id':row['attempt_id'],'patch_sha256':row['final_patch_sha256']})
 return {'run':str(root.relative_to(R)),'solved':sum(r['resolved'] for r in rows),'tasks':len(rows),'timeouts':sum(r['timeout'] for r in rows),'unknown_tool_tasks':sum(bool(r['unknown_functions']) for r in rows),'unknown_tool_calls':sum(len(r['unknown_functions']) for r in rows),'malformed_edit_tasks':sum(bool(r['malformed_edits']) for r in rows),'submitted_tasks':sum(r['submitted'] for r in rows),'median_tools':statistics.median(r['tools'] for r in rows),'rows':rows}
def main():
 start=time.monotonic()
 while time.monotonic()-start<14400:
  p=J/'status.json'
  if p.exists():
   stage=json.loads(p.read_text())['stage']
   if stage=='paired_evaluation_complete_pending_review':break
   if stage=='STOPPED':raise RuntimeError('paired pipeline stopped; review its evidence')
  time.sleep(15)
 else:raise RuntimeError('paired pipeline did not finish in four hours')
 controls=list(E.glob('candidate_E4B_tool_knowledge_control_v1_*'));treatments=list(E.glob('candidate_E4B_tool_knowledge_treatment_v1_*'));assert len(controls)==len(treatments)==1;control,treatment=controls[0],treatments[0];bm=json.loads((control/'manifest.pre_run.json').read_text());tm=json.loads((treatment/'manifest.pre_run.json').read_text())
 for field in ['base_model','checkpoint_sha256','base_model_identity','adapter_sha256','agent_config_sha256','sampling_config_sha256','evaluation_config_sha256','runner_sha256','evaluator_source_sha256','evaluator_verification_source_sha256','task_ids','task_snapshots','context_compaction']:
  assert bm.get(field)==tm.get(field),'paired configuration differs: '+field
 plan=json.loads((D/'e4b_tool_knowledge_ablation_v1_plan.json').read_text());assert bm['prompt_sha256']==plan['baseline_prompt_sha256'] and tm['prompt_sha256']==plan['treatment_prompt_sha256'];assert bm['adapter_sha256'] is None and tm['adapter_sha256'] is None
 base=collect(control);candidate=collect(treatment);bw={r['task_id'] for r in base['rows'] if r['resolved']};cw={r['task_id'] for r in candidate['rows'] if r['resolved']};new=sorted(cw-bw);lost=sorted(bw-cw);net=len(new)-len(lost);format_gain=candidate['unknown_tool_calls']<base['unknown_tool_calls'];no_policy_regression=candidate['timeouts']<=base['timeouts'] and candidate['malformed_edit_tasks']<=base['malformed_edit_tasks'] and candidate['submitted_tasks']>=base['submitted_tasks'];decision='PROMISING_REQUIRES_BROADER_DEVELOPMENT' if net>0 and not lost and format_gain and no_policy_regression else ('FORMAT_GAIN_ONLY_NO_SOLVE_GAIN' if net==0 and not lost and format_gain and no_policy_regression else 'REJECT_OR_INCONCLUSIVE');report={'decision':decision,'baseline':base,'treatment':candidate,'shared_wins':sorted(bw&cw),'new_wins':new,'lost_wins':lost,'net_gain':net,'format_gain':format_gain,'no_policy_regression':no_policy_regression,'paired_config_match_verified':True,'training_performed':False,'expanded_bank_trained':False,'clean_heldout_used':False,'limits':['Single paired stochastic run on a diagnostic panel; not a91-task estimate','Unknown-function errors are distinct from malformed edit arguments','No Kaggle score or submission readiness inferred']};(D/'e4b_tool_knowledge_ablation_v1_result.json').write_text(json.dumps(report,indent=2)+'\n');(J/'review.json').write_text(json.dumps(report,indent=2)+'\n')
 with (D/'progress.md').open('a') as f:f.write(f'\n\n## Tool-knowledge guide paired TRAIN diagnostic\n\nBase {base["solved"]}/4 vs prompt treatment {candidate["solved"]}/4; new {new}, lost {lost}, net{net:+d}. Unsupported tool calls {base["unknown_tool_calls"]}->{candidate["unknown_tool_calls"]}; timeouts {base["timeouts"]}->{candidate["timeouts"]}. Decision: {decision}. Source/config/snapshot equality verified except intended prompt change. No expanded-bank training or clean-heldout access. See `e4b_tool_knowledge_ablation_v1_result.json`.\n')
 p=D/'failure_matrix.json';matrix=json.loads(p.read_text());matrix['e4b_tool_knowledge_ablation_v1']={'status':'complete','decision':decision,'net_gain':net,'report':'e4b_tool_knowledge_ablation_v1_result.json','training_performed':False}
 for row in matrix.get('rows',[]):
  tid=row['task_id'];a=next((r for r in base['rows'] if r['task_id']==tid),None);b=next((r for r in candidate['rows'] if r['task_id']==tid),None)
  if a and b:row['e4b_tool_knowledge_ablation_v1']={'control':a,'treatment':b}
 tmp=p.with_suffix('.ablation.tmp');tmp.write_text(json.dumps(matrix,indent=2)+'\n');tmp.replace(p);print(json.dumps({'decision':decision,'baseline':base['solved'],'treatment':candidate['solved'],'net_gain':net}),flush=True)
if __name__=='__main__':main()
