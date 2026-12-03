"""Paired broader DEV check combining corrected SFT with explicit tool syntax."""
import hashlib,json,shutil,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/improvement_program_v1/corrected_agent_broader_v1';OUT.mkdir(exist_ok=False)
source=ROOT/'submissions/e4b_runtime_aligned_pilot_evaluation_v1/adapters/swe_lora'
submission=ROOT/'submissions/e4b_corrected_agent_protocol_v1';shutil.copytree(ROOT/'submissions/e4b_tool_protocol_prompt_v1',submission);shutil.copytree(source,submission/'adapters/swe_lora');p=submission/'agent.yaml';p.write_text(p.read_text().replace('model: gemma-4-e4b-it-qat-w4a16-ct','model: gemma-4-e4b-it-qat-w4a16-ct\nadapter: swe_lora'))
tasks=['requests_7309','fastapi_14356','rich_3676','rich_4076','requests_7427']
assert not set(tasks)&{'rich_3905','rich_3480'}
(OUT/'manifest.pre_run.json').write_text(json.dumps({'task_ids':tasks,'excluded_training_tasks':['rich_3905','rich_3480'],'adapter_sha256':hashlib.sha256((source/'adapter_model.safetensors').read_bytes()).hexdigest(),'prompt_sha256':hashlib.sha256((submission/'prompts/system.md').read_bytes()).hexdigest(),'shared_gpu_timing_caveat':True,'clean_six_used':False,'selection_informed_by_prior_development_results':True},indent=2))
common=[str(ROOT/'.venv/bin/python'),str(ROOT/'gemma4-swe/scripts/run_provenanced_panel.py'),'--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',str(ROOT/'models/gemma-4-E4B-it-qat-w4a16-ct'),'--container-name','vllm-gemma-runtime-aligned-eval-v1','--server-port','8002','--task-ids',*tasks,'--selection-basis','Paired tool-protocol prompt plus runtime-aligned SFT; tasks excluded from pilot training','--execute']
for phase,scaffold in [('control',ROOT/'submissions/e4b_tool_protocol_prompt_v1'),('trained',submission)]:
 (OUT/'status.json').write_text(json.dumps({'stage':'evaluating_'+phase}))
 args=common+['--candidate','E4B_corrected_agent_broader_'+phase+'_v1','--submission-dir',str(scaffold)]
 if phase=='trained':args+=['--adapter',str(source)]
 with (OUT/(phase+'.log')).open('w') as log:subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
results={};known={'run_command','read_file','edit_file','write_file','get_status','submit_patch','search_similar_code','get_code_neighbors','get_code_subgraph'}
for phase in ['control','trained']:
 run=next((ROOT/'results/improvement_program_v1').glob('candidate_E4B_corrected_agent_broader_'+phase+'_v1_*'));final=json.loads((run/'run_result.finalized.json').read_text());rows=[]
 for row in final['tasks']:
  trace=json.loads((run/row['trajectory_path']).read_text());calls=[c for step in trace['steps'] for c in step.get('tool_calls',[])];rows.append({'task_id':row['task_id'],'pass':row.get('evaluator_resolved'),'error':row.get('evaluator_error'),'tools':row.get('tool_calls'),'edits':sum(c['function_name'] in {'edit_file','write_file'} for c in calls),'unknown_tools':sum(c['function_name'] not in known for c in calls),'submits':sum(c['function_name']=='submit_patch' for c in calls)})
 results[phase]={'solved':sum(bool(r['pass']) for r in rows),'rows':rows}
base={r['task_id'] for r in results['control']['rows'] if r['pass']};trained={r['task_id'] for r in results['trained']['rows'] if r['pass']}
report={'results':results,'new_wins':sorted(trained-base),'lost_wins':sorted(base-trained),'net_gain':len(trained-base)-len(base-trained),'broader_development_required':True,'submission_approved':False}
(OUT/'review.json').write_text(json.dumps(report,indent=2));(OUT/'status.json').write_text(json.dumps({'stage':'complete_pending_review'}))
