"""Expand only a positive paired result with no observed lost wins."""
import json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/improvement_program_v1'
OUT=BASE/'corrected_agent_followup_v1';OUT.mkdir(exist_ok=False)
(OUT/'status.json').write_text(json.dumps({'stage':'waiting_for_broader_panel'}))
review=BASE/'corrected_agent_broader_v1/review.json'
while not review.exists():
 state=subprocess.check_output(['systemctl','--user','show','gemma-corrected-agent-broader-v1','--property=ActiveState','--value'],text=True).strip()
 if state not in {'active','activating'}:raise RuntimeError('Parent evaluation stopped before a result')
 time.sleep(15)
data=json.loads(review.read_text());rows=data['results']['trained']['rows'];bad_turns=any('turns budget' in (r.get('error') or '') for r in rows)
if data['net_gain']<=0 or data['lost_wins'] or bad_turns:
 (OUT/'status.json').write_text(json.dumps({'stage':'requires_diagnosis_before_expansion','net_gain':data['net_gain'],'lost_wins':data['lost_wins'],'turn_limit_failure':bad_turns},indent=2));raise SystemExit(0)
split=json.loads((ROOT/'local_verify/split.json').read_text());used={r['task_id'] for r in rows}|{'rich_3905','rich_3480'};tasks=[]
for prefix,count in [('fastapi_',5),('rich_',5),('requests_',4),('httpx_',1)]:tasks.extend([t for t in sorted(split['dev']) if t.startswith(prefix) and t not in used][:count])
assert not set(tasks)&used
source=ROOT/'submissions/e4b_runtime_aligned_pilot_evaluation_v1/adapters/swe_lora'
common=[str(ROOT/'.venv/bin/python'),str(ROOT/'gemma4-swe/scripts/run_provenanced_panel.py'),'--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',str(ROOT/'models/gemma-4-E4B-it-qat-w4a16-ct'),'--container-name','vllm-gemma-runtime-aligned-eval-v1','--server-port','8002','--task-ids',*tasks,'--selection-basis','Repository-stratified DEVELOPMENT expansion, excluding pilot training and initial five-task panel','--execute']
(OUT/'plan.json').write_text(json.dumps({'task_ids':tasks,'clean_six_used':False,'parent_review':str(review),'parent_net_gain':data['net_gain']},indent=2))
for phase,scaffold in [('control',ROOT/'submissions/e4b_tool_protocol_prompt_v1'),('trained',ROOT/'submissions/e4b_corrected_agent_protocol_v1')]:
 (OUT/'status.json').write_text(json.dumps({'stage':'evaluating_'+phase}))
 args=common+['--candidate','E4B_corrected_agent_followup_'+phase+'_v1','--submission-dir',str(scaffold)]
 if phase=='trained':args+=['--adapter',str(source)]
 with (OUT/(phase+'.log')).open('w') as log:subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
(OUT/'status.json').write_text(json.dumps({'stage':'complete_pending_review'}))
