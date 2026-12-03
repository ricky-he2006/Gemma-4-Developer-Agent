"""Issue/snapshot-only locator ablation after conditional edit diagnosis."""
import json,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/improvement_program_v1/blind_locator_conditional_followup_v1';OUT.mkdir(exist_ok=False)
tasks=['fastapi_14349','fastapi_14372','rich_3480','rich_3518'];hints=OUT/'locator_hints.json';python=ROOT/'.venv/bin/python'
(OUT/'status.json').write_text(json.dumps({'stage':'building_gold_free_hints'}))
subprocess.run([str(python),str(ROOT/'gemma4-swe/scripts/build_locator_hints_v1.py'),'--task-ids',*tasks,'--output',str(hints)],cwd=ROOT,check=True)
metadata=json.loads(hints.read_text());metadata['selection_gold_informed']=True;metadata['selection_note']='Task selection used prior evaluation and reference analysis; hint content uses issue and snapshot only';hints.write_text(json.dumps(metadata,indent=2))
for _ in range(180):
 try:
  with urllib.request.urlopen('http://127.0.0.1:8002/v1/models',timeout=3) as response:models=json.load(response)
  if 'gemma-4-e4b-it-qat-w4a16-ct' in {m['id'] for m in models['data']}:break
 except Exception:pass
 time.sleep(5)
else:raise RuntimeError('Diagnostic runtime unavailable')
common=[str(python),str(ROOT/'gemma4-swe/scripts/run_provenanced_panel.py'),'--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',str(ROOT/'models/gemma-4-E4B-it-qat-w4a16-ct'),'--container-name','vllm-gemma-targeted-full-context-eval-v4','--server-port','8002','--submission-dir',str(ROOT/'submissions/e4b_tool_protocol_prompt_v1'),'--task-ids',*tasks,'--selection-basis','Diagnostic task selection reference-informed; hint contents use only issue and exact base snapshot','--execute']
for phase in ['control','locator']:
 (OUT/'status.json').write_text(json.dumps({'stage':'evaluating_'+phase}))
 args=common+['--candidate','E4B_blind_locator_conditional_'+phase+'_v1']
 if phase=='locator':args+=['--locator-hints',str(hints)]
 with (OUT/(phase+'.log')).open('w') as log:subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
(OUT/'status.json').write_text(json.dumps({'stage':'complete_pending_review'}))
