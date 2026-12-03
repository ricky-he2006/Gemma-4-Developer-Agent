"""Measure intact student action prefixes before selecting a pilot."""
import importlib.util
import json
from pathlib import Path
from transformers import AutoTokenizer
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('trainer',ROOT/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/gemma-4-E4B-it-qat-w4a16-ct',local_files_only=True)
rows=[]
for path in sorted((ROOT/'gemma4-swe/data/improvement_program_v1/reference_teacher_training_bank_v1').glob('*/workflow.json')):
 record=json.loads(path.read_text());messages=record['messages'];actions=[]
 for index,message in enumerate(messages):
  if message.get('role')!='assistant' or not message.get('tool_calls') or message.get('loss') is False:continue
  prefix=[dict(m,loss=False) if m.get('role')=='assistant' else dict(m) for m in messages[:index]]+[message]
  ids,mask=tr.render_messages(tokenizer,prefix,False)
  actions.append({'index':index,'tokens':len(ids),'supervised_tokens':sum(mask),'fits_8192':len(ids)<=8192})
 rows.append({'task_id':record['task_id'],'actions':actions,'all_actions_fit':bool(actions) and all(a['fits_8192'] for a in actions)})
output=ROOT/'gemma4-swe/data/improvement_program_v1/reference_student_budget_v1.json';output.write_text(json.dumps({'rows':rows,'tool_schemas_included':False,'note':'Lower bound on actual context requirement; runtime schema must also fit before training'},indent=2));print(json.dumps({'tasks':len(rows),'intact_workflows_fit_lower_bound':sum(r['all_actions_fit'] for r in rows)}))
