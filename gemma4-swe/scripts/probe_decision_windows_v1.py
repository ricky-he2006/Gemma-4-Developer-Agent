#!/usr/bin/env python3
"""Dry-run complete-observation action windows; does not train or approve data."""
import importlib.util,json,hashlib,time,uuid
from pathlib import Path
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[2];O=R/'results/improvement_program_v1'/('decision_windows_probe_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid.uuid4().hex[:6]);O.mkdir()
S=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(S);S.loader.exec_module(tr)
tok=AutoTokenizer.from_pretrained(R/'models/gemma-4-31B-it-qat-w4a16-ct',local_files_only=True);schema=tr._strip_tool_descriptions(tr._runtime_tool_schemas())
src=R/'gemma4-swe/data/improvement_program_v1/sft_candidate4_expanded_acquisition_v1/train'
files=sorted(src.glob('*.json'));manifest={'pre_run':True,'experiment_id':O.name,'purpose':'offline complete-observation next-action fitting diagnostic; not training data','script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'max_tokens':4096,'selection_uses_future_edit_content':False}
(O/'manifest.pre_run.json').write_text(json.dumps(manifest,indent=2));rows=[]
for p in files:
 d=json.loads(p.read_text());ms=d.get('messages',[])
 if not ms:continue
 # Keep original system and legitimate task input, removing only workspace tree.
 head=tr._fit_context(ms[:2],10**9);turns=[];current=[]
 for m in ms[2:]:
  if m.get('role')=='assistant' and current and current[-1].get('role')=='tool':turns.append(current);current=[]
  current.append(m)
 if current:turns.append(current)
 for i,turn in enumerate(turns):
  # Target is one assistant action; preserve its preceding complete interactions.
  target=[m for m in turn if m.get('role')=='assistant']
  if not any(m.get('tool_calls') for m in target):continue
  history=[m for t in turns[:i] for m in t]
  groups=[];g=[]
  for m in history:
   if m.get('role')=='assistant' and g and g[-1].get('role')=='tool':groups.append(g);g=[]
   g.append(m)
  if g:groups.append(g)
  chosen=[]
  for group in reversed(groups):
   trial=head+[dict(m,loss=False) for m in group+chosen]+target
   ids,mask=tr.render_messages(tok,trial,False,schema)
   if len(ids)>4096:break
   chosen=group+chosen
  fitted=head+[dict(m,loss=False) for m in chosen]+target;ids,mask=tr.render_messages(tok,fitted,False,schema)
  rows.append({'task_id':d.get('task_id',p.stem),'action_group':i,'fits':len(ids)<=4096,'tokens':len(ids),'loss_tokens':sum(mask),'prior_complete_messages_retained':len(chosen),'tool_observation_truncated':False,'has_prior_tool_observation':any(m.get('role')=='tool' for m in chosen)})
report={'training_started':False,'rows':rows,'action_windows':len(rows),'fit':sum(r['fits'] for r in rows),'fit_with_prior_observation':sum(r['fits'] and r['has_prior_tool_observation'] for r in rows),'caveat':'Dropping earlier interactions can lose reasoning evidence. Fitting alone does not establish causal validity or transfer. This is a diagnostic, not an approved dataset.'}
(O/'report.json').write_text(json.dumps(report,indent=2));print(O);print({k:v for k,v in report.items() if k not in ['rows','caveat']})
