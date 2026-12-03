#!/usr/bin/env python3
"""Nondeployable localized-edit learning check. Verified teacher patches only; no adapter export."""
import hashlib,importlib.util,json,subprocess,time,uuid
from pathlib import Path
R=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 import torch
 from peft import LoraConfig,get_peft_model
 spec=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
 O=R/'results/improvement_program_v1'/('e4b_localized_edit_learning_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid.uuid4().hex[:6]);O.mkdir()
 data=R/'gemma4-swe/data/improvement_program_v1/e4b_localized_teacher_patch_v2/train';model_path=R/'models/gemma-4-E4B-it-qat-w4a16-ct'
 paths=sorted(data.glob('*.json'));rows=[json.loads(p.read_text()) for p in paths]
 assert all(r['provenance']['training_eligible_for_localized_patch_objective'] and not r['provenance']['gold_exposed'] for r in rows)
 rejected={x['patch_sha256'] for x in json.loads((R/'gemma4-swe/data/improvement_program_v1/training_patch_revocations.json').read_text())['patches']};assert all(r['provenance']['source_patch_sha256'] not in rejected for r in rows)
 manifest={'pre_run':True,'deployable':False,'weights_exported':False,'purpose':'optimizer and edit supervision diagnostic only, not autonomous solving or generalization','base_sha256':sha(model_path/'model.safetensors'),'script_sha256':sha(Path(__file__)),'trainer_sha256':sha(R/'gemma4-swe/train/train_lora.py'),'data_sha256':{str(p.relative_to(R)):sha(p) for p in paths},'task_ids':sorted({r['task_id'] for r in rows}),'dataset_manifest_sha256':sha(data.parent/'manifest.json'),'patch_revocations_sha256':sha(R/'gemma4-swe/data/improvement_program_v1/training_patch_revocations.json'),'seed':1337,'learning_rates':[2e-5],'steps_per_branch':2*len(rows),'sampling':'two passes over frozen localized training examples; repeated exposures explicitly diagnostic','optimizer':'AdamW, weight_decay=0','grad_clip':0.5,'rank':4,'alpha':8,'targets':['q_proj','k_proj','v_proj','o_proj'],'heldout_used':False,'initialization':'fresh adapter identical reset per branch; exact same QAT checkpoint','git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()};(O/'manifest.pre_run.json').write_text(json.dumps(manifest,indent=2));print(O,flush=True)
 tr.set_seed(1337);model,tok=tr.load_base(str(model_path),{'qat':True,'materialize_weights':True,'attn':'sdpa'})
 model=get_peft_model(model,LoraConfig(r=4,lora_alpha=8,lora_dropout=0,target_modules=manifest['targets'],exclude_modules=tr.VISION_EXCLUDE_REGEX,task_type='CAUSAL_LM'));model.config.use_cache=False
 schemas=[t for t in tr._strip_tool_descriptions(tr._runtime_tool_schemas()) if t['function']['name']=='edit_file'];samples=[]
 for record in rows:
  messages=record['messages'];index=next(i for i,m in enumerate(messages) if any(c['function']['name']=='edit_file' for c in m.get('tool_calls',[])))
  prefix=[{**m,'loss':False} if m['role']=='assistant' else dict(m) for m in messages[:index]]+[{**messages[index],'loss':True}]
  ids,mask=tr.render_messages(tok,prefix,False,schemas);assert len(ids)<=8192 and any(mask)
  samples.append((record['example_id'],ids,[x if yes else -100 for x,yes in zip(ids,mask)]))
 (O/'supervised_edit_text.json').write_text(json.dumps([{'task_id':t,'tokens':len(ids),'labels':tok.decode([x for x in labels if x!=-100])} for t,ids,labels in samples],indent=2))
 device=model.get_input_embeddings().weight.device
 def batch(s):
  _,ids,labels=s;x=torch.tensor([ids],device=device);return {'input_ids':x,'attention_mask':torch.ones_like(x),'labels':torch.tensor([labels],device=device),'mm_token_type_ids':torch.zeros_like(x)}
 def evaluate():
  model.eval();values=[]
  with torch.no_grad():
   for s in samples:
    result=model(**batch(s));labels=torch.tensor(s[2][1:],device=device);active=labels!=-100;prediction=result.logits[0,:-1].argmax(-1);accuracy=float((prediction[active]==labels[active]).float().mean().cpu());values.append({'task_id':s[0],'edit_nll':float(result.loss.float().cpu()),'teacher_forced_token_accuracy':accuracy});del result
  return values
 trainable=[p for p in model.parameters() if p.requires_grad];initial=[p.detach().clone() for p in trainable];branches=[]
 for lr in manifest['learning_rates']:
  with torch.no_grad():
   for p,original in zip(trainable,initial):p.copy_(original)
  optimizer=torch.optim.AdamW(trainable,lr=lr,weight_decay=0);before=evaluate();steps=[]
  for step in range(manifest['steps_per_branch']):
   model.train();optimizer.zero_grad(set_to_none=True);s=samples[step%len(samples)];output=model(**batch(s));loss=output.loss;assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(trainable,0.5);assert torch.isfinite(norm);optimizer.step();row={'step':step+1,'task_id':s[0],'loss':float(loss.detach().float().cpu()),'grad_norm_before_clip':float(norm.float().cpu()),'lr':lr};steps.append(row);print(row,flush=True);del output,loss
  after=evaluate();branch={'lr':lr,'before':before,'after':after,'steps':steps};branches.append(branch);(O/'report.partial.json').write_text(json.dumps(branches,indent=2));print('branch',branch,flush=True);del optimizer
 report={'branches':branches,'weights_exported':False,'autonomous_solving_tested':False,'heldout_used':False,'limit':'Repeated teacher-forced edit fitting is a pipeline capacity check, not a deployable experiment or generalization result.'};(O/'report.json').write_text(json.dumps(report,indent=2));print('DONE',O,flush=True)
if __name__=='__main__':main()
