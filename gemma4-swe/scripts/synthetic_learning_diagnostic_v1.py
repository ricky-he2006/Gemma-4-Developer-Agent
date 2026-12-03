#!/usr/bin/env python3
"""Isolated synthetic learning diagnostic. Never creates a submission adapter.

Uses scripted, explicitly synthetic exercises; no competition tasks, gold, or
teacher trajectories. Production training eligibility checks stay unchanged.
"""
import argparse,hashlib,importlib.util,json,time,uuid,platform,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()
def main():
 import torch
 from peft import PeftModel,LoraConfig,get_peft_model
 ap=argparse.ArgumentParser()
 ap.add_argument('--model-path',type=Path,default=R/'models/gemma-4-31B-it-qat-w4a16-ct')
 ap.add_argument('--fresh-adapter',action='store_true')
 ap.add_argument('--materialize-weights',action='store_true')
 ap.add_argument('--no-gradient-checkpointing',action='store_true')
 args=ap.parse_args();model_path=args.model_path.resolve()
 spec=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
 O=R/'results/improvement_program_v1'/('synthetic_learning_diagnostic_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid.uuid4().hex[:6]);O.mkdir()
 parent=R/'results/improvement_program_v1/checkpoints/candidate_C_committed_ea90_pointer'
 exercises=[]
 for split,offset in [('train',0),('diagnostic_holdout',10)]:
  for j in range(4):
   n=offset+j+2;name=f'is_at_least_{n}';old=f'def {name}(value):\n    return value > {n}\n';new=f'def {name}(value):\n    return value >= {n}\n'
   before={};after={};exec(old,before);exec(new,after)
   tests=[(n-1,False),(n,True),(n+1,True)]
   exercises.append({'id':f'synthetic_boundary_{n}','split':split,'source':old,'fixed_source':new,'description':f'{name} must return true at the boundary {n}, false below it and true above it. Fix the function.','tests':tests,'before_pass':all(before[name](x)==y for x,y in tests),'after_pass':all(after[name](x)==y for x,y in tests)})
 assert all(not e['before_pass'] and e['after_pass'] for e in exercises)
 cfg={'qat':True,'attn':'sdpa','materialize_weights':args.materialize_weights,'gradient_checkpointing':not args.no_gradient_checkpointing}
 manifest={'pre_run':True,'experiment_id':O.name,'purpose':'scripted synthetic pipeline learning diagnostic; not a genuine acquisition corpus','deployable':False,'competition_data_used':False,'script_sha256':sha(Path(__file__)),'parent_adapter_sha256':None if args.fresh_adapter else sha(parent/'adapter_model.safetensors'),'base_config_sha256':sha(model_path/'config.json'),'optimizer':'AdamW','lr':2e-5,'steps':8,'grad_clip':0.5,'seed':1337,'cfg':cfg,'exercises':exercises,'model_path':str(model_path),'fresh_lora':{'rank':4,'alpha':8,'dropout':0,'targets':['q_proj','v_proj']} if args.fresh_adapter else None}
 manifest.update(base_weights_sha256=sha(model_path/'model.safetensors'),
                 template_sha256=sha(model_path/'chat_template.jinja'),
                 training_helper_sha256=sha(R/'gemma4-swe/train/train_lora.py'),
                 platform=platform.platform(),torch_version=torch.__version__,
                 git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                 git_dirty_state_sha256=hashlib.sha256(subprocess.check_output(['git','status','--porcelain'])).hexdigest())
 (O/'manifest.pre_run.json').write_text(json.dumps(manifest,indent=2));print(O,flush=True)
 tr.set_seed(1337);model,tok=tr.load_base(str(model_path),cfg)
 if args.materialize_weights:
  from compressed_tensors.offload.module import remove_module_offload
  materialized=0
  for module in list(model.modules()):
   if hasattr(module,'_original_forward_func'):
    remove_module_offload(module,onload_tensors=True);materialized+=1
  model.to('cuda')
  (O/'materialization.json').write_text(json.dumps({'offload_wrappers_removed':materialized,'parameter_devices':sorted({str(p.device) for p in model.parameters()}),'parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters())},indent=2))
 if args.fresh_adapter:
  model=get_peft_model(model,LoraConfig(r=4,lora_alpha=8,lora_dropout=0,target_modules=['q_proj','v_proj'],exclude_modules=tr.VISION_EXCLUDE_REGEX,task_type='CAUSAL_LM'))
 else:
  model=PeftModel.from_pretrained(model,str(parent),is_trainable=True)
 if not args.no_gradient_checkpointing:
  model.enable_input_require_grads();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 model.config.use_cache=False
 schemas=tr._strip_tool_descriptions(tr._runtime_tool_schemas());samples=[]
 for e in exercises:
  messages=[{'role':'system','content':'Fix the provided Python function using one edit_file tool call. Use exact source text. No explanation.'},{'role':'user','content':e['description']+'\nFile: demo.py\n```python\n'+e['source']+'```'},{'role':'assistant','content':'','tool_calls':[{'id':'call_1','type':'function','function':{'name':'edit_file','arguments':{'filepath':'demo.py','old_string':e['source'],'new_string':e['fixed_source']}}}]}]
  ids,mask=tr.render_messages(tok,messages,False,schemas);labels=[x if m else -100 for x,m in zip(ids,mask)];assert any(mask)
  samples.append((e,ids,labels))
 device=model.get_input_embeddings().weight.device
 def batch(sample):
  _,ids,labels=sample;x=torch.tensor([ids],device=device);return {'input_ids':x,'attention_mask':torch.ones_like(x),'labels':torch.tensor([labels],device=device),'mm_token_type_ids':torch.zeros_like(x)}
 def evaluate():
  model.eval();out=[]
  with torch.no_grad():
   for s in samples:
    result=model(**batch(s));out.append({'id':s[0]['id'],'split':s[0]['split'],'loss':float(result.loss.float().cpu())});del result
  return out
 norm_before=tr.adapter_weight_norm(model)
 before=evaluate();(O/'loss_before.json').write_text(json.dumps(before,indent=2));print('before',before,flush=True)
 params=[p for p in model.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=2e-5);steps=[];model.train()
 train=[s for s in samples if s[0]['split']=='train']
 for step in range(8):
  optimizer.zero_grad(set_to_none=True);out=model(**batch(train[step%len(train)]));loss=out.loss
  if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
  loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,0.5)
  if not torch.isfinite(norm):raise RuntimeError('nonfinite gradient')
  optimizer.step();row={'step':step+1,'loss':float(loss.detach().float().cpu()),'gradient_norm_before_clip':float(norm.float().cpu())};steps.append(row);(O/'steps.json').write_text(json.dumps(steps,indent=2));print(row,flush=True);del out,loss
 after=evaluate();report={'before':before,'after':after,'steps':steps,'adapter_norm_before':norm_before,'adapter_norm_after':tr.adapter_weight_norm(model),'parent_unchanged':True if args.fresh_adapter else sha(parent/'adapter_model.safetensors')==manifest['parent_adapter_sha256'],'weights_exported':False,'conclusion_limit':'Lower teacher-forced loss proves optimization on these synthetic targets only. It does not prove autonomous solving or Kaggle improvement. Behavioral generation and transfer remain separate gates.'};(O/'report.json').write_text(json.dumps(report,indent=2));print('after',after,flush=True)
if __name__=='__main__':main()
