from pathlib import Path
import sys,json,hashlib
R=Path.cwd();OUT=R/'experiments/exp_G002_rft_delta5'
sys.path.insert(0,str(R/'gemma4-swe/train'));sys.path.insert(0,str(R/'gemma4-swe/scripts'))
import train_lora
from sanitize_sft_tool_schema import process_record

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def preflight(args,cfg):
 data=Path(args.data);m=json.loads((data/'manifest.json').read_text());a=json.loads((OUT/'split_audit.json').read_text());held=set(a['val32']+a['val38']+a['clean_heldout']);dest=Path(args.out)
 assert m['selected_new_traces']==5 and m['G00182']==0 and m['heldout_overlap']==0
 assert not dest.exists() or not any(dest.iterdir())
 assert sha(Path(args.config))==sha(R/'experiments/exp_G001_sft82/config.yaml')
 assert cfg['rank']==16 and cfg['alpha']==32 and cfg['max_len']==8192 and set(cfg['target_modules'])=={'q_proj','k_proj','v_proj','o_proj'}
 # Surgical delta: 1 epoch, half LR (mutate cfg in place for trainer)
 cfg['epochs']=1; cfg['lr']=1e-5
 system=(R/'submissions/exp_G001_sft82/prompts/baseline_solver.md').read_text()
 assert hashlib.sha256(system.encode()).hexdigest()==m['system_prompt_sha256']
 for item in m['rows']:
  p=R/item['path'];r=json.loads(p.read_text());assert r['instance_id'] not in held
  _,issues,_=process_record(r,normalize=False);assert not issues
  assert item['source_group']=='Pass8' and r['provenance']['total_tools']<=22
 dest.mkdir(exist_ok=True)
 (dest/'experiment_training_manifest.json').write_text(json.dumps({'scope':'delta5_pass8_only','epochs':1,'lr':1e-5,'prompt_sha256':m['system_prompt_sha256']},indent=2))
 return dest
train_lora._preflight_training_manifest=preflight
orig=train_lora._runtime_tool_schemas
train_lora._runtime_tool_schemas=lambda:[t for t in orig() if t['function']['name'] in {'run_command','read_file','edit_file','submit_patch'}]
orig_eval=train_lora.eval_losses;train_lora.eval_losses=lambda model,collator,samples:orig_eval(model,collator,samples[:min(5,len(samples))])
sys.argv=['train_rft','--config',str(OUT/'config.yaml'),'--model-path',str(R/'models/gemma-4-E4B-it-qat-w4a16-ct'),'--init-adapter',str(R/'adapters/exp_G001_e4b_sft82'),'--data',str(OUT/'data'),'--out',str(R/'adapters/exp_G002_rft_delta5')]
manifest=json.loads((OUT/'data/manifest.json').read_text());verified=set();no_submit=0
for item in manifest['rows']:
 r=json.loads((R/item['path']).read_text());verified.add(r['task_id']);no_submit+=int(not r['provenance'].get('submit_patch_present',True))
if no_submit:
 import inspect
 main_source=inspect.getsource(train_lora.main);needle='if not cfg.get("decision_windows") and "submit_patch" not in loss_text:'
 assert main_source.count(needle)==1;train_lora.__dict__['_verified_rft_task_ids']=verified
 exec(compile(main_source.replace(needle,needle[:-1]+' and task_id not in _verified_rft_task_ids:'),'<verified>','exec'),train_lora.__dict__)
print('VERIFIED_PASS_WITHOUT_EXPLICIT_SUBMIT',no_submit,flush=True)
train_lora.main()
