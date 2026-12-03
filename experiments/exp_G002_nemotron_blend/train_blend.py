from pathlib import Path
import sys,json,hashlib
R=Path.cwd();out=R/'experiments/exp_G002_nemotron_blend';sys.path.insert(0,str(R/'gemma4-swe/train'));sys.path.insert(0,str(R/'gemma4-swe/scripts'))
import train_lora
from sanitize_sft_tool_schema import process_record,SCHEMA
SCHEMA.update({'load_skill':({'skill_name':str},{}),'list_skills':({},{}),'load_skill_resource':({'skill_name':str,'file_path':str},{}),'run_skill_script':({'skill_name':str,'file_path':str},{'args':(list,dict),'short_options':dict,'positional_args':list})})
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def preflight(args,cfg):
 data=Path(args.data);m=json.loads((data/'manifest.json').read_text());a=json.loads((out/'split_audit.json').read_text());val=set(a['val32']);dest=Path(args.out)
 assert m['count']==164 and m['G001_count']==m['teacher_sampling_count']==82 and m['teacher_unique_wins']>0
 assert not dest.exists() or not any(dest.iterdir()),'Refusing output overwrite'
 assert cfg['rank']==16 and cfg['alpha']==32 and cfg['max_len']==8192 and set(cfg['target_modules'])=={'q_proj','k_proj','v_proj','o_proj'}
 for item in m['rows']:
  p=R/item['path'];assert sha(p)==item['sha256'];r=json.loads(p.read_text());assert r['instance_id'] not in val
  _,issues,_=process_record(r,normalize=False);assert not issues
  if item['group']=='g001':
   s=r['blend_provenance'];assert sha(R/s['source_path'])==s['source_sha256']
  else:
   pr=r['provenance'];trace=R/pr['trajectory_path'];assert sha(trace)==pr['trajectory_sha256'] and pr['evaluator_resolved'] is True
   rows=[json.loads(l) for l in (trace.parent.parent/'task_results.jsonl').read_text().splitlines() if l.strip()];rr=next(x for x in rows if x['attempt_id']==pr['attempt_id']);assert rr['resolved'] is True and rr['evaluated_patch_sha256']==pr['evaluated_patch_sha256'];patch=trace.parent.parent/'patches'/f'{r["instance_id"]}.patch';assert sha(patch)==pr['evaluated_patch_sha256']
 dest.mkdir(exist_ok=True);(dest/'experiment_training_manifest.json').write_text(json.dumps({'scope':'user_requested_dev91_nemotron_and_existing_G00182','dataset_manifest_sha256':sha(data/'manifest.json'),'model_sha256':sha(Path(args.model_path)/'model.safetensors'),'config_sha256':sha(Path(args.config)),'val32_overlap':0},indent=2));return dest
train_lora._preflight_training_manifest=preflight
original_schemas=train_lora._runtime_tool_schemas
# Match the additional skill tools actually available in the verification harness.
def schemas():
 from google.adk.tools.skill_toolset import ListSkillsTool,LoadSkillTool,LoadSkillResourceTool,RunSkillScriptTool
 from google.adk.models.lite_llm import _function_declaration_to_tool_param
 return original_schemas()+[_function_declaration_to_tool_param(c(None)._get_declaration()) for c in [ListSkillsTool,LoadSkillTool,LoadSkillResourceTool,RunSkillScriptTool]]
train_lora._runtime_tool_schemas=schemas
orig_eval=train_lora.eval_losses;train_lora.eval_losses=lambda model,collator,samples:orig_eval(model,collator,samples[:5])
sys.argv=['train_blend','--config',str(out/'config.yaml'),'--model-path',str(R/'models/gemma-4-E4B-it-qat-w4a16-ct'),'--data',str(out/'data'),'--out',str(R/'adapters/exp_G002_nemotron_blend')]
train_lora.main()
