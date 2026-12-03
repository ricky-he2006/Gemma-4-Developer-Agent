from pathlib import Path
import shutil,json,hashlib,glob
from adk_submission import validate_directory
R=Path.cwd();out=R/'experiments/exp_G002_nemotron_blend';src=R/'submissions/exp_G001_verify_fix';dst=R/'submissions/exp_G002_nemotron_teacher';model='nvidia/nemotron-3-ultra-550b-a55b'
assert not dst.exists();shutil.copytree(src,dst,ignore=shutil.ignore_patterns('adapters'))
for p in (dst/'sub_agents').glob('*.yaml'):
 lines=[('model: '+model if l.startswith('model:') else l) for l in p.read_text().splitlines() if not l.startswith('adapter:')];p.write_text('\n'.join(lines)+'\n')
for p in (dst/'configs').glob('sampling*.yaml'):
 import yaml
 d=yaml.safe_load(p.read_text());d.pop('thinking_config',None);p.write_text(yaml.safe_dump(d))
validate_directory(dst)
s=(R/'local_verify/run_agent.py').read_text()
s=s.replace('if not (run_manifest.get("checkpoint_sha256") or run_manifest.get("adapter_sha256")):', 'if not (run_manifest.get("cloud_provider") == "NVIDIA NIM" and run_manifest.get("cloud_model_id") == MODEL_NAME):')
start=s.index('    server = VllmServer(');end=s.index('    raw = yaml.safe_load',start)
s=s[:start]+'''    from adk_submission.registry import ModelRegistry
    from google.adk.models.lite_llm import LiteLlm
    from dotenv import dotenv_values
    cloud_key = os.environ.get("NVIDIA_API_KEY") or dotenv_values(ROOT / ".env").get("NVIDIA_API_KEY")
    if not cloud_key: sys.exit("NVIDIA_API_KEY missing")
    models = ModelRegistry()
    models.register(MODEL_NAME, LiteLlm(model="openai/"+MODEL_NAME, api_base="https://integrate.api.nvidia.com/v1", api_key=cloud_key, timeout=90, num_retries=2))

'''+s[end:]
s=s.replace('"checkpoint_sha256": checkpoint_sha256,','"checkpoint_sha256": checkpoint_sha256,\n                "cloud_model_id": MODEL_NAME,')
# This isolated runner is in experiments/, so retain the actual repo root.
s=s.replace('ROOT = Path(__file__).resolve().parents[1]', 'ROOT = Path(__file__).resolve().parents[2]')
(out/'run_teacher_agent.py').write_text(s)
split=json.loads((R/'local_verify/split.json').read_text());dev=set(split['dev']);val=set()
for f in glob.glob(str(R/'results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json')):val.update(json.load(open(f))['task_ids'])
assert len(dev)==91 and len(val)==32 and not dev&val
(out/'split_audit.json').write_text(json.dumps({'dev91':sorted(dev),'val32':sorted(val),'overlap':[]},indent=2))
print('TEACHER_ADK_VALIDATION=OK DEV91_VAL32_OVERLAP=0')
