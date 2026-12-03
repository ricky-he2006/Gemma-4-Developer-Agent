from pathlib import Path
import shutil,json,hashlib,glob,yaml
from adk_submission import validate_directory
R=Path.cwd();out=R/'experiments/exp_G002_rft_v2';src=R/'submissions/exp_G001_sft82';dst=R/'submissions/exp_G001_pass8'
assert not dst.exists();shutil.copytree(src,dst)
for p in (dst/'configs').glob('sampling*.yaml'):
 d=yaml.safe_load(p.read_text());d['temperature']=0.75;d['top_p']=0.95;p.write_text(yaml.safe_dump(d,sort_keys=False))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
fixed={str(p.relative_to(src)):sha(p) for p in src.rglob('*') if p.is_file() and not str(p.relative_to(src)).startswith('configs/sampling')}
assert all(sha(dst/p)==h for p,h in fixed.items())
validate_directory(dst)
split=json.loads((R/'local_verify/split.json').read_text());dev=set(split['dev']);v38={json.loads(l)['instance_id'] for l in (R/'gemma4-swe/data/splits/validation.jsonl').read_text().splitlines() if l.strip()};clean=set(json.loads((R/'gemma4-swe/data/splits/clean_heldout.json').read_text())['tasks']);v32=set()
for f in glob.glob(str(R/'results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json')):v32.update(json.load(open(f))['task_ids'])
assert len(dev)==91 and len(v32)==32 and len(v38)==38 and not dev&(v32|v38|clean)
(out/'split_audit.json').write_text(json.dumps({'dev91':sorted(dev),'val32':sorted(v32),'val38':sorted(v38),'clean_heldout':sorted(clean),'overlap':[]},indent=2))
(out/'unchanged_g001_hashes.json').write_text(json.dumps(fixed,indent=2))
print('ADK_VALIDATION=OK ALL_NON_SAMPLING_FILES_IDENTICAL=YES DEV91_DISJOINT_VAL32_VAL38_CLEAN=YES')
