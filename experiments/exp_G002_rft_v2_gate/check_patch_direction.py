import tarfile,tempfile,json,subprocess
from pathlib import Path
O=Path('experiments/exp_G002_rft_v2_gate');out=[]
for l in (O/'repo_disjoint_tasks.jsonl').read_text().splitlines():
 r=json.loads(l)
 with tempfile.TemporaryDirectory() as td:
  with tarfile.open(Path('results/swesmith_distill/snapshots')/(r['instance_id']+'.tgz')) as t:t.extractall(td,filter='data')
  checks={}
  for reverse in [False,True]:
   p=subprocess.run(['git','apply','--check',*(['-R'] if reverse else [])],cwd=td,input=r['patch'],text=True,capture_output=True);checks['reverse' if reverse else 'forward']=p.returncode==0
  out.append({'task':r['instance_id'],**checks});print(out[-1],flush=True)
(O/'patch_directions.json').write_text(json.dumps(out,indent=2))
