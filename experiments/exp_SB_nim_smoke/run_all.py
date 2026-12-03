#!/usr/bin/env python3
import json, os, subprocess, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
TASKS=json.loads((OUT/'TASKS.json').read_text())['tasks']
MODELS=json.loads((OUT/'TASKS.json').read_text())['models']
runner=OUT/'run_nim_smoke_agent.py'

def slug(m): return m.replace('/', '__').replace('.', '_')

procs=[]
for model in MODELS:
    bundle=OUT/slug(model)
    results=bundle/'results'
    results.mkdir(parents=True, exist_ok=True)
    if any(results.iterdir()):
        print('SKIP nonempty results', model); continue
    env=dict(os.environ)
    env.update({
        'SUBMISSION_DIR': str(bundle/'submission'),
        'RESULTS_DIR': str(results),
        'GEMMA_MODEL_NAME': model,
        'EXPERIMENT_MANIFEST_PATH': str(bundle/'manifest.pre_run.json'),
        'VLLM_API_BASE': 'https://integrate.api.nvidia.com/v1',
        'NIM_ENABLE_THINKING': '1',
        'NIM_HTTP_TIMEOUT': '300',
    })
    log=open(bundle/'run.log','w')
    p=subprocess.Popen([str(ROOT/'.venv/bin/python'), '-u', str(runner), *TASKS], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    procs.append((model,p,bundle))
    print('STARTED', model, 'pid', p.pid, flush=True)

for model,p,bundle in procs:
    rc=p.wait()
    print('DONE', model, 'rc', rc, flush=True)
    tr=bundle/'results'/'task_results.jsonl'
    if tr.exists():
        import json as J
        rows=[J.loads(l) for l in tr.read_text().splitlines() if l.strip()]
        for r in rows:
            print(f"  {r['instance_id']}: resolved={r.get('resolved')} exit={r.get('test_exit_code')} err={(r.get('error') or '')[:120]} patch={r.get('agent_patch_size')}", flush=True)
print('ALL_DONE', flush=True)
