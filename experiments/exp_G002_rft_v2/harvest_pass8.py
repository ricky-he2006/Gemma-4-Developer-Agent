from pathlib import Path
import subprocess,json,random,concurrent.futures,glob,sys,hashlib
R=Path.cwd();out=R/'experiments/exp_G002_rft_v2';py=str(R/'.venv/bin/python');container='vllm-e4b-g001-pass8'
audit=json.loads((out/'split_audit.json').read_text());dev=audit['dev91'];assert len(dev)==91 and not set(dev)&set(audit['val32']+audit['val38']+audit['clean_heldout'])
for rel,h in json.loads((out/'unchanged_g001_hashes.json').read_text()).items():
 with (R/'submissions/exp_G001_pass8'/rel).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
# Wait for one server startup event, rather than polling/sleeping.
p=subprocess.Popen(['docker','logs','-f',container],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
for line in p.stdout:
 if 'Engine core initialization failed' in line:raise RuntimeError(line)
 if 'Application startup complete' in line:break
p.terminate()
jobs=[]
for k in range(8):
 ids=list(dev);random.Random(1337+k).shuffle(ids)
 for c in range(6):jobs.append((k,c,ids[c::6]))
(out/'plan.json').write_text(json.dumps({'K':8,'concurrency':6,'temperature':0.75,'top_p':0.95,'attempts':728,'jobs':[{'rollout':k,'chunk':c,'task_ids':ids} for k,c,ids in jobs]},indent=2))
def run(job):
 k,c,ids=job;label=f'exp_G001_pass8_k{k:02d}_c{c:02d}';log=out/f'{label}.log'
 command=[py,'gemma4-swe/scripts/run_provenanced_panel.py','--candidate',label,'--adapter','adapters/exp_G001_e4b_sft82','--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path','models/gemma-4-E4B-it-qat-w4a16-ct','--submission-dir','submissions/exp_G001_pass8','--server-port','8010','--container-name',container,'--selection-basis',f'dev91_pass8_rollout_{k}_chunk_{c}_untouched_G001','--execute','--task-ids',*ids]
 print('START',label,len(ids),flush=True)
 with log.open('w') as f:r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
 print('FINISH',label,'exit',r.returncode,flush=True);return r.returncode
codes=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 for f in concurrent.futures.as_completed([pool.submit(run,j) for j in jobs]):codes.append(f.result())
print('PASS8_ALL_JOBS_DONE',codes,flush=True);sys.exit(int(any(codes)))
