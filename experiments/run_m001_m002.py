import subprocess,json,glob,pathlib,sys
R=pathlib.Path.cwd(); py=str(R/'.venv/bin/python')
# Wait on the server's startup event stream, without a polling loop.
p=subprocess.Popen(['docker','logs','-f','vllm-e4b-m001-m002'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
for line in p.stdout:
 if 'Application startup complete' in line: break
 if 'Engine core initialization failed' in line: raise RuntimeError(line)
p.terminate()
refs=sorted(glob.glob('results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json'))
panels=[json.load(open(f))['task_ids'] for f in refs];assert len(set(sum(panels,[])))==32
for name in ['exp_M001_merge_v2_g001','exp_M002_dual_g001_v2']:
 out=R/'experiments'/name;out.mkdir(exist_ok=True);ps=[]
 for i,ids in enumerate(panels):
  log=open(out/f'c{i}.log','w')
  cmd=[py,'-c',"import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",'--candidate',name+f'_val32_c{i}','--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path','models/gemma-4-E4B-it-qat-w4a16-ct','--submission-dir','submissions/'+name,'--server-port','8010','--container-name','vllm-e4b-m001-m002','--selection-basis','tier3_val38_full32','--execute','--task-ids',*ids]
  ps.append(subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT))
 codes=[p.wait() for p in ps]
 dirs=sorted(glob.glob('results/improvement_program_v1/candidate_'+name+'_val32_c*'))
 for i,d in enumerate(dirs): (out/f'c{i}').symlink_to((R/d).resolve(),target_is_directory=True)
 score=subprocess.run([py,'experiments/eval_helper.py',name,*dirs],capture_output=True,text=True)
 (out/'score.txt').write_text(score.stdout+score.stderr);print(score.stdout,flush=True)
 if any(codes) or score.returncode: raise RuntimeError((name,codes,score.stderr))
 rows=[json.loads(l) for d in dirs for l in (pathlib.Path(d)/'results/task_results.jsonl').read_text().splitlines() if l.strip()]
 assert len(rows)==32
 if sum(bool(r.get('resolved')) for r in rows)>5:
  from adk_submission import validate_directory
  validate_directory(R/'submissions'/name)
  winners=R/'experiments/m_winners.json'
  data=json.loads(winners.read_text()) if winners.exists() else []
  data.append([sum(bool(r.get('resolved')) for r in rows),name]);winners.write_text(json.dumps(data))
print('BOTH_EXPERIMENTS_DONE',flush=True)
