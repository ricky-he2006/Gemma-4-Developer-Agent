import subprocess,glob,json,pathlib,sys
R=pathlib.Path.cwd();py=str(R/'.venv/bin/python');out=R/'experiments/exp_G001_verify_fix'
refs=sorted(glob.glob('results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json'));panels=[json.load(open(f))['task_ids'] for f in refs];assert len(panels)==3 and len(set(sum(panels,[])))==32
ps=[]
for i,ids in enumerate(panels):
 cmd=[py,'-c',"import runpy,sys; d=runpy.run_path('experiments/exp_G001_verify_fix/panel_runner.py'); d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",'--candidate',f'exp_G001_verify_fix_val32_c{i}','--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path','models/gemma-4-E4B-it-qat-w4a16-ct','--submission-dir','submissions/exp_G001_verify_fix','--server-port','8010','--container-name','vllm-e4b-m001-m002','--selection-basis','same_G001_val32_panel_verification_fix','--execute','--task-ids',*ids]
 ps.append(subprocess.Popen(cmd,stdout=open(out/f'c{i}.log','w'),stderr=subprocess.STDOUT))
codes=[p.wait() for p in ps];print('EXIT_CODES',codes,flush=True)
dirs=sorted(glob.glob('results/improvement_program_v1/candidate_exp_G001_verify_fix_val32_c*'))
for i,d in enumerate(dirs):(out/f'c{i}').symlink_to((R/d).resolve(),target_is_directory=True)
r=subprocess.run([py,'experiments/eval_helper.py','G001_verify_fix',*dirs],capture_output=True,text=True);(out/'score.txt').write_text(r.stdout+r.stderr);print(r.stdout,flush=True)
sys.exit(int(any(codes) or r.returncode))
