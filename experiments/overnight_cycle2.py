#!/usr/bin/env python3
import glob, json, os, pathlib, re, subprocess, time
ROOT=pathlib.Path(__file__).resolve().parents[1]
PY=str(ROOT/'.venv/bin/python')
CONTAINER='vllm-e4b-m001-m002'; PORT='8010'
JOURNAL=ROOT/'SANDBOX_JOURNAL.md'
OUT=ROOT/'experiments'/'exp_SB_cycle2'
TIER2=["fastapi_14077","fastapi_14297","fastapi_14463","fastapi_14616","rich_3471","rich_3882","rich_4077","fastapi_14360","rich_3934","fastapi_15588"]

def log(m):
    OUT.mkdir(parents=True, exist_ok=True)
    line=f"[{time.strftime('%F %T')}] {m}"
    print(line, flush=True)
    (OUT/'cycle2.log').open('a').write(line+'\n')
    JOURNAL.open('a').write(f"\n- cycle2: {m}\n")

def run_shards(name, sub, shards):
    out=ROOT/'experiments'/name; out.mkdir(parents=True, exist_ok=True)
    ps=[]
    for i,ids in enumerate(shards):
        cmd=[PY,'-c',"import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",
             '--candidate',f'{name}_c{i}','--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path','models/gemma-4-E4B-it-qat-w4a16-ct',
             '--submission-dir',f'submissions/{sub}','--server-port',PORT,'--container-name',CONTAINER,'--selection-basis',name,'--execute','--task-ids',*ids]
        ps.append(subprocess.Popen(cmd,cwd=ROOT,stdout=open(out/f'c{i}.log','w'),stderr=subprocess.STDOUT))
    codes=[p.wait() for p in ps]
    dirs=sorted(glob.glob(str(ROOT/f'results/improvement_program_v1/candidate_{name}_c*')))
    score=subprocess.run([PY,'experiments/eval_helper.py',name,*dirs],cwd=ROOT,capture_output=True,text=True)
    (out/'score.txt').write_text(score.stdout+score.stderr)
    log(score.stdout.strip())
    m=re.search(r'resolved=(\d+)/(\d+)', score.stdout+score.stderr)
    return (int(m.group(1)), int(m.group(2))) if m else (0,0)

def panels32():
    refs=sorted(glob.glob(str(ROOT/'results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json')))
    return [json.load(open(f))['task_ids'] for f in refs]

def package(sub, resolved, bar=5):
    if resolved<=bar: return
    subprocess.check_call([PY,'-c',f"from adk_submission import validate_directory, SubmissionLimits; validate_directory('submissions/{sub}', SubmissionLimits())"],cwd=ROOT)
    zp=ROOT/'submission_e4b_challenger.zip'
    if zp.exists(): zp.unlink()
    subprocess.check_call(['bash','-lc',f'cd submissions/{sub} && zip -r {zp} . -x "*.pyc" -x "*__pycache__*"'],cwd=ROOT)
    sha=subprocess.check_output(['sha256sum',str(zp)],text=True).strip()
    JOURNAL.open('a').write(f'\n## CHALLENGER {sub} {resolved}/32\n{sha}\n')
    log(f'CHALLENGER {sha}')

def main():
    os.chdir(ROOT)
    log('CYCLE2 START')
    shards=[TIER2[:5],TIER2[5:]]
    # 1) baseline sanity
    r,_=run_shards('exp_SB_020_t2','exp_SB_020_baseline_sanity',shards)
    log(f'sanity Tier2={r}/10 (expect ~3)')
    # 2) adapter-only dual
    r2,_=run_shards('exp_SB_022_t2','exp_SB_022_adapter_only_dual',shards)
    if r2>=3:
        r32,_=run_shards('exp_SB_022_val32','exp_SB_022_adapter_only_dual',panels32())
        package('exp_SB_022_adapter_only_dual', r32)
    # 3) topk graft
    if (ROOT/'submissions/exp_SB_014_topk_graft').exists():
        r3,_=run_shards('exp_SB_014_t2','exp_SB_014_topk_graft',shards)
        if r3>=3:
            r32,_=run_shards('exp_SB_014_val32','exp_SB_014_topk_graft',panels32())
            package('exp_SB_014_topk_graft', r32)
    # 4) if sanity failed badly, stop; else try SB_001a noclean
    if r>=2 and (ROOT/'submissions/exp_SB_001a_v2_g001_noclean').exists():
        r4,_=run_shards('exp_SB_001a_t2','exp_SB_001a_v2_g001_noclean',shards)
        if r4>=4:  # higher bar — only promote if clearly better Tier2
            r32,_=run_shards('exp_SB_001a_val32','exp_SB_001a_v2_g001_noclean',panels32())
            package('exp_SB_001a_v2_g001_noclean', r32)
    log('CYCLE2 DONE')
    return 0
if __name__=='__main__':
    raise SystemExit(main())
