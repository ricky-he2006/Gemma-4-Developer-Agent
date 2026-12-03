#!/usr/bin/env python3
"""Nonstop continuum: after SB_001 runner finishes, auto-chain SB_005 then next best bet."""
from __future__ import annotations
import glob, json, os, pathlib, re, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")
JOURNAL = ROOT / "SANDBOX_JOURNAL.md"
CONTAINER = "vllm-e4b-m001-m002"
PORT = "8010"
OUT = ROOT / "experiments" / "exp_SB_continuum"

TIER2 = [
    "fastapi_14077","fastapi_14297","fastapi_14463","fastapi_14616","rich_3471",
    "rich_3882","rich_4077","fastapi_14360","rich_3934","fastapi_15588",
]

def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line=f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    (OUT/"continuum.log").open("a").write(line+"\n")
    JOURNAL.open("a").write(f"\n- continuum: {msg}\n")

def wait_file_done(marker: pathlib.Path, needle: str, timeout_h=12):
    t0=time.time()
    while time.time()-t0 < timeout_h*3600:
        if marker.is_file() and needle in marker.read_text(errors="replace"):
            return True
        time.sleep(30)
    return False

def codex_or_sb001_busy():
    r=subprocess.run(["bash","-lc",'ps aux | grep -E "run_when_gpu_free|run_provenanced|exp_M001|exp_M002|run_m001" | grep -v grep'],capture_output=True,text=True)
    return bool(r.stdout.strip())

def run_eval(name, sub, task_shards):
    out=ROOT/"experiments"/name
    out.mkdir(parents=True, exist_ok=True)
    ps=[]
    for i,ids in enumerate(task_shards):
        logf=out/f"run_c{i}.log"
        cmd=[PY,"-c","import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",
             "--candidate",f"{name}_c{i}","--base-model","gemma-4-e4b-it-qat-w4a16-ct",
             "--model-path","models/gemma-4-E4B-it-qat-w4a16-ct","--submission-dir",f"submissions/{sub}",
             "--server-port",PORT,"--container-name",CONTAINER,"--selection-basis",name,"--execute","--task-ids",*ids]
        ps.append(subprocess.Popen(cmd,cwd=ROOT,stdout=open(logf,"w"),stderr=subprocess.STDOUT))
    codes=[p.wait() for p in ps]
    dirs=sorted(glob.glob(str(ROOT/f"results/improvement_program_v1/candidate_{name}_c*")))
    score=subprocess.run([PY,"experiments/eval_helper.py",name,*dirs],cwd=ROOT,capture_output=True,text=True)
    (out/"score.txt").write_text(score.stdout+score.stderr)
    log(f"{name} codes={codes} {score.stdout.strip()}")
    m=re.search(r"resolved=(\d+)/(\d+)", score.stdout+score.stderr)
    return int(m.group(1)) if m else 0, int(m.group(2)) if m else 0

def main():
    os.chdir(ROOT)
    log("Continuum waiting for SB_001 runner to finish")
    marker=ROOT/"experiments/exp_SB_001_v2_then_g001/runner.log"
    # Wait until SB001 runner process gone AND log has DONE or STOP
    while True:
        busy=subprocess.run(["bash","-lc",'ps aux | grep run_when_gpu_free | grep -v grep'],capture_output=True,text=True)
        txt=marker.read_text(errors="replace") if marker.is_file() else ""
        if (not busy.stdout.strip()) and (("SB_001 DONE" in txt) or ("skip Tier3" in txt) or ("STOP" in txt)):
            break
        if not busy.stdout.strip() and "GPU free" in txt and "LAUNCH" not in txt and time.time()>0:
            # runner may have crashed early
            if "FATAL" in txt:
                log("SB001 runner fatal; continuing continuum with SB_005")
                break
        time.sleep(60)

    log("SB_001 phase complete — starting SB_005 Tier2")
    # Ensure no other GPU job
    while codex_or_sb001_busy():
        # only wait if provenanced still running from sb001
        r=subprocess.run(["bash","-lc",'ps aux | grep -E "run_provenanced|run_agent.py" | grep -v grep'],capture_output=True,text=True)
        if not r.stdout.strip():
            break
        time.sleep(30)

    shards=[TIER2[:5], TIER2[5:]]
    res,n=run_eval("exp_SB_005_t2","exp_SB_005_escalation_verify",shards)
    if res >= 3:
        # promote SB_005 to val32
        refs=sorted(glob.glob(str(ROOT/"results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json")))
        panels=[json.load(open(f))["task_ids"] for f in refs]
        run_eval("exp_SB_005_val32","exp_SB_005_escalation_verify",panels)
    else:
        log("SB_005 Tier2 weak — pivoting to SB_008 ladder Tier2")
        run_eval("exp_SB_008_t2","exp_SB_008_ladder_v2_g001_v2",shards)
    log("Continuum cycle complete — inspect scores then invent next")
    return 0

if __name__=="__main__":
    sys.exit(main())
