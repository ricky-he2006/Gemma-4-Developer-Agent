#!/usr/bin/env python3
"""Overnight nonstop sandbox loop. Repo-only. No spend. No computer-use. Never kill Codex."""
from __future__ import annotations
import glob, json, os, pathlib, re, subprocess, time, shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
PYBIN = str(ROOT / ".venv/bin/python")
JOURNAL = ROOT / "SANDBOX_JOURNAL.md"
OUT = ROOT / "experiments" / "exp_SB_overnight"
CONTAINER = "vllm-e4b-m001-m002"
PORT = "8010"
BAR = 5
TIER2 = [
    "fastapi_14077","fastapi_14297","fastapi_14463","fastapi_14616","rich_3471",
    "rich_3882","rich_4077","fastapi_14360","rich_3934","fastapi_15588",
]

def log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    (OUT / "overnight.log").open("a").write(line + "\n")
    JOURNAL.open("a").write(f"\n- overnight: {msg}\n")

def codex_busy() -> bool:
    """True only if Codex eval runners are active — NOT the idle vLLM server.

    Important: do not match LoRA module names like exp_M001_merge_* inside
    `vllm serve ... --lora-modules`, or we deadlock forever after Codex exits.
    """
    r = subprocess.run(
        ["bash", "-lc",
         'ps aux | grep -E "/tmp/run_m001_m002|run_provenanced_panel.py|local_verify/run_agent.py" | grep -v grep'],
        capture_output=True, text=True,
    )
    lines = [
        ln for ln in r.stdout.splitlines()
        if "overnight_loop" not in ln
        and "run_when_gpu_free" not in ln
        and "sandbox_continuum" not in ln
        and "vllm serve" not in ln
        and "/usr/local/bin/vllm" not in ln
    ]
    return bool(lines)

def wait_gpu() -> None:
    while codex_busy():
        log("Codex GPU busy — sleep 120s")
        time.sleep(120)
    log("GPU free")

def ingest_scores() -> int:
    best = BAR
    for name in ("exp_M001_merge_v2_g001","exp_M002_dual_g001_v2"):
        sc = ROOT / "experiments" / name / "score.txt"
        if sc.is_file():
            text = sc.read_text()
            log(f"INGEST {name}: {text.strip()}")
            m = re.search(r"resolved=(\d+)/(\d+)", text)
            if m:
                best = max(best, int(m.group(1)))
    return best

def validate(sub: str) -> None:
    subprocess.check_call([PYBIN,"-c",f"from adk_submission import validate_directory, SubmissionLimits; validate_directory('submissions/{sub}', SubmissionLimits()); print('OK')"], cwd=ROOT)

def run_shards(name: str, sub: str, shards: list[list[str]]) -> tuple[int,int]:
    out = ROOT / "experiments" / name
    out.mkdir(parents=True, exist_ok=True)
    ps=[]
    for i, ids in enumerate(shards):
        logf = out / f"c{i}.log"
        cmd=[PYBIN,"-c","import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",
             "--candidate",f"{name}_c{i}","--base-model","gemma-4-e4b-it-qat-w4a16-ct",
             "--model-path","models/gemma-4-E4B-it-qat-w4a16-ct","--submission-dir",f"submissions/{sub}",
             "--server-port",PORT,"--container-name",CONTAINER,"--selection-basis",name,"--execute","--task-ids",*ids]
        ps.append(subprocess.Popen(cmd, cwd=ROOT, stdout=open(logf,"w"), stderr=subprocess.STDOUT))
    codes=[p.wait() for p in ps]
    dirs=sorted(glob.glob(str(ROOT/f"results/improvement_program_v1/candidate_{name}_c*")))
    if not dirs:
        log(f"{name}: no result dirs codes={codes}")
        return 0,0
    score=subprocess.run([PYBIN,"experiments/eval_helper.py",name,*dirs], cwd=ROOT, capture_output=True, text=True)
    (out/"score.txt").write_text(score.stdout+score.stderr)
    log(score.stdout.strip() or score.stderr.strip())
    m=re.search(r"resolved=(\d+)/(\d+)", score.stdout+score.stderr)
    return (int(m.group(1)), int(m.group(2))) if m else (0,0)

def package_challenger(sub: str, resolved: int, bar: int) -> None:
    if resolved <= bar:
        return
    validate(sub)
    zip_path = ROOT / "submission_e4b_challenger.zip"
    if zip_path.exists():
        zip_path.unlink()
    subprocess.check_call(["bash","-lc", f"cd submissions/{sub} && zip -r {zip_path} . -x '*.pyc' -x '*__pycache__*'"], cwd=ROOT)
    sha=subprocess.check_output(["sha256sum", str(zip_path)], text=True).strip()
    JOURNAL.open("a").write(f"\n## CHALLENGER {sub} resolved={resolved}>{bar}\n{sha}\n")
    log(f"CHALLENGER {sha}")

def panels32():
    refs=sorted(glob.glob(str(ROOT/"results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json")))
    return [json.load(open(f))["task_ids"] for f in refs]

def container_has(*names: str) -> bool:
    try:
        cmd=subprocess.check_output(["docker","inspect",CONTAINER,"--format","{{json .Config.Cmd}}"], text=True)
    except Exception:
        return False
    return all(n in cmd for n in names)

def main():
    os.chdir(ROOT)
    log("OVERNIGHT START")
    wait_gpu()
    bar = ingest_scores()
    log(f"bar={bar}")

    # Ensure container still usable for dual adapters
    if not container_has("e4b_onpolicy_v2","exp_G001_e4b_sft82"):
        log("FATAL: container missing LoRAs for SB_001 — stop this cycle")
        return 2

    queue = [
        ("exp_SB_001_t2","exp_SB_001_v2_then_g001",[TIER2[:5],TIER2[5:]], 3),
        ("exp_SB_018_t2","exp_SB_018_minimal_dual",[TIER2[:5],TIER2[5:]], 3),
        ("exp_SB_005_t2","exp_SB_005_escalation_verify",[TIER2[:5],TIER2[5:]], 3),
        ("exp_SB_016_t2","exp_SB_016_dual_verify",[TIER2[:5],TIER2[5:]], 3),
        ("exp_SB_008_t2","exp_SB_008_ladder_v2_g001_v2",[TIER2[:5],TIER2[5:]], 3),
        ("exp_SB_004_t2","exp_SB_004_parallel_probe",[TIER2[:5],TIER2[5:]], 3),
        ("exp_SB_019_t2","exp_SB_019_v2_clean_then_g001",[TIER2[:5],TIER2[5:]], 3),
    ]

    # Ensure SB_018 exists
    sb18 = ROOT/"submissions/exp_SB_018_minimal_dual"
    if not sb18.exists():
        log("Building SB_018")
        shutil.copytree(ROOT/"submissions/e4b_ttc_arm4_3_onpolicy_v2", sb18)
        (sb18/"adapters/exp_G001_e4b_sft82").mkdir(parents=True, exist_ok=True)
        for fn in ("adapter_config.json","adapter_model.safetensors"):
            shutil.copy2(ROOT/"adapters/exp_G001_e4b_sft82"/fn, sb18/"adapters/exp_G001_e4b_sft82"/fn)
        esc=(sb18/"prompts/escalation_solver.md").read_text()
        needle="## Procedure (when Stage 1 Status does NOT contain `STATUS: SUBMITTED_PASS`)\n"
        insert=needle+"0. First tool call: `cd /workspace && git checkout -- .` (no git clean / reset --hard / rm).\n"
        if needle in esc and "git checkout -- ." not in esc:
            esc=esc.replace(needle, insert, 1)
            (sb18/"prompts/escalation_solver.md").write_text(esc)
        y=(sb18/"sub_agents/fresh_escalation_solver.yaml").read_text().replace("adapter: e4b_onpolicy_v2","adapter: exp_G001_e4b_sft82")
        (sb18/"sub_agents/fresh_escalation_solver.yaml").write_text(y)
        a=(sb18/"agent.yaml").read_text().replace("name: gemma4_e4b_ttc_arm4_3_onpolicy_v2","name: gemma4_e4b_sb018_minimal_dual")
        (sb18/"agent.yaml").write_text(a)
        validate("exp_SB_018_minimal_dual")

    best_name=None; best_res=-1
    for name, sub, shards, gate in queue:
        if not (ROOT/"submissions"/sub).exists():
            log(f"skip missing {sub}"); continue
        if codex_busy():
            wait_gpu()
        log(f"EVAL {name} sub={sub}")
        try:
            validate(sub)
            res,n = run_shards(name, sub, shards)
        except Exception as e:
            log(f"FAIL {name}: {e}")
            continue
        if res > best_res:
            best_res, best_name = res, sub
        if res >= gate:
            log(f"PROMOTE {sub} Tier2={res}/{n} -> val32")
            if codex_busy():
                wait_gpu()
            r32,n32 = run_shards(name.replace("_t2","_val32"), sub, panels32())
            package_challenger(sub, r32, bar)
            if r32 > bar:
                bar = r32
                log(f"NEW BAR {bar}")
        else:
            log(f"STOP {sub} at Tier2 {res}/{n} < {gate}")

    # If none promoted but best>=3, still try val32 on best dual
    if best_name and best_res >= 3 and bar == 5:
        log(f"Fallback val32 on best Tier2={best_res} {best_name}")
        r32,n32 = run_shards("exp_SB_best_val32", best_name, panels32())
        package_challenger(best_name, r32, bar)

    # PHASE2_CAT: if still at baseline bar, reload vLLM with CAT adapter and Tier2
    if bar <= 5 and (ROOT/"submissions/exp_SB_003_cat_r32").exists():
        log("PHASE2_CAT attempting vLLM reload for CAT r32")
        try:
            # Only stop the shared eval container after Codex is gone
            if codex_busy():
                wait_gpu()
            subprocess.run(["docker","rm","-f",CONTAINER], check=False)
            cmd=[
                "docker","run","-d","--name",CONTAINER,"--gpus","all",
                "-p",f"{PORT}:8000",
                "-v",f"{ROOT}/models/gemma-4-E4B-it-qat-w4a16-ct:/model:ro",
                "-v",f"{ROOT}/adapters/exp_SB_003_cat_r32:/adapters/cat:ro",
                "-v",f"{ROOT}/adapters/e4b_onpolicy_v2:/adapters/v2:ro",
                "-v",f"{ROOT}/adapters/exp_G001_e4b_sft82:/adapters/g001:ro",
                # reuse same image as prior container if present
            ]
            # discover image
            # Use exact prior image id when available
            img="sha256:d13ae7abc9fc71a57393660827f9aadf9f4025b258e4f5729c4a46e3a50c5666"
            try:
                prev=subprocess.check_output(["docker","inspect",CONTAINER,"--format","{{.Image}}"], text=True).strip()
                if prev: img=prev
            except Exception:
                pass
            run_cmd=["docker","run","-d","--name",CONTAINER,"--gpus","all",
                     "-p",f"{PORT}:8000",
                     "-v",f"{ROOT}/models/gemma-4-E4B-it-qat-w4a16-ct:/model:ro",
                     "-v",f"{ROOT}/adapters/exp_SB_003_cat_r32:/adapters/cat:ro",
                     "-v",f"{ROOT}/adapters/e4b_onpolicy_v2:/adapters/v2:ro",
                     "-v",f"{ROOT}/adapters/exp_G001_e4b_sft82:/adapters/g001:ro",
                     "--entrypoint","vllm",
                     img,"serve","/model",
                     "--served-model-name","gemma-4-e4b-it-qat-w4a16-ct","--host","0.0.0.0","--port","8000",
                     "--gpu-memory-utilization","0.45","--max-model-len","32768","--dtype","bfloat16","--tensor-parallel-size","1",
                     "--enable-auto-tool-choice","--tool-call-parser","gemma4","--reasoning-parser","gemma4","--enable-lora",
                     "--lora-modules","exp_SB_003_cat_r32=/adapters/cat","e4b_onpolicy_v2=/adapters/v2","exp_G001_e4b_sft82=/adapters/g001",
                     "--max-lora-rank","128"]
            # Actually prior setup used root vllm serve inside a custom container; if docker run fails, skip.
            r=subprocess.run(run_cmd, capture_output=True, text=True)
            if r.returncode!=0:
                log(f"PHASE2_CAT docker run failed: {r.stderr[-500:]}; skipping CAT")
            else:
                log("PHASE2_CAT waiting for startup")
                # wait for startup via logs
                p=subprocess.Popen(["docker","logs","-f",CONTAINER], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                t0=time.time()
                ok=False
                for line in p.stdout:
                    if "Application startup complete" in line:
                        ok=True; break
                    if "Engine core initialization failed" in line or time.time()-t0>600:
                        break
                p.terminate()
                if ok:
                    res,n=run_shards("exp_SB_003_t2","exp_SB_003_cat_r32",[TIER2[:5],TIER2[5:]])
                    if res>=3:
                        r32,_=run_shards("exp_SB_003_val32","exp_SB_003_cat_r32",panels32())
                        package_challenger("exp_SB_003_cat_r32", r32, bar)
                        bar=max(bar,r32)
                else:
                    log("PHASE2_CAT startup failed")
        except Exception as e:
            log(f"PHASE2_CAT error: {e}")

    log(f"OVERNIGHT CYCLE DONE best_tier2={best_res} bar={bar} best={best_name}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
