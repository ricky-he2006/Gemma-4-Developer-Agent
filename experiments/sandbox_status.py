#!/usr/bin/env python3
import re, pathlib, subprocess, glob
def shard(base):
    out=[]
    for i in range(3):
        p=pathlib.Path(f'{base}/c{i}.log')
        t=p.read_text() if p.exists() else ''
        out.append(dict(done=len(re.findall(r'resolved=(True|False)', t)),
                        wins=re.findall(r'\] (\S+) resolved=True', t),
                        fin='DONE resolved' in t))
    return out
print('M001', shard('experiments/exp_M001_merge_v2_g001'))
print('M002', shard('experiments/exp_M002_dual_g001_v2'))
for sc in ['experiments/exp_M001_merge_v2_g001/score.txt','experiments/exp_M002_dual_g001_v2/score.txt']:
    p=pathlib.Path(sc)
    if p.exists(): print(p.read_text().strip())
print('codex', subprocess.check_output(['bash','-lc','ps aux | grep -E "run_provenanced|run_m001|run_agent" | grep -v grep | wc -l'],text=True).strip())
print('sb001', pathlib.Path('experiments/exp_SB_001_v2_then_g001/runner.log').read_text()[-180:])
