from pathlib import Path
import json,hashlib,datetime
from adk_submission import validate_directory
O=Path('experiments/exp_G002_rft_v2_gate');c=json.loads((O/'comparison.json').read_text());a=json.loads((O/'activation_report.json').read_text());cpu=json.loads((O/'cpu_audit.json').read_text());protected=json.loads(Path('experiments/exp_G002_rft_v2/protected_fingerprints.json').read_text());assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protected.items());validate_directory(Path('submissions/exp_G002_rft_v2'))
report={'original_val32_score':(O/'original_val32_score.txt').read_text(),'schema_ADK_validation':'OK','activation':a,'external_comparison':c,'external_corpus':'SWE-smith, not Verified/Lite','exact_Kaggle_stack_certified':False,'protected_files_unchanged':True,'protected_file_count':len(protected),'challenger_packaged':False,'runtime_under_300s_mean':{k:v['mean_seconds']<300 for k,v in c.items()},'tool_budget_observed':{k:max(r['tools'] for r in v['rows']) for k,v in c.items()},'gate_status':'NO_CHALLENGER: original val32 regression; exact Kaggle stack unverified'};(O/'final_report.json').write_text(json.dumps(report,indent=2))
entry='\n### Completed external smoke gate '+datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n\n| Policy | Resolved | Right File | Non-Empty | Mean seconds/task |\n|---|---:|---:|---:|---:|\n'
for k,v in c.items():entry+=f'| {k} | {v["resolved"]}/16 | {v["right_file"]}/16 | {v["non_empty"]}/16 | {v["mean_seconds"]:.2f} |\n'
entry+='\nSWE-smith16 (Pygments14, Click1, charset-normalizer1), not Verified/Lite; all repos disjoint from all actual RFT training repos. Shared original RFT prompt, six requested tools, T0/max_output1024/24calls/24turns/3min. Gold controls16pass and buggy controls16fail. Mean seconds include local concurrent harness work and are not a four-L4 serial prediction.\n'
for k,v in c.items():entry+=f'- {k} solved: {v["solved_task_ids"]}\n'
entry+='- Raw-logit delta activation passes locally (RFT0.75,onpolicy0.6875; base repeatnoise0), ADK validationOK, exact vLLM0.19.1/TP4 Kaggle certification unavailable. All43 protected fingerprints unchanged. No challenger ZIP created, no Kaggle submission.\n'
with Path('SANDBOX_JOURNAL.md').open('a') as f:f.write(entry)
print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='rows'} for k,v in c.items()},indent=2))
