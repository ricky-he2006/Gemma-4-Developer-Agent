#!/usr/bin/env python3
"""Evaluator-only: reconstruct generated edits without Git; test exact task base."""
import argparse,collections,difflib,hashlib,json,os,subprocess,tarfile,time,uuid
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';PKG=R/'gemma-4-developer-agent';HERE=R/'local_verify'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);args=ap.parse_args();source=args.source.resolve();original=json.loads((source/'manifest.pre_run.json').read_text());dataset=D/'e4b_localized_teacher_patch_v1';assert sha(dataset/'manifest.json')==original['dataset_manifest_sha256'];manifest=json.loads((dataset/'manifest.json').read_text());assert len(json.loads((source/'results.json').read_text()))==len(manifest['rows']),'wait for generation to finish'
 O=source/'private_patch_replay_v1';O.mkdir(exist_ok=False);(O/'wheels').mkdir();wheels={}
 for folder in [PKG/'wheels',HERE/'offline_wheels']:
  for p in folder.glob('*.whl'):
   h=sha(p)
   if p.name in wheels:assert wheels[p.name]==h,'wheel collision';continue
   wheels[p.name]=h;os.link(p,O/'wheels'/p.name)
 tasks={t['instance_id']:t for line in (PKG/'tasks.jsonl').read_text().splitlines() if line.strip() for t in [json.loads(line)]};dev=set(json.loads((HERE/'split.json').read_text())['dev']);protected=set(json.loads((R/'gemma4-swe/data/splits/clean_heldout.json').read_text())['tasks']);base=json.loads((D/'e4b_full_development_baseline_v1_result.json').read_text());snapshots=json.loads((R/base['run']/'manifest.pre_run.json').read_text())['task_snapshots'];image=subprocess.check_output(['docker','image','inspect','gemma4-sandbox:local','--format','{{.Id}}'],text=True).strip();groups=collections.defaultdict(list)
 for row in manifest['rows']:groups[row['task_id']].append(row)
 global_pre={'pre_evaluation':True,'source_manifest_sha256':sha(source/'manifest.pre_run.json'),'source_checkpoint_sha256':original['checkpoint_sha256'],'script_sha256':sha(Path(__file__)),'evaluator_sha256':sha(HERE/'codex_teacher_evaluator.py'),'original_evaluator_sha256':sha(HERE/'in_container.py'),'setup_sha256':sha(PKG/'sandbox/setup.py'),'evaluator_image':image,'wheels':wheels,'gold_or_test_patch_given_to_solver':False,'task_ids':list(groups),'patch_source':'source model response edit operations on hash-verified task base, stdlib unified diff, no Git'};(O/'manifest.pre_run.json').write_text(json.dumps(global_pre,indent=2));results=[]
 for tid,items in groups.items():
  assert tid in dev and tid not in protected
  out=O/tid;out.mkdir();(out/'evaluator').mkdir();snapshot=R/snapshots[tid]['path'];sh=sha(snapshot);chunks=[];errors=[];responses=[]
  with tarfile.open(snapshot) as archive:
   for item in items:
    rec=json.loads((dataset/item['path']).read_text());assert sh==rec['provenance']['snapshot_sha256'];filepath=rec['messages'][-1]['tool_calls'][0]['function']['arguments']['filepath'];p=source/(item['example_id'].replace(':','_')+'.response.json');response=json.loads(p.read_text());responses.append({'path':p.name,'sha256':sha(p)});calls=response['choices'][0]['message'].get('tool_calls') or []
    if len(calls)!=1 or calls[0]['function']['name']!='edit_file':errors.append('missing unique edit');continue
    args=calls[0]['function']['arguments'];args=json.loads(args) if isinstance(args,str) else args
    if args.get('filepath')!=filepath or not isinstance(args.get('old_string'),str) or not args['old_string'] or not isinstance(args.get('new_string'),str):errors.append('invalid edit schema/path');continue
    member=next(m for m in archive.getmembers() if m.isfile() and m.name.endswith('/'+filepath));before=archive.extractfile(member).read().decode();assert hashlib.sha256(before.encode()).hexdigest()==rec['provenance']['original_file_sha256']
    if before.count(args['old_string'])!=1:errors.append('old_string does not match exactly once');continue
    after=before.replace(args['old_string'],args['new_string'],1);chunks.append(''.join(difflib.unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),fromfile='a/'+filepath,tofile='b/'+filepath)))
  if errors:
   row={'task_id':tid,'resolved':False,'generation_errors':errors,'private_evaluation_run':False};results.append(row);(out/'result.json').write_text(json.dumps(row,indent=2));continue
  patch=out/'patch.diff';patch.write_text(''.join(chunks));task_jsonl=out/'task.jsonl';task_jsonl.write_text(json.dumps(tasks[tid])+'\n');pre={'task_id':tid,'snapshot_sha256':sh,'patch_sha256':sha(patch),'source_responses':responses,'attempt_id':source.name+':'+tid+':localized:1','task_data_sha256':sha(task_jsonl),'pre_evaluation':True};(out/'manifest.pre_run.json').write_text(json.dumps(pre,indent=2));command=['docker','run','--rm','--name','g4localized_'+uuid.uuid4().hex[:10],'-e','VERIFY_MODE=agent','-v',f'{O/"wheels"}:/wheels:ro','-v',f'{task_jsonl}:/data/tasks.jsonl:ro','-v',f'{PKG/"sandbox/setup.py"}:/sandbox/setup.py:ro','-v',f'{snapshot}:/data/snapshot.tgz:ro','-v',f'{patch}:/data/patch.diff:ro','-v',f'{HERE/"in_container.py"}:/opt/verify/original_evaluator.py:ro','-v',f'{HERE/"codex_teacher_evaluator.py"}:/opt/verify/codex_teacher_evaluator.py:ro','-v',f'{out/"evaluator"}:/out',image,'python3','/opt/verify/codex_teacher_evaluator.py',tid];start=time.monotonic();proc=subprocess.run(command,capture_output=True,text=True,timeout=600);(out/'stdout.log').write_text(proc.stdout);(out/'stderr.log').write_text(proc.stderr);report=out/'evaluator/report.json';ev=json.loads(report.read_text()) if report.exists() else {};row={'task_id':tid,'resolved':ev.get('resolved') is True,'private_evaluation_run':True,'split':items[0]['split'],'snapshot_sha256':sh,'patch_sha256':sha(patch),'runtime_s':time.monotonic()-start,'docker_exit_code':proc.returncode,'evaluator':ev};(out/'result.json').write_text(json.dumps(row,indent=2));results.append(row);(O/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps({k:v for k,v in row.items() if k!='evaluator'}),flush=True)
 (O/'report.json').write_text(json.dumps({'localized_source_supplied':True,'autonomous_swe_score':False,'solved':sum(r['resolved'] for r in results),'tasks':len(results),'results':results},indent=2));print('DONE',O,flush=True)
if __name__=='__main__':main()
