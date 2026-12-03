"""Evaluate recorded conditional edits on exact fresh source snapshots."""
import ast,difflib,json,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'local_verify'))
from replay_training_patch_pair_v1 import replay,prepare_wheels,sha
OUT=ROOT/'results/improvement_program_v1/conditional_edit_replay_rich_v2';OUT.mkdir(exist_ok=False);wheels=prepare_wheels(OUT/'wheels')
rows=json.loads((ROOT/'results/improvement_program_v1/targeted_conditional_edit_probe_v1/results.json').read_text());stage=json.loads((ROOT/'gemma4-swe/data/improvement_program_v1/public_reference_patch_bank_v3/staging_manifest.json').read_text());results=[]
for index,row in enumerate(rows[4:],start=4):
 task=row['task_id'];calls=row.get('response',{}).get('choices',[{}])[0].get('message',{}).get('tool_calls') or []
 if len(calls)!=1 or calls[0]['function']['name']!='edit_file':continue
 args=calls[0]['function']['arguments'];args=json.loads(args) if isinstance(args,str) else args;path=args['filepath'].removeprefix('/workspace/').removeprefix('./');assert not Path(path).is_absolute() and '..' not in Path(path).parts
 entry=next(r for r in stage['records'] if r['task_id']==task);snapshot=ROOT/entry['snapshot_path'];assert sha(snapshot)==entry['snapshot_sha256']
 with tarfile.open(snapshot) as archive:
  members=[m for m in archive.getmembers() if m.isfile() and (m.name==path or m.name.endswith('/'+path))]
  assert len(members)==1;before=archive.extractfile(members[0]).read().decode()
 result={'task_id':task,'model':row['model'],'source_response_index':index,'snapshot_sha256':sha(snapshot),'old_string_occurrences':before.count(args['old_string'])}
 if result['old_string_occurrences']!=1:
  result['status']='cannot_apply_uniquely';results.append(result);continue
 after=before.replace(args['old_string'],args['new_string'],1);patch=OUT/(str(index)+'_'+task+'.patch');patch.write_text(''.join(difflib.unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),fromfile='a/'+path,tofile='b/'+path)))
 evaluator=replay(task,patch,snapshot,OUT/(str(index)+'_'+task+'_replay'),wheels,{'diagnostic':'conditional first-edit replay; partial multi-file fixes may fail','model':row['model'],'source_response_index':index})
 result.update(private_pass=evaluator['resolved'],patch_sha256=sha(patch),status='evaluated');results.append(result);(OUT/'results.json').write_text(json.dumps(results,indent=2));print(result,flush=True)
(OUT/'results.json').write_text(json.dumps(results,indent=2));(OUT/'status.json').write_text(json.dumps({'stage':'complete','cases':len(results)}))
