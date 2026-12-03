"""Unconditional pinned download of the complete tool-format trajectory split."""
import collections,hashlib,json,os,shutil,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'gemma4-swe/data/improvement_program_v1/external_swesmith_all_v1';OUT.mkdir(exist_ok=True)
REPO='SWE-bench/SWE-smith-trajectories'
def get(url):
 with urllib.request.urlopen(url,timeout=60) as response:return json.load(response)
def status(stage,**more):(OUT/'status.json').write_text(json.dumps(dict(stage=stage,**more),indent=2))
metadata=get('https://huggingface.co/api/datasets/'+REPO+'?blobs=true');revision=metadata['sha'];files=[x for x in metadata['siblings'] if x['rfilename'].startswith('data/tool-') and x['rfilename'].endswith('.parquet')];assert files
size=sum(x.get('size',x.get('lfs',{}).get('size',0)) for x in files);assert shutil.disk_usage(ROOT).free>size+10*1024**3,'Insufficient disk space'
(OUT/'manifest.pre_download.json').write_text(json.dumps({'repository':REPO,'revision':revision,'license':metadata.get('cardData',{}).get('license'),'files':files,'all_tool_format_workflows':True,'other_serializations_not_duplicated':True,'training_started':False},indent=2))
local=[]
for entry in files:
 name=Path(entry['rfilename']).name
 if (OUT/name).exists():
  digest=hashlib.sha256()
  with (OUT/name).open('rb') as stream:
   for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
  expected=entry.get('lfs',{}).get('sha256')
  if expected:assert digest.hexdigest()==expected
  local.append({'file':name,'sha256':digest.hexdigest()});continue
 status('downloading',file=name,completed=len(local),total=len(files));target=OUT/name;temporary=target.with_suffix('.partial');url='https://huggingface.co/datasets/'+REPO+'/resolve/'+revision+'/'+entry['rfilename']
 with urllib.request.urlopen(url,timeout=120) as response,temporary.open('wb') as output:
  while True:
   chunk=response.read(8*1024*1024)
   if not chunk:break
   output.write(chunk)
 digest=hashlib.sha256()
 with temporary.open('rb') as stream:
  for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
 expected=entry.get('lfs',{}).get('sha256')
 if expected:assert digest.hexdigest()==expected
 temporary.rename(target);local.append({'file':name,'sha256':digest.hexdigest()});(OUT/'downloaded_files.json').write_text(json.dumps(local,indent=2))
status('auditing_all_rows')
import pyarrow.parquet as pq
counts=collections.Counter();tools=collections.Counter();accepted=[];seen=set()
competition=[json.loads(line) for line in (ROOT/'gemma-4-developer-agent/tasks.jsonl').read_text().splitlines() if line.strip()];ids={t['instance_id'] for t in competition};patches={hashlib.sha256(t.get('patch','').encode()).hexdigest() for t in competition};native={'run_command','read_file','edit_file','write_file','submit_patch','get_status','search_similar_code','get_code_neighbors','get_code_subgraph'}
for item in local:
 for batch in pq.ParquetFile(OUT/item['file']).iter_batches(batch_size=32):
  for row in batch.to_pylist():
   counts['rows']+=1
   if not row.get('resolved'):counts['source_unresolved']+=1;continue
   if row.get('instance_id') in ids or hashlib.sha256((row.get('patch') or '').encode()).hexdigest() in patches:counts['competition_overlap']+=1;continue
   if not row.get('patch'):counts['missing_patch']+=1;continue
   key=hashlib.sha256(json.dumps(row,sort_keys=True,default=str).encode()).hexdigest()
   if key in seen:counts['duplicate']+=1;continue
   seen.add(key)
   try:messages=json.loads(row['messages']) if isinstance(row['messages'],str) else row['messages']
   except Exception:counts['malformed_messages']+=1;continue
   names=[c.get('function',{}).get('name') for m in messages for c in (m.get('tool_calls') or [])];tools.update(names)
   if not names or set(names)-native:counts['requires_tool_conversion']+=1;continue
   counts['native_schema_candidates']+=1
   accepted.append({'instance_id':row.get('instance_id'),'source_row_sha256':key,'source_file':item['file'],'source_patch_sha256':hashlib.sha256(row['patch'].encode()).hexdigest(),'task_snapshot_provenance':'UNKNOWN','training_eligible':False})
(OUT/'compatibility_report.json').write_text(json.dumps({'counts':dict(counts),'tool_names':dict(tools),'candidates':accepted,'source_revision':revision,'training_started':False,'remaining_checks':['source task snapshot linkage','safe tool conversion and observation fidelity','native schema validation','license and overlap review','student context budget']},indent=2));status('download_and_audit_complete',counts=dict(counts),external_training_started=False)
