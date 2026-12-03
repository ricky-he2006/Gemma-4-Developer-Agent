"""Join converted demonstrations to pinned published source task definitions."""
import hashlib,json,urllib.request
from pathlib import Path
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'gemma4-swe/data/improvement_program_v1';SOURCE=DATA/'external_swesmith_task_source_v1.json';OUT=DATA/'external_swesmith_task_linkage_v1';OUT.mkdir(exist_ok=False)
meta=json.loads(SOURCE.read_text());converted=DATA/'external_swesmith_converted_v2';manifest=json.loads((converted/'manifest.json').read_text());wanted={r['task_id'] for r in manifest['records']};index={}
for entry in meta['files']:
 if not entry['rfilename'].endswith('.parquet'):continue
 target=OUT/Path(entry['rfilename']).name;url='https://huggingface.co/datasets/'+meta['repository']+'/resolve/'+meta['revision']+'/'+entry['rfilename']
 with urllib.request.urlopen(url,timeout=120) as response,target.open('wb') as output:
  while True:
   chunk=response.read(8*1024*1024)
   if not chunk:break
   output.write(chunk)
 expected=entry.get('lfs',{}).get('sha256');digest=hashlib.sha256(target.read_bytes()).hexdigest()
 if expected:assert expected==digest
 for batch in pq.ParquetFile(target).iter_batches(batch_size=32):
  for task in batch.to_pylist():
   if task['instance_id'] in wanted:
    index[task['instance_id']]={'definition':task,'definition_sha256':hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest(),'source_shard':target.name,'source_shard_sha256':digest,'source_revision':meta['revision']}
 (OUT/'status.json').write_text(json.dumps({'stage':'linking','matched':len(index),'wanted':len(wanted)}))
(OUT/'task_index.json').write_text(json.dumps(index))
(OUT/'status.json').write_text(json.dumps({'stage':'complete','matched':len(index),'wanted':len(wanted),'image_snapshot_digests_pending':True},indent=2))
print('Matched',len(index),'of',len(wanted),'source task identities',flush=True)
