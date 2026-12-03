"""Record immutable current OCI references for published external task recipes."""
import hashlib,json,urllib.parse,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'gemma4-swe/data/improvement_program_v1';SOURCE=DATA/'external_swesmith_task_linkage_v1/task_index.json';OUT=DATA/'external_swesmith_image_identity_v1';OUT.mkdir(exist_ok=False)
tasks=json.loads(SOURCE.read_text());images=sorted({r['definition']['image_name'] for r in tasks.values()});rows=[]
for image in images:
 row={'source_image_reference':image}
 try:
  repo,tag=image.rsplit(':',1) if ':' in image.rsplit('/',1)[-1] else (image,'latest')
  query=urllib.parse.urlencode({'service':'registry.docker.io','scope':'repository:'+repo+':pull'})
  with urllib.request.urlopen('https://auth.docker.io/token?'+query,timeout=20) as response:token=json.load(response)['token']
  request=urllib.request.Request('https://registry-1.docker.io/v2/'+repo+'/manifests/'+tag,method='HEAD',headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json'})
  with urllib.request.urlopen(request,timeout=20) as response:row['current_oci_digest']=response.headers.get('Docker-Content-Digest')
  row['immutable_reference']=repo+'@'+row['current_oci_digest'] if row.get('current_oci_digest') else None
 except Exception as error:row['error']=str(error)
 rows.append(row);(OUT/'images.json').write_text(json.dumps(rows,indent=2));(OUT/'status.json').write_text(json.dumps({'stage':'resolving','completed':len(rows),'total':len(images)}))
(OUT/'status.json').write_text(json.dumps({'stage':'complete','resolved':sum(bool(r.get('immutable_reference')) for r in rows),'total':len(images),'historical_image_identity_established':False,'note':'Current image digests support reproducible recipe replay. They alone do not prove which digest generated historical trajectories.'},indent=2))
