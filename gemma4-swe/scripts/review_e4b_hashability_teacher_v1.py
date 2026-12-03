#!/usr/bin/env python3
"""Offline semantic check of captured teacher patch, with exact-run base binding.

Uses no gold and never rewrites the original patch or trajectory.
"""
import ast, dataclasses, hashlib, json, subprocess, tarfile, tempfile, typing
from pathlib import Path
R = Path(__file__).resolve().parents[2]
D = R / 'gemma4-swe/data/improvement_program_v1'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
source = next(r for r in json.loads((D/'e4b_patch_learning_sources_v1.json').read_text())['rows'] if r['task_id']=='fastapi_14372')
pre = json.loads((R/source['source_bundle']/'manifest.pre_run.json').read_text())
snapshot = R/pre['task_snapshots']['fastapi_14372']['path']
patch = R/source['source_patch']
assert sha(snapshot)==source['snapshot_sha256']
assert sha(patch)==source['patch_sha256']
with tarfile.open(snapshot) as archive, tempfile.TemporaryDirectory() as temporary:
    params = next(m for m in archive.getmembers() if m.name.endswith('/fastapi/params.py'))
    factory = next(m for m in archive.getmembers() if m.name.endswith('/fastapi/param_functions.py'))
    factory_ast = ast.parse(archive.extractfile(factory).read().decode())
    security = next(n for n in factory_ast.body if getattr(n,'name',None)=='Security')
    returned = security.body[-1].value
    scopes = next(k.value for k in returned.keywords if k.arg=='scopes')
    assert isinstance(scopes, ast.Name) and scopes.id=='scopes', 'factory converts scopes; reconsider check'
    target = Path(temporary)/'fastapi/params.py'
    target.parent.mkdir()
    target.write_bytes(archive.extractfile(params).read())
    subprocess.run(['patch','--batch','-p1','-i',str(patch)],cwd=temporary,check=True,capture_output=True)
    tree = ast.parse(target.read_text())
    nodes = [n for n in tree.body if getattr(n,'name',None) in ('Depends','Security')]
    namespace = {'dataclass':dataclasses.dataclass,**vars(typing)}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'exact_patched_params','exec'),namespace)
    checks=[]
    for label,instance in [('Depends()',namespace['Depends']()),('Security()',namespace['Security']()),('Security(scopes=[read])',namespace['Security'](scopes=['read'])),('Security(scopes=tuple)',namespace['Security'](scopes=('read',)))]:
        try:
            hash(instance)
            checks.append({'case':label,'hashable':True})
        except TypeError as error:
            checks.append({'case':label,'hashable':False,'error':str(error)})
report = {'task_id':'fastapi_14372','snapshot_path':str(snapshot.relative_to(R)),'snapshot_sha256':sha(snapshot),'source_patch_sha256':sha(patch),'source_attempt_id':source['attempt_id'],'snapshot_binding_verified':True,'factory_passes_scopes_unchanged':True,'method':'exact captured patch applied to hash-verified exact-run task snapshot; isolated original dataclasses; public factory AST checked; no gold','checks':checks,'training_decision':'exclude incomplete demonstration; do not manufacture replacement trajectory'}
(D/'e4b_teacher_patch_semantic_review_v1.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
