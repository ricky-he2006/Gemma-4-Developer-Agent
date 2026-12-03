#!/usr/bin/env python3
"""Focused semantic check: arbitrary-type support must not accept every object."""
import ast,hashlib,json,subprocess,tarfile,tempfile,typing,warnings
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 from pydantic import TypeAdapter,ConfigDict,ValidationError,PydanticSchemaGenerationError
 from pydantic.fields import FieldInfo
 import pydantic
 tid='fastapi_14482';patch=R/'gemma4-swe/data/teacher_acquisition_v1/teacher_acquisition_raw_v1'/tid/'final.diff';snapshot=R/'gemma-4-developer-agent/snapshots'/f'{tid}.tgz';binding=json.loads((R/'results/improvement_program_v1/teacher_patch_exact_revalidation_v1'/f'{tid}.json').read_text());assert sha(patch)==binding['teacher_patch_sha256'] and sha(snapshot)==binding['task_snapshot_sha256']
 with tarfile.open(snapshot) as archive,tempfile.TemporaryDirectory() as temporary:
  member=next(m for m in archive.getmembers() if m.isfile() and m.name.endswith('/fastapi/_compat/v2.py'));p=Path(temporary)/'fastapi/_compat/v2.py';p.parent.mkdir(parents=True);p.write_bytes(archive.extractfile(member).read());subprocess.run(['patch','--batch','--fuzz=0','-p1','-i',str(patch)],cwd=temporary,capture_output=True,check=True);tree=ast.parse(p.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ModelField');method=next(n for n in cls.body if getattr(n,'name',None)=='__post_init__');ns={**vars(typing),'warnings':warnings,'shared':SimpleNamespace(PYDANTIC_VERSION_MINOR_TUPLE=tuple(map(int,pydantic.__version__.split('.')[:2]))),'TypeAdapter':TypeAdapter,'PydanticSchemaGenerationError':PydanticSchemaGenerationError};exec(compile(ast.Module(body=[method],type_ignores=[]),'actual_patched_ModelField','exec'),ns)
  class ExpectedType:pass
  field=SimpleNamespace(field_info=FieldInfo.from_annotation(ExpectedType),arbitrary_types_allowed=True);ns['__post_init__'](field);instance=ExpectedType();valid_instance_preserved=field._type_adapter.validate_python(instance) is instance
  try:field._type_adapter.validate_python('wrong type');wrong_rejected=False
  except ValidationError:wrong_rejected=True
  try:TypeAdapter(ExpectedType,config=ConfigDict(arbitrary_types_allowed=True)).validate_python('wrong type');control_rejected=False
  except ValidationError:control_rejected=True
  report={'task_id':tid,'source_patch_sha256':sha(patch),'snapshot_sha256':sha(snapshot),'snapshot_patch_binding_verified':True,'pydantic_version':pydantic.__version__,'method':'execute exact patched ModelField.__post_init__ with real Pydantic FieldInfo/TypeAdapter, then compare intended type-check behavior','valid_instance_preserved':valid_instance_preserved,'patched_adapter_rejects_wrong_type':wrong_rejected,'proper_arbitrary_type_adapter_rejects_wrong_type':control_rejected,'decision':'REJECT semantically unsafe fallback' if control_rejected and not wrong_rejected else 'needs further review','scope_limit':'focused actual-method check in local Pydantic environment, not a full framework integration proof'};(D/'arbitrary_type_teacher_semantic_review_wave1.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
