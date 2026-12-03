#!/usr/bin/env python3
"""Regression checks: mixed patch inputs cannot bypass provenance/holdout gates."""
import hashlib,importlib.util,json,tempfile
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 spec=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr);source=R/'gemma4-swe/data/improvement_program_v1/e4b_mixed_curriculum_v1';base_gate=json.loads((source/'eligibility_gate.json').read_text());record=json.loads((source/'train/fastapi_14349__file_0.json').read_text());real_sha=tr._sha256
 # Avoid rehashing 11 GiB for each negative test; no model is loaded or trained.
 tr._sha256=lambda p:base_gate['baseline_checkpoint_sha256'] if Path(p).name=='model.safetensors' else real_sha(p)
 results=[]
 for case,expected in [('wrong_scope','configuration and gate scope disagree'),('protected_holdout','protected historical/clean holdout'),('gold_metadata','canonical no-gold evidence is missing')]:
  with tempfile.TemporaryDirectory() as temporary:
   root=Path(temporary);data=root/'train';data.mkdir();rec=json.loads(json.dumps(record));gate=dict(base_gate);gate['training_task_ids']=[rec['task_id']]
   if case=='wrong_scope':gate['scope']='small_pilot_only'
   if case=='protected_holdout':gate['training_task_ids']=['fastapi_5624']
   if case=='gold_metadata':
    metadata=json.loads((R/rec['provenance']['canonical_metadata_path']).read_text());metadata['eligibility']['no_gold_exposure']=False;mp=root/'metadata.json';mp.write_text(json.dumps(metadata));rec['provenance']['canonical_metadata_path']=str(mp);rec['provenance']['canonical_metadata_sha256']=sha(mp)
   rp=data/'record.json';rp.write_text(json.dumps(rec));manifest=data/'manifest.json';manifest.write_text(json.dumps({'provenance_complete':True,'rows':[{'path':'train/record.json','sha256':sha(rp)}]}));gate.update(dataset_path=str(data),dataset_manifest_sha256=sha(manifest));gp=root/'gate.json';gp.write_text(json.dumps(gate));args=SimpleNamespace(eligibility_gate=str(gp),data=str(data),model_path=str(R/'models/gemma-4-E4B-it-qat-w4a16-ct'),out=str(root/'output'))
   try:tr._preflight_training_manifest(args,{'mixed_objective':True})
   except SystemExit as error:
    assert expected in str(error),(case,str(error));assert not (root/'output').exists();results.append({'case':case,'rejected_before_model_load':True})
   else:raise AssertionError('unsafe input accepted: '+case)
 print(json.dumps(results,indent=2))
if __name__=='__main__':main()
