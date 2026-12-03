#!/usr/bin/env python3
"""Keep rename evidence intact; explicitly re-evaluate a production-only variant."""
import hashlib,json,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';O=R/'results/improvement_program_v1/special_teacher_patch_cases_wave1';sys.path.insert(0,str(R/'local_verify'))
from replay_training_patch_pair_v1 import replay,prepare_wheels,sha
def main():
 assert not O.exists();O.mkdir();wheels=prepare_wheels(O/'wheels');base=json.loads((D/'e4b_full_development_baseline_v1_result.json').read_text());pre=json.loads((R/base['run']/'manifest.pre_run.json').read_text());rows=[]
 for tid in ['fastapi_12942','rich_3454']:
  raw=R/'gemma4-swe/data/teacher_acquisition_v1/teacher_acquisition_raw_v1'/tid;metadata=json.loads((raw/'meta.json').read_text());assert metadata['eligibility']['no_gold_exposure'] is True and metadata['eligibility']['oracle_exposed'] is False;patch=raw/'final.diff';snapshot=R/pre['task_snapshots'][tid]['path'];assert sha(snapshot)==pre['task_snapshots'][tid]['sha256'];source={'canonical_metadata_sha256':sha(raw/'meta.json'),'teacher_patch_sha256':sha(patch),'no_gold':True,'old_compressed_export_not_rehabilitated':True}
  if tid=='fastapi_12942':
   sections=['diff --git '+part for part in patch.read_text().split('diff --git ')[1:]];production=[s for s in sections if s.startswith('diff --git a/fastapi/')];assert len(production)==1;variant=O/'fastapi_12942_production_only.diff';variant.write_text(''.join(production));result=replay(tid,variant,snapshot,O/tid,wheels,{**source,'curation':'production-only patch derived from genuine teacher; auxiliary reproduction script omitted explicitly, not represented as original full patch'});row={'task_id':tid,'original_patch_sha256':sha(patch),'curated_patch_sha256':sha(variant),'curated_patch_path':str(variant.relative_to(R)),'snapshot_path':str(snapshot.relative_to(R)),'snapshot_sha256':sha(snapshot),'fresh_resolved':result['resolved'],'exact_original_trajectory_claimed':False,'status':'verified_curated_patch_pair_candidate' if result['resolved'] else 'rejected_curated_variant','current_training_data_modified':False}
  else:
   text=patch.read_text();assert 'rename from examples/attrs.py' in text and 'rename to examples/attrs.py.bak' in text;result=replay(tid,patch,snapshot,O/tid,wheels,{**source,'rename_preserved':True});row={'task_id':tid,'original_patch_sha256':sha(patch),'fresh_full_patch_resolved':result['resolved'],'rename_preserved':True,'status':'raw_evidence_only_file_operation_supervision_not_ready','training_eligible':False,'reason':'Old compressed trace omitted exact rename. Fresh full-patch replay is evidence only; do not discard operation or invent agent calls.','current_training_data_modified':False}
  rows.append(row);(D/'special_teacher_patch_cases_wave1.json').write_text(json.dumps({'rows':rows,'complete':len(rows)==2,'gold_used':False},indent=2)+'\n');print(json.dumps(row),flush=True)
if __name__=='__main__':main()
