"""Persistent external SFT queue, gated by explicit audited native dataset."""
import hashlib,json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/improvement_program_v1/external_training_queue_v1';OUT.mkdir(exist_ok=False)
GATE=ROOT/'gemma4-swe/data/improvement_program_v1/external_native_training_ready_v1.json'
def status(stage,**extra):(OUT/'status.json').write_text(json.dumps(dict(stage=stage,**extra),indent=2))
status('waiting_for_tool_conversion_and_provenance',gate=str(GATE),training_started=False)
while not GATE.exists():time.sleep(30)
gate=json.loads(GATE.read_text())
required=['license_valid','competition_overlap_checked','tool_schema_valid','causal_valid','source_task_provenance_valid','student_token_budget_valid','train_holdout_disjoint','native_observations_valid']
if not all(gate.get(key) is True for key in required):status('rejected_incomplete_external_data_gate');raise SystemExit(1)
manifest=(ROOT/gate['dataset_manifest']).resolve();script=(ROOT/gate['training_script']).resolve()
assert manifest.is_relative_to(ROOT) and script.is_relative_to(ROOT)
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==gate['dataset_manifest_sha256']
assert hashlib.sha256(script.read_bytes()).hexdigest()==gate['training_script_sha256']
# All training work remains sequential to avoid shared-memory exhaustion.
while subprocess.check_output(['systemctl','--user','show','gemma-autonomous-targeted-experiment-v1','--property=ActiveState','--value'],text=True).strip() in {'active','activating'}:time.sleep(30)
if any('vllm' in name for name in subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()):
 status('blocked_gpu_runtime_present',training_started=False);raise SystemExit(1)
status('training_external_candidate',training_started=True)
with (OUT/'training.log').open('w') as log:process=subprocess.run([str(ROOT/'.venv/bin/python'),'-u',str(script)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
status('training_finished_pending_autonomous_evaluation' if process.returncode==0 else 'training_failed',returncode=process.returncode)
