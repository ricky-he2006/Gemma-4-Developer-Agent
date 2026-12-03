import json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
status=ROOT/'results/improvement_program_v1/autonomous_targeted_experiment_v1/status.json'
while True:
 state=json.loads(status.read_text()) if status.exists() else {}
 if state.get('stage')=='training_targeted_candidate':
  memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
  if memory<12*1024**3:
   (status.parent/'memory_stop.json').write_text(json.dumps({'available_bytes':memory,'minimum_bytes':12*1024**3}))
   subprocess.run(['systemctl','--user','stop','gemma-autonomous-targeted-experiment-v1'],check=True);break
 unit=subprocess.check_output(['systemctl','--user','show','gemma-autonomous-targeted-experiment-v1','--property=ActiveState','--value'],text=True).strip()
 if unit not in {'active','activating'}:break
 time.sleep(2)
