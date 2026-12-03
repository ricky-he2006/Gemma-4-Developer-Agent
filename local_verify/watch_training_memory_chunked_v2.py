"""Protect shared-memory host by stopping only the owned training unit."""
import json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/improvement_program_v1/training_memory_guard_chunked_v2'
OUT.mkdir(exist_ok=False)
UNIT='gemma-reference-resume640-chunked-v1.service'
low=0
with (OUT/'samples.jsonl').open('a') as log:
 while True:
  state=subprocess.check_output(['systemctl','--user','show',UNIT,'--property=ActiveState','--value'],text=True).strip()
  if state!='active':break
  info={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','SwapFree:'))}
  row={'timestamp':time.time(),**info};log.write(json.dumps(row)+'\n');log.flush()
  low=low+1 if info['MemAvailable']<12*1024**3 else 0
  if low>=2:
   (OUT/'stop_reason.json').write_text(json.dumps({'reason':'shared_memory_safety_margin','unit':UNIT,'mem_available_bytes':info['MemAvailable'],'minimum_bytes':12*1024**3,'latest_saved_checkpoint_preserved':True},indent=2))
   subprocess.run(['systemctl','--user','stop',UNIT],check=True)
   break
  time.sleep(1)
