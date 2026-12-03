"""Regression for completion supervision and explicit loss masks."""
import importlib.util
from pathlib import Path
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
tok=AutoTokenizer.from_pretrained(R/'models/gemma-4-E4B-it-qat-w4a16-ct',local_files_only=True)
messages=[{'role':'user','content':'Finish the task.'},{'role':'assistant','content':'Patch submitted.','loss':True}]
ids,mask=tr.render_messages(tok,messages,False)
text=tok.decode([x for x,m in zip(ids,mask) if m])
assert 'Patch submitted.' in text
assert '<turn|>' in text or '<|fim_suffix|>' in text,repr(text)
messages[-1]['loss']=False
assert not any(tr.render_messages(tok,messages,False)[1])
print('PASS: final response and termination supervised; explicit loss=false preserved')
