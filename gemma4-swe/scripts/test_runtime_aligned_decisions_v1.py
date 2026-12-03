"""Real-tokenizer regression for consecutive assistant turn boundaries."""
import importlib.util,json
from pathlib import Path
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[2];spec=importlib.util.spec_from_file_location('trainer',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr);tr.MAX_LEN=32768
tok=AutoTokenizer.from_pretrained(R/'models/gemma-4-E4B-it-qat-w4a16-ct',local_files_only=True)
record=json.loads((R/'results/improvement_program_v1/e4b_reference_full_32k_v2_checkpointed/dataset_snapshot/rich_3905.json').read_text());messages=record['messages'];messages[0]={'role':'system','content':(R/'gemma4-swe/data/improvement_program_v1/agent_tool_knowledge_v1.md').read_text()};schemas=tr._strip_tool_descriptions(tr._runtime_tool_schemas());samples=tr.build_runtime_aligned_decisions(tok,[(record['task_id'],messages)],False,schemas)
for name,ids,labels in samples:
 index=int(name.rsplit('_',1)[1]);prefix=[{k:v for k,v in m.items() if k!='loss'} for m in messages[:index]];expected=tok.apply_chat_template(tr._openai_messages(prefix),tokenize=False,add_generation_prompt=True,enable_thinking=False,tools=schemas);first=next(i for i,x in enumerate(labels) if x!=-100);actual=tok.decode(ids[:first],skip_special_tokens=False);assert actual==expected,(name,actual[-100:],expected[-100:]);assert '<|tool_call>' in tok.decode([x for x in labels if x!=-100])
print('PASS: all',len(samples),'action prefixes match inference exactly')
