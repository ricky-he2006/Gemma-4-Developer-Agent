"""Small explicit oracle-reference learning probe with task-disjoint checks."""
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
import torch
from transformers import AutoTokenizer
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/improvement_program_v1/e4b_reference_pilot_v1'
MODEL = ROOT / 'models/gemma-4-E4B-it-qat-w4a16-ct'
DATA = ROOT / 'gemma4-swe/data/improvement_program_v1/reference_teacher_training_bank_v1'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not (OUT / 'manifest.pre_run.json').exists()
    spec = importlib.util.spec_from_file_location('trainer', ROOT / 'gemma4-swe/train/train_lora.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.set_seed(1337)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    schemas = trainer._strip_tool_descriptions(trainer._runtime_tool_schemas())
    candidates = []
    allowed = {r['task_id'] for r in json.loads((ROOT/'gemma4-swe/data/improvement_program_v1/public_reference_patch_bank_v3/staging_manifest.json').read_text())['records']}
    for path in sorted(DATA.glob('*/workflow.json')):
        record = json.loads(path.read_text())
        assert record['task_id'] in allowed and record['data_role'] == 'ORACLE_REFERENCE_SUPERVISED_TEACHER'
        messages = record['messages']
        # Remove the supplied answer from the student system input. Retain
        # actual observations, action order, and the existing loss masks.
        messages[0] = {'role':'system','content':(ROOT/'gemma4-swe/data/improvement_program_v1/agent_tool_knowledge_v1.md').read_text()}
        samples = []
        for index, message in enumerate(messages):
            if message.get('role') != 'assistant' or not message.get('tool_calls') or message.get('loss') is False:
                continue
            prefix = [dict(m,loss=False) if m['role']=='assistant' else dict(m) for m in messages[:index]] + [message]
            ids, mask = trainer.render_messages(tokenizer, prefix, False, schemas)
            if len(ids) > 16384:
                samples = []
                break
            samples.append((record['task_id'],ids,[x if active else -100 for x,active in zip(ids,mask)]))
        if samples:
            candidates.append((max(len(s[1]) for s in samples),path,samples))
    candidates.sort(key=lambda row:(row[0],str(row[1])))
    assert len(candidates) >= 5
    chosen = candidates[:5]
    train = [s for row in chosen[:3] for s in row[2]]
    evaluation = [s for row in chosen[3:] for s in row[2] if 'edit_file' in tokenizer.decode([x for x in s[2] if x!=-100])][:2]
    assert evaluation
    manifest = {'data_role':'ORACLE_REFERENCE_SUPERVISED_TEACHER','gold_exposed_during_curation':True,
                'student_system_reference_removed':True,'train_task_ids':[row[2][0][0] for row in chosen[:3]],
                'evaluation_task_ids':[row[2][0][0] for row in chosen[3:]],'data_sha256':{str(row[1].relative_to(ROOT)):sha(row[1]) for row in chosen},
                'base_sha256':sha(MODEL/'model.safetensors'),'script_sha256':sha(Path(__file__)),
                'max_context':16384,'rank':4,'alpha':8,'learning_rate':5e-6,'epochs':1,'gradient_clip':0.5,
                'gradient_checkpointing':True,'samples':len(train),'scope':'technical_learning_probe','deployment_approved':False}
    assert not set(manifest['train_task_ids']) & set(manifest['evaluation_task_ids'])
    (OUT/'manifest.pre_run.json').write_text(json.dumps(manifest,indent=2))
    print('MANIFEST',manifest,flush=True)
    model, tokenizer = trainer.load_base(str(MODEL),{'qat':True,'materialize_weights':True,'attn':'sdpa'})
    model = get_peft_model(model,LoraConfig(r=4,lora_alpha=8,lora_dropout=0,target_modules=['q_proj','k_proj','v_proj','o_proj'],exclude_modules=trainer.VISION_EXCLUDE_REGEX,task_type='CAUSAL_LM'))
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    device=model.get_input_embeddings().weight.device
    def batch(sample):
        _,ids,labels=sample
        x=torch.tensor([ids],device=device)
        return dict(input_ids=x,attention_mask=torch.ones_like(x),labels=torch.tensor([labels],device=device),mm_token_type_ids=torch.zeros_like(x))
    def evaluate(samples):
        model.eval()
        values=[]
        with torch.no_grad():
            for sample in samples:
                output=model(**batch(sample));values.append(float(output.loss.float().cpu()));del output
        return values
    before=evaluate(evaluation)
    (OUT/'evaluation_before.json').write_text(json.dumps(before))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-6,weight_decay=0)
    steps=[]
    for index,sample in enumerate(train):
        model.train();optimizer.zero_grad(set_to_none=True)
        output=model(**batch(sample));loss=output.loss
        assert torch.isfinite(loss)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),0.5);assert torch.isfinite(norm)
        optimizer.step();steps.append({'step':index+1,'task_id':sample[0],'tokens':len(sample[1]),'loss':float(loss.detach().cpu()),'gradient_norm':float(norm.cpu())})
        print(steps[-1],flush=True);(OUT/'training_steps.json').write_text(json.dumps(steps,indent=2));del output,loss
    after=evaluate(evaluation)
    model.save_pretrained(OUT/'diagnostic_adapter')
    (OUT/'result.json').write_text(json.dumps({'evaluation_nll_before':before,'evaluation_nll_after':after,'steps':len(steps),'autonomous_solve_evaluation_pending':True,'deployment_approved':False},indent=2))
    print('COMPLETE',flush=True)

if __name__=='__main__':
    main()
