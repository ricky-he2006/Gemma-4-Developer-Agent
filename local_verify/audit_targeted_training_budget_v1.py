"""Small explicit oracle-reference learning probe with task-disjoint checks."""
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
import torch
from transformers import AutoTokenizer
from peft import LoraConfig, get_peft_model

ROOT = Path('/home/rickyhe2006/Documents/Gemma-4-Developer-Agent')
OUT = ROOT / 'results/improvement_program_v1/targeted_acquisition_candidate_v2_budget_audit'
MODEL = ROOT / 'models/gemma-4-E4B-it-qat-w4a16-ct'
DATA = ROOT / 'gemma4-swe/data/improvement_program_v1/autonomous_targeted_dataset_v1'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    assert not (OUT / 'manifest.pre_run.json').exists()
    spec = importlib.util.spec_from_file_location('trainer', ROOT / 'gemma4-swe/train/train_lora.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.set_seed(1337)
    import sys
    sys.path.insert(0,str(ROOT/'gemma4-swe/scripts'))
    from chunked_training_sdpa_v1 import install
    install(chunk_size=128)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    schemas = trainer._runtime_tool_schemas()
    candidates = []
    allowed = {r['task_id'] for r in json.loads((ROOT/'gemma4-swe/data/improvement_program_v1/public_reference_patch_bank_v3/staging_manifest.json').read_text())['records']}
    for path in sorted(DATA.glob('*/workflow.json')):
        record = json.loads(path.read_text())
        assert record['task_id'] in allowed and record['data_role'] in {'ORACLE_REFERENCE_SUPERVISED_TEACHER','BASELINE_PRESERVATION'}
        provenance = record['provenance']
        source_manifest = ROOT / provenance['source_manifest']
        assert sha(source_manifest) == provenance['manifest_sha256']
        if record['data_role']=='BASELINE_PRESERVATION':
            result_path=ROOT/provenance['source_result']
            assert sha(result_path)==provenance['source_result_sha256']
            verified=next(r for r in json.loads(result_path.read_text())['tasks'] if r['task_id']==record['task_id'])
            assert verified['evaluator_resolved'] and verified['patch_evaluator_same_run'] and verified['attempt_snapshot_checkpoint_match']
            assert sha(ROOT/provenance['raw_trajectory_path'])==provenance['raw_trajectory_sha256']
            assert sha(ROOT/provenance['patch_path'])==provenance['patch_sha256']
        else:
            teacher_result=json.loads((source_manifest.parent/'attempt_1/attempt.result.json').read_text())
            assert teacher_result['evaluator_resolved'] and teacher_result['evaluator_bound_to_attempt_outputs']
            assert sha(Path(teacher_result['patch_path']))==provenance['patch_sha256']
            assert sha(Path(teacher_result['trajectory_path']))==provenance['raw_trajectory_sha256']
        messages = record['messages']
        # Remove the supplied answer from the student system input. Retain
        # actual observations, action order, and the existing loss masks.
        messages[0] = {'role':'system','content':(ROOT/'submissions/e4b_tool_protocol_prompt_v1/prompts/system.md').read_text()}
        for cut, message in enumerate(messages):
            if message.get('role')=='tool' and message.get('name')=='submit_patch':
                observation=json.loads(message['content'])
                if observation.get('status')=='ok':
                    messages=messages[:cut+1]+[{'role':'assistant','content':'Patch submitted.','loss':True}]
                    break
        trainer.MAX_LEN=12288
        try:
            samples=trainer.build_runtime_aligned_decisions(tokenizer,[(record['task_id'],messages)],False,schemas)
        except ValueError as error:
            print('EXCLUDED_WORKFLOW',record['task_id'],str(error),flush=True)
            samples=[]
        if samples:
            candidates.append((max(len(s[1]) for s in samples),path,samples))
    split=json.loads((ROOT/'results/improvement_program_v1/autonomous_targeted_experiment_v1/split.json').read_text())
    train_rows=[row for row in candidates if row[2][0][0].split('@')[0] in split['train_ids']]
    eval_rows=[row for row in candidates if row[2][0][0].split('@')[0] in split['evaluation_ids']]
    actual_train={row[2][0][0].split('@')[0] for row in train_rows}
    assert set(split['acquisition_train_ids'])<=actual_train,'A selected acquisition workflow does not fit intact'
    assert set(split['preservation_train_ids'])<=actual_train,'A selected preservation workflow does not fit intact'
    assert len(eval_rows)==len(split['evaluation_ids'])
    chosen=train_rows+eval_rows
    train=[sample for row in train_rows for sample in row[2]]
    evaluation=[sample for row in eval_rows for sample in row[2] if 'edit_file' in tokenizer.decode([x for x in sample[2] if x!=-100])][:8]
    assert evaluation
    manifest = {'data_role':'ORACLE_REFERENCE_SUPERVISED_TEACHER','gold_exposed_during_curation':True,
                'student_system_reference_removed':True,'train_task_ids':[row[2][0][0].split('@')[0] for row in train_rows],
                'evaluation_task_ids':[row[2][0][0].split('@')[0] for row in eval_rows],'data_sha256':{str(row[1].relative_to(ROOT)):sha(row[1]) for row in chosen},
                'base_sha256':sha(MODEL/'model.safetensors'),'script_sha256':sha(Path(__file__)),
                'max_context':12288,'rank':4,'alpha':8,'learning_rate':2e-6,'epochs':1,'gradient_clip':0.5,
                'gradient_checkpointing':True,'samples':len(train),'scope':'targeted_acquisition_with_own_preservation', 'terminal_response':'mechanically generated from actual successful submit tool result', 'selective_supervised_logits':True,'deployment_approved':False}
    assert not set(manifest['train_task_ids']) & set(manifest['evaluation_task_ids'])
    (OUT/'manifest.pre_run.json').write_text(json.dumps(manifest,indent=2))
    dataset_copy = OUT / 'dataset_snapshot'
    dataset_copy.mkdir()
    for row in chosen:
        (dataset_copy / (row[2][0][0].split('@')[0] + '.json')).write_bytes(row[1].read_bytes())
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
        positions = torch.tensor([i-1 for i,label in enumerate(labels) if i>0 and label!=-100],device=device)
        return dict(input_ids=x,attention_mask=torch.ones_like(x),logits_to_keep=positions,mm_token_type_ids=torch.zeros_like(x))
    def supervised_loss(output, sample):
        targets = torch.tensor([label for i,label in enumerate(sample[2]) if i>0 and label!=-100],device=device)
        return torch.nn.functional.cross_entropy(output.logits[0].float(), targets)
    def evaluate(samples):
        model.eval()
        values=[]
        with torch.no_grad():
            for sample in samples:
                output=model(**batch(sample));values.append(float(supervised_loss(output,sample).cpu()));del output
        return values
    before=evaluate(evaluation)
    (OUT/'evaluation_before.json').write_text(json.dumps(before))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-6,weight_decay=0)
    steps=[]
    for index,sample in enumerate(train):
        model.train();optimizer.zero_grad(set_to_none=True)
        output=model(**batch(sample));loss=supervised_loss(output,sample)
        assert torch.isfinite(loss)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),0.5);assert torch.isfinite(norm)
        optimizer.step();steps.append({'step':index+1,'task_id':sample[0],'tokens':len(sample[1]),'loss':float(loss.detach().cpu()),'gradient_norm':float(norm.cpu())})
        print(steps[-1],flush=True)
        (OUT/'training_steps.json').write_text(json.dumps(steps,indent=2))
        del output,loss
        if (index+1)%10 == 0:
            checkpoint = OUT / ('checkpoint_' + str(index+1))
            model.save_pretrained(checkpoint)
            torch.save({'optimizer':optimizer.state_dict(),'step':index+1,'torch_rng_state':torch.get_rng_state(),'cuda_rng_state':torch.cuda.get_rng_state_all()},checkpoint/'training_state.pt')
            (checkpoint/'complete.json').write_text(json.dumps({'step':index+1}))
        torch.cuda.empty_cache()

    model.save_pretrained(OUT/'adapter_before_evaluation')
    after=evaluate(evaluation)
    model.save_pretrained(OUT/'diagnostic_adapter')
    (OUT/'result.json').write_text(json.dumps({'evaluation_nll_before':before,'evaluation_nll_after':after,'steps':len(steps),'autonomous_solve_evaluation_pending':True,'deployment_approved':False},indent=2))
    print('COMPLETE',flush=True)

if __name__=='__main__':
    main()
