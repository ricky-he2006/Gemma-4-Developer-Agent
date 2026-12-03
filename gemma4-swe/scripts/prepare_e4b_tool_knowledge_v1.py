#!/usr/bin/env python3
"""Create a concise tool/skill guide from the installed competition interface."""
import hashlib,importlib.util,json,shutil,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 spec=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr);schemas=tr._runtime_tool_schemas();names={x['function']['name'] for x in schemas};assert names=={'run_command','read_file','edit_file','write_file','get_status','submit_patch','search_similar_code','get_code_neighbors','get_code_subgraph'}
 guide='''## Tool knowledge and working skills

Use the exact registered function name. Shell text belongs in the command
argument of run_command, never in the function name.

- run_command(command): execute a shell command in /workspace. Use it for
  source/test discovery, syntax checks, and targeted pytest. Inspect both
  status and output. Exit zero is command success, not proof the bug is fixed.
  Output can be truncated. Choose test paths that actually exist; replace
  example placeholders with paths found in this repository.
- read_file(filepath, start_line, end_line): inspect existing source. Ranges
  are 1-based and inclusive; provide both bounds for a later range. At most
  150 lines / 10000 characters are returned. Check the returned range and
  is_truncated before relying on unseen code.
- edit_file(filepath, old_string, new_string, allow_multiple=false): replace
  a block in an existing nonempty file. Copy a unique block from observed
  source and supply all three required strings. An error means inspect the
  explanation and current source before retrying, not repeat the same call.
- write_file(filepath, content): create or overwrite a whole file. It does
  not append; preserve needed content when replacing a file.
- get_status(): inspect remaining time/calls and the captured submission.
  patch_size describes the last captured submission; zero before submitting
  does not prove the working tree has no edits. Avoid polling in a loop.
- submit_patch(): capture the current patch and finish the task; arguments
  are {}. It does not test or verify the patch.
- search_similar_code(query, k): search the precomputed symbol/code index.
  Prefer an actual symbol name or dotted path. It is not web search and a
  high-ranked result is not evidence that a fix belongs there.
- get_code_neighbors(node, edge_type, max_neighbors): inspect graph-related
  symbols, using a node from real search results. Read relevant definitions
  or callers to establish behavior.
- get_code_subgraph(nodes): inspect relationships among a small list of
  known symbol nodes. It does not execute or validate code.

Working skills: locate implementation and relevant tests; diagnose the
specific mismatch between issue and code; make a small grounded change;
verify with actual relevant tests; inspect failures and repair when the
failure supplies new evidence; submit. A successful edit call only proves
text changed. A passing unrelated test does not establish the requested fix.

'''
 p=D/'agent_tool_knowledge_v1.md';assert not p.exists();p.write_text(guide);source=R/'submissions/e4b_tool_protocol_prompt_v1';out=R/'submissions/e4b_tool_knowledge_v1';assert not out.exists();shutil.copytree(source,out);text=(source/'prompts/system.md').read_text();start=text.index('## Tool-call format\n');end=text.index('## Order\n',start);(out/'prompts/system.md').write_text(text[:start]+guide+text[end:]);assert all(sha(p)==sha(out/p.relative_to(source)) for p in source.rglob('*') if p.is_file() and p.relative_to(source)!=Path('prompts/system.md'))
 evidence={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'purpose':'explicit tool affordances and operational skill descriptions; hypothesis to test, not a performance claim','guide_sha256':sha(D/'agent_tool_knowledge_v1.md'),'tools':schemas,'tool_source_sha256':{p.name:sha(p) for p in (R/'.venv/lib/python3.12/site-packages/swegemma/tools').glob('*.py')},'baseline_scaffold':str(source.relative_to(R)),'treatment_scaffold':str(out.relative_to(R)),'baseline_prompt_sha256':sha(source/'prompts/system.md'),'treatment_prompt_sha256':sha(out/'prompts/system.md'),'only_changed_file':'prompts/system.md','budget_changed':False,'model_changed':False,'gold_task_information_in_guide':False};(D/'agent_tool_knowledge_v1.json').write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps({'guide':str(D/'agent_tool_knowledge_v1.md'),'scaffold':str(out),'tools':len(names)},indent=2))
if __name__=='__main__':main()
