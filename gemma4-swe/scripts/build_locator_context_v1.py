#!/usr/bin/env python3
"""Build snapshot-bound, issue-only file rankings and code excerpts."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def root_in_snapshot(snapshot: Path, temp: Path) -> Path:
    with tarfile.open(snapshot, "r:*") as tf:
        tf.extractall(temp, filter="data")
    git_dirs = list(temp.rglob(".git"))
    if git_dirs:
        return git_dirs[0].parent
    kids = [p for p in temp.iterdir() if p.is_dir()]
    return kids[0] if len(kids) == 1 else temp


GENERIC = {
    'fix','support','related','should','this','that','the','there','again','main','original',
    'new','now','all','some','etc','functions','function','classes','class','regular','path',
    'operations','issue','tests','test','combinations','combination','created','uses','used',
    'extends','multiple','level','top','added','app','github','https','com','ref','thanks',
    'problem','statement','behavior','behaviour','check','checks','logic','case','cases',
    'but','when','with','also','could','after','before','either','other','more','most','mainly',
    'some','once','where','what','than','then','both','only','same','one','two','three','four',
    'need','each','such','does','make','using','works','working','without','within','during',
    'around','instead','because','their','them','they','which','while','whereas','adding',
    'implements','implement','implementation','project','codebase','reference','discussions',
    'issues','raises','hands','yurii','motov','summary','changes','remove','preserve','correctly',
    'leading','slashes','urls','already','affect','affected','simulate','several','response',
}
CONCEPT_TERMS = {
    'async','await','generator','gen','callable','partial','wrap','wraps','unwrap','decorator',
    'dependency','dependencies','streaming','stream','uploadfile','asyncexitstack','websocket',
    'security','scheme','openapi','request','url','slash','alias','annotation','typing','parameter',
    'query','serialization','header','body','field','protocol','redirect','exception','middleware',
    'close','yield','lifespan','background','status','schema','model','route','response',
}


def identifiers(statement: str) -> list[str]:
    statement=re.sub(r'https?://\S+', ' ', statement)
    explicit = re.findall(r"`([^`]+)`", statement)
    explicit += re.findall(r"\b[A-Z][A-Za-z0-9_]{2,}\b", statement)
    explicit += re.findall(r"\b[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)+\b", statement)
    plain=re.findall(r"\b[a-zA-Z_]\w{3,}\b",statement)
    found = explicit + [x.lower() for x in plain if x.lower() not in GENERIC and x.lower() in CONCEPT_TERMS]
    out=[]
    for value in found:
        value=value.strip()
        if value.lower() == 'generator' and 'gen' not in out:
            out.append('gen')
        if value and value.lower() not in GENERIC and value not in out:
            out.append(value)
    return out[:32]


def snippets_for(root: Path, paths: list[str], terms: list[str], max_snippets: int = 8) -> list[dict]:
    candidates=[]
    for path in paths:
        f=root/path
        if not f.is_file() or f.suffix not in {".py", ".pyi"}:
            continue
        try: source=f.read_text(encoding="utf-8",errors="replace"); lines=source.splitlines()
        except OSError: continue
        try: tree=ast.parse(source)
        except SyntaxError: continue
        nodes=[]
        def walk(node, parents=()):
            for child in ast.iter_child_nodes(node):
                if isinstance(child,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                    name='.'.join((*parents,child.name))
                    seg=ast.get_source_segment(source,child) or ''
                    low=(name+' '+seg).lower()
                    matched=[]
                    for term in terms:
                        t=term.lower()
                        if len(t)>=3 and re.search(rf"(?<![a-z0-9]){re.escape(t)}[a-z0-9]*(?![a-z0-9])",low): matched.append(term)
                    if matched:
                        # Definition names matching a task concept carry more weight than incidental comments.
                        name_hits=sum(1 for term in terms if re.search(rf"(?<![a-z0-9]){re.escape(term.lower())}[a-z0-9]*(?![a-z0-9])",name.lower()))
                        candidates_score=len(set(matched))+2*name_hits
                        nodes.append((candidates_score,child.lineno,child.end_lineno,name,sorted(set(matched)),seg))
                    walk(child,(*parents,child.name))
                else:
                    walk(child,parents)
        walk(tree)
        for score,start,end,name,matched,seg in sorted(nodes,key=lambda x:(-x[0],x[1]))[:3]:
            # Keep whole definitions only when they fit a compact evidence budget.
            if len(seg)>2200:
                seg='\n'.join(seg.splitlines()[:45])+'\n...[definition excerpt truncated]...'
            candidates.append({'path':path,'start_line':start,'end_line':end,
                               'symbol':name,'matched_terms':matched,'text':seg,'relevance_score':score})
    # Favor definitions whose names or bodies match multiple task concepts.
    candidates.sort(key=lambda x:(-x['relevance_score'],-len(x['matched_terms']),x['path'],x['start_line']))
    out=[]; total=0
    for x in candidates:
        if len(out)>=max_snippets or total+len(x['text'])>7200: continue
        out.append(x); total+=len(x['text'])
    return out


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument('--task-ids',nargs='+',required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    dev=set(json.loads((ROOT/'local_verify/split.json').read_text())['dev'])
    held=set(json.loads((ROOT/'gemma4-swe/data/splits/clean_heldout.json').read_text())['tasks'])
    if len(a.task_ids)!=len(set(a.task_ids)) or not set(a.task_ids)<=dev or set(a.task_ids)&held: raise SystemExit('task IDs must be unique DEVELOPMENT only')
    task_map={}
    for line in (PKG/'tasks.jsonl').read_text().splitlines():
        if line.strip():
            raw=json.loads(line)
            if raw['instance_id'] in a.task_ids:
                task_map[raw['instance_id']]={'problem_statement':raw['problem_statement']}
    sys.path.insert(0,str(ROOT/'local_verify'))
    from glm_structured.repo_map import build_repo_map_from_root
    profiles={}
    for task_id in a.task_ids:
        task=task_map[task_id]; snapshot=PKG/'snapshots'/f'{task_id}.tgz'; statement=task['problem_statement']
        with tempfile.TemporaryDirectory(prefix='locator_context_') as td:
            repo_root=root_in_snapshot(snapshot,Path(td)); mp=build_repo_map_from_root(repo_root,statement)
            by=mp.get('keyword_file_matches_by_class') or {}
            def paths(category,limit):
                out=[]
                for value in by.get(category,[]):
                    path=value.split(' (kw_hits=',1)[0].strip()
                    if path and path not in out: out.append(path)
                    if len(out)==limit: break
                return out
            impl=paths('implementation',10); tests=paths('test',3); docs=paths('doc_example',2)
            terms=identifiers(statement)
            excerpts=snippets_for(repo_root,impl,terms)
        profiles[task_id]={'problem_statement_sha256':hashlib.sha256(statement.encode()).hexdigest(),
                'snapshot_sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                'implementation':impl,'tests':tests,'docs_examples':docs,
                'source_excerpts':excerpts,'issue_terms':terms,
                'map_generator':mp.get('generator')}
    result={'version':'locator_context_v1','gold_or_test_patch_read':False,'selection_gold_informed':False,
        'generation_basis':'issue statement + exact task snapshot; literal issue identifiers only',
        'profiles':profiles,
        'source_sha256':{'repo_map_py':sha((ROOT/'local_verify/glm_structured/repo_map.py').read_bytes()),
                         'builder_script':sha(Path(__file__).resolve().read_bytes())}}
    out=a.output if a.output.is_absolute() else ROOT/a.output;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'output':str(out.relative_to(ROOT)),'tasks':len(profiles),'source_excerpt_count':sum(len(x['source_excerpts']) for x in profiles.values()),'gold_or_test_patch_read':False},indent=2))


if __name__=='__main__': main()
