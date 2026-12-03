from pathlib import Path
import shutil
from adk_submission import validate_directory
src=Path('submissions/exp_G001_sft82');dst=Path('submissions/exp_G001_verify_fix')
assert not dst.exists();shutil.copytree(src,dst)
skill=dst/'skills/verify-workspace';(skill/'scripts').mkdir(parents=True)
(skill/'SKILL.md').write_text('''---
name: verify-workspace
description: Compile every changed Python file and reject empty diffs before submission.
---
Before submit_patch(), after the FINAL edit, call run_skill_script(skill_name="verify-workspace", file_path="scripts/pre_submit.py"). Require exit 0 and PRE_SUBMIT_OK. This is mandatory in both stages, including escalation. Any later edit invalidates this check. Discover a real relevant test file under tests/ using grep/find; never invent a test path. Run repro and targeted pytest after the final edit; require both to pass. Every Python verification command must run from /workspace with PYTHONPATH=.; for src layouts use PYTHONPATH=.:src. Check imported module.__file__ points inside /workspace. Never accept installed site-packages as verification.
''')
(skill/'scripts/pre_submit.py').write_text('''import os,pathlib,subprocess,sys
ws=pathlib.Path('/workspace');os.chdir(ws);os.environ['PYTHONPATH']='.'
def git(*args):return subprocess.check_output(['git',*args])
if not git('diff','HEAD','--binary').strip():
 print('PRE_SUBMIT_REJECTED: empty tracked diff');sys.exit(1)
paths=git('diff','HEAD','--name-only','-z','--diff-filter=ACMR','--','*.py').decode().split('\\0')
paths += git('ls-files','--others','--exclude-standard','-z','--','*.py').decode().split('\\0')
for path in sorted(set(filter(None,paths))):
 if not (ws/path).is_file():continue
 rc=subprocess.run(['python3','-m','py_compile',path],env=dict(os.environ,PYTHONPATH='.')).returncode
 if rc:print('PRE_SUBMIT_REJECTED:',path);sys.exit(rc)
print('PRE_SUBMIT_OK')
''')
rule='''
## Mandatory workspace verification rule
Discover the actual relevant tests with `find tests -type f -name 'test_*.py'` and `grep -RIn --include='test_*.py' -e 'IssueSymbol' tests`. Read the relevant test; never invent a path. Use its actual discovered path in pytest.
Run ALL Python commands/repros/tests from /workspace with `PYTHONPATH=.`; use `PYTHONPATH=.:src` for src layouts. Verify the relevant imported module's `__file__` is under /workspace, never site-packages. A passing repro against installed code is invalid.
After your FINAL source edit, require repro and targeted pytest to pass, then call `run_skill_script(skill_name="verify-workspace", file_path="scripts/pre_submit.py")`. Only call submit_patch() if this returns PRE_SUBMIT_OK with exit 0 AND repro/pytest passed. Any further edit requires repeating verification. If verification fails, leave the best patch and report NEEDS_ESCALATION; never claim SUBMITTED_PASS.
'''
for p in (dst/'prompts').glob('*.md'):
 text=p.read_text().replace('tests/test_example.py','"$TEST_FILE"')
 text=text.replace('python3','env PYTHONPATH=. python3')
 text=text.replace('- If escalating, ALWAYS end by calling `submit_patch()` with a non-empty working-tree diff.','- If verification fails, report NEEDS_ESCALATION with the non-empty patch; do not submit.')
 text=text.replace('then call `submit_patch()`.','then run the mandatory skill check; submit only if all verification passed.')
 p.write_text(text+rule)
for p in (dst/'sub_agents').glob('*.yaml'):
 text=p.read_text();text+='\nskills:\n  - skills/verify-workspace\n';p.write_text(text)
validate_directory(dst);print('ADK_VALIDATION=OK')
