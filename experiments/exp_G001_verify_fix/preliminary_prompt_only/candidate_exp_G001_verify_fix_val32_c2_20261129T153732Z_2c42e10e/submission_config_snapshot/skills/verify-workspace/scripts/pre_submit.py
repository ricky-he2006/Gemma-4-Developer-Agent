import os,pathlib,subprocess,sys
ws=pathlib.Path('/workspace');os.chdir(ws);os.environ['PYTHONPATH']='.'
def git(*args):return subprocess.check_output(['git',*args])
if not git('diff','HEAD','--binary').strip():
 print('PRE_SUBMIT_REJECTED: empty tracked diff');sys.exit(1)
paths=git('diff','HEAD','--name-only','-z','--diff-filter=ACMR','--','*.py').decode().split('\0')
paths += git('ls-files','--others','--exclude-standard','-z','--','*.py').decode().split('\0')
for path in sorted(set(filter(None,paths))):
 if not (ws/path).is_file():continue
 rc=subprocess.run(['python3','-m','py_compile',path],env=dict(os.environ,PYTHONPATH='.')).returncode
 if rc:print('PRE_SUBMIT_REJECTED:',path);sys.exit(rc)
print('PRE_SUBMIT_OK')
