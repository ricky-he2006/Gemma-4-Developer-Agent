"""Experiment-local workspace import enforcement and hard pre-submit gate."""
from functools import wraps
from pathlib import Path
import shlex
SCRIPT=Path(__file__).resolve().parents[2]/'submissions/exp_G001_verify_fix/skills/verify-workspace/scripts/pre_submit.py'
def install():
 from swegemma.context import SwegemmaContext
 original_exec=SwegemmaContext.exec;original_tools=SwegemmaContext.create_tools
 if getattr(original_exec,'_verify_fix',False):return
 @wraps(original_exec)
 def checked_exec(ctx,command,*,timeout=None):
  return original_exec(ctx,'cd /workspace && export PYTHONPATH=.:src; '+command,timeout=timeout)
 checked_exec._verify_fix=True
 SwegemmaContext.exec=checked_exec
 @wraps(original_tools)
 def checked_tools(ctx):
  tools=original_tools(ctx);original_submit=tools.get('submit_patch')
  if original_submit:
   @wraps(original_submit)
   def submit():
    result=ctx.exec('python3 -c '+shlex.quote(SCRIPT.read_text()),timeout=30)
    if getattr(result,'exit_code',1)!=0 or getattr(result,'timed_out',False):
     return {'status':'error','error_type':'PreSubmitVerificationError','error_message':(getattr(result,'stdout','')+'\n'+getattr(result,'stderr',''))[-2500:]}
    return original_submit()
   tools['submit_patch']=submit
  return tools
 SwegemmaContext.create_tools=checked_tools
