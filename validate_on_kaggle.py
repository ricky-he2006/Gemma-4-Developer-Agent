# ============================================================================
# PASTE THIS AS A NEW CELL in the getting-started notebook, right AFTER the
# wheelhouse-install cell (cell 1). It surfaces the REAL error from the
# harness validator/compiler for your submission, instead of Kaggle's opaque
# "Notebook Threw Exception". Costs nothing (no GPU work, no model load).
#
# Before running:
#   1. Files > Upload  ->  upload submission.zip and unzip it  OR  upload
#      the 6 files from your local `submission/` folder (agent.yaml,
#      eval_config.yaml, configs/sampling.yaml, prompts/system.md,
#      prompts/analyzer.md, sub_agents/analyzer.yaml).
#   2. Set SUBMISSION_DIR below to where they landed (e.g. /kaggle/input/...).
# ============================================================================

import shutil
import traceback
from pathlib import Path

SUBMISSION_DIR = Path("/kaggle/input/your-upload")   # <-- ADJUST THIS
AGENT_DIR = Path("/kaggle/working/our_submission")

if AGENT_DIR.exists():
    shutil.rmtree(AGENT_DIR)
shutil.copytree(SUBMISSION_DIR, AGENT_DIR)
print("Submission copied to:", AGENT_DIR)
for p in sorted(AGENT_DIR.rglob("*")):
    if p.is_file():
        print("  ", p.relative_to(AGENT_DIR))

# --- Step 0: discover the real public API (names may differ from the README) ---
import importlib

for mod_name in ("adk_submission", "swegemma.models.discovery", "swegemma.config"):
    try:
        mod = importlib.import_module(mod_name)
        public = [n for n in dir(mod) if not n.startswith("_")]
        print(f"\n{mod_name} public API: {public}")
    except Exception as e:
        print(f"\n{mod_name}: import failed -> {e}")

def attempt(label, fn):
    try:
        result = fn()
        print(f"PASS: {label} -> {result}")
        return True
    except Exception:
        print(f"FAIL: {label}")
        traceback.print_exc()
        return False

# --- Step 1: limits (shared by the validators) ---
limits = gen_constraints = None
try:
    from swegemma.config import build_submission_limits
    limits, gen_constraints = build_submission_limits()
    print("PASS: build_submission_limits")
except Exception:
    print("FAIL: build_submission_limits")
    traceback.print_exc()

# --- Step 2: structural validation (extensions, sizes, root config) ---
import adk_submission as ads

for name in ("validate_directory",):
    fn = getattr(ads, name, None)
    if fn is None:
        print(f"SKIP: adk_submission.{name} not present (see API list above)")
        continue
    if limits is not None:
        attempt(name, lambda f=fn: f(str(AGENT_DIR), limits))
    else:
        attempt(name, lambda f=fn: f(str(AGENT_DIR)))

# --- Step 3: single-model rule (must be the competition model) ---
try:
    from swegemma.models.discovery import validate_single_declared_model as vsm
    attempt("validate_single_declared_model", lambda: vsm(str(AGENT_DIR)))
except ImportError:
    fn = getattr(ads, "validate_single_declared_model", None)
    if fn is not None:
        attempt("validate_single_declared_model (adk_submission)", lambda: fn(str(AGENT_DIR)))
    else:
        print("SKIP: validate_single_declared_model not found — check API list")

# --- Step 4: compile the agent tree (this is where !include / schema issues
#        surface — the most likely source of the submission error) ---
attempt("compile_submission", lambda: ads.compile_submission(str(AGENT_DIR)))

print("\n" + "=" * 70)
print("All PASS  -> your submission dir is structurally valid; proceed to the")
print("             normal notebook cells (point AGENT_DIR at our_submission).")
print("Any FAIL  -> the traceback above IS the real error. Send it to me.")
print("=" * 70)
