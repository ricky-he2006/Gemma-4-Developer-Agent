# verify — deterministic patch verification

Repo-agnostic. In one call it:
1. Lists changed files (`git diff --name-only HEAD`).
2. `py_compile`s every changed non-test `.py` source file.
3. Runs targeted `pytest -q --tb=short` on the given (or derived) test files
   with a hard timeout.
4. Flags untracked scratch files in `/workspace` that would pollute the patch
   (`git status --porcelain` minus gitignored noise).

## Invocation protocol
Materialized once per task into `/tmp` via `run_command` (see locate SKILL.md
for why `run_skill_script` is not used), then:

```
python3 /tmp/verify.py tests/test_panel.py     # explicit target
python3 /tmp/verify.py                         # derive from git diff
```

Output is one-line JSON: `compile_ok`, `compile_errors`, `test_files`,
`pytest.{passed,failed,errors,passed_n,tail}`, `untracked`, `diff_files`.
Always exits 0; read the JSON, not the exit code.
