---
name: verify-patch
description: Pre-submit gate — non-empty diff, py_compile, discover real tests.
---
# verify-patch

Run before `submit_patch`:

```bash
python3 skills/verify-patch/verify_patch.py
```

Do not submit on empty diff or py_compile failure. Prefer discovered `tests/test_*.py` over `tests/test_example.py`.
