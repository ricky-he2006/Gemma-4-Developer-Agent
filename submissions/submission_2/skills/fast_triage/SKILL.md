---
name: fast_triage
description: Deterministic one-shot repository triage. Turns 2-5 keywords from the issue into candidate files, symbol definitions, line hits, and relevant test files in one ~2 s command. Run it as the very first exploration step instead of multiple search calls.
---

# Fast Triage

One command replaces the usual 4-6 layout-discovery calls. Keywords = exact
symbol names, function names, or distinctive words from the error in the
issue (2-5, prefer exact code symbols over prose). `--test NAME` adds a
test-name filter when the issue names a test.

Run exactly this single `run_command`:

```bash
cat > /tmp/t.py <<'TRIAGE'
<paste scripts/triage.py here verbatim — the script is also inlined in the
system prompt so the command works even if this skill file is not loaded>
TRIAGE
python3 /tmp/t.py KW1 KW2 [--test test_name]
```

Reading the output:

- `TOP FILES` — start at the highest-scored file; read it in ranges.
- `SYMBOLS` — exact definition locations (def/class lines) for your keywords.
- `LINE HITS` — first lines mentioning the keywords; spot the root cause.
- `TESTS` — the file to run under `pytest` (prefer the top one).

Rules:

- Do not re-run triage with the same keywords.
- If the output is unhelpful (0 top files), fall back to
  `search_similar_code` / `get_code_neighbors` with the symbol names.
- If the issue already names files, skip straight to reading them.
