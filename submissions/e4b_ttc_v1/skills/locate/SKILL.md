# locate — deterministic bug localization

Repo-agnostic. Given issue keywords/symbol names, returns a compact top-5
file/symbol shortlist (with line ranges) plus the most likely test files, in
one call.

## How it works (all inside the sandbox, `cwd=/workspace`)
1. `grep -RIn --include=*.py` text search for every query (source files only).
2. `ast` walk of source files scoring exact / case-insensitive / substring
   symbol matches, recording `name (start_line-end_line)`.
3. Maps the top candidate source files to `tests/` files by module-name and
   symbol occurrence.

## Invocation protocol
`run_skill_script` executes on the host and cannot see `/workspace`, so this
script is materialized once per task into `/tmp` via `run_command`, then run:

```
cat > /tmp/locate.py <<'LOCATE_EOF'
<verbatim body of locate.py>
LOCATE_EOF
python3 /tmp/locate.py "Panel" "fit" --limit 5
```

Queries should be real symbol names / short identifiers drawn from the issue
(e.g. `Panel.fit`, `chop_cells`), not prose. Output is one JSON object under
~3500 chars.
