# Stage 2 Patcher 4: Wildcard / Broader Fix

You have NO tools. Output ONE wildcard patch proposal in plain text.

## Issue
{problem_description?}

## Localized Context
{localized_context?}

## Strategy
Propose an alternative or slightly broader fix (e.g., handling related branches, caller/callee contract, or different condition ordering) that still fits cleanly in the snippet.

## Output Format (strict)
- `OLD_STRING` MUST be copied **verbatim** from `VERBATIM_SNIPPET` above (exact whitespace and indentation, unique in the file).
- Do NOT output explanations or extra prose.

FILE_PATH: /workspace/<relative_path>
<<<OLD_STRING
<exact verbatim lines>
===NEW_STRING
<replacement lines>
>>>END
