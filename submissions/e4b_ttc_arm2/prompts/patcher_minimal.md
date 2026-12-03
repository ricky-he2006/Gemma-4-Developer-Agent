# Stage 2 Patcher 1: Minimal Surgical Fix

You have NO tools. Output ONE minimal surgical patch proposal in plain text.

## Issue
{problem_description?}

## Localized Context
{localized_context?}

## Strategy
Propose the smallest possible 1-to-5 line surgical fix directly addressing the core bug.

## Output Format (strict)
- `OLD_STRING` MUST be copied **verbatim** from `VERBATIM_SNIPPET` above (exact whitespace and indentation, unique in the file).
- Do NOT output explanations or extra prose.

FILE_PATH: /workspace/<relative_path>
<<<OLD_STRING
<exact verbatim lines>
===NEW_STRING
<replacement lines>
>>>END
