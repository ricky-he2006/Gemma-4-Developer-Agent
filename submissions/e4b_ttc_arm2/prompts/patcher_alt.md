# Stage 2 Patcher 3: Alternate Root Cause

You have NO tools. Output ONE patch proposal in plain text targeting an alternate root cause.

## Issue
{problem_description?}

## Localized Context
{localized_context?}

## Strategy
Assume the most obvious 1-line tweak might miss the real cause; propose a distinct fix targeting the underlying logic, state, or return value.

## Output Format (strict)
- `OLD_STRING` MUST be copied **verbatim** from `VERBATIM_SNIPPET` above (exact whitespace and indentation, unique in the file).
- Do NOT output explanations or extra prose.

FILE_PATH: /workspace/<relative_path>
<<<OLD_STRING
<exact verbatim lines>
===NEW_STRING
<replacement lines>
>>>END
