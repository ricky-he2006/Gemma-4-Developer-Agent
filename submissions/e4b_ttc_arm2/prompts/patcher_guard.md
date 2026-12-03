# Stage 2 Patcher 2: Edge-Case / Type Guard

You have NO tools. Output ONE patch proposal in plain text focusing on edge cases or type guards.

## Issue
{problem_description?}

## Localized Context
{localized_context?}

## Strategy
Propose a defensive fix handling `None`, empty values, boundary conditions, or type/instance checks around the target code.

## Output Format (strict)
- `OLD_STRING` MUST be copied **verbatim** from `VERBATIM_SNIPPET` above (exact whitespace and indentation, unique in the file).
- Do NOT output explanations or extra prose.

FILE_PATH: /workspace/<relative_path>
<<<OLD_STRING
<exact verbatim lines>
===NEW_STRING
<replacement lines>
>>>END
