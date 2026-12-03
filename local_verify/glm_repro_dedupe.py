"""2-turn ADK LiteLlm repro through the NIM proxy, with the driver's
install_nim_reasoning_dedupe() active. Verifies the multi-turn thinking
flow that previously 400'd with 'duplicate field `reasoning_content`'."""
from __future__ import annotations

import asyncio


async def main() -> None:
    import litellm

    litellm.drop_params = True
    litellm.telemetry = False

    from google.adk.models.lite_llm import LiteLlm
    from google.adk.models.llm_request import LlmRequest
    from adk_submission.resolvers.generation import install_litellm_reasoning_patch

    install_litellm_reasoning_patch()
    import glm_run_agent

    glm_run_agent.install_nim_reasoning_dedupe()

    model = LiteLlm(
        model="openai/z-ai/glm-5.3",
        api_base="http://127.0.0.1:8900/v1",
        api_key="EMPTY",
    )
    extra = dict(model._additional_args or {})
    eb = dict(extra.get("extra_body") or {})
    eb.setdefault("reasoning_effort", "max")
    extra["extra_body"] = eb
    extra.setdefault("timeout", 600)
    model._additional_args = extra

    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
    ]

    req1 = LlmRequest(
        contents=[{"role": "user", "parts": [{"text": "Use the tool to run 'echo hi'."}]}],
        config={"temperature": 0.2, "max_output_tokens": 2048},
        tools=tools,
    )
    r1 = None
    async for r in model.generate_content_async(req1):
        r1 = r

    contents = [
        {"role": "user", "parts": [{"text": "Use the tool to run 'echo hi'."}]},
        r1.content,
        {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "name": "run_command",
                        "id": "c1",
                        "response": {"stdout": "hi\n", "exit_code": 0},
                    }
                }
            ],
        },
    ]
    req2 = LlmRequest(
        contents=contents,
        config={"temperature": 0.2, "max_output_tokens": 2048},
        tools=tools,
    )
    r2 = None
    async for r in model.generate_content_async(req2):
        r2 = r

    # One more turn to be sure the session stays healthy with two
    # thinking-carrying assistant messages in history.
    contents.append(r2.content)
    contents.append(
        {"role": "user", "parts": [{"text": "Summarize what you did in one line."}]}
    )
    req3 = LlmRequest(
        contents=contents,
        config={"temperature": 0.2, "max_output_tokens": 2048},
        tools=tools,
    )
    r3 = None
    async for r in model.generate_content_async(req3):
        r3 = r

    text3 = "".join(
        p.text for p in (r3.content.parts if r3 and r3.content else [])
    )
    print(f"3-TURN OK. final text: {text3[:200]!r}")


if __name__ == "__main__":
    asyncio.run(main())
