"""Isolation repro: the driver's EXACT model path (VllmServer registry +
thinking-config clone + reasoning_effort injection + install_nim_reasoning_dedupe),
two turns with a tool call, with a spy on the litellm.acompletion boundary
printing assistant-message keys per call."""
from __future__ import annotations

import asyncio
import sys


async def main() -> None:
    import litellm

    litellm.drop_params = True
    litellm.telemetry = False

    from adk_submission import VllmConfig, VllmServer
    from adk_submission.resolvers.generation import apply_thinking_config_to_model
    from google.adk.models import lite_llm
    from google.adk.models.llm_request import LlmRequest

    import glm_run_agent

    glm_run_agent.install_nim_reasoning_dedupe()
    print(f"[spy] _get_completion_inputs = "
          f"{lite_llm._get_completion_inputs.__name__} "
          f"dedupe={getattr(lite_llm._get_completion_inputs, '_glm_nim_reasoning_dedupe', False)}",
          file=sys.stderr, flush=True)

    # Spy at the exact boundary LiteLlm calls (LiteLLMClient.acompletion).
    orig_client_ac = lite_llm.LiteLLMClient.acompletion

    async def spy_client_ac(self, model, messages, tools, **kwargs):
        for i, m in enumerate(messages or []):
            if isinstance(m, dict) and m.get("role") == "assistant":
                print(f"[spy] @client_ac msg[{i}] assistant keys: {sorted(m)} "
                      f"list_id={id(messages)} dict_id={id(m)}",
                      file=sys.stderr, flush=True)
        return await orig_client_ac(self, model, messages, tools, **kwargs)

    lite_llm.LiteLLMClient.acompletion = spy_client_ac

    # TracedDict: catch anything that (re)sets 'reasoning' on the outgoing
    # assistant dict, with a full stack trace.
    import traceback as _tb

    class TracedDict(dict):
        def __setitem__(self, key, value):
            if key == "reasoning":
                print(f"[trace] SET reasoning on {id(self)}", file=sys.stderr,
                      flush=True)
                _tb.print_stack(file=sys.stderr)
            super().__setitem__(key, value)

        def update(self, *a, **k):
            for key, value in dict(*a, **k).items():
                self[key] = value

    fn_traced = lite_llm._get_completion_inputs

    async def traced_gcpi(*args, **kwargs):
        res = await fn_traced(*args, **kwargs)
        if isinstance(res, tuple) and res:
            msgs = res[0]
            for i, m in enumerate(msgs or []):
                if isinstance(m, dict) and m.get("role") == "assistant":
                    msgs[i] = TracedDict(m)
            res = (msgs, *res[1:])
        return res

    lite_llm._get_completion_inputs = traced_gcpi

    server = VllmServer(
        VllmConfig(model="z-ai/glm-5.3", host="127.0.0.1", port=8900),
        adapter_manifest=None,
    )
    models = server.create_model_registry(
        aliases=["z-ai/glm-5.3"], model_prefix="openai/", api_key="EMPTY"
    )
    m = models.get("z-ai/glm-5.3")

    # The harness injects this via GenerationConstraints defaults.
    m = apply_thinking_config_to_model(m, {"thinking_config": {"thinking_budget": 4096}})

    # The driver's injection.
    extra = dict(m._additional_args or {})
    eb = dict(extra.get("extra_body") or {})
    eb.setdefault("reasoning_effort", "max")
    extra["extra_body"] = eb
    extra.setdefault("timeout", 600)
    m._additional_args = extra
    print(f"[spy] model _additional_args keys: {sorted(m._additional_args)}",
          file=sys.stderr, flush=True)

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

    cfg = {"temperature": 0.2, "max_output_tokens": 2048}
    req1 = LlmRequest(
        contents=[{"role": "user", "parts": [{"text": "Use the tool to run 'echo hi'."}]}],
        config=cfg,
        tools=tools,
    )
    r1 = None
    async for r in m.generate_content_async(req1):
        r1 = r
    print(f"[spy] turn1 done; content parts: "
          f"{[(type(p).__name__, getattr(p, 'function_call', None) is not None) for p in r1.content.parts]}",
          file=sys.stderr, flush=True)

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
    req2 = LlmRequest(contents=contents, config=cfg, tools=tools)
    try:
        async for r in m.generate_content_async(req2):
            pass
        print("TURN2 OK (registry path)", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"TURN2 FAILED (registry path): {str(e)[:200]}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
