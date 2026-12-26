# LangChain integration

From the repository root, install the adapter and run the offline weather example.

```bash
python -m pip install ".[langchain]"
python examples/01_langchain_hello.py
agent-trace-viz examples/traces/01_langchain_hello.jsonl
```

The example uses a fake chat model even when `OPENAI_API_KEY` is set. Passing `--real` explicitly sends the example prompt to the configured provider and may incur charges. The viewer works offline in both cases.

## Capture one run

For an existing LangChain runnable, pass a collector in its callback list. The writer appends completed spans. Use a new file for each run to keep run IDs and span IDs unambiguous.

```python
from uuid import uuid4

from agent_trace_viz import TraceCollector

collector = TraceCollector(f"traces/{uuid4().hex}.jsonl")
try:
    result = runnable.invoke(inputs, config={"callbacks": [collector]})
finally:
    collector.close_incomplete()
```

The adapter uses the callback interface in `langchain-core>=0.3.74,<2`. A callback's `run_id` identifies one operation. The collector maps it and `parent_run_id` to the span IDs within a single trace.

| Callback | Operation | Captured data |
|---|---|---|
| `on_chat_model_start` / `on_llm_end` | `chat` | Structured messages, model and provider, finish reasons, tool calls, usage |
| `on_llm_start` / `on_llm_end` | `text_completion` | Rendered prompts, generations, usage |
| `on_tool_start` / `on_tool_end` | `execute_tool` | Structured inputs when available, otherwise the input string, and tool output |
| `on_chain_start` / `on_chain_end` | `chain` or `invoke_agent` | Inputs, outputs, tags, metadata, parent relationship |
| `on_retriever_start` / `on_retriever_end` | `retrieval` | Query, document count, document payload |
| `on_retry` / `on_custom_event` | Event | Attempt, failure details, or custom event data |
| `on_agent_action` / `on_agent_finish` | Event | Legacy `AgentExecutor` decisions and final output only |

Structured chat content comes from `on_chat_model_start`. The collector reads normalized `message.tool_calls` and falls back to OpenAI-compatible `message.additional_kwargs.tool_calls`. Raw arguments can remain JSON strings.

## Usage and failures

For each token count, the collector checks the provider's `llm_output.token_usage` and `llm_output.usage`, then message `usage_metadata` and `response_metadata`. It maps `prompt_tokens` or `input_tokens` to `gen_ai.usage.input_tokens` and `completion_tokens` or `output_tokens` to `gen_ai.usage.output_tokens`. An explicit zero counts as reported usage.

For streaming calls, request usage from the provider when supported, for example with `stream_usage=True`. Missing counts leave the cost unavailable. See the [data model](../concepts/data-model.md) for pricing and comparison rules.

The LLM, chain, tool and retriever error callbacks close their spans with `status="error"`. An LLM error can still include partial response data and usage. Once all work has stopped, `close_incomplete()` marks any remaining operations as failed with `IncompleteSpan`.

## Content controls

Full payload capture is enabled by default. To keep the call tree and usage without recording prompt text, tool arguments, arbitrary tags or callback metadata, initialize the collector with `capture_content=False`.

```python
collector = TraceCollector("traces/metadata-only.jsonl", capture_content=False)
```

Run IDs, model and provider names, agent and tool names, status and error types can still appear. Keep them free of private data. For selective filtering, use `content_processor` with capture enabled. It receives individual payloads, including structured objects. It does not filter every structural field. Review the trace and any [exports](../../SECURITY.md) before sharing.
