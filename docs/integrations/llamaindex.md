# LlamaIndex integration

Use LlamaIndex Core’s [callback manager](https://developers.llamaindex.ai/python/framework-api-reference/callbacks/) to record local JSONL traces. Install the optional integration from the repository root and try a synthetic example.

```bash
python -m pip install ".[llamaindex]"
python examples/06_llamaindex.py --output traces/llamaindex.jsonl
agent-trace-viz traces/llamaindex.jsonl
```

The example runs offline and needs no provider key. Use a fresh output path for each recording. Add `--no-content` to exercise metadata-only capture.

## Connect an existing application

```python
from uuid import uuid4

from llama_index.core.callbacks import CallbackManager
from agent_trace_viz.collectors.llamaindex import LlamaIndexCollector

collector = LlamaIndexCollector(f"traces/{uuid4().hex}.jsonl", capture_content=False)
callbacks = CallbackManager([collector])
```

Pass `callback_manager=callbacks` to the LlamaIndex components that should participate. When a component already has a manager, use `manager.add_handler(collector)` to retain its other handlers. A collector writes one run. Use a new collector and file for the next run.

A minimal offline call with the manager above looks like this.

```python
from llama_index.core.llms import MockLLM

model = MockLLM(callback_manager=callbacks)
try:
    model.complete("Suggest a city walk.")
finally:
    collector.close_incomplete()
```

Consume streaming results before calling `close_incomplete()`. It marks any remaining operations as failed. The collector writes completed operations immediately. It uses callback event IDs to connect children to active parents and assigns local IDs to recorded spans.

## What appears in the viewer

| LlamaIndex callback | Local operation | Data recorded |
|---|---|---|
| `LLM` with `EventPayload.MESSAGES` | `chat` | Chat history and the response, separated for single-step replay |
| `LLM` with `EventPayload.PROMPT` | `text_completion` | Rendered prompt and final completion |
| `FUNCTION_CALL` | `execute_tool` | Tool name, arguments, output and error status |
| `RETRIEVE` | `retrieval` | Query and number of returned nodes |
| `EMBEDDING` | `embeddings` | Model when reported and elapsed time |
| `AGENT_STEP` | `invoke_agent` | Step timing and status |
| `QUERY` and other processing events | `chain` | Parent structure, timing and query when present |

The adapter uses the callback API in `llama-index-core>=0.14,<0.15`. It sees events dispatched through the selected manager. Some models delegate chat to a completion and emit both callbacks. For tools that do not emit their own events, the [offline example](../../examples/06_llamaindex.py) wraps a real `FunctionTool.call` with `callbacks.event(CBEventType.FUNCTION_CALL, ...)`.

The example records a query, a forecast tool call and a local chat response. Its 24 input and 5 output tokens are synthetic. The example model has no price, so cost remains unavailable. For model callbacks the collector checks the response’s `raw.usage`, `raw.usage_metadata` and `additional_kwargs` for reported token counts. Missing counts stay unknown and reported zeros stay zero. See the [data model](../concepts/data-model.md) for local pricing.

## Privacy

Content capture is enabled by default. Use `capture_content=False` to omit prompts, replies, tool arguments and results, queries and exception text. Replay requires recorded inputs. Model and tool names, the chosen run ID, error types, timing, token counts and retrieval counts remain visible. Keep private text out of those fields.

The collector omits raw provider objects, serialized configuration, retrieved documents and embedding vectors. Review traces before sharing. See [security guidance](../../SECURITY.md).
