# LangGraph integration

From the repository root, install the adapter and run the offline graph example. It uses a fake model and a local weather tool.

```bash
python -m pip install ".[langgraph]"
python examples/02_langgraph_agent.py
agent-trace-viz examples/traces/02_langgraph.jsonl
```

## Trace a compiled graph

Pass a compiled graph and its expected input state to `LangGraphCollector`. Each method runs the graph once. Use a fresh output path per run because collectors append spans to JSONL.

```python
from uuid import uuid4

from agent_trace_viz.collectors.langgraph import LangGraphCollector

collector = LangGraphCollector(f"traces/{uuid4().hex}.jsonl", capture_content=False)
updates = collector.collect(graph, {"query": "How is the weather?", "answer": ""})
```

| Method | Return value |
|---|---|
| `collector.collect(graph, inputs)` | Updates grouped by node, in arrival order within each node |
| `await collector.acollect(graph, inputs)` | The same mapping for an asynchronous stream |
| `collector.invoke(graph, inputs)` | The graph's final result |

The adapter attaches a [LangChain callback](langchain.md) to the graph's existing callback handlers. It uses native callback timing and parent IDs to rebuild the graph and node hierarchy. A model or tool called inside a node appears under that node when callbacks propagate. Legacy `AgentExecutor` action events are unnecessary.

The default stream mode is `updates`. The adapter accepts update mappings, `("updates", payload)` pairs, namespaced pairs and unified v2 chunks with `type="updates"` and a `data` mapping. Other modes may yield an empty updates mapping while callbacks still record spans.

## Privacy

The graph runs its own model and tool calls. Its network behavior depends on those components. The collector's `capture_content=False` setting limits payloads written to the trace. The values returned to the application still contain the graph's normal output. Keep node names, tool names and run IDs free of private data.
