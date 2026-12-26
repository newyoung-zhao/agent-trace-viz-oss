"""Example 04: buggy-loop trace generator (offline, deterministic).

Writes examples/traces/buggy_loop.jsonl — a fictional run that demonstrates
anti-pattern detection: the agent calls the same weather tool three times with
identical arguments, then keeps going. Everything is mocked; no API key or
network is required. Open it with ``agent-trace-viz analyze`` or the web UI to
see the ``excessive_repeat`` issue.
"""

from __future__ import annotations

import time
from pathlib import Path

from agent_trace_viz import ManualCollector


def main() -> None:
    output = Path(__file__).resolve().parent / "traces" / "buggy_loop.jsonl"
    if output.exists():
        output.unlink()
    collector = ManualCollector(output, run_id="buggy_loop_demo")

    def chat(name: str, content: str, parent: str) -> None:
        with collector.span(
            name=name, operation="chat", model="gpt-4o-mini", provider="openai",
            parent_span_id=parent,
        ) as s:
            s.add_message("user", content)
            s.set_tokens(120, 40)
            time.sleep(0.01)

    with collector.span(
        "weather_agent", operation="invoke_agent",
        attributes={"gen_ai.agent.name": "weather_agent"},
    ) as root:
        chat("chat gpt-4o-mini", "帮我查一下北京天气", parent=root.span_id)
        for i in range(1, 4):
            with collector.span(
                f"execute_tool get_weather_{i}",
                operation="execute_tool",
                attributes={
                    "gen_ai.tool.name": "get_weather",
                    "gen_ai.tool.call.id": f"call_loop_{i}",
                },
                parent_span_id=root.span_id,
            ) as tool_span:
                tool_span.add_tool_input({"city": "北京"})
                tool_span.add_message(
                    "tool", '{"city": "北京", "temp": 18, "desc": "多云", "humidity": 40}'
                )
                time.sleep(0.005)
        chat("chat gpt-4o-mini", "继续查北京天气", parent=root.span_id)


if __name__ == "__main__":
    main()
