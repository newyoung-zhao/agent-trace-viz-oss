"""Example 01: LangChain collector (offline by default, no API key needed).

Runs a small chain (chat model -> weather tool) and writes a JSONL trace.
Use --real with OPENAI_API_KEY to opt into a real ChatOpenAI request.

Usage:
    python examples/01_langchain_hello.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from agent_trace_viz import TraceCollector


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    return f'{{"city": "{city}", "temp": 12, "desc": "晴"}}'


def _build_llm(real: bool):
    if real:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return FakeListChatModel(
        responses=[
            "Let me check the weather for you.",
            "北京今天 12°C，晴。",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="make a billable model call")
    args = parser.parse_args()
    if args.real and not os.environ.get("OPENAI_API_KEY"):
        parser.error("--real requires OPENAI_API_KEY")
    llm = _build_llm(args.real)
    output = Path(__file__).resolve().parent / "traces" / "01_langchain_hello.jsonl"
    if output.exists():
        output.unlink()
    collector = TraceCollector(output)

    def call_llm(query: str) -> str:
        return str(llm.invoke(query, config={"callbacks": [collector]}))

    def call_tool(_: str) -> str:
        return get_weather.invoke({"city": "北京"}, config={"callbacks": [collector]})

    chain = RunnableLambda(call_llm) | RunnableLambda(call_tool)
    result = chain.invoke("帮我查一下北京今天的天气", config={"callbacks": [collector]})
    print(f"result: {result}")
    print(f"trace written to {output}")

    from agent_trace_viz.parser.loader import load_trace

    trace = load_trace(output)
    print(
        f"run {trace.run_id}: {trace.n_spans} spans, "
        f"{trace.total_duration_ms:.1f} ms, ${trace.total_cost_usd:.6f}"
    )


if __name__ == "__main__":
    main()
