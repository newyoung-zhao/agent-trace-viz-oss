"""Example 02: LangGraph collector (offline, no API key needed).

Runs a small two-node StateGraph (chat -> weather tool) with LangGraph's
native callback propagation for accurately timed graph and node spans.

Usage:
    python examples/02_langgraph_agent.py
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from agent_trace_viz.collectors.langgraph import LangGraphCollector


class AgentState(TypedDict):
    query: str
    answer: str


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    return f'{{"city": "{city}", "temp": 12, "desc": "晴"}}'


def main() -> None:
    llm = FakeListChatModel(responses=["北京今天 12°C，晴。"])
    output = Path(__file__).resolve().parent / "traces" / "02_langgraph.jsonl"
    if output.exists():
        output.unlink()
    collector = LangGraphCollector(output)

    def call_llm(state: AgentState) -> AgentState:
        return {
            **state,
            "answer": str(llm.invoke(state["query"])),
        }

    def fetch_weather(state: AgentState) -> AgentState:
        return {
            **state,
            "answer": get_weather.invoke({"city": "北京"}),
        }

    graph = StateGraph(AgentState)
    graph.add_node("call_llm", call_llm)
    graph.add_node("fetch_weather", fetch_weather)
    graph.add_edge(START, "call_llm")
    graph.add_edge("call_llm", "fetch_weather")
    graph.add_edge("fetch_weather", END)
    compiled = graph.compile()

    outputs = collector.collect(compiled, {"query": "北京今天天气怎么样", "answer": ""})
    print(f"node outputs: {list(outputs.keys())}")
    print(f"trace written to {output}")

    from agent_trace_viz.parser.loader import load_trace

    trace = load_trace(output)
    print(
        f"run {trace.run_id}: {trace.n_spans} spans ({sorted({s.operation for s in trace.spans})})"
    )


if __name__ == "__main__":
    main()
