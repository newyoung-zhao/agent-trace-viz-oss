"""LangGraph native callback propagation tests."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.graph import END, START, StateGraph

from agent_trace_viz.collectors.langgraph import LangGraphCollector
from agent_trace_viz.parser.loader import load_trace


class State(TypedDict):
    prompt: str
    answer: str


def _graph():
    model = FakeListChatModel(responses=["done"])

    def first(state: State) -> State:
        response = model.invoke(state["prompt"])
        return {**state, "answer": str(response.content)}

    def second(state: State) -> State:
        return {**state, "answer": state["answer"].upper()}

    builder = StateGraph(State)
    builder.add_node("first", first)
    builder.add_node("second", second)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    return builder.compile()


def test_langgraph_uses_native_timed_node_spans(tmp_path: Path) -> None:
    output = tmp_path / "graph.jsonl"
    collector = LangGraphCollector(output, run_id="graph_run")
    updates = collector.collect(_graph(), {"prompt": "hello", "answer": ""})
    assert set(updates) == {"first", "second"}

    trace = load_trace(output)
    roots = [span for span in trace.spans if span.parent_span_id is None]
    assert len(roots) == 1
    assert roots[0].operation == "invoke_agent"
    assert roots[0].atv["framework"] == "langgraph"
    nodes = [span for span in trace.spans if span.name in {"first", "second"}]
    assert len(nodes) == 2
    assert all(span.parent_span_id == roots[0].span_id for span in nodes)
    assert all((span.duration_ms or 0) > 0 for span in nodes)
    assert not any(span.name.startswith("node:") for span in trace.spans)


@pytest.mark.asyncio
async def test_graph_processor_only_changes_recorded_data(tmp_path: Path) -> None:
    output = tmp_path / "redacted.jsonl"
    collector = LangGraphCollector(output, content_processor=lambda value: None)
    updates = await collector.acollect(_graph(), {"prompt": "private request", "answer": ""})
    assert updates["second"][-1]["answer"] == "DONE"
    raw = output.read_text(encoding="utf-8")
    assert "private request" not in raw and "DONE" not in raw
    assert all(span.status == "ok" for span in load_trace(output).spans)
