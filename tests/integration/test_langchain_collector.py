"""LangChain collector integration tests (offline fake models)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

pytest.importorskip("langchain_core")

from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from agent_trace_viz import TraceCollector
from agent_trace_viz.parser.loader import load_trace


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    return f'{{"city": "{city}", "temp": 12, "desc": "晴"}}'


def test_langchain_collector_full_chain(tmp_path: Path) -> None:
    out = tmp_path / "chain.jsonl"
    collector = TraceCollector(out, run_id="lc_run")
    llm = FakeListChatModel(responses=["北京今天 12°C，晴。"])

    def call_llm(q: str) -> str:
        return str(llm.invoke(q, config={"callbacks": [collector]}))

    def call_tool(_: str) -> str:
        return get_weather.invoke({"city": "北京"}, config={"callbacks": [collector]})

    chain = RunnableLambda(call_llm) | RunnableLambda(call_tool)
    chain.invoke("北京天气", config={"callbacks": [collector]})

    trace = load_trace(out)
    assert trace.run_id == "lc_run"
    ops = {s.operation for s in trace.spans}
    assert ops == {"chat", "chain", "execute_tool"}
    chat = next(s for s in trace.spans if s.operation == "chat")
    # fake model reports no usage -> cost unavailable, not crash
    assert chat.atv["cost_source"] == "unavailable"
    assert chat.status == "ok"
    assert chat.end_time_ns is not None
    # tool span captured structured inputs
    tool_span = next(s for s in trace.spans if s.operation == "execute_tool")
    assert tool_span.attributes["gen_ai.tool.name"] == "get_weather"


def test_langchain_collector_closes_span_on_error(tmp_path: Path) -> None:
    out = tmp_path / "error.jsonl"
    collector = TraceCollector(out)

    def boom(q: str) -> str:
        raise ValueError("boom")

    chain = RunnableLambda(boom)
    try:
        chain.invoke("x", config={"callbacks": [collector]})
    except ValueError:
        pass

    trace = load_trace(out)
    assert len(trace.spans) >= 1
    span = trace.spans[0]
    assert span.status == "error"
    assert span.end_time_ns is not None
    assert span.error == {"type": "ValueError", "message": "boom"}


def test_missing_usage_is_unavailable(tmp_path: Path) -> None:
    out = tmp_path / "usage.jsonl"
    collector = TraceCollector(out, run_id="usage_run")
    llm = FakeListChatModel(responses=["ok"])
    llm.invoke("hi", config={"callbacks": [collector]})

    span = load_trace(out).spans[0]
    attrs = span.attributes
    # fake model: no usage -> no token attrs, loader marks unavailable
    assert "gen_ai.usage.input_tokens" not in attrs
    assert attrs.get("gen_ai.request.model") in ("unknown", "FakeListChatModel")


def test_message_event_normalizes_raw_openai_tool_calls() -> None:
    """Some OpenAI-compatible proxies put tool_calls in additional_kwargs (raw format)."""
    collector = TraceCollector("unused.jsonl")
    # AIMessage() would auto-parse additional_kwargs into .tool_calls; use a plain
    # namespace to force the raw additional_kwargs fallback path.
    msg = SimpleNamespace(
        type="ai",
        content="",
        tool_calls=None,
        tool_call_id=None,
        additional_kwargs={
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "北京"}'},
                }
            ]
        },
    )
    event = collector._message_event(msg)
    assert event["body"]["tool_calls"] == [
        {"id": "call_1", "name": "get_weather", "arguments": '{"city": "北京"}'}
    ]


def test_message_event_parsed_tool_calls() -> None:
    """LangChain-parsed format (message.tool_calls with args dict) still works."""
    collector = TraceCollector("unused.jsonl")
    msg = AIMessage(
        content="",
        tool_calls=[{"id": "call_1", "name": "get_weather", "args": {"city": "北京"}}],
    )
    event = collector._message_event(msg)
    assert event["body"]["tool_calls"] == [
        {"id": "call_1", "name": "get_weather", "arguments": {"city": "北京"}}
    ]


def test_collector_serializes_objects_and_can_disable_content(tmp_path: Path) -> None:
    out = tmp_path / "private.jsonl"
    collector = TraceCollector(out, run_id="private_run", capture_content=False)
    callback_run = uuid4()
    collector.on_chain_start(
        None,
        {"messages": [HumanMessage(content="private prompt")]},
        run_id=callback_run,
        name="private_chain",
    )
    collector.on_chain_end(
        {"documents": [Document(page_content="private result")]},
        run_id=callback_run,
    )
    raw = out.read_text(encoding="utf-8")
    assert "private prompt" not in raw
    assert "private result" not in raw
    span = load_trace(out).spans[0]
    assert span.atv["content_capture"] == "disabled"


def test_usage_falls_back_to_message_response_metadata(tmp_path: Path) -> None:
    out = tmp_path / "response_metadata.jsonl"
    collector = TraceCollector(out, run_id="metadata_run")
    callback_run = uuid4()
    collector.on_chat_model_start(
        {"id": ["langchain", "ChatModel"], "kwargs": {"model": "custom-model"}},
        [[HumanMessage(content="hello")]],
        run_id=callback_run,
        metadata={"ls_provider": "custom-provider"},
    )
    message = AIMessage(
        content="hi",
        response_metadata={
            "model_name": "custom-model-v2",
            "id": "response_1",
            "finish_reason": "stop",
            "token_usage": {"prompt_tokens": 11, "completion_tokens": 7},
        },
    )
    collector.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=message)]], llm_output=None),
        run_id=callback_run,
    )
    span = load_trace(out).spans[0]
    assert span.input_tokens == 11 and span.output_tokens == 7
    assert span.attributes["gen_ai.response.model"] == "custom-model-v2"
    assert span.attributes["gen_ai.response.id"] == "response_1"
    assert span.attributes["gen_ai.response.finish_reasons"] == ["stop"]
    assert span.atv["cost_source"] == "unavailable"
    assert span.atv["cost_reason"] == "unknown_model"


def test_tool_and_retriever_guard_missing_serialized(tmp_path: Path) -> None:
    out = tmp_path / "adapters.jsonl"
    collector = TraceCollector(out, run_id="adapter_run")
    tool_run = uuid4()
    collector.on_tool_start(None, "value", run_id=tool_run)
    collector.on_tool_end(Document(page_content="tool result"), run_id=tool_run)
    retriever_run = uuid4()
    collector.on_retriever_start(None, "query", run_id=retriever_run)
    collector.on_retriever_end([Document(page_content="doc")], run_id=retriever_run)
    trace = load_trace(out)
    assert {span.operation for span in trace.spans} == {"execute_tool", "retrieval"}
    retrieval = next(span for span in trace.spans if span.operation == "retrieval")
    assert retrieval.attributes["atv.retrieval.document_count"] == 1


def test_close_incomplete_marks_pending_span(tmp_path: Path) -> None:
    out = tmp_path / "incomplete.jsonl"
    collector = TraceCollector(out, run_id="incomplete_run")
    callback_run = uuid4()
    collector.on_chain_start(None, {"input": "x"}, run_id=callback_run)
    assert collector.close_incomplete("test shutdown") == 1
    span = load_trace(out).spans[0]
    assert span.status == "error"
    assert span.error == {"type": "IncompleteSpan", "message": "test shutdown"}


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ({"token_usage": {"prompt_tokens": 4, "completion_tokens": 7}}, (4, 7)),
        ({"usage": {"input_tokens": 5, "output_tokens": 9}}, (5, 9)),
        ({"token_usage": {}, "usage": {"input_tokens": 6, "output_tokens": 0}}, (6, 0)),
        ({"token_usage": {"prompt_tokens": 0, "completion_tokens": None}}, (0, 2)),
        ({"token_usage": {"prompt_tokens": True, "completion_tokens": float("inf")}}, (8, 2)),
    ],
)
def test_usage_priority_and_partial_data(
    tmp_path: Path, output: dict, expected: tuple[int, int]
) -> None:
    out = tmp_path / "usage.jsonl"
    collector = TraceCollector(out)
    run = uuid4()
    collector.on_chat_model_start(None, [[]], run_id=run)
    message = AIMessage(
        content="hello", usage_metadata={"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}
    )
    response = LLMResult(generations=[[ChatGeneration(message=message)]], llm_output=output)
    collector.on_llm_end(response, run_id=run)
    span = load_trace(out).spans[0]
    assert (span.input_tokens, span.output_tokens) == expected


@pytest.mark.parametrize("mode", ["disabled", "redact", "failure"])
def test_capture_policy_applies_to_payloads_metadata_and_failures(
    tmp_path: Path, mode: str
) -> None:
    out = tmp_path / "policy.jsonl"
    private = "private-weather-query"

    def process(value: object) -> str:
        if mode == "disabled":
            pytest.fail("disabled capture must not access the processor")
        if mode == "failure":
            raise ValueError(private)
        return "[removed]"

    collector = TraceCollector(out, capture_content=mode != "disabled", content_processor=process)
    root, tool_run, chat, retrieval = (uuid4() for _ in range(4))
    state: dict[str, object] = {private: private}
    state["cycle"] = state
    collector.on_chain_start(None, state, run_id=root, metadata=state, tags=[private])
    collector.on_custom_event(private, state, run_id=root)
    outcome = SimpleNamespace(failed=True, exception=lambda: ValueError(private))
    collector.on_retry(SimpleNamespace(attempt_number=1, outcome=outcome), run_id=root)
    collector.on_tool_start(
        {"name": "weather", "description": private},
        private,
        inputs=state,
        run_id=tool_run,
        parent_run_id=root,
    )
    collector.on_tool_error(RuntimeError(private), run_id=tool_run)
    collector.on_tool_end(private, run_id=tool_run)  # late duplicate callback
    collector.on_retriever_start(None, private, run_id=retrieval, parent_run_id=root)
    collector.on_retriever_error(ValueError(private), run_id=retrieval)
    collector.on_chat_model_start(
        None,
        [[HumanMessage(content=private, name=private, id=private)]],
        run_id=chat,
        parent_run_id=root,
        metadata={"ls_model_name": "gpt-4o-mini", "request": private},
    )
    partial = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(
            content=private,
            tool_calls=[{"id": private, "name": "weather", "args": {"city": private}}],
        ))]],
        llm_output={
            "id": private,
            "token_usage": {"prompt_tokens": 5, "completion_tokens": 3, "extra": private},
        },
    )
    collector.on_llm_error(ValueError(private), run_id=chat, response=partial)
    assert collector.close_incomplete(private) == 1
    assert collector.close_incomplete() == 0
    assert not collector._spans
    raw = out.read_text(encoding="utf-8")
    assert private not in raw
    if mode == "failure":
        assert "[content processor failed: ValueError]" in raw
    spans = load_trace(out).spans
    assert len(spans) == 4
    assert all(span.status == "error" and span.end_time_ns for span in spans)
    chat_span = next(span for span in spans if span.operation == "chat")
    assert chat_span.model == "gpt-4o-mini"
    assert (chat_span.input_tokens, chat_span.output_tokens) == (5, 3)
    assert chat_span.cost_source == "computed"
    assert chat_span.error and chat_span.error["type"] == "ValueError"
    assert chat_span.parent_span_id == next(s.span_id for s in spans if s.operation == "chain")


def test_tool_message_records_content_without_artifact(tmp_path: Path) -> None:
    out = tmp_path / "tool.jsonl"
    collector = TraceCollector(out)
    run = uuid4()
    collector.on_tool_start({"name": "weather"}, "city", run_id=run)
    collector.on_tool_end(
        ToolMessage(content="sunny", tool_call_id="weather_1", artifact="private document"),
        run_id=run,
    )
    result = load_trace(out).spans[0].events[-1]
    assert result.name == "gen_ai.tool.message"
    assert result.body["content"] == "sunny"
    assert result.body["tool_call_id"] == "weather_1"
    assert "private document" not in out.read_text(encoding="utf-8")


def test_legacy_events_attach_to_current_executor(tmp_path: Path) -> None:
    out = tmp_path / "agent.jsonl"
    collector = TraceCollector(out)
    run = uuid4()
    collector.on_chain_start({"name": "AgentExecutor"}, {}, run_id=run)
    collector.on_agent_action(AgentAction("weather", "Paris", ""), run_id=run)
    collector.on_agent_finish(AgentFinish({"answer": "sunny"}, ""), run_id=run)
    collector.on_chain_end({}, run_id=run)
    events = load_trace(out).spans[0].events
    assert [event.name for event in events] == [
        "gen_ai.agent.input",
        "gen_ai.agent.action",
        "gen_ai.agent.finish",
        "gen_ai.agent.output",
    ]


def test_streamed_chat_has_one_complete_assistant_event(tmp_path: Path) -> None:
    path = tmp_path / "stream.jsonl"
    collector = TraceCollector(path)
    model = FakeListChatModel(responses=["北京有晴天。"])
    chunks = list(model.stream("天气如何？", config={"callbacks": [collector]}))
    span = load_trace(path).spans[0]
    assert [event.name for event in span.events] == [
        "gen_ai.user.message", "gen_ai.assistant.message",
    ]
    assert span.events[-1].body["role"] == "assistant"
    assert span.events[-1].body["content"] == "".join(str(c.content) for c in chunks)
    assert span.atv["stream_chunk_count"] >= 1


def test_replay_recognizes_multiturn_chat_input_boundary(tmp_path: Path) -> None:
    from agent_trace_viz.replay import input_turns

    path = tmp_path / "chat.jsonl"
    collector = TraceCollector(path)
    model = FakeListChatModel(responses=["Take a raincoat."])
    model.invoke(
        [HumanMessage("Forecast?"), AIMessage("Rain."), HumanMessage("What should I pack?")],
        config={"callbacks": [collector]},
    )
    span = load_trace(path).spans[0]
    assert span.atv["input_message_count"] == 3
    assert [t.content for t in input_turns(span)] == [
        "Forecast?", "Rain.", "What should I pack?",
    ]
