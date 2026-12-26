"""Synthetic recordings with the real LlamaIndex Core callback manager."""

from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.base.llms import types as llm_types
from llama_index.core.callbacks import CallbackManager, CBEventType, EventPayload
from llama_index.core.llms import ChatMessage, ChatResponse, MessageRole, MockLLM
from llama_index.core.tools import ToolOutput

from agent_trace_viz.collectors.llamaindex import LlamaIndexCollector
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.replay import ReplayError, input_turns

_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "06_llamaindex.py"


def test_mock_chat_completion_stream_and_retrieval(tmp_path: Path) -> None:
    collector = LlamaIndexCollector(tmp_path / "demo.jsonl", run_id="trip")
    manager = CallbackManager([collector])
    model = MockLLM(callback_manager=manager)
    with manager.as_trace("guide"), manager.event(CBEventType.QUERY):
        with manager.event(CBEventType.RETRIEVE, payload={EventPayload.QUERY_STR: "Oslo"}) as event:
            event.on_end(payload={EventPayload.NODES: ["private-marker"]})
        model.chat([ChatMessage(role=MessageRole.USER, content="Where is Oslo?")])
        list(model.stream_complete("Plan a walk."))
    assert collector.close_incomplete() == 0
    trace = load_trace(collector.output)
    assert trace.run_id == "trip" and len(trace.root_span_ids) == 1
    assert all(s.atv["framework"] == "llamaindex" and s.status == "ok" for s in trace.spans)
    assert all(
        s.parent_span_id == trace.root_span_ids[0] for s in trace.spans if s.operation != "chain"
    )
    chat = next(s for s in trace.spans if s.operation == "chat")
    assert [t.content for t in input_turns(chat)] == ["Where is Oslo?"]
    assert chat.events[-1].name == "gen_ai.assistant.message"
    assert chat.input_tokens is None and chat.cost_source == "unavailable"
    completions = [s for s in trace.spans if s.operation == "text_completion"]
    assert any(input_turns(s)[0].content == "Plan a walk." for s in completions)
    retrieval = next(s for s in trace.spans if s.operation == "retrieval")
    assert retrieval.attributes["atv.retrieval.document_count"] == 1
    assert retrieval.events[0].body["query"] == "Oslo"
    assert "private-marker" not in collector.output.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("raw", "extra"),
    [
        ({"usage": {"prompt_tokens": 80, "completion_tokens": 0}}, {}),
        (SimpleNamespace(usage=SimpleNamespace(input_tokens=80, output_tokens=0)), {}),
        ({"usage_metadata": {"prompt_token_count": 80, "candidates_token_count": 0}}, {}),
        (None, {"prompt_tokens": 80, "completion_tokens": 0}),
    ],
)
def test_model_usage_and_history_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: Any, extra: dict[str, int]
) -> None:
    monkeypatch.delenv("ATV_PRICING_FILE", raising=False)
    collector = LlamaIndexCollector(tmp_path / "usage.jsonl")
    manager = CallbackManager([collector])
    history = [
        ChatMessage(role=MessageRole.USER, content="Check Oslo."),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            additional_kwargs={
                "tool_calls": [
                    {"id": "c1", "function": {"name": "weather", "arguments": '{"city":"Oslo"}'}}
                ]
            },
        ),
        ChatMessage(
            role=MessageRole.TOOL, content="Rain", additional_kwargs={"tool_call_id": "c1"}
        ),
        ChatMessage(role=MessageRole.USER, content="What should I pack?"),
    ]
    answer = ChatResponse(
        message=ChatMessage(role=MessageRole.ASSISTANT, content="Raincoat"),
        raw=raw,
        additional_kwargs=extra,
    )
    with manager.event(
        CBEventType.LLM,
        payload={
            EventPayload.MESSAGES: history,
            EventPayload.SERIALIZED: {"model": "gpt-4o-mini", "ignored": "private-marker"},
        },
    ) as event:
        event.on_end(payload={EventPayload.RESPONSE: answer})
    [span] = load_trace(collector.output).spans
    assert span.atv["input_message_count"] == 4
    assert [turn.role for turn in input_turns(span)] == ["user", "assistant", "tool", "user"]
    assert span.events[1].body["tool_calls"][0]["name"] == "weather"
    assert span.events[2].body["tool_call_id"] == "c1"
    assert span.events[-1].body["content"] == "Raincoat"
    assert (span.input_tokens, span.output_tokens) == (80, 0)
    assert span.cost_source == "computed" and span.cost_usd == pytest.approx(0.000012)
    assert "private-marker" not in collector.output.read_text(encoding="utf-8")


def test_assistant_tool_call_without_text(tmp_path: Path) -> None:
    collector = LlamaIndexCollector(tmp_path / "assistant.jsonl")
    manager = CallbackManager([collector])
    block = getattr(llm_types, "ToolCallBlock", None)
    call = {"id": "c1", "name": "weather", "arguments": {"city": "Oslo"}}
    if block is None:
        answer = ChatMessage(role=MessageRole.ASSISTANT, additional_kwargs={"tool_calls": [call]})
    else:
        answer = ChatMessage(
            role=MessageRole.ASSISTANT,
            blocks=[block(tool_call_id="c1", tool_name="weather", tool_kwargs={"city": "Oslo"})],
        )
    request = ChatMessage(role=MessageRole.USER, content="Check the forecast.")
    with manager.event(CBEventType.LLM, payload={EventPayload.MESSAGES: [request]}) as event:
        event.on_end(payload={EventPayload.RESPONSE: ChatResponse(message=answer)})
    [span] = load_trace(collector.output).spans
    assert span.events[-1].body["tool_calls"] == [call]
    assert [turn.content for turn in input_turns(span)] == ["Check the forecast."]


def test_metadata_only_never_writes_payloads_or_error_messages(tmp_path: Path) -> None:
    collector = LlamaIndexCollector(tmp_path / "meta.jsonl", capture_content=False)
    manager = CallbackManager([collector])
    hidden = "private-marker"
    with (
        manager.as_trace(hidden),
        manager.event(CBEventType.QUERY, payload={EventPayload.QUERY_STR: hidden}, event_id=hidden),
    ):
        with manager.event(
            CBEventType.LLM,
            payload={
                EventPayload.MESSAGES: [ChatMessage(role=MessageRole.USER, content=hidden)],
                EventPayload.SERIALIZED: {"model": "offline-demo", "system_prompt": hidden},
            },
        ) as event:
            event.on_end(
                payload={
                    EventPayload.RESPONSE: ChatResponse(
                        message=ChatMessage(role=MessageRole.ASSISTANT, content=hidden),
                        raw={"usage": {"input_tokens": 12, "output_tokens": 2}, "other": hidden},
                    )
                }
            )
        with manager.event(
            CBEventType.FUNCTION_CALL,
            payload={
                EventPayload.TOOL: SimpleNamespace(name="weather", description=hidden),
                EventPayload.FUNCTION_CALL: {hidden: hidden},
            },
        ) as event:
            event.on_end(
                payload={
                    EventPayload.FUNCTION_OUTPUT: ToolOutput(
                        content=hidden,
                        tool_name="weather",
                        raw_input={},
                        raw_output=hidden,
                        is_error=True,
                    )
                }
            )
        with pytest.raises(ValueError), manager.event(CBEventType.RETRIEVE):
            raise ValueError(hidden)
    assert hidden not in collector.output.read_text(encoding="utf-8")
    trace = load_trace(collector.output)
    assert all(not s.events and s.atv["content_capture"] == "disabled" for s in trace.spans)
    chat = next(s for s in trace.spans if s.operation == "chat")
    assert chat.model == "offline-demo" and (chat.input_tokens, chat.output_tokens) == (12, 2)
    with pytest.raises(ReplayError, match="content_disabled"):
        input_turns(chat)
    errors = [s.error for s in trace.spans if s.status == "error"]
    assert errors == [{"type": "ToolError"}, {"type": "ValueError"}]


def test_exceptions_and_incomplete_calls_are_closed_once(tmp_path: Path) -> None:
    collector = LlamaIndexCollector(tmp_path / "error.jsonl")
    callbacks = CallbackManager([collector])
    with pytest.raises(ValueError), callbacks.event(CBEventType.RETRIEVE):
        raise ValueError("synthetic timeout")
    event_id = callbacks.on_event_start(CBEventType.LLM, payload={EventPayload.PROMPT: "hello"})
    assert collector.close_incomplete() == 1
    callbacks.on_event_end(CBEventType.LLM, event_id=event_id)
    assert collector.close_incomplete() == 0
    retrieval, incomplete = load_trace(collector.output).spans
    assert retrieval.error == {"type": "ValueError", "message": "synthetic timeout"}
    assert incomplete.error == {"type": "IncompleteSpan"}
    assert retrieval.status == incomplete.status == "error"


def test_example_runs_without_a_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "trip.jsonl"
    monkeypatch.setattr(sys, "argv", [str(_EXAMPLE), "--output", str(output)])
    runpy.run_path(str(_EXAMPLE), run_name="__main__")
    trace = load_trace(output)
    assert trace.n_spans == 3
    tool = next(s for s in trace.spans if s.operation == "execute_tool")
    assert tool.tool_name == "forecast" and tool.events[0].body == {"city": "Oslo"}
    assert tool.events[-1].body["content"] == "Rain in Oslo."
    chat = next(s for s in trace.spans if s.operation == "chat")
    assert (chat.input_tokens, chat.output_tokens) == (24, 5)
    assert chat.cost_source == "unavailable"
    assert [turn.role for turn in input_turns(chat)] == ["system", "user"]


def test_example_skips_missing_extra(tmp_path: Path) -> None:
    output = tmp_path / "skipped.jsonl"
    # Ignore installed extras in this interpreter only.
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(_EXAMPLE), "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert ".[llamaindex]" in result.stdout
    assert not output.exists()
