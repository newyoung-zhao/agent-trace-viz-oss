"""Exercise real OpenAI-compatible APIs across representative LangChain paths.

The retriever and error checks run locally. All other checks require provider
usage and compare it to the trace, one response per chat span. Credentials
and the base URL come from the environment. Keep generated traces private.

Usage:
    OPENAI_API_KEY=... OPENAI_BASE_URL=... ATV_MODEL=... \
      python scripts/verify_real_api.py --output-dir .artifacts/real-api
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.ai import add_ai_message_chunks
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import tool

from agent_trace_viz import TraceCollector
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.parser.models import Span, TraceRun


class MissingUsage(AssertionError):
    """The provider supplied no complete token pair for a response."""


def build_model(*, streaming: bool = False) -> Any:
    from langchain_openai import ChatOpenAI

    model = os.environ.get("ATV_MODEL", "gpt-4o-mini")
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "cache": False,
        "max_retries": 0,
        "timeout": 45,
        "max_tokens": 1024,
        "streaming": streaming,
    }
    if streaming:
        kwargs["stream_usage"] = True
    if os.environ.get("OPENAI_BASE_URL"):
        kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]
    return ChatOpenAI(**kwargs)


def trace_path(output_dir: Path, name: str) -> Path:
    output = output_dir / f"{name}.jsonl"
    output.unlink(missing_ok=True)
    return output


def assert_integrity(
    path: Path, *, expected_operations: set[str] | None = None, expect_error: bool = False
) -> TraceRun:
    trace = load_trace(path)
    assert trace.spans, f"{path.name}: no spans"
    ids = {span.span_id for span in trace.spans}
    assert len(ids) == len(trace.spans), f"{path.name}: duplicate span ids"
    for span in trace.spans:
        assert span.end_time_ns is not None, f"{span.span_id}: missing end time"
        assert span.duration_ms is not None and span.duration_ms >= 0
        assert span.status == ("error" if expect_error else "ok")
        assert span.parent_span_id is None or span.parent_span_id in ids
    if expected_operations:
        actual = {span.operation for span in trace.spans}
        assert expected_operations <= actual, f"missing operations: {expected_operations - actual}"
    return trace


def usage_from_response(response: Any) -> tuple[int | None, int | None]:
    metadata = getattr(response, "response_metadata", None) or {}
    usage = (
        metadata.get("token_usage")
        or metadata.get("usage")
        or getattr(response, "usage_metadata", None)
    )
    if not isinstance(usage, Mapping):
        return None, None
    return (
        usage.get("prompt_tokens", usage.get("input_tokens")),
        usage.get("completion_tokens", usage.get("output_tokens")),
    )


def assert_response_usage(response: Any, spans: list[Span]) -> Span:
    """Expect one specific request. Equal token counts do not identify a response."""
    expected_in, expected_out = usage_from_response(response)
    if expected_in is None or expected_out is None:
        raise MissingUsage()
    assert all(type(n) is int and n >= 0 for n in (expected_in, expected_out))
    chats = [s for s in spans if s.operation == "chat"]
    assert len(chats) == 1
    chat = chats[0]
    assert (chat.input_tokens, chat.output_tokens) == (expected_in, expected_out)
    return chat


def _assert_response(response: Any, spans: list[Span]) -> Span:
    chat = assert_response_usage(response, spans)
    assistant = chat.events[-1]
    assert assistant.name == "gen_ai.assistant.message"
    assert assistant.body["content"] == response.content
    metadata = getattr(response, "response_metadata", None) or {}
    for key, field in (("model_name", "model"), ("id", "id")):
        if metadata.get(key):
            assert chat.attributes[f"gen_ai.response.{field}"] == metadata[key]
    if metadata.get("finish_reason"):
        assert chat.attributes["gen_ai.response.finish_reasons"] == [metadata["finish_reason"]]
    return chat


def scenario_chat(output_dir: Path) -> TraceRun:
    path = trace_path(output_dir, "chat")
    collector = TraceCollector(path, run_id="verify_chat")
    response = build_model().invoke(
        [
            SystemMessage(content="Answer concisely."),
            HumanMessage(content="Name one benefit of local debugging."),
        ],
        config={"callbacks": [collector]},
    )
    trace = assert_integrity(path, expected_operations={"chat"})
    chat = _assert_response(response, trace.spans)
    assert {event.name for event in chat.events} >= {
        "gen_ai.system.message",
        "gen_ai.user.message",
        "gen_ai.assistant.message",
    }
    assert chat.attributes.get("gen_ai.response.finish_reasons")
    return trace


@tool
def get_weather(city: str) -> str:
    """Return deterministic public demo weather data for a city."""
    return json.dumps({"city": city, "temperature_c": 21, "condition": "clear"})


def _tool_call(response: Any) -> tuple[str, dict[str, Any], str]:
    parsed = getattr(response, "tool_calls", None) or []
    if parsed:
        assert len(parsed) == 1 and parsed[0].get("id")
        call = parsed[0]
        return str(call["name"]), dict(call.get("args") or {}), str(call["id"])
    raw = (getattr(response, "additional_kwargs", None) or {}).get("tool_calls") or []
    assert len(raw) == 1 and raw[0].get("id")
    function = raw[0].get("function") or {}
    arguments = function.get("arguments") or "{}"
    args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
    return str(function.get("name")), args, str(raw[0]["id"])


def _assert_tool_result(tool_span: Span, arguments: dict[str, Any], result: str) -> None:
    assert tool_span.tool_name == "get_weather"
    request, reply = tool_span.events
    assert request.name == "gen_ai.tool.input" and request.body == arguments
    assert reply.name == "gen_ai.tool.message" and reply.body["content"] == result
    assert json.loads(result)["city"] == arguments["city"]


def scenario_tool_loop(output_dir: Path) -> TraceRun:
    path = trace_path(output_dir, "tool_loop")
    collector = TraceCollector(path, run_id="verify_tool_loop")
    model = build_model()
    model_with_tools = model.bind_tools([get_weather])
    user = HumanMessage(content="Use get_weather for Beijing, then explain the result briefly.")
    first = model_with_tools.invoke([user], config={"callbacks": [collector]})
    tool_name, arguments, tool_call_id = _tool_call(first)
    assert tool_name == "get_weather"
    result = get_weather.invoke(arguments, config={"callbacks": [collector]})
    final = model_with_tools.invoke(
        [user, first, ToolMessage(content=str(result), tool_call_id=tool_call_id)],
        config={"callbacks": [collector]},
    )
    trace = assert_integrity(path, expected_operations={"chat", "execute_tool"})
    first_span, tool_span, final_span = trace.spans
    _assert_response(first, [first_span])
    _assert_response(final, [final_span])
    assert final.content and not final.tool_calls
    (call,) = first_span.events[-1].body["tool_calls"]
    assert (call["name"], call["id"]) == (tool_name, tool_call_id)
    recorded = call["arguments"]
    assert (json.loads(recorded) if isinstance(recorded, str) else recorded) == arguments
    _assert_tool_result(tool_span, arguments, result)
    feedback = final_span.events[-2]
    assert feedback.name == "gen_ai.tool.message"
    assert feedback.body["content"] == result and feedback.body["tool_call_id"] == tool_call_id
    return trace


def scenario_lcel(output_dir: Path) -> TraceRun:
    path = trace_path(output_dir, "lcel")
    collector = TraceCollector(path, run_id="verify_lcel")
    prompt = ChatPromptTemplate.from_messages(
        [("system", "Be concise."), ("human", "Summarize this in five words: {text}")]
    )
    chain = prompt | build_model() | {"message": RunnablePassthrough(), "text": StrOutputParser()}
    result = chain.invoke(
        {"text": "Local traces make agent failures easier to inspect."},
        config={"callbacks": [collector]},
    )
    trace = assert_integrity(path, expected_operations={"chain", "chat"})
    chat = _assert_response(result["message"], trace.spans)
    assert chat.parent_span_id is not None
    return trace


def scenario_batch(output_dir: Path) -> TraceRun:
    path = trace_path(output_dir, "batch")
    collector = TraceCollector(path, run_id="verify_batch")
    prompts = ["Reply only A.", "Reply only B.", "Reply only C."]
    responses = build_model().batch(
        prompts,
        config={"callbacks": [collector], "max_concurrency": 3},
    )
    trace = assert_integrity(path, expected_operations={"chat"})
    chats = [span for span in trace.spans if span.operation == "chat"]
    assert len(responses) == 3 and len(chats) == 3
    # The batch API returns input order, whereas JSONL is in completion order.
    for prompt, response in zip(prompts, responses, strict=True):
        matches = [
            chat
            for chat in chats
            if chat.events[0].name == "gen_ai.user.message"
            and chat.events[0].body["content"] == prompt
        ]
        _assert_response(response, matches)
    return trace


def scenario_stream(output_dir: Path) -> TraceRun:
    path = trace_path(output_dir, "stream")
    collector = TraceCollector(path, run_id="verify_stream")
    chunks = list(
        build_model(streaming=True).stream(
            "Explain local tracing in one sentence.",
            config={"callbacks": [collector]},
        )
    )
    assert chunks
    trace = assert_integrity(path, expected_operations={"chat"})
    response = add_ai_message_chunks(*chunks)
    chat = _assert_response(response, trace.spans)
    # Check the provider's last usage-bearing chunk independently. Merging
    # repeated cumulative counts can otherwise inflate both sides equally.
    usage_chunks = [c for c in chunks if usage_from_response(c) != (None, None)]
    if not usage_chunks:
        raise MissingUsage()
    assert_response_usage(usage_chunks[-1], [chat])
    assert chat.atv.get("streamed") is True
    assert chat.atv.get("stream_chunk_count") == len(chunks)
    return trace


class StaticRetriever(BaseRetriever):
    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        return [Document(page_content=f"Public documentation snippet for: {query}")]


def scenario_retriever(output_dir: Path) -> TraceRun:
    path = trace_path(output_dir, "retriever")
    collector = TraceCollector(path, run_id="verify_retriever")
    docs = StaticRetriever().invoke("local trace format", config={"callbacks": [collector]})
    assert len(docs) == 1
    trace = assert_integrity(path, expected_operations={"retrieval"})
    retrieval = next(span for span in trace.spans if span.operation == "retrieval")
    assert retrieval.attributes["atv.retrieval.document_count"] == 1
    return trace


@tool
def failing_tool(value: str) -> str:
    """Always fail to verify error callback finalization."""
    raise RuntimeError(f"intentional demo failure for {value}")


def scenario_error(output_dir: Path) -> TraceRun:
    path = trace_path(output_dir, "error")
    collector = TraceCollector(path, run_id="verify_error")
    try:
        failing_tool.invoke({"value": "test"}, config={"callbacks": [collector]})
    except RuntimeError:
        pass
    trace = assert_integrity(path, expected_operations={"execute_tool"}, expect_error=True)
    failed = next(span for span in trace.spans if span.operation == "execute_tool")
    assert failed.status == "error" and failed.error and failed.error["type"] == "RuntimeError"
    return trace


class GraphState(TypedDict):
    query: str
    answer: str


def scenario_langgraph(output_dir: Path) -> TraceRun:
    from langgraph.graph import END, START, StateGraph

    from agent_trace_viz.collectors.langgraph import LangGraphCollector

    path = trace_path(output_dir, "langgraph")
    collector = LangGraphCollector(path, run_id="verify_langgraph")
    model = build_model()
    responses = []

    def model_node(state: GraphState) -> GraphState:
        response = model.invoke(state["query"])
        responses.append(response)
        return {**state, "answer": str(response.content)}

    def tool_node(state: GraphState) -> GraphState:
        result = get_weather.invoke({"city": "Shanghai"})
        return {**state, "answer": str(result)}

    builder = StateGraph(GraphState)
    builder.add_node("model_node", model_node)
    builder.add_node("tool_node", tool_node)
    builder.add_edge(START, "model_node")
    builder.add_edge("model_node", "tool_node")
    builder.add_edge("tool_node", END)
    outputs = collector.collect(
        builder.compile(),
        {"query": "Give one short debugging tip.", "answer": ""},
    )
    assert set(outputs) == {"model_node", "tool_node"}
    trace = assert_integrity(
        path,
        expected_operations={"invoke_agent", "chain", "chat", "execute_tool"},
    )
    node_spans = [span for span in trace.spans if span.name in {"model_node", "tool_node"}]
    assert len(node_spans) == 2
    assert all((span.duration_ms or 0) > 0 for span in node_spans)
    assert all(span.parent_span_id is not None for span in node_spans)
    (response,) = responses
    chat = _assert_response(response, trace.spans)
    (tool_span,) = [s for s in trace.spans if s.operation == "execute_tool"]
    parents = {s.name: s.span_id for s in node_spans}
    assert chat.parent_span_id == parents["model_node"]
    assert tool_span.parent_span_id == parents["tool_node"]
    _assert_tool_result(tool_span, {"city": "Shanghai"}, outputs["tool_node"][0]["answer"])
    return trace


def scenario_async(output_dir: Path) -> TraceRun:
    path = trace_path(output_dir, "async")
    collector = TraceCollector(path, run_id="verify_async")

    async def run() -> Any:
        return await build_model().ainvoke(
            "Reply with the word ready.",
            config={"callbacks": [collector]},
        )

    response = asyncio.run(run())
    trace = assert_integrity(path, expected_operations={"chat"})
    _assert_response(response, trace.spans)
    return trace


SCENARIOS: dict[str, Callable[[Path], TraceRun]] = {
    "chat": scenario_chat,
    "tool_loop": scenario_tool_loop,
    "lcel": scenario_lcel,
    "batch": scenario_batch,
    "stream": scenario_stream,
    "retriever": scenario_retriever,
    "error": scenario_error,
    "langgraph": scenario_langgraph,
    "async": scenario_async,
}
LOCAL_SCENARIOS = {"retriever", "error"}


def _run_check(name: str, output_dir: Path) -> TraceRun:
    # Provider debug logs, warnings and exception messages can include request
    # bodies or connection details. Only our fixed-format status leaves here.
    previous_level = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            return SCENARIOS[name](output_dir)
    finally:
        logging.disable(previous_level)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".artifacts/real-api"),
        help="gitignored directory for generated traces",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        choices=sorted(SCENARIOS),
        help="scenario to run; repeat to select multiple (default: all)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help=(
            "seconds to wait between scenarios. Some OpenAI-compatible proxies "
            "rate-limit consecutive calls (a few return 404 instead of 429); "
            "spacing the scenarios out keeps the run faithful."
        ),
    )
    args = parser.parse_args()
    selected = args.scenario or list(SCENARIOS)
    if not __debug__:
        parser.error("run verification without Python optimization so checks are enabled")
    live_count = sum(name not in LOCAL_SCENARIOS for name in selected)
    if live_count and not os.environ.get("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is required for live scenarios")
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        parser.error("unable to create the trace directory")
    failures: list[str] = []
    for index, name in enumerate(selected):
        mode = "local" if name in LOCAL_SCENARIOS else "live"
        if index and args.delay > 0:
            time.sleep(args.delay)
        try:
            trace = _run_check(name, args.output_dir)
            tokens = sum(
                (span.input_tokens or 0) + (span.output_tokens or 0) for span in trace.spans
            )
            print(
                f"PASS {name:<10} mode={mode:<5} spans={trace.n_spans:<3} "
                f"tokens={tokens:<6} duration_ms={trace.total_duration_ms:.1f}"
            )
        except Exception as exc:  # noqa: BLE001 - continue to report every scenario
            failures.append(name)
            reason = "missing usage" if isinstance(exc, MissingUsage) else type(exc).__name__
            print(f"FAIL {name:<10} mode={mode:<5} reason={reason}", file=sys.stderr)
    if failures:
        print(f"failed scenarios: {', '.join(failures)}", file=sys.stderr)
        return 1
    print(f"all checks passed: live={live_count} local={len(selected) - live_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
