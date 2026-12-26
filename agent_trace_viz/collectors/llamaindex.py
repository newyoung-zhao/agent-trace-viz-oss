"""Optional LlamaIndex Core callback adapter for local JSONL recordings."""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from agent_trace_viz.collectors.base import BaseCollector, to_jsonable
from agent_trace_viz.parser.models import Operation, Span, SpanEvent

try:
    from llama_index.core.callbacks import CBEventType, EventPayload
    from llama_index.core.callbacks.base_handler import BaseCallbackHandler
except ModuleNotFoundError as exc:
    if exc.name not in {"llama_index", "llama_index.core"}:
        raise
    raise ModuleNotFoundError(
        "Install 'agent-trace-viz[llamaindex]' to use LlamaIndexCollector.", name=exc.name
    ) from exc


_OPERATIONS: dict[CBEventType, Operation] = {
    CBEventType.AGENT_STEP: "invoke_agent",
    CBEventType.RETRIEVE: "retrieval",
    CBEventType.FUNCTION_CALL: "execute_tool",
    CBEventType.EMBEDDING: "embeddings",
}
_ROLES = {"developer": "system", "function": "tool", "model": "assistant", "chatbot": "assistant"}


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _usage(span: Span, response: Any) -> None:
    """Read only reported counts. A missing count must stay distinct from zero."""
    raw = _field(response, "raw")
    model = _field(raw, "model")
    if isinstance(model, str) and model:
        span.attributes["gen_ai.response.model"] = model
    for source in (
        _field(raw, "usage"),
        _field(raw, "usage_metadata"),
        _field(response, "additional_kwargs"),
    ):
        for key, aliases in (
            ("input_tokens", ("prompt_tokens", "input_tokens", "prompt_token_count")),
            ("output_tokens", ("completion_tokens", "output_tokens", "candidates_token_count")),
        ):
            for alias in aliases:
                value = _field(source, alias)
                if type(value) is int and 0 <= value < 2**63:
                    span.attributes.setdefault(f"gen_ai.usage.{key}", value)
                    break


def _message(message: Any, timestamp: int) -> SpanEvent:
    role = _field(message, "role")
    role = getattr(role, "value", role)
    role = _ROLES.get(role, role) if isinstance(role, str) else "unknown"
    if role not in {"system", "user", "assistant", "tool"}:
        role = "unknown"
    content = _field(message, "content")
    # Keep text, but neither store media nor allow replay to silently drop it.
    blocks = _field(message, "blocks") or []
    if any(_field(block, "block_type") not in {"text", "cache", "tool_call"} for block in blocks):
        content = [{"type": "text", "text": content}, {"type": "omitted"}]
    body = {"role": role, "content": content}
    extra = _field(message, "additional_kwargs")
    tool_id = _field(extra, "tool_call_id")
    if role == "tool" and isinstance(tool_id, str):
        body["tool_call_id"] = tool_id
    # Recent Core releases expose ToolCallBlock. Older integrations put
    # provider-specific calls in additional_kwargs instead.
    calls = [
        {
            "id": _field(block, "tool_call_id"),
            "name": _field(block, "tool_name"),
            "arguments": _field(block, "tool_kwargs"),
        }
        for block in blocks
        if _field(block, "block_type") == "tool_call"
    ]
    legacy = _field(extra, "tool_calls")
    for call in legacy if not calls and isinstance(legacy, (list, tuple)) else ():
        function = _field(call, "function") or call
        name = _field(function, "name")
        if isinstance(name, str):
            calls.append(
                {"id": _field(call, "id"), "name": name, "arguments": _field(function, "arguments")}
            )
    if calls:
        body["tool_calls"] = calls
    return SpanEvent(name=f"gen_ai.{role}.message", timestamp_ns=timestamp, body=to_jsonable(body))


class LlamaIndexCollector(BaseCallbackHandler, BaseCollector):
    """Record callbacks from one LlamaIndex run. Use a fresh output file per run."""

    def __init__(
        self, output: str | Path, run_id: str | None = None, *, capture_content: bool = True
    ) -> None:
        BaseCallbackHandler.__init__(self, event_starts_to_ignore=[], event_ends_to_ignore=[])
        BaseCollector.__init__(self, output, run_id)
        self.capture_content = capture_content
        self._trace_id = uuid4().hex
        self._active: dict[str, Span] = {}
        self._lock = RLock()

    def start_trace(self, trace_id: str | None = None) -> None:
        """A collector owns one run even across nested LlamaIndex trace contexts."""

    def end_trace(
        self, trace_id: str | None = None, trace_map: dict[str, list[str]] | None = None
    ) -> None:
        """Streaming generators may still be active when a trace context exits."""

    def on_event_start(
        self,
        event_type: CBEventType,
        payload: dict[str, Any] | None = None,
        event_id: str = "",
        parent_id: str = "",
        **kwargs: Any,
    ) -> str:
        data = payload or {}
        event_id = event_id or uuid4().hex
        operation = _OPERATIONS.get(event_type, "chain")
        if event_type == CBEventType.LLM:
            operation = "chat" if EventPayload.MESSAGES in data else "text_completion"
        elif event_type == CBEventType.EXCEPTION:
            operation = "unknown"
        attrs: dict[str, Any] = {"gen_ai.operation.name": operation}
        name = event_type.value
        if event_type in {CBEventType.LLM, CBEventType.EMBEDDING}:
            source = data.get(EventPayload.SERIALIZED)
            model = (
                data.get(EventPayload.MODEL_NAME)
                or _field(source, "model")
                or _field(source, "model_name")
            )
            if isinstance(model, str) and model:
                attrs["gen_ai.request.model"] = model
            name = f"{operation} {model}" if "gen_ai.request.model" in attrs else operation
        elif event_type == CBEventType.FUNCTION_CALL:
            tool = data.get(EventPayload.TOOL)
            tool_name = tool if isinstance(tool, str) else _field(tool, "name")
            if isinstance(tool_name, str) and tool_name:
                name = tool_name
                attrs["gen_ai.tool.name"] = name
        with self._lock:
            parent = self._active.get(parent_id)
            span = Span(
                run_id=self.run_id,
                trace_id=self._trace_id,
                span_id=uuid4().hex[:16],
                parent_span_id=parent.span_id if parent else None,
                start_time_ns=time.time_ns(),
                operation=operation,
                name=name,
                attributes=attrs,
                atv={
                    "framework": "llamaindex",
                    "framework_span_type": event_type.value,
                    "content_capture": "full" if self.capture_content else "disabled",
                },
            )
            if self.capture_content:
                self._inputs(span, data)
            self._active[event_id] = span
            # CallbackManager.as_trace emits standalone exceptions without an end callback.
            if event_type == CBEventType.EXCEPTION:
                self.on_event_end(event_type, data, event_id)
        return event_id

    @staticmethod
    def _inputs(span: Span, data: dict[str, Any]) -> None:
        start = span.start_time_ns
        if span.operation == "chat":
            messages = data.get(EventPayload.MESSAGES) or []
            span.events.extend(_message(message, start) for message in messages)
        elif span.operation == "text_completion" and EventPayload.PROMPT in data:
            span.events.append(
                _message({"role": "user", "content": data[EventPayload.PROMPT]}, start)
            )
        elif span.operation == "execute_tool" and EventPayload.FUNCTION_CALL in data:
            args = to_jsonable(data[EventPayload.FUNCTION_CALL])
            span.events.append(
                SpanEvent(
                    name="gen_ai.tool.input",
                    timestamp_ns=start,
                    body=args if isinstance(args, dict) else {"input_str": args},
                )
            )
        elif EventPayload.QUERY_STR in data:
            name = "retrieval.query" if span.operation == "retrieval" else "agent.input"
            span.events.append(
                SpanEvent(
                    name=f"gen_ai.{name}",
                    timestamp_ns=start,
                    body={"query": to_jsonable(data[EventPayload.QUERY_STR])},
                )
            )
        if span.operation in {"chat", "text_completion"}:
            span.atv["input_message_count"] = len(span.events)

    def on_event_end(
        self,
        event_type: CBEventType,
        payload: dict[str, Any] | None = None,
        event_id: str = "",
        **kwargs: Any,
    ) -> None:
        with self._lock:
            span = self._active.pop(event_id, None)
            if span is None:
                return
            data = payload or {}
            end = max(span.start_time_ns, time.time_ns())
            error = data.get(EventPayload.EXCEPTION)
            if error is not None:
                span.error = {"type": type(error).__name__}
                if self.capture_content:
                    span.error["message"] = str(error)
            if span.operation in {"chat", "text_completion"}:
                response = data.get(EventPayload.RESPONSE, data.get(EventPayload.COMPLETION))
                _usage(span, response)
                if self.capture_content and response is not None:
                    message = _field(response, "message")
                    if message is None:
                        message = {"role": "assistant", "content": _field(response, "text")}
                    span.events.append(_message(message, end))
            elif span.operation == "execute_tool" and EventPayload.FUNCTION_OUTPUT in data:
                output = data[EventPayload.FUNCTION_OUTPUT]
                if _field(output, "is_error") is True:
                    span.error = span.error or {"type": "ToolError"}
                if self.capture_content:
                    content = getattr(output, "content", output)
                    span.events.append(_message({"role": "tool", "content": content}, end))
            elif span.operation == "retrieval":
                nodes = data.get(EventPayload.NODES)
                if isinstance(nodes, (list, tuple)):
                    span.attributes["atv.retrieval.document_count"] = len(nodes)
            self._finish(span, end)

    def _finish(self, span: Span, end: int) -> None:
        span.end_time_ns = end
        span.duration_ms = round((end - span.start_time_ns) / 1e6, 6)
        span.status = "error" if span.error else "ok"
        self.emit(span.model_dump())

    def close_incomplete(self) -> int:
        """Mark unfinished calls as failed once all streams have been consumed."""
        with self._lock:
            count = len(self._active)
            while self._active:
                _, span = self._active.popitem()
                span.error = {"type": "IncompleteSpan"}
                self._finish(span, max(span.start_time_ns, time.time_ns()))
            return count
