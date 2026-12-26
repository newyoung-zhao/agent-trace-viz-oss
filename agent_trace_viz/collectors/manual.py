"""Framework-free manual collector: explicit span context manager."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from agent_trace_viz.collectors.base import BaseCollector


class ManualSpan:
    def __init__(
        self,
        collector: ManualCollector,
        name: str,
        operation: str = "chat",
        attributes: dict[str, Any] | None = None,
        model: str | None = None,
        provider: str | None = None,
        parent_span_id: str | None = None,
    ):
        self._collector = collector
        self._span_id = f"s_{uuid.uuid4().hex[:8]}"
        self._start_ns = time.time_ns()
        self._attributes: dict[str, Any] = dict(attributes or {})
        if model:
            self._attributes.setdefault("gen_ai.request.model", model)
            self._attributes.setdefault("gen_ai.response.model", model)
        if provider:
            self._attributes.setdefault("gen_ai.provider.name", provider)
        self._attributes.setdefault("gen_ai.operation.name", operation)
        self._events: list[dict[str, Any]] = []
        self._tokens_in: int | None = None
        self._tokens_out: int | None = None
        self._error: dict[str, Any] | None = None
        self._ended = False
        self.name = name
        self.operation = operation
        self.parent_span_id = parent_span_id
        self.span_id = self._span_id

    def add_message(
        self,
        role: str,
        content: Any = None,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        body: dict[str, Any] = {"role": role, "content": content}
        if tool_calls:
            body["tool_calls"] = tool_calls
        if tool_call_id:
            body["tool_call_id"] = tool_call_id
        self._events.append(
            {"name": f"gen_ai.{role}.message", "timestamp_ns": time.time_ns(), "body": body}
        )

    def add_tool_input(self, arguments: dict[str, Any]) -> None:
        """Record structured arguments for the viewer, repeat detector and diff."""
        self._events.append(
            {"name": "gen_ai.tool.input", "timestamp_ns": time.time_ns(), "body": arguments}
        )

    def set_tokens(self, input_tokens: int | None, output_tokens: int | None) -> None:
        self._tokens_in = input_tokens
        self._tokens_out = output_tokens

    def set_attribute(self, key: str, value: Any) -> None:
        self._attributes[key] = value

    def set_error(self, error_type: str, message: str) -> None:
        self._error = {"type": error_type, "message": message}
        self._attributes["error.type"] = error_type
        self._attributes["error.message"] = message

    def end(self, status: str = "ok", error: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._ended:
            raise RuntimeError(f"span {self._span_id} has already ended")
        self._ended = True
        if error is None:
            error = self._error
        if error is not None:
            status = "error"
        now = time.time_ns()
        attributes = dict(self._attributes)
        if self._tokens_in is not None:
            attributes["gen_ai.usage.input_tokens"] = self._tokens_in
        if self._tokens_out is not None:
            attributes["gen_ai.usage.output_tokens"] = self._tokens_out
        span = {
            "schema_version": "0.1",
            "run_id": self._collector.run_id,
            "span_id": self._span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "operation": self.operation,
            "start_time_ns": self._start_ns,
            "end_time_ns": now,
            "duration_ms": round((now - self._start_ns) / 1e6, 3),
            "status": status,
            "error": error,
            "attributes": attributes,
            "events": self._events,
            "atv": {"framework": self._collector.framework},
        }
        self._collector.emit(span)
        return span


class ManualCollector(BaseCollector):
    framework = "manual"

    def __init__(
        self,
        output: str | Path,
        run_id: str | None = None,
        *,
        max_content_length: int = 100_000,
    ):
        super().__init__(output, run_id, max_content_length=max_content_length)
        self.default_parent_span_id: str | None = None
        self._current_span_id: ContextVar[str | None] = ContextVar(
            f"atv_parent_{id(self)}", default=None
        )

    @contextmanager
    def span(
        self,
        name: str,
        operation: str = "chat",
        attributes: dict[str, Any] | None = None,
        model: str | None = None,
        provider: str | None = None,
        parent_span_id: str | None = None,
    ) -> Iterator[ManualSpan]:
        if parent_span_id is None:
            parent_span_id = self._current_span_id.get() or self.default_parent_span_id
        span = ManualSpan(
            self, name, operation, attributes, model, provider, parent_span_id=parent_span_id
        )
        token = self._current_span_id.set(span.span_id)
        try:
            yield span
        except BaseException as exc:
            if not span._ended:
                span.end(status="error", error={"type": type(exc).__name__, "message": str(exc)})
            raise
        else:
            if not span._ended:
                span.end(status="ok")
        finally:
            self._current_span_id.reset(token)
