"""Unified trace schema (OpenTelemetry GenAI-aligned + atv.* extensions)."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Operation = Literal[
    "chat",
    "generate_content",
    "text_completion",
    "execute_tool",
    "invoke_agent",
    "create_agent",
    "invoke_workflow",
    "chain",
    "embeddings",
    "retrieval",
    "unknown",
]
Status = Literal["ok", "error", "unset"]
Coverage = Literal["complete", "partial", "missing"]


class SpanEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    timestamp_ns: int = Field(ge=0, le=2**64 - 1)
    body: dict[str, Any] = Field(default_factory=dict)


class Span(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str = "0.1"
    run_id: str
    span_id: str
    parent_span_id: str | None = None
    trace_id: str | None = None
    name: str
    operation: Operation = "unknown"
    start_time_ns: int = Field(ge=0, le=2**64 - 1)
    end_time_ns: int | None = Field(default=None, ge=0, le=2**64 - 1)
    duration_ms: float | None = None
    status: Status = "unset"
    error: dict[str, Any] | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[SpanEvent] = Field(default_factory=list)
    atv: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_timing(self) -> Span:
        if self.end_time_ns is not None and self.end_time_ns < self.start_time_ns:
            raise ValueError("end_time_ns must be greater than or equal to start_time_ns")
        if not self.span_id.strip() or not self.run_id.strip():
            raise ValueError("span_id and run_id must not be blank")
        if self.duration_ms is None and self.end_time_ns is not None:
            self.duration_ms = round((self.end_time_ns - self.start_time_ns) / 1e6, 6)
        for field in ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"):
            value = self.attributes.get(field)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= 2**63 - 1
                or int(value) != value
            ):
                raise ValueError(f"{field} must be a non-negative integer")
        if self.atv.get("cost_source") == "reported":
            price = self.atv.get("cost_usd")
            if (
                isinstance(price, bool)
                or not isinstance(price, (int, float))
                or not 0 <= price <= 1e308
            ):
                raise ValueError("reported cost must be a finite non-negative number")
        if self.duration_ms is not None:
            if not math.isfinite(self.duration_ms) or self.duration_ms < 0:
                raise ValueError("duration_ms must be non-negative")
            if self.duration_ms > (2**64 - 1) / 1e6 or self.effective_end_ns > 2**64 - 1:
                raise ValueError("duration_ms exceeds the trace timestamp range")
        return self

    @property
    def effective_end_ns(self) -> int:
        """Use the recorded duration when a trace omits the end timestamp."""
        if self.end_time_ns is not None:
            return self.end_time_ns
        return self.start_time_ns + round((self.duration_ms or 0.0) * 1_000_000)

    @property
    def cost_usd(self) -> float:
        return float(self.atv.get("cost_usd", 0.0))

    @property
    def cost_source(self) -> str:
        """How ``cost_usd`` was derived: ``computed``, ``reported`` or ``unavailable``."""
        return str(self.atv.get("cost_source", "unavailable"))

    @property
    def is_model_call(self) -> bool:
        return (
            self.operation in {"chat", "text_completion", "generate_content", "embeddings"}
            or self.model is not None
            or self.input_tokens is not None
            or self.output_tokens is not None
        )

    @property
    def is_unpriced_model_call(self) -> bool:
        """A missing price matters for model calls, including those with no usage."""
        return self.cost_source == "unavailable" and self.is_model_call

    @property
    def input_tokens(self) -> int | None:
        v = self.attributes.get("gen_ai.usage.input_tokens")
        return int(v) if isinstance(v, (int, float)) else None

    @property
    def output_tokens(self) -> int | None:
        v = self.attributes.get("gen_ai.usage.output_tokens")
        return int(v) if isinstance(v, (int, float)) else None

    @property
    def model(self) -> str | None:
        v = self.attributes.get("gen_ai.response.model") or self.attributes.get(
            "gen_ai.request.model"
        )
        return str(v) if v else None

    @property
    def tool_name(self) -> str | None:
        v = self.attributes.get("gen_ai.tool.name")
        return str(v) if v else None


class TraceRun(BaseModel):
    model_config = ConfigDict(extra="allow")

    run_id: str
    spans: list[Span] = Field(default_factory=list)
    root_span_ids: list[str] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    total_duration_ms: float = 0.0
    n_spans: int = 0

    @property
    def token_coverage(self) -> Coverage:
        """A reported zero is distinct from a model omitting one or both counts."""
        missing = recorded = False
        for span in self.spans:
            if not span.is_model_call:
                continue
            if span.input_tokens is None or span.output_tokens is None:
                missing = True
            if span.input_tokens is not None or span.output_tokens is not None:
                recorded = True
            if missing and recorded:
                return "partial"
        return "missing" if missing else "complete"

    @property
    def cost_coverage(self) -> Coverage:
        if not any(s.is_unpriced_model_call for s in self.spans):
            return "complete"
        if any(s.cost_source in {"reported", "computed"} for s in self.spans):
            return "partial"
        return "missing"
