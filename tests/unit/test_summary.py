"""Run summary aggregates unit tests."""

from __future__ import annotations

from agent_trace_viz.parser.models import Span, TraceRun
from agent_trace_viz.parser.summary import (
    build_summary,
    critical_path,
    self_durations,
    token_timeline,
)


def _span(
    sid: str,
    name: str,
    *,
    operation: str = "chat",
    parent: str | None = None,
    start: int = 0,
    duration: float = 10.0,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    status: str = "ok",
    error: dict | None = None,
    attributes: dict | None = None,
) -> Span:
    attrs = dict(attributes or {})
    if tokens_in is not None:
        attrs["gen_ai.usage.input_tokens"] = tokens_in
    if tokens_out is not None:
        attrs["gen_ai.usage.output_tokens"] = tokens_out
    return Span(
        run_id="r",
        span_id=sid,
        parent_span_id=parent,
        name=name,
        operation=operation,  # type: ignore[arg-type]
        start_time_ns=start * 1_000_000,
        end_time_ns=(start + int(duration)) * 1_000_000,
        duration_ms=duration,
        status=status,  # type: ignore[arg-type]
        error=error,
        attributes=attrs,
    )


def _trace() -> TraceRun:
    spans = [
        _span("root", "agent", operation="invoke_agent", duration=200.0),
        _span(
            "chat1",
            "chat gpt-4o",
            parent="root",
            start=10,
            duration=50.0,
            tokens_in=100,
            tokens_out=20,
            attributes={"gen_ai.request.model": "gpt-4o"},
        ),
        _span(
            "tool1",
            "execute_tool search",
            operation="execute_tool",
            parent="root",
            start=70,
            duration=100.0,
            attributes={"gen_ai.tool.name": "search"},
        ),
        _span(
            "chat2",
            "chat gpt-4o",
            parent="root",
            start=180,
            duration=15.0,
            tokens_in=400,
            tokens_out=30,
            attributes={"gen_ai.request.model": "gpt-4o"},
        ),
        _span(
            "broken",
            "execute_tool broken",
            operation="execute_tool",
            parent="tool1",
            start=75,
            duration=90.0,
            status="error",
            error={"type": "ToolError", "message": "timeout"},
            attributes={"gen_ai.tool.name": "broken"},
        ),
    ]
    return TraceRun(run_id="r", spans=spans, root_span_ids=["root"])


def test_totals_and_distributions() -> None:
    summary = build_summary(_trace())
    totals = summary["totals"]
    assert totals["spans"] == 5
    assert totals["errors"] == 1
    assert totals["llm_calls"] == 2
    assert totals["tool_calls"] == 2
    assert totals["tokens_in"] == 500
    assert totals["tokens_out"] == 50
    assert totals["max_depth"] == 2

    operations = {row["key"]: row for row in summary["operations"]}
    assert operations["execute_tool"]["count"] == 2
    assert operations["chat"]["p95_ms"] >= operations["chat"]["p50_ms"]

    tools = {row["key"]: row for row in summary["tools"]}
    assert tools["search"]["errors"] == 0
    assert tools["broken"]["errors"] == 1


def test_self_time_excludes_children() -> None:
    self_times = self_durations(_trace())
    # tool1 spans 100ms but its child accounts for 90ms of it
    assert self_times["tool1"] == 10.0
    assert self_times["broken"] == 90.0
    # the root runs 200ms; 165ms of that is explained by its three children
    assert self_times["root"] == 35.0


def test_unavailable_cost_counts_only_unpriced_model_calls() -> None:
    calls = [
        _span(op, op, operation=op)
        for op in ("chat", "text_completion", "generate_content", "embeddings")
    ]
    custom = [
        _span("a", "model", operation="unknown", attributes={"gen_ai.request.model": "custom"}),
        _span("b", "model", operation="chain", attributes={"gen_ai.response.model": "custom"}),
        _span("c", "input", operation="unknown", tokens_in=0),
        _span("d", "output", operation="unknown", tokens_out=0),
    ]
    non_model = [
        _span(op, op, operation=op)
        for op in ("chain", "invoke_agent", "execute_tool", "retrieval")
    ]
    for span in calls + custom + non_model:
        span.atv["cost_source"] = "unavailable"
    priced = [_span("computed", "free"), _span("reported", "free")]
    for span in priced:
        span.atv.update(cost_source=span.span_id, cost_usd=0.0)
    trace = TraceRun(run_id="r", spans=calls + custom + non_model + priced)
    assert build_summary(trace)["totals"]["unavailable_cost_spans"] == len(calls + custom)


def test_self_time_clips_children_and_counts_overlaps_once() -> None:
    root = _span("root", "agent", start=10, duration=100)
    intervals = [
        (80, 90),
        (28, 60),
        (30, 55),
        (0, 5),
        (15, 30),
        (5, 20),
        (60, 65),
        (100, 120),
        (111, 120),
    ]
    children = [
        _span(f"child{i}", "tool", parent="root", start=start, duration=end - start)
        for i, (start, end) in enumerate(intervals)
    ]
    trace = TraceRun(run_id="r", spans=[root, *children], root_span_ids=["root"])
    # Inside [10, 110), only [65, 80) and [90, 100) are uncovered.
    assert self_durations(trace)["root"] == 25.0
    assert critical_path(trace)[0]["self_ms"] == 25.0


def test_self_time_falls_back_to_duration_or_end_timestamp() -> None:
    root = _span("root", "agent", duration=50)
    root.end_time_ns = None
    child = _span("child", "chat", start=10, duration=20, parent="root")
    child.duration_ms = None
    trace = TraceRun(run_id="r", spans=[root, child], root_span_ids=["root"])
    assert self_durations(trace) == {"root": 30.0, "child": 20.0}
    assert critical_path(trace)[1]["duration_ms"] == 20.0


def test_critical_path_follows_the_slowest_branch() -> None:
    chain = critical_path(_trace())
    assert [step["span_id"] for step in chain] == ["root", "tool1", "broken"]
    assert chain[0]["duration_ms"] == 200.0


def test_bottlenecks_rank_by_self_time() -> None:
    summary = build_summary(_trace())
    bottlenecks = [row["span_id"] for row in summary["bottlenecks"]]
    assert bottlenecks[0] == "broken"
    assert "chat1" in bottlenecks


def test_token_timeline_is_bucketed_and_monotonic() -> None:
    buckets = token_timeline(_trace())
    assert len(buckets) == 24
    assert sum(b["tokens_in"] for b in buckets) == 500
    cumulative = [b["cumulative"] for b in buckets]
    assert cumulative == sorted(cumulative)
    assert cumulative[-1] == 550


def test_token_timeline_preserves_nanosecond_boundaries_and_final_instant() -> None:
    start = 2**60 + 1
    spans = []
    for offset in range(25):
        span = _span(str(offset), "chat", tokens_in=offset + 1, tokens_out=1, duration=0)
        span.start_time_ns = span.end_time_ns = start + offset
        spans.append(span)
    buckets = token_timeline(TraceRun(run_id="r", spans=spans))
    assert [b["tokens_in"] for b in buckets] == [*range(1, 24), 24 + 25]
    assert [b["tokens_out"] for b in buckets] == [1] * 23 + [2]
    assert buckets[-1]["cumulative"] == sum(range(1, 26)) + 25


def test_token_timeline_handles_a_single_instant() -> None:
    span = _span("a", "chat", tokens_in=2, tokens_out=1, duration=0)
    span.start_time_ns = span.end_time_ns = 2**60 + 1
    buckets = token_timeline(TraceRun(run_id="r", spans=[span]))
    assert buckets[0] == {"t_ms": 0.0, "tokens_in": 2, "tokens_out": 1, "cumulative": 3}
    assert buckets[-1]["cumulative"] == 3


def test_errors_list_captures_messages() -> None:
    errors = build_summary(_trace())["errors_list"]
    assert len(errors) == 1
    assert errors[0]["error_type"] == "ToolError"
    assert errors[0]["message"] == "timeout"


def test_empty_trace_is_safe() -> None:
    empty = TraceRun(run_id="empty", spans=[], root_span_ids=[])
    summary = build_summary(empty)
    assert summary["totals"]["spans"] == 0
    assert summary["critical_path"] == []
    assert summary["token_timeline"] == []
