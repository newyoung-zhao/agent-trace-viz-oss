"""Span search unit tests."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from weakref import WeakValueDictionary

import pytest

from agent_trace_viz.parser import query as search
from agent_trace_viz.parser.models import Operation, Span, SpanEvent, Status, TraceRun
from agent_trace_viz.parser.query import SpanQuery, search_spans


def _span(
    sid: str,
    name: str,
    *,
    operation: Operation = "chat",
    parent: str | None = None,
    start: int = 0,
    duration: float = 10.0,
    status: Status = "ok",
    error: dict[str, Any] | None = None,
    attributes: dict[str, Any] | None = None,
    events: list[tuple[str, dict[str, Any]]] | None = None,
) -> Span:
    return Span(
        run_id="r",
        span_id=sid,
        parent_span_id=parent,
        name=name,
        operation=operation,
        start_time_ns=start * 1_000_000,
        end_time_ns=(start + int(duration)) * 1_000_000,
        duration_ms=duration,
        status=status,
        error=error,
        attributes=dict(attributes or {}),
        events=[SpanEvent(name=n, timestamp_ns=0, body=b) for n, b in (events or [])],
    )


def _trace() -> TraceRun:
    spans = [
        _span(
            "s1",
            "chat gpt-4o-mini",
            attributes={"gen_ai.request.model": "gpt-4o-mini"},
            events=[("gen_ai.user.message", {"role": "user", "content": "weather in Shanghai"})],
        ),
        _span(
            "s2",
            "execute_tool get_weather",
            operation="execute_tool",
            start=20,
            duration=5.0,
            attributes={"gen_ai.tool.name": "get_weather"},
            events=[("gen_ai.tool.message", {"role": "tool", "content": "sunny 24C"})],
        ),
        _span(
            "s3",
            "chat gpt-4o-mini",
            start=40,
            duration=90.0,
            status="error",
            error={"type": "RateLimitError", "message": "slow down"},
            attributes={"gen_ai.request.model": "gpt-4o-mini"},
        ),
    ]
    return TraceRun(run_id="r", spans=spans, root_span_ids=["s1", "s2", "s3"])


def test_text_search_matches_prompt_content() -> None:
    result = search_spans(_trace(), SpanQuery(text="Shanghai"))
    assert result.total == 1
    assert result.hits[0].span_id == "s1"
    assert result.hits[0].matches
    assert "Shanghai" in result.hits[0].matches[0].snippet


def test_text_search_matches_error_messages() -> None:
    result = search_spans(_trace(), SpanQuery(text="RateLimitError"))
    assert result.total == 1
    assert result.hits[0].span_id == "s3"


def test_filters_by_operation_and_errors() -> None:
    result = search_spans(_trace(), SpanQuery(operations=("execute_tool",)))
    assert [hit.span_id for hit in result.hits] == ["s2"]

    result = search_spans(_trace(), SpanQuery(errors_only=True))
    assert [hit.span_id for hit in result.hits] == ["s3"]


def test_duration_and_tool_filters() -> None:
    result = search_spans(_trace(), SpanQuery(min_duration_ms=50))
    assert [hit.span_id for hit in result.hits] == ["s3"]

    result = search_spans(_trace(), SpanQuery(tool="get_weather"))
    assert [hit.span_id for hit in result.hits] == ["s2"]


def test_facets_describe_the_whole_run() -> None:
    facets = search_spans(_trace(), SpanQuery(text="nothing-matches")).facets
    assert facets["operations"] == {"chat": 2, "execute_tool": 1}
    assert facets["statuses"] == {"ok": 2, "error": 1}
    assert facets["tools"] == {"get_weather": 1}
    assert facets["models"]["gpt-4o-mini"] == 2


def test_empty_query_lists_everything() -> None:
    result = search_spans(_trace(), SpanQuery())
    assert result.total == 3
    assert result.scanned == 3


def test_limit_truncates_hits() -> None:
    result = search_spans(_trace(), SpanQuery(limit=2))
    assert len(result.hits) == 2
    assert result.total == 3


def test_stream_uses_records_for_matching_and_headers_for_counts() -> None:
    headers = _trace()
    record = _span(
        "s1",
        "full record",
        operation="execute_tool",
        status="error",
        duration=60,
        attributes={"gen_ai.tool.name": "Lookup", "gen_ai.usage.input_tokens": 7},
        events=[("gen_ai.tool.message", {"content": "明天有雨"})],
    )
    record.atv.update({"cost_usd": 0.5, "notes": [{"text": "明天出发"}]})
    query = SpanQuery(
        text=" 明天 ",
        operations=("execute_tool",),
        tool="lookup",
        errors_only=True,
        min_cost_usd=0.25,
        min_tokens=7,
        min_duration_ms=60,
    )
    results = search_spans(headers, query, records=iter([record]))
    assert results.scanned == len(headers.spans)
    assert results.facets == search_spans(headers, SpanQuery()).facets
    assert results.total == 1
    assert results.hits[0].name == "full record"
    assert [m.field for m in results.hits[0].matches] == ["event", "note"]
    empty = search_spans(headers, SpanQuery(), records=iter(()))
    assert not empty.hits and empty.total == 0 and empty.scanned == len(headers.spans)


@pytest.mark.parametrize("limit", [-1, 0, 1, 2, 3, 4, 20])
def test_bounded_ranking_preserves_file_order_when_score_and_time_tie(limit: int) -> None:
    spans = [
        _span("low", "city", start=1, events=[("result", {"content": "Rain"})]),
        _span("late", "rain", start=9),
        _span("z", "rain", start=2),
        _span("a", "RAIN", start=2),
        _span("top", "rain", start=10, error={"message": "rain"}),
        _span("b", "rain", start=2),
    ]
    trace = TraceRun(run_id="r", spans=spans)
    # Header order and file order diverge in compact traces.
    headers = TraceRun(run_id="r", spans=sorted(spans, key=lambda s: (s.start_time_ns, s.span_id)))
    query = SpanQuery(text="rain", limit=limit)
    result = search_spans(headers, query, records=iter(spans))
    assert result == search_spans(trace, query)
    assert result.total == result.scanned == len(spans)
    expected = ["top", "z", "a", "b", "late", "low"]
    assert [h.span_id for h in result.hits] == expected[: max(1, limit)]
    by_time = search_spans(headers, SpanQuery(limit=limit), records=iter(spans))
    assert [h.span_id for h in by_time.hits] == ["low", "z", "a", "b", "late", "top"][
        : max(1, limit)
    ]


def test_all_matching_fields_score_but_only_six_snippets_are_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = search.SpanMatch
    produced = 0

    def observe(**kwargs: Any) -> search.SpanMatch:
        nonlocal produced
        produced += 1
        return original(**kwargs)

    monkeypatch.setattr(search, "SpanMatch", observe)
    record = _span("item", "chat", events=[("part", {"content": f"Oslo {i}"}) for i in range(500)])
    result = search_spans(TraceRun(run_id="r", spans=[record]), SpanQuery(text="OSLO"))
    [hit] = result.hits
    assert hit.score == 500 and produced == 6
    assert [m.snippet for m in hit.matches] == [f"part: Oslo {i}" for i in range(6)]


def test_single_pass_does_not_retain_all_records_or_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    original = search.SpanHit
    live_hits: WeakValueDictionary[str, search.SpanHit] = WeakValueDictionary()
    live_records: WeakValueDictionary[str, Span] = WeakValueDictionary()
    limit = 5
    size = 10_000

    def observe(**kwargs: Any) -> search.SpanHit:
        hit = original(**kwargs)
        live_hits[hit.span_id] = hit
        # A new candidate can coexist briefly with the hit it displaces.
        assert len(live_hits) <= limit + 1
        return hit

    def records() -> Iterator[Span]:
        # Each new match outranks the previous one, forcing repeated evictions.
        for index in reversed(range(size)):
            record = _span(
                str(index), "chat", start=index, events=[("prompt", {"content": "rain"})]
            )
            live_records[record.span_id] = record
            assert len(live_records) <= 2
            yield record

    monkeypatch.setattr(search, "SpanHit", observe)
    headers = TraceRun(run_id="r", spans=[_span(str(i), "chat", start=i) for i in range(size)])
    result = search_spans(headers, SpanQuery(text="rain", limit=limit), records=records())
    assert result.total == result.scanned == size
    assert [hit.span_id for hit in result.hits] == [str(i) for i in range(limit)]
