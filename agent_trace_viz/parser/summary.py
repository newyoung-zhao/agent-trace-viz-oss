"""Run-level aggregates: cost, latency distributions, critical path, timeline.

Everything here is derived locally from the parsed spans. The viewer renders
these numbers directly, so the shape of each dictionary is part of the API.
"""

from __future__ import annotations

from typing import Any

from agent_trace_viz.parser.cost import USD_PRECISION
from agent_trace_viz.parser.models import Span, TraceRun

BUCKET_COUNT = 24
TOP_N = 5


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 3)


def _duration(span: Span) -> float:
    if span.duration_ms is not None:
        return span.duration_ms
    return (span.effective_end_ns - span.start_time_ns) / 1_000_000


def children_map(trace: TraceRun) -> dict[str, list[Span]]:
    """Map every span id to its time-ordered children."""
    kids: dict[str, list[Span]] = {}
    for span in trace.spans:
        if span.parent_span_id:
            kids.setdefault(span.parent_span_id, []).append(span)
    for siblings in kids.values():
        siblings.sort(key=lambda s: s.start_time_ns)
    return kids


def self_durations(trace: TraceRun) -> dict[str, float]:
    """Subtract the union of direct child intervals inside each parent window."""
    return _self_durations(trace, children_map(trace))


def _self_durations(trace: TraceRun, kids: dict[str, list[Span]]) -> dict[str, float]:
    result: dict[str, float] = {}
    for span in trace.spans:
        end = span.effective_end_ns
        cursor = span.start_time_ns
        own_ns = 0
        # Children are ordered by start. Only gaps beyond the furthest
        # covered instant count as self time, even for parallel calls.
        for child in kids.get(span.span_id, []):
            if child.start_time_ns >= end or cursor >= end:
                break
            own_ns += max(child.start_time_ns - cursor, 0)
            cursor = max(cursor, min(child.effective_end_ns, end))
        result[span.span_id] = round((own_ns + end - cursor) / 1_000_000, 3)
    return result


def critical_path(trace: TraceRun) -> list[dict[str, Any]]:
    """Longest chain from a root span, descending into the slowest child."""
    kids = children_map(trace)
    return _critical_path(trace, kids, _self_durations(trace, kids))


def _critical_path(
    trace: TraceRun, kids: dict[str, list[Span]], self_times: dict[str, float]
) -> list[dict[str, Any]]:
    if not trace.spans:
        return []
    root_ids = set(trace.root_span_ids)
    roots = (span for span in trace.spans if span.span_id in root_ids)
    start = max(roots, key=_duration, default=None)
    if start is None:
        start = min(trace.spans, key=lambda s: s.start_time_ns)
    chain: list[dict[str, Any]] = []
    current: Span | None = start
    seen: set[str] = set()
    while current is not None and current.span_id not in seen:
        seen.add(current.span_id)
        chain.append(_span_ref(current, self_times.get(current.span_id, 0.0)))
        options = [
            child
            for child in kids.get(current.span_id, [])
            if child.span_id not in seen and child.start_time_ns >= current.start_time_ns
        ]
        current = max(options, key=_duration) if options else None
    return chain


def _span_ref(span: Span, self_ms: float) -> dict[str, Any]:
    return {
        "span_id": span.span_id,
        "name": span.name,
        "operation": span.operation,
        "status": span.status,
        "duration_ms": _duration(span),
        "self_ms": self_ms,
        "cost_usd": span.cost_usd,
        "input_tokens": span.input_tokens,
        "output_tokens": span.output_tokens,
    }


def token_timeline(trace: TraceRun) -> list[dict[str, Any]]:
    """Token usage bucketed across the run, with a cumulative total."""
    chat_spans = [s for s in trace.spans if s.input_tokens or s.output_tokens]
    if not chat_spans:
        return []
    start = min(s.start_time_ns for s in chat_spans)
    end = max(s.effective_end_ns for s in chat_spans)
    total_ns = max(end - start, 1)
    input_counts = [0] * BUCKET_COUNT
    output_counts = [0] * BUCKET_COUNT
    for span in chat_spans:
        # Epoch nanoseconds lose precision as floats. Assign each start once
        # using an integer offset, including a zero-length span at the end.
        index = min((span.start_time_ns - start) * BUCKET_COUNT // total_ns, BUCKET_COUNT - 1)
        input_counts[index] += span.input_tokens or 0
        output_counts[index] += span.output_tokens or 0
    rows: list[dict[str, Any]] = []
    cumulative = 0
    for index in range(BUCKET_COUNT):
        tokens_in = input_counts[index]
        tokens_out = output_counts[index]
        cumulative += tokens_in + tokens_out
        rows.append(
            {
                "t_ms": round(index * total_ns / (BUCKET_COUNT * 1_000_000), 3),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cumulative": cumulative,
            }
        )
    return rows


def build_summary(trace: TraceRun) -> dict[str, Any]:
    """Aggregate one run into the metrics the viewer's Insights tab renders."""
    spans = trace.spans
    kids = children_map(trace)
    self_times = _self_durations(trace, kids)
    total_in = sum(span.input_tokens or 0 for span in spans)
    total_out = sum(span.output_tokens or 0 for span in spans)
    errors = [span for span in spans if span.status == "error"]
    llm_calls = [s for s in spans if s.operation in {"chat", "text_completion", "generate_content"}]
    tool_calls = [s for s in spans if s.operation == "execute_tool"]

    operations: dict[str, list[Span]] = {}
    models: dict[str, list[Span]] = {}
    tools: dict[str, list[Span]] = {}
    statuses: dict[str, int] = {}
    for span in spans:
        operations.setdefault(span.operation, []).append(span)
        statuses[span.status] = statuses.get(span.status, 0) + 1
        model = str(
            span.attributes.get("gen_ai.response.model")
            or span.attributes.get("gen_ai.request.model")
            or "unknown"
        )
        models.setdefault(model, []).append(span)
        tool = span.attributes.get("gen_ai.tool.name")
        if tool:
            tools.setdefault(str(tool), []).append(span)

    def _group_rows(groups: dict[str, list[Span]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for key, group in groups.items():
            durations = [_duration(s) for s in group]
            rows.append(
                {
                    "key": key,
                    "count": len(group),
                    "total_ms": round(sum(durations), 3),
                    "p50_ms": _percentile(durations, 0.5),
                    "p95_ms": _percentile(durations, 0.95),
                    "max_ms": round(max(durations), 3),
                    "cost_usd": round(sum(s.cost_usd for s in group), USD_PRECISION),
                    "tokens_in": sum(s.input_tokens or 0 for s in group),
                    "tokens_out": sum(s.output_tokens or 0 for s in group),
                    "errors": sum(1 for s in group if s.status == "error"),
                }
            )
        return sorted(rows, key=lambda row: -float(row["total_ms"]))

    def _top(key: str) -> list[dict[str, Any]]:
        ordered = sorted(spans, key=lambda s: -(float(_key_value(s, key)) or 0.0))
        return [
            _span_ref(span, self_times.get(span.span_id, 0.0))
            for span in ordered[:TOP_N]
            if (float(_key_value(span, key)) or 0.0) > 0
        ]

    def _key_value(span: Span, key: str) -> float:
        if key == "duration":
            return _duration(span)
        if key == "cost":
            return span.cost_usd
        return float((span.input_tokens or 0) + (span.output_tokens or 0))

    bottlenecks = sorted(
        spans, key=lambda s: -(self_times.get(s.span_id, 0.0))
    )[:TOP_N]

    count = len(spans)
    return {
        "run_id": trace.run_id,
        "totals": {
            "spans": count,
            "roots": len(trace.root_span_ids),
            "duration_ms": trace.total_duration_ms,
            "cost_usd": trace.total_cost_usd,
            "token_coverage": trace.token_coverage,
            "cost_coverage": trace.cost_coverage,
            "tokens_in": total_in,
            "tokens_out": total_out,
            "errors": len(errors),
            "error_rate": round(len(errors) / count, 4) if count else 0.0,
            "llm_calls": len(llm_calls),
            "tool_calls": len(tool_calls),
            "unavailable_cost_spans": sum(s.is_unpriced_model_call for s in spans),
            "max_depth": max(span_depths(trace).values(), default=0),
        },
        "statuses": [
            {"status": key, "count": value}
            for key, value in sorted(statuses.items(), key=lambda kv: -kv[1])
        ],
        "operations": _group_rows(operations),
        "models": _group_rows(models),
        "tools": _group_rows(tools),
        "slowest": [s for s in _top("duration")][:TOP_N],
        "expensive": [s for s in _top("cost")][:TOP_N],
        "token_heavy": [s for s in _top("tokens")][:TOP_N],
        "bottlenecks": [
            _span_ref(span, self_times.get(span.span_id, 0.0))
            for span in bottlenecks
            if self_times.get(span.span_id, 0.0) > 0
        ],
        "critical_path": _critical_path(trace, kids, self_times),
        "token_timeline": token_timeline(trace),
        "errors_list": [
            {
                "span_id": span.span_id,
                "name": span.name,
                "operation": span.operation,
                "duration_ms": _duration(span),
                "message": str((span.error or {}).get("message", ""))[:400],
                "error_type": str((span.error or {}).get("type", "Error")),
            }
            for span in sorted(errors, key=lambda s: s.start_time_ns)
        ],
    }


def span_depths(trace: TraceRun) -> dict[str, int]:
    """Memoize each parent chain iteratively, even for child-first JSONL."""
    parents = {s.span_id: s.parent_span_id for s in trace.spans}
    depths: dict[str, int] = {}
    for sid in parents:
        if sid in depths:
            continue
        path: list[str] = []
        positions: dict[str, int] = {}
        current: str | None = sid
        while current is not None and current in parents and current not in depths:
            if current in positions:
                # Directly supplied TraceRun objects may bypass loader checks.
                # As before, count one full lap from any point in a cycle.
                first = positions[current]
                for member in path[first:]:
                    depths[member] = len(path) - first
                del path[first:]
                break
            positions[current] = len(path)
            path.append(current)
            current = parents[current]

        # An absent parent gives the first recorded ancestor depth zero.
        depth = depths.get(current, -1) if current is not None else -1
        for member in reversed(path):
            depth += 1
            depths[member] = depth
    return depths
