"""Chronological run metrics for the local Insights view."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from heapq import heappush, heappushpop
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent_trace_viz.parser.models import TraceRun


class RunPoint(BaseModel):
    run_id: str
    source_file: str
    started_ns: str
    duration_ms: float
    tokens: int | None
    cost_usd: float | None
    error_count: int
    span_count: int
    error_rate: float


class RunTrends(BaseModel):
    runs: list[RunPoint] = Field(default_factory=list)
    total: int = 0
    limit: int = Field(ge=2, le=100)
    excluded_replays: int = 0
    excluded_sanitized: int = 0
    excluded_duplicates: int = 0
    excluded_empty: int = 0
    excluded_invalid: int = 0


@dataclass(frozen=True, slots=True)
class TrendRow:
    """One catalog entry. Never hold a trace or a span after indexing a file."""

    run_id: str
    started_ns: int = 0
    point: RunPoint | None = None
    excluded: Literal["empty", "replay", "sanitized"] | None = None


def _sanitized(trace: TraceRun, started_ns: int) -> bool:
    # The sanitizer deliberately writes no source metadata. Its relative clock
    # and generated aliases distinguish copies from ordinary private recordings.
    return (
        started_ns == 0
        and re.fullmatch(r"run_[0-9a-f]{32}", trace.run_id) is not None
        and all(
            s.atv.get("content_capture") == "disabled"
            and re.fullmatch(r"s_[0-9a-f]{32}", s.span_id)
            for s in trace.spans
        )
    )


def trend_row(
    trace: TraceRun, filename: str, metadata: Mapping[str, Any] | None = None
) -> TrendRow:
    """Extract safe trend fields, reusing catalog totals when already computed."""
    filename.encode("utf-8")
    if not trace.spans:
        return TrendRow(trace.run_id, excluded="empty")
    if any("replay_of" in s.atv or "replay_mode" in s.atv for s in trace.spans):
        return TrendRow(trace.run_id, excluded="replay")
    start = min(s.start_time_ns for s in trace.spans)
    if _sanitized(trace, start):
        return TrendRow(trace.run_id, excluded="sanitized")
    tokens: int | None = None
    if metadata is None:
        errors = sum(s.status == "error" for s in trace.spans)
        if trace.token_coverage == "complete":
            tokens = sum((s.input_tokens or 0) + (s.output_tokens or 0) for s in trace.spans)
        priced = trace.cost_coverage == "complete"
    else:
        errors = metadata["error_count"]
        if metadata["token_coverage"] == "complete":
            tokens = metadata["input_tokens"] + metadata["output_tokens"]
        priced = metadata["cost_coverage"] == "complete"
    point = RunPoint(
        run_id=trace.run_id,
        source_file=filename,
        started_ns=str(start),
        duration_ms=trace.total_duration_ms,
        tokens=tokens,
        cost_usd=trace.total_cost_usd if priced else None,
        error_count=errors,
        span_count=len(trace.spans),
        error_rate=errors / len(trace.spans),
    )
    return TrendRow(trace.run_id, start, point)


def build_trends(
    files: Iterable[tuple[str, TraceRun | None]],
    *,
    limit: int = 20,
    query: str | None = None,
) -> RunTrends:
    """Project each recording before consuming the next item from a stream."""
    rows = (trend_row(trace, name) if trace is not None else None for name, trace in files)
    return build_trends_from_rows(rows, limit=limit, query=query)


def build_trends_from_rows(
    rows: Iterable[TrendRow | None],
    *,
    limit: int = 20,
    query: str | None = None,
) -> RunTrends:
    """Count exclusions across the whole scope before filtering eligible files."""
    report = RunTrends(limit=limit)
    ids: Counter[str] = Counter()
    candidates: list[tuple[int, RunPoint]] = []
    for row in rows:
        if row is None:
            report.excluded_invalid += 1
            continue
        # The viewer resolves run IDs against all parseable files, even when a
        # name filter or a replay exclusion would hide the duplicate here.
        ids[row.run_id] += 1
        if row.excluded == "empty":
            report.excluded_empty += 1
        elif row.excluded == "replay":
            report.excluded_replays += 1
        elif row.excluded == "sanitized":
            report.excluded_sanitized += 1
        elif row.point is not None:
            candidates.append((row.started_ns, row.point))

    # IDs are unique after filtering, so ties use a deterministic string key.
    needle = (query or "").casefold()
    latest: list[tuple[int, str, RunPoint]] = []
    for start, point in candidates:
        if ids[point.run_id] > 1:
            report.excluded_duplicates += 1
            continue
        if (
            needle
            and needle not in point.run_id.casefold()
            and needle not in point.source_file.casefold()
        ):
            continue
        report.total += 1
        item = (start, point.run_id, point)
        if len(latest) < limit:
            heappush(latest, item)
        else:
            heappushpop(latest, item)
    report.runs = [point for _, _, point in sorted(latest)]
    return report
