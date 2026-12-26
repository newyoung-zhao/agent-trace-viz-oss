"""Rule: one step drastically slower than its peers in the same run."""

from __future__ import annotations

from agent_trace_viz.analyzers.base import Analyzer, Issue
from agent_trace_viz.parser.models import Span, TraceRun

MIN_GROUP = 4
OUTLIER_FACTOR = 4.0
ABSOLUTE_FLOOR_MS = 200.0


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    size = len(ordered)
    if size == 0:
        return 0.0
    middle = size // 2
    if size % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


class LatencyOutlierRule(Analyzer):
    """Flag spans several times slower than the median for the same step."""

    name = "latency_outlier"

    def analyze(self, trace: TraceRun) -> list[Issue]:
        groups: dict[tuple[str, str], list[Span]] = {}
        for span in trace.spans:
            if span.duration_ms is None:
                continue
            groups.setdefault((span.operation, span.name), []).append(span)

        issues: list[Issue] = []
        for (_operation, name), spans in groups.items():
            if len(spans) < MIN_GROUP:
                continue
            median = _median([float(s.duration_ms or 0) for s in spans])
            if median <= 0:
                continue
            for span in sorted(spans, key=lambda s: s.start_time_ns):
                duration = float(span.duration_ms or 0)
                if duration < ABSOLUTE_FLOOR_MS or duration < median * OUTLIER_FACTOR:
                    continue
                issues.append(
                    Issue(
                        span_id=span.span_id,
                        type="latency_outlier",
                        severity="warning",
                        message_zh=f"「{name}」耗时 {duration:.0f} 毫秒，约为中位数 {median:.0f} 毫秒的 {duration / median:.1f} 倍。请检查依赖和重试。",
                        message=(
                            f"'{name}' took {duration:.0f} ms, about "
                            f"{duration / median:.1f}x the {median:.0f} ms median for this "
                            "step (possible slow dependency or a retry that was not recorded)"
                        ),
                    )
                )
        return issues
