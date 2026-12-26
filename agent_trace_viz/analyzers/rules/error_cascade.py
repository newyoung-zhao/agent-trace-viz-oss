"""Rule: several failures concentrated under the same parent step."""

from __future__ import annotations

from collections.abc import Callable

from agent_trace_viz.analyzers.base import Analyzer, Issue, error_excerpt
from agent_trace_viz.parser.models import Span, TraceRun

MIN_ERRORS = 2


def error_kind(span: Span) -> str:
    return error_excerpt((span.error or {}).get("type"), 128) or "Error"


class ErrorCascadeRule(Analyzer):
    """Flag a parent step whose children failed repeatedly."""

    name = "error_cascade"

    def analyze(
        self, trace: TraceRun, *, kind_for: Callable[[Span], str] = error_kind
    ) -> list[Issue]:
        by_parent: dict[str, list[Span]] = {}
        for span in trace.spans:
            if span.status != "error" or not span.parent_span_id:
                continue
            by_parent.setdefault(span.parent_span_id, []).append(span)

        by_id = {span.span_id: span for span in trace.spans}
        issues: list[Issue] = []
        for parent_id, failures in sorted(
            by_parent.items(), key=lambda kv: min(s.start_time_ns for s in kv[1])
        ):
            if len(failures) < MIN_ERRORS:
                continue
            parent = by_id.get(parent_id)
            ordered = sorted(failures, key=lambda s: s.start_time_ns)
            kinds = sorted({kind_for(s) for s in ordered})
            issues.append(
                Issue(
                    span_id=parent_id if parent else ordered[0].span_id,
                    type="error_cascade",
                    severity="error",
                    message_zh=f"「{parent.name if parent else '同一父步骤'}」下有 {len(ordered)} 个子步骤失败（{'、'.join(kinds)}）。",
                    message=(
                        f"{len(ordered)} child steps failed under "
                        f"'{parent.name if parent else 'the same parent'}' "
                        f"({', '.join(kinds)})"
                    ),
                )
            )
        return issues
