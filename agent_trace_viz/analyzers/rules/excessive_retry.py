"""Rule: the same step re-run three or more times under one parent."""

from __future__ import annotations

from agent_trace_viz.analyzers.base import Analyzer, Issue
from agent_trace_viz.parser.models import Span, TraceRun

MIN_RETRIES = 3


class ExcessiveRetryRule(Analyzer):
    """Flag the same chat/chain step repeated >=3 times under one parent."""

    name = "excessive_retry"

    def analyze(self, trace: TraceRun) -> list[Issue]:
        issues: list[Issue] = []
        ordered = sorted(trace.spans, key=lambda s: (s.start_time_ns, s.span_id))
        run: list[Span] = []
        prev: tuple[str, str, str] | None = None
        for span in ordered:
            if span.operation == "execute_tool":
                issues.extend(self._flush(run))
                run = []
                prev = None
                continue
            key = (span.parent_span_id or "", span.name, span.operation)
            if key == prev:
                run.append(span)
            else:
                issues.extend(self._flush(run))
                run = [span]
                prev = key
        issues.extend(self._flush(run))
        return issues

    @staticmethod
    def _flush(run: list[Span]) -> list[Issue]:
        if len(run) < MIN_RETRIES:
            return []
        first = run[0]
        failed = any(s.status == "error" for s in run[:-1])
        return [
            Issue(
                span_id=first.span_id,
                type="excessive_retry",
                severity="warning",
                message_zh=f"同一父步骤下的「{first.name}」运行了 {len(run)} 次{'，此前有调用失败' if failed else ''}，请检查重试逻辑。",
                message=(
                    f"step '{first.name}' ran {len(run)} times under the same "
                    "parent"
                    + (" with earlier failures" if failed else "")
                    + " (possible retry loop)"
                ),
            )
        ]
