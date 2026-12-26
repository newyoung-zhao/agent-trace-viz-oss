"""Rule: a tool fails or returns empty, yet the agent keeps going."""

from __future__ import annotations

from collections.abc import Callable

from agent_trace_viz.analyzers.base import Analyzer, Issue, error_excerpt
from agent_trace_viz.parser.models import Span, TraceRun


def failure_detail(span: Span) -> str | None:
    """None for no failure, empty string for a failure without details."""
    disabled = span.atv.get("content_capture") == "disabled"
    if span.status == "error":
        return "" if disabled else error_excerpt((span.error or {}).get("message"))
    if disabled:
        return None
    for event in span.events:
        if event.name == "gen_ai.tool.message" and "content" in event.body:
            content = event.body["content"]
            if content is None or (isinstance(content, str) and not content.strip()):
                return ""
            break
    return None


class SilentToolFailureRule(Analyzer):
    """Flag error/empty tool results that did not stop the run."""

    name = "silent_tool_failure"

    def analyze(
        self, trace: TraceRun, *, detail_for: Callable[[Span], str | None] = failure_detail
    ) -> list[Issue]:
        issues: list[Issue] = []
        last_start = max((s.start_time_ns for s in trace.spans), default=0)
        for span in trace.spans:
            if span.operation != "execute_tool":
                continue
            name = str(span.attributes.get("gen_ai.tool.name") or span.name)
            if last_start <= span.effective_end_ns:
                continue
            detail = detail_for(span)
            if detail is None:
                continue
            if span.status == "error":
                issues.append(
                    Issue(
                        span_id=span.span_id,
                        type="silent_tool_failure",
                        severity="warning",
                        message_zh=f"工具 {name} 调用失败，智能体仍在继续执行。"
                        + (f"错误信息：{detail}" if detail else ""),
                        message=(
                            f"tool '{name}' failed"
                            + (f" ({detail})" if detail else "")
                            + " but the agent continued"
                        ),
                    )
                )
            else:
                issues.append(
                    Issue(
                        span_id=span.span_id,
                        type="silent_tool_failure",
                        severity="warning",
                        message_zh=f"工具 {name} 返回了空结果，智能体仍在继续执行。",
                        message=(f"tool '{name}' returned empty output but the agent continued"),
                    )
                )
        return issues
