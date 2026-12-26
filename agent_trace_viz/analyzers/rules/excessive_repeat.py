"""Rule: the same tool called repeatedly with identical arguments."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

from agent_trace_viz.analyzers.base import Analyzer, Issue
from agent_trace_viz.parser.models import Span, TraceRun

MIN_CONSECUTIVE = 3


def tool_fingerprint(span: Span) -> bytes | None:
    if span.atv.get("content_capture") == "disabled":
        return None
    for event in span.events:
        if event.name == "gen_ai.tool.input":
            args = json.dumps(event.body or {}, sort_keys=True, ensure_ascii=False)
            return hashlib.sha256(args.encode("utf-8", errors="surrogatepass")).digest()
    return None


def _tool_name(span: Span) -> str:
    return str(span.attributes.get("gen_ai.tool.name") or span.name)


class ExcessiveRepeatRule(Analyzer):
    """Flag >=3 consecutive calls of the same tool with the same arguments."""

    name = "excessive_repeat"

    def analyze(
        self, trace: TraceRun, *, fingerprint_for: Callable[[Span], bytes | None] = tool_fingerprint
    ) -> list[Issue]:
        issues: list[Issue] = []
        tools = sorted(
            (s for s in trace.spans if s.operation == "execute_tool"),
            key=lambda s: (s.start_time_ns, s.span_id),
        )
        run: list[Span] = []
        prev: tuple[str, str, bytes] | None = None
        for span in tools:
            args = fingerprint_for(span)
            if args is None:
                issues.extend(self._flush(run))
                run = []
                prev = None
                continue
            key = (span.parent_span_id or "", _tool_name(span), args)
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
        if len(run) < MIN_CONSECUTIVE:
            return []
        first = run[0]
        name = _tool_name(first)
        return [
            Issue(
                span_id=first.span_id,
                type="excessive_repeat",
                severity="warning",
                message_zh=f"连续 {len(run)} 次使用相同参数调用 {name}，可能陷入循环。",
                message=(
                    f"tool '{name}' called {len(run)} times consecutively "
                    "with identical arguments (possible infinite loop)"
                ),
            )
        ]
