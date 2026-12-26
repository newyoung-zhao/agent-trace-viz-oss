"""Rule: cumulative prompt tokens approaching the model context limit."""

from __future__ import annotations

from agent_trace_viz.analyzers.base import Analyzer, Issue, Severity
from agent_trace_viz.parser.models import Span, TraceRun

WARN_RATIO = 0.80
ERROR_RATIO = 0.95

# context window (tokens) per normalized model family; unknown models are skipped
CONTEXT_WINDOWS: dict[str, int] = {
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4.1": 1_048_576,
    "gpt-4-turbo": 128_000,
    "gpt-4": 128_000,
    "gpt-3.5-turbo": 16_384,
    "o3": 200_000,
    "claude-opus-4": 200_000,
    "claude-sonnet-4": 200_000,
    "claude-haiku-3.5": 200_000,
    "gemini-2.0-flash": 1_048_576,
    "gemini-1.5-pro": 2_097_152,
    "deepseek-chat": 128_000,
    "deepseek-reasoner": 128_000,
    "qwen-max": 32_000,
    "qwen-plus": 131_072,
}


def _normalize_model(span: Span) -> str:
    raw = span.attributes.get("gen_ai.response.model") or span.attributes.get(
        "gen_ai.request.model"
    )
    name = str(raw or "unknown").lower()
    for family in CONTEXT_WINDOWS:
        if name.startswith(family):
            return family
    return name


class ContextOverflowRule(Analyzer):
    """Flag model families whose single-call context approaches the limit.

    A chat span's ``input_tokens`` already includes the accumulated history, so
    the current context size of one call is ``input + output`` of that call.
    Summing across calls would double-count; instead we track the per-family
    peak and report the span where the context came closest to the window.
    """

    name = "context_overflow"

    def analyze(self, trace: TraceRun) -> list[Issue]:
        # family -> (peak_tokens, ratio, span)
        peak: dict[str, tuple[int, float, Span]] = {}
        for span in sorted(trace.spans, key=lambda s: (s.start_time_ns, s.span_id)):
            if span.operation != "chat":
                continue
            family = _normalize_model(span)
            limit = CONTEXT_WINDOWS.get(family)
            if limit is None:
                continue
            used = (span.input_tokens or 0) + (span.output_tokens or 0)
            ratio = used / limit
            prev = peak.get(family)
            if prev is None or ratio > prev[1]:
                peak[family] = (used, ratio, span)

        issues: list[Issue] = []
        for family, (used, ratio, span) in peak.items():
            if ratio >= ERROR_RATIO:
                severity: Severity = "error"
            elif ratio >= WARN_RATIO:
                severity = "warning"
            else:
                continue
            limit = CONTEXT_WINDOWS[family]
            issues.append(
                Issue(
                    span_id=span.span_id,
                    type="context_overflow",
                    severity=severity,
                    message_zh=f"{family} 的上下文峰值约为 {used:,} Token，占 {limit:,} 上限的 {ratio:.0%}。",
                    message=(
                        f"{family} peak context ~{used:,} tokens "
                        f"({ratio:.0%} of {limit:,} window)"
                    ),
                )
            )
        return issues
