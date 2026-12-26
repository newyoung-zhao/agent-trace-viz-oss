"""Collect the evidence needed by built-in rules before dropping span payloads."""

from __future__ import annotations

from agent_trace_viz.analyzers.base import Issue
from agent_trace_viz.analyzers.rules import (
    ALL_RULES,
    DuplicatePromptRule,
    ErrorCascadeRule,
    ExcessiveRepeatRule,
    SilentToolFailureRule,
)
from agent_trace_viz.analyzers.rules.duplicate_prompt import MODEL_OPERATIONS, prompt_fingerprint
from agent_trace_viz.analyzers.rules.error_cascade import error_kind
from agent_trace_viz.analyzers.rules.excessive_repeat import tool_fingerprint
from agent_trace_viz.analyzers.rules.silent_tool_failure import failure_detail
from agent_trace_viz.parser.models import Span, TraceRun


class CompactAnalysis:
    """One pass over a recording, followed by analysis of its compact spans.

    Keep evidence separate from user-controlled span metadata. Only span IDs,
    digests, bounded error summaries and the original order survive observe().
    """

    def __init__(self) -> None:
        self._order: list[str] = []
        self._fingerprints: dict[str, bytes] = {}
        self._tool_failures: dict[str, str] = {}
        self._error_types: dict[str, str] = {}

    def copy(self) -> CompactAnalysis:
        """Fork immutable evidence for a tentative append without changing readers."""
        result = CompactAnalysis()
        result._order = self._order.copy()
        result._fingerprints = self._fingerprints.copy()
        result._tool_failures = self._tool_failures.copy()
        result._error_types = self._error_types.copy()
        return result

    def observe(self, span: Span) -> None:
        """Observe one full span in file order. Never retain the span itself."""
        key = span.span_id
        self._order.append(key)
        if span.status == "error" and span.parent_span_id:
            self._error_types[key] = error_kind(span)
        if span.operation == "execute_tool":
            detail = failure_detail(span)
            if detail is not None:
                self._tool_failures[key] = detail
            digest = tool_fingerprint(span)
        elif span.operation in MODEL_OPERATIONS:
            digest = prompt_fingerprint(span)
        else:
            return
        if digest is not None:
            self._fingerprints[key] = digest

    def issues(self, trace: TraceRun) -> list[Issue]:
        """Run the same rules as full analysis without mutating the time-sorted trace."""
        # Some rules iterate in file order, others use stable time sorts. Ties
        # must therefore see the same span sequence as a full JSONL load.
        by_id = {s.span_id: s for s in trace.spans}
        ordered = trace.model_copy(update={"spans": [by_id[key] for key in self._order]})

        def fingerprint(span: Span) -> bytes | None:
            return self._fingerprints.get(span.span_id)

        result: list[Issue] = []
        for rule in ALL_RULES:
            if isinstance(rule, (DuplicatePromptRule, ExcessiveRepeatRule)):
                result.extend(rule.analyze(ordered, fingerprint_for=fingerprint))
            elif isinstance(rule, SilentToolFailureRule):
                result.extend(
                    rule.analyze(ordered, detail_for=lambda s: self._tool_failures.get(s.span_id))
                )
            elif isinstance(rule, ErrorCascadeRule):
                result.extend(
                    rule.analyze(ordered, kind_for=lambda s: self._error_types[s.span_id])
                )
            else:
                result.extend(rule.analyze(ordered))
        return result
