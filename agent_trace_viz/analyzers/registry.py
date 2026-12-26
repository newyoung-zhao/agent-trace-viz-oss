"""Run every configured analyzer over a trace."""

from __future__ import annotations

from agent_trace_viz.analyzers.base import Analyzer, Issue
from agent_trace_viz.analyzers.rules import ALL_RULES
from agent_trace_viz.parser.models import TraceRun


def run_analyzers(trace: TraceRun, rules: tuple[Analyzer, ...] | None = None) -> list[Issue]:
    """Collect issues from all rules (or an explicit subset), in rule order."""
    active = rules if rules is not None else ALL_RULES
    issues: list[Issue] = []
    for rule in active:
        issues.extend(rule.analyze(trace))
    return issues
