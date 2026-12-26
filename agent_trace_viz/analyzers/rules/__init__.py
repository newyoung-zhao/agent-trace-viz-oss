"""Anti-pattern rules. Each rule inspects a whole run and returns issues."""

from agent_trace_viz.analyzers.base import Analyzer
from agent_trace_viz.analyzers.rules.context_overflow import ContextOverflowRule
from agent_trace_viz.analyzers.rules.duplicate_prompt import DuplicatePromptRule
from agent_trace_viz.analyzers.rules.error_cascade import ErrorCascadeRule
from agent_trace_viz.analyzers.rules.excessive_repeat import ExcessiveRepeatRule
from agent_trace_viz.analyzers.rules.excessive_retry import ExcessiveRetryRule
from agent_trace_viz.analyzers.rules.latency_outlier import LatencyOutlierRule
from agent_trace_viz.analyzers.rules.silent_tool_failure import SilentToolFailureRule

ALL_RULES: tuple[Analyzer, ...] = (
    ExcessiveRepeatRule(),
    ContextOverflowRule(),
    SilentToolFailureRule(),
    ExcessiveRetryRule(),
    ErrorCascadeRule(),
    LatencyOutlierRule(),
    DuplicatePromptRule(),
)

__all__ = [
    "ALL_RULES",
    "ContextOverflowRule",
    "DuplicatePromptRule",
    "ErrorCascadeRule",
    "ExcessiveRepeatRule",
    "ExcessiveRetryRule",
    "LatencyOutlierRule",
    "SilentToolFailureRule",
]
