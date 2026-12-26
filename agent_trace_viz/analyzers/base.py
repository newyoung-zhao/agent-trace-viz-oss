"""Base classes for anti-pattern analyzers."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel

from agent_trace_viz.parser.models import TraceRun

Severity = Literal["info", "warning", "error"]

_CREDENTIAL = re.compile(
    r"\bbearer\s+|(?:authorization|cookie|api.?key|password|secret|token)\s*[\"']?\s*[:=]",
    re.IGNORECASE,
)


def error_excerpt(value: object, limit: int = 256) -> str:
    """Keep display text bounded. Never stringify a structured error payload."""
    if not isinstance(value, str):
        return ""
    text = value[:limit]
    if _CREDENTIAL.search(text):
        return "[redacted]"
    text = "".join(c if c.isprintable() else " " for c in text)
    return text if len(value) <= limit else text[:-1] + "…"


class Issue(BaseModel):
    span_id: str | None = None
    type: str
    severity: Severity = "warning"
    message: str
    message_zh: str | None = None


class Analyzer(ABC):
    """One anti-pattern rule; implement ``analyze`` to inspect a whole run."""

    name: str = "base"

    @abstractmethod
    def analyze(self, trace: TraceRun) -> list[Issue]:
        """Return every issue this rule finds in the run."""
        raise NotImplementedError
