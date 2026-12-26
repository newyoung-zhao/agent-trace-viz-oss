"""Collector behavior that does not require any provider adapters."""

from __future__ import annotations

from asyncio import CancelledError
from dataclasses import dataclass
from pathlib import Path

import pytest

from agent_trace_viz import ManualCollector
from agent_trace_viz.collectors.base import to_jsonable
from agent_trace_viz.parser.loader import load_trace


def test_manual_errors_and_cancellation_are_finalized_once(tmp_path: Path) -> None:
    out = tmp_path / "manual.jsonl"
    collector = ManualCollector(out)
    with collector.span("explicit") as span:
        span.end()
    with collector.span("handled") as span:
        span.set_error("LookupError", "unknown city")
    with pytest.raises(CancelledError), collector.span("cancelled"):
        raise CancelledError()
    spans = load_trace(out).spans
    assert [s.status for s in spans] == ["ok", "error", "error"]
    assert spans[1].error == {"type": "LookupError", "message": "unknown city"}
    assert spans[2].error and spans[2].error["type"] == "CancelledError"


def test_safe_serialization_bounds_input_and_handles_cycles() -> None:
    @dataclass
    class Node:
        child: Node | None = None

    root = Node()
    root.child = root
    assert to_jsonable(root) == {"child": "<Node:cycle>"}
    assert to_jsonable(range(100), max_items=2) == [0, 1, "<truncated:98-items>"]
    assert to_jsonable([float("nan"), float("inf")]) == [None, None]
