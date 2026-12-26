"""Compact analysis must agree with the original file, including issue order."""

from __future__ import annotations

import gc
import weakref
from typing import Any

from agent_trace_viz.analyzers import Issue, run_analyzers
from agent_trace_viz.analyzers.compact import CompactAnalysis
from agent_trace_viz.analyzers.rules import ALL_RULES
from agent_trace_viz.parser.models import Operation, Span, SpanEvent, TraceRun


def _step(
    key: str,
    start: int,
    *,
    operation: Operation = "chat",
    duration: int = 10,
    events: tuple[tuple[str, dict[str, Any]], ...] = (),
    parent: str | None = "root",
    error: dict[str, Any] | None = None,
    disabled: bool = False,
) -> Span:
    attrs: dict[str, Any] = {}
    if operation == "execute_tool":
        attrs["gen_ai.tool.name"] = "forecast"
    elif operation == "chat":
        attrs = {
            "gen_ai.request.model": "weather",
            "gen_ai.response.model": "gpt-4o",
            "gen_ai.usage.input_tokens": 110_000,
            "gen_ai.usage.output_tokens": 10,
        }
    return Span(
        run_id="trip",
        span_id=key,
        name=operation,
        operation=operation,
        parent_span_id=parent,
        start_time_ns=start * 1_000_000,
        end_time_ns=(start + duration) * 1_000_000,
        status="error" if error is not None else "ok",
        error=error,
        attributes=attrs,
        events=[
            SpanEvent(name="gen_ai." + name, timestamp_ns=start * 1_000_000, body=body)
            for name, body in events
        ],
        atv={"content_capture": "disabled" if disabled else "full"},
    )


def _check(spans: list[Span]) -> list[Issue]:
    full = TraceRun(run_id="trip", spans=spans)
    snapshot = full.model_dump_json()
    analysis = CompactAnalysis()
    stripped = []
    for span in full.spans:
        analysis.observe(span)
        stripped.append(
            span.model_copy(
                update={
                    "events": [],
                    "error": None,
                    "atv": {"content_capture": span.atv["content_capture"]},
                }
            )
        )
    stripped.sort(key=lambda s: (s.start_time_ns, s.span_id))
    compact = TraceRun(run_id="trip", spans=stripped)
    sorted_snapshot = compact.model_dump_json()
    actual = analysis.issues(compact)
    assert actual == run_analyzers(full)
    assert analysis.issues(compact) == actual
    assert compact.model_dump_json() == sorted_snapshot
    assert full.model_dump_json() == snapshot
    return actual


def test_all_rules_in_original_order_with_tied_timestamps() -> None:
    prompt = (
        ("system.message", {"content": "Be brief."}),
        ("user.message", {"content": "天气如何？"}),
        ("assistant.message", {"content": "Sunny."}),
    )
    args = {"city": "Oslo", "options": {"days": 2, "metric": True}}
    reordered = {"options": {"metric": True, "days": 2}, "city": "Oslo"}
    spans = [
        _step("z", 100, events=prompt),
        _step(
            "late",
            50,
            operation="execute_tool",
            events=(("tool.input", args),),
            error={"type": "Timeout", "message": "Too slow"},
        ),
        _step("slow", 150, duration=500, events=prompt),
        _step(
            "early",
            10,
            operation="execute_tool",
            events=(("tool.input", reordered), ("tool.message", {"content": "  "})),
        ),
        _step("a", 100, events=prompt),
        _step(
            "middle",
            30,
            operation="execute_tool",
            events=(("tool.input", args),),
            error={"type": "LookupError", "message": "Unavailable"},
        ),
        _step("last", 200, events=prompt),
        _step("root", 0, duration=700, parent=None, operation="invoke_agent"),
    ]
    issues = _check(spans)
    assert list(dict.fromkeys(i.type for i in issues)) == [rule.name for rule in ALL_RULES]
    assert [i.span_id for i in issues if i.type == "silent_tool_failure"] == [
        "late",
        "early",
        "middle",
    ]
    assert "LookupError, Timeout" in next(i.message for i in issues if i.type == "error_cascade")
    assert issues[-1].span_id == "z" and "weather" in issues[-1].message
    assert issues[0].span_id == "early"


def test_missing_recordings_and_untrusted_flags_are_not_evidence() -> None:
    events = (("tool.input", {"city": "Oslo"}), ("tool.message", {"content": ""}))
    spans = [
        _step("a", 1, operation="execute_tool", events=events, disabled=True),
        _step("b", 20, operation="execute_tool", events=(("tool.input", {}),)),
        _step("c", 40, operation="execute_tool", events=(("tool.message", {"content": []}),)),
        _step(
            "d", 60, operation="text_completion", events=(("user.message", {"content": "Where?"}),)
        ),
        _step(
            "e",
            80,
            operation="generate_content",
            events=(("user.message", {"content": "Where?"}),),
            disabled=True,
        ),
    ]
    for span in spans:
        span.atv.update(
            {
                "prompt_fingerprint": "forged",
                "tool_fingerprint": "forged",
                "empty_output": True,
                "_tool_failures": {"b": "forged"},
            }
        )
    assert _check(spans) == []
    assert _check([]) == []


def test_absent_parent_and_bounded_failure_summaries() -> None:
    first = _step(
        "z",
        10,
        operation="execute_tool",
        parent="missing",
        error={"type": "Timeout", "message": "late\n" + "x" * 5000 + "private-marker"},
    )
    second = _step(
        "a",
        10,
        operation="execute_tool",
        parent="missing",
        error={"type": "Error", "message": "Authorization: private-marker"},
    )
    third = _step(
        "c",
        11,
        operation="execute_tool",
        parent="missing",
        error={"type": "Limit" * 1000, "message": {"data": "private-marker"}},
    )
    issues = _check([first, second, third, _step("final", 100, parent=None, operation="chain")])
    assert next(i.span_id for i in issues if i.type == "error_cascade") == "z"
    assert "late" in issues[0].message and "…" in issues[0].message
    for issue in issues:
        for message in (issue.message, issue.message_zh or ""):
            assert "private-marker" not in message and "\n" not in message
            assert len(message) < 400


def test_observation_releases_spans_and_payloads() -> None:
    analysis = CompactAnalysis()
    payload = "private-marker" * 10_000
    chat = _step("chat", 1, events=(("user.message", {"content": payload}),))
    tool = _step(
        "tool",
        2,
        operation="execute_tool",
        events=(
            ("tool.input", {"query": payload}),
            ("tool.message", {"content": payload}),
        ),
    )
    refs = [weakref.ref(obj) for obj in (chat, tool, *chat.events, *tool.events)]
    analysis.observe(chat)
    analysis.observe(tool)
    del chat, tool, payload
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert "private-marker" not in repr(vars(analysis))
    assert [len(value) for value in analysis._fingerprints.values()] == [32, 32]
