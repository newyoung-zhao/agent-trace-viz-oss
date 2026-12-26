"""Anti-pattern rule unit tests."""

from __future__ import annotations

from agent_trace_viz.analyzers import run_analyzers
from agent_trace_viz.analyzers.base import Analyzer, Issue
from agent_trace_viz.parser.models import Span, TraceRun


def _span(
    sid: str,
    name: str,
    *,
    operation: str = "chat",
    parent: str | None = None,
    start: int = 0,
    status: str = "ok",
    error: dict | None = None,
    attributes: dict | None = None,
    events: list[dict] | None = None,
) -> Span:
    return Span(
        run_id="r",
        span_id=sid,
        parent_span_id=parent,
        name=name,
        operation=operation,  # type: ignore[arg-type]
        start_time_ns=start * 1_000_000,
        end_time_ns=(start + 10) * 1_000_000,
        duration_ms=10.0,
        status=status,  # type: ignore[arg-type]
        error=error,
        attributes=dict(attributes or {}),
        events=[{"name": n, "timestamp_ns": 0, "body": b} for n, b in (events or [])],
    )


def _trace(spans: list[Span]) -> TraceRun:
    return TraceRun(run_id="r", spans=spans, root_span_ids=[])


def _tool_span(sid: str, start: int, output: str = "ok result") -> Span:
    return _span(
        sid,
        f"execute_tool get_weather {sid}",
        operation="execute_tool",
        parent="root",
        start=start,
        attributes={"gen_ai.tool.name": "get_weather"},
        events=[
            ("gen_ai.tool.input", {"city": "beijing"}),
            ("gen_ai.tool.message", {"role": "tool", "content": output}),
        ],
    )


def test_excessive_repeat_flags_three_identical_calls() -> None:
    trace = _trace(
        [
            _span("r", "agent", operation="invoke_agent", start=0),
            _tool_span("s1", 1),
            _tool_span("s2", 2),
            _tool_span("s3", 3),
        ]
    )
    issues = [i for i in run_analyzers(trace) if i.type == "excessive_repeat"]
    assert len(issues) == 1
    assert issues[0].span_id == "s1"
    assert "get_weather" in issues[0].message
    assert "3 times" in issues[0].message
    assert "连续 3 次使用相同参数调用 get_weather" in (issues[0].message_zh or "")


def test_excessive_repeat_ignores_different_args() -> None:
    span = _span(
        "s1",
        "execute_tool get_weather",
        operation="execute_tool",
        parent="root",
        start=1,
        attributes={"gen_ai.tool.name": "get_weather"},
        events=[("gen_ai.tool.input", {"city": "beijing"})],
    )
    other = _span(
        "s2",
        "execute_tool get_weather",
        operation="execute_tool",
        parent="root",
        start=2,
        attributes={"gen_ai.tool.name": "get_weather"},
        events=[("gen_ai.tool.input", {"city": "shanghai"})],
    )
    issues = [i for i in run_analyzers(_trace([span, other, span.model_copy(update={"span_id": "s3", "start_time_ns": 3_000_000, "end_time_ns": 3_010_000})])) if i.type == "excessive_repeat"]
    assert issues == []


def test_context_overflow_warns_at_80_percent() -> None:
    # gpt-4o window = 128k; a single call at 103k input = 80.5% -> peak warning
    spans = [
        _span(
            "s1",
            "chat gpt-4o",
            start=1,
            attributes={
                "gen_ai.response.model": "gpt-4o",
                "gen_ai.usage.input_tokens": 50_000,
                "gen_ai.usage.output_tokens": 0,
            },
        ),
        _span(
            "s2",
            "chat gpt-4o",
            start=2,
            attributes={
                "gen_ai.response.model": "gpt-4o",
                "gen_ai.usage.input_tokens": 103_000,
                "gen_ai.usage.output_tokens": 0,
            },
        ),
    ]
    issues = [i for i in run_analyzers(_trace(spans)) if i.type == "context_overflow"]
    assert len(issues) == 1
    assert issues[0].span_id == "s2"
    assert issues[0].severity == "warning"
    assert "103,000" in issues[0].message


def test_context_overflow_skips_unknown_model() -> None:
    span = _span(
        "s1",
        "chat mystery-model",
        start=1,
        attributes={
            "gen_ai.response.model": "mystery-model",
            "gen_ai.usage.input_tokens": 999_999,
            "gen_ai.usage.output_tokens": 0,
        },
    )
    issues = [i for i in run_analyzers(_trace([span])) if i.type == "context_overflow"]
    assert issues == []


def test_silent_tool_failure_flags_error_and_empty() -> None:
    trace = _trace(
        [
            _span("r", "agent", operation="invoke_agent", start=0),
            _tool_span("s1", 1, output=""),
            _tool_span("s2", 2, output="ok"),
            _tool_span("s2", 2, output=""),
            _span("s3", "chat gpt-4o-mini", parent="root", start=20),
        ]
    )
    trace.spans[1].status = "error"
    trace.spans[1].error = {"type": "RuntimeError", "message": "boom"}
    issues = [i for i in run_analyzers(trace) if i.type == "silent_tool_failure"]
    assert len(issues) == 2
    messages = " | ".join(i.message for i in issues)
    assert "returned empty output" in messages
    assert "failed (boom)" in messages


def test_excessive_retry_flags_repeated_step() -> None:
    trace = _trace(
        [
            _span("r", "agent", operation="invoke_agent", start=0),
            _span("s1", "chat gpt-4o-mini", parent="r", start=1),
            _span("s2", "chat gpt-4o-mini", parent="r", start=2),
            _span("s3", "chat gpt-4o-mini", parent="r", start=3),
        ]
    )
    issues = [i for i in run_analyzers(trace) if i.type == "excessive_retry"]
    assert len(issues) == 1
    assert issues[0].span_id == "s1"
    assert "3 times" in issues[0].message
    assert "运行了 3 次，请检查重试逻辑" in (issues[0].message_zh or "")


def test_retry_streak_is_reported_when_a_tool_breaks_it() -> None:
    spans = [
        _span(f"c{i}", "chat", parent="root", start=i * 20)
        for i in range(3)
    ]
    spans.extend([_tool_span("tool", 60), _span("answer", "chat", parent="root", start=80)])
    issues = [issue for issue in run_analyzers(_trace(spans)) if issue.type == "excessive_retry"]
    assert len(issues) == 1
    assert issues[0].span_id == "c0"
    assert "3 times" in issues[0].message
    assert "运行了 3 次，请检查重试逻辑" in (issues[0].message_zh or "")


def test_disabled_capture_skips_content_checks_but_keeps_real_tool_errors() -> None:
    hidden = "[content capture disabled]"
    prompt = ("gen_ai.user.message", {"role": "user", "content": hidden})
    tools = [_tool_span(f"t{i}", i * 20, output="") for i in range(3)]
    for tool in tools:
        tool.events[0].body = {"content": hidden}
    spans = [
        *tools,
        _span("c1", "chat", start=60, events=[prompt]),
        _span("c2", "chat", start=80, events=[prompt]),
    ]
    for span in spans:
        span.atv["content_capture"] = "disabled"
    assert run_analyzers(_trace(spans)) == []
    tools[0].status = "error"
    tools[0].error = {"type": "RuntimeError", "message": hidden}
    issues = run_analyzers(_trace(spans))
    assert [(issue.type, issue.span_id) for issue in issues] == [("silent_tool_failure", "t0")]


def test_disabled_tool_breaks_a_run_of_identical_calls() -> None:
    tools = [_tool_span(f"t{i}", i * 20) for i in range(6)]
    tools[2].atv["content_capture"] = "disabled"
    issues = [issue for issue in run_analyzers(_trace(tools)) if issue.type == "excessive_repeat"]
    assert len(issues) == 1
    assert issues[0].span_id == "t3"
    assert "3 times" in issues[0].message
    assert "连续 3 次使用相同参数调用 get_weather" in (issues[0].message_zh or "")


def test_clean_run_has_no_issues() -> None:
    trace = _trace(
        [
            _span("r", "agent", operation="invoke_agent", start=0),
            _span("s1", "chat gpt-4o-mini", parent="r", start=1),
            _tool_span("s2", 2),
            _span("s3", "chat gpt-4o-mini", parent="r", start=3),
        ]
    )
    assert run_analyzers(trace) == []


class _StubRule(Analyzer):
    name = "stub"

    def analyze(self, trace: TraceRun) -> list[Issue]:
        return [Issue(span_id="s1", type="stub", severity="info", message="x")]


def test_run_analyzers_accepts_explicit_rules() -> None:
    trace = _trace([_span("s1", "chat gpt-4o-mini", start=1)])
    issues = run_analyzers(trace, rules=(_StubRule(),))
    assert len(issues) == 1
    assert issues[0].type == "stub"


def _dur(span: Span, duration_ms: float, start: int) -> Span:
    return span.model_copy(
        update={
            "duration_ms": duration_ms,
            "start_time_ns": start * 1_000_000,
            "end_time_ns": (start + int(duration_ms)) * 1_000_000,
        }
    )


def test_duplicate_prompt_flags_identical_requests() -> None:
    prompt = ("gen_ai.user.message", {"role": "user", "content": "what is the weather?"})
    spans = [
        _span("c1", "chat gpt-4o", start=1, attributes={"gen_ai.request.model": "gpt-4o"}, events=[prompt]),
        _span("c2", "chat gpt-4o", start=2, attributes={"gen_ai.request.model": "gpt-4o"}, events=[prompt]),
    ]
    issues = [i for i in run_analyzers(_trace(spans)) if i.type == "duplicate_prompt"]
    assert len(issues) == 1
    assert issues[0].span_id == "c1"
    assert issues[0].severity == "info"
    assert "2 times" in issues[0].message


def test_duplicate_prompt_ignores_different_prompts() -> None:
    spans = [
        _span("c1", "chat gpt-4o", start=1, events=[("gen_ai.user.message", {"role": "user", "content": "a"})]),
        _span("c2", "chat gpt-4o", start=2, events=[("gen_ai.user.message", {"role": "user", "content": "b"})]),
    ]
    assert [i for i in run_analyzers(_trace(spans)) if i.type == "duplicate_prompt"] == []


def test_latency_outlier_needs_a_peer_group() -> None:
    spans = [
        _dur(_span("c1", "chat gpt-4o", start=1), 300.0, 1),
        _dur(_span("c2", "chat gpt-4o", start=2), 320.0, 2),
    ]
    assert [i for i in run_analyzers(_trace(spans)) if i.type == "latency_outlier"] == []


def test_latency_outlier_flags_the_slow_peer() -> None:
    spans = [
        _dur(_span("c1", "chat gpt-4o", start=1), 100.0, 1),
        _dur(_span("c2", "chat gpt-4o", start=2), 110.0, 2),
        _dur(_span("c3", "chat gpt-4o", start=3), 105.0, 3),
        _dur(_span("c4", "chat gpt-4o", start=4), 95.0, 4),
        _dur(_span("c5", "chat gpt-4o", start=5), 900.0, 5),
    ]
    issues = [i for i in run_analyzers(_trace(spans)) if i.type == "latency_outlier"]
    assert len(issues) == 1
    assert issues[0].span_id == "c5"
    assert "median" in issues[0].message


def test_error_cascade_flags_repeated_failures_under_one_parent() -> None:
    spans = [
        _span("r", "agent", operation="invoke_agent", start=0),
        _span("s1", "execute_tool a", operation="execute_tool", parent="r", start=1,
              status="error", error={"type": "ToolError"}),
        _span("s2", "execute_tool b", operation="execute_tool", parent="r", start=2,
              status="error", error={"type": "TimeoutError"}),
    ]
    issues = [i for i in run_analyzers(_trace(spans)) if i.type == "error_cascade"]
    assert len(issues) == 1
    assert issues[0].span_id == "r"
    assert issues[0].severity == "error"
    assert "ToolError" in issues[0].message


def test_error_cascade_ignores_a_single_failure() -> None:
    spans = [
        _span("r", "agent", operation="invoke_agent", start=0),
        _span("s1", "execute_tool a", operation="execute_tool", parent="r", start=1,
              status="error", error={"type": "ToolError"}),
    ]
    assert [i for i in run_analyzers(_trace(spans)) if i.type == "error_cascade"] == []


def test_unrecorded_arguments_and_results_are_not_evidence_of_a_loop_or_failure() -> None:
    tools = [_span(f"t{i}", "lookup", operation="execute_tool", start=i * 20) for i in range(3)]
    trace = _trace([*tools, _span("reply", "answer", start=70)])
    assert not any(
        i.type in {"excessive_repeat", "silent_tool_failure"} for i in run_analyzers(trace)
    )
