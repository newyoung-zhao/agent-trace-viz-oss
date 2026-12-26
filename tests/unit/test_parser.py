"""Parser + manual collector unit tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_trace_viz import ManualCollector, trace_run
from agent_trace_viz.parser.indexer import build_forest
from agent_trace_viz.parser.loader import load_trace

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "traces"


def test_load_simple_chat(tmp_path: Path) -> None:
    trace = load_trace(FIXTURES / "simple_chat.jsonl")
    assert trace.run_id == "simple_chat"
    assert trace.n_spans == 3
    assert trace.root_span_ids == ["s0"]
    assert trace.total_duration_ms == 6000.0
    # s1: 15 in / 9 out on gpt-4o-mini -> 15e-3*0.00015 + 9e-3*0.0006
    s1 = next(s for s in trace.spans if s.span_id == "s1")
    assert s1.input_tokens == 15
    assert s1.output_tokens == 9
    assert abs(s1.cost_usd - (0.00015 * 15 / 1000 + 0.0006 * 9 / 1000)) < 1e-9
    assert s1.atv["cost_source"] == "computed"
    assert abs(trace.total_cost_usd - sum(s.cost_usd for s in trace.spans)) < 1e-9


def test_load_with_error_span() -> None:
    trace = load_trace(FIXTURES / "with_error.jsonl")
    error_spans = [s for s in trace.spans if s.status == "error"]
    assert len(error_spans) == 2
    assert error_spans[0].error is not None
    # no tokens -> cost unavailable
    assert error_spans[0].atv["cost_source"] == "unavailable"
    assert trace.total_cost_usd == 0.0


def test_build_forest() -> None:
    trace = load_trace(FIXTURES / "agent_with_tools.jsonl")
    roots = build_forest(trace)
    assert len(roots) == 1
    root = roots[0]
    assert root.span.name == "AgentExecutor"
    assert len(root.children) == 3
    assert [c.span.operation for c in root.children] == [
        "chat",
        "execute_tool",
        "chat",
    ]


def test_manual_collector_writes_jsonl(tmp_path: Path) -> None:
    out = tmp_path / "manual.jsonl"
    collector = ManualCollector(out, run_id="manual_run")
    with collector.span("chat gpt-4o-mini", operation="chat", model="gpt-4o-mini") as s:
        s.add_message("user", "hello")
        s.add_message("assistant", "hi")
        s.set_tokens(10, 20)
    trace = load_trace(out)
    assert trace.run_id == "manual_run"
    assert trace.n_spans == 1
    span = trace.spans[0]
    assert span.operation == "chat"
    assert len(span.events) == 2
    assert span.input_tokens == 10
    assert span.atv["cost_source"] == "computed"
    assert span.cost_usd > 0


def test_manual_collector_marks_error(tmp_path: Path) -> None:
    out = tmp_path / "manual_error.jsonl"
    collector = ManualCollector(out)
    try:
        with collector.span("failing", operation="chain"):
            raise ValueError("boom")
    except ValueError:
        pass
    trace = load_trace(out)
    assert trace.spans[0].status == "error"
    assert trace.spans[0].error == {"type": "ValueError", "message": "boom"}


def test_trace_run_context(tmp_path: Path) -> None:
    out = tmp_path / "trace_run.jsonl"
    with (
        trace_run(str(out), run_id="ctx_run") as collector,
        collector.span(
            "chat",
            operation="chat",
            model="gpt-4o-mini",
        ) as s,
    ):
        s.set_tokens(5, 5)
    trace = load_trace(out)
    assert trace.run_id == "ctx_run"
    assert trace.n_spans == 2
    assert trace.root_span_ids == [trace.spans[1].span_id]


def test_manual_collector_automatically_nests_spans(tmp_path: Path) -> None:
    out = tmp_path / "nested.jsonl"
    collector = ManualCollector(out, run_id="nested_run")
    with (
        collector.span("root", operation="invoke_agent") as root,
        collector.span("child", operation="chain") as child,
    ):
        assert child.parent_span_id == root.span_id
    trace = load_trace(out)
    child_span = next(span for span in trace.spans if span.name == "child")
    root_span = next(span for span in trace.spans if span.name == "root")
    assert child_span.parent_span_id == root_span.span_id


def test_loader_reports_line_and_rejects_mixed_or_duplicate_runs(tmp_path: Path) -> None:
    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text('{"run_id": "x"}\nnot-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"malformed\.jsonl:1"):
        load_trace(malformed)

    fixture = (FIXTURES / "simple_chat.jsonl").read_text(encoding="utf-8").splitlines()
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(fixture[0] + "\n" + fixture[0] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate span_id"):
        load_trace(duplicate)

    mixed = tmp_path / "mixed.jsonl"
    first = fixture[0]
    second = fixture[1].replace('"run_id":"simple_chat"', '"run_id":"another"')
    if second == fixture[1]:
        second = fixture[1].replace('"run_id": "simple_chat"', '"run_id": "another"')
    mixed.write_text(first + "\n" + second + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="multiple run_id"):
        load_trace(mixed)
