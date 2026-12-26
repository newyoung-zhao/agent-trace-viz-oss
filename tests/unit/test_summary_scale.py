"""Summary invariants for deep, wide and partial traces."""

from agent_trace_viz.parser.models import Span, TraceRun
from agent_trace_viz.parser.summary import build_summary, critical_path


def _step(sid: str, parent: str | None = None, start: int = 0) -> Span:
    return Span(
        run_id="trip",
        span_id=sid,
        name="plan",
        parent_span_id=parent,
        operation="chain",
        start_time_ns=start * 1_000_000,
        end_time_ns=5_000_000_000,
    )


def test_many_roots_keep_first_longest_in_record_order() -> None:
    spans = [_step(f"r{i}", start=i + 1) for i in range(2000)]
    spans.extend([_step("first"), _step("second")])
    trace = TraceRun(run_id="trip", spans=spans, root_span_ids=[s.span_id for s in reversed(spans)])
    assert [step["span_id"] for step in critical_path(trace)] == ["first"]
    assert build_summary(trace)["totals"]["max_depth"] == 0


def test_deep_partial_chain_can_arrive_child_first() -> None:
    spans = [_step(str(i), str(i - 1), start=i) for i in reversed(range(2000))]
    trace = TraceRun(run_id="trip", spans=spans, root_span_ids=["0"])
    summary = build_summary(trace)
    assert summary["totals"]["max_depth"] == 1999
    assert [s["span_id"] for s in summary["critical_path"]] == [str(i) for i in range(2000)]


def test_shuffled_branches_reuse_their_shared_parent_depth() -> None:
    spans = [
        _step("leaf", "branch", 2),
        _step("root"),
        _step("deep", "other", 3),
        _step("branch", "root", 1),
        _step("other", "branch", 2),
    ]
    trace = TraceRun(run_id="trip", spans=spans, root_span_ids=["root"])
    assert build_summary(trace)["totals"]["max_depth"] == 3


def test_in_memory_cycle_counts_one_lap_and_stops() -> None:
    # The JSONL loader rejects cycles. A direct Python caller can still supply one.
    spans = [_step("leaf", "a", 1), _step("a", "b"), _step("b", "a")]
    summary = build_summary(TraceRun(run_id="trip", spans=spans))
    assert summary["totals"]["max_depth"] == 3
    assert [s["span_id"] for s in summary["critical_path"]] == ["a", "b"]
