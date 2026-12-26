"""Compact pair pages must have the same content and order as full trace comparisons."""

from __future__ import annotations

import gc
from typing import Any
from weakref import ref

import pytest

from agent_trace_viz.diff import align_runs
from agent_trace_viz.diff.indexed import Evidence, IndexedDiff, build_evidence, compare_indexed
from agent_trace_viz.parser.models import Operation, Span, SpanEvent, TraceRun


def _span(
    key: str,
    start: int = 0,
    *,
    name: str = "plan",
    operation: Operation = "chat",
    parent: str | None = None,
    attrs: dict[str, Any] | None = None,
    events: tuple[tuple[str, dict[str, Any]], ...] = (),
    atv: dict[str, Any] | None = None,
) -> Span:
    return Span(
        span_id=key,
        run_id=key[0],
        parent_span_id=parent,
        name=name,
        operation=operation,
        start_time_ns=start,
        end_time_ns=start + 10,
        status="ok",
        events=[
            SpanEvent(name="gen_ai." + kind, timestamp_ns=start, body=data) for kind, data in events
        ],
        attributes=attrs or {},
        atv=atv or {},
    )


def _headers(trace: TraceRun) -> TraceRun:
    keep = {"gen_ai.request.model", "gen_ai.response.model", "gen_ai.tool.name"}
    return trace.model_copy(
        update={
            "spans": [
                span.model_copy(
                    update={
                        "events": [],
                        "atv": {},
                        "error": None,
                        "attributes": {k: v for k, v in span.attributes.items() if k in keep},
                    }
                )
                for span in trace.spans
            ]
        }
    )


def _check(a: TraceRun, b: TraceRun) -> IndexedDiff:
    expected = align_runs(a, b)
    before = (a.model_dump_json(), b.model_dump_json())
    evidence_a, evidence_b = build_evidence(iter(a.spans)), build_evidence(iter(b.spans))
    result = compare_indexed(_headers(a), _headers(b), evidence_a, evidence_b)
    assert before == (a.model_dump_json(), b.model_dump_json())
    assert result.run_a == a.run_id and result.run_b == b.run_id
    assert result.only_in_a == expected.only_in_a
    assert result.only_in_b == expected.only_in_b
    assert list(result.aligned_pairs) == expected.aligned_pairs
    assert result.aligned_pairs[::-2] == expected.aligned_pairs[::-2]
    assert list(result.changed_indices) == [
        i for i, pair in enumerate(expected.aligned_pairs) if pair.changed_fields
    ]
    if expected.aligned_pairs:
        assert result.aligned_pairs[-1] == expected.aligned_pairs[-1]
        assert result.aligned_pairs.is_changed(-1) == bool(
            expected.aligned_pairs[-1].changed_fields
        )
    with pytest.raises(IndexError):
        _ = result.aligned_pairs[len(result.aligned_pairs)]
    return result


@pytest.mark.parametrize("stride", [0, 2, 12])
def test_unsorted_repeated_prompts_and_insertions(stride: int) -> None:
    def trace(run: str, items: str) -> TraceRun:
        return TraceRun(
            run_id=run,
            spans=[
                _span(f"{run}{i}", i * stride, events=(("user.message", {"content": text}),))
                for i, text in reversed(list(enumerate(items)))
            ],
        )

    a, b = trace("a", "ABAQ"), trace("b", "BXAAQ")
    _check(a, b)
    _check(b, a)
    for span in b.spans:
        span.atv["content_capture"] = "disabled"
    _check(a, b)


def test_tool_inputs_reorder_and_do_not_cross_parents() -> None:
    def trace(run: str, items: list[dict[str, Any]]) -> TraceRun:
        return TraceRun(
            run_id=run,
            spans=[
                _span(run + "parent", operation="chain"),
                _span(run + "other_parent", 50, operation="chain"),
                *[
                    _span(
                        run + str(i),
                        10 + i,
                        operation="execute_tool",
                        name=run + " forecast",
                        parent=run + ("parent" if i < 4 else "other_parent"),
                        attrs={"gen_ai.tool.name": "weather", "gen_ai.tool.call.id": run},
                        events=(
                            ("tool.input", data),
                            ("tool.message", {"content": "雪", "tool_call_id": run}),
                        ),
                    )
                    for i, data in enumerate(items)
                ],
            ],
        )

    a = trace("a", [{"days": 1}, {"days": 2}, {"days": 1}, {"days": True}, {"city": "Kyoto"}])
    b = trace("b", [{"days": True}, {"input_str": '{"days":1}'}, {"days": 2}, {"city": "Kyoto"}])
    compared = _check(a, b)
    assert compared.only_in_a == ["a4"]
    assert any(pair.ambiguous for pair in compared.aligned_pairs)
    _check(b, a)


def test_all_field_differences_and_type_sensitive_tool_arguments() -> None:
    def record(run: str, flag: int | bool) -> Span:
        span = _span(
            run,
            attrs={"gen_ai.request.model": run, "gen_ai.usage.extra": run, "extra": run},
            events=(
                ("user.message", {"content": run}),
                (
                    "assistant.message",
                    {
                        "content": run,
                        "tool_calls": [{"name": "forecast", "args": {"days": [flag]}}],
                    },
                ),
                ("tool.message", {"content": run}),
            ),
        )
        if run == "b":
            span.status = "error"
            span.error = {"type": "LookupError", "message": "offline"}
        return span

    a = TraceRun(run_id="a", spans=[record("a", True)])
    b = TraceRun(run_id="b", spans=[record("b", 1)])
    pair = _check(a, b).aligned_pairs[0]
    assert pair.changed_fields == [
        "status_changed",
        "error_changed",
        "prompt_changed",
        "tool_args_changed",
        "tool_result_changed",
        "response_changed",
        "model_changed",
        "tokens_changed",
        "changed",
    ]
    assert pair.similarity == 0 and pair.diff_type == "status_changed"


def test_numeric_aliases_and_volatile_arguments_follow_full_diff_semantics() -> None:
    a = _span(
        "a",
        attrs={"gen_ai.response.id": "a", "custom": {"a": True, "b": [-0.0]}},
        events=(
            (
                "assistant.message",
                {
                    "id": "1",
                    "content": 1.0,
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": "c1",
                            "function": {"name": "find", "arguments": '{"x":5}'},
                        }
                    ],
                },
            ),
        ),
    )
    b = _span(
        "b",
        attrs={"custom": {"b": [0], "a": 1}},
        events=(
            (
                "assistant.message",
                {"id": "2", "tool_calls": [{"name": "find", "args": {"x": 5}}], "content": True},
            ),
        ),
    )
    result = _check(TraceRun(run_id="a", spans=[a]), TraceRun(run_id="b", spans=[b]))
    assert not result.changed_indices
    b.events[0].body["tool_calls"][0]["args"]["x"] = 5.0
    changed = _check(TraceRun(run_id="a", spans=[a]), TraceRun(run_id="b", spans=[b]))
    assert changed.aligned_pairs[0].changed_fields == ["tool_args_changed"]


def test_only_valid_replay_links_mark_executed_steps() -> None:
    a = TraceRun(run_id="a", spans=[_span(f"a{i}", i) for i in (3, 1, 0, 2)])
    b = TraceRun(
        run_id="b",
        spans=[
            _span(
                f"b{i}",
                i,
                name="replay",
                atv={
                    "replay_mode": "executed" if i in {1, 3} else "copied",
                    "replay_of": {"run_id": "a", "span_id": f"a{i}"},
                },
            )
            for i in (1, 3, 2, 0)
        ],
    )
    for forward in (_check(a, b), _check(b, a)):
        assert forward.replay_index == 1 and forward.executed_indices == {1, 3}
        assert forward.is_executed(3) and not forward.is_executed(0)
    # A copied link in one direction cannot validate a different executed origin.
    for span in a.spans:
        span.atv.update(
            {
                "replay_mode": "copied",
                "replay_of": {"run_id": "b", "span_id": "b" + span.span_id[1:]},
            }
        )
    for span in b.spans:
        span.atv["replay_of"]["run_id"] = "other"
    wrong = _check(a, b)
    assert wrong.replay_index is None and not wrong.executed_indices
    b.spans[0].atv["replay_of"] = {"run_id": "a", "span_id": "a2"}
    b.spans[1].atv["replay_of"] = {"run_id": "a", "span_id": ["a3"]}
    _check(a, b)


def test_snapshot_append_does_not_copy_payloads_or_modify_older_evidence() -> None:
    span = _span("a1", events=(("user.message", {"content": "private-marker" * 10000}),))
    original = TraceRun(run_id="a", spans=[span])
    headers = _headers(original)
    record_ref, event_ref = ref(span), ref(span.events[0])
    evidence = Evidence()
    evidence.observe(span)
    del span, original
    gc.collect()
    assert record_ref() is None and event_ref() is None
    assert len(evidence._data) < 200 and b"private-marker" not in evidence._data

    snapshot = evidence.copy()
    second = _span("a2", 20, name="new")
    snapshot.observe(second)
    updated = TraceRun(run_id="a", spans=[*headers.spans, second])
    assert len(evidence) == 1 and len(snapshot) == 2
    result = compare_indexed(headers, updated, evidence, snapshot)
    assert result.only_in_b == ["a2"] and result.aligned_pairs[0].diff_type == "identical"
    with pytest.raises(ValueError, match="Evidence count"):
        compare_indexed(headers, updated, evidence, evidence)


def test_empty_and_repeated_sibling_pages() -> None:
    a = TraceRun(run_id="a", spans=[_span(f"a{i}") for i in range(1000)])
    b = TraceRun(run_id="b", spans=[_span(f"b{i}") for i in range(1001)])
    _check(TraceRun(run_id="empty"), b)
    result = _check(a, b)
    assert len(result.aligned_pairs) == 1000 and result.only_in_b == ["b1000"]
    assert [p.b_span_id for p in result.aligned_pairs[994:997]] == ["b994", "b995", "b996"]
