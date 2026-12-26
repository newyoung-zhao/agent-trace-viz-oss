"""Run diff alignment unit tests."""

from __future__ import annotations

from typing import Any

from agent_trace_viz.diff import align_runs
from agent_trace_viz.parser.models import Span, SpanEvent, TraceRun


def _span(
    sid: str,
    name: str,
    *,
    operation: str = "chat",
    parent: str | None = None,
    start: int = 0,
    events: list[tuple[str, dict[str, Any]]] | None = None,
    attributes: dict[str, Any] | None = None,
    status: str = "ok",
    tokens: tuple[int, int] | None = None,
) -> Span:
    attrs = dict(attributes or {})
    if tokens:
        attrs["gen_ai.usage.input_tokens"] = tokens[0]
        attrs["gen_ai.usage.output_tokens"] = tokens[1]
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
        attributes=attrs,
        events=[SpanEvent(name=n, timestamp_ns=0, body=b) for n, b in (events or [])],
    )


def _trace(run_id: str, spans: list[Span]) -> TraceRun:
    return TraceRun(run_id=run_id, spans=spans, root_span_ids=[s.span_id for s in spans])


def test_identical_runs_pair_everything() -> None:
    a = _trace(
        "a",
        [
            _span("s0", "agent", operation="invoke_agent", parent=None, start=0),
            _span("s1", "chat gpt-4o-mini", parent="s0", start=1, tokens=(10, 5)),
        ],
    )
    b = _trace(
        "b",
        [
            _span("t0", "agent", operation="invoke_agent", parent=None, start=0),
            _span("t1", "chat gpt-4o-mini", parent="t0", start=1, tokens=(10, 5)),
        ],
    )
    result = align_runs(a, b)
    assert len(result.aligned_pairs) == 2
    assert result.only_in_a == []
    assert result.only_in_b == []
    assert all(p.diff_type == "identical" for p in result.aligned_pairs)


def test_prompt_change_is_detected() -> None:
    a = _trace(
        "a",
        [
            _span("s1", "chat gpt-4o-mini", parent="s0", start=1),
        ],
    )
    b = _trace(
        "b",
        [
            _span(
                "t1",
                "chat gpt-4o-mini",
                parent="t0",
                start=1,
                events=[("gen_ai.user.message", {"role": "user", "content": "new prompt"})],
            ),
        ],
    )
    result = align_runs(a, b)
    assert len(result.aligned_pairs) == 1
    assert result.aligned_pairs[0].diff_type == "prompt_changed"


def test_extra_span_goes_to_single_column() -> None:
    a = _trace(
        "a",
        [
            _span("s0", "agent", operation="invoke_agent", start=0),
            _span("s1", "execute_tool get_weather", operation="execute_tool", parent="s0", start=1),
            _span("s2", "chat gpt-4o-mini", parent="s0", start=2),
        ],
    )
    b = _trace(
        "b",
        [
            _span("t0", "agent", operation="invoke_agent", start=0),
            _span("t1", "chat gpt-4o-mini", parent="t0", start=2),
        ],
    )
    result = align_runs(a, b)
    assert "s1" in result.only_in_a
    assert len(result.aligned_pairs) == 2


def test_tool_spans_align_by_tool_name_and_parent() -> None:
    a = _trace(
        "a",
        [
            _span("s0", "agent", operation="invoke_agent", start=0),
            _span(
                "s1",
                "execute_tool get_weather",
                operation="execute_tool",
                parent="s0",
                start=1,
                attributes={"gen_ai.tool.name": "get_weather"},
            ),
        ],
    )
    b = _trace(
        "b",
        [
            _span("t0", "agent", operation="invoke_agent", start=0),
            _span(
                "t1",
                "execute_tool get_weather",
                operation="execute_tool",
                parent="t0",
                start=1,
                attributes={"gen_ai.tool.name": "get_weather"},
            ),
        ],
    )
    result = align_runs(a, b)
    pair = next(p for p in result.aligned_pairs if p.a_span_id == "s1")
    assert pair.b_span_id == "t1"


def test_token_change_diff_type() -> None:
    a = _trace("a", [_span("s1", "chat gpt-4o-mini", start=1, tokens=(10, 5))])
    b = _trace("b", [_span("t1", "chat gpt-4o-mini", start=1, tokens=(20, 5))])
    result = align_runs(a, b)
    assert result.aligned_pairs[0].diff_type == "tokens_changed"


def test_repeated_steps_align_by_time_even_when_long_prompts_swap() -> None:
    def step(sid: str, start: int, text: str) -> Span:
        return _span(
            sid,
            "plan",
            start=start,
            events=[("gen_ai.user.message", {"content": text * 100_000})],
        )

    a = _trace("a", [step("a2", 2, "B"), step("a1", 1, "A")])
    b = _trace("b", [step("b1", 10, "B"), step("b2", 20, "A")])
    diff = align_runs(a, b)
    assert [(p.a_span_id, p.b_span_id) for p in diff.aligned_pairs] == [("a1", "b1"), ("a2", "b2")]
    assert all(p.diff_type == "prompt_changed" and p.similarity < 1 for p in diff.aligned_pairs)


def test_children_cannot_move_between_repeated_parents() -> None:
    a = _trace(
        "a",
        [
            _span("p1", "step", operation="chain", start=1),
            _span("p2", "step", operation="chain", start=2),
            _span("a", "weather", parent="p1", start=3),
        ],
    )
    b = _trace(
        "b",
        [
            _span("q1", "step", operation="chain", start=1),
            _span("q2", "step", operation="chain", start=2),
            _span("b", "weather", parent="q2", start=3),
        ],
    )
    result = align_runs(a, b)
    assert result.only_in_a == ["a"]
    assert result.only_in_b == ["b"]


def test_operation_and_step_name_both_matter() -> None:
    a = _trace("a", [_span("a", "weather"), _span("b", "travel")])
    b = _trace("b", [_span("c", "weather", operation="chain"), _span("d", "flight")])
    assert not align_runs(a, b).aligned_pairs


def test_assistant_calls_compare_arguments_and_ignore_transient_ids() -> None:
    def step(sid: str, city: str, start: int) -> Span:
        call = {"name": "weather", "id": sid, "arguments": {"city": city}}
        return _span(
            sid,
            "plan",
            start=start,
            events=[
                (
                    "gen_ai.assistant.message",
                    {
                        "content": "Checking weather",
                        "tool_calls": [call],
                        "id": sid,
                    },
                )
            ],
            attributes={"gen_ai.response.id": sid},
        )

    a = _trace("a", [step("s1", "Paris", 1)])
    b = _trace("b", [step("s2", "Paris", 2)])
    b.spans[0].duration_ms = 1000
    b.spans[0].events[0].timestamp_ns = 3000
    assert align_runs(a, b).aligned_pairs[0].diff_type == "identical"
    c = _trace("c", [step("s3", "Rome", 3)])
    assert align_runs(a, c).aligned_pairs[0].diff_type == "tool_args_changed"
    assert a.spans[0].events[0].body["tool_calls"][0]["id"] == "s1"


def test_model_changes_pair_even_when_collector_includes_model_in_name() -> None:
    a = _trace("a", [_span("a", "chat alpha", attributes={"gen_ai.request.model": "alpha"})])
    b = _trace("b", [_span("b", "chat beta", attributes={"gen_ai.request.model": "beta"})])
    assert align_runs(a, b).aligned_pairs[0].diff_type == "model_changed"


def test_different_errors_on_failed_steps_are_visible() -> None:
    a = _trace("a", [_span("a", "forecast", status="error")])
    b = _trace("b", [_span("b", "forecast", status="error")])
    a.spans[0].error = {"message": "unknown city"}
    b.spans[0].error = {"message": "timeout"}
    assert align_runs(a, b).aligned_pairs[0].diff_type == "error_changed"


def _weather(sid: str, city: str, *, start: int = 0, parent: str | None = None) -> Span:
    return _span(
        sid,
        "weather",
        operation="execute_tool",
        start=start,
        parent=parent,
        attributes={"gen_ai.tool.name": "weather", "gen_ai.tool.call.id": sid},
        events=[
            ("gen_ai.tool.input", {"city": city, "options": {"days": 2, "unit": "C"}}),
            ("gen_ai.tool.message", {"content": "sunny", "tool_call_id": sid}),
        ],
    )


def _ask(sid: str, prompt: str, start: int) -> Span:
    return _span(
        sid,
        "plan",
        start=start,
        events=[("gen_ai.user.message", {"id": sid, "role": "user", "content": prompt})],
    )


def test_tool_reorder_insertion_and_json_arguments_preserve_correspondence() -> None:
    a = _trace("a", [_weather("paris", "Paris"), _weather("rome", "Rome")])
    b = _trace(
        "b",
        [
            _weather("new", "Madrid"),
            _weather("first", "Rome"),
            _weather("last", "Paris"),
        ],
    )
    b.spans[2].events[0].body = {
        "input_str": '{"options": {"unit":"C","days":2}, "city":"Paris"}',
        "tool_call_id": "opaque",
    }
    b.spans[1].events[1].body["content"] = "snow"
    result = align_runs(a, b)
    assert [(p.a_span_id, p.b_span_id, p.diff_type) for p in result.aligned_pairs] == [
        ("paris", "last", "identical"),
        ("rome", "first", "tool_result_changed"),
    ]
    assert all(p.match_basis == "arguments" and not p.ambiguous for p in result.aligned_pairs)
    assert result.only_in_b == ["new"]
    reverse = align_runs(b, a)
    assert reverse.only_in_a == ["new"]
    assert [p.b_span_id for p in reverse.aligned_pairs] == ["rome", "paris"]


def test_tool_fallback_pairs_changed_arguments_after_exact_matches() -> None:
    a = _trace("a", [_weather("a1", "Paris", start=1), _weather("a2", "London", start=20)])
    b = _trace("b", [_weather("b1", "Rome", start=1), _weather("b2", "Paris", start=20)])
    match, changed = align_runs(a, b).aligned_pairs
    assert match.b_span_id == "b2" and match.match_basis == "arguments"
    assert changed.b_span_id == "b1" and changed.match_basis == "order"
    assert changed.changed_fields == ["tool_args_changed"]


def test_equal_inputs_use_stable_order_and_mark_only_ambiguous_pairs() -> None:
    a = _trace("a", [_weather("a1", "Paris"), _weather("a2", "Paris"), _weather("a3", "Rome")])
    b = _trace("b", [_weather("b3", "Rome"), _weather("b2", "Paris"), _weather("b1", "Paris")])
    result = align_runs(a, b)
    assert [(p.b_span_id, p.ambiguous) for p in result.aligned_pairs] == [
        ("b2", True),
        ("b1", True),
        ("b3", False),
    ]
    assert all(p.diff_type == "identical" for p in result.aligned_pairs)
    assert result.aligned_pairs[-1].model_dump()["match_basis"] == "arguments"


def test_redacted_inputs_do_not_offer_false_evidence() -> None:
    a = _trace("a", [_weather("a1", "Paris"), _weather("a2", "Rome")])
    b = _trace("b", [_weather("b1", "Rome"), _weather("b2", "Paris")])
    for span in a.spans + b.spans:
        span.atv["content_capture"] = "disabled"
        span.events = []
    result = align_runs(a, b)
    assert all(p.ambiguous and p.match_basis == "order" for p in result.aligned_pairs)
    assert [p.b_span_id for p in result.aligned_pairs] == ["b1", "b2"]


def test_concurrent_prompts_and_serial_insertions() -> None:
    a = _trace("a", [_ask("a1", "Paris", 0), _ask("a2", "London", 1)])
    b = _trace("b", [_ask("b1", "London", 1), _ask("b2", "Paris", 2)])
    pairs = align_runs(a, b).aligned_pairs
    assert [p.b_span_id for p in pairs] == ["b2", "b1"]
    assert all(p.match_basis == "prompt" and p.diff_type == "identical" for p in pairs)

    serial = _trace("a", [_ask("a1", "A", 0), _ask("a2", "B", 10), _ask("a3", "C", 20)])
    inserted = _trace(
        "b",
        [
            _ask("new", "X", 0),
            _ask("b1", "A", 10),
            _ask("b2", "B revised", 20),
            _ask("b3", "C", 30),
        ],
    )
    diff = align_runs(serial, inserted)
    assert diff.only_in_b == ["new"]
    assert [(p.b_span_id, p.match_basis, p.diff_type) for p in diff.aligned_pairs] == [
        ("b1", "prompt", "identical"),
        ("b2", "order", "prompt_changed"),
        ("b3", "prompt", "identical"),
    ]


def test_reordered_serial_prompts_with_an_insertion_match_in_both_directions() -> None:
    a = _trace("a", [_ask(f"a{i}", text, i * 10) for i, text in enumerate("ABA")])
    b = _trace("b", [_ask(f"b{i}", text, i * 10) for i, text in enumerate("BAAX")])
    forward, reverse = align_runs(a, b), align_runs(b, a)
    assert forward.only_in_b == reverse.only_in_a == ["b3"]
    assert [(p.b_span_id, p.ambiguous) for p in forward.aligned_pairs] == [
        ("b1", True),
        ("b0", False),
        ("b2", True),
    ]
    assert [p.b_span_id for p in reverse.aligned_pairs] == ["a1", "a0", "a2"]


def test_replay_links_are_bidirectional_and_beat_structural_matches() -> None:
    a = _trace(
        "a",
        [
            _span("parent", "plan", operation="chain"),
            _span("a1", "choose", parent="parent", attributes={"gen_ai.request.model": "old"}),
            _span("a2", "choose", parent="parent"),
        ],
    )
    b = _trace(
        "b",
        [
            _span("run", "renamed", operation="chain"),
            _span("b2", "choose", parent="run"),
            _span("b1", "different", parent="run", attributes={"gen_ai.request.model": "new"}),
        ],
    )
    b.spans[0].atv["replay_of"] = {"run_id": "a", "span_id": "parent"}
    b.spans[2].atv["replay_of"] = {"run_id": "a", "span_id": "a1"}
    pairs = align_runs(a, b).aligned_pairs
    assert [(p.a_span_id, p.b_span_id, p.match_basis) for p in pairs] == [
        ("parent", "run", "replay"),
        ("a1", "b1", "replay"),
        ("a2", "b2", "step"),
    ]
    assert pairs[1].diff_type == "model_changed"
    assert all(not pair.ambiguous for pair in pairs)
    assert {(p.b_span_id, p.a_span_id, p.match_basis) for p in align_runs(b, a).aligned_pairs} == {
        (p.a_span_id, p.b_span_id, p.match_basis) for p in pairs
    }


def test_replay_hints_never_pair_across_parents_or_conflicting_claims() -> None:
    a = _trace(
        "a",
        [
            _span("p", "first", operation="chain"),
            _span("q", "second", operation="chain"),
            _span("a1", "original", parent="p"),
        ],
    )
    b = _trace(
        "b",
        [
            _span("r", "first", operation="chain"),
            _span("s", "second", operation="chain"),
            _span("b1", "renamed", parent="s"),
        ],
    )
    b.spans[2].atv["replay_of"] = {"run_id": "a", "span_id": "a1"}
    assert align_runs(a, b).only_in_a == ["a1"]
    b.spans[2].parent_span_id = "r"
    b.spans.append(b.spans[2].model_copy(update={"span_id": "b2"}))
    assert align_runs(a, b).only_in_b == ["b1", "b2"]
    b.spans[2].atv = {"replay_of": {"run_id": "wrong", "span_id": "a1"}}
    b.spans[3].atv = {"replay_of": {"run_id": "a", "span_id": ["a1"]}}
    assert align_runs(a, b).only_in_a == ["a1"]


def test_replay_hints_reject_malformed_or_incompatible_targets() -> None:
    a = _trace("a", [_ask("a1", "Paris", 0)])
    b = _trace("b", [_weather("b1", "Paris"), _span("b2", "renamed")])
    b.spans[0].atv["replay_of"] = {"run_id": "a", "span_id": "a1"}
    assert align_runs(a, b).only_in_a == ["a1"]
    b.spans[0].atv.clear()
    b.spans[1].atv["replay_of"] = {"run_id": "a", "span_id": "a1", "extra": ["private"]}
    assert align_runs(a, b).only_in_a == ["a1"]


def test_nested_arguments_preserve_json_types_and_malformed_strings() -> None:
    a = _trace("a", [_weather("a1", "Paris")])
    b = _trace("b", [_weather("b1", "Paris")])
    for left, right in [
        ('{"days":[true]}', '{"days":[1]}'),
        ('{"city":"Rome","city":"Paris"}', '{"city":"Paris"}'),
        ('{"days":1e999}', '{"days":1e888}'),
        ("[" * 2000 + "1" + "]" * 2000, "[" * 2000 + "2" + "]" * 2000),
    ]:
        a.spans[0].events[0].body = {"input_str": left}
        b.spans[0].events[0].body = {"input_str": right}
        diff = align_runs(a, b)
        assert diff.aligned_pairs[0].changed_fields == ["tool_args_changed"]
        assert "Paris" not in diff.model_dump_json()


def test_assistant_raw_and_parsed_calls_ignore_transport_details() -> None:
    raw = {
        "type": "function",
        "id": "one",
        "function": {"name": "weather", "arguments": '{"city": "Rome", "days":2}'},
    }
    parsed = {"name": "weather", "args": {"days": 2, "city": "Rome"}, "id": "two"}
    a = _trace(
        "a", [_span("a", "chat", events=[("gen_ai.assistant.message", {"tool_calls": [raw]})])]
    )
    b = _trace(
        "b", [_span("b", "chat", events=[("gen_ai.assistant.message", {"tool_calls": [parsed]})])]
    )
    pair = align_runs(a, b).aligned_pairs[0]
    assert pair.diff_type == "identical" and pair.match_basis == "step"


def test_many_indistinguishable_calls_are_paired_once_in_order() -> None:
    amount = 2_000
    a = _trace("a", [_weather(f"a{i}", "Paris") for i in range(amount)])
    b = _trace("b", [_weather(f"b{i}", "Paris") for i in range(amount + 1)])
    diff = align_runs(a, b)
    assert len(diff.aligned_pairs) == amount
    assert all(p.ambiguous and p.b_span_id == f"b{i}" for i, p in enumerate(diff.aligned_pairs))
    assert diff.only_in_b == [f"b{amount}"]
