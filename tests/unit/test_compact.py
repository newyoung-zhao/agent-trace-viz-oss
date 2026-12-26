"""Synthetic JSONL fixtures for streaming validation and indexed detail reads."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_trace_viz.parser import compact
from agent_trace_viz.parser.compact import extend_index, load_index
from agent_trace_viz.parser.cost import PricingTable
from agent_trace_viz.parser.loader import _parse_span, load_spans, load_trace
from agent_trace_viz.parser.models import Span


def _record(sid: str, **fields: object) -> bytes:
    data = {
        "run_id": "trip",
        "span_id": sid,
        "start_time_ns": 15,
        "duration_ms": 4,
        "name": "forecast",
        **fields,
    }
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()


def test_count_threshold_preserves_small_order_and_observes_each_record_once(
    tmp_path: Path,
) -> None:
    source = tmp_path / "traces.jsonl"
    pricing = PricingTable({})
    rows = [
        _record(
            f"s{i:04d}",
            start_time_ns=i % 3,
            events=[{"name": "gen_ai.user.message", "timestamp_ns": 3, "body": {"content": i}}],
        )
        for i in reversed(range(1, 1_000))
    ]
    source.write_bytes(b"\n\n".join(rows))
    small = load_index(source, pricing=pricing)
    assert not small.compact and small.trace == load_trace(source, pricing)
    assert small.trace.spans[0].span_id == "s0999"
    assert small.read(source, small.trace.spans) is small.trace.spans

    rows.append(_record("s0000", start_time_ns=0, events=[{"name": "empty", "timestamp_ns": 0}]))
    source.write_bytes(b"\n\n".join(rows))
    assert source.stat().st_size < 2 * 1024 * 1024
    observed = []

    def observe(span: Span) -> None:
        assert span.cost_source == "unavailable" and span.events
        observed.append((span.span_id, span.events[0].body.get("content", 0)))

    index = load_index(source, observe, pricing=pricing)
    assert index.compact and index.trace.n_spans == 1_000
    assert observed == [(f"s{i:04d}", i) for i in reversed(range(1_000))]
    assert list(index.offsets) == [sid for sid, _ in observed]
    order = [(s.start_time_ns, s.span_id) for s in index.trace.spans]
    assert order == sorted(order)
    assert all(not span.events for span in index.trace.spans)
    assert index.trace.total_duration_ms == small.trace.total_duration_ms
    assert load_trace(source, pricing).spans[0].events[0].body["content"] == 999


@pytest.mark.parametrize("size", [(2 << 20) - 1, 2 << 20])
def test_byte_threshold_even_for_a_single_record(tmp_path: Path, size: int) -> None:
    source = tmp_path / "large.jsonl"
    prefix = _record("only", extra="")[:-2]
    source.write_bytes(prefix + b"x" * (size - len(prefix) - 2) + b'"}')
    index = load_index(source, pricing=PricingTable({}))
    assert index.compact == (size == 2 << 20)
    assert bool(index.trace.spans[0].model_extra) != index.compact
    assert index.read(source, index.trace.spans)[0].model_extra


def test_compact_projection_and_priced_reads_are_lossless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compact, "COMPACT_BYTES", 1)
    pricing = PricingTable(
        {"fixture": {"result": {"input_per_1k": 2, "cached_input_per_1k": 1, "output_per_1k": 3}}}
    )
    attrs = {
        "gen_ai.request.model": "request",
        "gen_ai.response.model": "result",
        "gen_ai.tool.name": "weather",
        "gen_ai.usage.input_tokens": 12,
        "gen_ai.usage.output_tokens": 0,
    }
    markers = {
        "museum_demo": "zh-CN",
        "replay_mode": "executed",
        "replay_provider": "demo",
        "content_capture": "full",
    }
    first = _record(
        "chat",
        operation="chat",
        parent_span_id="root",
        trace_id="private trace",
        status="error",
        error={"message": "private detail"},
        events=[
            {"name": "gen_ai.user.message", "timestamp_ns": 15, "body": {"content": "私密\u2028☀"}}
        ],
        attributes={**attrs, "private": "private metadata"},
        atv={**markers, "usage": {"prompt_cache_hit_tokens": 5}, "notes": ["private note"]},
        private_extra={"value": "private field"},
    )
    second = _record(
        "root",
        start_time_ns=0,
        parent_span_id="outside",
        atv={"cost_source": "reported", "cost_usd": 0},
    )
    source = tmp_path / "mixed.jsonl"
    prefix = b"\r\n  " + first + b"\r\n \r\n"
    source.write_bytes(prefix + second)
    full = load_trace(source, pricing)
    index = load_index(source, pricing=pricing)
    assert index.offsets == {"chat": 2, "root": len(prefix)}
    assert index.trace.root_span_ids == ["root"]
    assert index.trace.total_cost_usd == full.total_cost_usd == 0.019
    assert index.trace.token_coverage == index.trace.cost_coverage == "complete"
    root, chat = index.trace.spans
    assert root.atv == {"cost_source": "reported", "cost_usd": 0}
    assert chat.atv == {**markers, "cost_source": "computed", "cost_usd": 0.019}
    assert chat.attributes == attrs
    assert not chat.events and chat.error is None and chat.trace_id is None
    assert "private" not in index.trace.model_dump_json()
    assert "private_extra" not in chat.model_fields_set
    assert chat.status == "error" and chat.parent_span_id == "root"
    opened = Mock(wraps=compact._open_regular)
    monkeypatch.setattr(compact, "_open_regular", opened)
    assert index.read(source, []) == []
    opened.assert_not_called()
    restored = index.read(source, [chat, root, chat])
    opened.assert_called_once()
    assert restored == [*full.spans, full.spans[0]]
    assert not chat.events and "cost_estimate" in restored[0].atv


def test_compact_rejects_unstructured_marker_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compact, "COMPACT_SPANS", 1)
    source = tmp_path / "odd.jsonl"
    source.write_bytes(
        _record(
            "a",
            atv={"content_capture": ["private"], "replay_provider": {"text": "private"}},
            attributes={"gen_ai.request.model": {"private": True}, "gen_ai.tool.name": ["private"]},
        )
    )
    index = load_index(source, pricing=PricingTable({}))
    assert "private" not in index.trace.model_dump_json()
    assert "private" in index.read(source, index.trace.spans)[0].model_dump_json()


@pytest.mark.parametrize(
    "invalid",
    [
        b'{"private":',
        b'{"name":"private"}',
        _record(""),
        _record("b", run_id="another"),
        _record("a"),
        _record("b", parent_span_id="a"),
        _record("b", attributes={"gen_ai.usage.output_tokens": -1}),
        _record("b", events=[{"name": "private", "timestamp_ns": -3}]),
        _record("b", extra={"nested": float("nan")}),
        _record("b", extra={"nested": float("inf")}),
        _record("b", extra=["overflow"]).replace(b'"overflow"', b"1e999"),
    ],
    ids=[
        "syntax",
        "missing",
        "blank",
        "mixed",
        "duplicate",
        "cycle",
        "usage",
        "event",
        "nan",
        "inf",
        "overflow",
    ],
)
def test_invalid_data_has_same_safe_errors_as_full_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: bytes
) -> None:
    monkeypatch.setattr(compact, "COMPACT_SPANS", 1)
    source = tmp_path / "bad.jsonl"
    source.write_bytes(_record("a", parent_span_id="b") + b"\n\n" + invalid)
    pricing = PricingTable({})
    with pytest.raises(ValueError) as expected:
        load_trace(source, pricing)
    with pytest.raises(ValueError) as actual:
        load_index(source, pricing=pricing)
    assert str(expected.value) == str(actual.value)
    assert "private" not in str(actual.value).replace(str(source), "")


def test_detail_read_rejects_symlinks_and_changed_record_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compact, "COMPACT_SPANS", 1)
    source = tmp_path / "source.jsonl"
    source.write_bytes(_record("a"))
    pricing = PricingTable({})
    index = load_index(source, pricing=pricing)
    alternate = source.rename(tmp_path / "renamed.jsonl")
    source.symlink_to(alternate)
    with pytest.raises(OSError):
        index.read(source, index.trace.spans)
    with pytest.raises(OSError):
        load_index(source, pricing=pricing)
    alternate.write_bytes(_record("b"))
    with pytest.raises(ValueError, match="changed"):
        index.read(alternate, index.trace.spans)


@pytest.mark.parametrize("threshold", [1, 3, 10], ids=["compact", "crossing", "small"])
def test_append_only_decodes_new_records_and_preserves_old_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threshold: int
) -> None:
    monkeypatch.setattr(compact, "COMPACT_SPANS", threshold)
    source = tmp_path / "append.jsonl"
    pricing = PricingTable({})
    existing = _record(
        "child",
        parent_span_id="late-parent",
        start_time_ns=500,
        extra="private original",
        atv={"cost_source": "reported", "cost_usd": 0.3},
    )
    prefix = b"\n" + existing + b"\r\n" + _record("other", name="计划") + b"\n"
    source.write_bytes(prefix)
    previous = load_index(source, pricing=pricing)
    before = previous.trace.model_dump_json()
    offsets = previous.offsets.copy()
    parent = _record("late-parent", start_time_ns=2, duration_ms=30)
    first = _record(
        "a",
        start_time_ns=2,
        events=[{"name": "input", "timestamp_ns": 2, "body": {"content": "new input"}}],
        atv={"cost_source": "reported", "cost_usd": 0.2},
    )
    with source.open("ab") as output:
        output.write(parent + b"\n\n" + first + b"\n")
    observed = []

    def observe(span: Span) -> None:
        observed.append((span.span_id, span.cost_usd, len(span.events)))

    with monkeypatch.context() as patch:
        parsed = Mock(wraps=_parse_span)
        patch.setattr(compact, "_parse_span", parsed)
        result = extend_index(source, previous, observe)
        assert parsed.call_count == 2
    assert result is not None
    assert observed == [("late-parent", 0.0, 0), ("a", 0.2, 1)]
    assert previous.trace.model_dump_json() == before and previous.offsets == offsets
    rebuilt = load_index(source, pricing=pricing)
    assert result.trace == rebuilt.trace and result.offsets == rebuilt.offsets
    assert result.trace.total_cost_usd == 0.5
    assert result.trace.root_span_ids == ["other", "late-parent", "a"]
    assert result.offsets["late-parent"] == len(prefix)
    assert [s.span_id for s in result.file_order().spans] == list(result.offsets)
    assert result.read(source, result.file_order().spans) == load_trace(source, pricing).spans
    if result.compact:
        assert [s.span_id for s in result.trace.spans] == ["a", "late-parent", "other", "child"]
        assert "private original" not in result.trace.model_dump_json()
    else:
        assert result.file_order() is result.trace
        assert list(result.iter_file(source)) == result.trace.spans
    with source.open("ab") as output:
        output.write(_record("later", parent_span_id="a") + b"\n")
    second = extend_index(source, result)
    assert second is not None and second.trace == load_index(source, pricing=pricing).trace
    assert result.trace.n_spans == 4


def test_append_crossing_byte_threshold_does_not_strip_original_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "size.jsonl"
    line = _record("original", extra="private detail") + b"\n"
    source.write_bytes(line)
    monkeypatch.setattr(compact, "COMPACT_BYTES", len(line) + 1)
    previous = load_index(source, pricing=PricingTable({}))
    with source.open("ab") as output:
        output.write(b"\n")
    updated = extend_index(source, previous)
    assert updated is not None and updated.compact
    assert not previous.compact and "private detail" in previous.trace.model_dump_json()
    assert "private detail" not in updated.trace.model_dump_json()


@pytest.mark.parametrize(
    "change", ["same", "replace", "rewrite", "truncate", "old-tail", "new-tail"]
)
def test_append_verifies_identity_prefix_and_line_boundaries_before_observing(
    tmp_path: Path, change: str
) -> None:
    path = tmp_path / "trace.jsonl"
    prefix = _record("a") + (b"" if change == "old-tail" else b"\n")
    path.write_bytes(prefix)
    index = load_index(path, pricing=PricingTable({}))
    appended = _record("b") + b"\n"
    if change == "replace":
        path.rename(tmp_path / "old.jsonl")
        path.write_bytes(prefix + appended)
    elif change == "rewrite":
        path.write_bytes(prefix.replace(b"forecast", b"sunshine") + appended)
    elif change == "truncate":
        path.write_bytes(prefix[:10])
    elif change == "old-tail":
        path.write_bytes(prefix + b"\n" + appended)
    elif change == "new-tail":
        path.write_bytes(prefix + appended + b'{"span_id":')
    observed = Mock()
    assert extend_index(path, index, observed) is None
    observed.assert_not_called()


@pytest.mark.parametrize(
    "suffix",
    [
        _record("a"),
        _record("b", run_id="other"),
        _record("b", parent_span_id="a"),
        _record("b", extra=float("nan")),
        b'{"invalid":',
    ],
    ids=["duplicate", "mixed", "cycle", "nonfinite", "malformed"],
)
def test_invalid_append_falls_back_without_mutating_old_state(
    tmp_path: Path, suffix: bytes
) -> None:
    path = tmp_path / "trace.jsonl"
    path.write_bytes(_record("a", parent_span_id="b") + b"\n")
    old = load_index(path, pricing=PricingTable({}))
    with path.open("ab") as output:
        output.write(suffix + b"\n")
    assert extend_index(path, old) is None
    assert old.trace.n_spans == 1 and old.offsets == {"a": 0}
    assert old.trace.root_span_ids == ["a"]
    with pytest.raises(ValueError):
        load_index(path, pricing=PricingTable({}))


def test_compact_stream_checks_ids_and_never_reprices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compact, "COMPACT_BYTES", 1)
    path = tmp_path / "stream.jsonl"
    before = _record("z", atv={"replay_of": {"run_id": "private"}})
    after = _record("a", name="天气", extra="payload")
    path.write_bytes(before + b"\r\n\n" + after + b"\n")
    index = load_index(path, pricing=PricingTable({}))
    a, z = index.trace.spans
    assert isinstance(a, Span) and isinstance(z, Span)
    assert z.atv["replay_of"] is True and "private" not in index.trace.model_dump_json()
    assert a.events is not z.events and a.atv is not z.atv and a.attributes is not z.attributes
    a.model_fields_set.clear()
    assert "span_id" in z.model_fields_set
    priced = Mock(side_effect=AssertionError("unexpected repricing"))
    monkeypatch.setattr(compact, "_price_span", priced)
    assert list(index.iter_file(path)) == load_spans(path)
    for invalid in (after + b"\n" + before, before, before + b"\n" + after + b"\n" + _record("x")):
        path.write_bytes(invalid)
        with pytest.raises(ValueError, match="changed"):
            list(index.iter_file(path))
    priced.assert_not_called()
