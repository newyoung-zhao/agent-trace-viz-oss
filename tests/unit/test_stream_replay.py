"""Indexed single-step replay, using only small synthetic recordings."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_trace_viz import replay
from agent_trace_viz.parser import compact
from agent_trace_viz.parser.compact import TraceIndex, load_index
from agent_trace_viz.parser.cost import PricingTable
from agent_trace_viz.parser.loader import load_spans, load_trace
from agent_trace_viz.parser.models import Span
from agent_trace_viz.replay import Edit, ReplayError, Reply, replay_indexed, replay_trace

RATES = PricingTable({"local": {"fixture": {"input_per_1k": 1, "output_per_1k": 2}}})


@pytest.fixture
def answer(monkeypatch: pytest.MonkeyPatch) -> Mock:
    reply = Reply("Sunny", "fixture", "stop", {"prompt_tokens": 11, "completion_tokens": 4})
    mock = Mock(return_value=reply)
    monkeypatch.setattr(replay, "_answer", mock)
    monkeypatch.setattr(
        replay, "time", SimpleNamespace(time_ns=lambda: 900, perf_counter_ns=lambda: 7)
    )
    return mock


@pytest.fixture
def source() -> Iterator[Path]:
    # Completion order differs from start time. The reviewed step is in the middle.
    chat = {
        "run_id": "outing",
        "parent_span_id": "root",
        "name": "weather",
        "operation": "chat",
        "attributes": {
            "gen_ai.request.model": "fixture",
            "gen_ai.usage.input_tokens": 6,
            "gen_ai.usage.output_tokens": 2,
        },
        "events": [
            {"name": "gen_ai.user.message", "timestamp_ns": 13, "body": {"content": "Rain?"}},
            {"name": "gen_ai.assistant.message", "timestamp_ns": 20, "body": {"content": "Yes"}},
        ],
    }
    records = [
        {
            **chat,
            "span_id": "other",
            "start_time_ns": 12,
            "extra_field": {"nested": ["☂"]},
            "atv": {"notes": ["carry over"], "cost_usd": 50, "cost_source": "computed"},
        },
        {
            **chat,
            "span_id": "selected",
            "start_time_ns": 11,
            "atv": {"cost_source": "reported", "cost_usd": 2, "input_message_count": 1},
        },
        {
            "run_id": "outing",
            "span_id": "root",
            "name": "trip",
            "operation": "chain",
            "start_time_ns": 1,
            "status": "error",
            "error": {"message": "No tickets"},
            "atv": {"cost_source": "reported", "cost_usd": 0},
        },
    ]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "source.jsonl"
        path.write_text("\n\n".join(map(json.dumps, records)), encoding="utf-8")
        yield path


def _review(source: Path) -> tuple[TraceIndex, Span]:
    index = load_index(source, pricing=RATES)
    header = next(s for s in index.trace.spans if s.span_id == "selected")
    return index, index.read(source, [header])[0]


@pytest.mark.parametrize("use_compact", [False, True])
def test_indexed_matches_full_replay(
    use_compact: bool, source: Path, answer: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compact, "COMPACT_SPANS", 1 if use_compact else 100)
    original = source.read_bytes()
    index, span = _review(source)
    assert index.compact is use_compact
    edits = [Edit(index=0, content="Sun?")]
    expected = source.with_name("full.jsonl")
    target = source.with_name("indexed.jsonl")
    replay_trace(load_trace(source, RATES), "selected", edits, "demo", expected, run_id="new")
    answer.reset_mock()
    actions = []
    results = []
    iter_file = TraceIndex.iter_file

    def stream(self: TraceIndex, path: Path, *, priced: bool = False) -> Iterator[Span]:
        assert priced
        for record in iter_file(self, path, priced=priced):
            actions.append(record.span_id)
            yield record

    def verify() -> None:
        assert not target.exists()
        index.verify(source)
        actions.append(f"verify:{answer.call_count}")

    def receive(step: Span) -> None:
        assert not target.exists()
        actions.append("result")
        index.price(step)
        results.append(step)

    monkeypatch.setattr(TraceIndex, "iter_file", stream)
    result = replay_indexed(
        source, index, span, edits, "demo", target, run_id="new", verify=verify, on_result=receive
    )
    assert result == "new"
    assert actions == ["other", "selected", "verify:0", "root", "result", "verify:1"]
    answer.assert_called_once_with("demo", [replay.Turn("user", "Sun?")])
    assert source.read_bytes() == original
    assert target.read_bytes() == expected.read_bytes()
    other, selected, root = load_spans(target)
    assert other.cost_usd == 0.01
    assert other.model_extra == {"extra_field": {"nested": ["☂"]}}
    assert other.atv["notes"] == ["carry over"]
    assert root.error == {"message": "No tickets"} and root.cost_source == "reported"
    for step in (other, selected, root):
        assert step.atv["replay_of"] == {"run_id": "outing", "span_id": step.span_id}
        assert step.atv["replay_mode"] == ("executed" if step is selected else "copied")
    assert results == [load_trace(target, RATES).spans[1]]
    assert results[0].cost_usd == 0.019
    assert span.cost_usd == 2 and span.events[0].body["content"] == "Rain?"
    assert all(s.run_id == "outing" and "replay_of" not in s.atv for s in index.trace.spans)


@pytest.mark.parametrize("before_call", [True, False])
def test_source_change_aborts_publication(
    before_call: bool, source: Path, answer: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compact, "COMPACT_SPANS", 1)
    index, span = _review(source)
    target = source.with_name("replay.jsonl")

    def verify() -> None:
        if before_call == (answer.call_count == 0):
            with source.open("a", encoding="utf-8") as stream:
                stream.write("\n")
        index.verify(source)

    with pytest.raises(ValueError, match="Recording changed"):
        replay_indexed(source, index, span, [], "demo", target, verify=verify)
    assert answer.call_count == (0 if before_call else 1)
    assert list(source.parent.iterdir()) == [source]


def test_existing_symlink_and_racing_writer_are_preserved(source: Path, answer: Mock) -> None:
    index, span = _review(source)
    target = source.with_name("replay.jsonl")
    target.symlink_to("missing.jsonl")
    for path in (source, target):
        with pytest.raises(FileExistsError):
            replay_indexed(
                source, index, span, [], "demo", path, verify=lambda: index.verify(source)
            )
    answer.assert_not_called()
    assert target.is_symlink()
    target.unlink()

    def race() -> None:
        if answer.called:
            target.write_text("competitor", encoding="utf-8")

    with pytest.raises(FileExistsError):
        replay_indexed(source, index, span, [], "demo", target, verify=race)
    answer.assert_called_once()
    assert target.read_text(encoding="utf-8") == "competitor"
    assert set(source.parent.iterdir()) == {source, target}


@pytest.mark.parametrize("failure", ["provider", "fsync", "result", "truncated"])
def test_unfinished_replay_is_discarded(
    failure: str, source: Path, answer: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compact, "COMPACT_SPANS", 1)
    index, span = _review(source)
    target = source.with_name("replay.jsonl")
    receive = Mock()
    if failure == "provider":
        answer.side_effect = replay.ProviderError("unavailable")
    elif failure == "fsync":
        monkeypatch.setattr(replay, "os", SimpleNamespace(fsync=Mock(side_effect=OSError())))
    elif failure == "result":
        receive.side_effect = ValueError("result")
    else:
        # Simulate a short read even when the caller's snapshot check misses it.
        source.write_bytes(source.read_bytes().rsplit(b"\n\n", 1)[0])
    with pytest.raises((replay.ProviderError, OSError, ValueError)):
        replay_indexed(
            source, index, span, [], "demo", target, verify=lambda: None, on_result=receive
        )
    answer.assert_called_once()
    assert receive.call_count == (1 if failure == "result" else 0)
    assert list(source.parent.iterdir()) == [source]


def test_wrong_or_stale_step_never_reaches_provider(source: Path, answer: Mock) -> None:
    index, span = _review(source)
    target = source.with_name("replay.jsonl")
    for changes, code in [
        ({"span_id": "missing"}, "span_not_found"),
        ({"run_id": "another"}, "span_not_found"),
        ({"name": "edited"}, "trace_changed"),
    ]:
        stale = span.model_copy(update=changes)
        with pytest.raises(ReplayError, match=code):
            replay_indexed(
                source, index, stale, [], "demo", target, verify=lambda: index.verify(source)
            )
    answer.assert_not_called()
    assert list(source.parent.iterdir()) == [source]
