"""Offline OTLP fixtures. Every identifier and message is synthetic."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from agent_trace_viz.diff.aligner import align_runs
from agent_trace_viz.otel import import_otel
from agent_trace_viz.parser.loader import load_trace

_START = 2**60 + 1
_A = "a" * 32
_B = "b" * 32
_ID = "1" * 16
_PARENT = "2" * 16


def _value(data: Any) -> dict[str, Any]:
    if isinstance(data, list):
        return {"arrayValue": {"values": [_value(item) for item in data]}}
    if isinstance(data, dict):
        return {"kvlistValue": {"values": _attrs(data)}}
    if isinstance(data, bool):
        return {"boolValue": data}
    if isinstance(data, float):
        return {"doubleValue": data}
    if isinstance(data, int):
        return {"intValue": str(data)}
    return {"stringValue": data}


def _attrs(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"key": key, "value": _value(value)} for key, value in data.items()]


def _span(trace: str = _A, attrs: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    return {
        "traceId": trace,
        "spanId": _ID,
        "name": "chat gpt-4o-mini",
        "startTimeUnixNano": str(_START),
        "endTimeUnixNano": _START + 1_234_567,
        "attributes": _attrs(attrs or {}),
        **fields,
    }


def _batch(*rows: dict[str, Any]) -> dict[str, Any]:
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": _attrs({"service.name": "private-marker"})},
                "scopeSpans": [{"scope": {"name": "private-marker"}, "spans": rows}],
            }
        ]
    }


def _event(name: str, attrs: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "timeUnixNano": str(_START + 23), "attributes": _attrs(attrs)}


def test_structured_messages_history_and_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ATV_PRICING_FILE", raising=False)
    messages = [
        {"role": "user", "parts": [{"type": "text", "content": "天气如何？"}]},
        {
            "role": "assistant",
            "parts": [
                {"type": "tool_call", "name": "forecast", "id": "c1", "arguments": {"city": "Oslo"}}
            ],
        },
        {"role": "tool", "parts": [{"type": "tool_call_response", "id": "c1", "response": "Rain"}]},
    ]
    attrs = {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": "gpt-4o-mini",
        "gen_ai.system_instructions": [{"type": "text", "content": "Be brief"}],
        "gen_ai.input.messages": messages,
        "gen_ai.output.messages": json.dumps(
            [
                {
                    "role": "assistant",
                    "finish_reason": "stop",
                    "parts": [{"type": "text", "content": "Bring a coat."}],
                }
            ]
        ),
        "gen_ai.usage.input_tokens": 100,
        "gen_ai.usage.output_tokens": 20,
        "gen_ai.usage.cache_read.input_tokens": 10,
        "http.request.header.authorization": "private-marker",
        "gen_ai.extra.property": "private-marker",
    }
    source = tmp_path / "pretty.json"
    row = _span(
        _A.upper(),
        attrs,
        parentSpanId=_PARENT,
        status={"code": 1},
        events=[_event("gen_ai.user.message", {"content": "duplicate"})],
    )
    source.write_text(json.dumps(_batch(row), ensure_ascii=False, indent=2), encoding="utf-8")
    [path] = import_otel(source, tmp_path / "runs")
    assert path.name == f"otel-{_A}.jsonl"
    assert "private-marker" not in path.read_text(encoding="utf-8")
    run = load_trace(path)
    [span] = run.spans
    assert run.run_id == span.trace_id == _A
    assert span.parent_span_id == _PARENT and run.root_span_ids == [_ID]
    assert span.status == "ok" and span.operation == "chat"
    assert span.start_time_ns == _START and span.duration_ms == 1.234567
    assert span.atv["framework"] == "opentelemetry"
    assert span.atv["usage"] == {"prompt_cache_hit_tokens": 10}
    assert span.atv["input_message_count"] == 4
    assert [e.body["role"] for e in span.events] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert span.events[1].body["content"] == "天气如何？"
    assert span.events[2].body["tool_calls"] == [
        {"id": "c1", "name": "forecast", "arguments": {"city": "Oslo"}}
    ]
    assert span.events[3].body == {"role": "tool", "tool_call_id": "c1", "content": "Rain"}
    assert span.events[-1].timestamp_ns == span.end_time_ns
    assert span.attributes["gen_ai.response.finish_reasons"] == ["stop"]
    assert run.total_cost_usd == pytest.approx(0.000027)


def test_interleaved_jsonl_legacy_events_and_diff(tmp_path: Path) -> None:
    def chat(trace: str, prompt: str) -> dict[str, Any]:
        return _span(
            trace,
            {
                "gen_ai.system": "example",
                "gen_ai.usage.prompt_tokens": 10,
                "gen_ai.usage.completion_tokens": 0,
            },
            parentSpanId=_PARENT,
            events=[
                _event("gen_ai.user.message", {"content": prompt}),
                _event("gen_ai.choice", {"message": json.dumps({"content": "Rain"})}),
            ],
        )

    doc = _batch(chat(_B, "Tomorrow?"), chat(_A, "Today?"))
    roots = _batch(*[_span(t, name="chain", spanId=_PARENT) for t in (_A, _B)])
    source = tmp_path / "batches.jsonl"
    source.write_text(json.dumps(doc) + "\n\n" + json.dumps(roots), encoding="utf-8")
    a, b = [load_trace(path) for path in import_otel(source, tmp_path / "runs")]
    assert (a.run_id, b.run_id) == (_A, _B)
    assert a.n_spans == b.n_spans == 2 and a.root_span_ids == [_PARENT]
    span = a.spans[0]
    assert span.status == "unset" and span.atv["input_message_count"] == 1
    assert span.attributes["gen_ai.provider.name"] == "example"
    assert (span.input_tokens, span.output_tokens) == (10, 0)
    assert span.events[0].timestamp_ns == _START + 23
    assert span.events[-1].body["content"] == "Rain"
    pair = next(p for p in align_runs(a, b).aligned_pairs if p.a_span_id == _ID)
    assert pair.changed_fields == ["prompt_changed"]


def test_tool_arguments_and_exception_filtering(tmp_path: Path) -> None:
    tool = _span(
        attrs={
            "gen_ai.tool.name": "forecast",
            "gen_ai.tool.call.id": "c1",
            "gen_ai.tool.call.arguments": {
                "cities": ["Oslo", "Rome"],
                "limit": 2,
                "metric": True,
                "offset": -1.5,
                "headers": {"custom": "private-marker"},
            },
            "gen_ai.tool.call.result": json.dumps({"forecast": "Rain", "cookie": "private-marker"}),
        },
        name="lookup",
    )
    failed = _span(
        spanId=_PARENT,
        name="execute_tool forecast",
        status={"code": 2},
        events=[
            _event("gen_ai.tool.input", {"arguments": json.dumps({"city": "Paris"})}),
            _event(
                "exception",
                {
                    "exception.type": "Timeout",
                    "exception.message": "Forecast is late",
                    "exception.stacktrace": "private-marker",
                },
            ),
        ],
    )
    source = tmp_path / "tool.json"
    source.write_text(json.dumps(_batch(tool, failed)), encoding="utf-8")
    [path] = import_otel(source, tmp_path / "out")
    assert "private-marker" not in path.read_text(encoding="utf-8")
    ok, error = load_trace(path).spans
    assert ok.operation == "execute_tool" and ok.tool_name == "forecast"
    assert ok.events[0].name == "gen_ai.tool.input"
    assert ok.events[0].body == {
        "cities": ["Oslo", "Rome"],
        "limit": 2,
        "metric": True,
        "offset": -1.5,
    }
    assert ok.events[1].body == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": {"forecast": "Rain"},
    }
    assert error.events[0].body == {"city": "Paris"}
    assert error.status == "error" and error.error == {
        "type": "Timeout",
        "message": "Forecast is late",
    }


def test_details_event_and_last_assistant_boundary(tmp_path: Path) -> None:
    row = _span(
        events=[
            _event(
                "gen_ai.client.inference.operation.details", {"gen_ai.request.model": "example"}
            ),
            _event("gen_ai.user.message", {"content": "First"}),
            _event("gen_ai.assistant.message", {"content": "History"}),
            _event("gen_ai.user.message", {"content": "Second"}),
            _event("gen_ai.assistant.message", {"content": "Final"}),
        ]
    )
    source = tmp_path / "stream.json"
    source.write_text(json.dumps(_batch(row, _span(spanId=_PARENT))), encoding="utf-8")
    [path] = import_otel(source, tmp_path / "out")
    span, empty = load_trace(path).spans
    assert span.model == "example" and span.atv["input_message_count"] == 3
    assert span.events[-1].body["content"] == "Final"
    assert empty.atv["content_capture"] == "disabled"
    assert empty.cost_source == "unavailable"


@pytest.mark.parametrize(
    "bad",
    [
        _batch(_span(trace="../private-marker")),
        _batch(_span(trace="0" * 32)),
        _batch(_span(spanId="0" * 16)),
        _batch(_span(parentSpanId="../private-marker")),
        _batch(_span(startTimeUnixNano=-1)),
        _batch(_span(endTimeUnixNano=_START - 1)),
        _batch(_span(attrs={"gen_ai.usage.input_tokens": True})),
        _batch(_span(), _span()),
        _batch(_span(parentSpanId=_ID)),
        _batch(),
        {"resourceSpans": "private-marker"},
    ],
)
def test_invalid_input_is_private_and_publishes_nothing(tmp_path: Path, bad: Any) -> None:
    source = tmp_path / "bad.json"
    source.write_text(json.dumps(bad), encoding="utf-8")
    out = tmp_path / "runs"
    with pytest.raises(ValueError, match="OTLP") as error:
        import_otel(source, out)
    assert "private-marker" not in str(error.value)
    assert not list(out.iterdir())


def test_failed_late_batch_and_existing_target(tmp_path: Path) -> None:
    source = tmp_path / "batches.jsonl"
    good = json.dumps(_batch(_span(), _span(_B)))
    source.write_text(good + "\nprivate-marker", encoding="utf-8")
    out = tmp_path / "runs"
    with pytest.raises(ValueError, match="Invalid OTLP JSON"):
        import_otel(source, out)
    assert not list(out.iterdir())
    source.write_text(good, encoding="utf-8")
    existing = out / f"otel-{_B}.jsonl"
    existing.write_text("original", encoding="utf-8")
    with pytest.raises(FileExistsError):
        import_otel(source, out)
    assert list(out.iterdir()) == [existing]
    assert existing.read_text(encoding="utf-8") == "original"


def test_competing_write_preserved_and_previous_file_rolled_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "trace.json"
    source.write_text(json.dumps(_batch(_span(), _span(_B))), encoding="utf-8")
    out = tmp_path / "runs"
    competing = out / f"otel-{_B}.jsonl"
    original_link = os.link

    def competing_link(src: Path, dst: Path) -> None:
        if dst == competing:
            competing.write_text("other", encoding="utf-8")
        original_link(src, dst)

    monkeypatch.setattr(os, "link", competing_link)
    with pytest.raises(FileExistsError):
        import_otel(source, out)
    assert list(out.iterdir()) == [competing]
    assert competing.read_text(encoding="utf-8") == "other"


def test_missing_media_stays_explicit_and_headers_are_omitted(tmp_path: Path) -> None:
    source = tmp_path / "media.json"
    parts = [
        {"type": "text", "content": "Read this"},
        {"type": "blob", "content": "private-marker"},
    ]
    attrs = {"gen_ai.input.messages": [{"role": "user", "parts": parts}]}
    row = _span(attrs=attrs, status={"code": 2, "message": "Authorization: private-marker"})
    source.write_text(json.dumps(_batch(row)), encoding="utf-8")
    [path] = import_otel(source, tmp_path / "runs")
    assert "private-marker" not in path.read_text(encoding="utf-8")
    [span] = load_trace(path).spans
    assert span.events[0].body["content"] == [
        {"type": "text", "text": "Read this"},
        {"type": "omitted"},
    ]
    assert span.error == {"type": "Error", "message": "[redacted]"}


@pytest.mark.skipif(os.name == "nt", reason="symlink permissions and POSIX modes")
def test_symlink_and_private_permissions(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    source.write_text(json.dumps(_batch(_span())), encoding="utf-8")
    out = tmp_path / "runs"
    [path] = import_otel(source, out)
    assert path.stat().st_mode & 0o777 == 0o600
    link = tmp_path / "link"
    link.symlink_to(out, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        import_otel(source, link)
    another = tmp_path / "other"
    another.mkdir()
    (another / path.name).symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        import_otel(source, another)
    assert not (tmp_path / "missing").exists()
