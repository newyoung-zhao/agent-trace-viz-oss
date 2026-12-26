"""On-demand message pages from fictional recordings."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from agent_trace_viz.parser import compact
from agent_trace_viz.parser.models import Span
from agent_trace_viz.server.app import create_app
from agent_trace_viz.server.routes import runs

RECORDS = "/api/runs/sky/records"
DETAIL = "/api/runs/sky/spans/forecast"
CONTENT = f"{RECORDS}/content"
TEXT = "🌦" * 4_095 + "雨" + "⛵\n" * 2_100 + "一起去散步。"
BLOCKS = [{"type": "text", "text": '"Clouds"\n' * 650}, {"type": "text", "text": "晚霞"}]


def _line(span_id: str, start: int, messages: list[object]) -> str:
    return (
        json.dumps(
            {
                "run_id": "sky",
                "span_id": span_id,
                "start_time_ns": start,
                "operation": "chat",
                "name": "Forecast",
                "events": [
                    {
                        "name": "gen_ai.assistant.message",
                        "timestamp_ns": start,
                        "body": {"role": "assistant", "content": content, "tag": i},
                    }
                    for i, content in enumerate(messages)
                ],
                "atv": {"notes": ["A fictional trip"]},
            },
            ensure_ascii=False,
        )
        + "\n"
    )


@pytest.fixture
def source(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.delenv("ATV_PRICING_FILE", raising=False)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sky.jsonl"
        path.write_text(_line("forecast", 5, ["Short", TEXT, BLOCKS, None]), encoding="utf-8")
        yield path


@pytest.mark.parametrize("threshold", [1, 100])
def test_preview_and_random_access_preserve_unicode_and_full_records(
    source: Path, monkeypatch: pytest.MonkeyPatch, threshold: int
) -> None:
    monkeypatch.setattr(compact, "COMPACT_SPANS", threshold)
    original = source.read_bytes()
    with TestClient(create_app(source)) as client:
        full = client.get(DETAIL).json()
        assert full.keys() == {"span"}
        with monkeypatch.context() as patch:
            dump = runs._full_span

            def bounded(span: Span) -> dict[str, object]:
                # Cropping the response after dumping the entire message is too late.
                for event in span.events:
                    content = event.body["content"]
                    assert content is None or (isinstance(content, str) and len(content) <= 4_096)
                return dump(span)

            patch.setattr(runs, "_full_span", bounded)
            view = client.get(DETAIL, params={"preview": True}).json()
            page = client.get(RECORDS, params={"span_id": "forecast", "preview": True}).json()
            revision = view["revision"]
            assert page["revision"] == revision
            assert page["spans"] == [view["span"]]
            assert page["previews"] == view["previews"]
            assert view["span"]["atv"] == full["span"]["atv"]
            events = view["span"]["events"]
            assert events[0] == full["span"]["events"][0]
            assert events[3] == full["span"]["events"][3]
            (marker,) = view["previews"]
            assert marker["span_id"] == "forecast" and marker["revision"] == revision
            assert len(marker["events"]) == 2
            patch.setattr(runs, "_full_span", Mock(side_effect=AssertionError))
            structured = json.dumps(BLOCKS, ensure_ascii=False, indent=2)
            for i, text, kind in [(1, TEXT, "text"), (2, structured, "json")]:
                assert marker["events"][i - 1] == {
                    "event_index": i,
                    "kind": kind,
                    "offset": 0,
                    "end": 4_096,
                    "total": len(text),
                }
                assert events[i]["body"] == {"role": "assistant", "tag": i, "content": text[:4_096]}
                params = {"revision": revision, "span_id": "forecast", "event_index": i}
                for start in (len(text) - 3, 4_095, 0, len(text)):
                    result = client.get(CONTENT, params={**params, "offset": start, "limit": 11})
                    assert result.status_code == 200
                    assert result.json() == {
                        **params,
                        "kind": kind,
                        "offset": start,
                        "end": min(start + 11, len(text)),
                        "total": len(text),
                        "content": text[start : start + 11],
                    }
        assert client.get(DETAIL, params={"revision": revision}).json() == full
        assert client.get(RECORDS).json() == {"total": 1, "spans": [full["span"]]}
        assert full["span"]["events"][1]["body"]["content"] == TEXT
        assert full["span"]["events"][2]["body"]["content"] == BLOCKS
    assert source.read_bytes() == original


def test_preview_budget_is_shared_across_a_batch(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compact, "COMPACT_SPANS", 1)
    monkeypatch.setattr(compact.TraceIndex, "read", Mock(side_effect=AssertionError))
    with source.open("a", encoding="utf-8") as handle:
        handle.write(_line("earliest", 0, ["x" * 4_096] * 16))
    with TestClient(create_app(source)) as client:
        view = client.get(RECORDS, params={"preview": True}).json()
        assert view["total"] == 2
        assert [s["span_id"] for s in view["spans"]] == ["earliest", "forecast"]
        assert (
            sum(len(e["body"]["content"] or "") for s in view["spans"] for e in s["events"])
            == 65_536
        )
        (marker,) = view["previews"]
        assert marker["span_id"] == "forecast"
        assert [e["end"] for e in marker["events"]] == [0, 0, 0]
        first = client.get(RECORDS, params={"preview": True, "limit": 1}).json()
        assert first["previews"] == [] and first["revision"] == view["revision"]
        empty = client.get(RECORDS, params={"preview": True, "offset": 2}).json()
        assert empty["previews"] == empty["spans"] == []


def test_stale_pages_and_full_loads_never_mix_versions(source: Path) -> None:
    with TestClient(create_app(source)) as client:
        revision = client.get(DETAIL, params={"preview": True}).json()["revision"]
        params = {"revision": revision, "span_id": "forecast", "event_index": 1}
        with source.open("a", encoding="utf-8") as handle:
            handle.write(_line("another", 6, ["Wind"]))
        for endpoint in (CONTENT, RECORDS, DETAIL):
            result = client.get(endpoint, params=params)
            assert result.status_code == 409
            assert "Wind" not in result.text and "Short" not in result.text
        current = client.get(RECORDS, params={"preview": True}).json()
        assert current["revision"] != revision
        result = client.get(CONTENT, params={**params, "revision": current["revision"]})
        assert result.json()["content"] == TEXT[:4_096]


def test_content_page_bounds_and_missing_event(source: Path) -> None:
    with TestClient(create_app(source)) as client:
        version = client.get(DETAIL, params={"preview": True}).json()["revision"]
        params = {"span_id": "forecast", "event_index": 1}
        assert client.get(CONTENT, params=params).status_code == 422
        params["revision"] = version
        for bad in (
            {"limit": 0},
            {"limit": 65_537},
            {"offset": -1},
            {"offset": len(TEXT) + 1},
            {"event_index": -1},
            {"revision": "bad"},
        ):
            assert client.get(CONTENT, params={**params, **bad}).status_code == 422
        for missing in ({"span_id": "unknown"}, {"event_index": 4}, {"event_index": 3}):
            assert client.get(CONTENT, params={**params, **missing}).status_code == 404
        assert client.get(CONTENT, params={**params, "limit": 65_536}).json()["content"] == TEXT
