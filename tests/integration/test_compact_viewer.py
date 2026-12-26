"""End-to-end contracts for bounded first loads, lazy details and cache invalidation."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from agent_trace_viz.analyzers import run_analyzers
from agent_trace_viz.parser.compact import load_index
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.parser.query import SpanQuery, search_spans
from agent_trace_viz.parser.summary import build_summary
from agent_trace_viz.server.app import create_app
from agent_trace_viz.server.store import TraceStore

PREFIX = "/api/runs/harbor"


def _fixture(path: Path, n: int = 1003, *, run: str = "harbor", piers: int | None = None) -> Path:
    def message(role: str, text: str) -> dict[str, object]:
        return {"name": f"gen_ai.{role}.message", "timestamp_ns": 1, "body": {"content": text}}

    with path.open("w", encoding="utf-8") as output:
        # The recording order deliberately differs from time order.
        for i in reversed(range(n)):
            record = {
                "run_id": run,
                "span_id": f"stop-{i}" if i else "journey",
                "name": "Tour" if i == 0 else "Plan stop",
                "operation": "chat" if i else "invoke_agent",
                "parent_span_id": "journey" if i else None,
                "status": "error" if i == 7 else "ok",
                "start_time_ns": i * 1_000_000,
                "end_time_ns": (i + 2 if i else n + 1) * 1_000_000,
                "error": {"type": "LookupError", "message": "Ferry stopped"} if i == 7 else None,
                "attributes": {
                    "gen_ai.request.model": "gpt-4o-mini",
                    "gen_ai.usage.input_tokens": i,
                    "gen_ai.usage.output_tokens": 0,
                    "extra": "payload-marker",
                }
                if i
                else {},
                "atv": {"notes": [{"text": "draft-marker"}]},
                "events": [
                    message("user", f"Plan a fictional trip to pier {i % piers if piers else i}."),
                    message("assistant", f"出发 {i}"),
                ]
                if i
                else [],
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def test_cold_load_once_and_lazy_payloads(tmp_path: Path) -> None:
    source = _fixture(tmp_path / "tour.jsonl")
    app = create_app(source)
    store = app.state.trace_store
    client = TestClient(app)
    with patch("agent_trace_viz.server.store.load_index", wraps=load_index) as build:
        entry = store.index_file(source)
        assert entry.index.compact
        assert client.get("/api/runs").json()["runs"][0]["compact"] is True
        assert all(not s.events and not s.error for s in entry.trace.spans)
        with patch.object(store, "get_trace", side_effect=AssertionError("full trace read")):
            response = client.get(PREFIX + "/overview")
            assert response.status_code == 200
            for text in (
                "payload-marker",
                "draft-marker",
                "fictional trip",
                "出发",
                "Ferry stopped",
            ):
                assert text not in response.text
            data = response.json()
            assert len(data["rows"]) == 1003
            root, first = (dict(zip(data["columns"], row, strict=True)) for row in data["rows"][:2])
            assert root["id"] == "journey" and root["self_ms"] == 1
            assert first["input"] == 1 and first["output"] == 0
            assert first["self_ms"] == 2 and first["source"] == "computed"
            full = load_trace(source)
            assert data["total_usd"] == full.total_cost_usd
            assert data["duration_ms"] == full.total_duration_ms
            assert client.get(PREFIX + "/summary").json() == build_summary(full)
            assert client.get(PREFIX + "/cost").json()["total_usd"] == full.total_cost_usd
            assert data["issue_count"] == len(run_analyzers(full))
            assert client.get(PREFIX + "/issues").json()["issues"] == [
                i.model_dump() for i in run_analyzers(full)
            ]
            kwargs = {"q": "pier 50", "limit": 2}
            assert (
                client.get(PREFIX + "/search", params=kwargs).json()
                == search_spans(full, SpanQuery(text="pier 50", limit=2)).to_dict()
            )
            page = client.get(PREFIX + "/records?offset=1000&limit=25").json()
            assert page["total"] == 1003 and [s["span_id"] for s in page["spans"]] == [
                "stop-1000",
                "stop-1001",
                "stop-1002",
            ]
            item = client.get(PREFIX + "/records?span_id=stop-1002").json()["spans"][0]
            assert (
                item == page["spans"][-1] == client.get(PREFIX + "/spans/stop-1002").json()["span"]
            )
            assert item["events"][-1]["body"]["content"] == "出发 1002"
            assert item["atv"]["notes"][0]["text"] == "draft-marker"
            params = {"run_id": "harbor", "span_id": "stop-1002"}
            assert (
                "pier 1002"
                in client.get("/api/replay", params=params).json()["messages"][0]["content"]
            )
            assert not entry.trace.spans[-1].events
        assert build.call_count == 1
    assert store.get_trace("harbor").model_dump() == full.model_dump()
    assert client.get(PREFIX + "/spans?flat=true").json()["spans"][-3:] == page["spans"]


def test_issue_pages_match_full_analysis(tmp_path: Path) -> None:
    source = _fixture(tmp_path / "tour.jsonl", piers=41)
    expected = [i.model_dump() for i in run_analyzers(load_trace(source))]
    assert sum(issue["type"] == "duplicate_prompt" for issue in expected) == 41
    app = create_app(source)
    client = TestClient(app)
    overview = client.get(PREFIX + "/overview").json()
    assert overview["issue_count"] == len(expected)
    assert overview["issues"] == expected[:20]
    store = app.state.trace_store
    with patch.object(store, "read_records", side_effect=AssertionError("payload read")):
        for offset in (0, 20, 40, 60):
            page = client.get(f"{PREFIX}/issues?limit=20&offset={offset}").json()
            assert page == {"issues": expected[offset : offset + 20], "total": len(expected)}


def test_lazy_edit_invalidates_offsets_and_supports_replay(tmp_path: Path) -> None:
    source = _fixture(tmp_path / "tour.jsonl")
    app = create_app(source)
    client = TestClient(app)
    store = app.state.trace_store
    stale = store.get_index("harbor")
    assert (
        client.post(PREFIX + "/spans/stop-1002/note", json={"text": "new note"}).status_code == 200
    )
    with pytest.raises(ValueError):
        store.read_records(stale, [stale.trace.spans[1]])
    first = client.get(PREFIX + "/records?span_id=stop-1").json()["spans"][0]
    assert first["events"][-1]["body"]["content"] == "出发 1"
    changed = client.get(PREFIX + "/records?span_id=stop-1002").json()["spans"][0]
    assert changed["atv"]["notes"][-1]["text"] == "new note"
    params = {"run_id": "harbor", "span_id": "stop-1"}
    before = source.read_bytes()
    preview = client.get("/api/replay", params=params).json()
    result = client.post(
        "/api/replay",
        json={
            **params,
            "revision": preview["revision"],
            "provider": "demo",
            "edits": [{"index": 0, "content": "Plan a boat ride."}],
        },
    )
    assert source.read_bytes() == before
    replay = result.json()["run_id"]
    comparison = client.get("/api/diff", params={"a": "harbor", "b": replay}).json()
    assert len(comparison["aligned_pairs"]) == 1003
    assert "Plan a boat ride." in comparison["spans_b"]["stop-1"]["events"][0]["body"]["content"]
    assert client.get("/api/trends").json()["excluded_replays"] == 1


def test_record_boundaries_invalid_and_ambiguous_inputs(tmp_path: Path) -> None:
    source = _fixture(tmp_path / "tour.jsonl", 4)
    _fixture(tmp_path / "other.jsonl", 4, run="other")
    client = TestClient(create_app(source))
    assert client.get("/api/runs").json()["runs"][0]["compact"] is False
    assert client.get(PREFIX + "/records?offset=5").json() == {"spans": [], "total": 4}
    for query in ("limit=101", "limit=0", "offset=-1"):
        assert client.get(PREFIX + "/records?" + query).status_code == 422
    assert client.get(PREFIX + "/records?span_id=missing").status_code == 404
    for endpoint in ("overview", "records"):
        assert client.get(f"/api/runs/other/{endpoint}").status_code == 404
    _fixture(tmp_path / "duplicate.jsonl", 2)
    directory = TestClient(create_app(tmp_path))
    assert directory.get(PREFIX + "/records").status_code == 409
    assert directory.get(PREFIX + "/overview").status_code == 409
    source.unlink()
    source.symlink_to(tmp_path / "duplicate.jsonl")
    assert client.get(PREFIX + "/records").status_code == 404


def test_concurrent_requests_share_a_single_index(tmp_path: Path) -> None:
    source = _fixture(tmp_path / "one.jsonl")
    store = TraceStore(source)
    with patch("agent_trace_viz.server.store.load_index", wraps=load_index) as build:
        with ThreadPoolExecutor(max_workers=5) as workers:
            indexes = list(workers.map(store.index_file, [source] * 10))
        assert all(item is indexes[0] for item in indexes)
        assert build.call_count == 1
