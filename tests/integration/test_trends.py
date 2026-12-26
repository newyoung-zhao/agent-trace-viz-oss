"""Directory and single-file trend queries over synthetic local recordings."""

from __future__ import annotations

import gc
import json
import os
import runpy
from pathlib import Path
from unittest.mock import Mock
from weakref import ref

import pytest
from fastapi.testclient import TestClient

from agent_trace_viz.parser.compact import load_index
from agent_trace_viz.parser.cost import PricingTable
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.parser.trends import build_trends, build_trends_from_rows, trend_row
from agent_trace_viz.sanitize import sanitize_trace
from agent_trace_viz.server import store
from agent_trace_viz.server.app import create_app

START = 2**60


@pytest.fixture(autouse=True)
def local_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    rates = {"input_per_1k": 1, "output_per_1k": 2}
    table = PricingTable({"fixture": {"gpt-4o-mini": rates}})
    monkeypatch.setattr(PricingTable, "from_default", staticmethod(lambda: table))


def _write(path: Path, run_id: str, *rows: dict[str, object]) -> None:
    records = [
        {
            "run_id": run_id,
            "span_id": f"step-{i}",
            "name": "private step",
            "operation": "chain",
            "start_time_ns": START,
            **row,
        }
        for i, row in enumerate(rows)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


def test_trends_use_earliest_span_and_exact_ns_instead_of_file_times(tmp_path: Path) -> None:
    older = tmp_path / "old.jsonl"
    _write(older, "z-old", {"start_time_ns": START})
    _write(
        tmp_path / "middle.jsonl",
        "middle",
        {
            "start_time_ns": START + 1_000_001,
            "duration_ms": 2,
            "operation": "chat",
            "parent_span_id": "step-1",
            "attributes": {
                "gen_ai.request.model": "private model",
                "gen_ai.usage.input_tokens": 37,
                "gen_ai.usage.output_tokens": 11,
            },
            "events": [
                {
                    "name": "gen_ai.user.message",
                    "timestamp_ns": START,
                    "body": {"content": "private prompt"},
                }
            ],
            "status": "error",
            "error": {"message": "private error"},
            "atv": {"cost_source": "reported", "cost_usd": 0.000000001, "notes": ["private"]},
        },
        {"start_time_ns": START + 1, "duration_ms": 5},
    )
    newest = tmp_path / "new.jsonl"
    _write(newest, "a-new", {"start_time_ns": START + 2})
    os.utime(newest, (1, 1))
    os.utime(older, (2, 2))
    client = TestClient(create_app(tmp_path))
    response = client.get("/api/trends", params={"limit": 2})
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert "private" not in response.text and str(tmp_path) not in response.text
    report = response.json()
    assert report["total"] == 3 and report["limit"] == 2
    middle, last = report["runs"]
    assert middle == {
        "run_id": "middle",
        "source_file": "middle.jsonl",
        "started_ns": str(START + 1),
        "span_count": 2,
        "duration_ms": 5,
        "error_count": 1,
        "error_rate": 0.5,
        "cost_usd": 0.000000001,
        "tokens": 48,
    }
    assert last["run_id"] == "a-new"
    assert client.get("/api/trends", params={"query": "private"}).json()["total"] == 0


def test_trends_separate_missing_tokens_and_cost_from_zero(tmp_path: Path) -> None:
    zero: dict[str, object] = {
        "operation": "chat",
        "attributes": {"gen_ai.usage.input_tokens": 0, "gen_ai.usage.output_tokens": 0},
        "atv": {"cost_source": "reported", "cost_usd": 0},
    }
    _write(tmp_path / "zero.jsonl", "zero", zero)
    _write(tmp_path / "tools.jsonl", "tools", {"operation": "execute_tool"})
    _write(tmp_path / "unknown.jsonl", "unknown", zero, {"operation": "chat"})
    _write(
        tmp_path / "usage.jsonl", "usage", {**zero, "attributes": {"gen_ai.usage.input_tokens": 7}}
    )
    _write(tmp_path / "price.jsonl", "price", {**zero, "atv": {}})
    report = TestClient(create_app(tmp_path)).get("/api/trends").json()
    assert {row["run_id"]: (row["tokens"], row["cost_usd"]) for row in report["runs"]} == {
        "zero": (0, 0),
        "tools": (0, 0),
        "unknown": (None, None),
        "usage": (None, 0),
        "price": (0, None),
    }


def test_trends_count_exclusions_before_filtering(tmp_path: Path) -> None:
    source = tmp_path / "Morning.jsonl"
    _write(source, "Straße", {"atv": {"content_capture": "disabled"}})
    sanitize_trace(source, tmp_path / "private-copy.jsonl")
    _write(tmp_path / "private-a.jsonl", "same", {})
    _write(tmp_path / "private-b.jsonl", "same", {})
    _write(tmp_path / "private-empty.jsonl", "empty")
    (tmp_path / "private-bad.jsonl").write_text("private malformed line", encoding="utf-8")
    _write(tmp_path / "private-replay.jsonl", "attempt", {}, {"atv": {"replay_mode": "copied"}})
    _write(
        tmp_path / "private-derived.jsonl",
        "derived",
        {"atv": {"replay_of": {"run_id": "trip", "span_id": "source"}}},
    )
    client = TestClient(create_app(tmp_path))
    for query in ("", "MoRnInG", "STRASSE"):
        response = client.get("/api/trends", params={"query": query})
        report = response.json()
        assert "private" not in response.text
        assert report["total"] == 1 and report["runs"][0]["run_id"] == "Straße"
        assert report["excluded_duplicates"] == 2
        assert report["excluded_replays"] == 2
        assert report["excluded_sanitized"] == 1
        assert report["excluded_empty"] == report["excluded_invalid"] == 1
    filtered = client.get("/api/trends", params={"query": "private-a"}).json()
    assert filtered["total"] == 0 and filtered["runs"] == []
    assert filtered["excluded_duplicates"] == 2


def test_trends_respect_file_boundary_and_registered_replays(tmp_path: Path) -> None:
    selected = tmp_path / "selected.jsonl"
    _write(selected, "trip", {})
    _write(tmp_path / "sibling.jsonl", "trip", {})
    app = create_app(selected)
    replay = tmp_path / "copy.jsonl"
    _write(replay, "copy", {"atv": {"replay_mode": "executed"}})
    app.state.trace_store.register_replay(replay, "copy")
    report = TestClient(app).get("/api/trends", params={"dir": str(tmp_path)}).json()
    assert report["total"] == 1 and report["runs"][0]["source_file"] == selected.name
    assert report["excluded_replays"] == 1 and report["excluded_duplicates"] == 0

    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "linked.jsonl").symlink_to(selected)
    _write(nested / "own.jsonl", "own", {})
    data = TestClient(create_app(nested)).get("/api/trends").json()
    assert [row["run_id"] for row in data["runs"]] == ["own"]


def test_trends_limit_ties_and_newly_added_files(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/trends").json()["runs"] == []
    for index in reversed(range(22)):
        _write(tmp_path / f"{index}.jsonl", f"trip-{index:02d}", {})
    report = client.get("/api/trends").json()
    assert report["total"] == 22 and report["limit"] == 20
    assert [row["run_id"] for row in report["runs"]] == [f"trip-{i:02d}" for i in range(2, 22)]
    assert len(client.get("/api/trends?limit=100").json()["runs"]) == 22
    for params in ({"limit": 1}, {"limit": 101}, {"query": "x" * 201}):
        assert client.get("/api/trends", params=params).status_code == 422


def test_catalog_entries_release_the_trace_and_match_streamed_aggregates(tmp_path: Path) -> None:
    source = tmp_path / "weekend.jsonl"
    _write(source, "weekend", {"status": "error"}, {"operation": "chat"})
    trace = load_trace(source)
    expected = build_trends([(source.name, trace), ("bad.jsonl", None)])
    row = trend_row(trace, source.name)
    trace_ref, span_ref = ref(trace), ref(trace.spans[0])
    del trace
    gc.collect()
    assert trace_ref() is None and span_ref() is None
    assert build_trends_from_rows([row, None]) == expected


def test_trend_queries_do_not_reopen_evicted_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # More recordings than the full-index cache can hold.
    for i in range(12):
        _write(tmp_path / f"{i}.jsonl", f"trip-{i}", {})
    calls = Mock(wraps=load_index)
    monkeypatch.setattr(store, "load_index", calls)
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/runs").json()["total"] == 12
    assert calls.call_count == 12
    calls.reset_mock()
    assert client.get("/api/trends").json()["total"] == 12
    assert client.get("/api/trends?query=trip-8").json()["total"] == 1
    calls.assert_not_called()
    _write(tmp_path / "8.jsonl", "trip-8", {"status": "error"})
    refreshed = client.get("/api/trends?query=trip-8").json()
    assert refreshed["runs"][0]["error_count"] == 1
    calls.assert_called_once()


def test_offline_weather_example_and_first_to_last_comparison(tmp_path: Path) -> None:
    example = Path(__file__).resolve().parents[2] / "examples" / "07_run_trends.py"
    write_examples = runpy.run_path(str(example))["write_examples"]
    write_examples(tmp_path)
    write_examples(tmp_path)
    client = TestClient(create_app(tmp_path))
    rows = client.get("/api/trends").json()["runs"]
    assert len(rows) == 14
    assert [i for i, row in enumerate(rows, 1) if row["error_count"]] == [5, 11]
    assert [i for i, row in enumerate(rows, 1) if row["tokens"] is None] == [9]
    assert [i for i, row in enumerate(rows, 1) if row["cost_usd"] is None] == [9]
    assert rows[0]["duration_ms"] > rows[-1]["duration_ms"]
    assert rows[0]["cost_usd"] > rows[-1]["cost_usd"]
    params = {"a": rows[0]["run_id"], "b": rows[-1]["run_id"]}
    pairs = client.get("/api/diff", params=params).json()["aligned_pairs"]
    assert len(pairs) == 3 and "prompt_changed" in pairs[-1]["changed_fields"]
    first = tmp_path / rows[0]["source_file"]
    first.write_text("local edit", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_examples(tmp_path)
    assert first.read_text(encoding="utf-8") == "local edit"
