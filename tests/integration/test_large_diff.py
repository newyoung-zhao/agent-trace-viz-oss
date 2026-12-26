"""Exercise the viewer's compact wire format, incremental indexing and Diff paging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from agent_trace_viz.analyzers import run_analyzers
from agent_trace_viz.cli import app
from agent_trace_viz.diff.aligner import align_runs, build_span_index
from agent_trace_viz.diff.indexed import build_evidence, compare_indexed
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.server.app import create_app

URL = "/api/diff?a=out&b=back"


def _record(side: str, step: int) -> str:
    changed = side == "back" and step in (12, 500)
    replay = side == "back" and step == 500
    row: dict[str, Any] = {
        "run_id": side,
        "span_id": f"{side}-{step}",
        "parent_span_id": f"{side}-0" if step else None,
        "operation": "chat" if step else "chain",
        "name": "Pier" if step != 999 else side,
        "status": "ok",
        "start_time_ns": step * 1000,
        "end_time_ns": step * 1000 + 300 if step else 2_000_000,
        "attributes": {
            "gen_ai.request.model": "gpt-4o-mini",
            "gen_ai.usage.input_tokens": 2,
            "gen_ai.usage.output_tokens": 1,
        },
        "events": [
            {"name": "gen_ai.user.message", "timestamp_ns": 0, "body": {"content": f"Port {step}"}},
            {
                "name": "gen_ai.assistant.message",
                "timestamp_ns": 0,
                "body": {"content": "Closed" if changed else "Open"},
            },
        ],
    }
    if replay:
        row["atv"] = {
            "replay_mode": "executed",
            "replay_of": {"run_id": "out", "span_id": "out-500"},
        }
    return json.dumps(row) + "\n"


def _tour(folder: Path, side: str) -> Path:
    source = folder / f"{side}.jsonl"
    source.write_text("".join(_record(side, i) for i in reversed(range(1000))), encoding="utf-8")
    return source


def test_paged_matches_legacy_diff_and_never_hydrates_full_trace(tmp_path: Path) -> None:
    a, b = (_tour(tmp_path, side) for side in ("out", "back"))
    view = create_app(tmp_path)
    client = TestClient(view)
    store = view.state.trace_store
    left, right = load_trace(a), load_trace(b)
    expected = align_runs(left, right)
    with (
        patch.object(store, "get_trace", side_effect=AssertionError("full read")),
        patch("agent_trace_viz.server.store.build_evidence", wraps=build_evidence) as evidence,
        patch("agent_trace_viz.server.store.compare_indexed", wraps=compare_indexed) as align,
    ):
        first = client.get(URL + "&limit=3").json()
        assert first["counts"] == {"aligned": 999, "changed": 2, "only_in_a": 1, "only_in_b": 1}
        assert first["metrics_a"]["input_tokens"] == 2000
        assert first["metrics_b"]["total_cost_usd"] == right.total_cost_usd
        assert first["metrics_b"]["token_coverage"] == "complete"
        assert first["total"] == 1001
        assert first["replay_pair"]["b_span_id"] == "back-500"
        assert set(first["spans_a"]) == {"out-0", "out-1", "out-2", "out-500"}
        last = client.get(URL + "&offset=998&limit=3").json()
        assert len(last["aligned_pairs"]) == 1
        assert last["only_in_a"] == ["out-999"] and last["only_in_b"] == ["back-999"]
        diff = client.get(URL + "&limit=3&changed_only=true").json()
        assert diff["total"] == 4 and diff["only_in_b"] == []
        assert [r["a_span_id"] for r in diff["aligned_pairs"]] == ["out-12", "out-500"]
        assert client.get(URL + "&offset=3&limit=3&changed_only=true").json()["only_in_b"] == [
            "back-999"
        ]
        assert not client.get(URL + "&limit=10&offset=9999").json()["aligned_pairs"]
        full = client.get(URL).json()
        assert full["aligned_pairs"] == [p.model_dump(mode="json") for p in expected.aligned_pairs]
        assert full["spans_a"] == build_span_index(left)
        assert full["spans_b"] == build_span_index(right)
        assert align.call_count == 1 and evidence.call_count == 2
        swapped = client.get("/api/diff?a=back&b=out&limit=1").json()
        assert swapped["replay_pair"]["a_span_id"] == "back-500"
        assert align.call_count == 2 and evidence.call_count == 2
    for suffix in ("&limit=0", "&limit=101", "&offset=-1"):
        assert client.get(URL + suffix).status_code == 422


def test_append_reuses_both_indexes_and_rechecks_rewritten_prefix(tmp_path: Path) -> None:
    a, b = (_tour(tmp_path, side) for side in ("out", "back"))
    view = create_app(tmp_path)
    client = TestClient(view)
    store = view.state.trace_store
    client.get(URL + "&limit=2").raise_for_status()
    original = store.get_index("out")
    old = original.issues
    with a.open("a", encoding="utf-8") as output:
        output.write(_record("out", 1000).replace("Port 1000", "Port 12"))
    with (
        patch(
            "agent_trace_viz.server.store.load_index", side_effect=AssertionError("full rebuild")
        ),
        patch(
            "agent_trace_viz.server.store.build_evidence", side_effect=AssertionError("full scan")
        ),
    ):
        result = client.get(URL + "&limit=5&changed_only=true").json()
        assert result["counts"]["only_in_a"] == 2
        assert result["metrics_a"]["input_tokens"] == 2002
        assert result["only_in_a"] == ["out-999", "out-1000"]
        assert original.trace.n_spans == 1000 and original.issues == old
        assert len(original.evidence or []) == 1000
        with pytest.raises(ValueError):
            store.read_records(original, [original.trace.spans[0]])
    assert store.get_index("out").issues == run_analyzers(load_trace(a))
    # A growing file can also contain edits far from its last line.
    before = b.read_text(encoding="utf-8")
    b.write_text(before.replace("Port 671", "Port 670") + _record("back", 1000), encoding="utf-8")
    fresh = client.get(URL + "&limit=10&changed_only=true").json()
    assert any(row["a_span_id"] == "out-671" for row in fresh["aligned_pairs"])
    assert fresh["counts"]["aligned"] == 1000
    b.write_text(_record("back", 0), encoding="utf-8")
    assert client.get(URL + "&limit=1").json()["counts"]["aligned"] == 1


def test_overview_columns_are_lossless_for_compact_headers(tmp_path: Path) -> None:
    a = _tour(tmp_path, "out")
    a.write_text(a.read_text().replace('"parent_span_id": "out-0"', '"parent_span_id": "gone"', 1))
    client = TestClient(create_app(a))
    route = "/api/runs/out/overview"
    legacy = client.get(route).json()
    data = client.get(route + "?layout=columns").json()
    vectors, tables = data["vectors"], data["dictionary"]
    assert "rows" not in data
    assert set(vectors) == set(legacy["columns"])
    for i, expected in enumerate(legacy["rows"]):
        values = []
        for col in legacy["columns"]:
            value = vectors[col][i]
            if col == "parent" and isinstance(value, int):
                value = None if value < 0 else vectors["id"][value]
            if col in tables:
                value = tables[col][value]
            values.append(value)
        assert values == expected
    assert vectors["parent"][-1] == "gone"
    assert client.get(route + "?layout=missing").status_code == 422


def test_large_cli_diff_matches_small_path(tmp_path: Path) -> None:
    a, b = (_tour(tmp_path, side) for side in ("out", "back"))
    runner = CliRunner()
    args = ["diff", str(a), str(b), "--changed-only"]
    before = runner.invoke(app, args)
    assert before.exit_code == 0 and "Replayed step" in before.stdout
    with patch("agent_trace_viz.parser.compact.COMPACT_BYTES", 1):
        after = runner.invoke(app, args)
    assert after.exit_code == 0 and after.stdout == before.stdout
