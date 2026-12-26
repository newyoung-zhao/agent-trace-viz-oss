"""Check compact report and replay paths through the viewer and CLI."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from agent_trace_viz import cli
from agent_trace_viz.demo import write_demo_trace
from agent_trace_viz.export import FORMATS, export_trace
from agent_trace_viz.parser import compact
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.parser.models import Span
from agent_trace_viz.server.app import create_app


@pytest.fixture
def trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(compact, "COMPACT_SPANS", 2)
    monkeypatch.delenv("ATV_PRICING_FILE", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    return write_demo_trace(tmp_path / "trip.jsonl", step_delay=0)


def _review(client: TestClient, trip: Path) -> dict[str, str]:
    step = next(s for s in load_trace(trip).spans if s.name == "Draft itinerary")
    params = {"run_id": step.run_id, "span_id": step.span_id}
    view = client.get("/api/replay", params=params)
    assert view.status_code == 200
    return {**params, "provider": "demo", "revision": view.json()["revision"]}


def test_viewer_reuses_the_index_for_reports_and_replay(
    trip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(trip)
    store = app.state.trace_store
    monkeypatch.setattr(store, "get_trace", Mock(side_effect=AssertionError))
    original = trip.read_bytes()
    full = load_trace(trip)
    with TestClient(app) as client:
        request = _review(client, trip)
        snapshot = store.get_index(full.run_id)
        assert snapshot.index.compact
        for fmt in FORMATS:
            result = client.post(
                "/api/export", json={"run_id": full.run_id, "format": fmt, "lang": "zh-CN"}
            )
            assert result.status_code == 200
            expected = export_trace(full, trip.with_suffix(".report"), fmt, lang="zh-CN")
            assert client.get(result.json()["url"]).content == expected.read_bytes()
        assert store.get_index(full.run_id) is snapshot
        resp = client.post(
            "/api/replay", json={**request, "edits": [{"index": 0, "content": "Choose a museum."}]}
        )
        assert resp.status_code == 200
        diff = client.get("/api/diff", params={"a": full.run_id, "b": resp.json()["run_id"]})
        pairs = diff.json()["aligned_pairs"]
        assert len(pairs) == full.n_spans
        assert [p["a_span_id"] for p in pairs if p["changed_fields"]] == [request["span_id"]]
    assert trip.read_bytes() == original


@pytest.mark.parametrize("lang", ["en", "zh-CN"])
@pytest.mark.parametrize("name", ["Plan the trip", "Draft itinerary"])
def test_quick_summary_matches_independent_diff(
    trip: Path, monkeypatch: pytest.MonkeyPatch, lang: str, name: str
) -> None:
    cli_runner = CliRunner()
    step = next(s for s in load_trace(trip).spans if s.name == name)
    output = trip.with_name("alternate.jsonl")
    with monkeypatch.context() as blocked:
        blocked.setattr(cli, "_load", Mock(side_effect=AssertionError))
        blocked.setattr(cli, "diff", Mock(side_effect=AssertionError))
        saved = cli_runner.invoke(
            cli.app,
            [
                "replay",
                str(trip),
                "--span",
                step.span_id,
                "--prompt",
                "Museums?",
                "-o",
                str(output),
                "--lang",
                lang,
            ],
        )
    assert saved.exit_code == 0, saved.exception
    diff = cli_runner.invoke(
        cli.app,
        [
            "diff",
            str(trip),
            str(output),
            "--changed-only",
            "--lang",
            lang,
        ],
    )
    assert diff.exit_code == 0
    assert step.span_id in diff.stdout
    assert saved.stdout.endswith(diff.stdout)


@pytest.mark.parametrize("operation", ["replay", "export"])
@pytest.mark.parametrize("during_read", [True, False])
def test_changed_recording_never_publishes_partial_output(
    trip: Path, monkeypatch: pytest.MonkeyPatch, operation: str, during_read: bool
) -> None:
    read = compact.TraceIndex.iter_file

    def change(self: compact.TraceIndex, path: Path, *, priced: bool = False) -> Iterator[Span]:
        if during_read:
            with path.open("ab") as f:
                f.write(path.read_bytes().splitlines()[0] + b"\n")
        yield from read(self, path, priced=priced)
        with path.open("ab") as f:
            f.write(b"\n")

    with TestClient(create_app(trip)) as client:
        request = _review(client, trip)
        if operation == "export":
            request = {"run_id": request["run_id"], "format": "json"}
            first = client.post("/api/export", json=request)
            url = first.json()["url"]
            original = client.get(url).content
        files = set(trip.parent.rglob("*"))
        monkeypatch.setattr(compact.TraceIndex, "iter_file", change)
        result = client.post(f"/api/{operation}", json=request)
        assert result.status_code == 409
        assert set(trip.parent.rglob("*")) == files
        if operation == "export":
            assert client.get(url).content == original


def test_independent_replays_do_not_claim_a_direct_match(trip: Path) -> None:
    runner = CliRunner()
    steps = [s.span_id for s in load_trace(trip).spans if s.operation == "chat"]
    copies = [str(trip.with_name(f"copy-{n}.jsonl")) for n in (0, 1)]
    for step, output in zip(steps, copies, strict=False):
        result = runner.invoke(cli.app, ["replay", str(trip), "--span", step, "-o", output])
        assert result.exit_code == 0
        assert "Only the selected step ran again" in result.stdout
    diff = runner.invoke(cli.app, ["diff", *copies])
    assert diff.exit_code == 0
    assert "Only the selected step ran again" not in diff.stdout
