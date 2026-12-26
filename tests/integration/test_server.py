"""Server API integration tests."""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_trace_viz.server.app import create_app
from agent_trace_viz.server.routes import live

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "traces"


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    directory = tmp_path / "traces"
    directory.mkdir()
    for trace in FIXTURES.glob("*.jsonl"):
        shutil.copy2(trace, directory)
    return TestClient(create_app(trace_dir=directory))


def test_list_runs(client: TestClient) -> None:
    resp = client.get("/api/runs")
    assert resp.status_code == 200
    payload = resp.json()
    run_ids = {r["run_id"] for r in payload["runs"]}
    assert {"simple_chat", "agent_with_tools", "with_error"} <= run_ids
    assert payload["total"] >= 3
    assert all("path" not in run for run in payload["runs"])


def test_api_reference_works_offline(client: TestClient) -> None:
    reference = client.get("/api/docs")
    assert reference.status_code == 200
    assert "<script" not in reference.text and "https://" not in reference.text
    schema = client.get("/api/openapi.json").json()
    for path in schema["paths"]:
        assert path in reference.text


def test_health_security_headers_and_directory_scope(client: TestClient, tmp_path: Path) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert "/" not in health.json()["trace_directory"]
    assert health.headers["x-content-type-options"] == "nosniff"
    assert health.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in health.headers["content-security-policy"]
    assert client.get("/api/health", headers={"Host": "attacker.invalid"}).status_code == 400

    # A query parameter cannot switch the server to an arbitrary local directory.
    response = client.get("/api/runs", params={"dir": str(tmp_path)})
    run_ids = {run["run_id"] for run in response.json()["runs"]}
    assert "simple_chat" in run_ids


def test_run_meta_and_spans(client: TestClient) -> None:
    meta = client.get("/api/runs/agent_with_tools")
    assert meta.status_code == 200
    assert meta.json()["n_spans"] == 4
    assert meta.json()["root_spans"][0]["name"] == "AgentExecutor"

    flat = client.get("/api/runs/agent_with_tools/spans", params={"flat": "true"})
    assert flat.status_code == 200
    assert len(flat.json()["spans"]) == 4

    tree = client.get("/api/runs/agent_with_tools/spans")
    assert tree.status_code == 200
    roots = tree.json()["roots"]
    assert len(roots) == 1
    assert len(roots[0]["children"]) == 3


def test_timeline(client: TestClient) -> None:
    resp = client.get("/api/runs/agent_with_tools/timeline")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_duration_ms"] == 8000.0
    spans = [s for lane in data["lanes"] for s in lane["spans"]]
    assert len(spans) == 4
    assert {s["operation"] for s in spans} == {"chat", "execute_tool", "invoke_agent"}


def test_cost_aggregates(client: TestClient) -> None:
    resp = client.get("/api/runs/agent_with_tools/cost")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_usd"] > 0
    assert data["unavailable_spans"] == 0
    by_model = {m["model"]: m for m in data["by_model"]}
    assert by_model["gpt-4o-mini"]["tokens_in"] == 290
    assert by_model["gpt-4o-mini"]["tokens_out"] == 80
    by_tool = {t["tool"]: t for t in data["by_tool"]}
    assert by_tool["get_weather"]["count"] == 1


def test_cost_summary_and_tree_distinguish_missing_price_from_zero(tmp_path: Path) -> None:
    _write_trace(
        tmp_path / "mixed.jsonl",
        "mixed",
        [
            {"operation": "invoke_agent", "span_id": "root"},
            {"operation": "chain", "parent_span_id": "root"},
            {"operation": "execute_tool", "parent_span_id": "root"},
            {"operation": "chat", "parent_span_id": "root"},
            {
                "operation": "embeddings",
                "parent_span_id": "root",
                "attributes": {"gen_ai.usage.input_tokens": 0},
            },
            {
                "operation": "chat",
                "parent_span_id": "root",
                "atv": {"cost_source": "reported", "cost_usd": 0.0},
            },
        ],
    )
    client = TestClient(create_app(tmp_path))
    cost = client.get("/api/runs/mixed/cost").json()
    totals = client.get("/api/runs/mixed/summary").json()["totals"]
    assert cost["unavailable_spans"] == totals["unavailable_cost_spans"] == 2
    assert cost["total_usd"] == totals["cost_usd"] == 0.0
    children = client.get("/api/runs/mixed/spans").json()["roots"][0]["children"]
    chats = [child for child in children if child["operation"] == "chat"]
    assert [chat["atv"]["cost_source"] for chat in chats] == ["unavailable", "reported"]


def test_span_detail_and_404(client: TestClient) -> None:
    resp = client.get("/api/runs/agent_with_tools/spans/s2")
    assert resp.status_code == 200
    span = resp.json()["span"]
    assert span["operation"] == "execute_tool"
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/runs/agent_with_tools/spans/nope").status_code == 404


def test_note_writes_back(tmp_path: Path) -> None:
    dst = tmp_path / "note_copy.jsonl"
    shutil.copy2(FIXTURES / "simple_chat.jsonl", dst)
    note_client = TestClient(create_app(trace_dir=tmp_path))
    resp = note_client.post("/api/runs/simple_chat/spans/s1/note", json={"text": "first step"})
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    content = dst.read_text(encoding="utf-8")
    assert '"notes"' in content and '"created_at"' in content
    assert note_client.post(
        "/api/runs/simple_chat/spans/s1/note", json={"text": "   "}
    ).status_code == 422


def test_notes_round_trip_unicode_line_separators(client: TestClient) -> None:
    endpoint = "/api/runs/simple_chat/spans/s1"
    texts = ["check\u2028weather\u2029tomorrow", "follow up"]
    for text in texts:
        assert client.post(endpoint + "/note", json={"text": text}).status_code == 200
    notes = client.get(endpoint).json()["span"]["atv"]["notes"]
    assert [note["text"] for note in notes] == texts


def test_browser_writes_require_same_origin(client: TestClient) -> None:
    payload = {"run_id": "simple_chat"}
    for origin in ("null", "http://localhost:4123"):
        response = client.post("/api/export", json=payload, headers={"Origin": origin})
        assert response.status_code == 403
    response = client.post("/api/export", json=payload, headers={"Origin": "http://testserver"})
    assert response.status_code == 200


def test_concurrent_notes_are_not_lost(tmp_path: Path) -> None:
    dst = tmp_path / "note_copy.jsonl"
    shutil.copy2(FIXTURES / "simple_chat.jsonl", dst)
    app = create_app(trace_dir=tmp_path)
    store = app.state.trace_store

    def append(index: int) -> bool:
        return store.append_note(
            "simple_chat",
            "s1",
            {"text": f"note {index}", "created_at": "1970-01-01T00:00:00+00:00"},
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(append, range(8)))
    span = next(item for item in store.get_trace("simple_chat").spans if item.span_id == "s1")
    assert len(span.atv["notes"]) == 8


def _write_trace(path: Path, run_id: str, spans: list[dict]) -> None:
    lines = []
    for i, span in enumerate(spans):
        line = {"schema_version": "0.1", "run_id": run_id, **span}
        line.setdefault("span_id", f"s{i}")
        line.setdefault("parent_span_id", None)
        line.setdefault("name", "chat gpt-4o-mini")
        line.setdefault("operation", "chat")
        line.setdefault("start_time_ns", (i + 1) * 1_000_000)
        line.setdefault("end_time_ns", (i + 2) * 1_000_000)
        line.setdefault("duration_ms", 1.0)
        line.setdefault("status", "ok")
        line.setdefault("error", None)
        line.setdefault("attributes", {})
        line.setdefault("events", [])
        line.setdefault("atv", {})
        lines.append(json.dumps(line, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_issues_endpoint_detects_loop(tmp_path: Path) -> None:
    tool = {
        "name": "execute_tool get_weather", "operation": "execute_tool",
        "parent_span_id": "root",
        "attributes": {"gen_ai.tool.name": "get_weather"},
        "events": [
            {"name": "gen_ai.tool.input", "timestamp_ns": 0, "body": {"city": "beijing"}},
            {"name": "gen_ai.tool.message", "timestamp_ns": 0, "body": {"role": "tool", "content": "ok"}},
        ],
    }
    _write_trace(
        tmp_path / "loop.jsonl",
        "loop_run",
        [{"span_id": "root", "name": "agent", "operation": "invoke_agent", "parent_span_id": None}, tool, tool, tool],
    )
    client = TestClient(create_app(trace_dir=tmp_path))
    resp = client.get("/api/runs/loop_run/issues")
    assert resp.status_code == 200
    types = [i["type"] for i in resp.json()["issues"]]
    assert "excessive_repeat" in types


def test_diff_endpoint(tmp_path: Path) -> None:
    base = {
        "name": "chat gpt-4o-mini", "operation": "chat", "parent_span_id": "root",
        "attributes": {"gen_ai.response.model": "gpt-4o-mini"},
        "events": [{"name": "gen_ai.user.message", "timestamp_ns": 0, "body": {"role": "user", "content": "hello"}}],
    }
    changed = {
        "name": "chat gpt-4o-mini", "operation": "chat", "parent_span_id": "root",
        "attributes": {"gen_ai.response.model": "gpt-4o-mini"},
        "events": [{"name": "gen_ai.user.message", "timestamp_ns": 0, "body": {"role": "user", "content": "hello world"}}],
    }
    _write_trace(
        tmp_path / "a.jsonl", "run_a", [{"span_id": "root", "name": "agent", "operation": "invoke_agent", "parent_span_id": None}, base],
    )
    _write_trace(
        tmp_path / "b.jsonl", "run_b", [{"span_id": "root", "name": "agent", "operation": "invoke_agent", "parent_span_id": None}, changed],
    )
    client = TestClient(create_app(trace_dir=tmp_path))
    resp = client.get("/api/diff", params={"a": "run_a", "b": "run_b"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["run_a"] == "run_a" and data["run_b"] == "run_b"
    assert len(data["aligned_pairs"]) == 2
    chat = next(p for p in data["aligned_pairs"] if p["a_span_id"] == "s1")
    assert chat["diff_type"] == "prompt_changed"
    assert client.get("/api/diff", params={"a": "run_a", "b": "run_a"}).status_code == 400


def test_export_endpoint(tmp_path: Path) -> None:
    shutil.copy2(FIXTURES / "simple_chat.jsonl", tmp_path / "simple_chat.jsonl")
    client = TestClient(create_app(trace_dir=tmp_path))
    resp = client.post("/api/export", json={"run_id": "simple_chat", "format": "html"})
    assert resp.status_code == 200
    url = resp.json()["url"]
    html_resp = client.get(url)
    assert html_resp.status_code == 200
    assert "<h1>Trace simple_chat</h1>" in html_resp.text
    assert "PORTABLE REPORT" in html_resp.text
    assert "Execution timeline" in html_resp.text
    assert "<script" not in html_resp.text.lower()


def test_export_sanitizes_untrusted_run_id(tmp_path: Path) -> None:
    _write_trace(tmp_path / "unsafe.jsonl", "../outside", [{}])
    client = TestClient(create_app(trace_dir=tmp_path))
    response = client.post("/api/export", json={"run_id": "../outside", "format": "html"})
    assert response.status_code == 200
    filename = response.json()["filename"]
    assert ".." not in filename and "/" not in filename
    assert (tmp_path / "exports" / filename).is_file()
    assert not (tmp_path.parent / "outside.html").exists()


def test_run_summary_reports_totals_and_critical_path(client: TestClient) -> None:
    resp = client.get("/api/runs/agent_with_tools/summary")
    assert resp.status_code == 200
    payload = resp.json()
    totals = payload["totals"]
    assert totals["spans"] > 0
    assert totals["duration_ms"] >= 0
    assert payload["critical_path"]
    assert payload["critical_path"][0]["span_id"]
    assert isinstance(payload["token_timeline"], list)
    assert all("self_ms" in row for row in payload["bottlenecks"])


def test_run_summary_for_unknown_run(client: TestClient) -> None:
    assert client.get("/api/runs/nope/summary").status_code == 404


def test_search_finds_spans_by_text(client: TestClient) -> None:
    resp = client.get("/api/runs/agent_with_tools/search", params={"q": "weather"})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["scanned"] > 0
    for hit in payload["hits"]:
        assert hit["span_id"]
        assert any("weather" in m["snippet"].lower() for m in hit["matches"])


def test_search_supports_facets_and_filters(client: TestClient) -> None:
    payload = client.get("/api/runs/agent_with_tools/search").json()
    assert payload["facets"]["operations"]
    assert payload["facets"]["statuses"]

    errors = client.get(
        "/api/runs/with_error/search", params={"errors_only": "true"}
    ).json()
    assert errors["total"] >= 1
    assert all(hit["status"] == "error" for hit in errors["hits"])


def test_search_rejects_oversized_queries(client: TestClient) -> None:
    assert client.get("/api/runs/agent_with_tools/search", params={"q": "x" * 501}).status_code == 422


def test_live_files_lists_tailable_traces(client: TestClient) -> None:
    payload = client.get("/api/live/files").json()
    names = {f["file"] for f in payload["files"]}
    assert "agent_with_tools.jsonl" in names
    assert all("records" in f for f in payload["files"])
    assert all("run_ids" in f for f in payload["files"])


def test_live_stream_rejects_paths_outside_the_directory(client: TestClient) -> None:
    assert client.get("/api/live/stream", params={"file": "../secrets.jsonl"}).status_code in {400, 403, 404}


def test_file_mode_limits_all_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live, "MAX_STREAM_SECONDS", 0)
    selected = tmp_path / "weather.trace"
    _write_trace(selected, "weather", [{}])
    _write_trace(tmp_path / "travel.jsonl", "travel", [{}])
    _write_trace(tmp_path / "another.jsonl", "weather", [{"name": "another run"}])
    client = TestClient(create_app(selected))
    runs = client.get("/api/runs").json()["runs"]
    assert [run["source_file"] for run in runs] == [selected.name]
    assert client.get("/api/health").json()["run_count"] == 1
    assert client.get("/api/runs/weather").status_code == 200
    assert client.get("/api/runs/travel").status_code == 404
    assert client.get("/api/diff?a=weather&b=travel").status_code == 404
    assert client.post("/api/runs/travel/spans/s0/note", json={"text": "note"}).status_code == 404
    assert client.post("/api/export", json={"run_id": "travel"}).status_code == 404
    assert client.post("/api/export", json={"run_id": "weather"}).status_code == 200
    files = client.get("/api/live/files").json()["files"]
    assert [entry["file"] for entry in files] == [selected.name]
    assert client.get("/api/live/stream?file=travel.jsonl").status_code == 404
    assert client.get("/api/live/stream?file=weather.trace").status_code == 200


def test_directory_skips_links_and_non_trace_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live, "MAX_STREAM_SECONDS", 0)
    directory = tmp_path / "traces"
    directory.mkdir()
    _write_trace(directory / "weather.jsonl", "weather", [{}])
    _write_trace(directory / "notes.txt", "notes", [{}])
    _write_trace(tmp_path / "travel.jsonl", "travel", [{}])
    (directory / "link.jsonl").symlink_to(tmp_path / "travel.jsonl")
    (directory / "broken.jsonl").symlink_to(tmp_path / "missing.jsonl")
    client = TestClient(create_app(directory))
    assert client.get("/api/runs").json()["total"] == 1
    assert client.get("/api/runs/travel").status_code == 404
    files = client.get("/api/live/files").json()["files"]
    assert [f["file"] for f in files] == ["weather.jsonl"]
    for filename in ("link.jsonl", "broken.jsonl", "notes.txt"):
        assert client.get("/api/live/stream", params={"file": filename}).status_code == 404


def test_live_stream_preserves_utf8_across_byte_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "weather.jsonl"
    _write_trace(path, "weather", [{"name": "北京 ⛅"}, {"name": "杭州 ☀"}])
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"other":"not a span"}\n')
    monkeypatch.setattr(live, "MAX_EVENT_BYTES", path.read_bytes().index("北".encode()) + 1)
    monkeypatch.setattr(live, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(live, "MAX_STREAM_SECONDS", 0.1)
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/live/files").json()["files"][0]["records"] == 2
    response = client.get("/api/live/stream?file=weather.jsonl&tail=false")
    assert response.status_code == 200
    names = [
        span["name"]
        for line in response.text.splitlines() if line.startswith("data: ")
        for span in json.loads(line[6:]).get("spans", [])
    ]
    assert names == ["北京 ⛅", "杭州 ☀"]


def test_export_supports_every_format(client: TestClient) -> None:
    for fmt, extension, needle in [
        ("json", "json", '"run_id"'),
        ("csv", "csv", "span_id"),
        ("markdown", "md", "# trace"),
        ("html", "html", "<!doctype html>"),
    ]:
        created = client.post("/api/export", json={"run_id": "agent_with_tools", "format": fmt})
        assert created.status_code == 200, fmt
        body = created.json()
        assert body["filename"].endswith(extension)
        downloaded = client.get(body["url"])
        assert downloaded.status_code == 200
        assert needle in downloaded.text.lower()


def test_export_rejects_unknown_format(client: TestClient) -> None:
    resp = client.post("/api/export", json={"run_id": "agent_with_tools", "format": "pdf"})
    assert resp.status_code == 422


def test_exports_are_scoped_to_this_session_and_unchanged_files(tmp_path: Path) -> None:
    _write_trace(tmp_path / "weather.jsonl", "weather", [{}])
    client = TestClient(create_app(tmp_path))
    created = client.post("/api/export", json={"run_id": "weather"}).json()
    assert client.get(created["url"]).status_code == 200
    other = TestClient(create_app(tmp_path))
    assert other.get(created["url"]).status_code == 404
    target = tmp_path / "exports" / created["filename"]
    target.write_text("unrelated data", encoding="utf-8")
    assert client.get(created["url"]).status_code == 404
    target.unlink()
    target.symlink_to(tmp_path / "weather.jsonl")
    assert client.get(created["url"]).status_code == 404
    assert client.post("/api/export", json={"run_id": "weather"}).status_code == 403


def test_export_rejects_linked_directory(tmp_path: Path) -> None:
    _write_trace(tmp_path / "weather.jsonl", "weather", [{}])
    other = tmp_path / "other"
    other.mkdir()
    (tmp_path / "exports").symlink_to(other, target_is_directory=True)
    client = TestClient(create_app(tmp_path))
    assert client.post("/api/export", json={"run_id": "weather"}).status_code == 403
    assert not list(other.iterdir())


def test_duration_only_spans_and_precise_timeline_lanes(tmp_path: Path) -> None:
    import json

    start = 1_760_000_000_000_000_003
    steps = [
        {"run_id": "timed", "name": sid, "span_id": sid,
         "start_time_ns": start + offset, "duration_ms": ms}
        for sid, offset, ms in [
            ("a", 0, 1), ("b", 999_999, 0.5), ("c", 1_000_000, 2),
        ]
    ]
    (tmp_path / "timed.jsonl").write_text(
        "\n".join(map(json.dumps, steps)), encoding="utf-8"
    )
    (tmp_path / "other.jsonl").write_text(
        json.dumps({**steps[0], "run_id": "other", "duration_ms": 5}), encoding="utf-8"
    )
    client = TestClient(create_app(trace_dir=tmp_path))
    timeline = client.get("/api/runs/timed/timeline").json()
    assert timeline["total_duration_ms"] == 3.0
    lanes = timeline["lanes"]
    assert [[s["span_id"] for s in lane["spans"]] for lane in lanes] == [["a", "c"], ["b"]]
    assert lanes[0]["spans"][1]["width_pct"] == 66.667
    assert client.get("/api/runs/timed/summary").json()["totals"]["duration_ms"] == 3
    diff = client.get("/api/diff?a=timed&b=other").json()
    assert diff["duration_ms_a"] == 3 and diff["duration_ms_b"] == 5
    assert diff["aligned_pairs"][0]["changed_fields"] == []
