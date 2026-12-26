"""Local replay through the same HTTP boundary as the viewer."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from agent_trace_viz import replay
from agent_trace_viz.demo import write_demo_trace
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.server.app import create_app


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(replay.http.client, "HTTPSConnection", Mock(side_effect=AssertionError))


def _review(client: TestClient) -> dict[str, str]:
    data = client.get("/api/runs").json()
    run_id = data["runs"][0]["run_id"]
    rows = client.get(f"/api/runs/{run_id}/spans?flat=true").json()["spans"]
    step = next(s for s in rows if s["name"] == "Draft itinerary")
    selection = {"run_id": run_id, "span_id": step["span_id"]}
    view = client.get("/api/replay", params=selection)
    assert view.status_code == 200
    assert "no-store" in view.headers["cache-control"]
    assert [m["editable"] for m in view.json()["messages"]] == [True, False, False]
    return {**selection, "revision": view.json()["revision"], "provider": "demo"}


def test_new_copy_visible_only_in_original_session_and_compares_both_ways(tmp_path: Path) -> None:
    path = write_demo_trace(tmp_path / "trip.jsonl", step_delay=0)
    saved = path.read_bytes()
    write_demo_trace(tmp_path / "private.jsonl", run_id="unrelated", step_delay=0)
    client = TestClient(create_app(path))
    request = _review(client)
    result = client.post(
        "/api/replay", json={**request, "edits": [{"index": 0, "content": "只安排一个室内景点。"}]}
    )
    assert result.status_code == 200
    run = result.json()["run_id"]
    old = request["run_id"]
    sid = request["span_id"]
    assert result.json()["source_run_id"] == old and result.json()["source_span_id"] == sid
    assert result.json()["span_id"] == sid and result.json()["provider"] == "demo"
    assert saved == path.read_bytes()
    assert client.get("/api/runs/unrelated").status_code == 404
    assert {r["run_id"] for r in client.get("/api/runs").json()["runs"]} == {old, run}
    assert len(client.get("/api/live/files").json()["files"]) == 2
    assert TestClient(create_app(path)).get("/api/runs").json()["total"] == 1
    destination = tmp_path / f"{run}.jsonl"
    from agent_trace_viz.export import export_trace

    report = export_trace(destination, tmp_path / "replayed.html", lang="zh-CN").read_text()
    assert "单步重放 · demo" in report and "整次统计包含这些副本" in report
    copy = load_trace(destination)
    assert destination.stat().st_mode & 0o077 == 0
    assert len(copy.spans) == 6
    assert sum(s.atv["replay_mode"] == "executed" for s in copy.spans) == 1
    assert (
        next(s for s in copy.spans if s.span_id == sid).events[0].body["content"]
        == "只安排一个室内景点。"
    )
    for a, b in [(old, run), (run, old)]:
        diff = client.get("/api/diff", params={"a": a, "b": b}).json()
        assert not diff["only_in_a"] and not diff["only_in_b"]
        pairs = diff["aligned_pairs"]
        assert len(pairs) == 6 and all(p["match_basis"] == "replay" for p in pairs)
        changed = [p for p in pairs if p["changed_fields"]]
        assert len(changed) == 1 and changed[0]["a_span_id"] == sid
        assert {"prompt_changed", "response_changed"} <= set(changed[0]["changed_fields"])


def test_live_needs_both_explicit_switch_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_demo_trace(tmp_path / "sample.jsonl", step_delay=0)
    disabled = TestClient(create_app(path))
    enabled = TestClient(create_app(path, allow_deepseek=True))
    request = {**_review(enabled), "provider": "deepseek"}
    assert enabled.post("/api/replay", json=request).status_code == 403
    ephemeral = uuid4().hex
    monkeypatch.setenv("DEEPSEEK_API_KEY", ephemeral)
    assert disabled.post("/api/replay", json=request).status_code == 403
    selected = {k: request[k] for k in ("run_id", "span_id")}
    info = enabled.get("/api/replay", params=selected)
    assert [p["id"] for p in info.json()["providers"]] == ["demo", "deepseek"]
    assert ephemeral not in info.text
    fake = Mock(return_value=replay.Reply("One indoor museum.", "mock", "stop", {}))
    monkeypatch.setattr(replay, "_deepseek", fake)
    bad = enabled.post("/api/replay", json=request, headers={"Origin": "https://example.com"})
    assert bad.status_code == 403
    assert enabled.post("/api/replay", json={**request, "run_id": "gone"}).status_code == 404
    assert enabled.post("/api/replay", json={**request, "revision": "b" * 64}).status_code == 409
    assert (
        enabled.post(
            "/api/replay", json={**request, "edits": [{"index": 1, "content": "tool"}]}
        ).status_code
        == 422
    )
    for extra in [
        {"api_key": ephemeral},
        {"edits": [{"content": ephemeral}]},
        {"provider": ephemeral},
    ]:
        resp = enabled.post("/api/replay", json={**request, **extra})
        assert resp.status_code == 422 and ephemeral not in resp.text
    assert not fake.called
    good = enabled.post("/api/replay", json=request)
    assert good.status_code == 200 and ephemeral not in good.text
    fake.assert_called_once()
    assert all(ephemeral not in p.read_text() for p in tmp_path.glob("*.jsonl"))


def test_stale_review_and_blocked_provider_never_write_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_demo_trace(tmp_path / "trip.jsonl", step_delay=0)
    app = create_app(path, allow_deepseek=True)
    client = TestClient(app)
    request = {**_review(client), "provider": "deepseek"}
    monkeypatch.setenv("DEEPSEEK_API_KEY", uuid4().hex)
    provider = Mock(side_effect=replay.ProviderError("provider_unavailable"))
    monkeypatch.setattr(replay, "_deepseek", provider)
    with app.state.replay_lock:
        assert client.post("/api/replay", json=request).status_code == 429
    assert not provider.called
    path.write_text(path.read_text().replace("I prefer museums", "I prefer cafes"))
    assert client.post("/api/replay", json=request).status_code == 409
    assert not provider.called
    request = {**_review(client), "provider": "deepseek"}
    for _ in range(2):
        assert client.post("/api/replay", json=request).status_code == 502
    assert provider.call_count == 2
    assert list(tmp_path.iterdir()) == [path]


def test_replay_of_disabled_content_is_blocked(tmp_path: Path) -> None:
    from agent_trace_viz.sanitize import sanitize_trace

    path = sanitize_trace(
        write_demo_trace(tmp_path / "trip.jsonl", step_delay=0), tmp_path / "anonymous.jsonl"
    )
    trace = load_trace(path)
    sid = next(s.span_id for s in trace.spans if s.operation == "chat")
    params = {"run_id": trace.run_id, "span_id": sid}
    client = TestClient(create_app(path))
    view = client.get("/api/replay", params=params).json()
    assert view["disabled_reason"] == "content_disabled" and view["messages"] == []
    assert (
        client.post(
            "/api/replay", json={**params, "revision": view["revision"], "provider": "demo"}
        ).status_code
        == 422
    )
