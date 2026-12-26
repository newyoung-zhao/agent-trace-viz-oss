"""Reproduce the README walkthrough entirely offline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from agent_trace_viz import replay
from agent_trace_viz.cli import app
from agent_trace_viz.demo import write_demo_trace
from agent_trace_viz.export import export_trace
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.server.app import create_app


@pytest.mark.parametrize(
    "lang,question",
    [
        ("en", "When is last entry? Give only the time."),
        ("zh-CN", "最晚几点入馆？只回答时间。"),
    ],
)
def test_walkthrough(
    tmp_path: Path, lang: str, question: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay.http.client, "HTTPSConnection", Mock(side_effect=AssertionError))
    path = tmp_path / "museum.jsonl"
    args = ["demo", str(path), "--replay", "--lang", lang]
    with patch("agent_trace_viz.cli.launch") as launch:
        result = CliRunner().invoke(app, [*args, "--open", "--no-browser", "--port", "4040"])
        assert result.exit_code == 0, result.output
        launch.assert_called_once_with(str(path), port=4040, open_browser=False, lang=lang)
    original = path.read_bytes()
    assert CliRunner().invoke(app, args).exit_code == 2
    run = load_trace(path)
    client = TestClient(create_app(path))
    target = {"run_id": run.run_id, "span_id": "answer"}
    preview = client.get("/api/replay", params=target).json()
    assert preview["example_prompt"] == question
    assert preview["providers"] == [{"id": "demo", "model": "museum-demo"}]
    assert [m["role"] for m in preview["messages"]] == ["system", "user"]
    post = client.post(
        "/api/replay",
        json={
            **target,
            "provider": "demo",
            "revision": preview["revision"],
            "edits": [{"index": 1, "content": question}],
        },
    )
    assert post.status_code == 200
    copy = post.json()["run_id"]
    for a, b in ((run.run_id, copy), (copy, run.run_id)):
        diff = client.get("/api/diff", params={"a": a, "b": b}).json()
        assert len(diff["aligned_pairs"]) == 3
        (changed,) = (p for p in diff["aligned_pairs"] if p["diff_type"] != "identical")
        assert changed["a_span_id"] == changed["b_span_id"] == "answer"
        assert set(changed["changed_fields"]) == {
            "prompt_changed",
            "response_changed",
            "tokens_changed",
        }
    step = load_trace(tmp_path / f"{copy}.jsonl").spans[-1]
    assert step.atv["museum_demo"] == lang and step.atv["replay_provider"] == "demo"
    assert step.events[-1].body["content"] == "17:30"
    assert step.output_tokens == 4 and step.cost_usd == 0.00013 and step.duration_ms == 380
    assert replay.preview(step, live=False)["example_prompt"] == preview["messages"][1]["content"]
    assert client.get("/api/trends").json()["excluded_replays"] == 1
    report = export_trace(path, tmp_path / "report.html", lang=lang).read_text(encoding="utf-8")
    assert ("均为虚构" if lang == "zh-CN" else "fictional") in report
    command = ["diff", str(path), str(tmp_path / f"{copy}.jsonl"), "--lang", lang]
    cli = CliRunner().invoke(app, command)
    assert cli.exit_code == 0 and ("均为虚构" if lang == "zh-CN" else "Fictional") in cli.output
    assert path.read_bytes() == original


def test_custom_edits_never_claim_scripted_metrics(tmp_path: Path) -> None:
    trace = load_trace(write_demo_trace(tmp_path / "original.jsonl", replay_lang="en"))
    step = trace.spans[-1]
    for index in (0, 1):
        target = tmp_path / f"edit-{index}.jsonl"
        edit = replay.Edit(index=index, content="A different museum")
        replay.replay_trace(trace, "answer", [edit], "demo", target)
        result = load_trace(target).spans[-1]
        assert "A different museum" in result.events[-1].body["content"]
        assert result.cost_source == "unavailable"
        assert result.output_tokens is None and "museum_demo" not in result.atv
        assert replay.preview(result, live=False)["example_prompt"] is None
    step.atv["content_capture"] = "disabled"
    assert replay.preview(step, live=False)["example_prompt"] is None


def test_scripted_replies_only_apply_to_the_offline_provider(tmp_path: Path) -> None:
    trace = load_trace(write_demo_trace(tmp_path / "original.jsonl", replay_lang="en"))
    step = trace.spans[-1]
    edit = replay.Edit(index=1, content=replay.preview(step, live=True)["example_prompt"])
    output = tmp_path / "copy.jsonl"
    with patch.object(
        replay, "_deepseek", return_value=replay.Reply("Mock", "test", "stop", {})
    ) as adapter:
        replay.replay_trace(trace, "answer", [edit], "deepseek", output)
    adapter.assert_called_once()
    updated = load_trace(output).spans[-1]
    assert updated.events[-1].body["content"] == "Mock"
    assert "museum_demo" not in updated.atv
    assert updated.cost_source == "unavailable" and updated.input_tokens is None


def test_bad_demo_locale_does_not_create_output(tmp_path: Path) -> None:
    dest = tmp_path / "bad.jsonl"
    for flags in (["--lang", "zh-CN"], ["--replay", "--lang", "unknown"]):
        assert CliRunner().invoke(app, ["demo", str(dest), *flags]).exit_code == 2
        assert not dest.exists()
