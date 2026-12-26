"""Import a synthetic weather trace, replay one step locally and compare the files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click import unstyle
from typer.testing import CliRunner

from agent_trace_viz import replay
from agent_trace_viz.cli import app, default_open_transform
from agent_trace_viz.parser.loader import load_trace

_TRACE = "a" * 32
_ROOT, _TOOL, _CHAT = "1" * 16, "2" * 16, "3" * 16


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def unexpected_request(*args: Any, **kwargs: Any) -> None:
        pytest.fail("The offline workflow must never contact a provider")

    monkeypatch.setattr(replay, "_deepseek", unexpected_request)
    monkeypatch.delenv("ATV_PRICING_FILE", raising=False)
    monkeypatch.chdir(tmp_path)


def _cli(*args: str | Path, error: bool = False) -> str:
    argv = [str(arg) for arg in args]
    assert default_open_transform(argv) == argv
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == (2 if error else 0), result.output
    return " ".join(unstyle(result.output).split())


def _span(sid: str, name: str, attrs: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    attributes = []
    for key, value in attrs.items():
        if isinstance(value, int):
            encoded = {"intValue": str(value)}
        else:
            encoded = {"stringValue": value if isinstance(value, str) else json.dumps(value)}
        attributes.append({"key": "gen_ai." + key, "value": encoded})
    return {
        "traceId": _TRACE,
        "spanId": sid,
        "parentSpanId": "" if sid == _ROOT else _ROOT,
        "name": name,
        "status": {"code": 1},
        "startTimeUnixNano": str(start * 1_000_000),
        "endTimeUnixNano": str(end * 1_000_000),
        "attributes": attributes,
    }


@pytest.fixture
def imported(tmp_path: Path) -> Path:
    args = {"city": "Oslo"}
    result = {"condition": "rain"}
    turns = [
        {"role": "user", "parts": [{"type": "text", "content": "Check Oslo."}]},
        {
            "role": "assistant",
            "parts": [
                {"type": "tool_call", "id": "c1", "name": "forecast", "arguments": args},
            ],
        },
        {
            "role": "tool",
            "parts": [
                {"type": "tool_call_response", "id": "c1", "response": result},
            ],
        },
        {"role": "user", "parts": [{"type": "text", "content": "What should I pack?"}]},
    ]
    spans = [
        _span(_ROOT, "trip planner", {"operation.name": "invoke_agent"}, 1, 100),
        _span(
            _TOOL,
            "forecast lookup",
            {
                "operation.name": "execute_tool",
                "tool.name": "forecast",
                "tool.call.id": "c1",
                "tool.call.arguments": args,
                "tool.call.result": result,
            },
            2,
            20,
        ),
        _span(
            _CHAT,
            "packing advice",
            {
                "operation.name": "chat",
                "request.model": "gpt-4o-mini",
                "system_instructions": [{"type": "text", "content": "Be brief."}],
                "input.messages": turns,
                "output.messages": [
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "content": "A coat."}],
                        "finish_reason": "stop",
                    }
                ],
                "usage.input_tokens": 80,
                "usage.output_tokens": 5,
            },
            25,
            80,
        ),
    ]
    raw = tmp_path / "source.json"
    raw.write_text(
        json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}), encoding="utf-8"
    )
    out = tmp_path / "runs"
    path = out / f"otel-{_TRACE}.jsonl"
    assert path.name in _cli("import-otel", raw, "-o", out)
    return path


@pytest.mark.parametrize("option", ["--prompt", "--prompt-file"])
def test_replay_with_tool_history_and_chinese_diff(
    tmp_path: Path, imported: Path, option: str
) -> None:
    before = imported.read_bytes()
    source = load_trace(imported)
    prompt = "只推荐一件。\n请用中文回答。"
    value: str | Path = prompt
    if option == "--prompt-file":
        value = tmp_path / "new prompt.txt"
        value.write_text(prompt, encoding="utf-8")

    output = imported.with_name("replayed.jsonl")
    report = _cli(
        "replay", imported, "--span", _CHAT, option, value, "-o", output, "--lang", "zh-CN"
    )
    assert "本地模拟" in report and "提示词变化" in report
    assert "只推荐一件" not in report and "Check Oslo." not in report
    assert imported.read_bytes() == before
    replayed = load_trace(output)
    assert replayed.run_id != source.run_id
    assert replayed.root_span_ids == [_ROOT]
    assert [s.atv["replay_mode"] for s in replayed.spans] == ["copied", "copied", "executed"]
    for prior, current in zip(source.spans, replayed.spans):
        assert current.atv["replay_of"] == {"run_id": source.run_id, "span_id": prior.span_id}
        if prior.span_id != _CHAT:
            assert current.events == prior.events

    chat = replayed.spans[-1]
    assert chat.atv["replay_provider"] == "demo"
    turns = replay.input_turns(chat)
    assert [t.role for t in turns] == ["system", "user", "assistant", "tool", "user"]
    assert turns[1].content == "Check Oslo." and turns[-1].content == prompt
    assert "forecast" in turns[2].content and "rain" in turns[3].content
    assert [e.body for e in chat.events[:-2]] == [e.body for e in source.spans[-1].events[:-2]]
    assert "A coat." not in output.read_text(encoding="utf-8")
    assert chat.input_tokens is None and chat.cost_source == "unavailable"

    diff = _cli("diff", imported, output, "--changed-only", "--lang", "zh-CN")
    assert "对齐 3 步" in diff and "单步重放" in diff
    assert "重放来源" in diff and "提示词变化" in diff and "回复变化" in diff
    assert "packing advice" in diff and "trip planner" not in diff and "forecast lookup" not in diff
    assert "工具调用变化" not in diff and "工具结果变化" not in diff
    assert "数据不完整" in diff
    assert "只推荐一件" not in diff and "Check Oslo." not in diff


def test_import_and_replay_refuse_existing_targets(tmp_path: Path, imported: Path) -> None:
    original = imported.read_bytes()
    message = _cli("import-otel", tmp_path / "source.json", "-o", imported.parent, error=True)
    assert "already exists" in message
    message = _cli("replay", imported, "--span", _CHAT, "-o", imported, error=True)
    assert "new output file" in message
    assert imported.read_bytes() == original
    assert list(imported.parent.iterdir()) == [imported]


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (["--span", _TOOL], "unsupported_messages"),
        (["--span", "missing"], "unknown step ID"),
        (["--span", _CHAT, "--prompt", "marker", "--prompt-file", "missing"], "choose"),
        (["--span", _CHAT, "--prompt-file", "missing"], "inaccessible"),
        (["--span", _CHAT, "--provider", "missing"], "expected demo"),
        (["--span", _CHAT, "--lang", "invalid"], "expected en"),
    ],
)
def test_replay_cli_errors_leave_no_output(imported: Path, args: list[str], reason: str) -> None:
    out = imported.with_name("invalid.jsonl")
    error = _cli("replay", imported, *args, "-o", out, error=True)
    assert reason in error
    assert "marker" not in error and "Check Oslo" not in error
    assert not out.exists()


def test_import_fault_does_not_echo_input(tmp_path: Path) -> None:
    source = tmp_path / "fault.json"
    source.write_text("private-marker", encoding="utf-8")
    out = tmp_path / "runs"
    error = _cli("import-otel", source, "-o", out, error=True)
    assert "Invalid OTLP JSON" in error and "private-marker" not in error
    assert not list(out.iterdir())
