"""CLI argument pre-processing tests."""

from __future__ import annotations

from pathlib import Path

from click import unstyle
from typer.testing import CliRunner

from agent_trace_viz import __version__
from agent_trace_viz.cli import app, default_open_transform


def test_bare_path_maps_to_open() -> None:
    assert default_open_transform(["run.jsonl"]) == ["open", "run.jsonl"]
    assert default_open_transform(["--port", "8080", "run.jsonl"]) == [
        "open",
        "--port",
        "8080",
        "run.jsonl",
    ]


def test_known_commands_untouched() -> None:
    assert default_open_transform(["cost", "run.jsonl"]) == ["cost", "run.jsonl"]
    assert default_open_transform(["validate", "run.jsonl"]) == ["validate", "run.jsonl"]
    assert default_open_transform(["diff", "a.jsonl", "b.jsonl"]) == [
        "diff", "a.jsonl", "b.jsonl"
    ]
    assert default_open_transform(["doctor"]) == ["doctor"]


def test_flags_only_untouched() -> None:
    assert default_open_transform(["--help"]) == ["--help"]


def test_version_flag() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_doctor_command() -> None:
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "package" in result.stdout and "viewer" in result.stdout


def test_export_format_value_is_not_treated_as_a_path() -> None:
    assert default_open_transform(["export", "run.jsonl", "--format", "csv"]) == [
        "export",
        "run.jsonl",
        "--format",
        "csv",
    ]


def test_search_command_prints_hits() -> None:
    fixture = "tests/fixtures/traces/agent_with_tools.jsonl"
    result = CliRunner().invoke(app, ["search", fixture, "weather"])
    assert result.exit_code == 0, result.output
    assert "match" in result.stdout


def test_search_command_reports_no_match() -> None:
    fixture = "tests/fixtures/traces/agent_with_tools.jsonl"
    result = CliRunner().invoke(app, ["search", fixture, "zzz-not-present-zzz"])
    assert result.exit_code == 0
    assert "no match" in result.stdout


def test_export_command_writes_markdown() -> None:
    import tempfile
    from pathlib import Path

    fixture = Path("tests/fixtures/traces/agent_with_tools.jsonl")
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "report.md"
        result = CliRunner().invoke(
            app, ["export", str(fixture), "-o", str(target), "--format", "markdown"]
        )
        assert result.exit_code == 0, result.output
        assert target.read_text(encoding="utf-8").startswith("# Trace")


def test_export_command_rejects_unknown_format() -> None:
    fixture = "tests/fixtures/traces/agent_with_tools.jsonl"
    result = CliRunner().invoke(app, ["export", fixture, "--format", "pdf"])
    assert result.exit_code != 0


def test_analyze_reports_error_spans_even_without_rule_hits() -> None:
    fixture = "tests/fixtures/traces/with_error.jsonl"
    result = CliRunner().invoke(app, ["analyze", fixture])
    assert result.exit_code == 0, result.output
    # A failed span must not be reported as "no issues detected".
    assert "error span" in result.stdout
    assert "no issues detected" not in result.stdout


def test_demo_command_writes_a_valid_trace(tmp_path: Path) -> None:
    target = tmp_path / "demo.jsonl"
    result = CliRunner().invoke(app, ["demo", str(target)])
    assert result.exit_code == 0, result.output
    assert "demo trace written" in result.output
    from agent_trace_viz.parser.loader import load_trace

    trace = load_trace(target)
    assert trace.n_spans == 6
    assert {span.operation for span in trace.spans} >= {
        "invoke_agent",
        "chat",
        "execute_tool",
    }


def test_write_demo_trace_is_instant_and_openable(tmp_path: Path) -> None:
    from agent_trace_viz.demo import write_demo_trace
    from agent_trace_viz.parser.loader import load_trace

    path = write_demo_trace(tmp_path / "d.jsonl", step_delay=0)
    trace = load_trace(path)
    assert trace.n_spans == 6
    # Every span must be closed and timed for the waterfall to render.
    assert all(span.end_time_ns is not None for span in trace.spans)


def test_cost_warns_about_unpriced_model(tmp_path: Path) -> None:
    import json

    span = {
        "run_id": "r1",
        "span_id": "s1",
        "name": "chat private-model-x",
        "operation": "chat",
        "start_time_ns": 0,
        "end_time_ns": 1_000_000,
        "status": "ok",
        "attributes": {
            "gen_ai.response.model": "private-model-x",
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.output_tokens": 20,
        },
        "atv": {"cost_usd": 0.0, "cost_source": "unavailable"},
        "events": [],
    }
    trace_file = tmp_path / "unpriced.jsonl"
    trace_file.write_text(json.dumps(span) + "\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["cost", str(trace_file)])
    assert result.exit_code == 0, result.output
    assert "no bundled price" in result.stdout
    assert "ATV_PRICING_FILE" in result.stdout
    assert "private-model-x" in result.stdout


def test_demo_respects_existing_files_and_does_not_follow_symlinks(tmp_path: Path) -> None:
    original = tmp_path / "recording.jsonl"
    original.write_text("keep me", encoding="utf-8")
    link = tmp_path / "demo.jsonl"
    link.symlink_to(original)
    runner = CliRunner()
    for path in (original, link):
        result = runner.invoke(app, ["demo", str(path)])
        assert result.exit_code == 2
        # Rich may style the two hyphens separately on a color terminal.
        assert "--force" in unstyle(result.output)
    result = runner.invoke(app, ["demo", str(link), "--force"])
    assert result.exit_code == 0, result.output
    assert not link.is_symlink()
    assert runner.invoke(app, ["validate", str(link)]).exit_code == 0
    assert original.read_text(encoding="utf-8") == "keep me"


def test_demo_open_forwards_viewer_options(tmp_path: Path) -> None:
    from unittest.mock import patch

    output = tmp_path / "trace data" / "trip.jsonl"
    with patch("agent_trace_viz.cli.launch") as launch:
        result = CliRunner().invoke(
            app, ["demo", str(output), "--open", "--port", "4949", "--no-browser"]
        )
    assert result.exit_code == 0, result.output
    launch.assert_called_once_with(str(output), port=4949, open_browser=False)
    assert output.is_file()


def test_validate_rejects_empty_or_malformed_traces(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    for content in ("\n", '{"message":"private-content"}'):
        path.write_text(content, encoding="utf-8")
        result = CliRunner().invoke(app, ["validate", str(path)])
        assert result.exit_code == 2
        assert "private-content" not in result.output
        assert "Traceback" not in result.output


def test_cost_warns_when_no_usage_was_recorded(tmp_path: Path) -> None:
    path = tmp_path / "missing.jsonl"
    path.write_text(
        '{"name":"agent","operation":"chat","start_time_ns":1,"span_id":"s","run_id":"r"}',
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["cost", str(path)])
    assert result.exit_code == 0, result.output
    assert "subtotal only" in result.stdout


def test_export_chinese_report_and_reject_unknown_locale(tmp_path: Path) -> None:
    output = tmp_path / "report.html"
    args = ["export", "tests/fixtures/traces/simple_chat.jsonl", "-o", str(output), "--lang"]
    runner = CliRunner()
    assert runner.invoke(app, [*args, "invalid"]).exit_code == 2
    assert not output.exists()
    result = runner.invoke(app, [*args, "zh-CN"])
    assert result.exit_code == 0, result.output
    html = output.read_text(encoding="utf-8")
    assert '<html lang="zh-CN">' in html and "执行时间线" in html


def test_chinese_comparison_reveals_extra_lookups(tmp_path: Path, monkeypatch) -> None:
    import runpy

    monkeypatch.delenv("ATV_PRICING_FILE", raising=False)
    example = runpy.run_path("examples/05_compare_runs.py")
    before, after = map(str, example["write_examples"](tmp_path))
    runner = CliRunner()
    result = runner.invoke(app, ["diff", before, after, "--lang", "zh-CN", "--changed-only"])
    assert result.exit_code == 0, result.output
    assert "1000.000 → 1800.000 (+800.000 ms)" in result.stdout
    assert "278 → 438 (+160)" in result.stdout
    assert "+0.000045600 USD" in result.stdout and "错误数" in result.stdout
    assert "提示词变化、工具调用变化、用量变化" in result.stdout
    assert result.stdout.count("+ Check museum hours") == 2
    assert "Museum guide" not in result.stdout
    assert "Call lookup_hours once" not in result.stdout
    result = runner.invoke(app, ["analyze", after, "--lang", "zh-CN"])
    assert result.exit_code == 0
    assert "连续 3 次使用相同参数" in result.stdout and "excessive_repeat" in result.stdout
    for args in (["analyze", before], ["diff", before, after]):
        assert runner.invoke(app, [*args, "--lang", "unknown"]).exit_code == 2


def test_diff_never_claims_savings_for_missing_usage_or_price(tmp_path: Path) -> None:
    import json

    runner = CliRunner()
    source = tmp_path / "partial.jsonl"
    fields = {"gen_ai.request.model": "unpriced-model", "gen_ai.usage.input_tokens": 12}
    step = {
        "name": "forecast", "operation": "chat", "run_id": "weather",
        "span_id": "ask", "start_time_ns": 0, "status": "error", "attributes": fields,
    }
    args = ["diff", "tests/fixtures/traces/simple_chat.jsonl", str(source)]
    source.write_text(json.dumps(step), encoding="utf-8")
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert result.stdout.count("incomplete data") == 2
    assert "0 → 1 (+1)" in result.stdout
    fields["gen_ai.usage.output_tokens"] = 0
    source.write_text(json.dumps(step), encoding="utf-8")
    result = runner.invoke(app, args)
    assert "→ 12 (" in result.stdout and result.stdout.count("incomplete data") == 1
    source.write_text("", encoding="utf-8")
    assert runner.invoke(app, args).exit_code == 2


def test_sanitize_cli_requires_a_new_path_and_warns_about_metadata(tmp_path: Path) -> None:
    runner = CliRunner()
    output = tmp_path / "new.jsonl"
    args = ["sanitize", "tests/fixtures/traces/agent_with_tools.jsonl"]
    assert default_open_transform(args) == args
    assert runner.invoke(app, args).exit_code == 2
    result = runner.invoke(app, [*args, "-o", str(output)])
    assert result.exit_code == 0, result.output
    assert "Review before sharing" in result.stdout
    assert runner.invoke(app, [*args, "-o", str(output)]).exit_code == 2
    assert runner.invoke(app, ["validate", str(output)]).exit_code == 0
    result = runner.invoke(app, ["analyze", str(output), "--lang", "zh-CN"])
    assert "未记录正文" in result.stdout


def test_online_viewer_requires_both_flag_and_environment(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import patch
    from uuid import uuid4

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    args = ["--allow-deepseek", str(tmp_path)]
    assert default_open_transform(args) == ["open", *args]
    with patch("agent_trace_viz.cli.launch") as launch:
        runner = CliRunner()
        assert runner.invoke(app, ["open", *args]).exit_code == 2
        launch.assert_not_called()
        marker = uuid4().hex
        monkeypatch.setenv("DEEPSEEK_API_KEY", marker)
        result = runner.invoke(app, ["open", *args])
        assert result.exit_code == 0 and marker not in result.output
        launch.assert_called_once_with(str(tmp_path), port=3737, open_browser=True, allow_deepseek=True)
