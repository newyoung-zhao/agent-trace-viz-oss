"""Multi-format export unit tests."""

from __future__ import annotations

import csv
import io
import json
from html import unescape
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_trace_viz.export import export_trace
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.server.app import create_app

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "traces" / "agent_with_tools.jsonl"


def test_json_export_is_canonical(tmp_path: Path) -> None:
    target = tmp_path / "run.json"
    export_trace(FIXTURE, target, "json")
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["schema_version"] == "0.1"
    assert document["run_id"] == "agent_with_tools"
    assert document["totals"]["spans"] == len(document["spans"])
    assert isinstance(document["findings"], list)


def test_csv_export_has_one_row_per_span(tmp_path: Path) -> None:
    target = tmp_path / "run.csv"
    export_trace(FIXTURE, target, "csv")
    rows = list(csv.DictReader(io.StringIO(target.read_text(encoding="utf-8"))))
    assert len(rows) == len(load_trace(FIXTURE).spans)
    assert rows[0]["span_id"]
    assert "duration_ms" in rows[0]


def test_markdown_export_summarises_the_run(tmp_path: Path) -> None:
    target = tmp_path / "run.md"
    export_trace(FIXTURE, target, "markdown")
    text = target.read_text(encoding="utf-8")
    assert text.startswith("# Trace `agent_with_tools`")
    assert "## Findings" in text
    assert "## All spans" in text


def test_html_export_is_offline_and_self_contained(tmp_path: Path) -> None:
    target = tmp_path / "run.html"
    export_trace(FIXTURE, target, "html")
    html = target.read_text(encoding="utf-8")
    assert html.lower().lstrip().startswith("<!doctype html>")
    assert "http://" not in html and "https://" not in html


def test_unknown_format_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported export format"):
        export_trace(FIXTURE, tmp_path / "x.pdf", "pdf")


@pytest.mark.parametrize("fmt", ["html", "csv", "json", "markdown"])
def test_export_preserves_input_trace(tmp_path: Path, fmt: str) -> None:
    source = tmp_path / "input.jsonl"
    source.write_bytes(FIXTURE.read_bytes())
    alias = tmp_path / "alias"
    alias.symlink_to(source)
    for target in (source, alias):
        with pytest.raises(ValueError, match="different from the input"):
            export_trace(source, target, fmt)
        assert source.read_bytes() == FIXTURE.read_bytes()


def test_csv_keeps_spreadsheet_text_literal(tmp_path: Path) -> None:
    trace = load_trace(FIXTURE)
    span = min(trace.spans, key=lambda s: s.start_time_ns)
    span.name = "  =1+1"
    span.span_id = "+123"
    span.parent_span_id = "-123"
    span.attributes["gen_ai.response.model"] = "@model"
    span.attributes["gen_ai.tool.name"] = "\tweather"
    span.error = {"type": "Timeout", "message": "\n=1"}
    target = export_trace(trace, tmp_path / "run.csv", "csv")
    with target.open(encoding="utf-8", newline="") as handle:
        first = next(csv.DictReader(handle))
    assert first["name"] == "'  =1+1"
    assert first["span_id"] == "'+123"
    assert first["parent_span_id"] == "'-123"
    assert first["model"] == "'@model"
    assert first["tool"] == "'\tweather"
    assert first["error_message"] == "'\n=1"
    assert first["error_type"] == "Timeout"
    assert float(first["duration_ms"]) == span.duration_ms
    assert span.name == "  =1+1"


def test_reports_treat_trace_content_as_text(tmp_path: Path) -> None:
    trace = load_trace(FIXTURE)
    trace.run_id = "weather`\n## notes"
    trace.spans[0].name = "<b>clouds</b> | [weather](forecast)\r\n## second"
    html = export_trace(trace, tmp_path / "run.html", "html").read_text(encoding="utf-8")
    assert "&lt;b&gt;clouds&lt;/b&gt;" in html
    assert "<b>clouds</b>" not in html
    assert "default-src 'none'" in html
    markdown = export_trace(trace, tmp_path / "run.md", "markdown").read_text(encoding="utf-8")
    assert "&lt;b&gt;clouds&lt;/b&gt;" in markdown
    assert "[weather](forecast)" not in markdown
    assert "\n## notes" not in markdown and "\n## second" not in markdown
    assert "&#124;" in markdown


def test_export_api_keeps_chinese_and_english_reports_separate(tmp_path: Path) -> None:
    source = tmp_path / "weather.jsonl"
    source.write_bytes(FIXTURE.read_bytes())
    client = TestClient(create_app(source))
    payload = {"run_id": "agent_with_tools", "format": "html"}
    english = client.post("/api/export", json=payload).json()["url"]
    chinese = client.post("/api/export", json={**payload, "lang": "zh-CN"}).json()["url"]
    assert english != chinese
    en = client.get(english).text
    zh = client.get(chinese).text
    assert '<html lang="en">' in en and "Execution timeline" in en
    assert '<html lang="zh-CN">' in zh and "执行时间线" in zh
    assert "步骤 ID" in zh and "执行时间线" not in en and "Execution timeline" not in zh
    assert "http://" not in zh and "https://" not in zh and "<script" not in zh
    records = [span.model_dump(mode="json") for span in load_trace(source).spans]
    for report in (en, zh):
        raw_json = report.rsplit("<pre>", 1)[1].split("</pre>", 1)[0]
        assert json.loads(unescape(raw_json)) == records
    assert client.post("/api/export", json={**payload, "lang": "en"}).status_code == 200
    assert client.post("/api/export", json={**payload, "lang": "other"}).status_code == 422


def test_chinese_html_localizes_findings_and_escapes_data(tmp_path: Path) -> None:
    records = [
        {
            "run_id": "trip",
            "span_id": f"s{index}",
            "name": "Weather <test>",
            "operation": "execute_tool",
            "start_time_ns": index * 10,
            "end_time_ns": index * 10 + 5,
            "attributes": {"gen_ai.tool.name": "weather <test>"},
            "events": [{"name": "gen_ai.tool.input", "timestamp_ns": 0, "body": {"city": "南京"}}],
        }
        for index in range(3)
    ]
    source = tmp_path / "trip.jsonl"
    source.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    zh = export_trace(source, tmp_path / "trip.html", lang="zh-CN").read_text(encoding="utf-8")
    assert "重复调用工具" in zh and "连续 3 次" in zh
    assert "weather &lt;test&gt;" in zh and "<test>" not in zh
    assert "5ns" in zh


def test_html_distinguishes_unavailable_partial_and_tiny_costs(tmp_path: Path) -> None:
    record = {
        "run_id": "forecast",
        "span_id": "unknown",
        "name": "Forecast",
        "operation": "chat",
        "start_time_ns": 10,
        "end_time_ns": 2010,
        "attributes": {
            "gen_ai.request.model": "weather-demo-unpriced",
            "gen_ai.usage.input_tokens": 1,
            "gen_ai.usage.output_tokens": 0,
        },
    }
    source = tmp_path / "weather.jsonl"
    source.write_text(json.dumps(record), encoding="utf-8")
    unknown = export_trace(source, tmp_path / "unknown.html").read_text(encoding="utf-8")
    assert "Unavailable" in unknown and "1 unpriced" in unknown and "$0" not in unknown
    assert "2.0µs" in unknown
    priced = {**record, "span_id": "priced", "atv": {"cost_source": "reported", "cost_usd": 3e-9}}
    source.write_text(json.dumps(record) + "\n" + json.dumps(priced), encoding="utf-8")
    mixed = export_trace(source, tmp_path / "mixed.html", lang="zh-CN").read_text(encoding="utf-8")
    assert "$0.000000003*" in mixed and "$0.000000003</span>" in mixed
    assert "1 次未计价" in mixed and "仅含已计价调用" in mixed


@pytest.mark.parametrize("fmt", ["json", "csv", "markdown"])
def test_html_language_does_not_change_other_exports(tmp_path: Path, fmt: str) -> None:
    en = export_trace(FIXTURE, tmp_path / "en", fmt, lang="en")
    zh = export_trace(FIXTURE, tmp_path / "zh", fmt, lang="zh-CN")
    assert en.read_bytes() == zh.read_bytes()


@pytest.mark.parametrize(
    ("counts", "coverage", "label", "hint"),
    [
        ({}, "missing", "—", "未记录用量"),
        ({"input_tokens": 6}, "partial", "6*", "仅含已记录用量"),
        ({"input_tokens": 0, "output_tokens": 0}, "complete", "0", "输入 0 · 输出 0"),
    ],
)
def test_usage_coverage_in_run_list_and_portable_reports(
    tmp_path: Path, counts: dict[str, int], coverage: str, label: str, hint: str
) -> None:
    source = tmp_path / "forecast.jsonl"
    record = {
        "run_id": "forecast",
        "span_id": "plan",
        "operation": "chat",
        "name": "plan",
        "start_time_ns": 0,
        "attributes": {f"gen_ai.usage.{k}": v for k, v in counts.items()},
    }
    source.write_text(json.dumps(record), encoding="utf-8")
    client = TestClient(create_app(tmp_path))
    run = client.get("/api/runs").json()["runs"][0]
    assert run["token_coverage"] == coverage
    assert run["cost_coverage"] == "missing"
    report = export_trace(source, tmp_path / "view.html", lang="zh-CN").read_text("utf-8")
    assert f"Token 用量</span><strong>{label}</strong>" in report and hint in report
    data = export_trace(source, tmp_path / "view.json", "json").read_text("utf-8")
    assert json.loads(data)["totals"]["token_coverage"] == coverage
    markdown = export_trace(source, tmp_path / "view.md", "markdown").read_text("utf-8")
    assert "Estimated cost: **unavailable**" in markdown
    csv_text = export_trace(source, tmp_path / "view.csv", "csv").read_text("utf-8")
    assert next(csv.DictReader(io.StringIO(csv_text)))["cost_usd"] == ""
