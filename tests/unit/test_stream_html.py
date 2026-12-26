"""Portable HTML keeps its parsed content and stable order when reading from an index."""

from __future__ import annotations

import html
import json
from collections.abc import Iterable, Iterator
from io import StringIO
from pathlib import Path

import pytest

from agent_trace_viz.export._source import ExportSource
from agent_trace_viz.export.html import ReportLanguage, _write_report, export_html
from agent_trace_viz.parser import compact
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.parser.models import Span, TraceRun


def _forecast(path: Path) -> Path:
    # Two equal starts in reverse ID order, followed by their parent.
    records = [
        {
            "run_id": "forecast & rain",
            "span_id": key,
            "parent_span_id": "weather",
            "name": f"Read <{key}>",
            "start_time_ns": 10,
            "duration_ms": 1.5,
            "operation": "chat",
            "status": "error",
            "error": {"type": "Timeout <&>", "message": "重试\n'quoted'"},
            "attributes": {"gen_ai.request.model": "mock<weather>", "gen_ai.usage.input_tokens": 7},
            "events": [
                {
                    "name": "gen_ai.user.message",
                    "timestamp_ns": 10,
                    "body": {"content": "雨\u2028雪\u2029风\n</pre><script>text</script>"},
                }
            ],
            "atv": {
                "replay_mode": "executed" if key == "z" else "copied",
                "replay_provider": "demo",
                "museum_demo": "zh-CN",
                "notes": [{"text": "Keep & display"}],
            },
            "custom_field": {"reading": [1, None, True]},
        }
        for key in ("z", "a")
    ]
    records.append(
        {
            "run_id": "forecast & rain",
            "span_id": "weather",
            "name": 'Weather "today" <&>',
            "operation": "chain",
            "start_time_ns": 0,
            "duration_ms": 2,
        }
    )
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    return path


@pytest.mark.parametrize("lang", ["en", "zh-CN"])
def test_indexed_html_keeps_complete_ordered_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lang: ReportLanguage
) -> None:
    path = _forecast(tmp_path / "weather.jsonl")
    trace = load_trace(path)
    monkeypatch.setattr(compact, "COMPACT_SPANS", 1)
    # Exercise chunk boundaries inside JSON strings without a large fixture.
    monkeypatch.setattr("agent_trace_viz.export.html._BLOCK", 19)
    source = ExportSource.from_file(path)
    assert all(not s.events and not s.error for s in source.trace.spans)
    target = export_html(source, tmp_path / "indexed.html", lang=lang)
    assert target.read_bytes() == export_html(trace, tmp_path / "full.html", lang=lang).read_bytes()
    report = target.read_text(encoding="utf-8")
    assert "<script>" not in report and "&lt;/pre&gt;&lt;script&gt;" in report
    assert report.count('class="notice"') == 3
    assert ("多个子步骤失败" if lang == "zh-CN" else "error_cascade") in report
    assert report.count('class="span error" style="--depth:1"') == 2
    records = [trace.spans[i].model_dump(mode="json") for i in (2, 0, 1)]
    expected = [{k: row[k] for k in ("attributes", "events", "error", "atv")} for row in records]
    blocks = [part.split("</pre>", 1)[0] for part in report.split("<pre>")[1:]]
    assert blocks == [
        html.escape(json.dumps(value, ensure_ascii=False, indent=2))
        for value in [*expected, records]
    ]


def test_each_record_is_written_before_reading_the_next(tmp_path: Path) -> None:
    handle = StringIO()

    class WatchingSource(ExportSource):
        passes = 0

        def hydrate(self, spans: Iterable[Span]) -> Iterator[Span]:
            self.passes += 1
            for span in spans:
                position = handle.tell()
                yield span
                fragment = handle.getvalue()[position:]
                if self.passes == 1:
                    assert "</details>" in fragment
                else:
                    assert f"&quot;span_id&quot;: &quot;{span.span_id}&quot;" in fragment

    source = WatchingSource(load_trace(_forecast(tmp_path / "weather.jsonl")))
    _write_report(source, handle, "en")
    assert source.passes == 2


def test_empty_report_keeps_an_empty_json_array(tmp_path: Path) -> None:
    target = export_html(TraceRun(run_id="weather"), tmp_path / "view.html")
    report = target.read_text(encoding="utf-8")
    assert "No spans recorded." in report and "<pre>[]</pre>" in report
