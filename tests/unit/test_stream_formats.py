"""Small synthetic fixtures exercising compact and direct report exports."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

import pytest

from agent_trace_viz.analyzers import run_analyzers
from agent_trace_viz.export import export_trace, formats
from agent_trace_viz.export._source import ExportSource, TraceSource
from agent_trace_viz.parser import compact
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.parser.models import Span, TraceRun


@pytest.fixture
def recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(compact, "COMPACT_SPANS", 2)
    monkeypatch.delenv("ATV_PRICING_FILE", raising=False)
    records: list[dict[str, object]] = [
        {
            "span_id": "+chat",
            "name": "  =forecast",
            "operation": "chat",
            "start_time_ns": 30_000_000,
            "end_time_ns": 35_000_000,
            "attributes": {
                "gen_ai.request.model": "gpt-4o-mini",
                "gen_ai.usage.input_tokens": 100,
                "gen_ai.usage.output_tokens": 20,
                "custom": {"nested": [0.0000003, True, None]},
            },
            "events": [
                {
                    "name": "gen_ai.user.message",
                    "timestamp_ns": 30_000_000,
                    "body": {"content": "天气\u2028如何？\nRain or snow?"},
                }
            ],
            "atv": {"notes": [{"text": "Remember the raincoat."}]},
            "extension": {"items": ["a", "b"]},
        },
        {
            "span_id": "z",
            "name": "<rain> | [Oslo]",
            "operation": "execute_tool",
            "start_time_ns": 1_000_000,
            "end_time_ns": 3_000_000,
            "attributes": {"gen_ai.tool.name": "@forecast"},
            "status": "error",
            "error": {"type": "+Timeout", "message": "\n=late, <storm>|雪"},
        },
        {
            "span_id": "a",
            "name": "fallback",
            "operation": "execute_tool",
            "start_time_ns": 1_000_000,
            "end_time_ns": 3_000_000,
            "atv": {"cost_source": "reported", "cost_usd": 0.000000003},
        },
        {
            "span_id": "other",
            "name": "unknown model",
            "operation": "chat",
            "start_time_ns": 15_000_000,
            "attributes": {"gen_ai.request.model": "other"},
        },
        {
            "span_id": "root",
            "parent_span_id": None,
            "name": "weather",
            "operation": "chain",
            "start_time_ns": 0,
            "end_time_ns": 40_000_000,
        },
    ]
    source = tmp_path / "weather.jsonl"
    with source.open("w", encoding="utf-8") as handle:
        for item in records:
            record = {"run_id": "trip", "status": "ok", "parent_span_id": "root", **item}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return source


def test_json_matches_original_document_bytes(recording: Path, tmp_path: Path) -> None:
    trace = load_trace(recording)
    expected = {
        "schema_version": "0.1",
        "run_id": "trip",
        "totals": {
            "spans": 5,
            "duration_ms": 40.0,
            "cost_usd": 0.000027003,
            "token_coverage": "partial",
            "cost_coverage": "partial",
            "input_tokens": 100,
            "output_tokens": 20,
            "errors": 1,
        },
        "findings": [issue.model_dump(mode="json") for issue in run_analyzers(trace)],
        "spans": [span.model_dump(mode="json") for span in trace.spans],
    }
    canonical = json.dumps(expected, ensure_ascii=False, indent=2).encode()
    assert b"silent_tool_failure" in canonical
    assert formats.export_json(recording, tmp_path / "file.json").read_bytes() == canonical
    assert formats.export_json(trace, tmp_path / "memory.json").read_bytes() == canonical


def test_csv_keeps_stable_ties_escaping_and_pricing(recording: Path, tmp_path: Path) -> None:
    raw = formats.export_csv(recording, tmp_path / "file.csv").read_bytes()
    assert raw == formats.export_csv(load_trace(recording), tmp_path / "memory.csv").read_bytes()
    assert raw.startswith((",".join(formats.CSV_COLUMNS) + "\r\n").encode())
    rows = list(csv.DictReader(io.StringIO(raw.decode(), newline="")))
    assert [row["span_id"] for row in rows] == ["root", "z", "a", "other", "'+chat"]
    assert rows[1]["tool"] == "'@forecast"
    assert rows[1]["error_type"] == "'+Timeout"
    assert rows[1]["error_message"] == "'\n=late, <storm>|雪"
    assert rows[2]["cost_usd"] == "0.000000003"
    assert rows[3]["cost_usd"] == rows[3]["input_tokens"] == ""
    assert rows[4]["cost_usd"] == "0.000027000" and rows[4]["name"] == "'  =forecast"


def test_markdown_only_reads_full_errors(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = ExportSource.from_file(recording)
    assert all(s.error is None and not s.events for s in source.trace.spans)
    hydrate = source.hydrate
    read_ids = []

    def observe(headers: Iterable[Span]) -> Iterator[Span]:
        for record in hydrate(headers):
            read_ids.append(record.span_id)
            yield record

    monkeypatch.setattr(source, "hydrate", observe)
    raw = formats.export_markdown(source, tmp_path / "file.md").read_bytes()
    assert read_ids == ["z"]
    assert raw == formats.render_markdown(load_trace(recording)).encode()
    text = raw.decode()
    assert "120 recorded (partial)" in text and "$0.000027003 (partial)" in text
    assert "silent_tool_failure" in text and "## Errors" in text
    assert "&lt;storm&gt;&#124;雪" in text and "<rain>" not in text
    assert text.index("| `z`") < text.index("| `a`")
    assert text.endswith("no remote assets\n")


def test_empty_arrays_and_tables(tmp_path: Path) -> None:
    empty = TraceRun(run_id="empty")
    raw = formats.export_json(empty, tmp_path / "empty.json").read_bytes()
    assert raw.endswith(b'  "findings": [],\n  "spans": []\n}')
    assert (
        formats.export_csv(empty, tmp_path / "empty.csv").read_bytes()
        == (",".join(formats.CSV_COLUMNS) + "\r\n").encode()
    )
    markdown = formats.render_markdown(empty)
    assert markdown.count("_No rows._") == 3 and "## Errors" not in markdown
    assert "- No structural issues detected." in markdown


@pytest.mark.parametrize("fmt", ["json", "csv", "markdown"])
def test_records_reach_the_writer_before_the_next_is_requested(
    fmt: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = io.StringIO(newline="")

    class Probe(ExportSource):
        def records(self) -> Iterator[Span]:
            return self.hydrate(self.trace.spans)

        def hydrate(self, spans: Iterable[Span]) -> Iterator[Span]:
            for header in spans:
                message = f"sentinel-{header.span_id}"
                yield header.model_copy(update={"error": {"message": message}})
                assert message in output.getvalue()

    headers = [
        Span(
            run_id="r",
            span_id=str(i),
            name="step",
            operation="chain",
            start_time_ns=i,
            status="error",
        )
        for i in range(3)
    ]
    source = Probe(TraceRun(run_id="r", spans=headers))

    @contextmanager
    def capture(
        path: TraceSource, target: str | Path, *, table_only: bool = False
    ) -> Iterator[tuple[ExportSource, TextIO]]:
        yield source, output

    monkeypatch.setattr(formats, "open_export", capture)
    export_trace(source, tmp_path / "report", fmt)
    assert output.getvalue().count("sentinel-") == 3


def test_new_parent_must_not_turn_export_into_an_overwrite(recording: Path) -> None:
    original = recording.read_bytes()
    target = recording.parent / "new" / ".." / recording.name
    with pytest.raises(ValueError, match="different"):
        formats.export_csv(recording, target)
    assert recording.read_bytes() == original


def test_csv_reads_only_missing_columns_and_keeps_them_after_append(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = compact.load_index(recording)
    extra = {
        "span_id": "extra",
        "run_id": "trip",
        "name": "weather",
        "start_time_ns": 2,
        "attributes": {"gen_ai.tool.name": 42},
        "error": {"message": "partial data"},
    }
    with recording.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(extra) + "\n")
    updated = compact.extend_index(recording, original)
    assert updated is not None
    assert original.incomplete_rows == {"z"}
    assert updated.incomplete_rows == {"z", "extra"}
    report = ExportSource(updated.file_order(), index=updated, path=recording)
    expected = formats.export_csv(load_trace(recording), tmp_path / "full.csv").read_bytes()
    parsed = []
    parse = compact._parse_span

    def watch(line: str, path: Path, location: int | str) -> Span:
        span = parse(line, path, location)
        parsed.append(span.span_id)
        return span

    monkeypatch.setattr(compact, "_parse_span", watch)
    assert formats.export_csv(report, tmp_path / "summary.csv").read_bytes() == expected
    assert parsed == ["extra", "z"]
