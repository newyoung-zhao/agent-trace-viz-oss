"""Machine-readable and text exports: JSON, CSV and Markdown."""

from __future__ import annotations

import csv
import heapq
import html
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TextIO

from agent_trace_viz.analyzers import Issue
from agent_trace_viz.export._source import ExportSource, TraceSource, open_export
from agent_trace_viz.parser.models import Span, TraceRun

CSV_COLUMNS = [
    "span_id",
    "parent_span_id",
    "name",
    "operation",
    "status",
    "start_time_ns",
    "duration_ms",
    "model",
    "tool",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "error_type",
    "error_message",
]


def _model_of(span: Span) -> str:
    return str(
        span.attributes.get("gen_ai.response.model")
        or span.attributes.get("gen_ai.request.model")
        or ""
    )


def _tool_of(span: Span) -> str:
    return str(span.attributes.get("gen_ai.tool.name") or "")


def _csv_cell(value: str) -> str:
    """Keep untrusted text literal when a spreadsheet opens the CSV."""
    if value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _row(span: Span) -> dict[str, Any]:
    error = span.error or {}
    return {
        "span_id": _csv_cell(span.span_id),
        "parent_span_id": _csv_cell(span.parent_span_id or ""),
        "name": _csv_cell(span.name),
        "operation": span.operation,
        "status": span.status,
        "start_time_ns": span.start_time_ns,
        "duration_ms": span.duration_ms if span.duration_ms is not None else "",
        "model": _csv_cell(_model_of(span)),
        "tool": _csv_cell(_tool_of(span)),
        "input_tokens": span.input_tokens if span.input_tokens is not None else "",
        "output_tokens": span.output_tokens if span.output_tokens is not None else "",
        "cost_usd": "" if span.is_unpriced_model_call else f"{span.cost_usd:.9f}",
        "error_type": _csv_cell(str(error.get("type", ""))),
        "error_message": _csv_cell(str(error.get("message", ""))),
    }


def _write_json_array(handle: TextIO, items: Iterable[Issue | Span]) -> None:
    """Match indent=2 on the whole document, including empty arrays."""
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2)
    handle.write("[")
    empty = True
    for item in items:
        handle.write("\n    " if empty else ",\n    ")
        empty = False
        # Replace only actual JSON line breaks. Unicode line separators can
        # be part of a string and must not acquire extra whitespace.
        handle.write(encoder.encode(item.model_dump(mode="json")).replace("\n", "\n    "))
    handle.write("]" if empty else "\n  ]")


def export_json(path: TraceSource, output: str | Path) -> Path:
    """Write the canonical parsed trace as a single JSON document."""
    with open_export(path, output) as (source, handle):
        trace = source.trace
        header = {
            "schema_version": "0.1",
            "run_id": trace.run_id,
            "totals": {
                "spans": trace.n_spans,
                "duration_ms": trace.total_duration_ms,
                "cost_usd": trace.total_cost_usd,
                "token_coverage": trace.token_coverage,
                "cost_coverage": trace.cost_coverage,
                "input_tokens": sum(s.input_tokens or 0 for s in trace.spans),
                "output_tokens": sum(s.output_tokens or 0 for s in trace.spans),
                "errors": sum(1 for s in trace.spans if s.status == "error"),
            },
        }
        handle.write(json.dumps(header, ensure_ascii=False, indent=2).removesuffix("\n}"))
        handle.write(',\n  "findings": ')
        _write_json_array(handle, source.issues)
        handle.write(',\n  "spans": ')
        _write_json_array(handle, source.records())
        handle.write("\n}")
    return Path(output)


def export_csv(path: TraceSource, output: str | Path) -> Path:
    """Write a flat spreadsheet-friendly table of every span."""
    with open_export(path, output, table_only=True) as (source, handle):
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(_row(span) for span in source.table_rows())
    return Path(output)


def _markdown_text(value: object) -> str:
    """Render trace data as one line of text, including inside table cells."""
    text = html.escape(" ".join(str(value).splitlines()), quote=False)
    for char in "\\`[]|*":
        text = text.replace(char, f"&#{ord(char)};")
    return text


def _markdown_code(value: object) -> str:
    text = " ".join(str(value).splitlines())
    if "`" in text or "|" in text or not text:
        return _markdown_text(text)
    return f"`{text}`"


def _markdown_table(rows: Iterable[dict[str, Any]], columns: list[str]) -> Iterator[str]:
    empty = True
    for row in rows:
        if empty:
            yield "| " + " | ".join(columns) + " |\n"
            yield "| " + " | ".join("---" for _ in columns) + " |\n"
            empty = False
        cells = []
        for column in columns:
            value = str(row.get(column, ""))[:120]
            if column == "parent" and not value:
                cells.append("root")
            elif column in {"span", "parent"}:
                cells.append(_markdown_code(value))
            else:
                cells.append(_markdown_text(value))
        yield "| " + " | ".join(cells) + " |\n"
    if empty:
        yield "_No rows._\n"


def _markdown_chunks(source: ExportSource) -> Iterator[str]:
    trace = source.trace
    spans = source.ordered()
    total_in = total_out = errors = 0
    models: set[str] = set()
    by_operation: dict[str, int] = {}
    for span in spans:
        total_in += span.input_tokens or 0
        total_out += span.output_tokens or 0
        if span.status == "error":
            errors += 1
        if model := _model_of(span):
            models.add(model)
        by_operation[span.operation] = by_operation.get(span.operation, 0) + 1

    usage = f"{total_in:,} in / {total_out:,} out"
    coverage = trace.token_coverage
    if coverage == "missing":
        usage = "unavailable"
    elif coverage == "partial":
        usage = f"{total_in + total_out:,} recorded (partial)"
    cost = f"${trace.total_cost_usd:.9f}"
    cost_coverage = trace.cost_coverage
    if cost_coverage == "missing":
        cost = "unavailable"
    elif cost_coverage == "partial":
        cost += " (partial)"
    yield (
        f"# Trace {_markdown_code(trace.run_id)}\n\n"
        f"- Spans: **{trace.n_spans}**\n"
        f"- Duration: **{trace.total_duration_ms:.1f} ms**\n"
        f"- Tokens: **{usage}**\n"
        f"- Estimated cost: **{cost}**\n"
        f"- Errors: **{errors}**\n"
        "- Models: "
    )
    if models:
        for i, model in enumerate(sorted(models)):
            yield (", " if i else "") + _markdown_code(model)
    else:
        yield "_none recorded_"
    yield "\n\n## Findings\n\n"
    issues = source.issues
    if issues:
        for issue in issues:
            target = _markdown_code(issue.span_id) if issue.span_id else "run"
            message = _markdown_text(issue.message)
            yield f"- [{issue.severity}] **{issue.type}** ({target}): {message}\n"
    else:
        yield "- No structural issues detected.\n"

    yield "\n## Span breakdown\n\n"
    yield from _markdown_table(
        ({"operation": key, "count": value} for key, value in sorted(by_operation.items())),
        ["operation", "count"],
    )
    yield "\n## Slowest spans\n\n"
    yield from _markdown_table(
        (
            {
                "span": s.span_id,
                "name": s.name,
                "duration_ms": f"{s.duration_ms or 0:.1f}",
                "tokens": (
                    s.input_tokens + s.output_tokens
                    if s.input_tokens is not None and s.output_tokens is not None
                    else "—"
                ),
                "cost_usd": "—" if s.is_unpriced_model_call else f"{s.cost_usd:.9f}",
            }
            for s in heapq.nlargest(10, spans, key=lambda s: s.duration_ms or 0)
        ),
        ["span", "name", "duration_ms", "tokens", "cost_usd"],
    )
    if errors:
        yield "\n## Errors\n\n"
        failed = (s for s in spans if s.status == "error")
        yield from _markdown_table(
            (
                {
                    "span": s.span_id,
                    "name": s.name,
                    "type": str((s.error or {}).get("type", "Error")),
                    "message": str((s.error or {}).get("message", ""))[:160],
                }
                for s in source.hydrate(failed)
            ),
            ["span", "name", "type", "message"],
        )

    yield "\n## All spans\n\n"
    yield from _markdown_table(
        (
            {
                "span": s.span_id,
                "parent": s.parent_span_id or "",
                "operation": s.operation,
                "name": s.name,
                "status": s.status,
                "duration_ms": f"{s.duration_ms or 0:.1f}",
            }
            for s in spans
        ),
        ["span", "parent", "operation", "name", "status", "duration_ms"],
    )
    yield "\n---\n\nGenerated locally by agent-trace-viz · no remote assets\n"


def render_markdown(trace: TraceRun) -> str:
    """Render a run as a GitHub-flavoured Markdown report."""
    return "".join(_markdown_chunks(ExportSource(trace)))


def export_markdown(path: TraceSource, output: str | Path) -> Path:
    """Stream a Markdown report, reading full records only for the error table."""
    with open_export(path, output) as (source, handle):
        handle.writelines(_markdown_chunks(source))
    return Path(output)
