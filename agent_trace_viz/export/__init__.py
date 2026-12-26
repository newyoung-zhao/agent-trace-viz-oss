"""Export a trace to a portable file.

Four formats are supported: a self-contained interactive HTML report, canonical
JSON, a flat CSV table, and a Markdown summary suitable for pull requests.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from agent_trace_viz.export._source import TraceSource
from agent_trace_viz.export.formats import export_csv, export_json, export_markdown
from agent_trace_viz.export.html import ReportLanguage, export_html

FORMATS: dict[str, dict[str, object]] = {
    "html": {"extension": "html", "media_type": "text/html"},
    "json": {"extension": "json", "media_type": "application/json"},
    "csv": {"extension": "csv", "media_type": "text/csv"},
    "markdown": {"extension": "md", "media_type": "text/markdown"},
}

_EXPORTERS: dict[str, Callable[[TraceSource, str | Path], Path]] = {
    "json": export_json,
    "csv": export_csv,
    "markdown": export_markdown,
}

__all__ = [
    "FORMATS",
    "export_csv",
    "export_html",
    "export_json",
    "export_markdown",
    "export_trace",
]


def export_trace(
    path: TraceSource, output: str | Path, fmt: str = "html", *, lang: ReportLanguage = "en"
) -> Path:
    """Render a portable report. Language selection applies only to HTML."""
    if fmt == "html":
        return export_html(path, output, lang=lang)
    exporter = _EXPORTERS.get(fmt)
    if exporter is None:
        raise ValueError(f"unsupported export format: {fmt}")
    return exporter(path, output)
