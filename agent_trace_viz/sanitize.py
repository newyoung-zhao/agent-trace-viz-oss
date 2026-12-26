"""Create an offline, content-free copy of a single trace."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

from agent_trace_viz.parser.cost import PricingTable
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.parser.models import Span


def _sanitized_spans(spans: list[Span]) -> Iterator[Span]:
    run_id = f"run_{uuid4().hex}"
    origin = min(span.start_time_ns for span in spans)
    ids: dict[str, str] = {}
    models: dict[str, str] = {}
    tools: dict[str, str] = {}

    def span_id(original: str) -> str:
        # Reserve aliases on first reference, including absent or late parents.
        if original not in ids:
            ids[original] = f"s_{uuid4().hex}"
        return ids[original]

    for span in spans:
        attributes: dict[str, str | int] = {}
        for field in ("gen_ai.request.model", "gen_ai.response.model"):
            model = span.attributes.get(field)
            if isinstance(model, str) and model:
                attributes[field] = models.setdefault(model, f"model_{len(models) + 1}")
        if span.operation == "execute_tool":
            tool = span.tool_name or span.name
            attributes["gen_ai.tool.name"] = tools.setdefault(tool, f"tool_{len(tools) + 1}")
        if span.input_tokens is not None:
            attributes["gen_ai.usage.input_tokens"] = span.input_tokens
        if span.output_tokens is not None:
            attributes["gen_ai.usage.output_tokens"] = span.output_tokens

        # Span accepts arbitrary extra keys. Never copy a source model or dict.
        yield Span(
            run_id=run_id,
            span_id=span_id(span.span_id),
            parent_span_id=span_id(span.parent_span_id)
            if span.parent_span_id is not None
            else None,
            name=span.operation,
            operation=span.operation,
            status=span.status,
            start_time_ns=span.start_time_ns - origin,
            end_time_ns=span.end_time_ns - origin if span.end_time_ns is not None else None,
            duration_ms=span.duration_ms if span.end_time_ns is None else None,
            attributes=attributes,
            atv={"content_capture": "disabled"},
        )


def sanitize_trace(source: Path, output: Path) -> Path:
    """Publish a fresh JSONL file. Topology, relative timing and counts remain visible."""
    target = output.expanduser().absolute()
    if target.is_symlink() or target.exists():
        raise FileExistsError("Output already exists. Choose a new file.")
    try:
        # Local price overrides are irrelevant and should never be opened here.
        trace = load_trace(source.expanduser(), pricing=PricingTable({}))
    except ValueError:
        # Loader diagnostics for mixed runs can contain original identifiers.
        raise ValueError("Expected one valid JSONL trace with a single run.") from None
    if not trace.spans:
        raise ValueError("Cannot sanitize an empty trace.")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".atv-") as folder:
        temporary = Path(folder) / "trace.jsonl"
        with temporary.open("x", encoding="utf-8") as handle:
            for span in _sanitized_spans(trace.spans):
                handle.write(span.model_dump_json(exclude_none=True, exclude={"events"}) + "\n")
        # Atomic create. A file or symlink appearing during the write wins.
        os.link(temporary, target)
    return target
