"""Self-contained large reports. Each page and long text part inflates independently."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from agent_trace_viz.export._source import ExportSource
from agent_trace_viz.parser.models import Span

PAGE_SIZE = 50
PART_SIZE = 4096
INLINE_LIMIT = 2 * PART_SIZE
MAX_STATIC_STEPS = 1000


def needs_pages(source: ExportSource) -> bool:
    """Also cover in-memory reports and a single long reply in a small file."""
    if len(source.trace.spans) >= MAX_STATIC_STEPS:
        return True
    if source.path and source.path.stat().st_size >= 2 * 1024 * 1024:
        return True
    budget = 2 * 1024 * 1024
    for span in source.trace.spans:
        for event in span.events:
            content = event.body.get("content")
            if isinstance(content, str):
                if len(content) > PART_SIZE:
                    return True
                budget -= len(content)
            elif isinstance(content, (dict, list)):
                for piece in json.JSONEncoder(ensure_ascii=False).iterencode(content):
                    budget -= len(piece)
                    if len(piece) > PART_SIZE or budget <= 0:
                        return True
            if budget <= 0:
                return True
    return False


def viewer() -> tuple[str, str]:
    script = Path(__file__).with_name("report.js").read_text(encoding="utf-8")
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode("ascii")
    return script, f"script-src 'sha256-{digest}'; "


def _block(handle: TextIO, key: str, text: str) -> None:
    # The identifier is generated from integer counters. The payload alphabet
    # cannot terminate the element, even if a recorded reply contains HTML.
    data = gzip.compress(text.encode("utf-8"), compresslevel=3, mtime=0)
    encoded = base64.b64encode(data).decode("ascii")
    handle.write(f'<script type="application/octet-stream" id="{key}">{encoded}</script>\n')


@dataclass
class _Message:
    index: int
    value: str


def _pieces(value: Any, level: int = 0) -> Iterator[str | _Message]:
    """Pretty-print JSON around long content slots, preserving integer timestamps."""
    if isinstance(value, _Message):
        yield '"'
        yield value
        yield '"'
    elif isinstance(value, (dict, list)) and value:
        mapping = isinstance(value, dict)
        yield "{" if mapping else "["
        indent = "\n" + "  " * (level + 1)
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for i, (key, item) in enumerate(items):
            yield ("," if i else "") + indent
            if mapping:
                yield json.dumps(key, ensure_ascii=False) + ": "
            yield from _pieces(item, level + 1)
        yield "\n" + "  " * level + ("}" if mapping else "]")
    else:
        yield json.dumps(value, ensure_ascii=False)


def _record(handle: TextIO, number: int, span: Span) -> str | dict[str, Any]:
    """Store short JSON in the page. A long message is stored only once.

    Text ranges are also part of the raw JSON view. The reader escapes those
    ranges as JSON string interiors only when the user requests that view.
    """
    messages = {
        i: text
        for i, event in enumerate(span.events)
        if isinstance(text := event.body.get("content"), str) and len(text) > PART_SIZE
    }
    if messages:
        record = span.model_dump(mode="json")
        for index, content in messages.items():
            record["events"][index]["body"]["content"] = _Message(index, content)
        pieces = _pieces(record)
    else:
        raw = span.model_dump_json(indent=2)
        if len(raw) <= INLINE_LIMIT:
            return raw
        pieces = iter((raw,))

    count = 0
    ranges = []

    def emit(part: str) -> None:
        nonlocal count
        _block(handle, f"part-{number}-{count}", part)
        count += 1

    pending = ""
    for piece in pieces:
        if isinstance(piece, _Message):
            if pending:
                emit(pending)
                pending = ""
            start = count
            for offset in range(0, len(piece.value), PART_SIZE):
                emit(piece.value[offset : offset + PART_SIZE])
            ranges.append([piece.index, start, count, len(piece.value)])
        else:
            for offset in range(0, len(piece), PART_SIZE):
                pending += piece[offset : offset + PART_SIZE]
                if len(pending) >= PART_SIZE:
                    emit(pending[:PART_SIZE])
                    pending = pending[PART_SIZE:]
    if pending:
        emit(pending)
    return {"parts": count, "messages": ranges}


def _pages(handle: TextIO, prefix: str, rows: Iterator[object]) -> None:
    batch: list[object] = []
    page = 0
    for row in rows:
        batch.append(row)
        if len(batch) == PAGE_SIZE:
            _block(handle, f"{prefix}-{page}", json.dumps(batch, ensure_ascii=False))
            page += 1
            batch.clear()
    if batch:
        _block(handle, f"{prefix}-{page}", json.dumps(batch, ensure_ascii=False))


def write_pages(
    source: ExportSource,
    handle: TextIO,
    spans: list[Span],
    summary: Callable[[Span], dict[str, Any]],
    finding: Callable[[str], str],
    chinese: bool,
    script: str,
) -> None:
    """Write independent compressed pages without retaining prior full records."""

    def rows() -> Iterator[object]:
        for i, span in enumerate(source.hydrate(spans)):
            yield {**summary(span), "raw": _record(handle, i, span)}

    def issues() -> Iterator[object]:
        for issue in source.issues:
            message = (issue.message_zh or issue.message) if chinese else issue.message
            yield [finding(issue.type), message, issue.severity]

    warning = (
        "请启用 JavaScript，并使用支持解压缩流的浏览器查看离线报告。"
        if chinese
        else "Enable JavaScript in a browser with DecompressionStream to read this offline report."
    )
    handle.write(
        f'<main id="report" data-size="{PAGE_SIZE}" data-total="{len(spans)}" '
        f'data-issues="{len(source.issues)}"><p class="notice">{warning}</p></main>\n'
    )
    _pages(handle, "issues", issues())
    _pages(handle, "steps", rows())
    handle.write(f"<script>{script}</script>")
