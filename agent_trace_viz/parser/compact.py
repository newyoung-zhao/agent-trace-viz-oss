"""Index large local traces in one pass and load full records on demand."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path
from typing import Any, BinaryIO

from pydantic import ConfigDict

from agent_trace_viz.parser.cost import PricingTable
from agent_trace_viz.parser.loader import _assemble_trace, _parse_span, _price_span, _validate_tree
from agent_trace_viz.parser.models import Span, TraceRun

COMPACT_SPANS = 1_000
COMPACT_BYTES = 2 * 1024 * 1024
_NAMES = ("gen_ai.request.model", "gen_ai.response.model", "gen_ai.tool.name")
_COUNTS = ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens")
_MARKERS = {
    "replay_mode": ("copied", "executed"),
    "replay_provider": ("demo", "deepseek"),
    "museum_demo": ("en", "zh-CN"),
    "content_capture": ("full", "disabled"),
}


def _open_regular(name: str, flags: int) -> int:
    return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))


@contextmanager
def _source(path: Path) -> Iterator[BinaryIO]:
    # Keep offsets in bytes and check the actual opened file as well as its path.
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise FileNotFoundError("Expected a regular trace file")
    with open(path, "rb", opener=_open_regular) as stream:
        if not os.path.samestat(before, os.fstat(stream.fileno())):
            raise FileNotFoundError("Trace changed while opening")
        yield stream


class _Header(Span):
    """Read-only Span with a fixed projection and no per-record extension keys."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    @property
    def model_fields_set(self) -> set[str]:
        # The serializer can share the fixed field set. Give callers their own set.
        return self.__pydantic_fields_set__.copy()


_HEADER_FIELDS = set(Span.model_fields)
_TEMPLATE = _Header(run_id="index", span_id="header", start_time_ns=0, name="")


def _compact(span: Span, names: dict[str, str], incomplete: set[str]) -> Span:
    """Project a validated record without changing it or retaining its content."""
    parent = span.parent_span_id
    original = span.attributes
    attrs: dict[str, Any] = {}
    # The table view can use headers directly except where an error or a
    # nonstandard field would lose information. Keep only the exception IDs.
    if span.error:
        incomplete.add(span.span_id)
    for key in _NAMES:
        value = original.get(key)
        if isinstance(value, str):
            attrs[key] = names.setdefault(value, value)
        elif value is not None:
            incomplete.add(span.span_id)
    for key in _COUNTS:
        if original.get(key) is not None:
            attrs[key] = original[key]  # Already validated by Span.
    atv = span.atv
    metadata = {"cost_source": atv["cost_source"], "cost_usd": atv["cost_usd"]}
    if "replay_of" in atv:
        # Older replay files only carry this marker. Trends need its presence.
        metadata["replay_of"] = True
    for key, options in _MARKERS.items():
        value = atv.get(key)
        if value in options:
            metadata[key] = value
    # The values have already passed validation. Fill only the template's
    # private copy, without growing a temporary set of updated field names.
    header = _TEMPLATE.model_copy()
    header.__dict__.update(
        {
            "run_id": names.setdefault(span.run_id, span.run_id),
            "span_id": span.span_id,
            "parent_span_id": names.setdefault(parent, parent) if parent is not None else None,
            "name": names.setdefault(span.name, span.name),
            "operation": span.operation,
            "start_time_ns": span.start_time_ns,
            "end_time_ns": span.end_time_ns,
            "duration_ms": span.duration_ms,
            "status": span.status,
            "attributes": attrs,
            "atv": metadata,
            "events": [],
        }
    )
    # Frozen headers share the field names. Payload containers stay local.
    object.__setattr__(header, "__pydantic_fields_set__", _HEADER_FIELDS)
    return header


@dataclass(frozen=True, slots=True)
class _Checkpoint:
    device: int
    inode: int
    size: int
    lines: int
    digest: bytes
    complete: bool
    chronological: bool
    mtime_ns: int
    ctime_ns: int


@dataclass(slots=True, repr=False)
class TraceIndex:
    trace: TraceRun
    compact: bool
    offsets: dict[str, int]
    _pricing: PricingTable
    _checkpoint: _Checkpoint
    incomplete_rows: set[str]

    def file_order(self) -> TraceRun:
        """View the in-memory spans in their original completion order."""
        if not self.compact or self._checkpoint.chronological:
            return self.trace
        spans = sorted(self.trace.spans, key=lambda s: self.offsets[s.span_id])
        return self.trace.model_copy(update={"spans": spans})

    def verify(self, path: Path) -> None:
        """Refuse to publish output from a stale or replaced source."""
        stamp = self._checkpoint
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or (info.st_dev, info.st_ino) != (stamp.device, stamp.inode)
            or info.st_size != stamp.size
            or info.st_mtime_ns != stamp.mtime_ns
            or info.st_ctime_ns != stamp.ctime_ns
        ):
            raise ValueError("Recording changed. Reopen it before continuing.")

    def price(self, span: Span) -> None:
        """Price one new step with the same rates as the indexed recording."""
        _price_span(span, self._pricing)

    def iter_file(self, path: Path, *, priced: bool = False) -> Iterator[Span]:
        """Stream full records, optionally restoring computed prices for reports and replays."""
        if not self.compact:
            yield from self.trace.spans
            return
        expected = iter(self.offsets)
        with _source(path) as stream:
            for number, raw in enumerate(stream, 1):
                line = raw.decode("utf-8").strip()
                if not line:
                    continue
                span = _parse_span(line, path, number)
                if span.span_id != next(expected, None) or span.run_id != self.trace.run_id:
                    raise ValueError("Trace changed while reading indexed steps")
                if priced:
                    self.price(span)
                yield span
        if next(expected, None) is not None:
            raise ValueError("Trace changed while reading indexed steps")

    def read(self, path: Path, spans: list[Span]) -> list[Span]:
        """Restore requested records in caller order, using one file descriptor."""
        if not self.compact or not spans:
            return spans
        return list(self.iter_read(path, spans))

    def iter_read(
        self, path: Path, spans: Iterable[Span], *, table_only: bool = False
    ) -> Iterator[Span]:
        """Hydrate a selection without retaining prior messages, even for out-of-order data."""
        if not self.compact:
            yield from spans
            return
        with _source(path) as stream:
            for requested in spans:
                offset = self.offsets.get(requested.span_id)
                if offset is None or requested.run_id != self.trace.run_id:
                    raise ValueError("Step is outside the indexed trace")
                if table_only and requested.span_id not in self.incomplete_rows:
                    yield requested
                    continue
                stream.seek(offset)
                line = stream.readline().decode("utf-8").strip()
                span = _parse_span(line, path, f"byte {offset}")
                if span.span_id != requested.span_id or span.run_id != self.trace.run_id:
                    raise ValueError("Trace changed while reading indexed steps")
                _price_span(span, self._pricing)
                yield span


def load_index(
    path: Path,
    observe: Callable[[Span], None] | None = None,
    *,
    pricing: PricingTable | None = None,
) -> TraceIndex:
    """Observe full priced spans in file order before projecting compact records.

    Observers should retain only their derived results. Large traces keep byte
    offsets in file order and expose spans ordered by start time and ID.
    """
    return _scan(path, pricing or PricingTable.from_default(), observe, None)


def extend_index(
    path: Path,
    previous: TraceIndex,
    observe: Callable[[Span], None] | None = None,
) -> TraceIndex | None:
    """Reuse an exact, line-terminated prefix. None requests a fresh full load.

    Only new spans reach the observer. Discard its tentative results on fallback,
    since a cycle or duplicate may become apparent only after the final record.
    """
    try:
        return _scan(path, previous._pricing, observe, previous)
    except (OSError, ValueError, OverflowError, RecursionError):
        return None


def _scan(
    path: Path,
    pricing: PricingTable,
    observe: Callable[[Span], None] | None,
    previous: TraceIndex | None,
) -> TraceIndex:
    digest = hashlib.sha256()
    names: dict[str, str] = {}
    spans: list[Span] = []
    offsets: dict[str, int] = {}
    incomplete = previous.incomplete_rows.copy() if previous else set()
    number = offset = 0
    complete = True
    chronological = True
    with _source(path) as stream:
        info = os.fstat(stream.fileno())
        compact = info.st_size >= COMPACT_BYTES
        if previous is not None:
            old = previous._checkpoint
            if (
                not old.complete
                or (old.device, old.inode) != (info.st_dev, info.st_ino)
                or info.st_size <= old.size
            ):
                raise ValueError("Expected an append to the indexed file")
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                raise ValueError("Append does not end at a line boundary")
            stream.seek(0)
            # Recheck every old byte, including blank lines and whitespace, in
            # bounded chunks. Nothing in the old prefix needs parsing again.
            while offset < old.size:
                chunk = stream.read(min(1 << 20, old.size - offset))
                if not chunk:
                    raise ValueError("Trace shortened during verification")
                digest.update(chunk)
                offset += len(chunk)
            if digest.digest() != old.digest:
                raise ValueError("Indexed prefix changed")
            number = old.lines
            offsets = previous.offsets.copy()
            chronological = old.chronological
            if previous.compact:
                compact = True
                # Root IDs and cost accumulation follow file order, even for
                # traces whose chronological order differs from completion order.
                spans = (
                    previous.trace.spans.copy() if chronological else previous.file_order().spans
                )
            elif compact:
                spans = [_compact(s, names, incomplete) for s in previous.trace.spans]
            else:
                spans = previous.trace.spans.copy()
        for raw in stream:
            number += 1
            start = offset
            offset += len(raw)
            digest.update(raw)
            complete = raw.endswith(b"\n")
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            span = _parse_span(line, path, number)
            _price_span(span, pricing)
            if observe is not None:
                observe(span)
            # Small files need full records unless the count threshold is hit.
            if not compact and len(spans) + 1 >= COMPACT_SPANS:
                spans = [_compact(s, names, incomplete) for s in spans]
                compact = True
            if compact:
                span = _compact(span, names, incomplete)
            if chronological and spans:
                last = spans[-1]
                chronological = span.start_time_ns > last.start_time_ns or (
                    span.start_time_ns == last.start_time_ns and span.span_id >= last.span_id
                )
            offsets[span.span_id] = start
            spans.append(span)
        after = os.fstat(stream.fileno())
        if (
            offset != info.st_size
            or offset != after.st_size
            or info.st_mtime_ns != after.st_mtime_ns
            or info.st_ctime_ns != after.st_ctime_ns
            or (previous is not None and not complete)
        ):
            raise ValueError("Trace changed during indexing")
    names.clear()
    trace = _assemble_trace(path, spans, _validate_tree(spans))
    if compact and not chronological:
        trace.spans.sort(key=attrgetter("start_time_ns", "span_id"))
    state = _Checkpoint(
        info.st_dev,
        info.st_ino,
        offset,
        number,
        digest.digest(),
        complete,
        chronological,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )
    return TraceIndex(trace, compact, offsets, pricing, state, incomplete)
