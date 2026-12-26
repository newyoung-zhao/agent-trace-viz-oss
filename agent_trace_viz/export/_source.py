"""Bounded report inputs and failure-safe publication for CLI and viewer exports."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import cached_property
from operator import attrgetter
from pathlib import Path
from typing import TextIO

from agent_trace_viz.analyzers import run_analyzers
from agent_trace_viz.analyzers.base import Issue
from agent_trace_viz.analyzers.compact import CompactAnalysis
from agent_trace_viz.parser.compact import TraceIndex, load_index
from agent_trace_viz.parser.models import Span, TraceRun


class ExportSource:
    """A stable, file-ordered summary with repeatable access to full records."""

    def __init__(
        self,
        trace: TraceRun,
        *,
        index: TraceIndex | None = None,
        path: Path | None = None,
        findings: Callable[[], list[Issue]] | None = None,
        verify: Callable[[], None] | None = None,
    ):
        self.trace = trace
        self._index = index
        self.path = path
        self._findings = findings
        self._verify = verify

    @classmethod
    def from_file(cls, path: Path, *, table_only: bool = False) -> ExportSource:
        if table_only:
            index = load_index(path)
            return cls(index.file_order(), path=path, index=index)
        analysis = CompactAnalysis()
        index = load_index(path, observe=analysis.observe)
        return cls(
            index.file_order(),
            path=path,
            index=index,
            findings=lambda: analysis.issues(index.trace),
        )

    def verify(self) -> None:
        if self._verify is not None:
            self._verify()
        elif self._index is not None and self.path is not None:
            self._index.verify(self.path)

    @cached_property
    def issues(self) -> list[Issue]:
        return self._findings() if self._findings is not None else run_analyzers(self.trace)

    def ordered(self) -> list[Span]:
        # Sorted headers break equal times by ID. Reports historically break ties
        # by completion order, so always use the stable sort on the original order.
        spans = self.trace.spans
        if all(spans[i - 1].start_time_ns <= spans[i].start_time_ns for i in range(1, len(spans))):
            return spans
        return sorted(spans, key=attrgetter("start_time_ns"))

    def table_rows(self) -> Iterator[Span]:
        """Use the projected columns unless a row needs its original payload."""
        spans = self.ordered()
        if self._index is None or self.path is None:
            return self.hydrate(spans)
        if not self._index.incomplete_rows:
            return iter(spans)
        return self._index.iter_read(self.path, spans, table_only=True)

    def records(self) -> Iterator[Span]:
        if self._index is None or self.path is None:
            return iter(self.trace.spans)
        return self._index.iter_file(self.path, priced=True)

    def hydrate(self, spans: Iterable[Span]) -> Iterator[Span]:
        if self._index is None or self.path is None or not self._index.compact:
            return iter(spans)
        if spans is self.trace.spans:
            return self.records()
        return self._index.iter_read(self.path, spans)


TraceSource = str | Path | TraceRun | ExportSource


@contextmanager
def open_export(
    source: TraceSource, output: str | Path, *, table_only: bool = False
) -> Iterator[tuple[ExportSource, TextIO]]:
    """Write beside the destination. Replace it only after a complete, verified report."""
    target = Path(output)
    if isinstance(source, ExportSource):
        report = source
    elif isinstance(source, TraceRun):
        report = ExportSource(source)
    else:
        path = Path(source).expanduser().resolve()
        if target.exists() and target.samefile(path):
            raise ValueError("Export output must be different from the input trace")
        report = ExportSource.from_file(path, table_only=table_only)
    report.verify()
    # Creating a missing directory can make a path through ".." resolve
    # to the source. Check the final destination after that step.
    target.parent.mkdir(parents=True, exist_ok=True)
    if report.path and target.exists() and target.samefile(report.path):
        raise ValueError("Export output must be different from the input trace")
    if target.is_symlink():
        raise ValueError("Export output must not be a link")
    descriptor, name = tempfile.mkstemp(dir=target.parent, prefix=".report-", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            yield report, handle
        report.verify()
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
