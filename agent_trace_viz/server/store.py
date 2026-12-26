"""Cached trace store scoped to one file or one directory."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from threading import RLock

from agent_trace_viz.analyzers.base import Issue
from agent_trace_viz.analyzers.compact import CompactAnalysis
from agent_trace_viz.diff.indexed import Evidence, IndexedDiff, build_evidence, compare_indexed
from agent_trace_viz.parser.compact import TraceIndex, extend_index, load_index
from agent_trace_viz.parser.models import Span, TraceRun
from agent_trace_viz.parser.trends import TrendRow, trend_row


class AmbiguousRunError(KeyError):
    """Raised when multiple files expose the same run id."""


class SnapshotChangedError(ValueError):
    """A long read no longer refers to the snapshot the user selected."""


Fingerprint = tuple[int, int, int, int, int]


def _fingerprint(info: os.stat_result) -> Fingerprint:
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size, info.st_ctime_ns


@dataclass
class CatalogRow:
    stamp: Fingerprint
    metadata: dict[str, object]
    trend: TrendRow


@dataclass(slots=True)
class _Totals:
    """Accumulate catalog metrics once while validating new records."""

    inputs: int = 0
    outputs: int = 0
    errors: int = 0
    models: set[str] = field(default_factory=set)
    missing_usage: bool = False
    has_usage: bool = False
    unpriced: bool = False
    has_price: bool = False
    demo: bool = False

    def copy(self) -> _Totals:
        return replace(self, models=self.models.copy())

    def observe(self, span: Span) -> None:
        model = span.model
        if model:
            self.models.add(model)
        incoming, outgoing = span.input_tokens, span.output_tokens
        self.inputs += incoming or 0
        self.outputs += outgoing or 0
        self.errors += span.status == "error"
        self.demo |= bool(span.atv.get("museum_demo"))
        priced = span.cost_source in {"computed", "reported"}
        self.has_price |= priced
        if incoming is not None or outgoing is not None:
            self.has_usage = True
        if incoming is not None and outgoing is not None and priced:
            return
        if span.is_model_call:
            self.missing_usage |= incoming is None or outgoing is None
            self.unpriced |= not priced

    def metadata(self, path: Path, info: os.stat_result, index: TraceIndex) -> dict[str, object]:
        trace = index.trace
        tokens = "partial" if self.has_usage else "missing"
        prices = "partial" if self.has_price else "missing"
        return {
            "run_id": trace.run_id,
            "source_file": path.name,
            "n_spans": trace.n_spans,
            "duration_ms": trace.total_duration_ms,
            "total_cost_usd": trace.total_cost_usd,
            "token_coverage": tokens if self.missing_usage else "complete",
            "cost_coverage": prices if self.unpriced else "complete",
            "input_tokens": self.inputs,
            "output_tokens": self.outputs,
            "error_count": self.errors,
            "models": sorted(self.models),
            "created_at": datetime.fromtimestamp(info.st_mtime, tz=timezone.utc).isoformat(),
            "compact": index.compact,
        }


@dataclass
class IndexedRun:
    path: Path
    stamp: Fingerprint
    index: TraceIndex
    analysis: CompactAnalysis
    totals: _Totals
    metadata: dict[str, object]
    evidence: Evidence | None = None
    _issues: list[Issue] | None = None
    _issue_lock: RLock = field(default_factory=RLock)

    @property
    def issues(self) -> list[Issue]:
        # A directory listing or a Diff does not need all the diagnostic groups.
        with self._issue_lock:
            if self._issues is None:
                self._issues = self.analysis.issues(self.trace)
            return self._issues

    @cached_property
    def by_id(self) -> dict[str, Span]:
        return {s.span_id: s for s in self.trace.spans}

    @cached_property
    def metrics(self) -> dict[str, object]:
        return {**self.metadata, "museum_demo": self.totals.demo}

    @property
    def trace(self) -> TraceRun:
        return self.index.trace

    def by_time(self) -> list[Span]:
        if self.index.compact:
            return self.trace.spans
        return sorted(self.trace.spans, key=lambda s: (s.start_time_ns, s.span_id))

    def file_order(self) -> TraceRun:
        return self.index.file_order()


class TraceStore:
    def __init__(self, directory: str | Path):
        target = Path(directory).expanduser().resolve()
        self._selected = target if target.is_file() else None
        self.directory = target.parent if self._selected else target
        # The sidebar only needs small metadata rows. Evicting a run must
        # not trigger reparsing every other file when resolving a run ID.
        self._catalog: dict[Path, CatalogRow] = {}
        self._cache: OrderedDict[Path, IndexedRun] = OrderedDict()
        self._comparison: tuple[Path, Fingerprint, Path, Fingerprint, IndexedDiff] | None = None
        self._lock = RLock()
        self._replays: set[Path] = set()

    def trace_stat(self, path: Path) -> os.stat_result:
        """Use the same file boundary for browsing, live tail and writes."""
        if path.parent != self.directory or self.directory.is_symlink():
            raise FileNotFoundError("Trace is outside the selected directory")
        if self._selected is not None:
            if path != self._selected and path not in self._replays:
                raise FileNotFoundError("Trace is outside the selected file")
        elif path.suffix != ".jsonl":
            raise FileNotFoundError("Expected a JSONL trace")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise FileNotFoundError("Expected a regular trace file")
        return info

    def register_replay(self, path: Path, run_id: str) -> TraceRun:
        """In single-file sessions grant access only to this viewer's new files."""
        if path.parent != self.directory or path.name != f"{run_id}.jsonl":
            raise ValueError("Unexpected replay path")
        with self._lock:
            if self._selected:
                self._replays.add(path)
            try:
                trace = self.index_file(path).trace
                if trace.run_id != run_id:
                    raise ValueError("Replay changed while opening")
                return trace
            except (OSError, ValueError):
                self._replays.discard(path)
                raise

    def run_files(self) -> list[Path]:
        with self._lock:
            candidates = (
                [self._selected, *self._replays]
                if self._selected
                else self.directory.glob("*.jsonl")
            )
        files: list[tuple[int, Path]] = []
        for path in candidates:
            try:
                files.append((self.trace_stat(path).st_mtime_ns, path))
            except OSError:
                continue
        return [path for _, path in sorted(files, reverse=True)]

    def index_file(self, path: Path) -> IndexedRun:
        # Serialize cache misses. Several viewer requests for the same cold
        # file must not parse it concurrently or publish different snapshots.
        with self._lock:
            info = self.trace_stat(path)
            stamp = _fingerprint(info)
            cached = self._cache.get(path)
            if cached is not None and cached.stamp == stamp:
                self._cache.move_to_end(path)
                return cached

            def observe(span: Span) -> None:
                analysis.observe(span)
                totals.observe(span)
                if evidence is not None:
                    evidence.observe(span)

            index = None
            if cached and cached.stamp[:2] == stamp[:2] and stamp[3] > cached.stamp[3]:
                analysis = cached.analysis.copy()
                totals = cached.totals.copy()
                evidence = cached.evidence.copy() if cached.evidence is not None else None
                index = extend_index(path, cached.index, observe=observe)
            if index is None:
                analysis, totals, evidence = CompactAnalysis(), _Totals(), None
                index = load_index(path, observe=observe)
            self._verify(path, stamp)
            metadata = totals.metadata(path, info, index)
            entry = IndexedRun(path, stamp, index, analysis, totals, metadata, evidence)
            self._cache.pop(path, None)
            if self._comparison and path in (self._comparison[0], self._comparison[2]):
                self._comparison = None
            self._catalog[path] = CatalogRow(
                stamp, metadata, trend_row(index.trace, path.name, metadata)
            )
            self._cache[path] = entry
            # Allow the two active comparison sides to coexist. Keep the
            # smaller directory budget for every other cached entry.
            weight = sum(item.trace.n_spans for item in self._cache.values())
            while len(self._cache) > 1 and (
                weight > 240_000
                or (weight > 32_000 and len(self._cache) > 2)
                or len(self._cache) > 8
            ):
                _, evicted = self._cache.popitem(last=False)
                weight -= evicted.trace.n_spans
            return entry

    def _verify(self, path: Path, stamp: Fingerprint) -> None:
        if _fingerprint(self.trace_stat(path)) != stamp:
            raise ValueError("Trace changed while reading. Refresh the viewer.")

    def verify_snapshot(self, entry: IndexedRun) -> None:
        """Recheck the selected file boundary and snapshot before publishing a new file."""
        try:
            self.trace_stat(entry.path)
            entry.index.verify(entry.path)
        except (OSError, ValueError) as exc:
            raise SnapshotChangedError("Recording changed. Reopen the run.") from exc

    def _row(self, path: Path) -> CatalogRow:
        with self._lock:
            row = self._catalog.get(path)
            if row is None or row.stamp != _fingerprint(self.trace_stat(path)):
                self.index_file(path)
            return self._catalog[path]

    def trend_rows(self) -> Iterator[TrendRow | None]:
        for path in self.run_files():
            try:
                path.name.encode("utf-8")
                yield self._row(path).trend
            except (OSError, ValueError, OverflowError, RecursionError):
                yield None

    def invalidate(self, path: str | Path | None = None) -> None:
        with self._lock:
            self._comparison = None
            if path is None:
                self._cache.clear()
                self._catalog.clear()
            else:
                target = Path(path).resolve()
                self._cache.pop(target, None)
                self._catalog.pop(target, None)

    def list_runs(self) -> list[dict[str, object]]:
        runs: list[dict[str, object]] = []
        paths = self.run_files()
        with self._lock:
            for stale in self._catalog.keys() - set(paths):
                self._catalog.pop(stale, None)
                self._cache.pop(stale, None)
                self._comparison = None
        # Warm the default (newest) run last so it survives cache eviction.
        for path in reversed(paths):
            try:
                runs.append(self._row(path).metadata.copy())
            except (OSError, ValueError, OverflowError, RecursionError):
                continue
        runs.reverse()
        return runs

    def resolve(self, run_id: str) -> Path:
        matches: list[Path] = []
        for path in self.run_files():
            try:
                if self._row(path).metadata["run_id"] == run_id:
                    matches.append(path)
            except (OSError, ValueError, OverflowError, RecursionError):
                continue
        if len(matches) > 1:
            raise AmbiguousRunError(f"multiple trace files use run_id: {run_id}")
        if matches:
            return matches[0]
        raise KeyError(f"run not found: {run_id}")

    def get_index(self, run_id: str) -> IndexedRun:
        entry = self.index_file(self.resolve(run_id))
        if entry.trace.run_id != run_id:
            raise ValueError("Run changed while resolving its ID")
        return entry

    def compare(self, left: IndexedRun, right: IndexedRun) -> IndexedDiff:
        """Build a single alignment per pair of file snapshots, shared across pages."""
        with self._lock:
            key = (left.path, left.stamp, right.path, right.stamp)
            for entry in (left, right):
                self._verify(entry.path, entry.stamp)
            if self._comparison and self._comparison[:4] == key:
                return self._comparison[4]

            def evidence(entry: IndexedRun) -> Evidence:
                if entry.evidence is None:
                    result = build_evidence(entry.index.iter_file(entry.path))
                    self._verify(entry.path, entry.stamp)
                    entry.evidence = result
                return entry.evidence

            self._comparison = None
            result = compare_indexed(
                left.file_order(), right.file_order(), evidence(left), evidence(right)
            )
            for entry in (left, right):
                self._verify(entry.path, entry.stamp)
            self._comparison = (*key, result)
            return result

    def read_records(self, entry: IndexedRun, spans: list[Span]) -> list[Span]:
        self._verify(entry.path, entry.stamp)
        records = entry.index.read(entry.path, spans)
        self._verify(entry.path, entry.stamp)
        return records

    def iter_records(self, entry: IndexedRun, ordered: list[Span]) -> Iterator[Span]:
        """Bound payload memory even when a search touches every message."""
        for start in range(0, len(ordered), 64):
            yield from self.read_records(entry, ordered[start : start + 64])

    def get_trace(self, run_id: str) -> TraceRun:
        entry = self.get_index(run_id)
        if not entry.index.compact:
            return entry.trace
        # Only explicit requests for the full span list need a second copy.
        # Keep it out of the viewer cache.
        ordered = entry.file_order()
        return ordered.model_copy(update={"spans": self.read_records(entry, ordered.spans)})

    def append_note(self, run_id: str, span_id: str, note: dict[str, str]) -> bool:
        """Append a note with one process-wide lock and an atomic replacement."""
        with self._lock:
            path = self.resolve(run_id)
            original = self.trace_stat(path)
            # JSON strings can contain Unicode line separators. Only file
            # newlines delimit records, including when a note contains U+2028.
            with path.open(encoding="utf-8") as source:
                lines = source.readlines()
            found = False
            for index, line in enumerate(lines):
                if not line.strip():
                    continue
                data = json.loads(line)
                if data.get("span_id") != span_id:
                    continue
                atv = data.get("atv")
                if not isinstance(atv, dict):
                    atv = {}
                    data["atv"] = atv
                notes = atv.get("notes")
                if not isinstance(notes, list):
                    notes = []
                    atv["notes"] = notes
                notes.append(note)
                lines[index] = json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
                found = True
                break
            if not found:
                return False
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
            )
            temporary = Path(temporary_name)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    handle.writelines(lines)
                    handle.flush()
                    os.fsync(handle.fileno())
                current = self.trace_stat(path)
                if (
                    current.st_ino != original.st_ino
                    or current.st_size != original.st_size
                    or current.st_mtime_ns != original.st_mtime_ns
                ):
                    raise ValueError("Trace changed while saving the note. Try again.")
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            self.invalidate(path)
            return True
