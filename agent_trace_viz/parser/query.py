"""Full-text and facet search over one trace run.

The viewer uses this to answer questions that the fixed views cannot, for
example "which span received this tool result" or "show me every failed tool
call slower than 2s". Search can scan in-memory spans or stream full records
from a local trace index.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from agent_trace_viz.parser.models import Span, TraceRun

SNIPPET_RADIUS = 70
FIELD_WEIGHTS = {
    "name": 4,
    "tool": 3,
    "model": 3,
    "error": 3,
    "operation": 2,
    "event": 1,
    "attribute": 1,
    "note": 2,
}


@dataclass(frozen=True)
class SpanQuery:
    """Filter and text criteria for :func:`search_spans`."""

    text: str = ""
    operations: tuple[str, ...] = ()
    statuses: tuple[str, ...] = ()
    model: str = ""
    tool: str = ""
    name: str = ""
    min_duration_ms: float | None = None
    max_duration_ms: float | None = None
    min_cost_usd: float | None = None
    min_tokens: int | None = None
    errors_only: bool = False
    limit: int = 200


@dataclass
class SpanMatch:
    """One field whose text contains the query."""

    field: str
    snippet: str

    def to_dict(self) -> dict[str, object]:
        return {"field": self.field, "snippet": self.snippet}


@dataclass
class SpanHit:
    """A span that satisfies the query, with the reason it matched."""

    span_id: str
    name: str
    operation: str
    status: str
    start_time_ns: int
    duration_ms: float | None
    cost_usd: float
    input_tokens: int | None
    output_tokens: int | None
    parent_span_id: str | None
    score: int
    matches: list[SpanMatch] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "span_id": self.span_id,
            "name": self.name,
            "operation": self.operation,
            "status": self.status,
            "start_time_ns": self.start_time_ns,
            "duration_ms": self.duration_ms,
            "cost_usd": self.cost_usd,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "parent_span_id": self.parent_span_id,
            "score": self.score,
            "matches": [m.to_dict() for m in self.matches],
        }


@dataclass
class SearchResult:
    hits: list[SpanHit] = field(default_factory=list)
    total: int = 0
    scanned: int = 0
    facets: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "hits": [h.to_dict() for h in self.hits],
            "total": self.total,
            "scanned": self.scanned,
            "facets": self.facets,
        }


def _stringify(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)) or value is None:
        return str(value)
    if isinstance(value, dict):
        parts: list[str] = []
        for key, item in value.items():
            if key in {"role", "batch_index"}:
                continue
            rendered = _stringify(item)
            if rendered:
                parts.append(rendered)
        return "\n".join(parts)
    if isinstance(value, (list, tuple, set)):
        return "\n".join(_stringify(item) for item in value)
    return str(value)


def _searchable_fields(span: Span) -> Iterator[tuple[str, str]]:
    """Render one labelled field at a time, preserving the order of snippets."""
    yield "name", span.name
    yield "operation", span.operation
    attributes = span.attributes
    model = attributes.get("gen_ai.response.model") or attributes.get("gen_ai.request.model")
    if model:
        yield "model", str(model)
    tool = attributes.get("gen_ai.tool.name")
    if tool:
        yield "tool", str(tool)
    for key, value in sorted(attributes.items()):
        if key in {"gen_ai.response.model", "gen_ai.request.model", "gen_ai.tool.name"}:
            continue
        rendered = _stringify(value)
        if rendered:
            yield "attribute", f"{key}={rendered}"
    for event in span.events:
        rendered = _stringify(event.body)
        if rendered:
            yield "event", f"{event.name}: {rendered}"
    if span.error:
        yield "error", _stringify(span.error)
    notes = span.atv.get("notes")
    if isinstance(notes, list):
        for note in notes:
            if isinstance(note, dict) and note.get("text"):
                yield "note", str(note["text"])


def _snippet(text: str, index: int, length: int) -> str:
    """Return a readable window of ``text`` around the first match."""
    start = max(0, index - SNIPPET_RADIUS)
    end = min(len(text), index + length + SNIPPET_RADIUS)
    window = text[start:end].replace("\n", " ⏎ ").strip()
    return ("…" if start > 0 else "") + window + ("…" if end < len(text) else "")


def _matches_filters(span: Span, query: SpanQuery) -> bool:
    if query.operations and span.operation not in query.operations:
        return False
    if query.statuses and span.status not in query.statuses:
        return False
    if query.errors_only and span.status != "error":
        return False
    if query.model:
        attributes = span.attributes
        model = str(
            attributes.get("gen_ai.response.model") or attributes.get("gen_ai.request.model") or ""
        )
        if query.model.casefold() not in model.casefold():
            return False
    if query.tool:
        tool = str(span.attributes.get("gen_ai.tool.name") or "")
        if query.tool.casefold() not in tool.casefold():
            return False
    if query.name and query.name.casefold() not in span.name.casefold():
        return False
    duration = span.duration_ms or 0.0
    if query.min_duration_ms is not None and duration < query.min_duration_ms:
        return False
    if query.max_duration_ms is not None and duration > query.max_duration_ms:
        return False
    if query.min_cost_usd is not None and span.cost_usd < query.min_cost_usd:
        return False
    if query.min_tokens is not None:
        tokens = (span.input_tokens or 0) + (span.output_tokens or 0)
        if tokens < query.min_tokens:
            return False
    return True


def _facets(spans: list[Span]) -> dict[str, dict[str, int]]:
    operations: dict[str, int] = {}
    statuses: dict[str, int] = {}
    models: dict[str, int] = {}
    tools: dict[str, int] = {}
    for span in spans:
        operations[span.operation] = operations.get(span.operation, 0) + 1
        statuses[span.status] = statuses.get(span.status, 0) + 1
        model = (
            span.attributes.get("gen_ai.response.model")
            or span.attributes.get("gen_ai.request.model")
            or "unknown"
        )
        models[str(model)] = models.get(str(model), 0) + 1
        tool = span.attributes.get("gen_ai.tool.name")
        if tool:
            tools[str(tool)] = tools.get(str(tool), 0) + 1
    return {
        "operations": dict(sorted(operations.items(), key=lambda kv: -kv[1])),
        "statuses": dict(sorted(statuses.items(), key=lambda kv: -kv[1])),
        "models": dict(sorted(models.items(), key=lambda kv: -kv[1])),
        "tools": dict(sorted(tools.items(), key=lambda kv: -kv[1])),
    }


def _match_text(span: Span, needle: str) -> tuple[int, list[SpanMatch]]:
    score = 0
    matches: list[SpanMatch] = []
    for name, text in _searchable_fields(span):
        index = text.casefold().find(needle)
        if index < 0:
            continue
        # Every matching field contributes to rank, even beyond the preview.
        score += FIELD_WEIGHTS.get(name, 1)
        if len(matches) < 6:
            matches.append(SpanMatch(field=name, snippet=_snippet(text, index, len(needle))))
    return score, matches


def search_spans(
    trace: TraceRun, query: SpanQuery, *, records: Iterable[Span] | None = None
) -> SearchResult:
    """Search full records in file order, using trace headers for whole-run facets."""
    needle = query.text.strip().casefold()
    limit = max(1, query.limit)
    total = 0
    # The heap root is the worst retained hit. File position breaks ties
    # exactly as a stable sort of all hits would, even on unsorted input.
    best: list[tuple[tuple[int, int, int], SpanHit]] = []
    for position, span in enumerate(trace.spans if records is None else records):
        if not _matches_filters(span, query):
            continue
        score, matches = _match_text(span, needle) if needle else (0, [])
        if needle and not matches:
            continue
        total += 1
        rank = (score, -span.start_time_ns, -position)
        if len(best) == limit and rank <= best[0][0]:
            continue
        hit = SpanHit(
            span_id=span.span_id,
            name=span.name,
            operation=span.operation,
            status=span.status,
            start_time_ns=span.start_time_ns,
            duration_ms=span.duration_ms,
            cost_usd=span.cost_usd,
            input_tokens=span.input_tokens,
            output_tokens=span.output_tokens,
            parent_span_id=span.parent_span_id,
            score=score,
            matches=matches,
        )
        if len(best) < limit:
            heapq.heappush(best, (rank, hit))
        else:
            heapq.heapreplace(best, (rank, hit))

    return SearchResult(
        hits=[hit for _, hit in sorted(best, reverse=True)],
        total=total,
        scanned=len(trace.spans),
        facets=_facets(trace.spans),
    )
