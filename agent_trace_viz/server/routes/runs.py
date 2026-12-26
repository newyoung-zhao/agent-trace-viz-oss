"""REST routes for run browsing, spans, timeline, cost, issues and notes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import datetime, timezone
from heapq import heappop, heappush
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, TypeAdapter, field_validator

from agent_trace_viz.parser.cost import USD_PRECISION
from agent_trace_viz.parser.indexer import build_forest
from agent_trace_viz.parser.models import Span, TraceRun
from agent_trace_viz.parser.query import SpanQuery, search_spans
from agent_trace_viz.parser.summary import build_summary, self_durations
from agent_trace_viz.server.store import AmbiguousRunError, IndexedRun, TraceStore

router = APIRouter(prefix="/api", tags=["runs"])

COLORS = {
    "chat": "#3b82f6",
    "generate_content": "#2563eb",
    "text_completion": "#0ea5e9",
    "execute_tool": "#10b981",
    "invoke_agent": "#8b5cf6",
    "invoke_workflow": "#a855f7",
    "chain": "#f59e0b",
    "create_agent": "#ec4899",
    "embeddings": "#06b6d4",
    "retrieval": "#14b8a6",
    "unknown": "#6b7280",
}


def _store(request: Request) -> TraceStore:
    return request.app.state.trace_store  # type: ignore[no-any-return]


def _index(request: Request, run_id: str) -> IndexedRun:
    try:
        return _store(request).get_index(run_id)
    except AmbiguousRunError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=404, detail="Trace is no longer readable") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Could not index the selected trace") from exc


def _records(request: Request, entry: IndexedRun, spans: list[Span]) -> list[Span]:
    try:
        return _store(request).read_records(entry, spans)
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=409, detail="Recording changed. Refresh the viewer."
        ) from exc


def _header(entry: IndexedRun, span_id: str) -> Span:
    span = entry.by_id.get(span_id)
    if span is None:
        raise HTTPException(status_code=404, detail="span not found")
    return span


def _record(request: Request, entry: IndexedRun, span_id: str) -> Span:
    return _records(request, entry, [_header(entry, span_id)])[0]


def _full_span(span: Span) -> dict[str, Any]:
    return {
        **span.model_dump(mode="json"),
        "cost_usd": span.cost_usd,
        "input_tokens": span.input_tokens,
        "output_tokens": span.output_tokens,
    }


_MESSAGE_PAGE = 4_096
_MESSAGE_LIMIT = 65_536
_REVISION = r"^[a-f0-9]{64}$"
_CONTENT_JSON = json.JSONEncoder(ensure_ascii=False, indent=2)


def _check_revision(entry: IndexedRun, expected: str | None) -> str:
    # A batch and all its messages share one snapshot. Never serialize a
    # potentially large conversation just to calculate a revision.
    identity = (entry.trace.run_id, entry.stamp)
    revision = hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()
    if expected is not None and revision != expected:
        raise HTTPException(status_code=409, detail="Recording changed. Refresh the viewer.")
    return revision


def _content_slice(value: object, offset: int, limit: int) -> tuple[str, int, str] | None:
    """Slice by Unicode code point, counting structured content without joining it."""
    stop = offset + limit
    if isinstance(value, str):
        return value[offset:stop], len(value), "text"
    if not isinstance(value, (dict, list)):
        return None
    total = 0
    parts = []
    for piece in _CONTENT_JSON.iterencode(value):
        start = total
        total += len(piece)
        if total > offset and start < stop:
            parts.append(piece[max(0, offset - start) : stop - start])
    return "".join(parts), total, "json"


def _preview_records(
    request: Request, entry: IndexedRun, spans: list[Span], revision: str, *, single: bool
) -> dict[str, object]:
    """Clip only message content, before dumping the record. Never mutate a cached span."""
    store = _store(request)
    budget = _MESSAGE_LIMIT
    records = []
    previews = []
    try:
        store.verify_snapshot(entry)
        # Hydrate one full record at a time, including for the Raw page.
        for span in entry.index.iter_read(entry.path, spans):
            events = span.events.copy()
            clipped = []
            for i, event in enumerate(events):
                page = _content_slice(event.body.get("content"), 0, min(_MESSAGE_PAGE, budget))
                if page is None:
                    continue
                content, total, kind = page
                end = len(content)
                budget -= end
                if end == total:
                    continue
                events[i] = event.model_copy(update={"body": {**event.body, "content": content}})
                clipped.append(
                    {"event_index": i, "offset": 0, "end": end, "total": total, "kind": kind}
                )
            if clipped:
                previews.append({"span_id": span.span_id, "revision": revision, "events": clipped})
                span = span.model_copy(update={"events": events})
            records.append(_full_span(span))
        store.verify_snapshot(entry)
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=409, detail="Recording changed. Refresh the viewer."
        ) from exc
    response: dict[str, object] = {"revision": revision, "previews": previews}
    if single:
        response["span"] = records[0]
    else:
        response.update(total=entry.trace.n_spans, spans=records)
    return response


def _get_trace(request: Request, run_id: str) -> TraceRun:
    try:
        return _store(request).get_trace(run_id)
    except AmbiguousRunError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=404, detail="Trace is no longer readable") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Could not parse the selected trace") from exc


class NoteIn(BaseModel):
    text: str = Field(min_length=1, max_length=10_000)

    @field_validator("text")
    @classmethod
    def strip_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("note cannot be blank")
        return stripped


@router.get("/health")
def health(request: Request) -> dict[str, object]:
    return {
        "status": "ok",
        "trace_directory": _store(request).directory.name,
        "run_count": len(_store(request).list_runs()),
    }


@router.get("/runs")
def list_runs(
    request: Request,
    query: str | None = Query(default=None, max_length=200),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=1_000),
) -> dict[str, object]:
    runs = _store(request).list_runs()
    if query:
        needle = query.casefold()
        filtered: list[dict[str, object]] = []
        for run in runs:
            models_value = run.get("models")
            models = models_value if isinstance(models_value, list) else []
            if (
                needle in str(run["run_id"]).casefold()
                or needle in str(run["source_file"]).casefold()
                or any(needle in str(model).casefold() for model in models)
            ):
                filtered.append(run)
        runs = filtered
    total = len(runs)
    return {"runs": runs[offset : offset + limit], "total": total, "offset": offset, "limit": limit}


@router.get("/runs/{run_id}")
def get_run(request: Request, run_id: str) -> dict[str, object]:
    trace = _index(request, run_id).file_order()
    roots = set(trace.root_span_ids)
    top_level = [s for s in trace.spans if s.span_id in roots]
    operation_counts: dict[str, int] = {}
    for span in trace.spans:
        operation_counts[span.operation] = operation_counts.get(span.operation, 0) + 1
    return {
        "run_id": trace.run_id,
        "n_spans": trace.n_spans,
        "total_duration_ms": trace.total_duration_ms,
        "total_cost_usd": trace.total_cost_usd,
        "token_coverage": trace.token_coverage,
        "cost_coverage": trace.cost_coverage,
        "input_tokens": sum(span.input_tokens or 0 for span in trace.spans),
        "output_tokens": sum(span.output_tokens or 0 for span in trace.spans),
        "error_count": sum(span.status == "error" for span in trace.spans),
        "operation_counts": operation_counts,
        "root_spans": [
            {
                "span_id": s.span_id,
                "name": s.name,
                "operation": s.operation,
                "duration_ms": s.duration_ms,
            }
            for s in sorted(top_level, key=lambda s: s.start_time_ns)
        ],
    }


@router.get("/runs/{run_id}/spans")
def get_spans(request: Request, run_id: str, flat: bool = False) -> dict[str, object]:
    trace = _get_trace(request, run_id)
    if flat:
        ordered = sorted(trace.spans, key=lambda span: (span.start_time_ns, span.span_id))
        return {"spans": [_full_span(span) for span in ordered]}
    forest = build_forest(trace)
    return {"roots": [node.to_dict() for node in forest]}


@router.get("/runs/{run_id}/spans/{span_id}")
def get_span(
    request: Request,
    run_id: str,
    span_id: str,
    preview: bool = False,
    revision: str | None = Query(default=None, pattern=_REVISION),
) -> dict[str, object]:
    """Read one step, optionally previewing long messages on a pinned snapshot."""
    entry = _index(request, run_id)
    version = _check_revision(entry, revision)
    if preview:
        return _preview_records(request, entry, [_header(entry, span_id)], version, single=True)
    return {"span": _full_span(_record(request, entry, span_id))}


@router.get("/runs/{run_id}/records")
def get_records(
    request: Request,
    run_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=25, ge=1, le=100),
    span_id: str | None = None,
    preview: bool = False,
    revision: str | None = Query(default=None, pattern=_REVISION),
) -> dict[str, object]:
    """Read full records by default. Preview pages return offsets and a shared revision."""
    entry = _index(request, run_id)
    version = _check_revision(entry, revision)
    if span_id is not None:
        headers = [_header(entry, span_id)]
    else:
        headers = entry.by_time()[offset : offset + limit]
    if preview:
        return _preview_records(request, entry, headers, version, single=False)
    spans = _records(request, entry, headers)
    return {"total": entry.trace.n_spans, "spans": [_full_span(s) for s in spans]}


@router.get("/runs/{run_id}/records/content")
def get_message_content(
    request: Request,
    run_id: str,
    span_id: str,
    event_index: int = Query(ge=0),
    revision: str = Query(pattern=_REVISION),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=_MESSAGE_PAGE, ge=1, le=_MESSAGE_LIMIT),
) -> dict[str, object]:
    """Return a slice of event.body.content. Offsets count Unicode code points, end exclusive."""
    entry = _index(request, run_id)
    _check_revision(entry, revision)
    span = _record(request, entry, span_id)
    if event_index >= len(span.events):
        raise HTTPException(status_code=404, detail="Event not found")
    part = _content_slice(span.events[event_index].body.get("content"), offset, limit)
    if part is None:
        raise HTTPException(status_code=404, detail="No message content for this event")
    content, total, kind = part
    if offset > total:
        raise HTTPException(status_code=422, detail="Offset exceeds the message length")
    return {
        "span_id": span.span_id,
        "event_index": event_index,
        "offset": offset,
        "end": offset + len(content),
        "total": total,
        "kind": kind,
        "revision": revision,
        "content": content,
    }


# Send field names only once. Rows contain no events, notes or arbitrary attributes.
_COLUMNS = (
    "id",
    "parent",
    "name",
    "op",
    "status",
    "start_ms",
    "duration_ms",
    "self_ms",
    "request_model",
    "response_model",
    "tool",
    "input",
    "output",
    "usd",
    "source",
    "replay",
    "provider",
    "sample",
)
_JSON = TypeAdapter(dict[str, Any])


def _vectors(spans: list[Span], start: int, own: dict[str, float]) -> dict[str, Any]:
    """Use one lookup table per repeated field, retaining arbitrary missing parent IDs."""
    vectors: dict[str, Any] = {}
    dictionary: dict[str, list[Any]] = {}

    def encode(name: str, values: Iterable[Any]) -> None:
        ids: dict[Any, int] = {}
        vectors[name] = [
            ids.setdefault(value if isinstance(value, str) else None, len(ids)) for value in values
        ]
        dictionary[name] = list(ids)

    positions = {span.span_id: i for i, span in enumerate(spans)}
    vectors["id"] = list(positions)
    vectors["parent"] = [
        -1 if s.parent_span_id is None else positions.get(s.parent_span_id, s.parent_span_id)
        for s in spans
    ]
    del positions
    vectors["start_ms"] = [(s.start_time_ns - start) / 1e6 for s in spans]
    vectors["duration_ms"] = [(s.effective_end_ns - s.start_time_ns) / 1e6 for s in spans]
    vectors["self_ms"] = [own[s.span_id] for s in spans]
    vectors["input"] = [s.input_tokens for s in spans]
    vectors["output"] = [s.output_tokens for s in spans]
    vectors["usd"] = [s.cost_usd for s in spans]
    encode("name", (s.name for s in spans))
    encode("op", (s.operation for s in spans))
    encode("status", (s.status for s in spans))
    encode("request_model", (s.attributes.get("gen_ai.request.model") for s in spans))
    encode("response_model", (s.attributes.get("gen_ai.response.model") for s in spans))
    encode("tool", (s.tool_name for s in spans))
    encode("source", (s.cost_source for s in spans))
    encode("replay", (s.atv.get("replay_mode") for s in spans))
    encode("provider", (s.atv.get("replay_provider") for s in spans))
    encode("sample", (s.atv.get("museum_demo") for s in spans))
    return {"vectors": vectors, "dictionary": dictionary}


def _rows(spans: list[Span], start: int, own: dict[str, float]) -> list[tuple[Any, ...]]:
    rows = []
    for span in spans:
        attrs = span.attributes
        rows.append(
            (
                span.span_id,
                span.parent_span_id,
                span.name,
                span.operation,
                span.status,
                (span.start_time_ns - start) / 1e6,
                (span.effective_end_ns - span.start_time_ns) / 1e6,
                own[span.span_id],
                attrs.get("gen_ai.request.model"),
                attrs.get("gen_ai.response.model"),
                span.tool_name,
                span.input_tokens,
                span.output_tokens,
                span.cost_usd,
                span.cost_source,
                span.atv.get("replay_mode"),
                span.atv.get("replay_provider"),
                span.atv.get("museum_demo"),
            )
        )
    return rows


@router.get("/runs/{run_id}/overview")
def get_overview(
    request: Request, run_id: str, layout: Literal["rows", "columns"] = "rows"
) -> Response:
    """Compact timeline, optionally using dictionary-encoded columns."""
    entry = _index(request, run_id)
    trace = entry.trace
    spans = entry.by_time()
    issues = entry.issues
    own = self_durations(trace)
    start = spans[0].start_time_ns if spans else 0
    elapsed = max((s.effective_end_ns for s in spans), default=start) - start
    result = {
        "columns": _COLUMNS,
        "duration_ms": elapsed / 1e6,
        "total_usd": trace.total_cost_usd,
        "issue_count": len(issues),
        "issues": issues[:20],
    }
    if layout == "columns":
        result.update(_vectors(spans, start, own))
    else:
        result["rows"] = _rows(spans, start, own)
    return Response(content=_JSON.dump_json(result), media_type="application/json")


@router.get("/runs/{run_id}/timeline")
def get_timeline(request: Request, run_id: str) -> dict[str, object]:
    return _build_timeline(_index(request, run_id).file_order())


@router.get("/runs/{run_id}/cost")
def get_cost(request: Request, run_id: str) -> dict[str, object]:
    return _build_cost(_index(request, run_id).file_order())


@router.get("/runs/{run_id}/issues")
def get_issues(
    request: Request,
    run_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int | None = Query(default=None, ge=1, le=500),
) -> dict[str, object]:
    issues = _index(request, run_id).issues
    if limit is not None:
        return {"issues": issues[offset : offset + limit], "total": len(issues)}
    return {"issues": issues[offset:]}


@router.get("/runs/{run_id}/summary")
def get_summary(request: Request, run_id: str) -> dict[str, object]:
    """Aggregate one run: totals, distributions, bottlenecks, critical path."""
    entry = _index(request, run_id)
    trace = entry.file_order()
    summary = build_summary(trace)
    if entry.index.compact:
        # Only messages for failed calls are needed by Insights. Read them
        # in batches, even if the whole run failed.
        errors = sorted(
            (s for s in trace.spans if s.status == "error"), key=lambda s: s.start_time_ns
        )
        records = _store(request).iter_records(entry, errors)
        try:
            for row, record in zip(summary["errors_list"], records, strict=True):
                error = record.error or {}
                row["message"] = str(error.get("message", ""))[:400]
                row["error_type"] = str(error.get("type", "Error"))
        except (OSError, ValueError) as exc:
            raise HTTPException(
                status_code=409, detail="Recording changed. Refresh the viewer."
            ) from exc
    return summary


@router.get("/runs/{run_id}/search")
def get_search(
    request: Request,
    run_id: str,
    q: str = Query(default="", max_length=500),
    operation: list[str] | None = Query(default=None),
    status: list[str] | None = Query(default=None),
    model: str = Query(default="", max_length=200),
    tool: str = Query(default="", max_length=200),
    name: str = Query(default="", max_length=200),
    min_duration_ms: float | None = Query(default=None, ge=0),
    max_duration_ms: float | None = Query(default=None, ge=0),
    min_cost_usd: float | None = Query(default=None, ge=0),
    min_tokens: int | None = Query(default=None, ge=0),
    errors_only: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, object]:
    """Full-text and facet search inside one run."""
    entry = _index(request, run_id)
    trace = entry.file_order()
    query = SpanQuery(
        text=q,
        operations=tuple(operation or []),
        statuses=tuple(status or []),
        model=model,
        tool=tool,
        name=name,
        min_duration_ms=min_duration_ms,
        max_duration_ms=max_duration_ms,
        min_cost_usd=min_cost_usd,
        min_tokens=min_tokens,
        errors_only=errors_only,
        limit=limit,
    )
    if not entry.index.compact or not q.strip():
        return search_spans(trace, query).to_dict()
    try:
        records = _store(request).iter_records(entry, trace.spans)
        return search_spans(trace, query, records=records).to_dict()
    except (ValueError, OSError) as exc:
        raise HTTPException(
            status_code=409, detail="Recording changed. Refresh the viewer."
        ) from exc


@router.post("/runs/{run_id}/spans/{span_id}/note")
def add_note(request: Request, run_id: str, span_id: str, note: NoteIn) -> dict[str, object]:
    store = _store(request)
    try:
        found = store.append_note(
            run_id,
            span_id,
            {
                "text": note.text,
                "created_at": datetime.now(tz=timezone.utc).isoformat(),
            },
        )
    except AmbiguousRunError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail="Could not save note. Check the trace and retry."
        ) from exc
    if not found:
        raise HTTPException(status_code=404, detail=f"span not found: {span_id}")
    return {"ok": True}


def _build_timeline(trace: TraceRun) -> dict[str, object]:
    spans = sorted(trace.spans, key=lambda s: s.start_time_ns)
    if not spans:
        return {"total_duration_ms": 0.0, "lanes": []}
    start_ns = spans[0].start_time_ns
    total_ns = max(s.effective_end_ns for s in spans) - start_ns
    total_ms = max(total_ns / 1e6, 1e-6)
    self_times = self_durations(trace)
    lanes: list[list[dict[str, Any]]] = []
    busy: list[tuple[int, int]] = []
    free: list[int] = []
    for span in spans:
        x_ms = (span.start_time_ns - start_ns) / 1e6
        duration_ms = (span.effective_end_ns - span.start_time_ns) / 1e6
        self_ms = self_times.get(span.span_id, duration_ms)
        entry = {
            "span_id": span.span_id,
            "name": span.name,
            "operation": span.operation,
            "status": span.status,
            "parent_span_id": span.parent_span_id,
            "x_start_ms": round(x_ms, 3),
            "x_start_pct": round(x_ms / total_ms * 100, 4),
            "duration_ms": round(duration_ms, 3),
            "self_ms": round(self_ms, 3),
            "self_pct": round(min(self_ms / duration_ms, 1.0), 4) if duration_ms else 0.0,
            "width_pct": round(duration_ms / total_ms * 100, 3),
            "color": COLORS.get(span.operation, COLORS["unknown"]),
            "cost_usd": span.cost_usd,
            "input_tokens": span.input_tokens,
            "output_tokens": span.output_tokens,
        }
        # Compare exact intervals before rounding for display. Reuse the first
        # available row without scanning every parallel call on every step.
        while busy and busy[0][0] <= span.start_time_ns:
            heappush(free, heappop(busy)[1])
        lane = heappop(free) if free else len(lanes)
        if lane == len(lanes):
            lanes.append([])
        lanes[lane].append(entry)
        heappush(busy, (span.effective_end_ns, lane))
    return {
        "total_duration_ms": round(total_ns / 1e6, 3),
        "lanes": [{"lane_index": i, "spans": row} for i, row in enumerate(lanes)],
    }


def _build_cost(trace: TraceRun) -> dict[str, object]:
    by_model: dict[str, dict[str, Any]] = {}
    by_operation: dict[str, dict[str, Any]] = {}
    by_tool: dict[str, dict[str, Any]] = {}
    total_usd = 0.0
    total_tokens_in = 0
    total_tokens_out = 0
    unavailable_spans = 0
    for span in trace.spans:
        attrs = span.attributes
        model = str(
            attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model") or "unknown"
        )
        tokens_in = span.input_tokens or 0
        tokens_out = span.output_tokens or 0
        usd = span.cost_usd
        total_usd += usd
        total_tokens_in += tokens_in
        total_tokens_out += tokens_out
        if span.is_unpriced_model_call:
            unavailable_spans += 1
        if model != "unknown" or tokens_in or tokens_out:
            m = by_model.setdefault(
                model, {"model": model, "usd": 0.0, "tokens_in": 0, "tokens_out": 0}
            )
            m["usd"] += usd
            m["tokens_in"] += tokens_in
            m["tokens_out"] += tokens_out
        op = by_operation.setdefault(
            span.operation,
            {"op": span.operation, "usd": 0.0, "count": 0, "tokens_in": 0, "tokens_out": 0},
        )
        op["usd"] += usd
        op["count"] += 1
        op["tokens_in"] += tokens_in
        op["tokens_out"] += tokens_out
        tool = attrs.get("gen_ai.tool.name")
        if tool:
            t = by_tool.setdefault(str(tool), {"tool": str(tool), "count": 0, "usd": 0.0})
            t["count"] += 1
            t["usd"] += usd
    for groups in (by_model, by_operation, by_tool):
        for row in groups.values():
            row["usd"] = round(row["usd"], USD_PRECISION)
    return {
        "total_usd": round(total_usd, USD_PRECISION),
        "total_tokens_in": total_tokens_in,
        "total_tokens_out": total_tokens_out,
        "unavailable_spans": unavailable_spans,
        "by_model": sorted(by_model.values(), key=lambda d: -d["usd"]),
        "by_operation": sorted(by_operation.values(), key=lambda d: -d["usd"]),
        "by_tool": sorted(by_tool.values(), key=lambda d: -d["count"]),
    }
