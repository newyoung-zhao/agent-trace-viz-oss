"""Compare snapshots, with bounded paging for the viewer and a full export for clients."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import TypeAdapter

from agent_trace_viz.diff.aligner import DiffPair, align_runs, build_span_index
from agent_trace_viz.diff.indexed import IndexedDiff
from agent_trace_viz.server.routes.runs import _full_span, _index, _records, _store
from agent_trace_viz.server.store import IndexedRun, TraceStore

router = APIRouter(prefix="/api", tags=["diff"])
_JSON = TypeAdapter(dict[str, Any])
_PAIRS = TypeAdapter(list[DiffPair])


def _page(
    request: Request,
    left: IndexedRun,
    right: IndexedRun,
    result: IndexedDiff,
    offset: int,
    limit: int,
    changed_only: bool,
) -> dict[str, Any]:
    """Slice the combined ordering: aligned pairs, left-only steps, right-only steps."""
    aligned = result.aligned_pairs
    changed = result.changed_indices
    a, b = result.only_in_a, result.only_in_b
    n = len(changed) if changed_only else len(aligned)
    stop = offset + limit
    pairs = [aligned[i] for i in changed[offset:stop]] if changed_only else aligned[offset:stop]
    only_a = a[max(0, offset - n) : max(0, stop - n)]
    only_b = b[max(0, offset - n - len(a)) : max(0, stop - n - len(a))]
    replay = aligned[result.replay_index] if result.replay_index is not None else None

    def records(entry: IndexedRun, ids: list[str]) -> dict[str, Any]:
        headers = [entry.by_id[sid] for sid in dict.fromkeys(ids)]
        return {s.span_id: _full_span(s) for s in _records(request, entry, headers)}

    visible = pairs + [replay] if replay else pairs
    return {
        "run_a": result.run_a,
        "run_b": result.run_b,
        "duration_ms_a": left.trace.total_duration_ms,
        "duration_ms_b": right.trace.total_duration_ms,
        "metrics_a": left.metrics,
        "metrics_b": right.metrics,
        "counts": {
            "aligned": len(aligned),
            "changed": len(changed),
            "only_in_a": len(a),
            "only_in_b": len(b),
        },
        "total": n + len(a) + len(b),
        "offset": offset,
        "limit": limit,
        "changed_only": changed_only,
        "aligned_pairs": pairs,
        "only_in_a": only_a,
        "only_in_b": only_b,
        "replay_pair": replay,
        "spans_a": records(left, [p.a_span_id for p in visible] + only_a),
        "spans_b": records(right, [p.b_span_id for p in visible] + only_b),
    }


def _full_response(
    store: TraceStore, left: IndexedRun, right: IndexedRun, result: IndexedDiff
) -> Iterator[bytes]:
    """Keep the original JSON contract without building two full span maps in memory."""
    head = {
        "run_a": result.run_a,
        "run_b": result.run_b,
        "duration_ms_a": left.trace.total_duration_ms,
        "duration_ms_b": right.trace.total_duration_ms,
        "only_in_a": result.only_in_a,
        "only_in_b": result.only_in_b,
    }
    yield _JSON.dump_json(head)[:-1] + b',"aligned_pairs":['
    pairs = result.aligned_pairs
    for start in range(0, len(pairs), 512):
        block = _PAIRS.dump_json(pairs[start : start + 512])
        yield (b"," if start else b"") + block[1:-1]
    yield b"]"
    for side, entry in ((b"a", left), (b"b", right)):
        yield b',"spans_' + side + b'":{'
        spans = entry.file_order().spans
        for start in range(0, len(spans), 100):
            chunk = store.read_records(entry, spans[start : start + 100])
            block = _JSON.dump_json({s.span_id: _full_span(s) for s in chunk})
            yield (b"," if start else b"") + block[1:-1]
        yield b"}"
    yield b"}"


@router.get("/diff", response_model=None)
def get_diff(
    request: Request,
    a: str,
    b: str,
    offset: int = Query(default=0, ge=0),
    limit: int | None = Query(default=None, ge=1, le=100),
    changed_only: bool = False,
) -> dict[str, object] | Response:
    """Pass a limit for a viewer page. With no paging parameters return the full diff."""
    if a == b:
        raise HTTPException(status_code=400, detail="diff needs two different runs")
    left, right = _index(request, a), _index(request, b)
    paged = limit is not None or changed_only or offset > 0
    if paged or left.index.compact or right.index.compact:
        store = _store(request)
        try:
            comparison = store.compare(left, right)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, "Recording changed. Refresh the comparison.") from exc
        if paged:
            page = _page(request, left, right, comparison, offset, limit or 50, changed_only)
            return Response(_JSON.dump_json(page), media_type="application/json")
        return StreamingResponse(
            _full_response(store, left, right, comparison), media_type="application/json"
        )
    trace_a, trace_b = left.trace, right.trace
    result = align_runs(trace_a, trace_b)
    return {
        "run_a": result.run_a,
        "run_b": result.run_b,
        "duration_ms_a": trace_a.total_duration_ms,
        "duration_ms_b": trace_b.total_duration_ms,
        "aligned_pairs": [p.model_dump(mode="json") for p in result.aligned_pairs],
        "only_in_a": result.only_in_a,
        "only_in_b": result.only_in_b,
        "spans_a": build_span_index(trace_a),
        "spans_b": build_span_index(trace_b),
    }
