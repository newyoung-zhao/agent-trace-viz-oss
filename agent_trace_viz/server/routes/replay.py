"""Review and replay one model step without granting access to sibling files."""

from __future__ import annotations

import os
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from agent_trace_viz.parser.models import Span, TraceRun
from agent_trace_viz.replay import (
    Edit,
    Provider,
    ProviderError,
    ReplayError,
    preview,
    replay_indexed,
    revision,
)
from agent_trace_viz.server.routes.runs import _index, _record, _store
from agent_trace_viz.server.store import SnapshotChangedError

router = APIRouter(prefix="/api", tags=["replay"])


class ReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    run_id: str
    span_id: str
    provider: Provider
    revision: str = Field(pattern="^[a-f0-9]{64}$")
    edits: list[Edit] = Field(default_factory=list, max_length=128)


def _span(trace: TraceRun, span_id: str) -> Span:
    for span in trace.spans:
        if span.span_id == span_id:
            return span
    raise HTTPException(status_code=404, detail="Step not found")


def _live(request: Request) -> bool:
    return bool(request.app.state.allow_deepseek and os.getenv("DEEPSEEK_API_KEY", "").strip())


@router.get("/replay")
def review_step(request: Request, run_id: str, span_id: str) -> dict[str, object]:
    """Inspect the exact conversation available for a single replay."""
    return preview(_record(request, _index(request, run_id), span_id), live=_live(request))


@router.post("/replay")
def replay_step(request: Request, body: ReplayRequest) -> dict[str, object]:
    """Write a local replay without executing tools or changing the source."""
    if body.provider == "deepseek" and not _live(request):
        raise HTTPException(status_code=403, detail="DeepSeek replay disabled")
    entry = _index(request, body.run_id)
    span = _record(request, entry, body.span_id)
    if body.revision != revision(span):
        raise HTTPException(status_code=409, detail="Review the updated step first")
    store = _store(request)
    run_id = f"replay_{uuid4().hex}"
    target = store.directory / f"{run_id}.jsonl"
    if store.directory.is_symlink():
        raise HTTPException(status_code=403, detail="Invalid replay directory")
    lock = request.app.state.replay_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Another replay is in progress")
    try:
        replay_indexed(
            entry.path,
            entry.index,
            span,
            body.edits,
            body.provider,
            target,
            run_id=run_id,
            verify=lambda: store.verify_snapshot(entry),
        )
        replay = store.register_replay(target, run_id)
    except SnapshotChangedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except ReplayError as exc:
        status = 409 if str(exc) == "trace_changed" else 422
        raise HTTPException(status_code=status, detail=str(exc)) from None
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None
    except (OSError, ValueError):
        # An indexed read may fail before the final snapshot check.
        try:
            store.verify_snapshot(entry)
        except SnapshotChangedError as changed:
            raise HTTPException(status_code=409, detail=str(changed)) from None
        raise HTTPException(status_code=500, detail="Could not save the local replay") from None
    finally:
        lock.release()
    return {
        "run_id": run_id,
        "span_id": span.span_id,
        "source_run_id": entry.trace.run_id,
        "source_span_id": span.span_id,
        "provider": body.provider,
        "model": _span(replay, span.span_id).model,
    }
