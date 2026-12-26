"""Read aggregate metrics through the viewer's existing trace-file boundary."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from agent_trace_viz.parser.trends import RunTrends, build_trends_from_rows
from agent_trace_viz.server.routes.runs import _store

router = APIRouter(prefix="/api", tags=["runs"])


@router.get("/trends")
def trends(
    request: Request,
    limit: int = Query(default=20, ge=2, le=100),
    query: str | None = Query(default=None, max_length=200),
) -> RunTrends:
    """Return the latest eligible recordings in chronological order."""
    return build_trends_from_rows(_store(request).trend_rows(), limit=limit, query=query)
