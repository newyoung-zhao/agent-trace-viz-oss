"""Live tail: stream spans from a trace file while the agent is still running.

The collector appends one JSON object per line, so a growing file can be tailed
without any extra protocol. This endpoint turns that into server-sent events,
which lets the viewer follow a run that has not finished yet.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from agent_trace_viz.parser.models import Span
from agent_trace_viz.server.routes.runs import _store

router = APIRouter(prefix="/api", tags=["live"])

POLL_SECONDS = 0.4
KEEPALIVE_SECONDS = 15.0
MAX_STREAM_SECONDS = 1800.0
MAX_EVENT_BYTES = 2_000_000


def _sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


def _count_records(path: Path) -> tuple[int, int]:
    """Best-effort count of valid spans and distinct runs in a growing file."""
    complete = 0
    run_ids: set[str] = set()
    try:
        with path.open("rb") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = Span.model_validate_json(line)
                except ValueError:
                    continue
                complete += 1
                run_ids.add(record.run_id)
    except OSError:
        return 0, 0
    return complete, len(run_ids)


@router.get("/live/files")
def live_files(request: Request) -> dict[str, object]:
    """List trace files that can be tailed, including files still being written."""
    store = _store(request)
    files: list[dict[str, object]] = []
    for path in store.run_files():
        try:
            info = store.trace_stat(path)
        except OSError:
            continue
        records, run_ids = _count_records(path)
        files.append(
            {
                "file": path.name,
                "size_bytes": info.st_size,
                "modified_ns": info.st_mtime_ns,
                "records": records,
                "run_ids": run_ids,
            }
        )
    return {"files": files}


@router.get("/live/stream")
def live_stream(
    request: Request,
    file: str = Query(..., min_length=1, max_length=255),
    tail: bool = Query(True, description="start from the end instead of replaying the file"),
) -> StreamingResponse:
    """Stream ``file`` as span events until the client disconnects."""
    if file != Path(file).name or "\x00" in file:
        raise HTTPException(status_code=400, detail="invalid file name")
    store = _store(request)
    path = store.directory / file
    try:
        initial = store.trace_stat(path)
    except OSError as exc:
        raise HTTPException(status_code=404, detail="trace file not found") from exc

    def events() -> Iterator[str]:
        offset = initial.st_size if tail else 0
        inode = initial.st_ino
        last_send = time.monotonic()
        deadline = last_send + MAX_STREAM_SECONDS
        pending = b""
        yield _sse("open", {"file": path.name, "tail": tail})
        last_send = time.monotonic()
        while time.monotonic() < deadline:
            try:
                info = store.trace_stat(path)
            except OSError:
                yield _sse("error", {"message": "trace file is no longer readable"})
                return
            size = info.st_size
            if info.st_ino != inode or size < offset:
                inode = info.st_ino
                offset = 0
                pending = b""
                yield _sse("reset", {"file": path.name})
                last_send = time.monotonic()
            if size > offset:
                chunk_size = min(size - offset, MAX_EVENT_BYTES)
                # File offsets are bytes. Keep partial UTF-8 sequences intact
                # until the complete JSONL record arrives.
                try:
                    with path.open("rb") as handle:
                        handle.seek(offset)
                        chunk = handle.read(chunk_size)
                except OSError:
                    yield _sse("error", {"message": "trace file is no longer readable"})
                    return
                offset += len(chunk)
                lines = (pending + chunk).split(b"\n")
                pending = lines.pop()
                records: list[Any] = []
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = Span.model_validate_json(line)
                        records.append(record.model_dump(mode="json", exclude_unset=True))
                    except ValueError:
                        continue
                if records:
                    # The next lookup checks the file stamp. Retain the previous
                    # snapshot so a complete append can extend its index.
                    yield _sse("spans", {"spans": records, "file": path.name})
                    last_send = time.monotonic()
                if chunk and offset < size:
                    continue
            if time.monotonic() - last_send >= KEEPALIVE_SECONDS:
                yield ": keep-alive\n\n"
                last_send = time.monotonic()
            time.sleep(POLL_SECONDS)
        yield _sse("end", {"file": path.name, "reason": "stream time limit reached"})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
