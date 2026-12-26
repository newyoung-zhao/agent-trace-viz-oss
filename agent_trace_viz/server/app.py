"""FastAPI application factory."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import RequestResponseEndpoint
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agent_trace_viz import __version__
from agent_trace_viz.server.routes import diff as diff_routes
from agent_trace_viz.server.routes import export as export_routes
from agent_trace_viz.server.routes import live as live_routes
from agent_trace_viz.server.routes import replay as replay_routes
from agent_trace_viz.server.routes import runs
from agent_trace_viz.server.routes import trends as trend_routes
from agent_trace_viz.server.store import TraceStore


def _api_reference(app: FastAPI) -> HTMLResponse:
    """Render the installed API schema locally without a CDN or JavaScript."""
    schema = app.openapi()
    sections = []
    for path, methods in schema["paths"].items():
        for method, operation in methods.items():
            sections.append(
                f"<details><summary><b>{escape(method.upper())}</b> "
                f"<code>{escape(path)}</code> · {escape(operation['summary'])}</summary>"
                f"<pre>{escape(json.dumps(operation, indent=2))}</pre></details>"
            )
    return HTMLResponse(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>agent-trace-viz · Local API</title>
<style>
:root {{color-scheme:light dark}}
body {{max-width:64rem;margin:auto;padding:1.5rem;font:1rem/1.6 system-ui}}
details {{border-top:1px solid #8886;padding:.8rem 0;overflow-wrap:anywhere}}
summary {{cursor:pointer}} b {{display:inline-block;min-width:3rem}} pre {{overflow:auto}}
</style></head><body>
<h1>agent-trace-viz · Local API</h1>
<p>Version {escape(app.version)} · <a href="/api/openapi.json">Full OpenAPI schema</a>
 · <a href="/">Trace viewer</a></p>
{"".join(sections)}
</body></html>""")


def create_app(trace_dir: str | Path | None = None, *, allow_deepseek: bool = False) -> FastAPI:
    """Serve a directory of traces or only the explicitly selected trace file."""
    app = FastAPI(
        title="agent-trace-viz",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    store = TraceStore(trace_dir or Path.cwd())
    app.state.trace_dir = store.directory
    app.state.trace_store = store
    app.state.exports = {}
    app.state.export_lock = Lock()
    app.state.allow_deepseek = allow_deepseek
    app.state.replay_lock = Lock()

    @app.exception_handler(RequestValidationError)
    async def invalid_body(request: Request, exc: RequestValidationError) -> JSONResponse:
        if request.url.path == "/api/replay":
            # FastAPI's standard diagnostics echo the rejected input.
            return JSONResponse({"detail": "Invalid replay request"}, status_code=422)
        return await request_validation_exception_handler(request, exc)

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost", "testserver"],
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next: RequestResponseEndpoint) -> Response:
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and origin != str(request.base_url).rstrip("/"):
            response: Response = JSONResponse(
                {"detail": "Cross-origin write denied"}, status_code=403
            )
        else:
            response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.include_router(runs.router)
    app.include_router(trend_routes.router)
    app.include_router(replay_routes.router)
    app.include_router(diff_routes.router)
    app.include_router(export_routes.router)
    app.include_router(live_routes.router)

    @app.get("/api/docs", include_in_schema=False)
    def api_reference() -> HTMLResponse:
        return _api_reference(app)

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    else:

        @app.get("/")
        def index() -> JSONResponse:
            return JSONResponse(
                {
                    "status": "ok",
                    "message": "agent-trace-viz API is running; frontend static assets not built yet",
                    "docs": "/api/docs",
                }
            )

    return app
