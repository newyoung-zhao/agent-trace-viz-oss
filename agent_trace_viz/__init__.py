"""agent-trace-viz: local debugger for LLM agents."""

from __future__ import annotations

from types import TracebackType
from typing import Any

from agent_trace_viz.collectors.manual import ManualCollector, ManualSpan

__version__ = "0.3.0"

__all__ = ["ManualCollector", "TraceCollector", "__version__", "launch", "trace_run"]


def __getattr__(name: str) -> Any:
    # Lazy import so the base package never requires the optional langchain-core.
    if name == "TraceCollector":
        from agent_trace_viz.collectors.langchain import TraceCollector

        return TraceCollector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _TraceRunContext:
    """Context manager wrapping an invocation in a root ``invoke_agent`` span."""

    def __init__(self, collector: ManualCollector, root: ManualSpan):
        self.collector = collector
        self._root = root

    def __enter__(self) -> ManualCollector:
        return self.collector

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if exc_type is not None:
            self._root.end(
                status="error",
                error={"type": exc_type.__name__, "message": str(exc_val)},
            )
        else:
            self._root.end(status="ok")


def trace_run(output: str, run_id: str | None = None) -> _TraceRunContext:
    """Context manager that records one root span around any invocation.

    Usage::

        with trace_run("./run.jsonl") as collector:
            with collector.span("chat", operation="chat", model="gpt-4o") as s:
                s.add_message("user", "hello")
    """
    collector = ManualCollector(output, run_id=run_id)
    root = ManualSpan(collector, name="run", operation="invoke_agent")
    collector.default_parent_span_id = root.span_id
    return _TraceRunContext(collector, root)


def launch(
    path: str,
    port: int = 3737,
    open_browser: bool = True,
    *,
    allow_deepseek: bool = False,
    lang: str | None = None,
) -> None:
    """Start the local web app for a trace file or a directory of traces."""
    import threading
    import time
    import webbrowser
    from pathlib import Path
    from urllib.parse import urlencode

    import uvicorn

    from agent_trace_viz.server.app import create_app

    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"trace path does not exist: {target}")
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if not target.is_file() and not target.is_dir():
        raise ValueError("expected a trace file or directory")
    app = create_app(trace_dir=target, allow_deepseek=allow_deepseek)
    params = (
        {"run": app.state.trace_store.index_file(target).trace.run_id} if target.is_file() else {}
    )
    if lang:
        if lang not in ("en", "zh-CN"):
            raise ValueError("expected en or zh-CN")
        params["lang"] = lang
    query = urlencode(params)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started or not thread.is_alive():
            break
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError(f"local viewer could not start on 127.0.0.1:{port}")
    url = f"http://127.0.0.1:{port}/" + (f"?{query}" if query else "")
    print(f"Viewer: {url}", flush=True)
    try:
        if open_browser:
            webbrowser.open(url)
        thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        thread.join(timeout=5)
