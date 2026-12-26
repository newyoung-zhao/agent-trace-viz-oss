"""LangGraph adapter built on native callback propagation.

LangGraph already emits timed chain callbacks for the graph and each node.
This adapter attaches :class:`TraceCollector` once at the graph boundary and
normalizes both legacy stream chunks and the unified v2 stream format.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from agent_trace_viz.collectors.base import BaseCollector
from agent_trace_viz.collectors.langchain import TraceCollector


class LangGraphCollector(BaseCollector):
    def __init__(
        self,
        output: str | Path,
        run_id: str | None = None,
        *,
        capture_content: bool = True,
        max_content_length: int = 100_000,
        content_processor: Callable[[Any], Any] | None = None,
    ):
        super().__init__(output, run_id, max_content_length=max_content_length)
        self._trace_collector = TraceCollector(
            output=self.output,
            run_id=self.run_id,
            capture_content=capture_content,
            max_content_length=max_content_length,
            content_processor=content_processor,
        )

    @property
    def callbacks(self) -> list[TraceCollector]:
        return [self._trace_collector]

    def _config(self, config: Mapping[str, Any] | None) -> dict[str, Any]:
        configured = dict(config or {})
        existing = configured.get("callbacks")
        if existing is None:
            callbacks: list[Any] = []
        elif isinstance(existing, Sequence) and not isinstance(existing, (str, bytes)):
            callbacks = list(existing)
        else:
            callbacks = list(getattr(existing, "handlers", []))
        if self._trace_collector not in callbacks:
            callbacks.append(self._trace_collector)
        configured["callbacks"] = callbacks
        return configured

    @staticmethod
    def _updates(chunk: Any) -> Mapping[str, Any] | None:
        """Extract an updates payload from LangGraph v1 or v2 chunks."""
        if isinstance(chunk, Mapping):
            if chunk.get("type") == "updates" and isinstance(chunk.get("data"), Mapping):
                return cast(Mapping[str, Any], chunk["data"])
            if "type" not in chunk:
                return chunk
            return None
        if isinstance(chunk, tuple) and len(chunk) == 2:
            discriminator, payload = chunk
            if discriminator == "updates" and isinstance(payload, Mapping):
                return payload
            if isinstance(discriminator, tuple) and isinstance(payload, Mapping):
                return payload
        return None

    def _record_updates(self, chunks: Iterator[Any]) -> dict[str, list[Any]]:
        node_outputs: dict[str, list[Any]] = {}
        for chunk in chunks:
            updates = self._updates(chunk)
            if not updates:
                continue
            for node, value in updates.items():
                node_outputs.setdefault(str(node), []).append(value)
        return node_outputs

    def collect(
        self,
        graph: Any,
        inputs: Mapping[str, Any],
        config: Mapping[str, Any] | None = None,
        stream_mode: str | Sequence[str] = "updates",
        **stream_kwargs: Any,
    ) -> dict[str, list[Any]]:
        """Run a graph synchronously and return updates grouped by node."""
        try:
            chunks = graph.stream(
                dict(inputs),
                config=self._config(config),
                stream_mode=stream_mode,
                **stream_kwargs,
            )
            return self._record_updates(iter(chunks))
        finally:
            self._trace_collector.close_incomplete()

    async def acollect(
        self,
        graph: Any,
        inputs: Mapping[str, Any],
        config: Mapping[str, Any] | None = None,
        stream_mode: str | Sequence[str] = "updates",
        **stream_kwargs: Any,
    ) -> dict[str, list[Any]]:
        """Run a graph asynchronously and return updates grouped by node."""
        node_outputs: dict[str, list[Any]] = {}
        try:
            chunks: AsyncIterator[Any] = graph.astream(
                dict(inputs),
                config=self._config(config),
                stream_mode=stream_mode,
                **stream_kwargs,
            )
            async for chunk in chunks:
                updates = self._updates(chunk)
                if not updates:
                    continue
                for node, value in updates.items():
                    node_outputs.setdefault(str(node), []).append(value)
            return node_outputs
        finally:
            self._trace_collector.close_incomplete()

    def invoke(
        self,
        graph: Any,
        inputs: Mapping[str, Any],
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Invoke a graph while recording native graph/node callbacks."""
        try:
            return graph.invoke(dict(inputs), config=self._config(config), **kwargs)
        finally:
            self._trace_collector.close_incomplete()
