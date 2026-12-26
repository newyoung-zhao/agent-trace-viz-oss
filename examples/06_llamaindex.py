"""Capture a local LlamaIndex query using its real callback manager and mock model."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, help="new JSONL file for this recording")
    parser.add_argument(
        "--no-content", action="store_true", help="omit prompt and response content"
    )
    args = parser.parse_args()
    try:
        from llama_index.core.callbacks import CallbackManager, CBEventType, EventPayload
        from llama_index.core.llms import ChatMessage, ChatResponse, MessageRole, MockLLM
        from llama_index.core.llms.callbacks import llm_chat_callback
        from llama_index.core.tools import FunctionTool
    except ModuleNotFoundError as exc:
        if exc.name not in {"llama_index", "llama_index.core"}:
            raise
        print('Skipping LlamaIndex example. Install it with python -m pip install ".[llamaindex]"')
        return

    from agent_trace_viz.collectors.llamaindex import LlamaIndexCollector

    output = (
        args.output or Path(__file__).parent / "traces" / f"06_llamaindex_{uuid4().hex[:8]}.jsonl"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.touch(exist_ok=False, mode=0o600)
    except FileExistsError:
        parser.error("Choose a new --output file for each recording.")
    collector = LlamaIndexCollector(output, capture_content=not args.no_content)
    callbacks = CallbackManager([collector])

    class WeatherModel(MockLLM):
        model: str = "offline-weather"

        @llm_chat_callback()
        def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
            # These counts are synthetic. The local model has no billing rate.
            return ChatResponse(
                message=ChatMessage(role=MessageRole.ASSISTANT, content="Pack a raincoat."),
                raw={"usage": {"prompt_tokens": 24, "completion_tokens": 5}},
            )

    def forecast(city: str) -> str:
        """Return a synthetic forecast."""
        return f"Rain in {city}."

    tool = FunctionTool.from_defaults(fn=forecast)
    question = "What should I pack for a walk in Oslo?"
    inputs = {"city": "Oslo"}
    try:
        with (
            callbacks.as_trace("trip"),
            callbacks.event(CBEventType.QUERY, payload={EventPayload.QUERY_STR: question}),
        ):
            with callbacks.event(
                CBEventType.FUNCTION_CALL,
                payload={EventPayload.TOOL: tool.metadata, EventPayload.FUNCTION_CALL: inputs},
            ) as event:
                weather = tool.call(**inputs)
                event.on_end(payload={EventPayload.FUNCTION_OUTPUT: weather})
            llm = WeatherModel(callback_manager=callbacks, max_tokens=None)
            llm.chat(
                [
                    ChatMessage(role=MessageRole.SYSTEM, content=f"Forecast: {weather.content}"),
                    ChatMessage(role=MessageRole.USER, content=question),
                ]
            )
    finally:
        collector.close_incomplete()
    print(f"Offline LlamaIndex example with synthetic usage. Open with agent-trace-viz {output}")


if __name__ == "__main__":
    main()
