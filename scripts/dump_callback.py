"""Field-confirmation spike: dump raw LangChain callback payloads to JSON.

Run against YOUR pinned langchain-core / langchain-openai versions and read the
output before freezing schema v0.1. Do not guess field names from memory.

Usage:
    OPENAI_API_KEY=... python scripts/dump_callback.py     # real ChatOpenAI
    python scripts/dump_callback.py --mock                 # offline fake models
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.outputs import LLMResult
from langchain_core.tools import tool


def _conv(o):
    if hasattr(o, "model_dump"):
        try:
            return o.model_dump(mode="json")
        except Exception:
            return repr(o)
    if hasattr(o, "dict"):
        return o.dict()
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return repr(o)


class DumpHandler(BaseCallbackHandler):
    def _dump(self, kind: str, obj):
        Path(f"dump_{kind}.json").write_text(
            json.dumps(obj, default=_conv, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self._dump(
            "chat_model_start", {"serialized": serialized, "messages": messages, "kwargs": kwargs}
        )

    def on_llm_start(self, serialized, prompts, **kwargs):
        self._dump("llm_start", {"serialized": serialized, "prompts": prompts, "kwargs": kwargs})

    def on_llm_end(self, response: LLMResult, **kwargs):
        self._dump("llm_end", response.model_dump(mode="json"))

    def on_tool_start(self, serialized, input_str, *, inputs=None, **kwargs):
        self._dump(
            "tool_start",
            {"serialized": serialized, "input_str": input_str, "inputs": inputs, "kwargs": kwargs},
        )

    def on_tool_end(self, output, **kwargs):
        self._dump("tool_end", {"output": output, "kwargs": kwargs})

    def on_chain_start(self, serialized, inputs, **kwargs):
        self._dump("chain_start", {"serialized": serialized, "inputs": inputs, "kwargs": kwargs})

    def on_chain_end(self, outputs, **kwargs):
        self._dump("chain_end", {"outputs": outputs, "kwargs": kwargs})

    def on_agent_action(self, action, **kwargs):
        self._dump("agent_action", {"action": action, "kwargs": kwargs})

    def on_agent_finish(self, finish, **kwargs):
        self._dump("agent_finish", {"finish": finish, "kwargs": kwargs})


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    return f'{{"city": "{city}", "temp": 12, "desc": "晴"}}'


def _run_mock():
    """Offline spike: same callback signatures, fake model payloads."""
    llm = FakeListChatModel(
        responses=[
            'I will check the weather first.\n{"tool_calls": []}',
            "北京今天 12°C，晴。",
        ]
    )
    handler = DumpHandler()
    llm.invoke("帮我查一下北京今天的天气", config={"callbacks": [handler]})
    chain = llm | (lambda x: str(x))
    chain.invoke("hello", config={"callbacks": [handler]})
    get_weather.invoke({"city": "北京"}, config={"callbacks": [handler]})
    print(
        "Wrote dump_chat_model_start.json / dump_llm_end.json / dump_tool_start.json / "
        "dump_tool_end.json / dump_chain_start.json / dump_chain_end.json (mock mode)"
    )


def _run_real():
    """Real spike against ChatOpenAI (requires OPENAI_API_KEY)."""
    from langchain_openai import ChatOpenAI

    kwargs: dict = {"model": os.environ.get("ATV_MODEL", "gpt-4o-mini"), "temperature": 0}
    if os.environ.get("OPENAI_BASE_URL"):
        kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]
    llm = ChatOpenAI(**kwargs)
    llm_with_tools = llm.bind_tools([get_weather])
    handler = DumpHandler()
    llm_with_tools.invoke("帮我查一下北京今天的天气", config={"callbacks": [handler]})
    print(
        "Wrote dump_chat_model_start.json / dump_llm_end.json / dump_tool_start.json / "
        "dump_tool_end.json (real mode)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="offline fake-model dump (no API key)")
    args = parser.parse_args()
    if args.mock:
        _run_mock()
    else:
        _run_real()
