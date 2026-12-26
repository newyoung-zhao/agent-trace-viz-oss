"""Exercise the live verification script offline, with native callback propagation."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langchain_core")

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

# The pytest console entry point does not put the sdist root on sys.path.
# Restrict the import path change to loading this source-only script.
with pytest.MonkeyPatch.context() as paths:
    root = Path(__file__).resolve().parents[2]
    paths.syspath_prepend(str(root))
    paths.syspath_prepend(str(root / "scripts"))
    import verify_real_api as checks


class OfflineModel(BaseChatModel):
    """One usage pair across multiple responses exposes ambiguous matching."""

    fault: str = ""

    @property
    def _llm_type(self) -> str:
        return "offline"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self.bind(with_tools=True)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = AIMessage(
            content=str(messages[-1].content),
            usage_metadata={"input_tokens": 8, "output_tokens": 3, "total_tokens": 11},
            response_metadata={"model_name": "offline", "finish_reason": "stop"},
        )
        if kwargs.get("with_tools") and not isinstance(messages[-1], ToolMessage):
            reply.tool_calls = [{"name": "get_weather", "args": {"city": "Beijing"}, "id": "c1"}]
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def batch(self, inputs: list[str], config: Any = None, **kwargs: Any) -> list[Any]:
        # Force reverse completion order and optionally shuffle returned replies.
        results = [self.invoke(item, config=config) for item in reversed(inputs)]
        return results if self.fault == "swapped" else results[::-1]

    def _stream(self, messages: list[BaseMessage], **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        usage = {"input_tokens": 8, "output_tokens": 3, "total_tokens": 11}
        yield ChatGenerationChunk(message=AIMessageChunk(content="local"))
        if self.fault == "duplicate":
            yield ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=usage))
        yield ChatGenerationChunk(message=AIMessageChunk(content=" trace"))
        if self.fault != "missing":
            yield ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=usage))


@pytest.mark.parametrize("scenario", sorted(set(checks.SCENARIOS) - checks.LOCAL_SCENARIOS))
def test_live_checks_with_offline_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    if scenario == "langgraph":
        pytest.importorskip("langgraph")
    monkeypatch.setattr(checks, "build_model", lambda **kwargs: OfflineModel())
    trace = checks.SCENARIOS[scenario](tmp_path)
    assert sum(s.operation == "chat" for s in trace.spans) == {"batch": 3, "tool_loop": 2}.get(
        scenario, 1
    )


@pytest.mark.parametrize("scenario,fault", [("batch", "swapped"), ("stream", "duplicate")])
def test_corrupt_batch_or_double_counted_stream_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str, fault: str
) -> None:
    monkeypatch.setattr(checks, "build_model", lambda **kwargs: OfflineModel(fault=fault))
    with pytest.raises(AssertionError):
        checks.SCENARIOS[scenario](tmp_path)


def test_stream_without_usage_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checks, "build_model", lambda **kwargs: OfflineModel(fault="missing"))
    with pytest.raises(checks.MissingUsage):
        checks.scenario_stream(tmp_path)


@pytest.mark.parametrize("field", ["arguments", "result"])
def test_tool_measurement_detects_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    monkeypatch.setattr(checks, "build_model", lambda **kwargs: OfflineModel())
    tool = checks.scenario_tool_loop(tmp_path).spans[1]
    args = dict(tool.events[0].body)
    result = tool.events[1].body["content"]
    if field == "arguments":
        tool.events[0].body["city"] = "Paris"
    else:
        tool.events[1].body["content"] = "changed"
    with pytest.raises(AssertionError):
        checks._assert_tool_result(tool, args, result)


def test_local_scenarios_need_no_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify", "--output-dir", str(tmp_path), "--scenario", "retriever", "--scenario", "error"],
    )
    assert checks.main() == 0
    assert "live=0 local=2" in capsys.readouterr().out


def test_cli_does_not_echo_provider_output_or_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    private = "private request details"

    def fail(_: Path) -> None:
        print(private)
        print(private, file=sys.stderr)
        logging.getLogger(__name__).error(private)
        raise RuntimeError(private)

    monkeypatch.setitem(checks.SCENARIOS, "error", fail)
    monkeypatch.setattr(
        sys, "argv", ["verify", "--output-dir", str(tmp_path), "--scenario", "error"]
    )
    assert checks.main() == 1
    result = capsys.readouterr()
    assert "FAIL error" in result.err
    assert private not in result.out + result.err
