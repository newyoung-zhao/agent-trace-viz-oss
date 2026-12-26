"""Single-step replays with synthetic messages and a fully offline transport."""

from __future__ import annotations

import http.client
import json
import os
import ssl
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from agent_trace_viz import replay
from agent_trace_viz.diff import align_runs
from agent_trace_viz.parser.cost import PricingTable
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.parser.models import Span, SpanEvent, TraceRun
from agent_trace_viz.replay import Edit, ProviderError, ReplayError, preview, replay_trace


@pytest.fixture(autouse=True)
def transport(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep both the network and the process environment outside the tests."""
    env = {"DEEPSEEK_API_KEY": uuid4().hex}
    connection = Mock(environment=env)
    monkeypatch.setattr(http.client, "HTTPSConnection", connection)
    local_os = SimpleNamespace(environ=env, getenv=env.get, fsync=os.fsync, link=os.link)
    monkeypatch.setattr(replay, "os", local_os)
    return connection


def _message(role: str, content: object, **fields: object) -> SpanEvent:
    return SpanEvent(
        name=f"gen_ai.{role}.message",
        timestamp_ns=1,
        body={"role": role, "content": content, **fields},
    )


def _chat() -> Span:
    return Span(
        run_id="trip",
        span_id="forecast",
        parent_span_id="plan",
        name="forecast",
        operation="chat",
        status="ok",
        start_time_ns=1,
        attributes={"gen_ai.request.model": "old", "gen_ai.request.temperature": 7},
        atv={"input_message_count": 5, "notes": ["private note"]},
        events=[
            _message("system", "Keep it short."),
            _message("user", "How is Paris?"),
            _message(
                "assistant",
                None,
                tool_calls=[{"name": "weather", "args": {"days": 2}, "id": "private ID"}],
            ),
            _message("tool", {"forecast": "Cloudy"}),
            _message("user", ["And", {"type": "text", "text": "Rome?"}]),
            _message("assistant", "Old reply"),
        ],
    )


def _trace() -> TraceRun:
    parent = Span(
        run_id="trip",
        span_id="plan",
        name="plan",
        operation="chain",
        start_time_ns=0,
        atv={"notes": ["context only"]},
    )
    return TraceRun(run_id="trip", spans=[parent, _chat()])


def test_preview_keeps_history_and_excludes_the_generated_answer() -> None:
    span = _chat()
    view = preview(span, live=False)
    assert [p["id"] for p in view["providers"]] == ["demo"]
    assert [m["editable"] for m in view["messages"]] == [True, True, False, False, True]
    assert view["messages"][-1]["content"] == "And\nRome?"
    assert json.loads(view["messages"][2]["content"]) == [
        {"name": "weather", "arguments": {"days": 2}}
    ]
    assert "Old reply" not in str(view) and "private note" not in str(view)
    span.atv.clear()
    legacy = preview(span, live=True)
    assert legacy["messages"] == view["messages"]
    assert [p["id"] for p in legacy["providers"]] == ["demo", "deepseek"]
    span.events[1].body["content"] = "Updated"
    assert replay.revision(span) != legacy["revision"]


@pytest.mark.parametrize(
    "metadata,reason",
    [
        ({"content_capture": "disabled"}, "content_disabled"),
        ({"batched": True}, "multiple_prompts"),
        ({"input_message_count": True}, "unsupported_messages"),
        ({"input_message_count": 99}, "unsupported_messages"),
        ({"input_message_count": 4}, "multiple_prompts"),
    ],
)
def test_disabled_preview_exposes_no_messages(metadata: dict[str, object], reason: str) -> None:
    span = _chat()
    span.atv.update(metadata)
    view = preview(span, live=True)
    assert view["disabled_reason"] == reason
    assert view["messages"] == view["providers"] == view["tool_names"] == []
    with pytest.raises(ReplayError, match=reason):
        replay.input_turns(span)


@pytest.mark.parametrize("block", [{"type": "image"}, {"type": [], "text": "unused"}])
def test_unsupported_blocks_disable_replay(block: dict[str, object]) -> None:
    span = _chat()
    span.events[1].body["content"] = [block]
    assert preview(span, live=True)["disabled_reason"] == "unsupported_messages"


def test_completion_requires_one_prompt_and_bounded_text() -> None:
    span = _chat()
    span.operation = "text_completion"
    span.atv.clear()
    span.events = [_message("user", "Hello")]
    assert replay.input_turns(span) == [replay.Turn("user", "Hello")]
    span.events.append(_message("user", "Another"))
    assert preview(span, live=False)["disabled_reason"] == "multiple_prompts"
    span.events = [_message("user", " ")]
    assert preview(span, live=False)["disabled_reason"] == "missing_prompt"
    span.events = [_message("user", "x" * (replay.MAX_CHARS + 1))]
    assert preview(span, live=False)["disabled_reason"] == "too_large"


@pytest.mark.parametrize("indices", [(2,), (3,), (5,), (1, 1)])
def test_only_distinct_system_and_user_edits_reach_the_provider(
    indices: tuple[int, ...], tmp_path: Path, transport: Mock
) -> None:
    edits = [Edit(index=index, content="New") for index in indices]
    with pytest.raises(ReplayError, match="invalid_edit"):
        replay_trace(_trace(), "forecast", edits, "deepseek", tmp_path / "copy.jsonl")
    transport.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_demo_only_replaces_selected_step_and_keeps_original_intact(
    tmp_path: Path, transport: Mock
) -> None:
    source = _trace()
    original = source.model_dump_json()
    target = tmp_path / "copy.jsonl"
    edits = [Edit(index=0, content="In English."), Edit(index=4, content="And Berlin?")]
    run_id = replay_trace(source, "forecast", edits, "demo", target)
    transport.assert_not_called()
    assert source.model_dump_json() == original
    copy = load_trace(target, PricingTable({}))
    parent, step = copy.spans
    assert copy.run_id == run_id != source.run_id
    assert parent.atv["replay_mode"] == "copied" and parent.atv["notes"] == ["context only"]
    assert step.atv["replay_mode"] == "executed" and step.parent_span_id == parent.span_id
    assert step.model == replay.DEMO_MODEL and step.input_tokens is step.output_tokens is None
    assert step.cost_source == "unavailable"
    assert "Old reply" not in step.model_dump_json()
    assert "And Berlin?" in step.events[-1].body["content"]
    assert replay.input_turns(step)[0].content == "In English."
    pairs = align_runs(source, copy).aligned_pairs
    assert len(pairs) == 2 and all(p.match_basis == "replay" for p in pairs)
    assert pairs[0].diff_type == "identical" and "prompt_changed" in pairs[1].changed_fields


def _response(text: str = "Cloudy", **usage: object) -> bytes:
    return json.dumps(
        {
            "model": replay.DEEPSEEK_MODEL,
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ],
            "usage": usage,
        }
    ).encode()


def test_fake_https_sends_only_reviewed_turns_and_records_actual_usage(
    tmp_path: Path, transport: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = transport.return_value
    response = connection.getresponse.return_value
    response.status = 200
    response.read.return_value = _response(
        prompt_tokens=23, completion_tokens=5, prompt_cache_hit_tokens=9, extra="discarded"
    )
    # The source timeline starts off peak. Replay on the first Monday at 02:00 UTC.
    started = (4 * 24 + 2) * 3_600_000_000_000
    clock = SimpleNamespace(time_ns=lambda: started, perf_counter_ns=time.perf_counter_ns)
    monkeypatch.setattr(replay, "time", clock)
    target = tmp_path / "copy.jsonl"
    edits = [Edit(index=4, content="What about Berlin?")]
    replay_trace(_trace(), "forecast", edits, "deepseek", target)
    tls = transport.call_args.kwargs["context"]
    assert tls.check_hostname and tls.verify_mode == ssl.CERT_REQUIRED
    transport.assert_called_once_with("api.deepseek.com", timeout=45, context=tls)
    connection.request.assert_called_once()
    assert connection.request.call_args.args == ("POST", "/chat/completions")
    kwargs = connection.request.call_args.kwargs
    marker = transport.environment["DEEPSEEK_API_KEY"]
    assert kwargs["headers"]["Authorization"] == "Bearer " + marker
    payload = json.loads(kwargs["body"])
    assert payload["model"] == replay.DEEPSEEK_MODEL
    assert payload["temperature"] == 0 and payload["stream"] is False
    assert payload["max_tokens"] == 1024 and "tools" not in payload
    messages = payload["messages"]
    assert messages[-1] == {"role": "user", "content": "What about Berlin?"}
    assert "weather" in messages[2]["content"] and "tool_calls" not in messages[2]
    assert messages[3]["role"] == "user" and "Cloudy" in messages[3]["content"]
    for private in (marker, "private note", "private ID", "Old reply", "context only", "Rome?"):
        assert private not in str(payload)
    response.read.assert_called_once_with(2_000_001)
    connection.close.assert_called_once()
    assert marker not in target.read_text(encoding="utf-8")
    rates = {"input_per_1k": 1, "output_per_1k": 2, "weekday_peak_multiplier": 2}
    pricing = PricingTable({"fixture": {replay.DEEPSEEK_MODEL: rates}})
    step = load_trace(target, pricing).spans[1]
    assert step.start_time_ns == 1 and step.atv["replay_started_ns"] == started
    assert step.cost_usd == pytest.approx(0.066)
    assert step.input_tokens == 23 and step.output_tokens == 5
    assert step.atv["usage"]["prompt_cache_hit_tokens"] == 9
    assert "extra" not in step.atv["usage"]


def test_bad_usage_is_omitted_and_zero_counts_are_kept() -> None:
    assert replay._parse_response(_response()).usage == {}
    data = _response(prompt_tokens=True, completion_tokens=0, prompt_cache_hit_tokens=-1)
    assert replay._parse_response(data).usage == {"completion_tokens": 0}


@pytest.mark.parametrize("fault", ["multiple", "role", "tool", "unicode"])
def test_provider_must_return_one_text_answer(fault: str) -> None:
    body = json.loads(_response())
    choice = body["choices"][0]
    if fault == "multiple":
        body["choices"].append(choice)
    elif fault == "role":
        choice["message"]["role"] = "user"
    elif fault == "tool":
        choice["message"]["tool_calls"] = [{"name": "weather"}]
    else:
        choice["message"]["content"] = "\ud800"
    with pytest.raises(ProviderError, match="^invalid_response$"):
        replay._parse_response(json.dumps(body).encode())


def test_sensitive_edits_and_missing_configuration_prevent_requests(
    tmp_path: Path, transport: Mock
) -> None:
    target = tmp_path / "copy.jsonl"
    sensitive = transport.environment["DEEPSEEK_API_KEY"]
    for text in (sensitive, "Authorization: Bearer " + uuid4().hex):
        with pytest.raises(ReplayError, match="^sensitive_content$"):
            replay_trace(_trace(), "forecast", [Edit(index=1, content=text)], "deepseek", target)
    transport.environment.clear()
    with pytest.raises(ReplayError, match="^live_disabled$"):
        replay_trace(_trace(), "forecast", [], "deepseek", target)
    transport.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stage", ["open", "send", "redirect", "decode", "large", "echo"])
def test_provider_failures_are_safe_and_leave_no_partial_output(
    tmp_path: Path, transport: Mock, stage: str
) -> None:
    connection = transport.return_value
    response = connection.getresponse.return_value
    response.status = 200
    reason = "invalid_response"
    if stage == "open":
        transport.side_effect = OSError("private transport detail")
        reason = "provider_unavailable"
    elif stage == "send":
        connection.request.side_effect = TimeoutError("private transport detail")
        connection.close.side_effect = OSError("private cleanup detail")
        reason = "provider_unavailable"
    elif stage == "redirect":
        response.status = 307
        reason = "provider_http_307"
    elif stage == "decode":
        response.read.return_value = b"malformed provider detail"
    elif stage == "large":
        response.read.return_value = b"x" * 2_000_001
    else:
        response.read.return_value = _response(transport.environment["DEEPSEEK_API_KEY"])
    with pytest.raises(ProviderError, match=f"^{reason}$"):
        replay_trace(_trace(), "forecast", [], "deepseek", tmp_path / "copy.jsonl")
    transport.assert_called_once()
    if stage != "open":
        connection.close.assert_called_once()
    if stage == "redirect":
        response.read.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_existing_outputs_and_dangling_links_are_rejected_before_request(
    tmp_path: Path, transport: Mock
) -> None:
    existing, link = tmp_path / "existing.jsonl", tmp_path / "link.jsonl"
    existing.write_text("keep", encoding="utf-8")
    link.symlink_to(tmp_path / "absent")
    for path in (existing, link):
        with pytest.raises(FileExistsError):
            replay_trace(_trace(), "forecast", [], "deepseek", path)
    transport.assert_not_called()
    assert existing.read_text(encoding="utf-8") == "keep"
    assert link.is_symlink() and not link.exists()


def test_text_only_generate_content_can_be_replayed() -> None:
    span = _chat()
    span.operation = "generate_content"
    assert preview(span, live=False)["disabled_reason"] is None
