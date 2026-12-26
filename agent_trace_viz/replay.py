"""Replay one reviewed model request. All other steps are reference context."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import ssl
import sys
import tempfile
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from agent_trace_viz.demo import CLOSING, LAST_ENTRY, museum_example
from agent_trace_viz.parser.compact import TraceIndex
from agent_trace_viz.parser.models import Span, SpanEvent, TraceRun

Provider = Literal["demo", "deepseek"]
DEEPSEEK_MODEL = "deepseek-flash"
DEMO_MODEL = "local-preview"
MAX_CHARS = 64_000
MAX_TURNS = 128
_ROLES = {"system", "user", "assistant", "tool"}
_MESSAGES = {f"gen_ai.{role}.message": role for role in _ROLES}


class ReplayError(ValueError):
    """Stable public errors, never provider bodies, credentials or prompt text."""


class ProviderError(RuntimeError):
    """The provider did not return a usable reply."""


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    index: int = Field(ge=0, lt=MAX_TURNS)
    content: str = Field(min_length=1, max_length=MAX_CHARS)


@dataclass(frozen=True)
class Turn:
    role: str
    content: str

    @property
    def editable(self) -> bool:
        return self.role in {"system", "user"}


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    finish: str
    usage: dict[str, int]


def _text(body: dict[str, Any], role: str) -> str:
    content = body.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif (
                isinstance(block, dict)
                and block.get("type") in ("text", "input_text")
                and isinstance(block.get("text"), str)
            ):
                parts.append(block["text"])
            else:
                raise ReplayError("unsupported_messages")
        content = "\n".join(parts)
    if role == "tool" and not isinstance(content, str) and content is not None:
        content = json.dumps(content, ensure_ascii=False)
    # Only supply tool history as visible text. No function definitions or
    # executable tool requests are ever sent to a provider.
    if role == "assistant" and body.get("tool_calls"):
        if content is not None and not isinstance(content, str):
            raise ReplayError("unsupported_messages")
        calls = []
        if not isinstance(body["tool_calls"], list):
            raise ReplayError("unsupported_messages")
        for item in body["tool_calls"]:
            call = item.get("function", item) if isinstance(item, dict) else None
            if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                raise ReplayError("unsupported_messages")
            calls.append(
                {"name": call["name"], "arguments": call.get("arguments", call.get("args"))}
            )
        content = (content or "") + "\n" + json.dumps(calls, ensure_ascii=False)
    if not isinstance(content, str) or not content.strip():
        raise ReplayError("missing_prompt")
    return content


def input_turns(span: Span) -> list[Turn]:
    if span.operation not in {"chat", "text_completion", "generate_content"}:
        raise ReplayError("unsupported_messages")
    if span.atv.get("content_capture") == "disabled":
        raise ReplayError("content_disabled")
    events = [e for e in span.events if e.name in _MESSAGES]
    if any(e.name.endswith(".message") and e.name not in _MESSAGES for e in span.events):
        raise ReplayError("unsupported_messages")
    if span.atv.get("batched") or any("batch_index" in e.body for e in events):
        raise ReplayError("multiple_prompts")
    boundary = span.atv.get("input_message_count")
    if boundary is None:
        # Legacy collectors place one final answer after the conversation.
        boundary = len(events)
        if events and _MESSAGES[events[-1].name] == "assistant" and span.status != "error":
            boundary -= 1
    if type(boundary) is not int or not 0 <= boundary <= len(events):
        raise ReplayError("unsupported_messages")
    if len(events) - boundary > 1:
        raise ReplayError("multiple_prompts")
    if boundary < len(events) and _MESSAGES[events[-1].name] != "assistant":
        raise ReplayError("unsupported_messages")
    if boundary > MAX_TURNS:
        raise ReplayError("too_large")
    turns = [Turn(_MESSAGES[e.name], _text(e.body, _MESSAGES[e.name])) for e in events[:boundary]]
    if not any(m.role == "user" for m in turns):
        raise ReplayError("missing_prompt")
    if turns[-1].role == "assistant":
        raise ReplayError("unsupported_messages")
    if span.operation == "text_completion" and len(turns) != 1:
        raise ReplayError("multiple_prompts")
    if sum(len(m.content) for m in turns) > MAX_CHARS:
        raise ReplayError("too_large")
    return turns


def revision(span: Span) -> str:
    return hashlib.sha256(span.model_dump_json().encode("utf-8")).hexdigest()


def preview(span: Span, *, live: bool) -> dict[str, Any]:
    providers = [{"id": "demo", "model": DEMO_MODEL}]
    if live:
        providers.append({"id": "deepseek", "model": DEEPSEEK_MODEL})
    reason = None
    turns = []
    try:
        turns = input_turns(span)
    except ReplayError as exc:
        reason = str(exc)
    names = {
        c["name"]
        for e in span.events
        if e.name == "gen_ai.assistant.message"
        for calls in [e.body.get("tool_calls")]
        if isinstance(calls, list)
        for c in calls
        if isinstance(c, dict) and isinstance(c.get("name"), str)
    }
    sample = museum_example(span)
    suggestion = None
    if (
        sample
        and len(turns) == 2
        and turns[0] == Turn("system", sample.hours)
        and turns[1].role == "user"
    ):
        providers[0]["model"] = "museum-demo"
        suggestion = sample.question if turns[1].content == sample.followup else sample.followup
    return {
        "example_prompt": suggestion,
        "messages": [{"role": t.role, "content": t.content, "editable": t.editable} for t in turns],
        "providers": providers if not reason else [],
        "original_model": span.model,
        "tool_names": sorted(names) if not reason else [],
        "disabled_reason": reason,
        "revision": revision(span),
    }


def _edited(span: Span, edits: list[Edit]) -> list[Turn]:
    turns = input_turns(span)
    changed: set[int] = set()
    for edit in edits:
        i = edit.index
        if i in changed or i >= len(turns) or not turns[i].editable or not edit.content.strip():
            raise ReplayError("invalid_edit")
        turns[i] = Turn(turns[i].role, edit.content)
        changed.add(i)
    if sum(len(m.content) for m in turns) > MAX_CHARS:
        raise ReplayError("too_large")
    return turns


def _parse_response(data: bytes) -> Reply:
    try:
        body = json.loads(data)
        if not isinstance(body["choices"], list) or len(body["choices"]) != 1:
            raise ValueError
        choice = body["choices"][0]
        msg = choice["message"]
        if msg.get("role") != "assistant" or msg.get("tool_calls") or msg.get("function_call"):
            raise ValueError
        text = choice["message"]["content"]
        model = body["model"]
        finish = choice["finish_reason"]
        if (
            not isinstance(text, str)
            or not text.strip()
            or not isinstance(model, str)
            or not model
            or finish not in ("stop", "length")
        ):
            raise ValueError
        text.encode("utf-8")
        model.encode("utf-8")
        counts = body.get("usage") or {}
        usage = {
            key: counts[key]
            for key in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens")
            if isinstance(counts, dict)
            and type(counts.get(key)) is int
            and 0 <= counts[key] < 2**63
        }
        return Reply(text, model, finish, usage)
    except (ValueError, TypeError, IndexError, KeyError, RecursionError, AttributeError):
        raise ProviderError("invalid_response") from None


def _tls_context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    # Some macOS Python installs have an empty OpenSSL CA directory. Prefer
    # explicit overrides and use the system bundle only when none is loaded.
    if (
        sys.platform == "darwin"
        and not os.environ.get("SSL_CERT_FILE")
        and not os.environ.get("SSL_CERT_DIR")
        and not context.cert_store_stats()["x509_ca"]
        and Path("/etc/ssl/cert.pem").is_file()
    ):
        context.load_verify_locations(cafile="/etc/ssl/cert.pem")
    return context


def _deepseek(turns: list[Turn]) -> Reply:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise ReplayError("live_disabled")
    messages = [
        {"role": "user", "content": "[Recorded tool result]\n" + t.content}
        if t.role == "tool"
        else {"role": t.role, "content": t.content}
        for t in turns
    ]
    payload = json.dumps(
        {
            "model": DEEPSEEK_MODEL,
            "messages": messages,
            "stream": False,
            "thinking": {"type": "disabled"},
            "temperature": 0,
            "max_tokens": 1024,
        }
    ).encode()
    # One bounded call to a fixed TLS origin. No proxy from the trace, provider
    # redirects, implicit retries, remote tool execution or response logging.
    conn = None
    try:
        conn = http.client.HTTPSConnection("api.deepseek.com", timeout=45, context=_tls_context())
        conn.request(
            "POST",
            "/chat/completions",
            body=payload,
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            raise ProviderError(f"provider_http_{response.status}")
        data = response.read(2_000_001)
        if len(data) > 2_000_000 or key.encode() in data:
            raise ProviderError("invalid_response")
        result = _parse_response(data)
        if key in result.text or key in result.model:
            raise ProviderError("invalid_response")
        return result
    except (OSError, http.client.HTTPException, ValueError, UnicodeError):
        raise ProviderError("provider_unavailable") from None
    finally:
        if conn is not None:
            with suppress(OSError, http.client.HTTPException):
                conn.close()


def _answer(provider: Provider, turns: list[Turn]) -> Reply:
    if provider == "demo":
        prompt = "\n".join(t.content for t in turns if t.editable)
        return Reply("[Local preview]\n" + prompt, DEMO_MODEL, "stop", {})
    if provider != "deepseek":
        raise ReplayError("unsupported_provider")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if any(
        (key and key in m.content)
        or re.search(
            r"(?i)\b(?:sk|ghp|github_pat)[_-][a-z0-9_-]{12,}|\bauthorization:\s*bearer\s+\S+",
            m.content,
        )
        for m in turns
    ):
        raise ReplayError("sensitive_content")
    return _deepseek(turns)


def _generate(span: Span, turns: list[Turn], provider: Provider) -> Span:
    started = time.time_ns()
    clock = time.perf_counter_ns()
    # These two exact conversations are a fictional, deterministic tutorial.
    # A custom edit always takes the ordinary preview path. Live requests never
    # receive fixture replies, timing or pricing.
    sample = museum_example(span) if provider == "demo" else None
    extra: dict[str, Any] = {}
    if sample and turns in (
        [Turn("system", sample.hours), Turn("user", sample.question)],
        [Turn("system", sample.hours), Turn("user", sample.followup)],
    ):
        edited = turns[1].content == sample.followup
        metrics = LAST_ENTRY if edited else CLOSING
        usage = {"prompt_tokens": metrics.inputs, "completion_tokens": metrics.outputs}
        reply = Reply("17:30" if edited else sample.answer, "museum-demo", "stop", usage)
        duration = metrics.duration_ns
        extra = {
            "museum_demo": span.atv["museum_demo"],
            "cost_source": "reported",
            "cost_usd": metrics.cost,
        }
    else:
        reply = _answer(provider, turns)
        duration = time.perf_counter_ns() - clock
    # Retain the original horizontal position within the reference timeline.
    start = span.start_time_ns
    end = start + duration
    if end > 2**64 - 1:
        raise ReplayError("unsupported_messages")
    attrs: dict[str, Any] = {
        "gen_ai.operation.name": span.operation,
        "gen_ai.provider.name": provider,
        "gen_ai.request.model": DEEPSEEK_MODEL if provider == "deepseek" else reply.model,
        "gen_ai.response.model": reply.model,
        "gen_ai.response.finish_reasons": [reply.finish],
    }
    for raw, normalized in (
        ("prompt_tokens", "input_tokens"),
        ("completion_tokens", "output_tokens"),
    ):
        if raw in reply.usage:
            attrs["gen_ai.usage." + normalized] = reply.usage[raw]
    # Preserve structured history in the local diff. Flattening the outbound
    # context must not count as changes to historical tool requests or results.
    events = []
    history = (e for e in span.events if e.name in _MESSAGES)
    for turn, original in zip(turns, history):
        body = original.body
        if turn.editable and turn.content != _text(body, turn.role):
            body = {**body, "content": turn.content}
        events.append(SpanEvent(name=original.name, timestamp_ns=start, body=body))
    events.append(
        SpanEvent(
            name="gen_ai.assistant.message",
            timestamp_ns=end,
            body={"role": "assistant", "content": reply.text},
        )
    )
    return Span(
        run_id=span.run_id,
        span_id=span.span_id,
        parent_span_id=span.parent_span_id,
        name=span.name,
        operation=span.operation,
        start_time_ns=start,
        end_time_ns=end,
        status="ok",
        attributes=attrs,
        events=events,
        atv={
            **extra,
            "input_message_count": len(turns),
            "replay_started_ns": started,
            "replay_provider": provider,
            "usage": reply.usage,
            "content_capture": "full",
        },
    )


def _new_target(output: Path) -> Path:
    target = output.expanduser().absolute()
    if target.is_symlink() or target.exists():
        raise FileExistsError("Choose a new replay file")
    return target


def _write_replay(
    trace: TraceRun,
    records: Iterable[Span],
    span: Span,
    edits: list[Edit],
    provider: Provider,
    target: Path,
    *,
    run_id: str | None,
    verify: Callable[[], None] | None = None,
    on_result: Callable[[Span], None] | None = None,
) -> str:
    turns = _edited(span, edits)
    new_id = run_id or f"replay_{uuid4().hex}"
    target.parent.mkdir(parents=True, exist_ok=True)
    executed = None
    count = 0
    # Stage on the same filesystem. Close the private file before publishing,
    # so write failures and snapshot conflicts leave no visible result.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".atv-replay-") as staging:
        with tempfile.NamedTemporaryFile(
            dir=staging, mode="w", encoding="utf-8", delete=False
        ) as tmp:
            for current in records:
                selected = current.span_id == span.span_id
                if selected:
                    if executed is not None or current != span:
                        raise ReplayError("trace_changed")
                    if verify is not None:
                        # A competing writer may have finished during a long prefix.
                        _new_target(target)
                        verify()
                    step = _generate(span, turns, provider)
                else:
                    step = current
                metadata = {
                    **step.atv,
                    "replay_of": {"run_id": trace.run_id, "span_id": current.span_id},
                    "replay_mode": "executed" if selected else "copied",
                }
                snapshot = step.model_copy(update={"run_id": new_id, "atv": metadata})
                tmp.write(snapshot.model_dump_json())
                tmp.write("\n")
                if selected:
                    executed = snapshot
                count += 1
            if executed is None or count != len(trace.spans):
                raise ReplayError("trace_changed")
            tmp.flush()
            os.fsync(tmp.fileno())
        if on_result is not None:
            on_result(executed)
        if verify is not None:
            verify()
        os.link(tmp.name, target)
    return new_id


def replay_trace(
    trace: TraceRun,
    span_id: str,
    edits: list[Edit],
    provider: Provider,
    output: Path,
    *,
    run_id: str | None = None,
) -> str:
    """Write one new, independent snapshot. Never overwrite or mutate the input."""
    target = _new_target(output)
    span = next((s for s in trace.spans if s.span_id == span_id), None)
    if span is None:
        raise ReplayError("span_not_found")
    return _write_replay(trace, trace.spans, span, edits, provider, target, run_id=run_id)


def replay_indexed(
    path: Path,
    index: TraceIndex,
    span: Span,
    edits: list[Edit],
    provider: Provider,
    output: Path,
    *,
    run_id: str | None = None,
    verify: Callable[[], None],
    on_result: Callable[[Span], None] | None = None,
) -> str:
    """Stream a complete replay snapshot with only one step executed.

    The reviewed span must be a full, priced record from this index. The optional
    result hook sees the newly written step with provenance before publication.
    Only use the hook's result once this function returns successfully.
    """
    target = _new_target(output)
    if span.run_id != index.trace.run_id or span.span_id not in index.offsets:
        raise ReplayError("span_not_found")
    records = index.iter_file(path, priced=True)
    try:
        return _write_replay(
            index.trace,
            records,
            span,
            edits,
            provider,
            target,
            run_id=run_id,
            verify=verify,
            on_result=on_result,
        )
    finally:
        # Release the source descriptor even if a failure interrupts iteration.
        if isinstance(records, Generator):
            records.close()
