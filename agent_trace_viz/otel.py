"""Import offline OTLP/JSON trace batches as one local JSONL run per trace."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast, get_args

from agent_trace_viz.parser.cost import PricingTable
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.parser.models import Operation, Span, SpanEvent, Status

# Only these attributes are copied. Messages and tool payloads become events.
_ATTRIBUTES = {
    "gen_ai.operation.name",
    "gen_ai.provider.name",
    "gen_ai.agent.name",
    "gen_ai.request.model",
    "gen_ai.request.temperature",
    "gen_ai.request.max_tokens",
    "gen_ai.request.top_k",
    "gen_ai.request.top_p",
    "gen_ai.request.seed",
    "gen_ai.request.frequency_penalty",
    "gen_ai.request.presence_penalty",
    "gen_ai.request.stream",
    "gen_ai.response.model",
    "gen_ai.response.id",
    "gen_ai.response.finish_reasons",
    "gen_ai.tool.name",
    "gen_ai.tool.type",
    "gen_ai.tool.call.id",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.cache_read.input_tokens",
    "gen_ai.usage.cache_creation.input_tokens",
    "gen_ai.usage.reasoning.output_tokens",
    "error.type",
}
_ALIASES = {
    "gen_ai.system": "gen_ai.provider.name",
    "gen_ai.usage.prompt_tokens": "gen_ai.usage.input_tokens",
    "gen_ai.usage.completion_tokens": "gen_ai.usage.output_tokens",
}
_STATUS: dict[int, Status] = {0: "unset", 1: "ok", 2: "error"}
_ROLES = {"system", "user", "assistant", "tool"}
_SENSITIVE = re.compile(
    r"headers?|authorization|credentials?|cookies?|api.?key|secret|password|"
    r"(?:access|refresh|auth|bearer).?token|^token$",
    re.IGNORECASE,
)
_INLINE = re.compile(
    r"\bbearer\s+\S+|(?:authorization|cookie|api.?key|password|secret|token)\s*[\"']?\s*[:=]",
    re.IGNORECASE,
)


def _clean(value: Any) -> Any:
    """Drop transport fields even when nested inside a tool's arguments."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if not _SENSITIVE.search(k)}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, str) and _INLINE.search(value):
        return "[redacted]"
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError
    return value


def _integer(value: Any, *, signed: bool = False) -> int:
    if isinstance(value, str) and re.fullmatch(r"-?[0-9]{1,20}", value):
        value = int(value)
    lo, hi = (-(2**63), 2**63) if signed else (0, 2**64)
    if type(value) is not int or not lo <= value < hi:
        raise ValueError
    return value


def _identifier(value: Any, length: int) -> str:
    if (
        not isinstance(value, str)
        or len(value) != length
        or not re.fullmatch("[a-fA-F0-9]+", value)
    ):
        raise ValueError
    if not value.strip("0"):
        raise ValueError
    return value.lower()


def _objects(values: Any) -> Iterator[dict[str, Any]]:
    if not isinstance(values, list):
        raise TypeError
    for row in values:
        if not isinstance(row, dict):
            raise TypeError
        yield row


def _any_value(value: Any) -> Any:
    """Decode the protobuf AnyValue oneof, keeping bytes as their base64 text."""
    if not isinstance(value, dict) or len(value) > 1:
        raise ValueError
    if not value:
        return None
    kind, data = next(iter(value.items()))
    if kind == "intValue":
        return _integer(data, signed=True)
    if kind in {"stringValue", "bytesValue"} and isinstance(data, str):
        return data
    if kind == "boolValue" and isinstance(data, bool):
        return data
    if kind == "doubleValue" and type(data) in (int, float) and math.isfinite(data):
        return float(data)
    if kind == "arrayValue" and isinstance(data, dict):
        return [_any_value(item) for item in _objects(data.get("values", []))]
    if kind == "kvlistValue" and isinstance(data, dict):
        return _attributes(data.get("values", []))
    raise ValueError


def _attributes(rows: Any) -> dict[str, Any]:
    attributes = {}
    for item in _objects(rows):
        key = item["key"]
        if not isinstance(key, str) or not key or key in attributes:
            raise ValueError
        if _SENSITIVE.search(key):
            continue
        attributes[key] = _any_value(item.get("value", {}))
    return attributes


def _structured(value: Any) -> Any:
    """Some SDKs encode structured GenAI attributes as JSON strings."""
    if isinstance(value, str) and value.lstrip().startswith(("[", "{")):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass  # A tool may legitimately return unstructured text.
    return value


def _event(name: str, timestamp: int, body: dict[str, Any]) -> SpanEvent:
    return SpanEvent(name=f"gen_ai.{name}", timestamp_ns=timestamp, body=_clean(body))


def _tool_call(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function", call)
    return {
        "id": call.get("id"),
        "name": function["name"],
        "arguments": _structured(function.get("arguments", function.get("args"))),
    }


def _message(message: dict[str, Any], timestamp: int) -> list[SpanEvent]:
    role = message.get("role")
    if role not in _ROLES:
        raise ValueError
    body: dict[str, Any] = {"role": role, "content": message.get("content")}
    if "tool_call_id" in message:
        body["tool_call_id"] = message["tool_call_id"]
    calls = [_tool_call(c) for c in _objects(_structured(message.get("tool_calls") or []))]
    texts: list[str] = []
    results: list[SpanEvent] = []
    omitted = False
    for part in _objects(message.get("parts", [])):
        if part.get("type") == "text":
            texts.append(part["content"])
        elif part.get("type") == "tool_call":
            calls.append(_tool_call(part))
        elif part.get("type") == "tool_call_response":
            result = {"role": "tool", "content": part["response"], "tool_call_id": part.get("id")}
            results.append(_event("tool.message", timestamp, result))
        else:
            omitted = True
    if calls:
        body["tool_calls"] = calls
    if texts:
        body["content"] = "\n".join(texts)
    if omitted:
        # Keep text visible, omit media bytes/URLs and prevent a text-only
        # replay from silently dropping parts of the original request.
        body["content"] = [
            *[{"type": "text", "text": text} for text in texts],
            {"type": "omitted"},
        ]
    if body["content"] is not None or calls:
        results.insert(0, _event(f"{role}.message", timestamp, body))
    return results


def _messages(
    attrs: dict[str, Any],
    start: int,
    end: int,
    atv: dict[str, Any],
    recorded: list[SpanEvent],
    choices: list[SpanEvent],
    success: bool,
) -> list[SpanEvent]:
    # Older spans have a chronological stream of message events. If no explicit
    # choice or output exists, infer only the last assistant reply on success.
    if (
        success
        and not choices
        and "gen_ai.output.messages" not in attrs
        and recorded
        and recorded[-1].name == "gen_ai.assistant.message"
    ):
        choices.append(recorded.pop())
    events: list[SpanEvent] = []
    system = _structured(attrs.get("gen_ai.system_instructions"))
    if system:
        field = "parts" if isinstance(system, list) else "content"
        events.extend(_message({"role": "system", field: system}, start))
    if "gen_ai.input.messages" in attrs:
        for item in _objects(_structured(attrs["gen_ai.input.messages"])):
            events.extend(_message(item, start))
    else:
        events.extend(recorded)
    if events or choices or "gen_ai.input.messages" in attrs or "gen_ai.output.messages" in attrs:
        atv["input_message_count"] = len(events)
    if "gen_ai.output.messages" not in attrs:
        return events + choices
    reasons = []
    for item in _objects(_structured(attrs.get("gen_ai.output.messages", []))):
        events.extend(_message(item, end))
        if item.get("finish_reason"):
            reasons.append(item["finish_reason"])
    if reasons:
        attrs.setdefault("gen_ai.response.finish_reasons", reasons)
    return events


def _tool_events(
    attrs: dict[str, Any], start: int, end: int, recorded: list[SpanEvent]
) -> list[SpanEvent]:
    events = []
    if "gen_ai.tool.call.arguments" in attrs:
        args = _structured(attrs["gen_ai.tool.call.arguments"])
        body = args if isinstance(args, dict) else {"input_str": args}
        events.append(_event("tool.input", start, body))
    else:
        events.extend(event for event in recorded if event.name == "gen_ai.tool.input")
    if "gen_ai.tool.call.result" in attrs:
        result = {"role": "tool", "content": _structured(attrs["gen_ai.tool.call.result"])}
        if "gen_ai.tool.call.id" in attrs:
            result["tool_call_id"] = attrs["gen_ai.tool.call.id"]
        events.append(_event("tool.message", end, result))
    else:
        events.extend(event for event in recorded if event.name == "gen_ai.tool.message")
    return events


def _legacy_event(name: str, attrs: dict[str, Any], timestamp: int) -> list[SpanEvent]:
    if name == "gen_ai.tool.input":
        args = _structured(attrs.get("gen_ai.tool.call.arguments", attrs.get("arguments", attrs)))
        return [
            _event("tool.input", timestamp, args if isinstance(args, dict) else {"input_str": args})
        ]
    if name in {"gen_ai.prompt", "gen_ai.completion", "gen_ai.choice"}:
        role = "user" if name == "gen_ai.prompt" else "assistant"
    elif name in {f"gen_ai.{r}.message" for r in _ROLES}:
        role = name.split(".")[1]
    else:
        return []
    data = _structured(attrs.get("message", attrs.get(name, attrs)))
    if not isinstance(data, dict):
        data = {"content": data}
    return _message({"role": role, **data}, timestamp)


def _span(row: dict[str, Any]) -> Span:
    trace_id = _identifier(row["traceId"], 32)
    parent = row.get("parentSpanId")
    start = _integer(row["startTimeUnixNano"])
    end = _integer(row["endTimeUnixNano"])
    status = row.get("status", {})
    code = status.get("code", 0)
    if isinstance(code, str) and code.startswith("STATUS_CODE_"):
        code = {"STATUS_CODE_UNSET": 0, "STATUS_CODE_OK": 1, "STATUS_CODE_ERROR": 2}[code]
    state = _STATUS[_integer(code)]
    attrs = _attributes(row.get("attributes", []))
    atv: dict[str, Any] = {"framework": "opentelemetry"}
    recorded: list[SpanEvent] = []
    choices: list[SpanEvent] = []
    exception: dict[str, Any] = {}
    for event in _objects(row.get("events", [])):
        name = event["name"]
        fields = _attributes(event.get("attributes", []))
        if name == "exception":
            exception = fields
        elif name == "gen_ai.client.inference.operation.details":
            for key, value in fields.items():
                attrs.setdefault(key, value)
        elif name.startswith("gen_ai."):
            target = choices if name in {"gen_ai.choice", "gen_ai.completion"} else recorded
            target.extend(_legacy_event(name, fields, _integer(event.get("timeUnixNano", start))))

    for old, new in _ALIASES.items():
        if old in attrs:
            attrs.setdefault(new, attrs[old])
    if "gen_ai.usage.cache_read.input_tokens" in attrs:
        atv["usage"] = {
            "prompt_cache_hit_tokens": _integer(attrs["gen_ai.usage.cache_read.input_tokens"])
        }
    operation = attrs.get("gen_ai.operation.name", row["name"].split(" ", 1)[0])
    if operation not in get_args(Operation):
        operation = "execute_tool" if attrs.get("gen_ai.tool.name") else "unknown"
    if operation == "execute_tool":
        events = _tool_events(attrs, start, end, recorded)
    else:
        recorded = [event for event in recorded if event.name.endswith(".message")]
        events = _messages(attrs, start, end, atv, recorded, choices, state != "error")
    if not events and operation in {"chat", "generate_content", "text_completion", "execute_tool"}:
        atv["content_capture"] = "disabled"
    error = None
    if state == "error":
        error = _clean(
            {
                "type": attrs.get("error.type") or exception.get("exception.type") or "Error",
                "message": status.get("message") or exception.get("exception.message") or "",
            }
        )
    return Span(
        run_id=trace_id,
        trace_id=trace_id,
        span_id=_identifier(row["spanId"], 16),
        parent_span_id=None if parent in (None, "", "0" * 16) else _identifier(parent, 16),
        name=_clean(row["name"]),
        operation=cast(Operation, operation),
        status=state,
        error=error,
        start_time_ns=start,
        end_time_ns=end,
        events=events,
        atv=atv,
        attributes={k: _clean(v) for k, v in attrs.items() if k in _ATTRIBUTES},
    )


def _documents(source: Path) -> Iterator[Any]:
    """Read line-delimited batches incrementally or a single pretty JSON document."""
    with source.open(encoding="utf-8-sig") as handle:
        first = next((line for line in handle if line.strip()), "")
        try:
            batch = json.loads(first)
        except json.JSONDecodeError:
            yield json.loads(first + handle.read())
            return
        yield batch
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _stage(source: Path, folder: Path) -> list[Path]:
    traces: dict[str, Path] = {}
    index = 0
    try:
        for document in _documents(source):
            for resource in _objects(document["resourceSpans"]):
                for scope in _objects(resource.get("scopeSpans", [])):
                    for row in _objects(scope.get("spans", [])):
                        index += 1
                        span = _span(row)
                        path = traces.setdefault(span.run_id, folder / f"otel-{span.run_id}.jsonl")
                        with path.open("a", encoding="utf-8") as handle:
                            handle.write(span.model_dump_json() + "\n")
    except json.JSONDecodeError:
        raise ValueError(
            "Invalid OTLP JSON. Expected a trace document or one batch per line."
        ) from None
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError):
        # Exception details from JSON, protobuf and model validation can contain user data.
        raise ValueError(
            f"Invalid OTLP trace structure or span fields near span {index}."
        ) from None
    if not traces:
        raise ValueError("No spans found in OTLP trace batches.")
    paths = sorted(traces.values())
    for path in paths:
        path.chmod(0o600)
        try:
            # Check duplicate IDs and parent cycles without reading local price overrides.
            load_trace(path, pricing=PricingTable({}))
        except ValueError:
            raise ValueError(
                "Invalid OTLP trace. Check for duplicate IDs or parent cycles."
            ) from None
    return paths


def import_otel(source: Path, output: Path) -> list[Path]:
    """Validate all traces, then publish each complete file without replacing existing entries."""
    source = source.expanduser()
    output = output.expanduser().absolute()
    if output.is_symlink():
        raise ValueError("Choose an output directory that is not a symbolic link.")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".atv-") as directory:
        staged = _stage(source, Path(directory))
        targets = [output / path.name for path in staged]
        if any(target.is_symlink() or target.exists() for target in targets):
            raise FileExistsError("An imported trace already exists. Choose another directory.")
        created: list[tuple[Path, Path]] = []
        try:
            for path, target in zip(staged, targets):
                os.link(path, target)
                created.append((path, target))
        except OSError:
            # A competing writer may have created a target after preflight.
            for path, target in created:
                if target.exists() and os.path.samestat(path.stat(), target.lstat()):
                    target.unlink()
            raise
    return targets
