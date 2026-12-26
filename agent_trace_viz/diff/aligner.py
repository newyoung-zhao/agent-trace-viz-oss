"""Compare runs by explicit replay links, parent path, step and input evidence."""

from __future__ import annotations

import json
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from itertools import pairwise
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent_trace_viz.parser.models import Span, TraceRun

MatchBasis = Literal["step", "arguments", "prompt", "order", "replay"]
_Input = str | bytes | None
_InputKey = Callable[[Span], _Input]
_Match = tuple[Span, Span, MatchBasis, bool]
_MODEL_OPERATIONS = {"chat", "text_completion", "generate_content", "embeddings"}


class DiffPair(BaseModel):
    a_span_id: str
    b_span_id: str
    similarity: float
    diff_type: str
    changed_fields: list[str] = Field(default_factory=list)
    match_basis: MatchBasis = "step"
    ambiguous: bool = False


class DiffResult(BaseModel):
    run_a: str
    run_b: str
    aligned_pairs: list[DiffPair] = []
    only_in_a: list[str] = []
    only_in_b: list[str] = []


_EVENT_GROUPS = {
    "gen_ai.user.message": "prompt_changed",
    "gen_ai.system.message": "prompt_changed",
    "gen_ai.agent.input": "prompt_changed",
    "gen_ai.tool.input": "tool_args_changed",
    "gen_ai.tool.message": "tool_result_changed",
    "gen_ai.assistant.message": "response_changed",
    "gen_ai.agent.output": "response_changed",
}
_MODEL_FIELDS = ("gen_ai.request.model", "gen_ai.response.model", "gen_ai.provider.name")
_VOLATILE_IDS = {"gen_ai.response.id", "gen_ai.tool.call.id", "gen_ai.conversation.id"}


def _key(span: Span) -> tuple[str, str]:
    tool = span.attributes.get("gen_ai.tool.name")
    if span.operation == "execute_tool" and isinstance(tool, str) and tool:
        return span.operation, tool
    # The collector includes the model in its generated chat/completion names.
    # Keep explicit step names distinct while allowing model switches to pair.
    if span.operation in _MODEL_OPERATIONS:
        for field in ("gen_ai.request.model", "gen_ai.response.model"):
            model = span.attributes.get(field)
            if isinstance(model, str) and model and span.name == f"{span.operation} {model}":
                return span.operation, span.operation
    return span.operation, span.name


def _children(spans: list[Span]) -> dict[str | None, list[Span]]:
    """Index siblings in chronological order. Missing parents denote partial roots."""
    ids = {span.span_id for span in spans}
    children: dict[str | None, list[Span]] = defaultdict(list)
    for span in spans:
        parent = span.parent_span_id if span.parent_span_id in ids else None
        children[parent].append(span)
    return children


def _replay_links(a: TraceRun, b: TraceRun) -> dict[str, str]:
    """Only unambiguous, one-to-one references may override a step name."""
    links: set[tuple[str, str]] = set()
    for source, target in ((a, b), (b, a)):
        operations = {span.span_id: span.operation for span in target.spans}
        for span in source.spans:
            origin = span.atv.get("replay_of")
            if (
                not isinstance(origin, dict)
                or origin.keys() != {"run_id", "span_id"}
                or origin["run_id"] != target.run_id
            ):
                continue
            sid = origin["span_id"]
            if isinstance(sid, str) and operations.get(sid) == span.operation:
                links.add((span.span_id, sid) if source is a else (sid, span.span_id))
    return _unique_links(links)


def _unique_links(links: set[tuple[str, str]]) -> dict[str, str]:
    left = Counter(x for x, _ in links)
    right = Counter(y for _, y in links)
    return {x: y for x, y in links if left[x] == right[y] == 1}


_ENCODER = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False)


def _json_key(value: object) -> str | None:
    try:
        return _ENCODER.encode(value)
    except (TypeError, ValueError, RecursionError):
        return None


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate argument key")
    return obj


def _arguments(value: Any) -> Any:
    """Unwrap serialized JSON arguments without changing ordinary string values."""
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(value, object_pairs_hook=_unique_object)
            if _json_key(parsed) is not None:
                return parsed
        except (ValueError, RecursionError):
            pass
    return value


def _tool_input(body: dict[str, Any]) -> Any:
    # LangChain falls back to input_str when structured inputs are unavailable.
    args = {k: v for k, v in body.items() if k not in {"tool_call_id", "run_id", "span_id"}}
    return _arguments(args["input_str"]) if args.keys() == {"input_str"} else args


def _tool_call(call: Any) -> Any:
    if not isinstance(call, dict):
        return call
    function = call.get("function")
    payload = function if isinstance(function, dict) else call
    result = {k: v for k, v in payload.items() if k not in {"id", "tool_call_id", "type", "args"}}
    if "arguments" in payload or "args" in payload:
        result["arguments"] = _arguments(payload.get("arguments", payload.get("args")))
    return result


def _input_key(span: Span) -> str | None:
    """Use request data only. IDs, generated answers, errors and clocks are not evidence."""
    if span.atv.get("content_capture") == "disabled":
        return None
    if span.operation == "execute_tool":
        parts = [_tool_input(e.body) for e in span.events if e.name == "gen_ai.tool.input"]
    elif span.operation in _MODEL_OPERATIONS:
        parts = [
            (e.name, e.body["content"])
            for e in span.events
            if e.name in {"gen_ai.system.message", "gen_ai.user.message", "gen_ai.tool.message"}
            and e.body.get("content") is not None
        ]
    else:
        return None
    return _json_key(parts) if parts else None


def _overlap(spans: list[Span]) -> bool:
    return any(
        left.start_time_ns == right.start_time_ns or left.effective_end_ns > right.start_time_ns
        for left, right in pairwise(spans)
    )


def _positions(
    left: Sequence[_Input], right: Sequence[_Input], *, reorder: bool
) -> Iterator[tuple[int, int]]:
    """Reserve exact matches with FIFO queues, then compare the unmatched gaps."""
    if not reorder and len(left) == len(right):
        # Changes to serial prompts are significant, even when two texts swap.
        yield from zip(range(len(left)), range(len(right)))
        return
    # Each entry points at the next occurrence of the same input. An array
    # avoids a whole queue per unique request in a wide batch of siblings.
    available: dict[str | bytes, int] = {}
    following = array("i", [-1]) * len(right)
    for j in reversed(range(len(right))):
        key = right[j]
        if key is not None:
            following[j] = available.get(key, -1)
            available[key] = j
    exact = array("i", [-1]) * len(left)
    previous = -1
    for i, key in enumerate(left):
        if key is None or (j := available.get(key, -1)) < 0:
            continue
        exact[i] = j
        available[key] = following[j]
        # Preserve crossed exact pairs even for serial insertions.
        reorder = reorder or j < previous
        previous = j
    del available, following
    if reorder:
        used = bytearray(len(right))
        for i, j in enumerate(exact):
            if j >= 0:
                used[j] = 1
                yield i, j
        yield from zip(
            (i for i, j in enumerate(exact) if j < 0),
            (j for j, taken in enumerate(used) if not taken),
        )
        return
    # Insertions in a serial sequence should not shift later substitutions.
    start_i = start_j = 0
    for i, j in enumerate(exact):
        if j < 0:
            continue
        yield from zip(range(start_i, i), range(start_j, j))
        yield i, j
        start_i, start_j = i + 1, j + 1
    yield from zip(range(start_i, len(left)), range(start_j, len(right)))


def _match_group(
    left: list[Span], right: list[Span], input_a: _InputKey, input_b: _InputKey
) -> Iterator[_Match]:
    if not right:
        return
    if len(left) == len(right) == 1:
        yield left[0], right[0], "step", False
        return
    a = [input_a(span) for span in left]
    b = [input_b(span) for span in right]
    counts_a, counts_b = Counter(a), Counter(b)
    tool = left[0].operation == "execute_tool"
    reorder = tool or (_overlap(left) and _overlap(right))
    for i, j in _positions(a, b, reorder=reorder):
        basis: MatchBasis = "order"
        if a[i] is not None and a[i] == b[j]:
            basis = "arguments" if tool else "prompt"
        ambiguous = counts_a[a[i]] > 1 or counts_b[b[j]] > 1
        yield left[i], right[j], basis, ambiguous


def _match_children(
    left: list[Span],
    right: list[Span],
    replay: dict[str, str],
    input_a: _InputKey,
    input_b: _InputKey,
) -> Iterator[_Match]:
    if len(left) == len(right) == 1:
        if replay.get(left[0].span_id) == right[0].span_id:
            yield left[0], right[0], "replay", False
        elif _key(left[0]) == _key(right[0]):
            yield left[0], right[0], "step", False
        return
    remaining = {s.span_id: s for s in right} if replay else {}
    groups_a: dict[tuple[str, str], list[Span]] = defaultdict(list)
    groups_b: dict[tuple[str, str], list[Span]] = defaultdict(list)
    for span in left:
        linked = replay.get(span.span_id)
        if linked is not None and linked in remaining:
            yield span, remaining.pop(linked), "replay", False
        else:
            groups_a[_key(span)].append(span)
    for span in remaining.values() if replay else right:
        groups_b[_key(span)].append(span)
    for key, siblings in groups_a.items():
        yield from _match_group(siblings, groups_b.get(key, []), input_a, input_b)


_FIELD_NAMES = (
    "status_changed",
    "error_changed",
    "prompt_changed",
    "tool_args_changed",
    "tool_result_changed",
    "response_changed",
    "model_changed",
    "tokens_changed",
    "changed",
)


def _field_values(span: Span) -> tuple[object, ...]:
    """Group semantic fields in display priority, ignoring per-run IDs and clocks."""
    groups: dict[str, list[object]] = defaultdict(list)
    for event in span.events:
        body = event.body
        if event.name == "gen_ai.tool.input":
            body = _tool_input(body)
        elif event.name.endswith(".message"):
            body = {k: v for k, v in body.items() if k not in {"id", "tool_call_id"}}
        if event.name == "gen_ai.assistant.message":
            calls = body.pop("tool_calls", None)
            if calls:
                if isinstance(calls, list):
                    calls = [_tool_call(call) for call in calls]
                groups["tool_args_changed"].append((len(groups["response_changed"]), calls))
        groups[_EVENT_GROUPS.get(event.name, "other")].append((event.name, body))

    attrs = {k: v for k, v in span.attributes.items() if k not in _VOLATILE_IDS}
    model = {k: attrs.pop(k) for k in _MODEL_FIELDS if k in attrs}
    usage = {k: attrs.pop(k) for k in list(attrs) if k.startswith("gen_ai.usage.")}
    return (
        span.status,
        span.error,
        groups.get("prompt_changed"),
        groups.get("tool_args_changed"),
        groups.get("tool_result_changed"),
        groups.get("response_changed"),
        model or None,
        usage or None,
        (_key(span), attrs, groups.get("other"), [event.name for event in span.events]),
    )


def _compare(a: Span, b: Span, basis: MatchBasis, ambiguous: bool) -> DiffPair:
    """Score matched fields once. Similarity never determines structural alignment."""
    left, right = _field_values(a), _field_values(b)
    changed: list[str] = []
    total = 0
    for kind, value, other in zip(_FIELD_NAMES, left, right):
        if value is None and other is None:
            continue
        total += 1
        if kind == "tool_args_changed":
            # Python considers True == 1, whereas a tool can distinguish them.
            value, other = _json_key(value), _json_key(other)
        if value != other:
            changed.append(kind)
    return DiffPair(
        a_span_id=a.span_id,
        b_span_id=b.span_id,
        similarity=round(1 - len(changed) / total, 3),
        diff_type=changed[0] if changed else "identical",
        changed_fields=changed,
        match_basis=basis,
        ambiguous=ambiguous,
    )


def _matches(
    ordered_a: list[Span],
    ordered_b: list[Span],
    replay: dict[str, str],
    input_a: _InputKey = _input_key,
    input_b: _InputKey = _input_key,
) -> Iterator[_Match]:
    """Share structural matching across full and compact field comparisons."""
    children_a, children_b = _children(ordered_a), _children(ordered_b)
    parents: list[tuple[str | None, str | None]] = [(None, None)]
    # A parent pair represents its entire path, including which occurrence
    # of a repeated step it belongs to. No recursion or all-pairs search.
    while parents:
        parent_a, parent_b = parents.pop()
        left, right = children_a.pop(parent_a, None), children_b.pop(parent_b, None)
        if not left or not right:
            continue
        for match in _match_children(left, right, replay, input_a, input_b):
            a, b, _, _ = match
            if a.span_id in children_a and b.span_id in children_b:
                parents.append((a.span_id, b.span_id))
            yield match


def align_runs(a: TraceRun, b: TraceRun) -> DiffResult:
    """Match corresponding siblings under paired parents, then compare their data."""
    ordered_a = sorted(a.spans, key=lambda span: span.start_time_ns)
    ordered_b = sorted(b.spans, key=lambda span: span.start_time_ns)
    pairs: dict[str, DiffPair] = {}
    paired_b: set[str] = set()
    for x, y, basis, ambiguous in _matches(ordered_a, ordered_b, _replay_links(a, b)):
        pairs[x.span_id] = _compare(x, y, basis, ambiguous)
        paired_b.add(y.span_id)

    return DiffResult(
        run_a=a.run_id,
        run_b=b.run_id,
        aligned_pairs=[pairs[s.span_id] for s in ordered_a if s.span_id in pairs],
        only_in_a=[s.span_id for s in ordered_a if s.span_id not in pairs],
        only_in_b=[s.span_id for s in ordered_b if s.span_id not in paired_b],
    )


def build_span_index(trace: TraceRun) -> dict[str, dict[str, Any]]:
    """Flat span lookup used by the diff UI (span_id -> serialized dict)."""
    return {
        span.span_id: {
            **span.model_dump(mode="json"),
            "cost_usd": span.cost_usd,
            "input_tokens": span.input_tokens,
            "output_tokens": span.output_tokens,
        }
        for span in trace.spans
    }
