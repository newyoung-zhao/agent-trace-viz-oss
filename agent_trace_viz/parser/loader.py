"""JSONL loading: file -> Span/TraceRun, with local cost computation."""

from __future__ import annotations

import json
import math
from pathlib import Path

from pydantic import ValidationError

from agent_trace_viz.parser.cost import USD_PRECISION, PricingTable
from agent_trace_viz.parser.models import Span, TraceRun


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite numbers are not valid trace values")
    return number


_DECODER = json.JSONDecoder(parse_float=_finite_float, parse_constant=_finite_float)


def _parse_span(line: str, source: Path, location: int | str) -> Span:
    """Validate one JSONL record without echoing prompt or response text."""
    try:
        return Span.model_validate(_DECODER.decode(line))
    except (ValueError, TypeError, RecursionError) as exc:
        if isinstance(exc, ValidationError):
            first = exc.errors(include_input=False, include_url=False)[0]
            reason = f"{first['loc']}: {first['msg']}"
        elif isinstance(exc, json.JSONDecodeError):
            reason = f"{exc.msg} (column {exc.colno})"
        else:
            reason = "invalid or excessively nested JSON value"
        raise ValueError(f"invalid trace record at {source}:{location}: {reason}") from None


def _validate_tree(spans: list[Span]) -> list[str]:
    """Walk each edge at most once. Missing parents are valid in partial traces."""
    run_ids = {span.run_id for span in spans}
    if len(run_ids) > 1:
        raise ValueError(f"trace file contains multiple run_id values: {sorted(run_ids)}")
    parents = {s.span_id: s.parent_span_id for s in spans}
    if len(parents) != len(spans):
        raise ValueError("trace file contains duplicate span_id values")
    checked: set[str] = set()
    roots = []
    for sid, parent in parents.items():
        if parent is None or parent not in parents:
            roots.append(sid)
            checked.add(sid)
            continue
        if parent in checked:
            checked.add(sid)
            continue
        if sid in checked:
            continue
        current: str | None = sid
        chain: set[str] = set()
        while current is not None and current not in checked and current in parents:
            if current in chain:
                raise ValueError("trace contains a cycle in parent_span_id")
            chain.add(current)
            current = parents[current]
        checked.update(chain)
    return roots


def load_spans(path: str | Path) -> list[Span]:
    source = Path(path)
    spans: list[Span] = []
    with source.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            spans.append(_parse_span(line, source, line_number))
    return spans


def _price_span(span: Span, pricing: PricingTable) -> None:
    """Attach pricing while the original usage and replay metadata are available."""
    span.atv.pop("cost_reason", None)
    span.atv.pop("cost_estimate", None)
    if span.atv.get("cost_source") == "reported":
        return  # Span validation already checked the supplied price.
    tokens_in, tokens_out = span.input_tokens, span.output_tokens
    if tokens_in is None or tokens_out is None:
        span.atv["cost_usd"] = 0.0
        span.atv["cost_source"] = "unavailable"
        span.atv["cost_reason"] = "missing_usage"
        return
    # A replay keeps the original timeline offset but uses the new request time.
    pricing_time = span.atv.get("replay_started_ns")
    if type(pricing_time) is not int or not 0 <= pricing_time < 2**64:
        pricing_time = span.start_time_ns
    estimate = pricing.estimate_usd(
        span.model or "unknown",
        tokens_in,
        tokens_out,
        start_time_ns=pricing_time,
        usage=span.atv.get("usage"),
    )
    if estimate is not None:
        amount, details = estimate
        if details:
            span.atv["cost_estimate"] = details
        span.atv["cost_usd"] = round(amount, USD_PRECISION)
        span.atv["cost_source"] = "computed"
    else:
        span.atv["cost_usd"] = 0.0
        span.atv["cost_source"] = "unavailable"
        span.atv["cost_reason"] = "unknown_model"


def _assemble_trace(path: Path, spans: list[Span], root_ids: list[str]) -> TraceRun:
    start = min((s.start_time_ns for s in spans), default=0)
    end = max((s.effective_end_ns for s in spans), default=0)
    total_duration_ms = round((end - start) / 1e6, 3)
    total_cost_usd = round(sum(s.cost_usd for s in spans), USD_PRECISION)
    if not math.isfinite(total_cost_usd):
        raise ValueError("trace cost total must be finite")
    run_id = spans[0].run_id if spans else path.stem
    trace = TraceRun(
        run_id=run_id,
        root_span_ids=root_ids,
        total_cost_usd=total_cost_usd,
        total_duration_ms=total_duration_ms,
        n_spans=len(spans),
    )
    # Both loaders already validated every Span and the whole parent graph.
    # Assign the owned list once to avoid a second list and per-span validators.
    trace.spans = spans
    return trace


def load_trace(path: str | Path, pricing: PricingTable | None = None) -> TraceRun:
    """Load a JSONL trace and attach computed cost to every span's atv."""
    path = Path(path)
    spans = load_spans(path)
    root_ids = _validate_tree(spans)
    pricing = pricing or PricingTable.from_default()
    for span in spans:
        _price_span(span, pricing)
    return _assemble_trace(path, spans, root_ids)
