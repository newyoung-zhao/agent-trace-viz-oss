"""Malformed records must be rejected without echoing trace payloads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_trace_viz.parser.loader import load_trace


def _line(sid: str = "a", parent: str | None = None, **changes: object) -> str:
    return json.dumps(
        {
            "run_id": "weather",
            "span_id": sid,
            "parent_span_id": parent,
            "name": "forecast",
            "start_time_ns": 1_800_000_000_000_000_001,
            **changes,
        }
    )


@pytest.mark.parametrize(
    "links",
    [
        [("a", "a")],
        [("root", None), ("leaf", "a"), ("a", "b"), ("b", "c"), ("c", "a")],
    ],
)
def test_parent_cycle_is_rejected_even_with_a_valid_root(
    tmp_path: Path, links: list[tuple[str, str | None]]
) -> None:
    path = tmp_path / "cycle.jsonl"
    path.write_text("\n".join(_line(sid, parent) for sid, parent in links), encoding="utf-8")
    with pytest.raises(ValueError, match="cycle"):
        load_trace(path)


def test_partial_trace_accepts_missing_and_out_of_order_parents(tmp_path: Path) -> None:
    path = tmp_path / "partial.jsonl"
    path.write_text(
        "\n".join([_line("city", "plan"), _line("plan", "outside"), _line("day", "plan")]),
        encoding="utf-8",
    )
    assert load_trace(path).root_span_ids == ["plan"]


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_nonfinite_numbers_in_nested_payloads_are_rejected(tmp_path: Path, number: str) -> None:
    path = tmp_path / "invalid.jsonl"
    line = _line(attributes={"forecast": ["placeholder"]}).replace('"placeholder"', number)
    path.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError, match=r"invalid\.jsonl:1"):
        load_trace(path)


@pytest.mark.parametrize(
    "line",
    [
        _line("b", duration_ms="private-weather-request"),
        _line("b", attributes={"city": "private-weather-request"}, end_time_ns=0),
        '{"run_id": "private-weather-request",}',
    ],
)
def test_bad_record_identifies_line_without_echoing_payload(tmp_path: Path, line: str) -> None:
    path = tmp_path / "request.jsonl"
    path.write_text(f"{_line()}\n\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"request\.jsonl:3") as raised:
        load_trace(path)
    assert "private-weather-request" not in str(raised.value)
    assert raised.value.__suppress_context__


@pytest.mark.parametrize("field", ["gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"])
@pytest.mark.parametrize("count", [-1, 1.25, False, "12", 2**63])
def test_invalid_usage_cannot_be_used_for_pricing(
    tmp_path: Path, field: str, count: object
) -> None:
    path = tmp_path / "usage.jsonl"
    path.write_text(_line(attributes={field: count}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-negative integer"):
        load_trace(path)


@pytest.mark.parametrize("cost", [-0.001, True, "0.05", None])
def test_reported_cost_must_be_numeric_and_nonnegative(tmp_path: Path, cost: object) -> None:
    path = tmp_path / "reported.jsonl"
    path.write_text(_line(atv={"cost_source": "reported", "cost_usd": cost}), encoding="utf-8")
    with pytest.raises(ValueError, match="reported cost"):
        load_trace(path)


def test_duration_preserves_nanoseconds_and_pricing_clears_stale_reasons(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    computed = _line(
        end_time_ns=1_800_000_000_001_234_568,
        attributes={
            "gen_ai.request.model": "gpt-4o-mini",
            "gen_ai.usage.input_tokens": 0,
            "gen_ai.usage.output_tokens": 2,
        },
        atv={"cost_reason": "missing_usage"},
    )
    reported = _line(
        "b", atv={"cost_source": "reported", "cost_usd": 0.0, "cost_reason": "unknown_model"}
    )
    path.write_text(f"{computed}\n{reported}\n", encoding="utf-8")
    first, second = load_trace(path).spans
    assert first.duration_ms == 1.234567
    assert first.cost_source == "computed" and first.cost_usd > 0
    assert second.cost_source == "reported" and second.cost_usd == 0
    assert all("cost_reason" not in span.atv for span in (first, second))


def test_oversized_timestamps_and_cost_totals(tmp_path: Path) -> None:
    path = tmp_path / "extreme.jsonl"
    path.write_text(_line(end_time_ns=10**400), encoding="utf-8")
    with pytest.raises(ValueError, match="end_time_ns"):
        load_trace(path)
    price = {"cost_source": "reported", "cost_usd": 1e308}
    path.write_text(f"{_line(atv=price)}\n{_line('b', atv=price)}", encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        load_trace(path)


def test_duration_overflow_without_end_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "overflow.jsonl"
    for duration in (1e300, 1.8e13):
        path.write_text(_line(duration_ms=duration), encoding="utf-8")
        with pytest.raises(ValueError, match="timestamp range"):
            load_trace(path)
