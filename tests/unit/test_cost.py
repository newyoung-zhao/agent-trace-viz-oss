"""Cost calculator unit tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_trace_viz.parser.cost import PricingTable, normalize_model
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.server.app import create_app


def test_normalize_model_strips_date_suffix() -> None:
    assert normalize_model("gpt-4o-2024-08-06") == "gpt-4o"
    assert normalize_model("gpt-4o-mini") == "gpt-4o-mini"
    assert normalize_model("") == "unknown"
    assert normalize_model(None) == "unknown"  # type: ignore[arg-type]
    assert normalize_model("openai/gpt-4o-2024-08-06") == "gpt-4o"
    assert normalize_model("ft:gpt-4o-mini:org:demo") == "gpt-4o-mini"


def test_pricing_lookup_default_table() -> None:
    table = PricingTable.from_default()
    assert table.lookup("gpt-4o") is not None
    assert table.lookup("gpt-4o-2024-08-06") is not None
    assert table.lookup("claude-opus-4") is not None
    assert table.lookup("no-such-model") is None


def test_compute_usd() -> None:
    table = PricingTable.from_default()
    # gpt-4o-mini: 0.00015 / 1k in, 0.0006 / 1k out
    assert round(table.compute_usd("gpt-4o-mini", 1000, 1000), 8) == 0.00075
    assert table.compute_usd("gpt-4o-mini", None, 100) == 0.0
    assert table.compute_usd("unknown-model", 100, 100) == 0.0


def test_local_pricing_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    override = tmp_path / "pricing.yaml"
    override.write_text(
        "school:\n  custom-model:\n    input_per_1k: 0.01\n    output_per_1k: 0.02\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ATV_PRICING_FILE", str(override))
    pricing = PricingTable.from_default()
    assert pricing.compute_usd("custom-model", 1000, 1000) == pytest.approx(0.03)
    assert pricing.has_price("gpt-4o-mini")


@pytest.mark.parametrize(
    "content",
    [
        "[broken",
        "[]",
        "provider: null",
        "provider: {model: 12}",
        "provider: {model: {input_per_1k: 0}}",
        "provider: {model: {input_per_1k: -1, output_per_1k: 0}}",
        "provider: {model: {input_per_1k: 0, output_per_1k: .inf}}",
        "provider: {model: {input_per_1k: 0, output_per_1k: 0, cached_input_per_1k: -1}}",
        "provider: {model: {input_per_1k: 0, output_per_1k: 0, weekday_peak_multiplier: true}}",
    ],
)
def test_bad_pricing_file_is_reported(tmp_path: Path, content: str) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        PricingTable.from_yaml(path)


def _utc(hour: int, *, weekend: bool = False) -> int:
    # Use the first Monday and Saturday following the Unix epoch.
    days = 2 if weekend else 4
    return (days * 24 + hour) * 3_600_000_000_000


@pytest.mark.parametrize(
    ("model", "usage"),
    [
        ("deepseek-flash", {"prompt_cache_hit_tokens": 17}),
        ("deepseek-v4-flash", {"prompt_tokens_details": {"cached_tokens": 17}}),
        ("deepseek/deepseek-v4.1-flash-1214", {"input_token_details": {"cache_read": 17}}),
    ],
)
def test_flash_cache_pricing_and_precision_across_endpoints(
    tmp_path: Path, model: str, usage: dict[str, object]
) -> None:
    record = {
        "run_id": "weather",
        "span_id": "a",
        "name": "forecast",
        "operation": "chat",
        "start_time_ns": _utc(11),
        "attributes": {
            "gen_ai.response.model": model,
            "gen_ai.usage.input_tokens": 1001,
            "gen_ai.usage.output_tokens": 203,
        },
        "atv": {"usage": usage},
    }
    path = tmp_path / "weather.jsonl"
    path.write_text(json.dumps(record), encoding="utf-8")
    trace = load_trace(path)
    span = trace.spans[0]
    # Synthetic workload with 984 input misses, 17 hits and 203 output tokens.
    expected = 0.000269451
    assert span.cost_usd == trace.total_cost_usd == expected
    assert span.cost_source == "computed"
    assert span.atv["cost_estimate"] == {
        "cache_hit_tokens": 17,
        "cache_assumed_miss": False,
        "rate_period": "off_peak",
    }
    client = TestClient(create_app(tmp_path))
    cost = client.get("/api/runs/weather/cost").json()
    summary = client.get("/api/runs/weather/summary").json()
    assert (
        cost["total_usd"]
        == cost["by_model"][0]["usd"]
        == cost["by_operation"][0]["usd"]
        == expected
    )
    assert summary["totals"]["cost_usd"] == summary["models"][0]["cost_usd"] == expected


def test_flash_peak_windows_use_utc_weekdays_and_document_holidays() -> None:
    pricing = PricingTable.from_default()
    for hour in (1, 4, 6, 10):
        for start in (_utc(hour) - 1, _utc(hour), _utc(hour, weekend=True)):
            result = pricing.estimate_usd(
                "deepseek-flash",
                1_000_000,
                1_000_000,
                start_time_ns=start,
                usage={"prompt_cache_hit_tokens": 500_000},
            )
            assert result is not None
            amount, details = result
            peak = _utc(1) <= start < _utc(4) or _utc(6) <= start < _utc(10)
            assert amount == pytest.approx(1.353 if peak else 0.6765)
            assert details["rate_period"] == ("peak" if peak else "off_peak")
            assert ("holiday_caveat" in details) == peak


@pytest.mark.parametrize("hits", [None, -1, 101, True, 0.5, "80"])
def test_flash_invalid_or_missing_cache_assumes_misses(hits: object) -> None:
    estimate = PricingTable.from_default().estimate_usd(
        "deepseek-flash",
        100,
        0,
        start_time_ns=_utc(11),
        usage={"prompt_cache_hit_tokens": hits} if hits is not None else None,
    )
    assert estimate is not None
    amount, details = estimate
    assert amount == pytest.approx(0.000015)
    assert details["cache_assumed_miss"] is True and details["cache_hit_tokens"] is None


def test_flash_flat_override_does_not_inherit_peak_or_cache_discounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text(
        "local:\n  deepseek-flash: {input_per_1k: 0.01, output_per_1k: 0.02}\n"
        "  deepseek-v4-flash: {input_per_1k: 0.03, output_per_1k: 0.04}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ATV_PRICING_FILE", str(path))
    pricing = PricingTable.from_default()
    for model, expected in [("deepseek-v4.1-flash-1214", 0.03), ("deepseek-v4-flash", 0.07)]:
        estimate = pricing.estimate_usd(
            model, 1000, 1000, start_time_ns=_utc(1), usage={"prompt_cache_hit_tokens": 1000}
        )
        assert estimate == (pytest.approx(expected), {})
