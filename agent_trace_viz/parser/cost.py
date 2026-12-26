"""Local pricing lookup and cost estimates."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# A single cached input token can cost USD 0.000000003.
USD_PRECISION = 9
_FLASH_ALIASES = {"deepseek-v4-flash", "deepseek-v4.1-flash-1214"}


def _cache_hits(usage: object, tokens_in: int) -> int | None:
    """Ignore malformed counts instead of discounting the entire prompt."""
    if not isinstance(usage, Mapping):
        return None
    for key, field in (
        (None, "prompt_cache_hit_tokens"),
        ("prompt_tokens_details", "cached_tokens"),
        ("input_token_details", "cache_read"),
    ):
        details = usage if key is None else usage.get(key)
        hits = details.get(field) if isinstance(details, Mapping) else None
        if type(hits) is int and 0 <= hits <= tokens_in:
            return hits
    return None


def _weekday_peak(start_time_ns: int | None) -> bool:
    if start_time_ns is None:
        return False
    utc = datetime.fromtimestamp(start_time_ns // 1_000_000_000, tz=timezone.utc)
    return utc.weekday() < 5 and (1 <= utc.hour < 4 or 6 <= utc.hour < 10)


@lru_cache(maxsize=256)
def normalize_model(model: str) -> str:
    """Normalize provider prefixes, fine-tune ids and dated model snapshots."""
    if not model:
        return "unknown"
    normalized = str(model).strip().lower()
    if normalized.startswith("ft:"):
        parts = normalized.split(":")
        normalized = parts[1] if len(parts) > 1 else normalized
    if "/" in normalized:
        normalized = normalized.rsplit("/", 1)[-1]
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", normalized)


class PricingError(ValueError):
    """A local pricing file is malformed or its estimates are invalid."""


class PricingTable:
    def __init__(self, data: dict[str, Any]):
        if not isinstance(data, dict):
            raise PricingError("pricing table must map providers to models")
        self._rates: dict[str, dict[str, Any]] = {}
        for models in data.values():
            if not isinstance(models, dict):
                raise PricingError("expected a mapping of models in pricing table")
            for model, rates in models.items():
                if not isinstance(rates, dict):
                    raise PricingError("expected a mapping of rates for each model")
                fields = ["input_per_1k", "output_per_1k"]
                fields.extend(
                    k for k in ("cached_input_per_1k", "weekday_peak_multiplier") if k in rates
                )
                for field in fields:
                    rate = rates.get(field)
                    if (
                        isinstance(rate, bool)
                        or not isinstance(rate, (float, int))
                        or not (0 <= rate <= 1e308)
                    ):
                        raise PricingError(f"{field} must be a finite non-negative number")
                self._rates.setdefault(model, rates)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PricingTable:
        with open(path, encoding="utf-8") as f:
            try:
                data = yaml.safe_load(f)
            except yaml.YAMLError:
                raise PricingError("invalid YAML in pricing file") from None
            return cls({} if data is None else data)

    @classmethod
    def from_default(cls) -> PricingTable:
        """Load bundled estimates, then merge an optional local override.

        ``ATV_PRICING_FILE`` points to a YAML file with the same provider/model
        shape as the bundled table. A custom model replaces its entire rate row.
        """
        default = Path(__file__).resolve().parent.parent / "data" / "pricing.yaml"
        table = cls.from_yaml(default)
        override = os.getenv("ATV_PRICING_FILE")
        if not override:
            return table
        custom = cls.from_yaml(Path(override).expanduser())
        table._rates.update(custom._rates)
        return table

    def lookup(self, model: str) -> dict[str, Any] | None:
        key = normalize_model(model)
        if key in _FLASH_ALIASES and key not in self._rates:
            key = "deepseek-flash"
        return self._rates.get(key)

    def has_price(self, model: str) -> bool:
        """Return whether a model has an explicit price entry."""
        return self.lookup(model) is not None

    def compute_usd(
        self,
        model: str,
        tokens_in: int | None,
        tokens_out: int | None,
        *,
        start_time_ns: int | None = None,
        usage: object = None,
    ) -> float:
        estimate = self.estimate_usd(
            model, tokens_in, tokens_out, start_time_ns=start_time_ns, usage=usage
        )
        return estimate[0] if estimate else 0.0

    def estimate_usd(
        self,
        model: str,
        tokens_in: int | None,
        tokens_out: int | None,
        *,
        start_time_ns: int | None,
        usage: object,
    ) -> tuple[float, dict[str, Any]] | None:
        """Return estimated USD and pricing assumptions, or None if unavailable."""
        if tokens_in is None or tokens_out is None:
            return None
        p = self.lookup(model)
        if not p:
            return None
        details: dict[str, Any] = {}
        hits = 0
        if "cached_input_per_1k" in p:
            cached = _cache_hits(usage, tokens_in)
            hits = cached or 0
            details.update(cache_hit_tokens=cached, cache_assumed_miss=cached is None)
        total = (
            (tokens_in - hits) / 1000 * float(p["input_per_1k"])
            + hits / 1000 * float(p.get("cached_input_per_1k", 0))
            + tokens_out / 1000 * float(p["output_per_1k"])
        )
        if "weekday_peak_multiplier" in p:
            peak = _weekday_peak(start_time_ns)
            details["rate_period"] = "peak" if peak else "off_peak"
            if peak:
                total *= float(p["weekday_peak_multiplier"])
                details["holiday_caveat"] = (
                    "Weekday peak estimates do not exclude Chinese public holidays."
                )
        if not math.isfinite(total):
            raise PricingError("estimated cost must be finite")
        return total, details
