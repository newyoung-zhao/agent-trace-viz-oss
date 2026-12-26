"""Collector primitives: safe serialization and line-atomic JSONL writes."""

from __future__ import annotations

import json
import math
import uuid
from abc import ABC
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from enum import Enum
from itertools import islice
from pathlib import Path
from threading import RLock
from typing import Any


def to_jsonable(
    value: Any,
    *,
    max_depth: int = 12,
    max_items: int = 1_000,
    max_string_length: int = 100_000,
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> Any:
    """Convert callback payloads to bounded JSON-compatible values.

    LangChain callbacks routinely contain messages, Pydantic models, UUIDs,
    dataclasses and provider-specific objects. Tracing must never break the
    application merely because one of those objects is not JSON serializable.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if len(value) <= max_string_length:
            return value
        return value[:max_string_length] + f"… [truncated {len(value) - max_string_length} chars]"
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (uuid.UUID, Path)):
        return str(value)
    if isinstance(value, Enum):
        return to_jsonable(
            value.value,
            max_depth=max_depth,
            max_items=max_items,
            max_string_length=max_string_length,
            _depth=_depth,
            _seen=_seen,
        )
    if _depth >= max_depth:
        return f"<{type(value).__name__}:max-depth>"

    seen = _seen if _seen is not None else set()
    identity = id(value)
    if identity in seen:
        return f"<{type(value).__name__}:cycle>"
    seen.add(identity)
    try:
        if hasattr(value, "model_dump"):
            try:
                value = value.model_dump(mode="python")
            except Exception:  # noqa: BLE001 - tracing must be best effort
                value = repr(value)
        elif is_dataclass(value) and not isinstance(value, type):
            # asdict() deep-copies and recursively expands the entire graph,
            # bypassing our cycle detector and depth limit.
            value = {field.name: getattr(value, field.name) for field in fields(value)}

        if isinstance(value, Mapping):
            mapping_result = {
                str(key): to_jsonable(
                    item,
                    max_depth=max_depth,
                    max_items=max_items,
                    max_string_length=max_string_length,
                    _depth=_depth + 1,
                    _seen=seen,
                )
                for key, item in islice(value.items(), max_items)
            }
            if len(value) > max_items:
                mapping_result["atv.truncated_items"] = len(value) - max_items
            return mapping_result
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            sequence_result = [
                to_jsonable(
                    item,
                    max_depth=max_depth,
                    max_items=max_items,
                    max_string_length=max_string_length,
                    _depth=_depth + 1,
                    _seen=seen,
                )
                for item in islice(value, max_items)
            ]
            if len(value) > max_items:
                sequence_result.append(f"<truncated:{len(value) - max_items}-items>")
            return sequence_result
        return to_jsonable(
            repr(value),
            max_depth=max_depth,
            max_items=max_items,
            max_string_length=max_string_length,
            _depth=_depth + 1,
            _seen=seen,
        )
    except Exception:  # noqa: BLE001 - application objects can even fail in repr()
        return f"<{type(value).__name__}:unserializable>"
    finally:
        seen.discard(identity)


class JsonlWriter:
    """Thread-safe JSONL writer used by callback and manual collectors."""

    def __init__(self, output: str | Path, *, max_string_length: int = 100_000):
        self.output = Path(output)
        self.max_string_length = max_string_length
        self._lock = RLock()

    def write(self, record: dict[str, Any]) -> None:
        payload = to_jsonable(record, max_string_length=self.max_string_length)
        line = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.output.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


class BaseCollector(ABC):
    def __init__(
        self,
        output: str | Path,
        run_id: str | None = None,
        *,
        max_content_length: int = 100_000,
    ):
        self.output = Path(output)
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        self._writer = JsonlWriter(self.output, max_string_length=max_content_length)

    def emit(self, span_dict: dict[str, Any]) -> None:
        """Append one span line to the JSONL output."""
        self._writer.write(span_dict)
