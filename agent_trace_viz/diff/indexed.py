"""Compact in-memory field signatures and lazy DiffPair materialization."""

from __future__ import annotations

from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import blake2b
from struct import Struct
from typing import Any, overload

from agent_trace_viz.diff.aligner import (
    _FIELD_NAMES,
    DiffPair,
    MatchBasis,
    _field_values,
    _input_key,
    _json_key,
    _matches,
    _unique_links,
)
from agent_trace_viz.parser.models import Span, TraceRun

_WIDTH = 16
_FIELD_MASK = (1 << len(_FIELD_NAMES)) - 1
_INPUT = _FIELD_MASK + 1
_EXECUTED = _INPUT << 1
_TOOL_ARGS = _FIELD_NAMES.index("tool_args_changed")
_BASES: tuple[MatchBasis, ...] = ("step", "prompt", "arguments", "order", "replay")
_AMBIGUOUS = 8
_REPLAYED = 16
# Changed field mask, number of comparable fields and alignment flags.
_PAIR = Struct("<HBB")


def _digest(value: str) -> bytes:
    return blake2b(value.encode("utf-8", "surrogatepass"), digest_size=_WIDTH).digest()


def _canonical(value: Any) -> Any:
    """Preserve Python field equality, including numeric aliases and unordered mappings."""
    kind = type(value)
    if kind is str or kind is int or value is None:
        return value
    if kind is dict:
        entries = sorted(value.items()) if len(value) > 1 else value.items()
        return {k: _canonical(v) for k, v in entries}
    if kind is list:
        return [_canonical(item) for item in value]
    if kind is tuple:
        return tuple(map(_canonical, value))
    if kind is bool or (kind is float and value.is_integer()):
        return int(value)
    return value


def _origin(run_id: str, span_id: str) -> bytes:
    return _digest(repr((run_id, span_id)))


class Evidence:
    """One row per source record, in file order. No span or message references."""

    __slots__ = ("_data", "_flags", "_offsets", "_origins")

    def __init__(self) -> None:
        self._data = bytearray()
        self._flags = array("H")
        self._offsets = array("I", [0])
        self._origins: dict[int, bytes] = {}

    def __len__(self) -> int:
        return len(self._flags)

    def copy(self) -> Evidence:
        """Copy an indexed prefix so appending never changes an older snapshot."""
        result = Evidence()
        result._data = self._data.copy()
        result._flags = self._flags[:]
        result._offsets = self._offsets[:]
        result._origins = self._origins.copy()
        return result

    def observe(self, span: Span) -> None:
        """Append one full record. Store only hashes for present groups and sibling inputs."""
        # Status is available on the compact spans. All other field groups
        # use the exact same normalization as the in-memory aligner.
        flags = 1
        for i, value in enumerate(_field_values(span)):
            if i == 0 or value is None:
                continue
            flags |= 1 << i
            if i == _TOOL_ARGS:
                # Tool arguments distinguish JSON booleans, ints and floats.
                key = _json_key(value)
                text = "null" if key is None else key
            else:
                text = repr(_canonical(value))
            self._data.extend(_digest(text))
        key = _input_key(span)
        if key is not None:
            flags |= _INPUT
            self._data.extend(_digest(key))
        origin = span.atv.get("replay_of")
        if (
            isinstance(origin, dict)
            and origin.keys() == {"run_id", "span_id"}
            and isinstance(origin["run_id"], str)
            and isinstance(origin["span_id"], str)
        ):
            self._origins[len(self)] = _origin(origin["run_id"], origin["span_id"])
            if span.atv.get("replay_mode") == "executed":
                flags |= _EXECUTED
        self._flags.append(flags)
        self._offsets.append(len(self._data))

    def _input(self, row: int) -> bytes | None:
        if not self._flags[row] & _INPUT:
            return None
        end = self._offsets[row + 1]
        return bytes(self._data[end - _WIDTH : end])

    def _executed(self, row: int, run_id: str, span_id: str) -> bool:
        return bool(self._flags[row] & _EXECUTED) and self._origins[row] == _origin(run_id, span_id)


def build_evidence(records: Iterable[Span]) -> Evidence:
    """Consume a recording once, without collecting the full spans."""
    result = Evidence()
    for span in records:
        result.observe(span)
    return result


def _links(a: TraceRun, b: TraceRun, left: Evidence, right: Evidence) -> dict[str, str]:
    links: set[tuple[str, str]] = set()
    for source, target, evidence in ((a, b, left), (b, a, right)):
        if not evidence._origins:
            continue
        candidates = {_origin(target.run_id, s.span_id): s for s in target.spans}
        for i, key in evidence._origins.items():
            span, other = source.spans[i], candidates.get(key)
            if other is not None and span.operation == other.operation:
                links.add(
                    (span.span_id, other.span_id) if source is a else (other.span_id, span.span_id)
                )
    return _unique_links(links)


def _differences(left: Evidence, i: int, right: Evidence, j: int) -> tuple[int, int]:
    a, b = left._flags[i] & _FIELD_MASK, right._flags[j] & _FIELD_MASK
    count = (a | b).bit_count()
    x, y = left._offsets[i], right._offsets[j]
    if a == b:
        size = (count - 1) * _WIDTH
        if left._data[x : x + size] == right._data[y : y + size]:
            return 0, count
    changed = a ^ b
    fields = (a | b) & ~1
    while fields:
        flag = fields & -fields
        if a & b & flag and left._data[x : x + _WIDTH] != right._data[y : y + _WIDTH]:
            changed |= flag
        if a & flag:
            x += _WIDTH
        if b & flag:
            y += _WIDTH
        fields ^= flag
    return changed, count


class IndexedPairs(Sequence[DiffPair]):
    """Four bytes per pair plus two ID references. Decode only requested rows."""

    __slots__ = ("_a", "_b", "_rows")

    def __init__(self) -> None:
        self._a: list[str] = []
        self._b: list[str] = []
        self._rows = bytearray()

    def __len__(self) -> int:
        return len(self._a)

    @overload
    def __getitem__(self, index: int) -> DiffPair: ...

    @overload
    def __getitem__(self, index: slice) -> list[DiffPair]: ...

    def __getitem__(self, index: int | slice) -> DiffPair | list[DiffPair]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        a_id = self._a[index]
        mask, count, flags = _PAIR.unpack_from(self._rows, index * _PAIR.size)
        changed = [name for i, name in enumerate(_FIELD_NAMES) if mask & (1 << i)]
        return DiffPair(
            a_span_id=a_id,
            b_span_id=self._b[index],
            similarity=round(1 - len(changed) / count, 3),
            diff_type=changed[0] if changed else "identical",
            changed_fields=changed,
            match_basis=_BASES[flags & 7],
            ambiguous=bool(flags & _AMBIGUOUS),
        )

    def is_changed(self, index: int) -> bool:
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        return bool(_PAIR.unpack_from(self._rows, index * _PAIR.size)[0])


@dataclass(slots=True)
class IndexedDiff:
    run_a: str
    run_b: str
    aligned_pairs: IndexedPairs
    only_in_a: list[str]
    only_in_b: list[str]
    changed_indices: array[int]
    replay_index: int | None
    executed_indices: set[int]

    def is_executed(self, index: int) -> bool:
        return index in self.executed_indices


def compare_indexed(a: TraceRun, b: TraceRun, left: Evidence, right: Evidence) -> IndexedDiff:
    """Align compact traces in source file order against their corresponding evidence."""
    if len(a.spans) != len(left) or len(b.spans) != len(right):
        raise ValueError("Evidence count does not match the trace")
    ordered_a = sorted(a.spans, key=lambda s: s.start_time_ns)
    ordered_b = sorted(b.spans, key=lambda s: s.start_time_ns)
    positions_a = {s.span_id: i for i, s in enumerate(a.spans)}
    positions_b = {s.span_id: i for i, s in enumerate(b.spans)}
    links = _links(a, b, left, right)
    rows = bytearray(len(a.spans) * _PAIR.size)
    partners = array("I", [0]) * len(a.spans)
    paired_b = bytearray(len(b.spans))
    for x, y, basis, ambiguous in _matches(
        ordered_a,
        ordered_b,
        links,
        lambda s: left._input(positions_a[s.span_id]),
        lambda s: right._input(positions_b[s.span_id]),
    ):
        i, j = positions_a[x.span_id], positions_b[y.span_id]
        mask, count = _differences(left, i, right, j)
        if x.status != y.status:
            mask |= 1
        flags = _BASES.index(basis) | (_AMBIGUOUS if ambiguous else 0)
        if basis == "replay" and (
            left._executed(i, b.run_id, y.span_id) or right._executed(j, a.run_id, x.span_id)
        ):
            flags |= _REPLAYED
        _PAIR.pack_into(rows, i * _PAIR.size, mask, count, flags)
        partners[i] = j
        paired_b[j] = 1

    pairs = IndexedPairs()
    only_a: list[str] = []
    changed = array("I")
    executed: set[int] = set()
    for span in ordered_a:
        i = positions_a[span.span_id]
        pos = i * _PAIR.size
        mask, count, flags = _PAIR.unpack_from(rows, pos)
        if not count:
            only_a.append(span.span_id)
            continue
        if mask:
            changed.append(len(pairs))
        if flags & _REPLAYED:
            executed.add(len(pairs))
        pairs._a.append(span.span_id)
        pairs._b.append(b.spans[partners[i]].span_id)
        pairs._rows.extend(rows[pos : pos + _PAIR.size])
    only_b = [s.span_id for s in ordered_b if not paired_b[positions_b[s.span_id]]]
    return IndexedDiff(
        a.run_id, b.run_id, pairs, only_a, only_b, changed, min(executed, default=None), executed
    )
