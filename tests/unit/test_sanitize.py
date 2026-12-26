"""Synthetic-only checks for the sanitized JSONL boundary."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent_trace_viz.parser.loader import load_spans
from agent_trace_viz.sanitize import sanitize_trace

ORIGIN = 2**60 + 1


def _row(sid: str, **fields: object) -> str:
    return json.dumps(
        {
            "run_id": "private-run",
            "span_id": sid,
            "name": "private-name",
            "operation": "chat",
            "status": "ok",
            "start_time_ns": ORIGIN,
            "end_time_ns": ORIGIN + 2_000_000,
            **fields,
        }
    )


def test_sanitize_creates_new_records_and_preserves_only_safe_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ATV_PRICING_FILE", str(tmp_path / "absent.yaml"))
    source = tmp_path / "original.jsonl"
    child = _row(
        "private-leaf",
        parent_span_id="private-root",
        trace_id="private-id",
        start_time_ns=ORIGIN + 1_000_000,
        duration_ms=999,
        status="error",
        error={"type": "private-type", "message": "private-message"},
        events=[{"name": "private-event", "timestamp_ns": ORIGIN, "body": {"private-key": 1}}],
        attributes={
            "gen_ai.request.model": "private-model",
            "gen_ai.response.model": "private-model",
            "gen_ai.provider.name": "private-provider",
            "gen_ai.usage.input_tokens": 0,
            "gen_ai.usage.output_tokens": 7.0,
            "private-attribute": ["private-text"],
        },
        atv={
            "notes": [{"text": "private-note"}],
            "metadata": {"private-tag": 42},
            "usage": {"private-count": 1},
            "cost_source": "reported",
            "cost_usd": 42.0,
        },
        extra={"private-extra": True},
    )
    source.write_text(child + "\n" + _row("private-root", operation="chain"), encoding="utf-8")
    original = source.read_bytes()
    target = tmp_path / "copies" / "share.jsonl"
    assert sanitize_trace(source, target) == target
    assert source.read_bytes() == original
    raw = target.read_text(encoding="utf-8")
    assert "private" not in raw and str(ORIGIN) not in raw
    record, _ = map(json.loads, raw.splitlines())
    assert set(record) == {
        "schema_version",
        "run_id",
        "span_id",
        "parent_span_id",
        "name",
        "operation",
        "status",
        "start_time_ns",
        "end_time_ns",
        "duration_ms",
        "attributes",
        "atv",
    }
    assert record["atv"] == {"content_capture": "disabled"}
    assert record["attributes"] == {
        "gen_ai.request.model": "model_1",
        "gen_ai.response.model": "model_1",
        "gen_ai.usage.input_tokens": 0,
        "gen_ai.usage.output_tokens": 7,
    }
    leaf, root = load_spans(target)
    assert leaf.run_id == root.run_id and leaf.parent_span_id == root.span_id
    assert leaf.operation == leaf.name == "chat" and leaf.status == "error"
    assert leaf.error is None and not leaf.events
    assert root.start_time_ns == 0 and leaf.start_time_ns == 1_000_000
    assert leaf.end_time_ns == 2_000_000 and leaf.duration_ms == 1.0
    second = load_spans(sanitize_trace(source, tmp_path / "other.jsonl"))
    assert second[0].run_id != leaf.run_id
    assert second[0].span_id != leaf.span_id


def test_aliases_and_dangling_parent_links_are_consistent(tmp_path: Path) -> None:
    source = tmp_path / "original.jsonl"
    rows = []
    for i, name in enumerate(("private-a", "private-b", "private-a")):
        rows.append(
            _row(
                f"private-{i}",
                operation="execute_tool",
                parent_span_id="private-missing",
                attributes={"gen_ai.tool.name": name, "gen_ai.request.model": name},
            )
        )
    rows.append(_row("private-last", end_time_ns=None, duration_ms=5.0, status="unset"))
    source.write_text("\n".join(rows), encoding="utf-8")
    spans = load_spans(sanitize_trace(source, tmp_path / "share.jsonl"))
    assert [s.tool_name for s in spans[:3]] == ["tool_1", "tool_2", "tool_1"]
    assert [s.model for s in spans[:3]] == ["model_1", "model_2", "model_1"]
    missing = spans[0].parent_span_id
    assert missing and missing != "private-missing"
    assert all(s.parent_span_id == missing for s in spans[:3])
    assert missing not in {s.span_id for s in spans}
    assert spans[-1].duration_ms == 5.0 and spans[-1].end_time_ns is None
    assert spans[-1].attributes == {} and spans[-1].status == "unset"


@pytest.mark.parametrize(
    "data",
    [
        "",
        "private-bad-line",
        _row("a") + "\n" + _row("b", run_id="private-other"),
        _row("a") + "\n" + _row("a"),
        _row("a", parent_span_id="a"),
        _row("a", attributes={"gen_ai.usage.input_tokens": True}),
        _row("a", attributes={"gen_ai.usage.output_tokens": -1}),
    ],
    ids=["empty", "malformed", "mixed", "duplicate", "cycle", "boolean", "negative"],
)
def test_invalid_trace_publishes_nothing(tmp_path: Path, data: str) -> None:
    source = tmp_path / "original.jsonl"
    source.write_text(data, encoding="utf-8")
    target = tmp_path / "copy.jsonl"
    with pytest.raises(ValueError) as exc:
        sanitize_trace(source, target)
    assert "private" not in str(exc.value)
    assert not target.exists()


def test_existing_files_and_symlinks_are_never_replaced(tmp_path: Path) -> None:
    source = tmp_path / "original.jsonl"
    source.write_text(_row("private"), encoding="utf-8")
    existing = tmp_path / "existing"
    existing.write_text("keep", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(existing)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing")
    for target in (source, existing, link, dangling):
        with pytest.raises(FileExistsError):
            sanitize_trace(source, target)
    assert source.read_text(encoding="utf-8") == _row("private")
    assert existing.read_text(encoding="utf-8") == "keep"
    assert link.is_symlink() and dangling.is_symlink() and not dangling.exists()


def test_competing_write_wins_and_temporary_file_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "original.jsonl"
    source.write_text(_row("private"), encoding="utf-8")
    target = tmp_path / "copy.jsonl"
    link = os.link

    def race(temp: Path, dest: Path) -> None:
        assert load_spans(temp)
        dest.write_text("keep", encoding="utf-8")
        link(temp, dest)

    monkeypatch.setattr(os, "link", race)
    with pytest.raises(FileExistsError):
        sanitize_trace(source, target)
    assert target.read_text(encoding="utf-8") == "keep"
    assert set(tmp_path.iterdir()) == {source, target}
