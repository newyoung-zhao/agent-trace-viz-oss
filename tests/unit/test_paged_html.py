"""Exercise the offline report format with tiny, independent compressed pages."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
from html import unescape
from pathlib import Path
from typing import Any

import pytest

from agent_trace_viz.analyzers.base import Issue
from agent_trace_viz.export import export_html, paged
from agent_trace_viz.export._source import ExportSource
from agent_trace_viz.export.html import ReportLanguage
from agent_trace_viz.parser import compact
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.parser.models import Span, SpanEvent, TraceRun

_NS = 1_735_689_600_123_456_789
_MARKUP = '</script><script>marker</script><b id="weather">晴</b>'


def _blocks(document: str) -> dict[str, str]:
    tags = re.findall(
        r'<script type="application/octet-stream" id="([^"]+)">([^<]+)</script>', document
    )
    assert tags and document.count("<script") == len(tags) + 1
    assert len({key for key, _ in tags}) == len(tags)
    return {
        key: gzip.decompress(base64.b64decode(data, validate=True)).decode("utf-8")
        for key, data in tags
    }


def _raw(blocks: dict[str, str], index: int, raw: str | dict[str, Any]) -> str:
    """Reassemble the JSON view using the same message ranges as the offline reader."""
    if isinstance(raw, str):
        return raw
    parts = [blocks[f"part-{index}-{i}"] for i in range(raw["parts"])]
    assert all(0 < len(part) <= paged.PART_SIZE for part in parts)
    previous = 0
    for _, start, stop, length in raw["messages"]:
        assert previous <= start < stop <= len(parts)
        assert len("".join(parts[start:stop])) == length
        for i in range(start, stop):
            parts[i] = json.dumps(parts[i], ensure_ascii=False)[1:-1]
        previous = stop
    return "".join(parts)


def _chat(*contents: str) -> TraceRun:
    span = Span(
        run_id="forecast",
        span_id="answer",
        operation="chat",
        name="Forecast",
        start_time_ns=_NS,
        end_time_ns=_NS + 11,
        events=[
            SpanEvent(
                name="gen_ai.assistant.message" if i else "gen_ai.user.message",
                timestamp_ns=_NS + i,
                body={"content": text, "extra": [False, None, {"stamp": _NS + i}]},
            )
            for i, text in enumerate(contents)
        ],
    )
    return TraceRun(run_id=span.run_id, spans=[span], n_spans=1, root_span_ids=[span.span_id])


def test_compact_file_keeps_tied_steps_in_file_order_across_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compact, "COMPACT_SPANS", 2)
    monkeypatch.setattr(paged, "PAGE_SIZE", 2)
    monkeypatch.setattr(paged, "MAX_STATIC_STEPS", 5)
    monkeypatch.setattr(paged, "PART_SIZE", 128)
    monkeypatch.setattr(paged, "INLINE_LIMIT", 1024)
    monkeypatch.delenv("ATV_PRICING_FILE", raising=False)
    path = tmp_path / "forecast.jsonl"
    order = [("last", 4), ("z", 1), ("a", 1), ("reply", 2), ("root", 0)]
    with path.open("w", encoding="utf-8") as handle:
        for key, offset in order:
            step = Span(
                run_id="forecast",
                span_id=key,
                parent_span_id=None if key == "root" else "root",
                name=key,
                operation="chat" if key == "reply" else "chain",
                start_time_ns=_NS + offset,
                end_time_ns=_NS + (10 if key == "root" else offset + 1),
                status="error" if key == "z" else "ok",
                error={"message": "雨"} if key == "z" else None,
            )
            if key == "reply":
                step.events = [
                    SpanEvent(
                        name="gen_ai.assistant.message",
                        timestamp_ns=_NS + offset + 1,
                        body={"content": "🌦" * 300},
                    )
                ]
                step.atv = {"cost_source": "reported", "cost_usd": 3e-9}
            if key == "last":
                step.attributes["details"] = {"locations": ["海边" * 600]}
            handle.write(step.model_dump_json() + "\n")

    document = export_html(path, tmp_path / "report.html", lang="zh-CN").read_text("utf-8")
    assert 'data-size="2" data-total="5"' in document
    blocks = _blocks(document)
    assert {key for key in blocks if key.startswith("steps-")} == {"steps-0", "steps-1", "steps-2"}
    pages = [json.loads(blocks[f"steps-{i}"]) for i in range(3)]
    assert [[row["id"] for row in page] for page in pages] == [
        ["root", "z"],
        ["a", "reply"],
        ["last"],
    ]
    rows = [row for page in pages for row in page]
    assert isinstance(rows[0]["raw"], str)
    assert rows[1]["error"] and rows[1]["status"] == "失败"
    assert rows[3]["cost"] == "$0.000000003" and rows[3]["raw"]["messages"]
    assert rows[4]["raw"]["messages"] == []
    expected = {s.span_id: s.model_dump(mode="json") for s in load_trace(path).spans}
    for index, row in enumerate(rows):
        assert json.loads(_raw(blocks, index, row["raw"])) == expected[row["id"]]


def test_multiple_long_messages_keep_unicode_and_exact_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paged, "PART_SIZE", 8)
    first = "问🌦" * 4 + '\ufeff"风\\雨"\r\n' + _MARKUP
    last = "\ufeff答复🥾\u2028\t\n\u0000" + "🌧️" * 8
    trace = _chat(first, "短" * 8, last)
    expected = trace.spans[0].model_dump(mode="json")
    document = export_html(trace, tmp_path / "report.html").read_text("utf-8")
    assert _MARKUP not in document
    blocks = _blocks(document)
    raw = json.loads(blocks["steps-0"])[0]["raw"]
    assert [item[0] for item in raw["messages"]] == [0, 2]
    for event, start, stop, size in raw["messages"]:
        parts = [blocks[f"part-0-{i}"] for i in range(start, stop)]
        content = expected["events"][event]["body"]["content"]
        assert len(parts) > 1 and "".join(parts) == content and size == len(content)
        assert any(part.startswith("\ufeff") for part in parts)
    text = _raw(blocks, 0, raw)
    assert str(_NS) in text and str(_NS + 11) in text
    assert json.loads(text) == expected
    assert trace.spans[0].model_dump(mode="json") == expected


@pytest.mark.parametrize("lang", ["en", "zh-CN"])
def test_paged_findings_and_script_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lang: ReportLanguage
) -> None:
    monkeypatch.setattr(paged, "MAX_STATIC_STEPS", 1)
    monkeypatch.setattr(paged, "PAGE_SIZE", 2)
    trace = _chat(_MARKUP)
    trace.run_id = trace.spans[0].run_id = trace.spans[0].name = _MARKUP
    trace.spans[0].atv = {"replay_mode": "executed", "replay_provider": _MARKUP}
    findings = [
        Issue(type="duplicate_prompt", message="Repeat", message_zh="重复"),
        Issue(type="duplicate_prompt", message=_MARKUP, severity="error"),
        Issue(type="duplicate_prompt", message="Last", message_zh="最后"),
    ]
    source = ExportSource(trace, findings=lambda: findings)
    document = export_html(source, tmp_path / "report.html", lang=lang).read_text("utf-8")
    assert _MARKUP not in document and "&lt;/script&gt;" in document
    assert 'data-issues="3"' in document
    blocks = _blocks(document)
    kind = "重复提示词" if lang == "zh-CN" else "duplicate_prompt"
    assert json.loads(blocks["issues-0"]) == [
        [kind, "重复" if lang == "zh-CN" else "Repeat", "warning"],
        [kind, _MARKUP, "error"],
    ]
    assert json.loads(blocks["issues-1"]) == [
        [kind, "最后" if lang == "zh-CN" else "Last", "warning"]
    ]
    assert json.loads(blocks["steps-0"])[0]["name"] == _MARKUP

    (script,) = re.findall(r"<script>(.*?)</script>", document, re.DOTALL)
    assert script == Path(paged.__file__).with_name("report.js").read_text("utf-8")
    assert "innerHTML" not in script and "ignoreBOM: true" in script
    digest = base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode("ascii")
    (policy,) = re.findall(r'http-equiv="Content-Security-Policy" content="([^"]+)"', document)
    assert "default-src 'none'" in policy
    assert re.findall(r"script-src [^;]+", policy) == [f"script-src 'sha256-{digest}'"]


def test_small_report_at_message_limit_stays_script_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paged, "PART_SIZE", len(_MARKUP))
    trace = _chat(_MARKUP)
    document = export_html(trace, tmp_path / "small.html").read_text("utf-8")
    assert "<script" not in document.lower() and "script-src" not in document
    assert "default-src 'none'" in document and _MARKUP not in document
    raw = document.rsplit("<pre>", 1)[1].split("</pre>", 1)[0]
    assert json.loads(unescape(raw)) == [trace.spans[0].model_dump(mode="json")]
