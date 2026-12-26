"""Smoke-test the offline comparison example without writing into examples/."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from agent_trace_viz.analyzers import run_analyzers
from agent_trace_viz.diff import align_runs
from agent_trace_viz.parser.loader import load_trace

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "05_compare_runs.py"


def test_reproducible_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ATV_PRICING_FILE", raising=False)
    write_examples = runpy.run_path(str(EXAMPLE))["write_examples"]
    paths = write_examples(tmp_path)
    repeat = write_examples(tmp_path / "repeat")
    assert [p.read_bytes() for p in paths] == [p.read_bytes() for p in repeat]
    assert write_examples(tmp_path) == paths

    before, after = map(load_trace, paths)
    assert before.run_id != after.run_id
    assert before.root_span_ids == after.root_span_ids == ["guide"]
    assert 0 < before.total_cost_usd < after.total_cost_usd
    assert before.total_duration_ms < after.total_duration_ms
    assert sum(s.input_tokens or 0 for s in before.spans) < sum(s.input_tokens or 0 for s in after.spans)
    assert not run_analyzers(before)
    assert [issue.type for issue in run_analyzers(after)] == ["excessive_repeat"]
    diff = align_runs(before, after)
    changes = {p.a_span_id: p.diff_type for p in diff.aligned_pairs}
    assert changes["guide"] == "identical"
    assert changes["plan"] == "prompt_changed"
    assert diff.only_in_a == [] and diff.only_in_b == ["hours_2", "hours_3"]

    paths[0].write_text("local edits", encoding="utf-8")
    with pytest.raises(FileExistsError, match="--output-dir"):
        write_examples(tmp_path)
    assert paths[0].read_text(encoding="utf-8") == "local edits"
