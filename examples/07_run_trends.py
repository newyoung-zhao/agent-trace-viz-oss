"""Create 14 fictional weather runs for Insights. No tool or provider is called."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path

from agent_trace_viz.parser.models import Span, SpanEvent

LATENCIES_MS = (1640, 1790, 1520, 1870, 2560, 1740, 1490, 1210, 1080, 1170, 1920, 1030, 890, 960)


def _record(day: int, duration_ms: int) -> list[Span]:
    run_id = f"weather-{day:02d}"
    start = 1_600_000_000_000_000_000 + day * 86_400_000_000_000
    end = start + duration_ms * 1_000_000
    failed = day in (5, 11)
    split = start + (1_100 if failed else 270) * 1_000_000
    forecast = "Forecast unavailable" if failed else "Dry and sunny"
    compact = day > 7
    question = "Should I bring an umbrella to Riverton?"
    instruction = "Answer in one sentence." if compact else "Explain the forecast in detail."
    answer = "Try again later." if failed else "No umbrella needed."
    if not compact and not failed:
        answer += " The local forecast calls for clear skies with no rain expected."
    usage: dict[str, object] = {"gen_ai.request.model": "gpt-4o-mini"}
    if day != 9:
        usage["gen_ai.usage.input_tokens"] = (41 if compact else 86) + day % 4
        usage["gen_ai.usage.output_tokens"] = 6 if failed or compact else 23 + day % 3
    return [
        Span(
            run_id=run_id,
            span_id="guide",
            name="Weather guide",
            operation="invoke_agent",
            start_time_ns=start,
            end_time_ns=end,
            status="ok",
        ),
        Span(
            run_id=run_id,
            span_id="weather",
            parent_span_id="guide",
            name="Check forecast",
            operation="execute_tool",
            start_time_ns=start,
            end_time_ns=split,
            status="error" if failed else "ok",
            error={"message": "Timeout"} if failed else None,
            attributes={"gen_ai.tool.name": "forecast"},
            events=[
                SpanEvent(name="gen_ai.tool.input", timestamp_ns=start, body={"city": "Riverton"}),
                SpanEvent(
                    name="gen_ai.tool.message", timestamp_ns=split, body={"content": forecast}
                ),
            ],
        ),
        Span(
            run_id=run_id,
            span_id="answer",
            parent_span_id="guide",
            name="Write advice",
            operation="chat",
            start_time_ns=split,
            end_time_ns=end,
            status="ok",
            attributes=usage,
            atv={"input_message_count": 2, "framework": "synthetic"},
            events=[
                SpanEvent(
                    name=f"gen_ai.{role}.message",
                    timestamp_ns=timestamp,
                    body={"role": role, "content": content},
                )
                for role, timestamp, content in [
                    ("system", split, instruction),
                    ("user", split, f"{question} Forecast: {forecast}."),
                    ("assistant", end, answer),
                ]
            ],
        ),
    ]


def write_examples(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for day, duration_ms in enumerate(LATENCIES_MS, start=1):
        spans = _record(day, duration_ms)
        path = directory / f"{spans[0].run_id}.jsonl"
        data = "".join(s.model_dump_json() + "\n" for s in spans).encode()
        try:
            with path.open("xb") as output:
                output.write(data)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
                raise FileExistsError(
                    "Choose a new --output-dir to keep existing traces."
                ) from None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).parent / "traces" / "trends"
    parser.add_argument("--output-dir", type=Path, default=default)
    directory = parser.parse_args().output_dir
    write_examples(directory)
    print(shlex.join(["agent-trace-viz", str(directory)]))
    print("Open Insights and compare the first and latest runs. Check the gap in Token usage.")


if __name__ == "__main__":
    main()
