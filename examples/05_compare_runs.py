"""Compare two fictional museum guides with the same answer and different costs.

Run ``python examples/05_compare_runs.py`` and open ``agent-trace-viz examples/traces/``.
In Compare, inspect "Plan lookup" in A and B. B asks the same source three times.
All events, timings and usage counts are synthetic. No model or tool is invoked.
"""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from typing import Any

from agent_trace_viz.parser.models import Operation, Span, SpanEvent


def _usage(inputs: int, outputs: int) -> dict[str, Any]:
    # A bundled price row lets the normal parser estimate both runs locally.
    return {
        "gen_ai.request.model": "gpt-4o-mini",
        "gen_ai.usage.input_tokens": inputs,
        "gen_ai.usage.output_tokens": outputs,
    }


def _run(after: bool) -> list[Span]:
    base_ns = 1_735_689_600_000_000_000 + (60_000_000_000 if after else 0)
    run_id = "hours_b_after" if after else "hours_a_before"

    def step(
        sid: str, name: str, op: Operation, start_ms: int, end_ms: int,
        events: list[tuple[str, dict[str, Any]]], attrs: dict[str, Any] | None = None,
    ) -> Span:
        start = base_ns + start_ms * 1_000_000
        end = base_ns + end_ms * 1_000_000
        return Span(
            run_id=run_id, span_id=sid, parent_span_id=None if sid == "guide" else "guide",
            name=name, operation=op, start_time_ns=start, end_time_ns=end, status="ok",
            attributes=attrs or {}, atv={"framework": "synthetic"},
            events=[
                SpanEvent(name=f"gen_ai.{kind}", body=body,
                          timestamp_ns=end if i == len(events) - 1 else start)
                for i, (kind, body) in enumerate(events)
            ],
        )

    question = "When does the Riverton Clock Museum open on Saturday?"
    answer = "The museum opens at 10 am on Saturday."
    user = {"role": "user", "content": question}
    reply = {"role": "assistant", "content": answer}
    instruction = (
        "Verify opening hours by calling lookup_hours three times for the same day."
        if after else "Call lookup_hours once and use the result."
    )
    arguments = {"museum": "Riverton Clock Museum", "day": "Saturday"}
    calls = [
        {"id": f"call_{i + 1}", "name": "lookup_hours", "arguments": arguments}
        for i in range(3 if after else 1)
    ]
    plan_end = 500 if after else 300
    finish = 1800 if after else 1000
    spans = [
        step("guide", "Museum guide", "invoke_agent", 0, finish,
             [("user.message", user), ("assistant.message", reply)]),
        step("plan", "Plan lookup", "chat", 20, plan_end, [
            ("system.message", {"role": "system", "content": instruction}),
            ("user.message", user),
            ("assistant.message", {"role": "assistant", "content": "", "tool_calls": calls}),
        ], _usage(112, 78) if after else _usage(96, 30)),
    ]
    history: list[tuple[str, dict[str, Any]]] = [("user.message", user)]
    start = plan_end + 20
    for i, call in enumerate(calls, start=1):
        result = {"role": "tool", "content": "Saturday 10 am to 5 pm", "tool_call_id": call["id"]}
        spans.append(step(
            f"hours_{i}", "Check museum hours", "execute_tool", start, start + 180,
            [("tool.input", arguments), ("tool.message", result)],
            {"gen_ai.tool.name": call["name"], "gen_ai.tool.call.id": call["id"]},
        ))
        history.append(("tool.message", result))
        start += 200
    spans.append(step("answer", "Write answer", "chat", start, finish - 20,
                      [*history, ("assistant.message", reply)], _usage(228 if after else 132, 20)))
    return spans


def write_examples(directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    before, after = directory / "05_before.jsonl", directory / "05_after.jsonl"
    # The viewer lists the newest file first. Keep A on the left by default.
    for path, regression in ((after, True), (before, False)):
        data = "".join(span.model_dump_json() + "\n" for span in _run(regression)).encode()
        try:
            with path.open("xb") as handle:
                handle.write(data)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
                raise FileExistsError(f"{path} already exists. Choose another --output-dir.") from None
    return before, after


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "traces")
    before, after = write_examples(parser.parse_args().output_dir)
    print("Same answer, two extra lookups. Compare 'Plan lookup' and reuse the first result.")
    print(shlex.join(["agent-trace-viz", "diff", str(before), str(after)]))
    print(shlex.join(["agent-trace-viz", "analyze", str(after)]))
    print(shlex.join(["agent-trace-viz", str(before.parent)]))


if __name__ == "__main__":
    main()
