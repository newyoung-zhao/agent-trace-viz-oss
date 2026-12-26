"""Example 03: demo travel-planner trace generator (offline, no API key).

Writes examples/traces/travel_planner.jsonl — a fictional run where an agent
checks the weather and then plans a weekend trip. Everything is mocked; no API
key or network is required. The span ids and timestamps differ on every run, so
the file itself is gitignored; run this script to (re)generate it.

The same generator backs `agent-trace-viz demo`, so the example and the CLI
never drift apart.
"""

from __future__ import annotations

from pathlib import Path

from agent_trace_viz.demo import write_demo_trace


def main() -> None:
    output = write_demo_trace(
        Path(__file__).resolve().parent / "traces" / "travel_planner.jsonl", overwrite=True
    )
    print(f"demo trace written to {output}")

    from agent_trace_viz.parser.loader import load_trace

    trace = load_trace(output)
    print(
        f"run {trace.run_id}: {trace.n_spans} spans, "
        f"{trace.total_duration_ms:.1f} ms, ${trace.total_cost_usd:.6f}"
    )


if __name__ == "__main__":
    main()
