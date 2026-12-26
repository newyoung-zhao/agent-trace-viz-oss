"""Fictional traces for offline inspection and single-step replay."""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from agent_trace_viz.collectors.manual import ManualCollector
from agent_trace_viz.parser.models import Span, SpanEvent

DEFAULT_RUN_ID = "travel_planner_demo"


def write_demo_trace(
    output: str | Path,
    *,
    run_id: str = DEFAULT_RUN_ID,
    step_delay: float = 0.035,
    overwrite: bool = False,
    replay_lang: str | None = None,
) -> Path:
    """Publish a complete demo trace without truncating an existing file."""
    target = Path(output).expanduser().absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and (target.exists() or target.is_symlink()):
        raise FileExistsError(f"{target} already exists")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".atv-") as folder:
        temp = Path(folder) / "trace.jsonl"
        if replay_lang is None:
            _record(ManualCollector(temp, run_id=run_id), step_delay)
        else:
            if replay_lang not in MUSEUM:
                raise ValueError("expected en or zh-CN")
            name = MUSEUM[replay_lang].name if run_id == DEFAULT_RUN_ID else run_id
            _museum(temp, name, replay_lang)
        if overwrite:
            # Replace the directory entry, never the destination of a symlink.
            os.replace(temp, target)
        else:
            os.link(temp, target)
    return target


def _record(collector: ManualCollector, step_delay: float) -> None:
    def pause(units: int) -> None:
        if step_delay > 0:
            time.sleep(step_delay * units)

    question = "Plan a weekend in Beijing. I prefer museums and parks."
    forecast = "Cloudy, 18 °C on Saturday. Clear, 22 °C on Sunday."
    attractions = "Palace Museum, Jingshan Park, Summer Palace"
    itinerary = (
        "Saturday: visit the Palace Museum and walk to Jingshan Park. "
        "Sunday: explore the Summer Palace in the sunshine."
    )
    weather_args = {"city": "Beijing"}
    search_args = {"city": "Beijing", "interests": ["museums", "parks"]}

    with collector.span(
        "Weekend planner",
        operation="invoke_agent",
        attributes={"gen_ai.agent.name": "travel_planner"},
    ) as root:
        root.add_message("user", question)
        with collector.span("Plan the trip", model="gpt-4o-mini", provider="openai") as plan:
            plan.add_message("user", question)
            pause(3)
            plan.add_message(
                "assistant",
                "First, check the forecast.",
                tool_calls=[{"id": "call_01", "name": "get_weather", "arguments": weather_args}],
            )
            plan.set_tokens(142, 38)
        with collector.span(
            "Get weather",
            operation="execute_tool",
            attributes={"gen_ai.tool.name": "get_weather", "gen_ai.tool.call.id": "call_01"},
        ) as weather:
            weather.add_tool_input(weather_args)
            pause(2)
            weather.add_message("tool", forecast, tool_call_id="call_01")
        with collector.span("Choose activities", model="gpt-4o-mini", provider="openai") as choose:
            choose.add_message("user", question)
            choose.add_message("tool", forecast, tool_call_id="call_01")
            pause(4)
            choose.add_message(
                "assistant",
                "Find museums and parks.",
                tool_calls=[
                    {"id": "call_02", "name": "search_attractions", "arguments": search_args}
                ],
            )
            choose.set_tokens(168, 96)
        with collector.span(
            "Search attractions",
            operation="execute_tool",
            attributes={"gen_ai.tool.name": "search_attractions", "gen_ai.tool.call.id": "call_02"},
        ) as search:
            search.add_tool_input(search_args)
            pause(3)
            search.add_message("tool", attractions, tool_call_id="call_02")
        with collector.span("Draft itinerary", model="gpt-4o-mini", provider="openai") as draft:
            draft.add_message("user", question)
            draft.add_message("tool", forecast, tool_call_id="call_01")
            draft.add_message("tool", attractions, tool_call_id="call_02")
            pause(6)
            draft.add_message("assistant", itinerary)
            draft.set_tokens(205, 152)
        root.add_message("assistant", itinerary)


@dataclass(frozen=True)
class ExampleUsage:
    duration_ns: int
    inputs: int
    outputs: int
    cost: float


CLOSING = ExampleUsage(640_000_000, 44, 12, 0.00016)
LAST_ENTRY = ExampleUsage(380_000_000, 49, 4, 0.00013)


@dataclass(frozen=True)
class Museum:
    name: str
    lookup: str
    step: str
    hours: str
    question: str
    answer: str
    followup: str


MUSEUM = {
    "en": Museum(
        "Museum visit",
        "Check hours",
        "Answer visitor",
        "Closing time is 18:00. Last entry is at 17:30.",
        "When does the museum close?",
        "The museum closes at 18:00.",
        "When is last entry? Give only the time.",
    ),
    "zh-CN": Museum(
        "博物馆参观计划",
        "查询开放时间",
        "回答访客",
        "博物馆 18:00 闭馆，17:30 停止入馆。",
        "博物馆几点闭馆？",
        "博物馆 18:00 闭馆。",
        "最晚几点入馆？只回答时间。",
    ),
}


def museum_example(span: Span) -> Museum | None:
    """Only offer the scripted exercise on the built-in sample."""
    lang = span.atv.get("museum_demo")
    return MUSEUM.get(lang) if isinstance(lang, str) and span.model == "museum-demo" else None


def _museum(path: Path, run_id: str, lang: str) -> None:
    sample = MUSEUM[lang]
    # A fixed fictional clock keeps the example identical across installations.
    start = 1_735_732_800_000_000_000
    lookup = start + 160_000_000
    chat = start + 200_000_000
    end = chat + CLOSING.duration_ns

    def message(role: str, text: str, stamp: int) -> SpanEvent:
        return SpanEvent(
            name=f"gen_ai.{role}.message", timestamp_ns=stamp, body={"role": role, "content": text}
        )

    root = Span(
        run_id=run_id,
        span_id="visit",
        name=sample.name,
        operation="invoke_agent",
        start_time_ns=start,
        end_time_ns=end,
        status="ok",
    )
    tool = Span(
        run_id=run_id,
        span_id="hours",
        parent_span_id="visit",
        name=sample.lookup,
        operation="execute_tool",
        status="ok",
        start_time_ns=start + 20_000_000,
        end_time_ns=lookup,
        attributes={"gen_ai.tool.name": "museum_hours"},
        events=[message("tool", sample.hours, lookup)],
    )
    answer = Span(
        run_id=run_id,
        span_id="answer",
        parent_span_id="visit",
        name=sample.step,
        operation="chat",
        status="ok",
        start_time_ns=chat,
        end_time_ns=end,
        attributes={
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "demo",
            "gen_ai.request.model": "museum-demo",
            "gen_ai.response.model": "museum-demo",
            "gen_ai.response.finish_reasons": ["stop"],
            "gen_ai.usage.input_tokens": CLOSING.inputs,
            "gen_ai.usage.output_tokens": CLOSING.outputs,
        },
        atv={
            "input_message_count": 2,
            "museum_demo": lang,
            "cost_source": "reported",
            "cost_usd": CLOSING.cost,
        },
        events=[
            message("system", sample.hours, chat),
            message("user", sample.question, chat),
            message("assistant", sample.answer, end),
        ],
    )
    path.write_text(
        "".join(s.model_dump_json() + "\n" for s in (root, tool, answer)), encoding="utf-8"
    )
