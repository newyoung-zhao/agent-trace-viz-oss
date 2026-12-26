"""Rule: the identical prompt sent to a model more than once in one run."""

from __future__ import annotations

import hashlib
from collections.abc import Callable

from agent_trace_viz.analyzers.base import Analyzer, Issue
from agent_trace_viz.parser.models import Span, TraceRun

MIN_REPEATS = 2
PROMPT_EVENTS = ("gen_ai.system.message", "gen_ai.user.message", "gen_ai.tool.message")


def prompt_fingerprint(span: Span) -> bytes | None:
    """Hash the ordered prompt messages that were sent to the model."""
    if span.atv.get("content_capture") == "disabled":
        return None
    digest = hashlib.sha256()
    found = False
    for event in span.events:
        if event.name not in PROMPT_EVENTS:
            continue
        body = event.body or {}
        content = body.get("content")
        if found:
            digest.update(b"\n")
        digest.update(f"{event.name}:{content!r}".encode())
        found = True
    return digest.digest() if found else None


MODEL_OPERATIONS = {"chat", "text_completion", "generate_content"}


class DuplicatePromptRule(Analyzer):
    """Flag repeated identical prompts as a caching or dedup opportunity."""

    name = "duplicate_prompt"

    def analyze(
        self,
        trace: TraceRun,
        *,
        fingerprint_for: Callable[[Span], bytes | None] = prompt_fingerprint,
    ) -> list[Issue]:
        groups: dict[tuple[str, bytes], list[Span]] = {}
        for span in trace.spans:
            if span.operation not in MODEL_OPERATIONS:
                continue
            fingerprint = fingerprint_for(span)
            if not fingerprint:
                continue
            model = str(
                span.attributes.get("gen_ai.request.model")
                or span.attributes.get("gen_ai.response.model")
                or "unknown"
            )
            groups.setdefault((model, fingerprint), []).append(span)

        issues: list[Issue] = []
        repeated = (item for item in groups.items() if len(item[1]) >= MIN_REPEATS)
        for (model, _fingerprint), spans in sorted(
            repeated, key=lambda kv: min(s.start_time_ns for s in kv[1])
        ):
            ordered = sorted(spans, key=lambda s: s.start_time_ns)
            first = ordered[0]
            tokens = sum((s.input_tokens or 0) for s in ordered)
            issues.append(
                Issue(
                    span_id=first.span_id,
                    type="duplicate_prompt",
                    severity="info",
                    message_zh=f"向 {model} 重复发送了 {len(ordered)} 次相同提示词，共输入 {tokens:,} Token。建议缓存或去重。",
                    message=(
                        f"the same prompt was sent to '{model}' {len(ordered)} times "
                        f"({tokens:,} input tokens in total) — identical requests can usually "
                        "be cached or deduplicated"
                    ),
                )
            )
        return issues
