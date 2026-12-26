"""Parent/child index: flat spans -> decision tree forest."""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_trace_viz.parser.models import Span, TraceRun


@dataclass
class SpanNode:
    span: Span
    children: list[SpanNode] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            **self.span.model_dump(mode="json"),
            "cost_usd": self.span.cost_usd,
            "children": [c.to_dict() for c in self.children],
        }


def build_forest(trace: TraceRun) -> list[SpanNode]:
    """Return root nodes; children are linked by parent_span_id and time-ordered."""
    nodes = {s.span_id: SpanNode(span=s) for s in trace.spans}
    roots: list[SpanNode] = []
    for span in trace.spans:
        node = nodes[span.span_id]
        if span.parent_span_id and span.parent_span_id in nodes:
            nodes[span.parent_span_id].children.append(node)
        else:
            roots.append(node)
    for node in nodes.values():
        node.children.sort(key=lambda c: c.span.start_time_ns)
    roots.sort(key=lambda r: r.span.start_time_ns)
    return roots
