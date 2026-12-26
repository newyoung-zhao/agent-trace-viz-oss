# Trace data model

A UTF-8 JSONL file contains one run. Each non-empty line holds one span. Collectors append a span when its operation ends, so a child may appear before its parent. The example below is expanded for readability. Write it on a single line in a trace file.

```json
{
  "schema_version": "0.1",
  "run_id": "weekend",
  "span_id": "plan",
  "parent_span_id": null,
  "name": "Plan a trip",
  "operation": "chat",
  "start_time_ns": 1734710400000000000,
  "end_time_ns": 1734710402350000000,
  "duration_ms": 2350.0,
  "status": "ok",
  "attributes": {
    "gen_ai.request.model": "gpt-4o-mini",
    "gen_ai.usage.input_tokens": 120,
    "gen_ai.usage.output_tokens": 24
  },
  "events": [
    {
      "name": "gen_ai.user.message",
      "timestamp_ns": 1734710400100000000,
      "body": {"role": "user", "content": "Plan a weekend in Beijing."}
    }
  ],
  "atv": {"framework": "langchain", "content_capture": "full"}
}
```

The required span fields are `run_id`, `span_id`, `name` and `start_time_ns`. The parser derives a missing duration from the start and end timestamps. It preserves extra fields. Events require a name and timestamp and can carry a structured `body`. The `atv` object holds viewer metadata such as the framework, capture settings and notes.

Supported operations are `chat`, `generate_content`, `text_completion`, `execute_tool`, `invoke_agent`, `create_agent`, `invoke_workflow`, `chain`, `embeddings`, `retrieval` and `unknown`.

Run `agent-trace-viz validate run.jsonl` to check a file. The loader reports malformed records with their line numbers and rejects duplicate span IDs, multiple run IDs and parent cycles. A missing parent makes a span a root so partial traces remain readable. Use a distinct run ID for each file shown together in directory mode.

## Usage and cost

The [LangChain adapter](../integrations/langchain.md) records provider usage under `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens`. The parser applies local prices when loading a file. It prefers the response model and falls back to the request model.

| `atv.cost_source` | Meaning |
|---|---|
| `reported` | The trace supplied a valid numeric `atv.cost_usd`. The parser keeps it. |
| `computed` | Both token counts and model prices are available. |
| `unavailable` | Usage is incomplete or the model is unknown. The parser sets `cost_usd` to zero and records `cost_reason` as `missing_usage` or `unknown_model`. |

A total that includes unavailable costs can understate spending. To update estimates, point `ATV_PRICING_FILE` to a local YAML file using the [bundled pricing format](../../agent_trace_viz/data/pricing.yaml). Rates are in USD per 1,000 tokens.

DeepSeek Flash estimates use the [published rates](https://api-docs.deepseek.com/quick_start/pricing/) for cached and uncached input and output. The parser selects a rate period from the recorded start time in UTC. Weekday peak estimates do not account for Chinese public holidays. If a cache count is unavailable, the estimate treats all input as cache misses. See `atv.cost_estimate` for assumptions. The result is a local estimate and can differ from a provider invoice.

### Missing counts and prices

Run metadata and JSON report totals include `token_coverage` and `cost_coverage`. Each is `complete`, `partial` or `missing`. Numeric totals sum the available records. A reported zero counts as present. If either input or output usage is missing for a model step, the combined token count is incomplete. A reported cost can be present even when usage is missing. Compare skips the corresponding delta if either run is incomplete.

## Reading the timeline

- **Self time** measures time outside the direct children's intervals. Overlapping calls count once, and only time inside the parent window counts.
- **Critical path** starts at the longest root and follows the slowest child at each level. This heuristic helps locate slow steps in nested calls.
- **Latency percentiles** show p50 and p95 by operation, model and tool.

## Comparing runs

Run `agent-trace-viz diff before.jsonl after.jsonl` or open a directory containing both files and choose **Compare**.

The [comparison guide](comparison.md) explains how parent paths, replay references, input evidence and chronology determine the pairing. The API includes `match_basis` and `ambiguous` on each pair. A matching score only reflects the recorded fields.

The diff API keeps the highest-priority change in `diff_type` and lists every detected category in `changed_fields`. Missing parents are treated as roots. Aligned content ignores elapsed time and transient call IDs. The separate `duration_ms_a` and `duration_ms_b` values measure the wall-clock window of each recording. Parallel child durations can overlap. For records without an end timestamp, the loader uses the supplied duration if present.

## Replay metadata

Collectors record the number of input messages in `atv.input_message_count` when the boundary is known. The count covers message events only. Explicit batches are excluded. A replay links each copied or executed span to its parent recording through `atv.replay_of.run_id` and `atv.replay_of.span_id`. Exactly one step has `atv.replay_mode` set to `executed`, the others use `copied`. The executed step keeps its position on the source timeline. Its measured duration and actual `atv.replay_started_ns` determine timing and time-based pricing. See [Replay](../replay.md).

## Structural findings

Run `agent-trace-viz analyze run.jsonl` to apply the local rules.

| Rule | Detects |
|---|---|
| `excessive_repeat` | Three or more consecutive calls to the same tool with identical arguments under one parent |
| `excessive_retry` | Three or more consecutive executions of the same non-tool step under one parent |
| `context_overflow` | Peak input plus output tokens for a chat call reaching 80% of a known model's context window |
| `silent_tool_failure` | A failed tool or empty tool result followed by another step |
| `error_cascade` | Two or more failures under the same parent step |
| `latency_outlier` | A step unusually slow compared with peers of the same operation and name |
| `duplicate_prompt` | Repeated prompt content for the same model |

Content-dependent checks have less evidence when capture is disabled. For a subset of rules, pass a tuple of rule instances to `run_analyzers(trace, rules=...)`.
