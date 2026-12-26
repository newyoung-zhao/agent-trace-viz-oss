# Import OpenTelemetry GenAI traces

Import an existing trace export on your machine. The importer reads local files and needs no OpenTelemetry SDK, collector, account or model connection.

```bash
agent-trace-viz import-otel traces.json -o imported
agent-trace-viz imported
```

Use one [OTLP/JSON](https://opentelemetry.io/docs/specs/otlp/#json-protobuf-encoding) trace request, or a JSONL file with one complete request per nonblank line. Each request contains `resourceSpans` → `scopeSpans` → `spans`. Binary protobuf, log exports and live streams are outside this importer’s scope.

## Try a synthetic run

Save this example as `traces.json` and run the commands above.

```json
{
  "resourceSpans": [{
    "scopeSpans": [{
      "spans": [{
        "traceId": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "spanId": "1111111111111111",
        "name": "chat gpt-4o-mini",
        "startTimeUnixNano": "1700000000000000000",
        "endTimeUnixNano": "1700000000125000000",
        "status": {"code": 1},
        "attributes": [
          {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
          {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o-mini"}},
          {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "100"}},
          {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "20"}},
          {"key": "gen_ai.input.messages", "value": {"stringValue": "[{\"role\":\"user\",\"parts\":[{\"type\":\"text\",\"content\":\"What should I pack for rain?\"}]}]"}},
          {"key": "gen_ai.output.messages", "value": {"stringValue": "[{\"role\":\"assistant\",\"parts\":[{\"type\":\"text\",\"content\":\"A raincoat.\"}],\"finish_reason\":\"stop\"}]"}}
        ]
      }]
    }]
  }]
}
```

Open the 125 ms chat step to inspect its prompt, response and 120 tokens. The viewer estimates cost when it loads the file using the configured price table. Missing prices or usage leave the estimate unavailable.

## What the importer keeps

- Each distinct trace ID becomes one run in `otel-<lowercase-trace-id>.jsonl`, even when spans arrive across several batches. Import two traces to use Compare. The Python entry point `agent_trace_viz.otel.import_otel(source: Path, output: Path)` returns the sorted list of output paths.
- The importer preserves nanosecond timestamps, span names, status, parent IDs and error summaries. A child with an absent parent appears as a root. Trace IDs need 32 hexadecimal digits and span IDs need 16, with a nonzero value for each. Duplicate span IDs in one trace and parent cycles fail validation. [OTLP trace schema](https://github.com/open-telemetry/opentelemetry-proto/blob/main/opentelemetry/proto/trace/v1/trace.proto)
- Recognized [GenAI attributes](https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/) include model, provider, token counts, finish reasons, `gen_ai.system_instructions`, `gen_ai.input.messages`, `gen_ai.output.messages` and tool call arguments and results. Structured values may use nested OTLP arrays and key-value lists or JSON strings. The importer converts text, tool calls and tool responses into local events. Unsupported message parts get an omission marker.
- Older span events such as `gen_ai.user.message` and `gen_ai.choice` can supply missing message data. When only a sequence of messages is available on a successful call, the importer treats a final assistant message as the reply and keeps earlier assistant messages in the prompt. Check this boundary before replay. Importing alone never executes tools or sends prompts.

## Files and privacy

The importer validates every trace before publishing files. It writes each file atomically and refuses to replace existing files. Choose a new directory when reimporting the same trace IDs. The destination filesystem needs hard-link support.

The importer omits resource and scope metadata, transport headers, stack traces and unrelated attributes. It filters common credential fields, but prompts, tool data, names and error text can still contain sensitive information. Keep the source and imported files private. Create a separate sanitized copy and inspect it before sharing.

```bash
agent-trace-viz sanitize imported/otel-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.jsonl -o share.jsonl
```
