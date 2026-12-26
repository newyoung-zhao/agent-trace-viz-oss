# Run trends

Open the directory containing your traces, then choose **Insights → Run trends**. Opening a single file keeps sibling files outside the viewer.

To try the panel offline from a source checkout, generate fourteen fictional weather reports.

```sh
python examples/07_run_trends.py
agent-trace-viz examples/traces/trends
```

1. Choose **Latency** and select **Compare first and latest** to inspect the shorter instructions in the final run. The comparison uses the endpoints of the current filtered window.
2. Return to **Insights** and choose **Error rate**. Select a bar to inspect a run. The fifth and eleventh runs contain a forecast timeout.
3. Switch to **Tokens** or **Cost**. The ninth run has a dash because its model call omitted token counts.

Filter by run ID or filename and choose a window of 5, 10, 20, 50 or 100 runs. Hover over a bar for the exact time and metric. With keyboard focus on a bar, use the arrow keys, Home or End to explore, then Enter to open the run.

## Querying the API

The trend API uses the same file access rules as the run list.

```http
GET /api/trends?limit=20&query=weather
```

`query` optionally matches part of a run ID or filename, ignoring case. `total` counts eligible matches before applying `limit`, which defaults to 20 and accepts 2 through 100. A result can contain fewer runs, including none.

## Reading the series

The latest matching runs appear oldest first. The earliest span determines each start time, even when a child appears first in the file. Ties use run ID order. Copying a file or editing a note leaves its place in the series unchanged.

| Field | Meaning |
| --- | --- |
| `run_id`, `source_file` | Run ID and filename within the selected directory |
| `started_ns` | Start time in Unix nanoseconds, encoded as a decimal string to preserve precision |
| `duration_ms` | Wall-clock interval from the first start to the last effective end |
| `tokens` | Combined input and output token counts |
| `cost_usd` | Total reported and locally estimated cost in US dollars |
| `error_rate` | Fraction of spans with error status, computed as `error_count / span_count` |

A missing token count on any model call makes `tokens` null. A model call without a price makes `cost_usd` null independently. Explicit zeros remain zero. See [usage and cost](data-model.md#usage-and-cost) for pricing assumptions.

## Which files are skipped

Exclusion counts cover the whole accessible collection before applying the search filter. Each skipped file counts once.

- `excluded_invalid` counts files that could not be read or parsed.
- `excluded_empty` counts files without spans.
- `excluded_replays` counts [single-step replay snapshots](../replay.md), which include copied context.
- `excluded_sanitized` counts copies produced by `sanitize`, recognized by generated aliases, disabled content capture and a relative start time of zero. Ordinary recordings with content capture disabled remain eligible.
- `excluded_duplicates` counts remaining files whose run ID also appears in another readable recording. Filtering by filename cannot resolve conflicting IDs.

The response omits prompts, responses, notes, individual span names and error text. Run IDs and filenames remain visible.
