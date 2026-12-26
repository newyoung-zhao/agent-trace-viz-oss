# Working with long recordings

Open a directory to compare two JSONL files with different run IDs. Open a single file if only that recording and replays created in the session should be visible.

## What stays in memory

The viewer switches to compact headers when a file reaches 2 MiB or 1,000 steps. It validates every line, records byte offsets and keeps the fields needed for the timeline, totals and diagnostics. Open a step to read the messages from the source file. The initial timeline uses a dictionary for repeated labels. Raw shows 25 records per page.

After appending complete, newline-terminated records, refresh the viewer. An update checks the file identity and hashes the old bytes in blocks. Only appended records need parsing when the prefix is intact. The viewer checks the combined parent graph again, including steps whose parents arrived later. Changing an old line, replacing the file, truncating it or losing a line boundary triggers a fresh load. A malformed partial record may make the file temporarily unavailable until the writer finishes the line.

The index belongs to one viewer process. No database or index file is created. A directory keeps small catalog entries and a limited set of recent indexes. Restarting the process or reopening an evicted recording requires another scan. The size of the index still grows with step count.

## Comparing runs

Diff compares the complete recordings before slicing rows. It stores fingerprints of normalized field groups and request inputs, match reasons, ambiguity flags and changed positions. Message bodies are read for the current page and the pinned replay pair. Changing either file invalidates the alignment. Switching pages or filtering an unchanged pair reuses it.

- **Changes only** shows changed pairs followed by steps found on one side. The filter applies before paging.
- **Inspect** expands the recorded inputs and outputs for a pair. Select the left or right step to read that side's complete record.
- To print only differences, run `agent-trace-viz diff before.jsonl after.jsonl --changed-only`. If either file is at least 2 MiB, the CLI collects field fingerprints during its first scan.

Timing and price changes appear in the metrics. They do not, by themselves, count as message changes. Missing coverage stays visible.

## Saving a replay or report

Replay reads the selected conversation and writes a new JSONL recording in the original file order. Only the selected model step runs. The other steps keep their content and carry a copy marker. The CLI uses the original step summaries and the new result to print the comparison. The viewer indexes the new recording separately so you can open either side.

The viewer reuses its index for reports. A CLI export builds one for that command. Choose a format based on what you need to inspect.

- **CSV** uses the indexed columns and reads individual records for missing fields such as error details.
- **Markdown** lists all steps and reads the original errors for its error table.
- **JSON** preserves the recording order and includes full messages, computed prices and findings.
- **HTML** keeps the complete recording in a single file. Reports with at least 1,000 steps, a source file of at least 2 MiB or a text message over 4,096 characters use the paged reader. Small reports retain their script-free layout.

### Reading a large HTML file

Open the downloaded file in a browser with JavaScript and `DecompressionStream` enabled. The reader and all compressed data are embedded in the file. No network connection or local service is needed. The report policy allows only the bundled script by its hash. The reader treats recorded payloads as text.

Choose a page number or use **Last** to jump to the final 50 steps. Findings have their own page controls. Expand a step to read its JSON. For long text, select a message and enter a section number. Choose **Step JSON** to inspect the entire record in parts, including timestamps at their original precision. Closing the step releases its expanded view. Changing pages replaces the previous rows. The compressed file still occupies memory, so the size and compressibility of the recording matter.

### Reading long replies in the local viewer

For an indexed recording the **Events** panel requests a preview, then loads just the section you choose. **Copy section** copies the visible characters. **Raw** marks partial records as previews. Load full JSON explicitly if you need all the fields together. The server still decodes the selected JSONL line when reading a section. One very large line can therefore increase server memory and seek time.

Memory usage depends on step count, findings and the size of individual records. Extra passes can increase export time on slow storage. Keep the source stable during a save. Each writer stages the complete output beside its destination and rechecks the source before publishing. If the recording changes, refresh and retry. An existing report remains available until the replacement succeeds. Replay always requires a new file.

## Local API

Pass run IDs as URL-encoded values. This example returns up to 50 changed rows starting at the first result.

```http
GET /api/diff?a=outbound&b=return&changed_only=true&offset=0&limit=50
```

The limit accepts 1–100. The response includes the following fields.

| Field | Meaning |
| --- | --- |
| `counts` | Whole-run counts for aligned and changed pairs and the steps unique to each side |
| `total` | Number of rows after filtering, before paging |
| `metrics_a`, `metrics_b` | Full-run time, tokens, cost, errors and coverage |
| `aligned_pairs`, `only_in_a`, `only_in_b` | Current page in that order |
| `spans_a`, `spans_b` | Complete records for the page plus any pinned replay pair |
| `replay_pair` | The executed replay match, or null |

Omitting paging and filtering returns the original complete JSON response. The server streams it for compact traces. Clients that decode it all at once still need memory for the full response.

`GET /api/runs/{run_id}/overview` keeps its row format by default. With `?layout=columns`, read `vectors[field][i]` and, if that field has a dictionary, use the value to index `dictionary[field]`. Parent references use row numbers, −1 for roots and a string ID for a missing parent.

### Requesting a message section

Use `GET /api/runs/{run_id}/records?span_id={span_id}&preview=true` to read a step. Without the preview option the API still returns full records. Each preview contains up to 4,096 Unicode code points per event and 65,536 across the request. Metadata and attributes remain intact.

For a shortened message, take `event_index`, `end` and `total` from `previews[].events[]`. Request `GET /api/runs/{run_id}/records/content` with the step ID in `span_id`, the event index in `event_index`, the response's `revision`, and `offset` set to the previous exclusive end. The optional `limit` accepts 1–65,536. Structured content is a formatted JSON string. A 409 response means the source changed. Refresh the preview before continuing.
