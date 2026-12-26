# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.3.0 — Unreleased

### Added

- Browse large standalone HTML reports offline in compressed pages. Jump to a message section or inspect the original step JSON without expanding every step.
- Read long replies on demand in the viewer. The records API supports previews and revision-checked message sections while keeping full records available.
- Save single-step replays and export HTML, JSON, CSV and Markdown from compact indexes. Writers check for recording changes before publishing. Replay prints the comparison without loading both recordings again.
- Reuse validated steps after a complete JSONL append. Recheck the existing bytes before indexing the new lines.
- Compare large traces in pages, filter changes across the whole run and keep the replayed step visible. The CLI also uses compact indexes for large files. Full Diff API responses for large recordings stream the original JSON format.

- Open large traces with an in-memory index shared by the CLI and viewer. Fetch individual messages on demand, browse paged JSON and issues, and search content in batches.
- Follow the Replay and Diff walkthrough in either language with `demo --replay --lang en` or `--lang zh-CN`. Two fictional exchanges show the same edits and metrics in the browser and terminal.
- Review chronological latency, token usage, cost and step error rates in Insights. Choose the first and last runs in a window for comparison. Replay copies are excluded.
- Browse long timelines and call trees with windowed rows and keyboard navigation. Deep trees use the flat span list.
- Capture LlamaIndex Core 0.14 callbacks with the optional `llamaindex` extra. Run the local tool and model example without a provider.

- Edit system or user messages and replay a single model step from the browser or CLI. Start with an offline preview or explicitly select the DeepSeek integration.
- Compare highlighted prompt and reply changes with step-level metrics. Use recorded inputs and replay references to follow repeated calls across reordering. Ambiguous matches are marked.
- Import local OTLP/JSON and JSONL batches with `import-otel`. Each trace ID gets a separate file.
- Compare elapsed time, token counts, estimated costs and errors. Use `diff --changed-only` to focus on changed content and added or removed steps. Try the offline museum example in `examples/05_compare_runs.py`.
- Create a structural copy with `sanitize` and review it locally before sharing. Identifiers are replaced and payloads are removed.
- Request Simplified Chinese in `analyze` and `diff` with `--lang zh-CN`.
- Switch between English and Simplified Chinese across the viewer and HTML reports. Export a Chinese report with `agent-trace-viz export run.jsonl --lang zh-CN`.
- Estimate DeepSeek Flash costs using cache hits and the recorded call time. See the trace details for pricing assumptions.
- Start an offline six-span session with `agent-trace-viz demo --open`. Use `--no-browser` or choose a port. Replacing the demo file requires `--force`.
- Explore the revised eight-view interface with a responsive run list, keyboard controls and a span detail drawer. The README walkthroughs use localized UI and prompts.

### Fixed

- Account for duration-only records and tightly overlapping calls. Reduce repeated work for deep and wide traces.
- Skip token or cost deltas when records are incomplete. Avoid reporting absent tool payloads as identical inputs or empty responses.
- Limit single-file sessions to the selected recording across browsing, exports, notes and live streams. Serve API documentation locally and preserve split UTF-8 characters while tailing a file.
- Apply capture settings to tool arguments, errors and metadata. Avoid treating omitted content as repeated requests. Keep explicitly reported zero usage and warn about incomplete cost totals.
- Count overlapping children once for self time. Align repeated steps within the same parent and detect changed arguments even when text stays the same.
- Reject invalid prices, cyclic traces and non-finite values. Keep payloads out of malformed record errors.
- Build the viewer from the source distribution and fail if assets are missing. Use `scripts/check_install.py` to verify a non-editable installation outside the source tree.
