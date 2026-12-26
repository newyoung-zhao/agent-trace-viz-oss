# Security policy

## Reporting a problem

Contact the repository maintainer privately through an agreed channel. Include the affected version or commit, a minimal example using fictional data, the impact and any suggested mitigation. Keep credentials, private endpoints and unredacted traces out of issues and pull requests.

## Local viewer

The viewer binds to `127.0.0.1`. It has no user authentication. Run it on a trusted machine and avoid exposing its port through a public tunnel or proxy. Stop the server when you finish.

Opening one file limits browsing, trends, live tail, notes and exports to that trace and replays explicitly created from it in the current viewer session. Opening a directory lets the viewer read regular `.jsonl` files directly inside it. It skips symbolic links. Choose a dedicated directory when comparing runs.

Notes are written back to the original JSONL file. Viewer exports remain in the adjacent `exports/` directory after shutdown. Download links only work for unchanged reports generated during the current server session.

## Data handling

By default, viewing, analysis, import, local replay and exports work offline. An instrumented application still runs its own model and tool calls. The examples use local data by default. The LangChain example's `--real` option sends an example prompt to the configured provider and may incur charges.

Collectors can record prompts, responses, tool inputs and outputs, metadata and errors. Use `capture_content=False` on the LangChain, LangGraph or LlamaIndex collector to reduce stored content. Run IDs, names and other operational fields can still identify an application. Keep sensitive data out of them.

Review every trace and exported report before sharing. HTML and JSON reports can contain full payloads. CSV and Markdown can include step names, errors and findings. Store credentials in environment variables and keep local artifacts out of version control.

## Preparing a structural copy

Run `agent-trace-viz sanitize run.jsonl -o review.jsonl` to write a separate file. Choose a fresh filename and review the output locally. The command uses new identifiers and numbered aliases within that file. It omits events, prompts, responses, notes, original names, absolute timestamps, reported prices, error details and unspecified extra fields. It refuses an existing destination, including a symbolic link.

The remaining operations, call graph, status, relative times and token counts can identify a workload. The copy cannot support full content checks or reproduce original pricing. The command does not modify the source, earlier reports or version history. Keep the originals private and use fictional data when filing issues.

## Live replay

The viewer requires both `--allow-deepseek` and a server-side `DEEPSEEK_API_KEY` for the DeepSeek option. A user must select it and submit the request. The CLI sends immediately when invoked with `replay --provider deepseek`. Use a trusted local machine. Other processes on that machine can access a running viewer. Keep the feature disabled outside a dedicated session and stop the server afterwards.

Review all turns, including tool context and historical assistant text, before sending anything. Never place credentials in prompts. Use a private file and `--prompt-file` to avoid putting sensitive user text into shell history. Tool execution is disabled. A new replay file contains the selected exchange and copies of the rest of the original trace, which may include sensitive content. Treat imported OTLP files and replay copies as private. See [Replay](docs/replay.md).
