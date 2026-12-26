# agent-trace-viz

**Debug an AI agent from a local recording.** Follow a prompt through model and tool calls, replay one request, or compare two runs to see why the same answer took more time or tokens. The viewer and CLI work with JSONL files.

[简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [Connect your agent](#connect-your-agent) · [Privacy](#privacy-and-limits) · [Contributing](#contributing) · [MIT](LICENSE)

![Offline replay of a museum question. Compare shows the prompt change from closing time to last entry and the reply change from 18:00 to 17:30.](docs/images/replay-diff.gif)

*The museum demo uses scripted answers, timings, token counts and costs. [Open the GIF](docs/images/replay-diff.gif) or [follow the text walkthrough](docs/replay.md).*

## Quick start

Use Python 3.10 or later. On macOS or Linux, clone the project and start the offline demo. If you already have a [checkout](docs/quickstart.md#install-from-a-checkout), skip the first two commands.

```bash
git clone https://github.com/newyoung-zhao/agent-trace-viz-oss.git
cd agent-trace-viz-oss
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
agent-trace-viz doctor
agent-trace-viz demo museum.jsonl --replay --lang en --open
```

Look for `viewer ready` in the doctor output. Framework adapters are optional. The browser opens at `127.0.0.1:3737`. After installation the demo runs offline without an API key, database or Node.js.

1. In **Timeline**, choose **Replay**. The visitor asked when the museum closes. The recorded reply is **18:00**.
2. Select **Try another question** to ask about last entry. Keep **Local demo** selected and click **Run local demo**.
3. **Compare** opens with the original on the left and a new recording on the right. The reply is now **17:30**. Select **Changes only** to isolate the model step.

Press Ctrl+C to stop the viewer before starting another on the same port. The demo refuses to overwrite existing files by default. Reopen the recording with `agent-trace-viz museum.jsonl`.

<details>
<summary>Try the same edit in the terminal</summary>

Use the recording created in the quick start.

```bash
agent-trace-viz replay museum.jsonl --span answer --prompt "When is last entry? Give only the time." -o entry.jsonl
agent-trace-viz diff museum.jsonl entry.jsonl --changed-only
```

To work entirely in the terminal, omit `--open` from the demo command. Use a new output filename for each replay.

</details>

**What replay tells you.** Only the selected model call gets a new reply. Replay copies the other steps, including any later answers, and executes no tools. The two museum questions have scripted replies. For other prompts, the local demo echoes the edited input without calling a model. To see how a change affects later decisions, record another full run.

## Same answer, slower run

Two versions of a fictional museum guide give the same opening time. The second takes longer and uses more tokens. Generate both recordings and inspect the difference.

```bash
python examples/05_compare_runs.py --output-dir comparison
agent-trace-viz diff comparison/05_before.jsonl comparison/05_after.jsonl --changed-only
agent-trace-viz analyze comparison/05_after.jsonl
agent-trace-viz comparison/
```

Press **6** for **Compare**. Choose `hours_a_before` as A and `hours_b_after` as B. Inspect the system instruction in **Plan lookup**. The second version asks for three identical lookups. The extra calls also put more tool results into the final prompt.

The [matching rules](docs/concepts/comparison.md) use parent steps, tool arguments and prompts to pair repeated calls. Check the surrounding steps for ambiguous matches. **Changes only** hides pairs that differ only in timing. Use **Timeline** to investigate a slowdown even when all content matches.

## Explore a recording

| Question | Where to look |
| --- | --- |
| Which step was slow? | **Timeline** shows elapsed and self time. **Insights** flags slow steps and repeated calls. |
| What did a tool receive? | Follow its parent in **Trace map** and inspect the recorded events. **Search** finds captured text, errors and notes. |
| Where did the tokens go? | **Usage** breaks down tokens and cost. **Raw** shows the normalized records. |
| What has finished so far? | **Live** follows completed steps as the collector appends JSONL records. |

To find when a regression started, open a directory of related runs. This offline example generates a fictional weather history.

```bash
python examples/07_run_trends.py --output-dir history
agent-trace-viz history/
```

In **Insights → Run trends**, switch between latency, token use, cost and the share of failed steps. Click a bar to inspect a run, or choose **Compare first and latest** for the selected window. Missing usage leaves a gap. The [trend charts](docs/concepts/trends.md) exclude replay copies.

## Connect your agent

Choose the integration that matches your application. Run installation commands from the repository root.

| Source | Get started |
| --- | --- |
| [LangChain](docs/integrations/langchain.md) | `python -m pip install ".[langchain]"` · [Callback example](examples/01_langchain_hello.py) |
| [LangGraph](docs/integrations/langgraph.md) | `python -m pip install ".[langchain,langgraph]"` · [Graph example](examples/02_langgraph_agent.py) |
| [LlamaIndex Core](docs/integrations/llamaindex.md) | `python -m pip install ".[llamaindex]"` · [Callback example](examples/06_llamaindex.py) |
| [OpenTelemetry GenAI](docs/integrations/opentelemetry.md) | Import local OTLP/JSON or JSONL with `agent-trace-viz import-otel traces.json -o imported`, then open `agent-trace-viz imported/`. |

For an existing LangChain runnable, use your own `chain` and `inputs`. Create a new collector and file for each invocation.

```python
from uuid import uuid4

from agent_trace_viz import TraceCollector

collector = TraceCollector(f"traces/{uuid4().hex}.jsonl", capture_content=False)
try:
    result = chain.invoke(inputs, config={"callbacks": [collector]})
finally:
    collector.close_incomplete()
```

Open `agent-trace-viz traces/` to inspect the runs. This example keeps timing, status and available token counts while omitting message bodies. Replay needs captured text. Enable content capture only where storing conversations and tool data is appropriate. For custom instrumentation, see the [trace format](docs/concepts/data-model.md).

## Export and share

```bash
agent-trace-viz export museum.jsonl --format html --lang en -o report.html
agent-trace-viz export museum.jsonl --format markdown -o report.md
agent-trace-viz sanitize museum.jsonl -o review.jsonl
```

Open the HTML file offline without a server. Large reports show 50 steps at a time. Jump to the last page, expand a step and choose a message or its exact JSON. Long messages open in sections of up to 4,096 characters. The paged reader needs JavaScript and a browser with `DecompressionStream`. Small reports work without scripts. [CLI exports](docs/quickstart.md#inspect-and-export-without-a-browser) also support JSON and CSV.

**Before sharing**, inspect the output locally. HTML and JSON can include full conversations. CSV and Markdown may expose names, errors and findings. The separate `review.jsonl` copy removes message bodies and replaces identifiers, but its call graph, relative timings and token counts can still identify a workload. Sanitizing leaves earlier exports intact.

For [large recordings](docs/concepts/large-traces.md), the viewer scans the file on first open, keeps an index in memory and loads messages on demand. Compare aligns the full runs before paging the results. In **Events**, jump to the last section of a long reply or copy just the section on screen. **Raw** marks previews explicitly. Loading complete JSON can use more memory.

## Privacy and limits

- **Local access.** The viewer binds to `127.0.0.1` without authentication. Use a trusted machine and keep the port private. Opening a file limits browsing to that file and replays made in that session. Directory mode reads the JSONL files directly inside it. Notes update the original recording.
- **Network and cost.** Viewing, analysis, import, export and local replay work offline after installation. Your instrumented application still makes its own requests. [Live DeepSeek replay](docs/replay.md#optional-live-request) can send conversation history and tool results to the provider and incur charges. The viewer requires `--allow-deepseek`, a configured key and an explicit submission. The CLI sends the request immediately with `replay --provider deepseek`.
- **Price coverage.** Costs use reported amounts or a [local price table](agent_trace_viz/data/pricing.yaml). Missing usage or prices can leave a total incomplete. Check coverage before comparing runs. Set `ATV_PRICING_FILE` to supply custom rates.

## Contributing

Bug reports, integration examples and documentation fixes are welcome. Include the command, expected outcome and a minimal fictional recording when reporting a bug. Keep private traces out of issues. Report security concerns [privately](SECURITY.md#reporting-a-problem).

[Contributor guide](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [CI workflow](.github/workflows/ci.yml) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
