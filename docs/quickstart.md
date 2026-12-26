# Quick start

## Install from a checkout

Use Python 3.10 or later. If you already have a checkout, start with the virtual environment step in its root directory.

```bash
git clone https://github.com/newyoung-zhao/agent-trace-viz-oss.git
cd agent-trace-viz-oss
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
agent-trace-viz doctor
```

Look for `viewer ready`. The adapters are optional. The wheel includes the web assets and local prices.

## Reproduce Replay and Diff

```bash
agent-trace-viz demo museum.jsonl --replay --lang en --open
```

Choose **Replay**, **Try another question** and **Run local demo**. The two scripted answers distinguish closing time from last entry. Follow the [English and Chinese walkthroughs](replay.md) for the equivalent CLI commands. Press Ctrl+C before starting another viewer on the same port.

## Inspect a simulated trip

```bash
agent-trace-viz demo --open
```

The offline trip demo generates a six-span recording in `demo.jsonl` without contacting a provider. It refuses to replace an existing file. Reopen it with `agent-trace-viz demo.jsonl`, choose another name with `agent-trace-viz demo trip.jsonl --open`, or pass `--force` to deliberately replace the output.

1. In **Timeline**, select **Get weather**. Look for Beijing in the input and a two-day forecast in the result.
2. In **Trace map**, inspect the five children of **Weekend planner**.
3. In **Usage**, check the 515 input and 286 output tokens. See [pricing](concepts/data-model.md#usage-and-cost) for how estimates are calculated.
4. Use the number keys 1–8 to switch tabs, / to focus search and Esc to close details.

By default the viewer opens a browser on `127.0.0.1:3737`. Pass `--no-browser --port 4040` to print a different local URL. The offline API reference is available at `/api/docs`. Press Ctrl+C to stop the server.

## Reproduce a loop and compare runs

```bash
python examples/03_travel_planner.py
python examples/04_buggy_loop.py
agent-trace-viz analyze examples/traces/buggy_loop.jsonl
agent-trace-viz examples/traces/
```

Example 04 repeats a weather tool call three times with identical arguments. Look for `excessive_repeat`. Directory mode lists the JSONL files directly inside the chosen folder. Use **Compare** to inspect two runs, or **Live** to follow appended spans. Use a distinct run ID per file. The example scripts regenerate their own named outputs.

To compare two versions of the same task, follow the [museum walkthrough](../README.md#same-answer-slower-run). Use `--changed-only` to hide unchanged content in terminal comparisons. The viewer and HTML reports support English and Simplified Chinese. Append `?lang=zh-CN` to the viewer URL or use the language button.

## Try a prompt change

Open a model step and choose **Replay** to review and edit its inputs. The local preview works offline. Read [Replay](replay.md) before enabling online calls. If you already have an OTLP/JSON export, [import it](integrations/opentelemetry.md) without changing your application.

## Add a callback

```bash
python -m pip install ".[langchain,langgraph]"
python examples/01_langchain_hello.py
python examples/02_langgraph_agent.py
agent-trace-viz examples/traces/
```

Both examples run offline by default. Example 01 contacts a model provider only with the explicit `--real` option. See the [LangChain](integrations/langchain.md) and [LangGraph](integrations/langgraph.md) guides to connect your own code.

For LlamaIndex, install the [optional adapter](integrations/llamaindex.md) and run `python examples/06_llamaindex.py`. To see [trends across runs](concepts/trends.md), use `python examples/07_run_trends.py --output-dir history` followed by `agent-trace-viz history/`.

## Inspect and export without a browser

```bash
agent-trace-viz validate demo.jsonl
agent-trace-viz cost demo.jsonl
agent-trace-viz search demo.jsonl Beijing --operation execute_tool
agent-trace-viz export demo.jsonl --format markdown -o report.md
agent-trace-viz export demo.jsonl --lang zh-CN -o report.html
agent-trace-viz sanitize demo.jsonl -o review.jsonl
```

You can also export HTML, JSON and CSV. Keep traces and reports private until you have checked their contents. Collectors capture payloads by default. Use `capture_content=False` to omit them. Structural metadata such as tool names and run IDs remains visible. See the [security guide](../SECURITY.md).
