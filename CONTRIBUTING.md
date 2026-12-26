# Contributing

## Local setup

Use Python 3.10 or newer. Work from the repository root in a virtual environment. For the viewer alone, run `python -m pip install .`. For development, install the editable package with the LangChain and LangGraph adapters and test tools.

```bash
python -m pip install -e ".[dev,langchain,langgraph]"
python scripts/build_frontend.py
python -m ruff check .
python -m mypy --strict agent_trace_viz hatch_build.py
python -m pytest -q
```

To test [LlamaIndex](docs/integrations/llamaindex.md), also install `python -m pip install -e ".[llamaindex]"` and run `python -m pytest -q tests/integration/test_llamaindex.py`. Tests that require this extra skip when it is absent.

The viewer source lives in `frontend/`. The build hook packages its assets automatically. Run the frontend build script again after editing viewer files. Check light and dark themes at desktop and narrow widths. Keep generated static files out of Git.

## Check a built package

In a fresh virtual environment, install the wheel with `python -m pip install dist/*.whl`. Run `python scripts/check_install.py` from the checkout. The script runs the installed CLI in a temporary directory, checks the viewer and demo, and generates all four report formats. It rejects editable installations so local sources cannot hide missing package files.

## Reproduce a change

The examples run offline by default. Try the [LangChain](docs/integrations/langchain.md) or [LangGraph](docs/integrations/langgraph.md) walkthrough. Only pass `--real` to the LangChain example when you intend to make a billable model request.

For adapter work, confirm callback fields against runtime payloads or the official interface. Run `python scripts/dump_callback.py --mock` for an offline sample. Omitting `--mock` makes a live model request. Treat all callback dumps as private. The separate `scripts/verify_real_api.py` suite contacts a provider and reads credentials from environment variables. It is optional and writes local traces under `.artifacts/` by default.

Add regression tests using fictional traces and temporary output paths. Keep the [schema](docs/concepts/data-model.md) compatible or document a migration. Exercise failures as well as successful runs.

## Pull requests

Describe the behavior change, verification steps and compatibility impact. Keep credentials, private endpoints, real prompts, responses and callback dumps out of commits and discussions. Use the [security policy](SECURITY.md) for sensitive reports and follow the [Code of Conduct](CODE_OF_CONDUCT.md).
