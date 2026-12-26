"""Shared pytest configuration.

Adapter tests import optional extras (``langchain`` / ``langgraph``). When those
extras are not installed -- e.g. straight after ``pip install -e ".[dev]"`` --
the affected modules are skipped rather than aborting the whole session with a
collection error. A contributor should be able to run the suite immediately,
with or without the adapters.
"""

from __future__ import annotations

import importlib.util
from typing import Final

# Maps "module that must be importable" -> "test file to ignore when it is not".
_OPTIONAL_TESTS: Final[dict[tuple[str, ...], str]] = {
    ("langchain_core",): "integration/test_langchain_collector.py",
    ("langchain_core", "langgraph"): "integration/test_langgraph_collector.py",
}

collect_ignore: list[str] = [
    path
    for modules, path in _OPTIONAL_TESTS.items()
    if any(importlib.util.find_spec(name) is None for name in modules)
]
