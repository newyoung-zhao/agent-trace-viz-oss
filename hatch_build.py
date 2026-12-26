"""Build the offline viewer from source for wheels and editable installs."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

ROOT = Path(__file__).resolve().parent


class FrontendAssetsHook(BuildHookInterface[Any]):
    """A missing viewer is a broken distribution, so fail during the build."""

    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        runpy.run_path(str(ROOT / "scripts" / "build_frontend.py"), run_name="__main__")
        for name in ("index.html", "app.js", "styles.css"):
            path = f"agent_trace_viz/server/static/{name}"
            if not (ROOT / path).stat().st_size:
                raise RuntimeError(f"Empty viewer asset: {path}")
            build_data.setdefault("force_include", {})[path] = path
