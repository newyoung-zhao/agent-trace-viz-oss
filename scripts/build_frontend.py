"""Build the frontend into agent_trace_viz/server/static/.

The viewer is dependency-free (no node/npm needed): index.html + src/app.js +
src/styles.css are copied verbatim into the Python package so `pip install`
delivers a fully offline web UI.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
STATIC = ROOT / "agent_trace_viz" / "server" / "static"


def main() -> None:
    STATIC.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FRONTEND / "index.html", STATIC / "index.html")
    src = FRONTEND / "src"
    shutil.copy2(src / "app.js", STATIC / "app.js")
    shutil.copy2(src / "styles.css", STATIC / "styles.css")
    print(f"frontend built -> {STATIC}")


if __name__ == "__main__":
    main()
