"""Check a non-editable installation without importing from the checkout."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path


def main() -> None:
    suffix = ".exe" if os.name == "nt" else ""
    cli = Path(sysconfig.get_path("scripts")) / f"agent-trace-viz{suffix}"
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "ATV_PRICING_FILE"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory() as temp:

        def run(*args: str) -> str:
            output = subprocess.check_output(args, cwd=temp, env=env, text=True, timeout=30)
            print(output.strip())
            return output

        root = run(sys.executable, "-I", "-c", "import agent_trace_viz as p; print(p.__file__)")
        if not Path(root.strip()).is_relative_to(Path(sysconfig.get_path("purelib"))):
            raise RuntimeError("Use a fresh virtual environment with a non-editable install")
        if "viewer ready" not in " ".join(run(str(cli), "doctor").split()):
            raise RuntimeError("Missing viewer assets")
        run(str(cli), "demo")
        if "6 spans" not in run(str(cli), "validate", "demo.jsonl"):
            raise RuntimeError("Demo trace is incomplete")
        for fmt, ext in (("html", "html"), ("markdown", "md"), ("json", "json"), ("csv", "csv")):
            filename = f"report.{ext}"
            run(str(cli), "export", "demo.jsonl", "--format", fmt, "-o", filename)
            if not (Path(temp) / filename).stat().st_size:
                raise RuntimeError(f"Empty {fmt} report")
        # Load the paged reader from the installed wheel, with no checkout on sys.path.
        step = {
            "run_id": "outing",
            "span_id": "forecast",
            "name": "Weather report",
            "start_time_ns": 1,
            "events": [
                {
                    "name": "gen_ai.assistant.message",
                    "timestamp_ns": 2,
                    "body": {"content": "Rain later. " * 500},
                }
            ],
        }
        (Path(temp) / "long.jsonl").write_text(json.dumps(step), encoding="utf-8")
        run(str(cli), "export", "long.jsonl", "-o", "long.html")
        document = (Path(temp) / "long.html").read_text(encoding="utf-8")
        if 'id="steps-0"' not in document or "script-src 'sha256-" not in document:
            raise RuntimeError("Missing paged report reader")
    print("Installed viewer, demo, validation, paged HTML and all four export formats passed.")


if __name__ == "__main__":
    main()
