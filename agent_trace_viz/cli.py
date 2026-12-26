"""Command line tools for inspecting and sharing local traces."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from agent_trace_viz import __version__, launch
from agent_trace_viz.parser.loader import load_trace
from agent_trace_viz.parser.models import Span, TraceRun

if TYPE_CHECKING:
    from agent_trace_viz.diff.aligner import DiffPair


app = typer.Typer(
    help="agent-trace-viz: zero-deploy local debugger for LLM agents.",
    no_args_is_help=True,
)

_KNOWN_COMMANDS = {
    "open",
    "cost",
    "analyze",
    "diff",
    "export",
    "search",
    "replay",
    "import-otel",
    "sanitize",
    "validate",
    "doctor",
    "demo",
}


def _load(path: Path) -> TraceRun:
    try:
        return load_trace(path.expanduser())
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def root(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="show the installed version and exit",
    ),
) -> None:
    """Inspect local agent traces without sending them to a hosted service."""


def default_open_transform(args: list[str]) -> list[str]:
    """Map bare paths (`agent-trace-viz run.jsonl`) to the `open` command."""
    if not args or args[0] in _KNOWN_COMMANDS:
        return args
    # Viewer options belong to the subcommand even when placed before PATH.
    if args[0] in {"--port", "--no-browser", "--allow-deepseek", "--"} or args[0].startswith(
        "--port="
    ):
        return ["open", *args]
    return args if args[0].startswith("-") else ["open", *args]


@app.command()
def open(
    path: Path = typer.Argument(..., help="trace .jsonl file or directory of traces"),
    port: int = typer.Option(3737, "--port", min=1, max=65535, help="local web port"),
    no_browser: bool = typer.Option(False, "--no-browser", help="do not auto-open browser"),
    allow_deepseek: bool = typer.Option(
        False, "--allow-deepseek", help="enable opt-in DeepSeek replay with DEEPSEEK_API_KEY"
    ),
) -> None:
    """Open the local web app for a trace."""
    try:
        if allow_deepseek:
            if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
                raise typer.BadParameter("Set DEEPSEEK_API_KEY to enable live replay")
            launch(str(path), port=port, open_browser=not no_browser, allow_deepseek=True)
        else:
            launch(str(path), port=port, open_browser=not no_browser)
    except (OSError, ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def demo(
    output: Path = typer.Argument(Path("demo.jsonl"), help="where to write the demo trace"),
    show: bool = typer.Option(False, "--open", help="launch the viewer after writing"),
    replay: bool = typer.Option(False, "--replay", help="try a scripted museum replay offline"),
    lang: str | None = typer.Option(None, "--lang", help="replay example language: en or zh-CN"),
    force: bool = typer.Option(False, "--force", help="replace an existing demo file"),
    port: int = typer.Option(3737, "--port", min=1, max=65535, help="local viewer port"),
    no_browser: bool = typer.Option(False, "--no-browser", help="print URL instead of opening it"),
) -> None:
    """Write a self-contained demo trace you can open right away.

    No API key and no network are needed: the run is fully mocked, so this is
    the fastest way to see the viewer before pointing it at your own agent.
    """
    from agent_trace_viz.demo import write_demo_trace

    if lang is not None and not replay:
        raise typer.BadParameter("--lang requires --replay")
    locale = "zh-CN" if _chinese(lang if lang is not None else "en") else "en"
    try:
        path = write_demo_trace(output, overwrite=force, replay_lang=locale if replay else None)
    except FileExistsError as exc:
        raise typer.BadParameter(
            f"{output} already exists. Choose another path or pass --force to replace it."
        ) from exc
    except OSError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"demo trace written to {path}")
    if show and replay:
        try:
            launch(str(path), port=port, open_browser=not no_browser, lang=locale)
        except (OSError, ValueError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    elif show:
        open(path, port=port, no_browser=no_browser, allow_deepseek=False)
    else:
        import shlex

        typer.echo(f"open it with:  agent-trace-viz {shlex.quote(str(path))}")


@app.command()
def cost(path: Path = typer.Argument(..., help="trace .jsonl file")) -> None:
    """Print a cost report for a trace."""
    trace = _load(path)
    if any(s.atv.get("museum_demo") for s in trace.spans):
        typer.echo("Fictional museum demo. All metrics and costs are simulated.")
    priced = [span for span in trace.spans if span.cost_source != "unavailable"]
    coverage = trace.cost_coverage
    total = "unavailable" if coverage == "missing" else f"${trace.total_cost_usd:.9f}"
    if coverage == "partial":
        total += " (partial)"
    typer.echo(
        f"run {trace.run_id}: {trace.n_spans} spans, {trace.total_duration_ms:.1f} ms, {total}"
    )
    for span in sorted(priced, key=lambda s: -s.cost_usd):
        if span.cost_usd > 0:
            typer.echo(
                f"  {span.span_id} {span.name:<40} "
                f"in={span.input_tokens if span.input_tokens is not None else '—'} "
                f"out={span.output_tokens if span.output_tokens is not None else '—'} "
                f"${span.cost_usd:.9f}"
            )
    missing = sum(
        span.is_model_call and span.atv.get("cost_reason") == "missing_usage"
        for span in trace.spans
    )
    if missing:
        typer.echo(f"  note: token usage missing on {missing} model span(s); subtotal only.")
    # Never show a bare "$0" when a model has no known price: the run did cost
    # something, we just cannot price it. Point the user at the escape hatch.
    unpriced = [
        span
        for span in trace.spans
        if span.is_model_call and span.atv.get("cost_reason") == "unknown_model"
    ]
    if unpriced:
        models = sorted({str(span.model or span.name) for span in unpriced})
        typer.echo(
            f"  note: no bundled price for {len(unpriced)} span(s) "
            f"({', '.join(models)}) — tokens are recorded but the total is "
            f"understated. Add prices with ATV_PRICING_FILE."
        )


@app.command()
def analyze(
    path: Path = typer.Argument(..., help="trace .jsonl file"),
    lang: str = typer.Option("en", "--lang", help="report language: en or zh-CN"),
) -> None:
    """Print anti-pattern issues detected in a trace."""
    from agent_trace_viz.analyzers import run_analyzers

    zh = _chinese(lang)
    trace = _load(path)
    issues = run_analyzers(trace)
    # Rules only fire on *patterns*; a lone failed span matches none of them yet
    # still deserves to be surfaced instead of a bare "no issues detected".
    error_spans = [span for span in trace.spans if span.status == "error"]
    if any(s.atv.get("content_capture") == "disabled" for s in trace.spans):
        typer.echo(
            "部分步骤未记录正文，依赖正文的检查可能遗漏问题。"
            if zh
            else "Content omitted on some steps. Content-based checks may miss issues."
        )
    if not issues and not error_spans:
        typer.echo(
            f"运行 {trace.run_id} 未发现已知问题"
            if zh
            else f"run {trace.run_id}: no issues detected"
        )
        return
    typer.echo(
        f"运行 {trace.run_id} 发现 {len(issues)} 个问题，{len(error_spans)} 个步骤失败"
        if zh
        else f"run {trace.run_id}: {len(issues)} issue(s), {len(error_spans)} error span(s)"
    )
    for issue in issues:
        target = issue.span_id or "-"
        severity = (
            {"warning": "警告", "info": "提示", "error": "错误"}[issue.severity]
            if zh
            else issue.severity
        )
        message = issue.message_zh if zh and issue.message_zh else issue.message
        typer.echo(f"[{severity}] {issue.type} ({target}) {message}")
    for span in error_spans:
        detail = ""
        if span.error:
            detail = f" — {span.error.get('type', 'Error')}: {span.error.get('message', '')}"
        prefix = "[错误] 步骤" if zh else "[error] span"
        typer.echo(f"{prefix} {span.name} ({span.operation}){detail}")


def _chinese(lang: str) -> bool:
    if lang not in {"en", "zh-CN"}:
        raise typer.BadParameter("expected en or zh-CN", param_hint="--lang")
    return lang == "zh-CN"


def _totals(trace: TraceRun) -> tuple[float, int | None, float | None, int]:
    return (
        trace.total_duration_ms,
        None
        if trace.token_coverage != "complete"
        else sum((s.input_tokens or 0) + (s.output_tokens or 0) for s in trace.spans),
        None if trace.cost_coverage != "complete" else trace.total_cost_usd,
        sum(s.status == "error" for s in trace.spans),
    )


def _print_metrics(left: TraceRun, right: TraceRun, zh: bool) -> None:
    metrics = (
        ("耗时" if zh else "Elapsed", ".3f", " ms"),
        ("Token 总量" if zh else "Tokens", "d", ""),
        ("费用" if zh else "Cost", ".9f", " USD"),
        ("错误数" if zh else "Errors", "d", ""),
    )
    for (label, fmt, unit), a, b in zip(metrics, _totals(left), _totals(right)):
        if a is None or b is None:
            reason = "数据不完整，无法比较" if zh else "incomplete data, unavailable"
            typer.echo(f"  {label}  — ({reason})")
        else:
            typer.echo(f"  {label}  {a:{fmt}} → {b:{fmt}} ({b - a:+{fmt}}{unit})")


def _step_metrics(span: Span) -> TraceRun:
    return TraceRun(
        run_id=span.run_id,
        spans=[span],
        n_spans=1,
        total_duration_ms=span.duration_ms or 0,
        total_cost_usd=span.cost_usd,
    )


_CHANGE_ZH = {
    "identical": "已记录内容一致",
    "status_changed": "状态变化",
    "error_changed": "错误变化",
    "prompt_changed": "提示词变化",
    "tool_args_changed": "工具调用变化",
    "tool_result_changed": "工具结果变化",
    "response_changed": "回复变化",
    "model_changed": "模型变化",
    "tokens_changed": "用量变化",
    "changed": "其他字段变化",
}


def _print_heading(
    left: TraceRun, right: TraceRun, aligned: int, only_a: int, only_b: int, zh: bool
) -> None:
    summary = (
        f"对齐 {aligned} 步，A 独有 {only_a} 步，B 独有 {only_b} 步"
        if zh
        else f"{aligned} aligned, {only_a} only in A, {only_b} only in B"
    )
    typer.echo(f"{left.run_id} → {right.run_id}  {summary}")
    for side, trace in (("A", left), ("B", right)):
        if any(s.atv.get("museum_demo") for s in trace.spans):
            warning = (
                "博物馆示例，回复和指标均为虚构。"
                if zh
                else "Museum demo. Fictional reply and metrics."
            )
            typer.echo(f"{side} · {warning}")


def _replay_note(zh: bool) -> None:
    typer.echo(
        "整次统计包含复制的上下文，仅重放步骤重新执行。"
        if zh
        else "Run totals include copied context. Only the selected step ran again."
    )


def _print_pair(pair: DiffPair, a: Span, b: Span, zh: bool) -> None:
    basis = {
        "step": "步骤",
        "arguments": "工具参数",
        "order": "顺序",
        "prompt": "提示词",
        "replay": "重放来源",
    }
    marker = " " if pair.diff_type == "identical" else "!"
    kinds = pair.changed_fields or [pair.diff_type]
    labels = "、".join(_CHANGE_ZH.get(k, k) for k in kinds) if zh else ", ".join(kinds)
    name = a.name
    if name != b.name:
        name += " → " + b.name
    reason = basis.get(pair.match_basis, pair.match_basis) if zh else pair.match_basis
    if pair.ambiguous:
        reason += "，匹配不唯一" if zh else ", ambiguous"
    typer.echo(f"{marker} {name} ({pair.a_span_id} ↔ {pair.b_span_id})  {labels} [{reason}]")


def _print_replay_summary(trace: TraceRun, original: Span, executed: Span, zh: bool) -> None:
    """Only the selected step can differ. Reuse the priced headers for all other totals."""
    from agent_trace_viz.diff import align_runs
    from agent_trace_viz.parser.loader import _assemble_trace

    # Sum in the same order as the saved file. Subtracting the old step from
    # a rounded total can give a different answer for very small prices.
    updated = [executed if s.span_id == original.span_id else s for s in trace.spans]
    summary = _assemble_trace(Path(), updated, trace.root_span_ids)
    summary.run_id = executed.run_id
    _print_heading(trace, summary, trace.n_spans, 0, 0, zh)
    before, after = _step_metrics(original), _step_metrics(executed)
    typer.echo(("单步重放" if zh else "Replayed step") + f" · {original.name}")
    _print_metrics(before, after, zh)
    _replay_note(zh)
    _print_metrics(trace, summary, zh)
    pair = align_runs(before, after).aligned_pairs[0]
    if pair.changed_fields:
        _print_pair(pair, original, executed, zh)


@app.command()
def diff(
    a: Path = typer.Argument(..., help="first trace .jsonl file"),
    b: Path = typer.Argument(..., help="second trace .jsonl file"),
    changed_only: bool = typer.Option(False, "--changed-only", help="hide matching content"),
    lang: str = typer.Option("en", "--lang", help="report language: en or zh-CN"),
) -> None:
    """Align two runs and print what changed between them."""
    from agent_trace_viz.diff import align_runs
    from agent_trace_viz.diff.aligner import DiffResult
    from agent_trace_viz.diff.indexed import Evidence, IndexedDiff, compare_indexed
    from agent_trace_viz.parser.compact import COMPACT_BYTES, load_index

    zh = _chinese(lang)
    result: DiffResult | IndexedDiff
    try:
        paths = (a.expanduser().resolve(), b.expanduser().resolve())
        if any(path.stat().st_size >= COMPACT_BYTES for path in paths):
            # Build comparison evidence while each original record is in hand.
            ea, eb = Evidence(), Evidence()
            left = load_index(paths[0], observe=ea.observe).file_order()
            right = load_index(paths[1], observe=eb.observe).file_order()
            result = compare_indexed(left, right, ea, eb)
        else:
            left, right = _load(a), _load(b)
            result = align_runs(left, right)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if not left.spans or not right.spans:
        raise typer.BadParameter("两份记录均需包含步骤" if zh else "both traces need spans")
    aligned = len(result.aligned_pairs)
    only_a, only_b = len(result.only_in_a), len(result.only_in_b)
    _print_heading(left, right, aligned, only_a, only_b, zh)
    steps_a = {s.span_id: s for s in left.spans}
    steps_b = {s.span_id: s for s in right.spans}
    if any(s.atv.get("replay_mode") == "executed" for s in left.spans + right.spans):
        candidates = (
            sorted(result.executed_indices) if isinstance(result, IndexedDiff) else range(aligned)
        )
        has_direct_replay = False
        for i in candidates:
            pair = result.aligned_pairs[i]
            if pair.match_basis != "replay":
                continue
            sa, sb = steps_a[pair.a_span_id], steps_b[pair.b_span_id]
            if not isinstance(result, IndexedDiff) and not any(
                step.atv.get("replay_mode") == "executed"
                and step.atv.get("replay_of") == {"run_id": other.run_id, "span_id": other.span_id}
                for step, other in ((sa, sb), (sb, sa))
            ):
                continue
            typer.echo(("单步重放" if zh else "Replayed step") + f" · {sa.name}")
            _print_metrics(_step_metrics(sa), _step_metrics(sb), zh)
            has_direct_replay = True
        if has_direct_replay:
            _replay_note(zh)
    _print_metrics(left, right, zh)
    indices = (
        result.changed_indices
        if changed_only and isinstance(result, IndexedDiff)
        else range(aligned)
    )
    for i in indices:
        pair = result.aligned_pairs[i]
        if changed_only and not pair.changed_fields:
            continue
        _print_pair(pair, steps_a[pair.a_span_id], steps_b[pair.b_span_id], zh)
    for sid in result.only_in_a:
        typer.echo(f"- {steps_a[sid].name} ({sid})")
    for sid in result.only_in_b:
        typer.echo(f"+ {steps_b[sid].name} ({sid})")


@app.command("import-otel")
def import_otel_command(
    source: Path = typer.Argument(..., help="OTLP trace JSON or JSONL"),
    output: Path = typer.Option(..., "-o", "--output", help="destination directory"),
) -> None:
    """Convert local OTLP JSON to one viewer file per trace."""
    from agent_trace_viz.otel import import_otel

    try:
        paths = import_otel(source.expanduser(), output.expanduser())
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from None
    typer.echo(f"Imported {len(paths)} trace(s) into {output}")
    for path in paths:
        typer.echo(f"  {path.name}")


@app.command()
def replay(
    path: Path = typer.Argument(..., help="one recording"),
    span_id: str = typer.Option(..., "--span", help="model step ID"),
    output: Path = typer.Option(..., "-o", "--output", help="write a new recording"),
    provider: str = typer.Option("demo", "--provider", help="demo (offline) or deepseek (paid)"),
    prompt: str | None = typer.Option(None, "--prompt", help="replace the last user turn"),
    prompt_file: Path | None = typer.Option(
        None, "--prompt-file", help="UTF-8 replacement for the last user turn"
    ),
    system: str | None = typer.Option(None, "--system", help="replace the last system message"),
    lang: str = typer.Option("en", "--lang", help="comparison language: en or zh-CN"),
) -> None:
    """Replay one step. DeepSeek sends this conversation and may incur charges."""
    from agent_trace_viz.parser.compact import load_index
    from agent_trace_viz.replay import Edit, ProviderError, ReplayError, input_turns, replay_indexed

    zh = _chinese(lang)
    if provider not in {"deepseek", "demo"}:
        raise typer.BadParameter("expected demo or deepseek", param_hint="--provider")
    if prompt_file is not None and prompt is not None:
        raise typer.BadParameter("choose --prompt or --prompt-file")
    selected: Span | None = None

    def select(record: Span) -> None:
        nonlocal selected
        if record.span_id == span_id:
            selected = record

    try:
        source = path.expanduser().resolve()
        index = load_index(source, observe=select)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    span = selected
    if span is None:
        raise typer.BadParameter("unknown step ID", param_hint="--span")
    try:
        if prompt_file is not None:
            prompt = prompt_file.expanduser().read_text(encoding="utf-8")
        turns = input_turns(span)
        edits = []
        for role, text in (("system", system), ("user", prompt)):
            if text is None:
                continue
            indices = [i for i, t in enumerate(turns) if t.role == role]
            if not indices:
                raise ReplayError(f"no {role} message to edit")
            edits.append(Edit(index=indices[-1], content=text))
        if provider == "deepseek":
            typer.echo(
                "将向 DeepSeek 发送本步骤的上下文，可能产生费用。"
                if zh
                else "Sending this step's context to DeepSeek. Charges may apply."
            )
        else:
            typer.echo("本地模拟，不调用模型。" if zh else "Local simulation. No model request.")
        result: list[Span] = []

        def capture(executed: Span) -> None:
            index.price(executed)
            result.append(executed)

        replay_indexed(
            source,
            index,
            span,
            edits,
            "deepseek" if provider == "deepseek" else "demo",
            output,
            verify=lambda: index.verify(source),
            on_result=capture,
        )
    except (ProviderError, ReplayError) as exc:
        raise typer.BadParameter(str(exc)) from None
    except FileExistsError:
        raise typer.BadParameter("choose a new output file") from None
    except (ValueError, OSError):
        raise typer.BadParameter("invalid edit or inaccessible replay file") from None
    typer.echo(f"{'已保存' if zh else 'Saved'} {output}")
    _print_replay_summary(index.file_order(), span, result[0], zh)


@app.command()
def sanitize(
    path: Path = typer.Argument(..., help="one trace .jsonl file"),
    output: Path = typer.Option(..., "-o", "--output", help="a new .jsonl file"),
) -> None:
    """Remove content and replace identifiers in a new local copy."""
    from agent_trace_viz.sanitize import sanitize_trace

    try:
        written = sanitize_trace(path, output)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Created {written}")
    typer.echo("Review before sharing. Call structure, status, timing and token counts remain.")


@app.command()
def export(
    path: Path = typer.Argument(..., help="trace .jsonl file"),
    output: Path = typer.Option(Path("report.html"), "-o", "--output", help="output file"),
    fmt: str = typer.Option("html", "-f", "--format", help="one of: html, json, csv, markdown"),
    lang: str = typer.Option("en", "--lang", help="HTML report language: en or zh-CN"),
) -> None:
    """Export a trace to a portable HTML, JSON, CSV or Markdown file."""
    from agent_trace_viz.export import FORMATS, export_trace

    if fmt not in FORMATS:
        raise typer.BadParameter(f"unsupported format '{fmt}'; choose from {sorted(FORMATS)}")
    zh = _chinese(lang)
    if fmt != "html" and zh:
        raise typer.BadParameter("--lang only applies to HTML reports")
    try:
        written = export_trace(path, output, fmt, lang="zh-CN" if zh else "en")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"exported to {written}")


@app.command()
def search(
    path: Path = typer.Argument(..., help="trace .jsonl file"),
    query: str = typer.Argument("", help="text to look for inside spans"),
    operation: list[str] = typer.Option([], "--operation", help="filter by operation"),
    status: list[str] = typer.Option([], "--status", help="filter by status"),
    errors_only: bool = typer.Option(False, "--errors", help="only failed spans"),
    limit: int = typer.Option(20, "--limit", min=1, help="maximum number of hits"),
) -> None:
    """Search the spans of a trace."""
    from agent_trace_viz.parser.query import SpanQuery, search_spans

    trace = _load(path)
    result = search_spans(
        trace,
        SpanQuery(
            text=query,
            operations=tuple(operation),
            statuses=tuple(status),
            errors_only=errors_only,
            limit=limit,
        ),
    )
    if not result.hits:
        typer.echo(f"no match in {result.scanned} spans")
        return
    typer.echo(f"{result.total} match(es) in {result.scanned} spans")
    for hit in result.hits:
        first = hit.matches[0].snippet if hit.matches else ""
        typer.echo(f"  {hit.span_id} [{hit.operation}/{hit.status}] {hit.name} :: {first}")


@app.command()
def validate(path: Path = typer.Argument(..., help="trace .jsonl file")) -> None:
    """Validate a trace file against the schema."""
    trace = _load(path)
    if not trace.n_spans:
        raise typer.BadParameter("no trace records found")
    typer.echo(f"OK: {trace.n_spans} spans, run_id={trace.run_id}")


@app.command()
def doctor() -> None:
    """Check whether the local viewer and optional adapters are ready."""
    from agent_trace_viz.server import app as server_app

    static = Path(server_app.__file__).resolve().parent / "static"
    ready = all((static / name).is_file() for name in ("index.html", "app.js", "styles.css"))
    typer.echo(f"{'package':<12} {__version__}")
    typer.echo(f"{'viewer':<12} {'ready' if ready else 'not built'}")
    typer.echo(
        f"{'langchain':<12} "
        + _adapter_status("langchain_core", "langchain-core", supported=">=0.3.74,<2")
    )
    typer.echo(
        f"{'langgraph':<12} " + _adapter_status("langgraph", "langgraph", supported=">=0.6,<2")
    )
    typer.echo(
        f"{'llamaindex':<12} "
        + _adapter_status("llama_index.core", "llama-index-core", supported=">=0.14,<0.15")
    )


def _adapter_status(module: str, distribution: str, *, supported: str) -> str:
    """Report the installed adapter version and the supported range.

    Printing the version matters: the collectors were validated against a known
    window, so "installed" alone hides the most common support question.
    """
    from importlib import metadata
    from importlib.util import find_spec

    try:
        spec = find_spec(module)
    except ModuleNotFoundError:
        spec = None
    if spec is None:
        return f"not installed (optional, supported {supported})"
    try:
        return f"{metadata.version(distribution)} (supported {supported})"
    except Exception:  # noqa: BLE001 - version metadata is best-effort
        return f"installed (supported {supported})"


def main() -> None:
    sys.argv = [sys.argv[0], *default_open_transform(sys.argv[1:])]
    app()


if __name__ == "__main__":
    main()
