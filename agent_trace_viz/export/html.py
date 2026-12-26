"""Self-contained, bilingual HTML export for a trace."""

from __future__ import annotations

import html
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TextIO

from agent_trace_viz.export import paged
from agent_trace_viz.export._source import ExportSource, TraceSource, open_export
from agent_trace_viz.parser.cost import USD_PRECISION
from agent_trace_viz.parser.models import Span
from agent_trace_viz.parser.summary import span_depths

ReportLanguage = Literal["en", "zh-CN"]

_LABELS_ZH = {
    "chat": "对话",
    "generate_content": "生成内容",
    "text_completion": "文本补全",
    "execute_tool": "工具",
    "invoke_agent": "智能体",
    "invoke_workflow": "工作流",
    "chain": "调用链",
    "create_agent": "创建智能体",
    "embeddings": "向量化",
    "retrieval": "检索",
    "unknown": "未知",
    "ok": "成功",
    "error": "失败",
    "unset": "未设置",
    "excessive_repeat": "重复调用工具",
    "excessive_retry": "重试过多",
    "context_overflow": "上下文接近上限",
    "silent_tool_failure": "工具异常后继续运行",
    "error_cascade": "多个子步骤失败",
    "latency_outlier": "耗时异常",
    "duplicate_prompt": "重复提示词",
}


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _format_ms(value: float | None) -> str:
    if value is None:
        return "—"
    if 0 < value < 0.001:
        return f"{value * 1_000_000:.0f}ns"
    if 0 < value < 0.1:
        return f"{value * 1_000:.1f}µs"
    return f"{value / 1000:.2f}s" if value >= 1000 else f"{value:.1f}ms"


def _format_usd(value: float) -> str:
    if not value:
        return "$0"
    if value < 0.001:
        digits = f"{value:.{USD_PRECISION}f}".rstrip("0").rstrip(".")
        return f"${digits}" if digits != "0" else "<$0.000000001"
    return f"${value:.6f}"


_JSON = json.JSONEncoder(ensure_ascii=False, indent=2)
_BLOCK = 32 * 1024


def _write_json(handle: TextIO, value: object, *, nested: bool = False) -> None:
    """Escape bounded chunks, adding two spaces per line for an outer array item."""

    # Encode a single record at a time. Escape in blocks so a long model
    # response cannot expand into another large HTML string in memory.
    encoded = _JSON.encode(value)
    for start in range(0, len(encoded), _BLOCK):
        text = encoded[start : start + _BLOCK]
        handle.write(_escape(text.replace("\n", "\n  ") if nested else text))


def _fields(
    span: Span, origin: int, total_ns: int, tr: Callable[[str, str], str]
) -> tuple[float, float, str, str, str, str, str]:
    start = max(0.0, ((span.start_time_ns - origin) / total_ns) * 100)
    end_ns = span.effective_end_ns
    width = max(0.35, ((end_ns - span.start_time_ns) / total_ns) * 100)
    tokens_in = "—" if span.input_tokens is None else f"{span.input_tokens:,}"
    tokens_out = "—" if span.output_tokens is None else f"{span.output_tokens:,}"
    tokens = "—"
    if span.input_tokens is not None or span.output_tokens is not None:
        mark = "*" if span.input_tokens is None or span.output_tokens is None else ""
        tokens = f"{(span.input_tokens or 0) + (span.output_tokens or 0):,}{mark} " + tr(
            "tok", "Token"
        )
    operation = tr(span.operation, _LABELS_ZH.get(span.operation, span.operation))
    status = tr(span.status, _LABELS_ZH.get(span.status, span.status))
    cost = _format_usd(span.cost_usd)
    if span.is_unpriced_model_call:
        cost = tr("Unavailable", "未计价")
    usage = tr(f"{tokens_in} input · {tokens_out} output", f"输入 {tokens_in} · 输出 {tokens_out}")
    return start, width, tokens, operation, status, cost, usage


def _write_card(
    handle: TextIO,
    span: Span,
    depth: int,
    origin: int,
    total_ns: int,
    tr: Callable[[str, str], str],
) -> None:
    start, width, tokens, operation, status, cost, usage = _fields(span, origin, total_ns, tr)
    error = " error" if span.status == "error" else ""
    handle.write(f"""
      <details class="span{error}" style="--depth:{depth}">
        <summary>
          <span class="status" aria-label="{_escape(status)}"></span>
          <span class="span-title"><strong>{_escape(span.name)}</strong><small>{_escape(span.model or "")}</small></span>
          <span class="badge {_escape(span.operation)}">{_escape(operation)}</span>
          <span class="metric">{_format_ms(span.duration_ms)}</span>
          <span class="metric">{tokens}</span>
          <span class="metric">{_escape(cost)}</span>
        </summary>
        <div class="waterfall" aria-label="{tr("Position in trace timeline", "在时间线中的位置")}">
          <span style="left:{start:.4f}%;width:{min(width, 100 - start):.4f}%"></span>
        </div>
        <div class="span-body">
          <dl>
            <dt>{tr("Span ID", "步骤 ID")}</dt><dd>{_escape(span.span_id)}</dd>
            <dt>{tr("Parent", "父步骤")}</dt><dd>{_escape(span.parent_span_id or tr("root", "根步骤"))}</dd>
            <dt>{tr("Latency", "耗时")}</dt><dd>{_format_ms(span.duration_ms)}</dd>
            <dt>{tr("Usage", "用量")}</dt><dd>{usage}</dd>
            <dt>{tr("Cost", "费用")}</dt><dd>{_escape(cost)}</dd>
            <dt>{tr("Status", "状态")}</dt><dd>{_escape(status)}</dd>
          </dl>
          <pre>""")
    _write_json(
        handle,
        {
            "attributes": span.attributes,
            "events": [event.model_dump(mode="json") for event in span.events],
            "error": span.error,
            "atv": span.atv,
        },
    )
    handle.write("""</pre>
        </div>
      </details>""")


def export_html(path: TraceSource, output: str | Path, *, lang: ReportLanguage = "en") -> Path:
    """Render a portable report. Large reports use a bundled offline reader."""
    if lang not in {"en", "zh-CN"}:
        raise ValueError("unsupported report language")

    with open_export(path, output) as (source, handle):
        _write_report(source, handle, lang)
    return Path(output)


def _write_report(source: ExportSource, handle: TextIO, lang: ReportLanguage) -> None:
    def tr(english: str, chinese: str) -> str:
        return chinese if lang == "zh-CN" else english

    trace = source.trace
    spans = source.ordered()
    origin = spans[0].start_time_ns if spans else 0
    total_ns = max((s.effective_end_ns for s in spans), default=origin) - origin
    total_in = sum(span.input_tokens or 0 for span in spans)
    total_out = sum(span.output_tokens or 0 for span in spans)
    coverage = trace.token_coverage
    token_total = f"{total_in + total_out:,}"
    token_hint = tr(
        f"{total_in:,} in · {total_out:,} out", f"输入 {total_in:,} · 输出 {total_out:,}"
    )
    if coverage == "missing":
        token_total = "—"
        token_hint = tr("usage unavailable", "未记录用量")
    elif coverage == "partial":
        token_total += "*"
        token_hint = tr("* recorded counts only", "* 仅含已记录用量")
    error_count = sum(span.status == "error" for span in spans)
    issues = source.issues
    simulated = any(s.atv.get("museum_demo") for s in spans)
    title = tr("Trace", "运行记录") + " " + _escape(trace.run_id)
    roots = len(trace.root_span_ids)
    health = tr("Review", "需检查") if issues or error_count else tr("Clean", "正常")
    cost = _format_usd(trace.total_cost_usd)
    cost_hint = tr("simulated cost", "模拟费用") if simulated else tr("local pricing", "本地估算")
    unavailable = sum(span.is_unpriced_model_call for span in spans)
    if unavailable:
        known = any(s.cost_source in {"reported", "computed"} for s in spans)
        cost = cost + "*" if known else "—"
        cost_hint = tr(f"{unavailable} unpriced", f"{unavailable} 次未计价")
        if known:
            cost_hint += tr(" · * priced calls only", " · * 仅含已计价调用")
    elif any(span.cost_source == "reported" for span in spans):
        cost_hint = tr("includes reported costs", "含记录中提供的费用")
    script, policy = paged.viewer() if paged.needs_pages(source) else ("", "")
    handle.write(f"""<!doctype html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; {policy}style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{title} · agent-trace-viz</title>
<style>
:root{{--bg:#080b11;--panel:#10151e;--raised:#151b26;--border:#273041;--text:#eef3fb;--muted:#93a0b4;--faint:#647187;--accent:#6d7cff;--ok:#2dd4a3;--err:#fb7185;--warn:#fbbf24;--mono:ui-monospace,SFMono-Regular,Menlo,monospace;color-scheme:dark}}
*{{box-sizing:border-box}} body{{margin:0;background:radial-gradient(circle at 80% 0,#17203b 0,transparent 30rem),var(--bg);color:var(--text);font:14px/1.5 Inter,ui-sans-serif,system-ui,sans-serif}}
.page{{max-width:1180px;margin:auto;padding:42px 28px 70px}} .brand{{display:flex;align-items:center;gap:9px;color:#b7c0ff;font:700 12px var(--mono);letter-spacing:.05em}} .brand::before{{content:"";width:10px;height:10px;border-radius:3px;background:linear-gradient(135deg,#8b5cf6,#3b82f6);box-shadow:0 0 18px #6366f1}}
header{{display:flex;justify-content:space-between;gap:30px;align-items:flex-end;margin:28px 0 24px}} h1{{margin:5px 0 2px;font-size:28px;letter-spacing:-.04em}} header p{{margin:0;color:var(--muted)}} .stamp{{color:var(--faint);font:11px var(--mono)}}
.stats{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:20px}} .stat{{padding:16px;border:1px solid var(--border);border-radius:12px;background:linear-gradient(145deg,var(--raised),var(--panel))}} .stat span{{display:block;color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.08em}} .stat strong{{display:block;margin-top:4px;font:700 18px var(--mono)}} .stat small{{color:var(--faint)}}
.notice{{padding:14px 16px;border:1px solid #4d3b17;border-radius:12px;background:#1c180e;margin-bottom:18px}} .notice h2{{font-size:12px;margin:0 0 8px;color:#fde68a}} .notice ul{{display:grid;gap:6px;margin:0;padding:0;list-style:none}} .notice li{{display:flex;gap:10px}} .notice li strong{{font:600 11px var(--mono);color:#fcd34d}} .notice li span{{color:#cbd5e1;font-size:12px}}
.section-head{{display:flex;justify-content:space-between;align-items:end;margin:28px 0 10px}} .section-head h2{{margin:0;font-size:17px}} .section-head p{{margin:0;color:var(--muted);font-size:12px}} .models{{max-width:55%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--faint);font:11px var(--mono)}}
.trace{{border:1px solid var(--border);border-radius:14px;overflow:hidden;background:var(--panel)}} .column-head{{display:grid;grid-template-columns:minmax(250px,1fr) 120px 90px 90px 100px;padding:10px 16px;color:var(--faint);font:10px var(--mono);text-transform:uppercase;letter-spacing:.06em;border-bottom:1px solid var(--border)}}
.span{{border-bottom:1px solid #202837}} .span:last-child{{border:0}} .span summary{{list-style:none;display:grid;grid-template-columns:12px minmax(220px,1fr) 120px 90px 90px 100px;gap:10px;align-items:center;min-height:56px;padding:8px 16px 8px calc(16px + var(--depth)*16px);cursor:pointer}} .span summary::-webkit-details-marker{{display:none}} .span summary:hover{{background:#171e29}} .status{{width:7px;height:7px;border-radius:50%;background:var(--ok);box-shadow:0 0 8px #2dd4a366}} .span.error .status{{background:var(--err)}}
.span-title{{display:flex;flex-direction:column;min-width:0}} .span-title strong{{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:12px}} .span-title small{{color:var(--faint);font:10px var(--mono)}} .badge{{justify-self:start;padding:3px 7px;border-radius:999px;background:#2b3450;color:#b9c2ff;font:600 9px var(--mono)}} .badge.execute_tool{{background:#12382f;color:#6ee7b7}} .badge.chat,.badge.text_completion{{background:#142d4d;color:#93c5fd}} .metric{{color:#b9c4d6;font:11px var(--mono);text-align:right}}
.waterfall{{position:relative;height:4px;background:#0b0f16}} .waterfall span{{position:absolute;inset-block:0;border-radius:3px;background:linear-gradient(90deg,#575fe8,#7c8aff)}} .span-body{{display:grid;grid-template-columns:240px 1fr;gap:18px;padding:16px 20px 20px;background:#0d1118}} dl{{display:grid;grid-template-columns:70px 1fr;align-content:start;gap:8px;margin:0}} dt{{color:var(--faint);font-size:10px;text-transform:uppercase}} dd{{margin:0;color:#cbd5e1;font:10px var(--mono);word-break:break-all}} pre{{max-height:360px;margin:0;padding:14px;overflow:auto;border:1px solid var(--border);border-radius:9px;background:#080b10;color:#b8c3d4;font:10px/1.55 var(--mono);white-space:pre-wrap;word-break:break-word}}
.raw details{{border:1px solid var(--border);border-radius:12px;background:var(--panel)}} .raw summary{{padding:13px 16px;cursor:pointer;color:var(--muted)}} .raw pre{{max-height:560px;border:0;border-top:1px solid var(--border);border-radius:0}} footer{{margin-top:26px;text-align:center;color:var(--faint);font:10px var(--mono)}}
@media(max-width:800px){{.page{{padding:24px 14px 50px}} header{{align-items:flex-start;flex-direction:column}} .stats{{grid-template-columns:repeat(2,1fr)}} .stats .stat:last-child{{grid-column:1/-1}} .column-head{{display:none}} .span summary{{grid-template-columns:12px minmax(140px,1fr) 84px;padding-left:calc(12px + var(--depth)*8px)}} .span summary .metric{{display:none}} .span-body{{grid-template-columns:1fr}} .models{{max-width:100%}}}}
@media print{{:root{{color-scheme:light;--bg:#fff;--panel:#fff;--raised:#fff;--border:#d8dee8;--text:#111827;--muted:#4b5563;--faint:#6b7280}} body{{background:#fff}} .page{{max-width:none;padding:20px}} .span-body{{background:#f8fafc}} pre{{background:#fff;color:#111827}}}}
h1,.stat strong,.notice li {{overflow-wrap:anywhere}}
.stat,.span-body pre,.span-title small {{min-width:0}}
.span-title small {{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.notice li strong {{flex:none}}
.span-body {{grid-template-columns:minmax(0,240px) minmax(0,1fr)}}
@media(max-width:800px){{.span-body{{grid-template-columns:minmax(0,1fr)}} .span summary{{grid-template-columns:12px minmax(0,1fr) auto}}}}
.pager{{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:12px 0;color:var(--muted);font:12px var(--mono)}}
.pager button,.pager input,.reader select{{color:var(--text);font:inherit;border:1px solid var(--border);background:var(--raised);border-radius:6px;padding:7px 10px;min-height:32px;max-width:100%}}
.pager button,.reader select{{cursor:pointer}}.pager input{{width:88px}}
.pager button:hover:not(:disabled),.pager :focus-visible{{border-color:var(--accent);outline:1px solid var(--accent)}}
.pager button:disabled{{opacity:.42;cursor:default}}.pager .range{{margin-right:auto}}
#steps-nav{{position:sticky;top:0;z-index:1;padding:10px 0;background:var(--bg);border-bottom:1px solid var(--border)}}
.reader select{{margin-bottom:10px;cursor:pointer}}.reader{{min-width:0}}.reader pre{{overflow-wrap:anywhere;tab-size:2;font-size:12px}}.reader .pager{{margin-top:0}}
.span[open] summary{{background:var(--raised)}}.span-title strong::before{{content:'▸ ';color:var(--accent)}}.span[open] .span-title strong::before{{content:'▾ '}}
#report h2{{font-size:17px}}#report small{{color:var(--muted)}}#report .notice h2{{font-size:12px}}
</style></head><body><div class="page">
<div class="brand">AGENT TRACE VIZ · {tr("PORTABLE REPORT", "离线报告")}</div>
<header><div><h1>{title}</h1><p>{tr("Execution topology, latency, usage, and structured payloads.", "查看步骤关系、耗时、用量和详细数据。")}</p></div>
<div class="stamp">{tr("offline · self-contained · schema 0.1", "离线可用 · 单文件 · 数据格式 0.1")}</div></header>
<section class="stats">
  <div class="stat"><span>{tr("Spans", "步骤数")}</span><strong>{trace.n_spans}</strong><small>{tr(f"{roots} root", f"{roots} 个根步骤")}</small></div>
  <div class="stat"><span>{tr("Latency", "耗时")}</span><strong>{_format_ms(total_ns / 1e6)}</strong><small>{tr("end to end", "总运行时间")}</small></div>
  <div class="stat"><span>{tr("Tokens", "Token 用量")}</span><strong>{token_total}</strong><small>{token_hint}</small></div>
  <div class="stat"><span>{tr("Estimated cost", "预估费用")}</span><strong>{_escape(cost)}</strong><small>{cost_hint}</small></div>
  <div class="stat"><span>{tr("Health", "运行状态")}</span><strong>{health}</strong><small>{tr(f"{error_count} errors · {len(issues)} findings", f"{error_count} 个错误 · {len(issues)} 个问题")}</small></div>
</section>
""")
    executed = next((s for s in spans if s.atv.get("replay_mode") == "executed"), None)
    if executed is not None:
        label = tr("Single-step replay", "单步重放")
        hint = tr(
            "Other steps were copied. No tools were executed. Run totals include the copies.",
            "其余步骤来自原记录，未执行工具。整次统计包含这些副本。",
        )
        provider = _escape(executed.atv.get("replay_provider", ""))
        handle.write(
            f'<section class="notice"><h2>{label} · {provider}</h2>'
            f"<strong>{_escape(executed.name)}</strong> · {hint}</section>"
        )
    if simulated:
        label = tr("Museum demo", "博物馆示例")
        hint = tr("The exchange and all metrics are fictional.", "问答内容与指标均为虚构。")
        handle.write(f'<section class="notice"><h2>{label}</h2>{hint}</section>')
    if script:
        depths = span_depths(trace)

        def summary(s: Span) -> dict[str, Any]:
            left, width, tokens, op, status, amount, usage = _fields(
                s, origin, max(total_ns, 1), tr
            )
            return {
                "name": s.name[:256],
                "id": s.span_id[:256],
                "parent": (s.parent_span_id or tr("root", "根步骤"))[:256],
                "model": (s.model or "")[:256],
                "op": op,
                "type": s.operation,
                "error": s.status == "error",
                "status": status,
                "depth": min(depths[s.span_id], 12),
                "time": _format_ms(s.duration_ms),
                "tokens": tokens,
                "cost": amount,
                "usage": usage,
                "left": round(left, 4),
                "width": round(min(width, 100 - left), 4),
            }

        paged.write_pages(
            source,
            handle,
            spans,
            summary,
            lambda key: tr(key, _LABELS_ZH.get(key, key)),
            lang == "zh-CN",
            script,
        )
        _footer(handle, tr)
        return
    if issues:
        heading = tr("STRUCTURAL FINDINGS", "问题提示")
        handle.write(f'<section class="notice"><h2>{heading}</h2><ul>')
        for issue in issues:
            kind = tr(issue.type, _LABELS_ZH.get(issue.type, issue.type))
            message = tr(issue.message, issue.message_zh or issue.message)
            handle.write(
                f'<li class="{_escape(issue.severity)}"><strong>{_escape(kind)}</strong>'
                f"<span>{_escape(message)}</span></li>"
            )
        handle.write("</ul></section>")
    handle.write(f"""
<section class="section-head"><div><h2>{tr("Execution timeline", "执行时间线")}</h2>
<p>{tr("Expand any span to inspect its complete local payload.", "展开任一步骤，查看事件、属性和错误详情。")}</p></div>
<div class="models">""")
    models = sorted({model for span in spans if (model := span.model)})
    for i, model in enumerate(models):
        if i:
            handle.write(" · ")
        handle.write(_escape(model))
    if not models:
        handle.write(tr("no model metadata", "未记录模型信息"))
    del models
    handle.write(f"""</div></section>
<div class="trace"><div class="column-head"><span>{tr("Span", "步骤")}</span><span>{tr("Operation", "操作")}</span>
<span>{tr("Latency", "耗时")}</span><span>{tr("Tokens", "Token")}</span><span>{tr("Cost", "费用")}</span></div>""")
    if spans:
        depths = span_depths(trace)
        for span in source.hydrate(spans):
            _write_card(handle, span, depths[span.span_id], origin, max(total_ns, 1), tr)
        del depths
    else:
        handle.write(f'<p style="padding:20px">{tr("No spans recorded.", "暂无步骤。")}</p>')
    handle.write(f"""</div>
<section class="section-head"><div><h2>{tr("Raw trace", "原始运行记录")}</h2><p>{tr("Canonical parsed representation.", "解析后的完整数据。")}</p></div></section>
<div class="raw"><details><summary>{tr("Show all JSON records", "查看全部 JSON 记录")}</summary><pre>[""")
    # Re-read in the same stable time order rather than caching payloads from the cards.
    for i, span in enumerate(source.hydrate(spans)):
        handle.write(",\n  " if i else "\n  ")
        _write_json(handle, span.model_dump(mode="json"), nested=True)
    if spans:
        handle.write("\n")
    handle.write("]</pre></details></div>")
    _footer(handle, tr)


def _footer(handle: TextIO, tr: Callable[[str, str], str]) -> None:
    handle.write(f"""
<footer>{tr("Generated locally by agent-trace-viz · no remote assets or telemetry", "由 agent-trace-viz 在本地生成 · 无需联网，不发送遥测数据")}</footer>
</div></body></html>""")
