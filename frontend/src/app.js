/* agent-trace-viz single-page viewer (no build step, no external deps). */
"use strict";

// Translate the interface only. IDs, payloads, JSON and notes remain verbatim.
function initialLanguage() {
  const requested = new URLSearchParams(location.search).get("lang");
  if (["zh", "zh-CN", "en"].includes(requested)) return requested === "en" ? "en" : "zh-CN";
  try {
    const saved = localStorage.getItem("atv-lang");
    if (["zh-CN", "en"].includes(saved)) return saved;
  } catch (_) { /* Local storage is optional. */ }
  return /^zh\b/i.test(navigator.language) ? "zh-CN" : "en";
}

let language = initialLanguage();
function tr(english, chinese) {
  return language === "zh-CN" ? chinese : english;
}

const state = {
  runs: [],
  runId: null,
  runMeta: null,
  trace: null,
  compact: false,
  issueCount: 0,
  issuePage: 0,
  tree: null,
  timeline: null,
  cost: null,
  issues: null,
  diff: null,
  diffA: null,
  diffB: null,
  diffChangedOnly: false,
  replaying: false,
  replayResult: null,
  exporting: false,
  summary: null,
  selectedRun: "a",
  tab: "timeline",
  selected: null,
  detailTab: "overview",
  rawSpan: "",
  rawWrap: true,
  treeCollapsed: new Set(),
  searchFilter: "",
  spanQuery: "",
  operationFilter: new Set(),
  requestSeq: 0,
  /* run-level search */
  find: { text: "", operation: "", status: "", errorsOnly: false, result: null, loading: false },
  /* live tail */
  live: {
    files: null,
    file: null,
    source: null,
    connected: false,
    spans: [],
    count: 0,
    status: "idle",
  },
  theme: window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark",
};

try {
  const preferred = localStorage.getItem("atv-theme");
  if (["light", "dark"].includes(preferred)) state.theme = preferred;
} catch (_) { /* Storage may be disabled. */ }

document.documentElement.dataset.theme = state.theme;

const TABS = [
  { id: "timeline", get label() { return tr("Timeline", "时间线"); }, shortcut: "1" },
  { id: "tree", get label() { return tr("Trace map", "调用树"); }, shortcut: "2" },
  { id: "insights", get label() { return tr("Insights", "分析"); }, shortcut: "3" },
  { id: "cost", get label() { return tr("Usage", "用量"); }, shortcut: "4" },
  { id: "find", get label() { return tr("Search", "搜索"); }, shortcut: "5" },
  { id: "diff", get label() { return tr("Compare", "对比"); }, shortcut: "6" },
  { id: "live", get label() { return tr("Live", "实时"); }, shortcut: "7" },
  { id: "raw", get label() { return tr("Raw", "原始数据"); }, shortcut: "8" },
];
const OP_COLORS = {
  chat: "#3571d9",
  generate_content: "#2563eb",
  text_completion: "#0ea5e9",
  execute_tool: "#09846f",
  invoke_agent: "#7656ce",
  invoke_workflow: "#a855f7",
  chain: "#f59e0b",
  create_agent: "#ec4899",
  embeddings: "#06b6d4",
  retrieval: "#14b8a6",
  unknown: "#6b7280",
};
const DIFF_COLORS = {
  identical: "#94a3b8",
  prompt_changed: "#f59e0b",
  response_changed: "#3b82f6",
  tool_args_changed: "#10b981",
  tool_result_changed: "#10b981",
  tokens_changed: "#06b6d4",
  status_changed: "#dc2626",
  error_changed: "#dc2626",
  model_changed: "#818cf8",
  changed: "#f59e0b",
};
const SEV_COLORS = { info: "#2563eb", warning: "#d97706", error: "#dc2626" };

// The fixed path set keeps the viewer usable without an icon service or fonts.
const ICONS = {
  timeline: "M3 5h11M7 12h14M3 19h7M17 5h3M13 19h4",
  tree: "M4 4h6v5H4zM14 10h6v4h-6zM14 17h6v4h-6zM7 9v10h7M7 12h7",
  insights: "M3 20h18M6 16V9M12 16V4M18 16v-5",
  cost: "M11 3a9 9 0 1 0 10 10H11zM15 3v6h6a7 7 0 0 0-6-6Z",
  find: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0ZM15 15l6 6",
  diff: "M3 7h18l-4-4M21 17H3l4 4",
  replay: "M2.5 10a9.5 9.5 0 1 1 2.1 8.2M2.5 4v6h6M10 8l6 4-6 4Z",
  live: "M2 12h5l3-8 4 16 3-8h5",
  raw: "M7 7l-5 5 5 5M17 7l5 5-5 5M14 4l-4 16",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 7v5l3 2",
  layers: "M3 7l9-4 9 4-9 4zM3 12l9 4 9-4M3 17l9 4 9-4",
  check: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM8 12l3 3 5-6",
  alert: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 7v6M12 16v.3",
  sun: "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0ZM12 2v2M12 20v2M2 12h2M20 12h2M5 5l1 1M18 18l1 1M5 19l1-1M18 6l1-1",
  moon: "M20 15A9 9 0 0 1 9 4a9 9 0 1 0 11 11Z",
  chat: "M4 4h16v12H9l-5 4zM8 8h8M8 12h5",
  tool: "M9 4L3 12l6 8M15 4l6 8-6 8",
};
function icon(name) {
  return `<svg class="icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${ICONS[name] || ICONS.layers}"/></svg>`;
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

async function api(path, options = {}) {
  const resp = await fetch(path, { headers: { Accept: "application/json" }, ...options });
  if (!resp.ok) {
    let detail = await resp.text();
    try { detail = JSON.parse(detail).detail || detail; } catch (_) { /* keep response text */ }
    throw new Error(`${resp.status} · ${detail}`);
  }
  return resp.json();
}

function fmtUsd(v) {
  const n = Number(v || 0);
  if (!n) return "$0";
  if (n < 0.001) return n < 0.000000001 ? "＜$0.000000001" : "$" + n.toFixed(9).replace(/0+$/, "");
  return "$" + n.toFixed(4);
}

function isModelSpan(span) {
  const attrs = span.attributes || {};
  return ["chat", "text_completion", "generate_content", "embeddings"].includes(span.operation)
    || Boolean(attrs["gen_ai.response.model"] || attrs["gen_ai.request.model"])
    || span.input_tokens != null || span.output_tokens != null
    || attrs["gen_ai.usage.input_tokens"] != null || attrs["gen_ai.usage.output_tokens"] != null;
}

function isUnpriced(span) {
  return span?.atv?.cost_source === "unavailable" && isModelSpan(span);
}

function formatCost(value, spans) {
  const group = Array.isArray(spans) ? spans : [spans];
  if (!group.some(isUnpriced)) return fmtUsd(value);
  const known = group.some((s) => ["reported", "computed"].includes(s?.atv?.cost_source));
  return known ? fmtUsd(value) + "*" : "—";
}

function fmtMs(v) {
  const n = Number(v || 0);
  if (n === 0) return "0ms";
  if (n > 0 && n < 0.1) return `${Math.max(1, Math.round(n * 1000))}µs`;
  return n >= 1000 ? `${(n / 1000).toFixed(2)}s` : `${n.toFixed(1)}ms`;
}

function fmtTokens(v) {
  const n = Number(v || 0);
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}m`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function tokenLabel(value, coverage, compact = true) {
  if (coverage === "missing") return "—";
  return (compact ? fmtTokens(value) : value.toLocaleString(language)) + (coverage === "partial" ? "*" : "");
}

// Count reported fields, including explicit zeroes, separately from their sums.
function tokenUsage(spans, compact = true) {
  let calls = 0, inputs = 0, outputs = 0, input = 0, output = 0;
  for (const span of spans) {
    const i = span.input_tokens ?? span.attributes?.["gen_ai.usage.input_tokens"];
    const o = span.output_tokens ?? span.attributes?.["gen_ai.usage.output_tokens"];
    if (i == null && o == null && !isModelSpan(span)) continue;
    calls++;
    if (i != null) { inputs++; input += i; }
    if (o != null) { outputs++; output += o; }
  }
  const coverage = (n, expected) => n === expected ? "complete" : n ? "partial" : "missing";
  const tokens = input + output;
  const overall = coverage(inputs + outputs, 2 * calls);
  return {
    tokens, coverage: overall,
    inputCount: inputs === calls ? input : null,
    outputCount: outputs === calls ? output : null,
    total: tokenLabel(tokens, overall, compact),
    input: tokenLabel(input, coverage(inputs, calls), compact),
    output: tokenLabel(output, coverage(outputs, calls), compact),
  };
}

function tokenHint(usage) {
  if (usage.coverage === "missing") return tr("Usage not reported", "未记录用量");
  if (usage.coverage === "partial") return tr("* Partial usage", "* 仅统计已知用量");
  return tr(`${usage.input} in · ${usage.output} out`, `输入 ${usage.input} · 输出 ${usage.output}`);
}

function fmtDate(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat(language, {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  }).format(date);
}

function operationLabel(op) {
  const name = ({ execute_tool: "tool", invoke_agent: "agent", text_completion: "completion" })[op] || op;
  return tr(name, ({
    chat: "对话", generate_content: "生成内容", text_completion: "文本补全",
    execute_tool: "工具", invoke_agent: "智能体", invoke_workflow: "工作流",
    chain: "调用链", create_agent: "创建智能体", embeddings: "向量化",
    retrieval: "检索", unknown: "未知",
  })[op] || name);
}

function statusLabel(status) {
  return tr(status, ({ ok: "成功", error: "失败", unset: "未设置" })[status] || status);
}

function opBadge(op) {
  return `<span class="op-badge" style="--op:${OP_COLORS[op] || OP_COLORS.unknown}">${esc(operationLabel(op))}</span>`;
}

function operationIcon(op) {
  const glyph = { invoke_agent: "tree", chat: "chat", execute_tool: "tool" }[op];
  return `<span class="op-icon" style="--op:${OP_COLORS[op] || OP_COLORS.unknown}">${icon(glyph)}</span>`;
}

function highlight(text, needle) {
  const safe = esc(text);
  if (!needle) return safe;
  const pattern = esc(needle).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  try {
    return safe.replace(new RegExp(pattern, "gi"), (match) => `<mark>${match}</mark>`);
  } catch (_) {
    return safe;
  }
}

function statTile(label, value, hint, tone = "") {
  return `<div class="insight-tile ${tone}">
    <span class="tile-label">${esc(label)}</span>
    <strong class="tile-value">${esc(value)}</strong>
    ${hint ? `<small>${esc(hint)}</small>` : ""}
  </div>`;
}

function spanByName(id, run) {
  if (!id) return null;
  if (state.tab === "diff") {
    const index = run === "b" ? state.diff?.spans_b : state.diff?.spans_a;
    return index && Object.hasOwn(index, id) ? index[id] : null;
  }
  return (state.trace || []).find((s) => s.span_id === id) || null;
}

function showToast(message, tone = "ok") {
  const toast = document.getElementById("toast");
  toast.textContent = message;
  toast.className = `toast ${tone}`;
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => { toast.className = "toast hidden"; }, 3200);
}

/* ------------------------------------------------------------- bootstrap */
// The sidebar starts with the newest files. Deep links, trend points and
// replays may refer to older runs. Never substitute a partial search match.
async function findRunRow(id, file, active = () => true) {
  const query = Array.from(file || id).slice(0, 200).join("");
  const params = new URLSearchParams({ query, limit: 1000 });
  let offset = 0;
  while (active()) {
    params.set("offset", offset);
    const page = await api(`/api/runs?${params}`);
    const match = page.runs.find((r) => r.run_id === id && (!file || r.source_file === file));
    if (match) return match;
    offset += page.runs.length;
    if (!page.runs.length || offset >= page.total) break;
  }
  return null;
}

async function loadRuns() {
  document.getElementById("main").innerHTML = renderLoading(tr("Loading runs", "正在加载运行记录"));
  const data = await api("/api/runs");
  const requested = state.runId || new URLSearchParams(window.location.search).get("run");
  const runs = data.runs || [];
  let initial = runs.find((r) => r.run_id === requested);
  if (!initial && requested && data.total > runs.length) {
    initial = await findRunRow(requested);
    if (initial) runs.push(initial);
  }
  state.runs = runs;
  renderRunList();
  if (state.runs.length && !state.runId) {
    if (requested && !initial) showToast(tr("Requested run unavailable. Showing the latest file.",
      "指定记录不存在，已显示最新文件。"), "error");
    initial ||= state.runs[0];
    state.diffA = initial.run_id;
    state.diffB = (state.runs.find((run) => run.run_id !== initial.run_id) || initial).run_id;
    await selectRun(initial.run_id);
  } else {
    render();
  }
}

// Read both the column layout and legacy rows. Keep no payloads or wire
// buffers. Compact headers are read-only, so repeated metadata can be shared.
function openOverview(data, runId) {
  const col = Object.fromEntries(data.columns.map((name, i) => [name, i]));
  const { vectors, dictionary } = data;
  const rows = vectors ? new Array(vectors.id.length) : data.rows;
  const read = vectors
    ? (key, i) => dictionary[key] ? dictionary[key][vectors[key][i]] : vectors[key][i]
    : (key, i) => rows[i][col[key]];
  const scale = 100 / Math.max(data.duration_ms, 1e-6);
  const counts = Object.create(null);
  const models = new Map(), metadata = new Map();
  for (let i = 0; i < rows.length; i++) {
    const operation = read("op", i), parent = read("parent", i);
    counts[operation] = (counts[operation] || 0) + 1;
    // Keys are tuples of small dictionary indices, never user strings.
    const modelKey = vectors && `${vectors.request_model[i]},${vectors.response_model[i]},${vectors.tool[i]}`;
    let attributes = models.get(modelKey);
    if (!attributes) {
      attributes = { "gen_ai.request.model": read("request_model", i),
        "gen_ai.response.model": read("response_model", i), "gen_ai.tool.name": read("tool", i) };
      if (vectors && models.size < 256) models.set(modelKey, attributes);
    }
    const metaKey = vectors && `${vectors.source[i]},${vectors.replay[i]},${vectors.provider[i]},${vectors.sample[i]}`;
    let atv = metadata.get(metaKey);
    if (!atv) {
      atv = { cost_source: read("source", i), replay_mode: read("replay", i),
        replay_provider: read("provider", i), museum_demo: read("sample", i) };
      if (vectors && metadata.size < 256) metadata.set(metaKey, atv);
    }
    rows[i] = {
      run_id: runId, span_id: read("id", i), name: read("name", i), operation, status: read("status", i),
      parent_span_id: vectors && typeof parent === "number" ? vectors.id[parent] ?? null : parent,
      parentIndex: vectors ? typeof parent === "number" ? parent : -1 : undefined,
      x_start_pct: read("start_ms", i) * scale, width_pct: read("duration_ms", i) * scale,
      duration_ms: read("duration_ms", i), self_ms: read("self_ms", i),
      input_tokens: read("input", i), output_tokens: read("output", i), cost_usd: read("usd", i),
      attributes, atv,
    };
  }
  state.runMeta = { operation_counts: counts };
  state.trace = rows;
  state.timeline = { total_duration_ms: data.duration_ms };
  state.cost = { total_usd: data.total_usd };
  state.issues = data.issues;
  state.issueCount = data.issue_count;
}

async function selectRun(runId) {
  releaseRows();
  releaseDiff();
  const requestId = ++state.requestSeq;
  const row = state.runs.find((run) => run.run_id === runId);
  state.compact = row?.compact === true;
  state.issuePage = 0;
  state.issues = state.cost = state.timeline = state.runMeta = null;
  state.runId = runId;
  state.trace = null;
  state.rawSpan = "";
  state.find.loading = false;
  state.find.requestId = 0;
  clearTimeout(renderFind.timer);
  renderExportControls();
  document.getElementById("runToggle").textContent = runId;
  toggleRuns(false);
  state.selected = null;
  state.detailTab = "overview";
  state.tree = null;
  state.treeCollapsed.clear();
  state.spanQuery = "";
  state.operationFilter.clear();
  state.diff = null;
  state.diffA = runId;
  state.summary = null;
  state.find.result = null;
  if (!state.diffB || state.diffB === runId) {
    state.diffB = (state.runs.find((run) => run.run_id !== runId) || {}).run_id || runId;
  }
  renderDetail();
  renderRunList();
  document.getElementById("main").innerHTML = renderLoading(tr("Loading trace", "正在加载调用记录"));
  const base = `/api/runs/${encodeURIComponent(runId)}`;
  try {
    if (state.compact) {
      const overview = await api(base + "/overview?layout=columns");
      if (requestId !== state.requestSeq) return;
      openOverview(overview, runId);
    } else {
      const [meta, trace, timeline, cost, issues, summary] = await Promise.all([
        api(base), api(base + "/spans?flat=true"), api(base + "/timeline"), api(base + "/cost"),
        api(base + "/issues").catch(() => null), api(base + "/summary").catch(() => null),
      ]);
      if (requestId !== state.requestSeq) return;
      state.runMeta = meta;
      state.trace = trace.spans;
      state.timeline = timeline;
      state.cost = cost;
      state.issues = issues?.issues ?? null;
      state.issueCount = state.issues?.length ?? 0;
      state.summary = summary;
    }
  } catch (error) {
    if (requestId === state.requestSeq) throw error;
    return;
  }
  if (row && row.token_coverage == null) {
    row.token_coverage = tokenUsage(state.trace).coverage;
    renderRunList();
  }
  const url = new URL(window.location.href);
  url.searchParams.set("run", runId);
  window.history.replaceState(null, "", url);
  render();
  document.getElementById("main").scrollTop = 0;
  document.getElementById("app").scrollTop = 0;
}

function toggleRuns(open) {
  document.getElementById("runToggle").setAttribute("aria-expanded", String(open));
}

function renderLoading(label) {
  return `<div class="loading-state" role="status">
    <span class="spinner" aria-hidden="true"></span>
    <div><strong>${esc(label)}</strong><span>${tr("Parsing spans and building views…", "正在解析步骤并生成视图…")}</span></div>
  </div>`;
}

function renderRunList() {
  const el = document.getElementById("runList");
  const hadFocus = document.activeElement && document.activeElement.id === "runSearch";
  const filter = state.searchFilter.toLowerCase();
  const filtered = state.runs.filter((r) =>
    !filter || [r.run_id, r.source_file, ...(r.models || [])].join(" ").toLowerCase().includes(filter)
  );
  const selection = hadFocus ? [document.activeElement.selectionStart, document.activeElement.selectionEnd] : null;
  el.innerHTML = `<div class="sidebar-title"><div><h3>${tr("Trace runs", "运行记录")}</h3><span>${filtered.length} ${tr("of", "/")} ${state.runs.length}</span></div></div>
    <div class="sidebar-search">
      <input id="runSearch" type="search" aria-label="${tr("Filter trace runs", "筛选运行记录")}" placeholder="${tr("Filter runs…", "按名称、文件或模型筛选…")}" value="${esc(state.searchFilter)}" />
    </div>` + (filtered.length
    ? filtered.map((r) => `
      <button type="button" title="${esc(r.run_id)} · ${esc(r.source_file)}" class="run-card ${r.run_id === state.runId ? "active" : ""}" data-run="${esc(r.run_id)}" aria-pressed="${r.run_id === state.runId}">
        <div class="run-card-head"><span class="rid">${esc(r.run_id)}</span>${r.error_count ? `<span class="run-error">${r.error_count} ${tr(r.error_count === 1 ? "error" : "errors", "个错误")}</span>` : `<span class="run-ok" aria-label="${tr("Complete", "已完成")}" title="${tr("Complete", "已完成")}"></span>`}</div>
        <div class="meta"><span>${r.n_spans} ${tr("spans", "个步骤")}</span><span>${fmtMs(r.duration_ms)}</span><span>${tokenLabel((r.input_tokens || 0) + (r.output_tokens || 0), r.token_coverage)} ${tr("tok", "Token")}</span></div>
        <div class="run-foot"><span>${esc((r.models || [])[0] || tr("no model", "无模型"))}</span><time>${esc(fmtDate(r.created_at))}</time></div>
      </button>`).join("")
    : `<div class="empty">${state.runs.length ? tr("No matching runs.", "没有匹配的运行记录。") : tr("No traces found.<br>Run a collector to produce a .jsonl file.", "暂无运行记录。<br>请用采集器生成 .jsonl 文件。")}</div>`);
  el.insertAdjacentHTML("beforeend", `<div class="shortcuts">
    <div><span>${tr("Switch views", "切换视图")}</span><span><kbd>1</kbd> – <kbd>8</kbd></span></div>
    <div><span>${tr("Focus search", "聚焦搜索框")}</span><kbd>/</kbd></div>
    <div><span>${tr("Close details", "关闭详情")}</span><kbd>Esc</kbd></div>
  </div>`);
  const searchInput = document.getElementById("runSearch");
  if (searchInput) {
    const applyFilter = (e) => {
      if (e.isComposing || !e.target.isConnected) return;
      state.searchFilter = e.target.value;
      renderRunList();
    };
    searchInput.addEventListener("input", applyFilter);
    searchInput.addEventListener("compositionend", applyFilter);
    /* Maintain focus after re-render */
    if (hadFocus) {
      searchInput.focus();
      searchInput.setSelectionRange(...selection);
    }
  }
  el.querySelectorAll(".run-card").forEach((card) => {
    card.addEventListener("click", () => selectRun(card.dataset.run).catch(renderFatal));
  });
}

function renderFatal(error) {
  document.getElementById("main").innerHTML = `<div class="fatal-state" role="alert">
    ${icon("alert")}<div><strong>${tr("Could not load this trace", "无法加载这条运行记录")}</strong><p>${esc(error.message)}</p>
    <button class="mini-btn" id="retryTrace" type="button">${tr("Try again", "重试")}</button></div>
  </div>`;
  document.getElementById("retryTrace").addEventListener("click", () => {
    (state.runId ? selectRun(state.runId) : loadRuns()).catch(renderFatal);
  });
}

function switchTab(id) {
  if (!state.trace) return;
  if (state.tab === "diff" && id !== "diff") releaseDiff();
  if (state.compact && id !== "tree") state.tree = null;
  state.tab = id;
  toggleRuns(false);
  render();
  document.getElementById("main").scrollTop = 0;
  document.getElementById("app").scrollTop = 0;
  document.querySelector("#tabs .active")?.focus({ preventScroll: true });
}

function renderTabs() {
  const nav = document.getElementById("tabs");
  nav.innerHTML = TABS.map((t) =>
    `<button type="button" data-tab="${t.id}" class="${t.id === state.tab ? "active" : ""}" aria-current="${t.id === state.tab ? "page" : "false"}" aria-keyshortcuts="${t.shortcut}" title="${t.label} · ${t.shortcut}">${icon(t.id)}${t.label}</button>`
  ).join("");
  nav.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
}

function render() {
  const previousRows = releaseRows();
  renderExportControls();
  if (!state.runId || !state.trace) {
    document.getElementById("main").innerHTML =
      `<div class="empty-state"><strong>${tr("No traces yet", "暂无运行记录")}</strong>
       <span>${tr("Start a collector or run", "启动采集器或运行")} <code>agent-trace-viz demo</code>${tr(", then refresh the run list.", "，然后刷新列表。")}</span>
       <button type="button" class="mini-btn" id="reloadRuns">${tr("Refresh runs", "刷新记录")}</button></div>`;
    document.getElementById("reloadRuns").addEventListener("click", () => loadRuns().catch(renderFatal));
    return;
  }
  renderTabs();
  const main = document.getElementById("main");
  main.innerHTML = '<div id="statsWrap"></div><div id="issuesWrap"></div><div id="tabContent"></div>';
  // Compare can target two runs unrelated to the sidebar selection.
  if (state.tab !== "diff") {
    renderStatsBar(document.getElementById("statsWrap"));
    renderIssues(document.getElementById("issuesWrap"));
  }
  const content = document.getElementById("tabContent");
  if (state.tab === "timeline") renderTimeline(content, previousRows);
  if (state.tab === "tree") renderTree(content, previousRows).catch((error) => { if (content.isConnected) renderFatal(error); });
  if (state.tab === "insights") renderInsights(content);
  if (state.tab === "cost") renderCost(content);
  if (state.tab === "find") renderFind(content);
  if (state.tab === "diff") renderDiff(content);
  if (state.tab === "live") renderLive(content);
  if (state.tab === "raw") renderRaw(content);
  renderDetail();
}

/* ----------------------------------------------------------- stats bar */
function renderStatsBar(container) {
  const spanCount = state.trace ? state.trace.length : 0;
  const totalCost = state.cost ? state.cost.total_usd : 0;
  const totalDuration = state.timeline ? state.timeline.total_duration_ms : 0;
  const issueCount = state.issueCount;
  let errors = 0, unavailable = 0, replay, sample = false;
  for (const span of state.trace) {
    if (span.status === "error") errors++;
    if (isUnpriced(span)) unavailable++;
    if (span.atv?.replay_mode === "executed") replay ||= span;
    if (span.atv?.museum_demo) sample = true;
  }
  const usage = tokenUsage(state.trace);
  const card = (glyph, label, value, hint, tone = "") =>
    `<div class="stat-card ${tone}"><span class="stat-label">${icon(glyph)}${label}</span>
       <strong>${esc(value)}</strong><small>${esc(hint)}</small></div>`;
  const review = issueCount || errors;
  const health = review ? tr("Review", "需检查") : state.issues ? tr("Clean", "正常") : tr("Unknown", "未知");
  const opCount = Object.keys(state.runMeta?.operation_counts || {}).length;
  const run = state.runs.find((r) => r.run_id === state.runId);
  container.innerHTML = `<div class="run-heading"><h1 id="runLabel">${esc(state.runId)}</h1>
    <span>${sample ? tr("Fictional example", "虚构示例") + " · " : ""}${esc(run?.source_file || "")}</span></div>
    ${replay ? `<p class="replay-context"><strong>${replayLabel(replay.atv.replay_provider)} · ${esc(replay.name)}</strong>
      ${tr("Only this step was replayed. Totals include copied steps from the original run.",
        "只重放了这一步，汇总数据包含从原运行记录复制的步骤。")}</p>` : ""}
    ${sample ? `<p class="sample-mobile">${tr("Fictional example · simulated metrics", "虚构示例 · 指标均为模拟值")}</p>` : ""}
    <div class="stats-bar">
      ${card("layers", tr("Spans", "步骤数"), spanCount, tr(`${opCount} operation type${opCount === 1 ? "" : "s"}`, `${opCount} 种操作`))}
      ${card("clock", tr("Latency", "耗时"), fmtMs(totalDuration), tr("Elapsed time", "总运行时间"))}
      ${card("insights", "Token", tokenLabel(usage.tokens, usage.coverage, false), tokenHint(usage))}
      ${card("cost", tr("Est. cost", "预估费用"), formatCost(totalCost, state.trace),
        sample ? tr("Simulated cost", "模拟费用") : unavailable ? tr(`${unavailable} unpriced`, `${unavailable} 次未计价`) : tr("Local pricing", "按本地价格表估算"))}
      ${card(!review && state.issues ? "check" : "alert", tr("Health", "运行状态"), health,
        state.issues ? tr(`${errors} error${errors === 1 ? "" : "s"} · ${issueCount} issue${issueCount === 1 ? "" : "s"}`,
          `${errors} 个错误 · ${issueCount} 个问题`) : tr("Checks unavailable", "检查结果不可用"),
        !review && state.issues ? "healthy" : "attention")}
    </div>`;
}

/* ------------------------------------------------------------- issues */
const issueNames = {
  context_overflow: "上下文接近上限", duplicate_prompt: "提示词重复",
  error_cascade: "连续失败", excessive_repeat: "重复调用", excessive_retry: "频繁重试",
  latency_outlier: "耗时异常", silent_tool_failure: "工具异常后仍在执行",
};

function renderIssues(main) {
  if (!state.issues?.length) return;
  const wrap = document.createElement("div");
  wrap.className = "issues-banner";
  const start = state.issuePage * 20;
  const page = state.compact ? state.issues : state.issues.slice(start, start + 20);
  wrap.innerHTML = `<span class="issues-count">${state.issueCount} ${tr(state.issueCount === 1 ? "issue" : "issues", "个问题")}</span>` +
    page.map((i) => `
      <button class="issue-item ${esc(i.severity)}" data-span="${esc(i.span_id || "")}" title="${esc(tr(i.message, i.message_zh || i.message))}">
        <span class="issue-dot" style="background:${SEV_COLORS[i.severity] || SEV_COLORS.info}"></span>
        <span class="issue-type">${esc(tr(i.type, issueNames[i.type] || i.type))}</span>
        <span class="issue-msg">${esc(tr(i.message, i.message_zh || i.message))}</span>
      </button>`).join("");
  if (state.issueCount > 20) {
    const end = start + page.length;
    wrap.insertAdjacentHTML("beforeend", `<span>${start + 1}–${end}</span>
      <button type="button" class="mini-btn" data-page="-1" ${start ? "" : "disabled"}>${tr("Previous", "上一页")}</button>
      <button type="button" class="mini-btn" data-page="1" ${end < state.issueCount ? "" : "disabled"}>${tr("Next", "下一页")}</button>`);
    for (const button of wrap.querySelectorAll("[data-page]")) button.onclick = async () => {
      const next = state.issuePage + Number(button.dataset.page);
      if (state.compact) {
        const controls = wrap.querySelectorAll("[data-page]");
        controls.forEach((el) => { el.disabled = true; });
        try {
          const batch = await api(`/api/runs/${encodeURIComponent(state.runId)}/issues?offset=${next * 20}&limit=20`);
          if (!wrap.isConnected) return;
          if (batch.total !== state.issueCount) throw new Error();
          state.issues = batch.issues;
        } catch (_) {
          controls[0].disabled = !start;
          controls[1].disabled = end >= state.issueCount;
          return showToast(tr("Could not load findings. Try reloading the run.", "问题加载失败，请尝试刷新记录。"), "error");
        }
      }
      state.issuePage = next;
      main.replaceChildren();
      renderIssues(main);
    };
  }
  main.appendChild(wrap);
  wrap.querySelectorAll(".issue-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.span) {
        state.selected = btn.dataset.span;
        state.selectedRun = "a";
        render();
        /* Smooth scroll to the selected span element after DOM update */
        setTimeout(() => {
          const target = document.querySelector('.waterfall-row.selected') ||
                         document.querySelector('.trace-node.selected');
          if (target) {
            target.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });
          }
        }, 50);
      }
    });
  });
}

/* --------------------------------------------------------------- timeline */
// Keep the normal page scrollbar. Only materialize nearby rows of long lists.
const WINDOW_THRESHOLD = 250;
let detachRows = null;

function releaseRows() {
  const position = detachRows?.();
  detachRows = null;
  return position;
}

function mountRows(canvas, count, markup, selector, previous) {
  const header = canvas.previousElementSibling;
  const main = document.getElementById("main"), app = document.getElementById("app");
  const nodes = new Map();
  let viewport, height, first = 0, page = 1;
  const key = canvas.id;
  const saved = previous?.key === key && previous.run === state.runId ? previous : null;
  let position = saved?.position || 0;
  canvas.setAttribute("role", "list");
  canvas.setAttribute("aria-label", tr("Steps · Use arrows, Home or End", "步骤列表 · 使用方向键、Home 或 End 导航"));

  const add = (i, before) => {
    const row = document.createElement("div");
    row.className = "window-row";
    row.dataset.index = i;
    row.setAttribute("role", "listitem");
    row.setAttribute("aria-posinset", i + 1);
    row.setAttribute("aria-setsize", count);
    row.innerHTML = markup(i);
    row.querySelector(selector).tabIndex = -1;
    const toggle = row.querySelector("[data-toggle]");
    if (toggle) toggle.tabIndex = -1;
    nodes.set(i, row);
    canvas.insertBefore(row, before);
    return row;
  };
  const offset = () => viewport.getBoundingClientRect().top + header.offsetHeight - canvas.getBoundingClientRect().top;
  const paint = (target) => {
    const top = offset();
    position = Math.max(0, top / height);
    first = Math.min(count - 1, Math.floor(position));
    page = Math.max(1, Math.floor((viewport.clientHeight - header.offsetHeight) / height));
    const start = Math.max(0, first - 6), end = Math.min(count, first + page + 8);
    // Keep a focused button or the origin of an open detail drawer mounted.
    let active = target, next = null;
    for (const [i, row] of nodes) {
      const focused = row.contains(document.activeElement);
      if (focused && active == null) active = i;
      if ((i < start || i >= end) && !focused && !row.querySelector(".selected")) {
        row.remove();
        nodes.delete(i);
      } else if (i >= end) next = row;
    }
    for (let i = end - 1; i >= start; i--) {
      next = nodes.get(i) || add(i, next);
      next.style.top = `${i * height}px`;
    }
    for (const [i, row] of nodes) {
      row.querySelector(selector).tabIndex = i === (active ?? first) ? 0 : -1;
    }
  };
  const onScroll = () => {
    // Native scroll events are already frame-coalesced. Reconcile only across row boundaries.
    position = Math.max(0, offset() / height);
    if (Math.floor(position) !== first) paint();
  };
  const size = () => {
    if (!canvas.isConnected) return;
    const port = getComputedStyle(main).overflowY === "auto" ? main : app;
    const h = canvas.firstElementChild.getBoundingClientRect().height;
    if (h !== height || port !== viewport) {
      viewport = port;
      height = h;
      canvas.style.height = `${height * count}px`;
      if (position) viewport.scrollTop += position * height - offset();
    }
    paint();
  };
  canvas.addEventListener("keydown", (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.isComposing) return;
    const row = event.target.closest(".window-row");
    if (!row) return;
    const i = Number(row.dataset.index);
    const toggle = row.querySelector("[data-toggle]");
    if (toggle && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
      event.preventDefault();
      if (toggle.getAttribute("aria-expanded") === String(event.key === "ArrowLeft")) toggle.click();
      return;
    }
    const indices = { Home: 0, End: count - 1, ArrowDown: i + 1, ArrowUp: i - 1, PageDown: i + page, PageUp: i - page };
    if (!Object.hasOwn(indices, event.key)) return;
    event.preventDefault();
    const index = Math.max(0, Math.min(count - 1, indices[event.key]));
    const y = index * height - offset();
    const bottom = y + height - (viewport.clientHeight - header.offsetHeight);
    if (!index) viewport.scrollTop = 0;
    else viewport.scrollTop += y < 0 ? Math.floor(y) : Math.max(0, Math.ceil(bottom));
    paint(index);
    nodes.get(index).querySelector(selector).focus({ preventScroll: true });
  });
  add(0, null);
  size();
  const observer = new ResizeObserver(size);
  observer.observe(app);
  observer.observe(canvas);
  observer.observe(header);
  main.addEventListener("scroll", onScroll, { passive: true });
  app.addEventListener("scroll", onScroll, { passive: true });
  const run = state.runId;
  detachRows = () => {
    observer.disconnect();
    main.removeEventListener("scroll", onScroll);
    app.removeEventListener("scroll", onScroll);
    return { key, run, position };
  };
}

// The column layout supplies parent positions. Only older payloads need an ID map.
function parentLookup(spans) {
  if (spans[0]?.parentIndex != null) return (span) => span.parentIndex;
  const ids = new Map();
  for (let i = 0; i < spans.length; i++) ids.set(spans[i].span_id, i);
  return (span) => ids.get(span.parent_span_id) ?? -1;
}

function renderTimeline(main, previous = releaseRows()) {
  const parentOf = parentLookup(state.trace);
  const depthOf = (span) => {
    let depth = 0;
    const seen = new Set();
    while (depth < 6) {
      const parent = parentOf(span);
      if (parent < 0 || seen.has(parent)) break;
      seen.add(parent);
      depth += 1;
      span = state.trace[parent];
    }
    return depth;
  };
  // The server merges overlapping children before computing exclusive time.
  const timings = state.compact ? null : new Map(state.timeline.lanes.flatMap((lane) =>
    lane.spans.map((entry) => [entry.span_id, entry])));
  const totalMs = state.timeline.total_duration_ms;
  const operations = state.compact ? Object.keys(state.runMeta.operation_counts)
    : [...new Set(state.trace.map((span) => span.operation))];
  const query = state.spanQuery.trim().toLowerCase();
  const visible = !state.operationFilter.size && !query ? state.trace : state.trace
    .filter((span) => {
      if (state.operationFilter.size && !state.operationFilter.has(span.operation)) return false;
      if (!query) return true;
      const haystack = [
        span.name,
        span.operation,
        operationLabel(span.operation),
        span.status,
        statusLabel(span.status),
        span.attributes?.["gen_ai.request.model"],
        span.attributes?.["gen_ai.response.model"],
        span.attributes?.["gen_ai.tool.name"],
      ].join(" ").toLowerCase();
      return haystack.includes(query);
    });
  const firstReplay = visible.find(canReplay);
  const filters = operations.map((op) => `
    <button type="button" class="filter-chip ${state.operationFilter.has(op) ? "active" : ""}" data-operation="${esc(op)}" aria-pressed="${state.operationFilter.has(op)}">
      <span style="background:${OP_COLORS[op] || OP_COLORS.unknown}"></span>${esc(operationLabel(op))}
    </button>`).join("");
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((fraction) =>
    `<span style="left:${fraction * 100}%">${fmtMs(totalMs * fraction)}</span>`
  ).join("");
  const windowed = visible.length > WINDOW_THRESHOLD;
  const row = (span) => {
    const timing = timings ? timings.get(span.span_id) : span;
    const duration = timing?.duration_ms ?? span.duration_ms ?? 0;
    const left = timing?.x_start_pct ?? 0;
    const width = timing?.width_pct ?? 0;
    const self = timing?.self_ms ?? duration;
    const depth = depthOf(span);
    const context = span.attributes?.["gen_ai.tool.name"] || span.attributes?.["gen_ai.response.model"] ||
      span.attributes?.["gen_ai.request.model"];
    const secondary = context && !span.name.includes(context) ? context : operationLabel(span.operation);
    const selected = span.span_id === state.selected && state.selectedRun === "a";
    return `<div class="waterfall-row ${span.status === "error" ? "error" : ""} ${selected ? "selected" : ""}">
      <button type="button" class="waterfall-label" data-span="${esc(span.span_id)}" title="${tr("Open", "查看")} ${esc(span.name)}">
        <span class="span-id" style="--depth:${depth}">
          ${operationIcon(span.operation)}
          <span class="span-summary">
            <strong>${esc(span.name)}</strong>
            <small>${span.status === "error" ? `<b class="error-text">${tr("Failed", "失败")} · </b>` : ""}${esc(secondary)}</small>
          </span>
        </span>
        <span class="waterfall-duration">${fmtMs(duration)}</span>
        <span class="waterfall-self" title="${tr("Exclusive time", "自身耗时")}">${fmtMs(self)}</span>
      </button>
      <div class="waterfall-track">
        <button type="button" class="waterfall-bar" data-span="${esc(span.span_id)}" tabindex="-1"
          style="left:min(${left}%, 100% - 5px);width:${width}%;--bar-color:${OP_COLORS[span.operation] || OP_COLORS.unknown}"
          title="${esc(span.name)} · ${fmtMs(duration)} · ${tr("self", "自身耗时")} ${fmtMs(self)} · ${formatCost(span.cost_usd, span)}">
          ${width > 11 ? esc(operationLabel(span.operation)) : ""}
        </button>
      </div>
    </div>`;
  };
  main.innerHTML = `
    <section class="view-head">
      <h2>${tr("Timeline", "时间线")}</h2>
      <div class="timeline-actions">
        <span class="view-count" role="status">${tr(`${visible.length} of ${state.trace.length} span${state.trace.length === 1 ? "" : "s"}`, `显示 ${visible.length} / ${state.trace.length} 个步骤`)}</span>
        ${firstReplay ? `<button type="button" class="mini-btn primary" id="openReplay" aria-haspopup="dialog" title="${tr("Edit the prompt for", "编辑此步骤的提示词")} · ${esc(firstReplay.name)}">${icon("replay")}${tr("Replay", "重放")}</button>` : ""}
      </div>
    </section>
    <div class="trace-toolbar">
      <label class="span-search">${icon("find")}<input id="spanSearch" type="search" aria-label="${tr("Filter spans", "筛选步骤")}" placeholder="${tr("Filter spans…", "筛选步骤…")}" value="${esc(state.spanQuery)}"><kbd>/</kbd></label>
      <div class="operation-filters">${filters}</div>
      <button type="button" class="mini-btn" id="clearSpanFilters" ${!state.spanQuery && !state.operationFilter.size ? "disabled" : ""}>${tr("Clear", "清除")}</button>
    </div>
    <div class="waterfall-shell ${windowed ? "windowed" : ""}">
      <div class="waterfall-head">
        <div class="waterfall-columns">
          <span>${tr("Span", "步骤")}</span><span>${tr("Duration", "总耗时")}</span>
          <span title="${tr("Time excluding child spans", "扣除子步骤后的耗时")}">${tr("Self", "自身耗时")}</span>
        </div>
        <div class="waterfall-axis">${ticks}</div>
      </div>
      <div id="waterfallCanvas" class="waterfall-canvas">
        ${windowed ? "" : visible.map(row).join("") || `<div class="empty-state"><strong>${tr("No spans match", "没有匹配的步骤")}</strong><span>${tr("Clear filters to restore the full trace.", "清除筛选条件即可查看全部步骤。")}</span></div>`}
      </div>
    </div>`;
  const canvas = main.querySelector("#waterfallCanvas");
  if (windowed) mountRows(canvas, visible.length, (i) => row(visible[i]), ".waterfall-label", previous);
  main.querySelector("#openReplay")?.addEventListener("click", () => {
    state.selected = firstReplay.span_id;
    state.selectedRun = "a";
    state.detailTab = "replay";
    renderDetail();
  });
  const search = document.getElementById("spanSearch");
  const filterSpans = (event) => {
    // Keep the field mounted while an input method is composing characters.
    if (event.isComposing || !search.isConnected || search.value === state.spanQuery) return;
    const { selectionStart, selectionEnd } = event.target;
    state.spanQuery = event.target.value;
    renderTimeline(main);
    const input = document.getElementById("spanSearch");
    input.focus();
    input.setSelectionRange(selectionStart, selectionEnd);
  };
  search.addEventListener("input", filterSpans);
  search.addEventListener("compositionend", filterSpans);
  main.querySelectorAll(".filter-chip").forEach((button) => {
    button.addEventListener("click", () => {
      const operation = button.dataset.operation;
      if (state.operationFilter.has(operation)) state.operationFilter.delete(operation);
      else state.operationFilter.add(operation);
      renderTimeline(main);
      Array.from(main.querySelectorAll(".filter-chip")).find((b) => b.dataset.operation === operation)?.focus();
    });
  });
  document.getElementById("clearSpanFilters").addEventListener("click", () => {
    state.spanQuery = "";
    state.operationFilter.clear();
    renderTimeline(main);
    main.querySelector("#spanSearch").focus();
  });
  canvas.addEventListener("click", (event) => {
    const element = event.target.closest("button[data-span]");
    if (!element) return;
    state.selected = element.dataset.span;
    state.selectedRun = "a";
    canvas.querySelector(".selected")?.classList.remove("selected");
    const selected = element.closest(".waterfall-row");
    selected.classList.add("selected");
    if (windowed) selected.querySelector(".waterfall-label").focus({ preventScroll: true });
    renderDetail();
  });
}

/* ------------------------------------------------------------------ tree */
// Store indices into the existing headers, with a virtual root at index n.
// No copies of spans or per-leaf child arrays are needed, even on deep traces.
function treeLinks(spans) {
  const n = spans.length, parentOf = parentLookup(spans);
  const first = new Int32Array(n + 1).fill(-1), next = new Int32Array(n), counts = new Uint32Array(n + 1);
  for (let i = n - 1; i >= 0; i--) {
    const parent = parentOf(spans[i]);
    const root = parent < 0 ? n : parent;
    next[i] = first[root];
    first[root] = i;
    counts[root]++;
  }
  return { first, next, counts };
}

async function renderTree(main, previous = releaseRows()) {
  const windowed = state.compact || state.trace.length > WINDOW_THRESHOLD || state.summary?.totals?.max_depth > 12;
  if (windowed && !state.tree) state.tree = treeLinks(state.trace);
  if (!state.tree) {
    const requestedRun = state.runId;
    main.innerHTML = renderLoading(tr("Building trace map", "正在生成调用树"));
    const data = await api(`/api/runs/${encodeURIComponent(requestedRun)}/spans`);
    if (!main.isConnected || state.runId !== requestedRun || state.tab !== "tree") return;
    state.tree = data.roots;
  }
  let order, depths, visible = 0;
  if (windowed) {
    const { first, next } = state.tree;
    const n = state.trace.length, stack = [];
    order = new Uint32Array(n);
    depths = new Uint32Array(n);
    let i = first[n];
    while (i >= 0) {
      order[visible] = i;
      depths[visible++] = stack.length;
      if (first[i] >= 0 && !state.treeCollapsed.has(state.trace[i].span_id)) {
        stack.push(next[i]);
        i = first[i];
      } else {
        i = next[i];
        while (i < 0 && stack.length) i = stack.pop();
      }
    }
  }
  const snippet = (node, count) => {
    const event = [...(node.events || [])].reverse().find((item) =>
      item.body && (item.body.content != null || Object.keys(item.body).length)
    );
    if (!event) {
      if (state.compact) return tr("Open step for details", "打开步骤查看详情");
      return count ? tr(`${count} direct child span${count === 1 ? "" : "s"}`, `${count} 个直接子步骤`) :
        tr("No messages", "暂无消息");
    }
    const value = event.body.content ?? event.body;
    const text = typeof value === "string" ? value : JSON.stringify(value);
    return text.length > 96 ? `${text.slice(0, 96)}…` : text;
  };
  const row = (node, depth, count = node.children?.length) => {
    const hasChildren = Boolean(count);
    const collapsed = state.treeCollapsed.has(node.span_id);
    const selected = node.span_id === state.selected && state.selectedRun === "a";
    const model = node.attributes?.["gen_ai.response.model"] || node.attributes?.["gen_ai.request.model"] || node.attributes?.["gen_ai.tool.name"] || "";
    return `<div class="trace-node-row" style="--depth:${Math.min(depth, 6)}">
        ${hasChildren ? `<button type="button" class="tree-toggle" data-toggle="${esc(node.span_id)}" aria-label="${collapsed ? tr("Expand", "展开") : tr("Collapse", "收起")} ${esc(node.name)}" aria-expanded="${!collapsed}">${collapsed ? "+" : "−"}</button>` : '<span class="tree-toggle leaf">•</span>'}
        <button type="button" class="trace-node ${selected ? "selected" : ""} ${node.status === "error" ? "error" : ""}" data-span="${esc(node.span_id)}">
          ${operationIcon(node.operation)}
          <span class="node-main"><span class="node-title">${windowed && depth > 6 ? `<small>${tr(`Level ${depth + 1}`, `第 ${depth + 1} 层`)}</small> ` : ""}${esc(node.name)}</span><span class="node-snippet">${esc(snippet(node, count))}</span></span>
          <span class="node-context">${opBadge(node.operation)}${model ? `<span>${esc(model)}</span>` : ""}</span>
          <span class="node-metrics"><strong>${fmtMs(node.duration_ms)}</strong><span>${formatCost(node.cost_usd, node)}</span></span>
          <span class="node-status ${esc(node.status)}" role="img" aria-label="${esc(statusLabel(node.status))}" title="${esc(statusLabel(node.status))}"></span>
        </button>
      </div>`;
  };
  const build = (nodes, depth = 0) => `<ol class="trace-level depth-${depth}">${nodes.map((node) => `
    <li class="trace-branch">${row(node, depth)}
      ${node.children?.length && !state.treeCollapsed.has(node.span_id) ? build(node.children, depth + 1) : ""}
    </li>`).join("")}</ol>`;
  main.innerHTML = `
    <section class="view-head">
      <h2>${tr("Trace map", "调用树")}</h2>
      <div class="view-actions"><button type="button" class="mini-btn" id="expandTree">${tr("Expand all", "全部展开")}</button><button type="button" class="mini-btn" id="collapseTree">${tr("Collapse all", "全部收起")}</button></div>
    </section>
    <div class="trace-map ${windowed ? "windowed" : ""}"><div class="trace-map-legend">
      <span><i class="status-dot ok"></i>${tr("completed", "已完成")}</span>
      <span><i class="status-dot error"></i>${tr("failed", "失败")}</span>
      <span>${tr(`${state.trace.length} node${state.trace.length === 1 ? "" : "s"}`, `${state.trace.length} 个节点`)}</span>
    </div>${windowed ? '<div id="treeCanvas"></div>' : build(state.tree)}</div>`;
  if (windowed && visible) {
    mountRows(main.querySelector("#treeCanvas"), visible,
      (i) => row(state.trace[order[i]], depths[i], state.tree.counts[order[i]]), ".trace-node", previous);
  }
  main.querySelector(".trace-map").addEventListener("click", (event) => {
    const toggle = event.target.closest("[data-toggle]");
    if (toggle) {
      const id = toggle.dataset.toggle;
      if (state.treeCollapsed.has(id)) state.treeCollapsed.delete(id);
      else state.treeCollapsed.add(id);
      renderTree(main);
      const replacement = Array.from(main.querySelectorAll("[data-toggle]")).find((b) => b.dataset.toggle === id);
      (windowed ? replacement?.nextElementSibling : replacement)?.focus({ preventScroll: true });
      return;
    }
    const button = event.target.closest(".trace-node[data-span]");
    if (!button) return;
    state.selected = button.dataset.span;
    state.selectedRun = "a";
    main.querySelector(".trace-node.selected")?.classList.remove("selected");
    button.classList.add("selected");
    if (windowed) button.focus({ preventScroll: true });
    renderDetail();
  });
  document.getElementById("expandTree").addEventListener("click", () => {
    state.treeCollapsed.clear();
    renderTree(main);
    document.getElementById("expandTree").focus();
  });
  document.getElementById("collapseTree").addEventListener("click", () => {
    state.treeCollapsed.clear();
    for (const node of state.trace) if (node.parent_span_id) state.treeCollapsed.add(node.parent_span_id);
    renderTree(main);
    document.getElementById("collapseTree").focus();
  });
}

/* ------------------------------------------------------------------ cost */
// Aggregate rows omit per-span pricing and usage coverage. Index source spans once per view.
function groupedMetrics() {
  const groups = { model: new Map(), operation: new Map(), tool: new Map() };
  for (const span of state.trace) {
    const attrs = span.attributes || {};
    const add = (map, key) => {
      if (!map.has(key)) map.set(key, []);
      map.get(key).push(span);
    };
    add(groups.operation, span.operation);
    add(groups.model, String(attrs["gen_ai.response.model"] || attrs["gen_ai.request.model"] || "unknown"));
    if (attrs["gen_ai.tool.name"]) add(groups.tool, String(attrs["gen_ai.tool.name"]));
  }
  const costFor = (group, key, usd) => {
    const cost = formatCost(usd, groups[group].get(key) || []);
    return cost === "—" ? tr("Unavailable", "未计价") : cost;
  };
  const tokensFor = (group, key, compact) => tokenUsage(groups[group].get(key) || [], compact);
  return { costFor, tokensFor };
}

function renderCost(main) {
  if (state.compact && !state.cost.by_model) {
    main.innerHTML = renderLoading(tr("Loading usage", "正在加载用量"));
    api(`/api/runs/${encodeURIComponent(state.runId)}/cost`).then((result) => {
      if (!main.isConnected) return;
      state.cost = result;
      renderCost(main);
    }).catch((error) => { if (main.isConnected) renderFatal(error); });
    return;
  }
  const c = state.cost;
  const { costFor, tokensFor } = groupedMetrics();
  const unavailable = state.trace.filter(isUnpriced).length;
  const usage = tokenUsage(state.trace, false);
  const incomplete = usage.coverage !== "complete";
  let maxUsd = 1e-9;
  for (const group of [c.by_model, c.by_operation, c.by_tool]) {
    for (const row of group) maxUsd = Math.max(maxUsd, row.usd);
  }
  const bar = (label, value, color, extra = "") => `
    <div class="bar-row">
      <div class="bar-label" title="${esc(label)}">${esc(label)}</div>
      <div class="bar-track"><div class="bar-fill ${color}" style="width:${(value / maxUsd) * 100}%"></div></div>
      <div class="bar-value">${esc(extra || fmtUsd(value))}</div>
    </div>`;
  main.innerHTML = `
    <section class="view-head">
      <h2>${tr("Usage", "用量")}</h2>
    </section>
    ${unavailable || incomplete ? `<div class="pricing-notice"><span>i</span><div>
      <strong>${incomplete ? tr("Incomplete token data", "Token 用量不完整") : tr("Missing cost data", "部分步骤未计价")}</strong>
      <p>${unavailable ? tr(`${unavailable} model call${unavailable === 1 ? " lacks" : "s lack"} usage data or a local price. `,
        `${unavailable} 次模型调用缺少 Token 用量或本地价格。`) : ""}${tr("— means unavailable. * marks totals based on partial data.",
        "— 表示缺少数据，* 表示只计入已知数据。")}</p>
    </div></div>` : ""}
    <div class="cost-card">
      <div class="token-split">
        <strong>${tr("Token breakdown", "Token 构成")}</strong>
        <span>${tr("Input", "输入")} ${usage.input}</span>
        <span>${tr("Output", "输出")} ${usage.output}</span>
      </div>
      ${!incomplete && usage.tokens ? `<div class="token-track"><div style="width:${100 * c.total_tokens_in / usage.tokens}%"></div></div>` : ""}
    </div>
    <div class="cost-card"><div class="card-heading"><h3>${tr("Cost by span", "各步骤费用")}</h3><small id="costScale"></small></div><div id="costSteps"></div></div>
    <div class="cost-grid"><div class="cost-card"><h4>${tr("By model", "按模型")}</h4>
      ${c.by_model.map((m) => {
        const { input, output } = tokensFor("model", m.model, false);
        return bar(m.model, m.usd, "", `${costFor("model", m.model, m.usd)} · ${tr(`${input} in / ${output} out`, `输入 ${input} / 输出 ${output}`)}`);
      }).join("") ||
        `<div class="empty">${tr("No model usage recorded.", "未记录模型用量。")}</div>`}
    </div>
    <div class="cost-card"><h4>${tr("By operation", "按操作类型")}</h4>
      ${c.by_operation.map((o) => bar(operationLabel(o.op), o.usd, "green",
        `${costFor("operation", o.op, o.usd)} · ${tr(`${o.count} span${o.count === 1 ? "" : "s"}`, `${o.count} 个步骤`)}`)).join("")}
    </div>
    <div class="cost-card"><h4>${tr("By tool", "按工具")}</h4>
      ${c.by_tool.map((t) => bar(t.tool, t.usd, "amber",
        `${tr(`${t.count} call${t.count === 1 ? "" : "s"}`, `${t.count} 次调用`)} · ${costFor("tool", t.tool, t.usd)}`)).join("") ||
        `<div class="empty">${tr("No tool spans in this run.", "本次运行未调用工具。")}</div>`}
    </div></div>`;
  const steps = main.querySelector("#costSteps");
  renderFlame(steps, main.querySelector("#costScale"));
  steps.addEventListener("click", (event) => {
    const cell = event.target.closest("button[data-span]");
    if (!cell) return;
    state.selected = cell.dataset.span;
    state.selectedRun = "a";
    cell.focus({ preventScroll: true });
    renderDetail();
  });
}

function renderFlame(container, scale) {
  const spans = state.trace, priced = [];
  let total = 0, peak = 0;
  for (let i = 0; i < spans.length; i++) {
    const cost = spans[i].cost_usd;
    if (!(cost > 0)) continue;
    priced.push(i);
    total += cost;
    peak = Math.max(peak, cost);
  }
  if (!priced.length) {
    container.innerHTML = `<div class="empty">${tr("No positive costs recorded.", "没有已记录的非零费用。")}</div>`;
    return;
  }
  // Walk each parent link at most once across pages. -2 marks the current path.
  const parentOf = parentLookup(spans), depths = new Int32Array(spans.length).fill(-1);
  const depthOf = (index) => {
    const path = [];
    let i = index;
    while (i >= 0 && depths[i] === -1) {
      depths[i] = -2;
      path.push(i);
      i = parentOf(spans[i]);
    }
    let depth = i < 0 ? -1 : Math.max(-1, depths[i]);
    while (path.length) depths[path.pop()] = ++depth;
    return depths[index];
  };
  const size = 50;
  if (priced.length > (state.compact ? size : WINDOW_THRESHOLD)) {
    const pages = Math.ceil(priced.length / size);
    scale.textContent = tr(`Largest step · ${fmtUsd(peak)}`, `单步最高 ${fmtUsd(peak)}`);
    container.innerHTML = `<p class="cost-page-note">${tr(
      "Positive costs in time order. Depth starts at 0. Bars use the most expensive step in the entire run as their scale.",
      "按时间顺序显示费用大于零的步骤。根步骤深度为 0，所有页面的条形宽度均以整次运行的最高单步费用为基准。"
    )}</p>
    <form class="raw-pager">
      <button type="button" class="mini-btn" id="costPrev">${tr("Previous", "上一页")}</button>
      <label>${tr("Page", "页码")} <input id="costPage" type="number" inputmode="numeric" min="1" max="${pages}" required> / ${pages}</label>
      <button type="submit" class="mini-btn">${tr("Go", "跳转")}</button>
      <button type="button" class="mini-btn" id="costNext">${tr("Next", "下一页")}</button>
      <span role="status" class="cost-page-note"></span>
    </form>
    <div class="cost-page-list"></div>`;
    const page = container.querySelector("#costPage"), prev = container.querySelector("#costPrev"), next = container.querySelector("#costNext");
    let current = 1;
    const show = (number) => {
      current = number;
      page.value = number;
      prev.disabled = number === 1;
      next.disabled = number === pages;
      const start = (number - 1) * size, end = Math.min(start + size, priced.length);
      container.querySelector("[role=status]").textContent = tr(
        `Steps ${start + 1}–${end} of ${priced.length}`, `第 ${start + 1}–${end} 步，共 ${priced.length} 步`);
      const list = container.querySelector(".cost-page-list");
      list.scrollTop = 0;
      list.innerHTML = priced.slice(start, end).map((i) => {
        const s = spans[i], depth = depthOf(i);
        return `<button type="button" class="cost-step" data-span="${esc(s.span_id)}" title="${esc(s.name)}">
          <span>${tr(`Depth ${depth}`, `${depth} 层`)}</span><strong>${esc(s.name)}</strong>
          <span class="bar-track"><span class="bar-fill" style="width:${100 * s.cost_usd / peak}%"></span></span>
          <span>${fmtUsd(s.cost_usd)}</span></button>`;
      }).join("");
    };
    page.form.onsubmit = (event) => { event.preventDefault(); if (page.checkValidity()) show(page.valueAsNumber); };
    prev.onclick = () => { show(current - 1); if (prev.disabled) page.focus(); };
    next.onclick = () => { show(current + 1); if (next.disabled) page.focus(); };
    show(1);
    return;
  }
  scale.textContent = tr("Width shows share of cost", "宽度表示费用占比");
  const tiers = new Map();
  priced.forEach((i) => {
    const d = depthOf(i);
    if (!tiers.has(d)) tiers.set(d, []);
    tiers.get(d).push(spans[i]);
  });
  const rows = [...tiers.keys()].sort((x, y) => x - y).map((d) => `
    <div class="flame-row">
      <div class="flame-depth" title="${tr(`Depth ${d}`, `深度 ${d}`)}">${tr(`d${d}`, `${d} 层`)}</div>
      <div class="flame-track">${tiers.get(d).map((s) => `
        <button type="button" class="flame-cell" data-span="${esc(s.span_id)}" title="${esc(s.name)}\n${fmtUsd(s.cost_usd)} · ${fmtMs(s.duration_ms)}" style="width:${Math.max((s.cost_usd / total) * 100, 0.5)}%;background:${OP_COLORS[s.operation] || OP_COLORS.unknown}">${esc(s.name)}</button>`).join("")}
      </div>
    </div>`).join("");
  container.innerHTML = `<div class="flame">${rows}</div>`;
}

/* -------------------------------------------------------------- insights */
const trendView = { metric: "duration_ms", limit: 20, query: "" };

async function openTrendRuns(panel, rows) {
  if (panel.getAttribute("aria-busy") === "true") return;
  const chart = panel.querySelector(".trend-readout");
  panel.setAttribute("aria-busy", "true");
  try {
    const missing = rows.filter((r) => !state.runs.some((s) => s.run_id === r.run_id && s.source_file === r.source_file));
    const extra = await Promise.all(missing.map((row) =>
      findRunRow(row.run_id, row.source_file, () => chart.isConnected)));
    if (extra.some((row) => !row)) throw new Error("Run unavailable");
    if (!chart.isConnected) return;
    if (extra.length) {
      state.runs.push(...extra);
      renderRunList();
    }
    if (rows.length === 1) return selectRun(rows[0].run_id).catch(renderFatal);
    state.diffA = rows[0].run_id;
    state.diffB = rows[1].run_id;
    state.diff = null;
    state.diffChangedOnly = false;
    state.replayResult = null;
    switchTab("diff");
  } catch (_) {
    if (chart.isConnected) showToast(tr("Could not open the run. Refresh the list and try again.",
      "无法打开记录，请刷新列表后重试。"), "error");
  } finally {
    panel.removeAttribute("aria-busy");
  }
}

function drawTrendChart(panel, report, label) {
  const rows = report.runs;
  const count = rows.length;
  const metric = trendView.metric;
  const skipped = [
    [report.excluded_replays, tr("replays", "重放")],
    [report.excluded_sanitized, tr("sanitized", "脱敏副本")],
    [report.excluded_duplicates, tr("duplicate IDs", "重复 ID")],
    [report.excluded_empty, tr("empty", "空文件")],
    [report.excluded_invalid, tr("unreadable", "无法读取")],
  ].filter(([n]) => n).map(([n, reason]) => `${reason} × ${n}`).join(" · ");
  const exclusions = skipped ? `<p class="trend-note">${tr("Skipped before filtering", "筛选前已跳过")} · ${esc(skipped)}</p>` : "";
  if (!count) {
    panel.innerHTML = `<p role="status">${trendView.query
      ? tr("No matching runs. Try another ID or filename.", "没有匹配记录，请更换 ID 或文件名。")
      : tr("Open a directory of original recordings to see trends.", "打开包含原始运行记录的目录即可查看趋势。")}</p>${exclusions}`;
    return;
  }
  const values = rows.map((r) => metric === "error_rate"
    ? r.error_rate ?? (r.span_count ? r.error_count / r.span_count : null) : r[metric]);
  const peak = Math.max(0, ...values.filter(Number.isFinite));
  const missing = values.filter((v) => !Number.isFinite(v)).length;
  const format = (v) => {
    if (!Number.isFinite(v)) return tr("Unavailable", "数据不全");
    const number = v.toLocaleString(language, { maximumFractionDigits: 9 });
    if (metric === "cost_usd") return "$" + number;
    if (metric === "tokens") return number + tr(v === 1 ? " token" : " tokens", " Token");
    if (metric === "duration_ms") return number + " ms";
    return v > 0 && v < 0.0001 ? "<0.01%" : (100 * v).toLocaleString(language, { maximumFractionDigits: 2 }) + "%";
  };
  const stamp = (r) => new Date(Number(r.started_ns.slice(0, -6) || 0));
  const dates = rows.map((r) => stamp(r).toISOString().slice(0, 19).replace("T", " ")
    + "." + r.started_ns.padStart(9, "0").slice(-9) + " UTC");
  const reading = (i) => format(values[i]) + (metric === "error_rate"
    ? ` (${rows[i].error_count}/${rows[i].span_count})` : "");
  const current = rows.findIndex((r) => r.run_id === state.runId);
  const initial = current < 0 ? count - 1 : current;
  const first = rows[0], last = rows[count - 1];
  const button = (r, i) => {
    const v = values[i];
    const title = `${r.run_id} · ${r.source_file}\n${dates[i]}\n${label} · ${reading(i)}`;
    const mark = Number.isFinite(v)
      ? `<i style="height:${peak ? v / peak * 100 : 0}%"></i>` : '<span aria-hidden="true">—</span>';
    return `<button type="button" class="trend-point" data-index="${i}" tabindex="${i === initial ? 0 : -1}"
      aria-current="${i === current}" title="${esc(title)}" aria-label="${tr("Open", "打开")} ${esc(title)}">${mark}</button>`;
  };
  panel.innerHTML = `
    <div class="trend-readout"><strong></strong><span></span><time></time></div>
    ${count === 1 ? `<p role="status">${tr("One matching run. A trend needs at least two.", "仅有一条匹配记录，至少需要两条才能查看趋势。")}</p>`
    : `<div class="trend-plot">
        <div class="trend-scale" aria-hidden="true"><span>${peak ? esc(format(peak)) : ""}</span><span>0</span></div>
        <div class="trend-scroll">
          <div class="trend-bars" role="group" aria-label="${esc(label)} · ${tr("Use arrow keys to explore runs", "使用方向键浏览记录")}">
            ${rows.map(button).join("")}
          </div>
        </div>
      </div>`}
    ${count === 1 && current === 0 ? "" : `<div class="trend-footer">
      ${count === 1 ? `<button type="button" class="mini-btn" id="trendOpen">${tr("Open run", "打开记录")}</button>`
      : `<span>${esc(fmtDate(stamp(first)))} → ${esc(fmtDate(stamp(last)))}</span>
        <button type="button" class="mini-btn primary" id="compareTrend" title="${esc(first.run_id)} → ${esc(last.run_id)}">${icon("diff")}${tr("Compare first and latest", "对比首尾两次运行")}</button>`}
    </div>`}
    ${missing ? `<p class="trend-note">${tr(`— marks unavailable data in ${missing} of ${count} runs.`, `— 表示数据不全，共 ${missing} / ${count} 条。`)}</p>` : ""}
    ${exclusions}`;
  const readout = panel.querySelector(".trend-readout");
  const inspect = (i) => {
    readout.querySelector("strong").textContent = reading(i);
    readout.querySelector("span").textContent = rows[i].run_id;
    readout.querySelector("time").textContent = fmtDate(stamp(rows[i]));
    readout.title = `${rows[i].source_file} · ${dates[i]}`;
  };
  inspect(initial);
  if (count === 1) {
    if (current < 0) panel.querySelector("#trendOpen").onclick = () => openTrendRuns(panel, [first]);
    return;
  }
  panel.querySelector("#compareTrend").onclick = () => openTrendRuns(panel, [first, last]);
  const buttons = [...panel.querySelectorAll(".trend-point")];
  let cursor = initial;
  buttons.forEach((node, i) => {
    node.onclick = () => openTrendRuns(panel, [rows[i]]);
    node.onpointerenter = () => inspect(i);
    node.onpointerleave = () => inspect(buttons.includes(document.activeElement) ? cursor : initial);
    node.onfocus = () => {
      buttons[cursor].tabIndex = -1;
      cursor = i;
      node.tabIndex = 0;
      inspect(i);
    };
    node.onblur = () => inspect(initial);
    node.onkeydown = (event) => {
      const next = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: count - 1 }[event.key];
      if (!Number.isInteger(next)) return;
      event.preventDefault();
      buttons[next]?.focus();
    };
  });
  const scroll = panel.querySelector(".trend-scroll");
  scroll.scrollLeft = buttons[initial].offsetLeft - (scroll.clientWidth - buttons[initial].offsetWidth) / 2;
}

function renderRunTrends(panel) {
  const metrics = {
    duration_ms: tr("Latency", "耗时"), tokens: tr("Tokens", "Token 用量"),
    cost_usd: tr("Cost", "费用"), error_rate: tr("Error rate", "步骤错误率"),
  };
  const filterHint = tr("Filter by run ID or file", "按运行 ID 或文件名筛选");
  panel.innerHTML = `
    <div class="trend-header">
      <h3 id="trendHeading">${tr("Run trends", "运行趋势")} <small role="status"></small></h3>
      <input type="search" maxlength="200" id="trendFilter" placeholder="${filterHint}" aria-label="${filterHint}" value="${esc(trendView.query)}">
      <select id="trendMetric" aria-label="${tr("Trend metric", "趋势指标")}">
        ${Object.entries(metrics).map(([key, name]) => `<option value="${key}">${name}</option>`).join("")}
      </select>
      <select id="trendWindow" aria-label="${tr("Run window", "记录范围")}">
        ${[5, 10, 20, 50, 100].map((n) => `<option value="${n}">${tr(`Last ${n}`, `最近 ${n} 条`)}</option>`).join("")}
      </select>
    </div><div class="trend-body"></div>`;
  const filter = panel.querySelector("#trendFilter");
  const metric = panel.querySelector("#trendMetric");
  const limit = panel.querySelector("#trendWindow");
  const body = panel.querySelector(".trend-body");
  const count = panel.querySelector("small");
  metric.value = trendView.metric;
  limit.value = String(trendView.limit);
  let report, timer, request;
  const load = async () => {
    clearTimeout(timer);
    if (!panel.isConnected || state.tab !== "insights") return;
    request?.abort();
    const controller = request = new AbortController();
    const params = new URLSearchParams({ limit: limit.value });
    trendView.query = filter.value;
    if (filter.value) params.set("query", filter.value);
    report = null;
    count.textContent = tr("Loading…", "加载中…");
    body.replaceChildren();
    try {
      const data = await api(`/api/trends?${params}`, { signal: controller.signal });
      if (!panel.isConnected || controller.signal.aborted) return;
      count.textContent = tr(data.total === 1 ? "1 run" : `${data.runs.length} of ${data.total} runs`,
        `${data.runs.length} / ${data.total} 条`);
      drawTrendChart(body, data, metrics[trendView.metric]);
      report = data;
    } catch (_) {
      if (!panel.isConnected || controller.signal.aborted) return;
      count.textContent = "";
      body.innerHTML = `<p role="alert">${tr("Could not load trends.", "趋势加载失败。")}
        <button type="button" class="mini-btn">${tr("Retry", "重试")}</button></p>`;
      body.querySelector("button").onclick = load;
    }
  };
  metric.onchange = () => {
    trendView.metric = metric.value;
    if (report) drawTrendChart(body, report, metrics[trendView.metric]);
  };
  limit.onchange = () => { trendView.limit = Number(limit.value); load(); };
  filter.oninput = (event) => {
    clearTimeout(timer);
    if (!event.isComposing) timer = setTimeout(load, 300);
  };
  filter.oncompositionend = () => { clearTimeout(timer); timer = setTimeout(load, 300); };
  filter.onkeydown = (event) => { if (!event.isComposing && event.key === "Enter") load(); };
  load();
}

function renderInsights(main) {
  if (!state.summary) {
    main.innerHTML = renderLoading(tr("Computing run insights", "正在分析运行记录"));
    api(`/api/runs/${encodeURIComponent(state.runId)}/summary`)
      .then((data) => {
        if (!main.isConnected) return;
        state.summary = data;
        renderInsights(main);
      })
      .catch((error) => { if (main.isConnected) renderFatal(error); });
    return;
  }
  const s = state.summary;
  const t = s.totals;
  const { costFor, tokensFor } = groupedMetrics();
  const unavailable = state.trace.filter(isUnpriced).length;
  const usage = tokenUsage(state.trace);
  const timeline = s.token_timeline || [];
  const peak = Math.max(1, ...timeline.map((b) => b.tokens_in + b.tokens_out));
  const bars = timeline.map((b, i) => {
    const total = b.tokens_in + b.tokens_out;
    const h = Math.max(total > 0 ? 4 : 1, (total / peak) * 100);
    const inH = total ? (b.tokens_in / total) * h : 0;
    const usage = tr(`${b.tokens_in} in / ${b.tokens_out} out · ${b.cumulative} cumulative`,
      `输入 ${b.tokens_in} / 输出 ${b.tokens_out} · 累计 ${b.cumulative}`);
    return `<div class="tok-col" title="t+${fmtMs(b.t_ms)} · ${esc(usage)}">
      <div class="tok-stack" style="height:${h}%">
        <span class="tok-out" style="height:${h - inH}%"></span>
        <span class="tok-in" style="height:${inH}%"></span>
      </div><i>${i % 6 === 0 ? fmtMs(b.t_ms) : ""}</i>
    </div>`;
  }).join("");
  const groupTable = (group, title, rows, keyLabel) => `
    <div class="insight-card">
      <div class="insight-card-head"><h4>${esc(title)}</h4><small>${rows.length}</small></div>
      ${rows.length ? `<table class="insight-table"><thead><tr>
          <th>${esc(keyLabel)}</th><th>${tr("calls", "调用次数")}</th><th>${tr("total", "总耗时")}</th>
          <th>p50</th><th>p95</th><th>${tr("tokens", "Token")}</th><th>${tr("cost", "费用")}</th>
        </tr></thead><tbody>${rows.map((r) => `<tr>
          <td class="mono truncate">${esc(group === "operation" ? operationLabel(r.key) : r.key)}</td>
          <td>${r.count}</td>
          <td>${fmtMs(r.total_ms)}</td>
          <td>${fmtMs(r.p50_ms)}</td>
          <td>${fmtMs(r.p95_ms)}</td>
          <td>${tokensFor(group, r.key).total}</td>
          <td>${esc(costFor(group, r.key, r.cost_usd))}</td>
        </tr>`).join("")}</tbody></table>` : `<div class="empty">${tr("No data for this run.", "本次运行暂无数据。")}</div>`}
    </div>`;
  const listCard = (title, rows, metricLabel, metricOf) => `
    <div class="insight-card">
      <div class="insight-card-head"><h4>${esc(title)}</h4><small>${esc(metricLabel)}</small></div>
      ${rows.length ? `<ol class="insight-list">${rows.map((r) => `
        <li><button type="button" data-span="${esc(r.span_id)}">
          <span class="list-dot" style="background:${OP_COLORS[r.operation] || OP_COLORS.unknown}"></span>
          <span class="list-name">${esc(r.name)}</span>
          <span class="list-metric">${esc(metricOf(r))}</span>
        </button></li>`).join("")}</ol>` : `<div class="empty">${tr("Nothing to show.", "暂无数据。")}</div>`}
    </div>`;
  const chain = s.critical_path || [];
  main.innerHTML = `
    <section class="view-head">
      <div><span class="eyebrow">${tr("Run summary", "运行概览")}</span><h2>${tr("Insights", "分析")}</h2>
        <p>${tr("Compare recent runs and inspect the selected run below.", "对比近期运行趋势，查看下方所选记录的详细指标。")}</p>
      </div>
      <div class="view-summary"><strong>${esc(t.max_depth)}</strong><span>${tr("max nesting depth", "最大嵌套深度")}</span></div>
    </section>
    <section class="insight-card run-trends" id="runTrends" aria-labelledby="trendHeading"></section>
    <div class="insight-tiles">
      ${statTile(tr("Spans", "步骤"), t.spans,
        tr(`${t.roots} root${t.roots === 1 ? "" : "s"} · depth ${t.max_depth}`, `${t.roots} 个根节点 · 深度 ${t.max_depth}`))}
      ${statTile(tr("Latency", "耗时"), fmtMs(t.duration_ms), tr("end to end", "从开始到结束"))}
      ${statTile(tr("LLM calls", "模型调用"), t.llm_calls,
        tr(`${t.tool_calls} tool call${t.tool_calls === 1 ? "" : "s"}`, `工具调用 ${t.tool_calls} 次`))}
      ${statTile(tr("Tokens", "Token"), usage.total, tokenHint(usage))}
      ${statTile(tr("Est. cost", "预估费用"), formatCost(t.cost_usd, state.trace),
        unavailable ? tr(`${unavailable} unpriced`, `${unavailable} 个步骤未计价`) : tr("full pricing coverage", "已全部计价"))}
      ${statTile(tr("Errors", "错误"), t.errors,
        tr(`${(t.error_rate * 100).toFixed(1)}% of spans`, `占全部步骤的 ${(t.error_rate * 100).toFixed(1)}%`),
        t.errors ? "attention" : "healthy")}
    </div>
    ${chain.length ? `<div class="insight-card">
      <div class="insight-card-head"><h4>${tr("Critical path", "关键路径")}</h4>
        <small>${tr(`${chain.length} step${chain.length === 1 ? "" : "s"} · ${fmtMs(chain[0].duration_ms)} total`,
          `${chain.length} 个步骤 · 总耗时 ${fmtMs(chain[0].duration_ms)}`)}</small>
      </div>
      <div class="path-chain">${chain.map((step, i) => `
        <button type="button" class="path-step" data-span="${esc(step.span_id)}">
          <span class="path-index">${i + 1}</span>
          <span class="path-body"><strong>${esc(step.name)}</strong><small>${fmtMs(step.duration_ms)} · ${tr("self", "自身耗时")} ${fmtMs(step.self_ms)}</small></span>
          <span class="path-dot" style="background:${OP_COLORS[step.operation] || OP_COLORS.unknown}"></span>
        </button>${i < chain.length - 1 ? '<span class="path-arrow">→</span>' : ""}`).join("")}
      </div>
    </div>` : ""}
    ${timeline.length ? `<div class="insight-card">
      <div class="insight-card-head"><h4>${usage.coverage === "complete" ? tr("Token usage over time", "Token 用量趋势") : tr("Reported tokens only", "仅展示已记录的 Token 用量")}</h4><small>${tr(`peak ${fmtTokens(peak)} tokens per interval`, `单个时段峰值 ${fmtTokens(peak)} Token`)}</small></div>
      <div class="tok-chart">${bars}</div>
      <div class="tok-legend"><span><i class="tok-in"></i>${tr("input", "输入")}</span><span><i class="tok-out"></i>${tr("output", "输出")}</span><span>${tr(`${timeline.length} intervals`, `${timeline.length} 个时段`)}</span></div>
    </div>` : ""}
    <div class="insight-grid">
      ${listCard(tr("Bottlenecks (self time)", "自身耗时最长的步骤"), s.bottlenecks || [], tr("exclusive duration", "自身耗时"), (r) => fmtMs(r.self_ms))}
      ${listCard(tr("Slowest spans", "耗时最长的步骤"), s.slowest || [], tr("total duration", "总耗时"), (r) => fmtMs(r.duration_ms))}
      ${listCard(tr("Most expensive", "费用最高的步骤"), s.expensive || [], tr("estimated cost", "预估费用"), (r) => fmtUsd(r.cost_usd))}
      ${listCard(tr("Heaviest token use", "Token 用量最高的步骤"), s.token_heavy || [], tr("input + output", "输入 + 输出"), (r) => tokenUsage([r]).total)}
    </div>
    <div class="insight-grid">
      ${groupTable("operation", tr("Operations", "操作类型"), s.operations || [], tr("operation", "操作类型"))}
      ${groupTable("model", tr("Models", "模型"), s.models || [], tr("model", "模型"))}
      ${groupTable("tool", tr("Tools", "工具"), s.tools || [], tr("tool", "工具"))}
    </div>
    ${(s.errors_list || []).length ? `<div class="insight-card">
      <div class="insight-card-head"><h4>${tr("Failures", "失败步骤")}</h4><small>${s.errors_list.length}</small></div>
      <ol class="insight-list errors">${s.errors_list.map((e) => `
        <li><button type="button" data-span="${esc(e.span_id)}">
          <span class="list-dot" style="background:${OP_COLORS[e.operation] || OP_COLORS.unknown}"></span>
          <span class="list-name">${esc(e.name)}<small>${esc(e.error_type)}: ${esc(e.message)}</small></span>
          <span class="list-metric">${fmtMs(e.duration_ms)}</span>
        </button></li>`).join("")}</ol>
    </div>` : ""}`;
  renderRunTrends(main.querySelector("#runTrends"));
  main.querySelectorAll("[data-span]").forEach((el) => {
    el.addEventListener("click", () => {
      state.selected = el.dataset.span;
      state.selectedRun = "a";
      renderDetail();
    });
  });
}

/* ----------------------------------------------------------------- search */
function runFind() {
  const f = state.find;
  if (!state.runId) return Promise.resolve();
  const params = new URLSearchParams({ limit: "100" });
  if (f.text.trim()) params.set("q", f.text.trim());
  if (f.operation) params.set("operation", f.operation);
  if (f.status) params.set("status", f.status);
  if (f.errorsOnly) params.set("errors_only", "true");
  const requestId = ++f.requestId;
  const runSeq = state.requestSeq;
  f.loading = true;
  renderFindResults();
  return api(`/api/runs/${encodeURIComponent(state.runId)}/search?${params.toString()}`)
    .then((data) => {
      if (runSeq !== state.requestSeq || requestId !== f.requestId) return;
      f.result = data;
      f.loading = false;
      if (state.tab === "find") renderFindResults();
    })
    .catch((error) => {
      if (runSeq !== state.requestSeq || requestId !== f.requestId) return;
      f.loading = false;
      const box = document.getElementById("findResults");
      if (box) box.innerHTML = `<div class="empty">${tr("Search failed", "搜索失败")} · ${esc(error.message)}</div>`;
    });
}

function renderFindResults() {
  const box = document.getElementById("findResults");
  if (!box) return;
  const f = state.find;
  if (f.loading) {
    box.innerHTML = renderLoading(tr("Searching spans", "正在搜索步骤"));
    return;
  }
  if (!f.result) {
    box.innerHTML = `<div class="empty">${tr("Search across prompts, tool calls, attributes, errors and notes.", "可搜索提示词、工具调用、属性、错误和备注。")}</div>`;
    return;
  }
  const hits = f.result.hits || [];
  if (!hits.length) {
    box.innerHTML = `<div class="empty"><strong>${tr("No matches", "没有匹配结果")}</strong><span>${tr(`${f.result.scanned} spans scanned.`, `已搜索 ${f.result.scanned} 个步骤。`)}</span></div>`;
    return;
  }
  const fields = {
    name: tr("name", "名称"), operation: tr("operation", "操作"), tool: tr("tool", "工具"),
    model: tr("model", "模型"), attribute: tr("attribute", "属性"), event: tr("event", "事件"),
    error: tr("error", "错误"), note: tr("note", "备注"),
  };
  const total = `<strong>${esc(f.result.total)}</strong>`;
  const scanned = esc(f.result.scanned);
  box.innerHTML = `<div class="find-summary">${tr(`${total} match(es) in ${scanned} spans`, `共搜索 ${scanned} 个步骤，匹配 ${total} 个`)}</div>` +
    hits.map((hit) => `
      <button type="button" class="find-hit" data-span="${esc(hit.span_id)}">
        <span class="find-hit-head">
          <span class="op-mark" style="background:${OP_COLORS[hit.operation] || OP_COLORS.unknown}"></span>
          <strong>${esc(hit.name)}</strong>
          ${opBadge(hit.operation)}
          <span class="badge ${esc(hit.status)}">${esc(statusLabel(hit.status))}</span>
          <span class="find-score">${tr("score", "相关度")} ${esc(hit.score)}</span>
        </span>
        <span class="find-meta">${fmtMs(hit.duration_ms)} · ${tokenUsage([hit]).total} ${tr("tok", "Token")} · ${formatCost(hit.cost_usd, spanByName(hit.span_id, "a") || hit)}</span>
        ${hit.matches.map((m) => `<span class="find-snippet"><em>${esc(fields[m.field] || m.field)}</em>${highlight(m.snippet, f.text.trim())}</span>`).join("")}
      </button>`).join("");
  box.querySelectorAll(".find-hit[data-span]").forEach((el) => {
    el.addEventListener("click", () => {
      state.selected = el.dataset.span;
      state.selectedRun = "a";
      renderDetail();
    });
  });
}

function renderFind(main) {
  const f = state.find;
  const facets = (f.result && f.result.facets) || {};
  const options = (values, current, allLabel, label) =>
    `<option value="">${esc(allLabel)}</option>` +
    Object.entries(values || {}).map(([value, count]) =>
      `<option value="${esc(value)}" ${value === current ? "selected" : ""}>${esc(label(value))} · ${esc(count)}</option>`).join("");
  main.innerHTML = `
    <section class="view-head">
      <h2>${tr("Search", "搜索")}</h2>
    </section>
    <form class="find-bar" id="findForm">
      <label class="span-search grow">${icon("find")}<input aria-label="${tr("Search trace contents", "搜索运行记录内容")}" id="findText" type="search" placeholder="${tr("Search prompts, tool calls, errors, attributes, notes…", "搜索提示词、工具调用、错误、属性、备注…")}" value="${esc(f.text)}" autocomplete="off"></label>
      <select id="findOperation" aria-label="${tr("Filter by operation", "按操作筛选")}">${options(facets.operations, f.operation, tr("All operations", "全部操作"), operationLabel)}</select>
      <select id="findStatus" aria-label="${tr("Filter by status", "按状态筛选")}">${options(facets.statuses, f.status, tr("Any status", "全部状态"), statusLabel)}</select>
      <label class="check"><input type="checkbox" id="findErrors" ${f.errorsOnly ? "checked" : ""}> ${tr("errors only", "只看错误")}</label>
      <button type="submit" class="mini-btn primary">${tr("Search", "搜索")}</button>
    </form>
    <div id="findResults"></div>`;
  const textInput = document.getElementById("findText");
  const findChanged = (event) => {
    if (event.isComposing) return;
    f.text = textInput.value;
    clearTimeout(renderFind.timer);
    renderFind.timer = setTimeout(() => { runFind(); }, 250);
  };
  textInput.addEventListener("input", findChanged);
  textInput.addEventListener("compositionend", findChanged);
  document.getElementById("findOperation").addEventListener("change", (e) => {
    f.operation = e.target.value;
    runFind();
  });
  document.getElementById("findStatus").addEventListener("change", (e) => {
    f.status = e.target.value;
    runFind();
  });
  document.getElementById("findErrors").addEventListener("change", (e) => {
    f.errorsOnly = e.target.checked;
    runFind();
  });
  document.getElementById("findForm").addEventListener("submit", (event) => {
    event.preventDefault();
    runFind();
  });
  renderFindResults();
  if (!f.result && !f.loading) runFind();
}

/* ------------------------------------------------------------------- live */
function renderLiveFeed() {
  const feed = document.getElementById("liveFeed");
  if (!feed) return;
  const live = state.live;
  if (!live.spans.length) {
    const title = live.connected ? tr("Waiting for spans", "等待新步骤") : tr("Not connected", "尚未连接");
    const hint = live.connected
      ? tr("Run your agent with a collector writing to this file.", "运行智能体，让采集器将新步骤写入此文件。")
      : tr("Pick a file and press Connect.", "选择文件后点击“连接”。");
    feed.innerHTML = `<div class="empty"><strong>${title}</strong><span>${hint}</span></div>`;
    return;
  }
  feed.innerHTML = live.spans.slice(0, 200).map((span) => {
    const model = span.attributes?.["gen_ai.response.model"] || span.attributes?.["gen_ai.request.model"] || "";
    const tool = span.attributes?.["gen_ai.tool.name"] || "";
    return `<div class="live-row ${span.status === "error" ? "error" : ""}">
      <span class="op-mark" style="background:${OP_COLORS[span.operation] || OP_COLORS.unknown}"></span>
      <span class="live-name">${esc(span.name)}</span>
      ${opBadge(span.operation)}
      <span class="live-model">${esc(model || tool)}</span>
      <span class="live-dur">${fmtMs(span.duration_ms)}</span>
      <code>${esc(span.span_id)}</code>
    </div>`;
  }).join("");
}

function disconnectLive() {
  if (state.live.source) {
    state.live.source.close();
    state.live.source = null;
  }
  state.live.connected = false;
  state.live.status = "idle";
}

function liveCountLabel(count) {
  return tr(`${count} span(s) received`, `已收到 ${count} 个步骤`);
}

function connectLive() {
  const live = state.live;
  if (!live.file) return;
  disconnectLive();
  live.status = "connecting";
  live.spans = [];
  const url = `/api/live/stream?file=${encodeURIComponent(live.file)}&tail=true`;
  const source = new EventSource(url);
  live.source = source;
  source.addEventListener("open", () => {
    live.connected = true;
    live.status = "open";
    const badge = document.getElementById("liveStatus");
    if (badge) { badge.textContent = tr("connected", "已连接"); badge.className = "live-status ok"; }
    renderLiveFeed();
  });
  source.addEventListener("spans", (event) => {
    let payload = {};
    try { payload = JSON.parse(event.data); } catch (_) { return; }
    const incoming = payload.spans || [];
    live.spans = [...incoming, ...live.spans].slice(0, 500);
    live.count += incoming.length;
    const counter = document.getElementById("liveCount");
    if (counter) counter.textContent = liveCountLabel(live.count);
    renderLiveFeed();
  });
  source.addEventListener("reset", () => {
    live.spans = [];
    renderLiveFeed();
  });
  source.addEventListener("end", () => {
    disconnectLive();
    const badge = document.getElementById("liveStatus");
    if (badge) { badge.textContent = tr("stream ended", "实时流已结束"); badge.className = "live-status warn"; }
  });
  source.onerror = () => {
    disconnectLive();
    const badge = document.getElementById("liveStatus");
    if (badge) { badge.textContent = tr("disconnected", "连接已断开"); badge.className = "live-status error"; }
  };
}

function renderLive(main) {
  const live = state.live;
  const liveLabel = {
    idle: tr("idle", "未连接"), connecting: tr("connecting…", "连接中…"), open: tr("connected", "已连接"),
  }[live.status] || live.status;
  main.innerHTML = `
    <section class="view-head">
      <div><span class="eyebrow">${tr("Live tail", "实时")}</span><h2>${tr("Follow a running agent", "跟踪智能体运行过程")}</h2><p>${tr("Stream spans while the collector is still writing the trace file.", "采集器写入新步骤时，页面会实时显示。")}</p></div>
      <div class="view-actions">
        <button type="button" class="mini-btn" id="liveRefresh">${tr("Refresh files", "刷新文件列表")}</button>
        <button type="button" class="mini-btn" id="liveClear">${tr("Clear", "清空列表")}</button>
        <button type="button" class="mini-btn primary" id="liveToggle" ${live.file ? "" : "disabled"}>${live.source ? tr("Disconnect", "断开连接") : tr("Connect", "连接")}</button>
      </div>
    </section>
    <div class="live-controls">
      <select id="liveFile" aria-label="${tr("Trace file to tail", "要实时跟踪的文件")}">${live.files?.length
        ? live.files.map((f) => `<option value="${esc(f.file)}" ${f.file === live.file ? "selected" : ""}>${esc(f.file)} · ${esc(tr(`${f.records} records`, `${f.records} 条记录`))}</option>`).join("")
        : `<option value="">${tr("No .jsonl files found", "未找到 .jsonl 文件")}</option>`}</select>
      <span id="liveStatus" class="live-status ${live.status === "open" ? "ok" : "idle"}">${esc(liveLabel)}</span>
      <span id="liveCount" class="live-count">${esc(liveCountLabel(live.count))}</span>
    </div>
    <div id="liveFeed" class="live-feed"></div>`;
  const select = document.getElementById("liveFile");
  select.addEventListener("change", () => {
    live.file = select.value;
    if (live.connected) connectLive();
  });
  document.getElementById("liveToggle").addEventListener("click", () => {
    if (live.source) {
      disconnectLive();
      render();
    } else {
      connectLive();
      document.getElementById("liveToggle").textContent = tr("Disconnect", "断开连接");
    }
  });
  document.getElementById("liveClear").addEventListener("click", () => {
    live.spans = [];
    live.count = 0;
    render();
  });
  document.getElementById("liveRefresh").addEventListener("click", () => {
    api("/api/live/files")
      .then((data) => {
        live.files = data.files || [];
        if (!live.files.some((f) => f.file === live.file)) live.file = live.files[0]?.file || null;
        render();
      })
      .catch((error) => showToast(`${tr("Could not list files", "无法获取文件列表")} · ${error.message}`, "error"));
  });
  renderLiveFeed();
  if (!live.files) {
    api("/api/live/files")
      .then((data) => {
        live.files = data.files || [];
        if (!live.files.some((f) => f.file === live.file)) live.file = live.files[0]?.file || null;
        if (state.tab === "live") render();
      })
      .catch(() => { /* the empty state already explains it */ });
  }
}

/* ------------------------------------------------------------ replay */
function canReplay(span) {
  return ["chat", "text_completion", "generate_content"].includes(span.operation);
}

function replayLabel(provider) {
  if (provider === "demo") return tr("Local demo", "本地演示");
  if (provider === "deepseek") return tr("DeepSeek · live", "DeepSeek · 在线");
  return tr("Replay", "重放");
}

function replayReason(reason) {
  const messages = {
    content_disabled: tr("Message capture was disabled for this step.", "采集此步骤时没有记录消息内容。"),
    missing_prompt: tr("No input prompt was recorded.", "此步骤未记录输入提示词。"),
    unsupported_messages: tr("This conversation contains unsupported message types.", "此对话含有暂不支持重放的消息格式。"),
    multiple_prompts: tr("Replay requires a single prompt and a single generation.", "暂不支持一次包含多个提示词或多条生成结果的步骤。"),
    too_large: tr("These messages exceed the replay size limit.", "消息内容超出重放大小限制。"),
    invalid_edit: tr("System and user messages cannot be blank.", "系统和用户消息不能为空。"),
    sensitive_content: tr("Possible credentials detected. Remove sensitive text before sending.", "检测到疑似凭据。请先移除敏感信息再发送。"),
    invalid_response: tr("The provider returned an unusable reply.", "服务商返回的回复无法解析。"),
    provider_unavailable: tr("Could not reach DeepSeek. Check the server connection before retrying.", "无法连接 DeepSeek，请检查服务端网络。"),
    provider_http_401: tr("DeepSeek rejected the server credentials.", "DeepSeek 未接受服务端凭据。"),
    provider_http_402: tr("Check your DeepSeek balance before retrying.", "请检查 DeepSeek 账户余额。"),
    provider_http_429: tr("DeepSeek is rate limiting requests. Try again later.", "DeepSeek 请求过于频繁，请稍后重试。"),
  };
  if (Object.hasOwn(messages, reason)) return messages[reason];
  return tr("This request is not supported. Check the selected step and provider.", "暂不支持此请求，请检查步骤和重放方式。");
}

function replayFailure(error) {
  const [status, code] = error.message.split(" · ");
  if (code === "live_disabled" || code === "DeepSeek replay disabled") {
    return tr("DeepSeek is disabled. Restart with --allow-deepseek and a server-side DEEPSEEK_API_KEY.",
      "未启用 DeepSeek，请在服务端设置 DEEPSEEK_API_KEY 并使用 --allow-deepseek 重新启动。");
  }
  if (status === "429") return tr("A replay is already running. Wait for it to finish.", "已有重放正在进行，请等待完成。");
  if (status === "403" || status === "500") return tr("Could not save the replay. Check the trace directory permissions.",
    "无法保存重放记录，请检查记录目录的写入权限。");
  if (status === "422") return replayReason(code);
  if (status === "502") {
    if (/^provider_http_\d+$/.test(code) && !["provider_http_401", "provider_http_402", "provider_http_429"].includes(code)) {
      return tr(`DeepSeek returned HTTP ${code.slice(-3)}.`, `DeepSeek 返回 HTTP ${code.slice(-3)}。`);
    }
    return replayReason(code);
  }
  return tr("Check the server and run list before retrying.", "请先检查服务状态和运行记录列表，避免重复发送。");
}

async function renderReplay(panel, span) {
  const source = { run_id: span.run_id, span_id: span.span_id };
  const retry = (message) => {
    panel.innerHTML = `<p class="error-text" role="alert">${esc(message)}</p>
      <button type="button" class="mini-btn">${tr("Reload messages", "重新加载消息")}</button>`;
    panel.querySelector("button").onclick = () => renderReplay(panel, span);
  };
  if (state.replaying) return retry(tr("A replay is in progress.", "已有重放正在进行。"));
  panel.innerHTML = `<p role="status">${tr("Loading captured messages…", "正在加载已记录的消息…")}</p>`;
  let data;
  try {
    data = await api(`/api/replay?${new URLSearchParams(source)}`);
    if (!panel.isConnected) return;
  } catch (e) {
    return retry(e.message.startsWith("404") ? tr("Replay is unavailable for this step or server.", "此步骤或当前服务暂不支持重放。")
      : tr("Could not load messages. Check the local server.", "无法加载消息，请检查本地服务。"));
  }
  const providers = (data.providers || []).filter((p) => ["demo", "deepseek"].includes(p.id));
  const demo = providers.some((p) => p.id === "demo");
  const disabled = data.disabled_reason ? replayReason(data.disabled_reason) : !providers.length
    ? tr("No replay provider is enabled.", "当前未启用重放服务。") : "";
  const roles = {
    system: tr("System", "系统"), user: tr("User", "用户"),
    assistant: tr("Assistant", "助手"), tool: tr("Tool", "工具"),
  };
  const messages = data.messages || [];
  const history = (span.events || []).filter((e) => /^gen_ai\.(system|user|assistant|tool)\.message$/.test(e.name));
  const last = history[messages.length];
  const prior = !disabled && last?.name === "gen_ai.assistant.message" && last.body?.content;
  panel.innerHTML = `
    <section class="replay-intro">
      <h4>${tr("Replay this step", "重放当前步骤")}</h4>
      <p>${tr("A new run will contain this model call and copies of all other steps. No tools will run.",
        "新记录只重放这一次模型调用，其余步骤沿用原记录，不会执行工具。")}</p>
      ${data.original_model ? `<p>${tr("Original model", "原模型")} · <strong>${esc(data.original_model)}</strong></p>` : ""}
      ${typeof prior === "string" && prior ? `<p class="prior-reply">${tr("Previous reply · excluded from request", "上次回复 · 不会发送")}<br>
        <strong>${esc(prior.length > 160 ? prior.slice(0, 159) + "…" : prior)}</strong></p>` : ""}
      ${data.tool_names?.length ? `<p>${tr("Recorded tools", "已记录工具")} · ${esc(data.tool_names.join(", "))}</p>` : ""}
    </section>
    ${disabled ? `<p class="replay-warning" role="status">${esc(disabled)}</p>` : `
      <label class="replay-provider">${tr("Replay with", "重放方式")}
        <select id="replayProvider" aria-describedby="replayWarning">
          ${demo ? "" : `<option value="">${tr("Choose a provider", "请选择重放方式")}</option>`}
          ${providers.map((p) => `<option value="${p.id}" ${p.id === "demo" ? "selected" : ""}>${replayLabel(p.id)} · ${esc(p.model)}</option>`).join("")}
        </select>
      </label>`}
    ${!disabled && !data.example_prompt && !providers.some((p) => p.id === "deepseek") ? `<details class="replay-setup">
      <summary>${tr("How to enable DeepSeek", "如何启用 DeepSeek")}</summary>
      <p>${tr("Set DEEPSEEK_API_KEY in the server environment only. Restart the viewer with the trace directory and this option.",
        "仅在服务端环境中设置 DEEPSEEK_API_KEY，勿将密钥粘贴到网页。指定记录目录并使用以下命令重启查看器。")}</p>
      <code>agent-trace-viz open traces/ --allow-deepseek</code>
    </details>` : ""}
    <div class="replay-messages"></div>
    ${disabled ? "" : `<div class="replay-footer">
      <p id="replayWarning" class="replay-warning" role="status"></p>
      <p id="replayError" class="error-text" role="alert"></p>
      <div class="replay-actions"><button type="button" id="resetEdits" class="mini-btn">${tr("Reset edits", "还原修改")}</button>
      ${data.example_prompt ? `<button type="button" id="tryPrompt" class="mini-btn primary">${tr("Try another question", "换个示例问题")}</button>` : ""}
      <button type="button" id="submitReplay" class="top-btn" aria-describedby="replayWarning"></button></div>
    </div>`}`;
  const inputs = [];
  const fields = panel.querySelector(".replay-messages");
  messages.forEach((m, index) => {
    const editable = !disabled && m.editable === true && ["system", "user"].includes(m.role);
    const role = Object.hasOwn(roles, m.role) ? roles[m.role] : m.role;
    const label = document.createElement("label");
    label.innerHTML = `<span>${index + 1} · ${esc(role)} <small>${editable ? tr("Editable", "可编辑") : tr("Read only", "只读")}</small></span>`;
    const input = document.createElement("textarea");
    input.rows = Math.max(2, Math.min(8, Math.ceil(m.content.length / 50) + m.content.split("\n").length));
    input.spellcheck = false;
    input.autocomplete = "off";
    input.readOnly = !editable;
    input.value = m.content;
    label.append(input);
    fields.append(label);
    if (editable) inputs.push({ input, index, original: input.value });
  });
  if (disabled) return;
  const provider = panel.querySelector("#replayProvider");
  const submit = panel.querySelector("#submitReplay");
  const reset = panel.querySelector("#resetEdits");
  const example = panel.querySelector("#tryPrompt");
  const warning = panel.querySelector("#replayWarning");
  const error = panel.querySelector("#replayError");
  const update = () => {
    const live = provider.value === "deepseek";
    const scripted = example && inputs.every(({ input, index, original }) =>
      input.value === original || (index === 1 && input.value === data.example_prompt));
    if (example) {
      example.hidden = provider.value !== "demo";
      example.disabled = inputs[1]?.input.value === data.example_prompt;
    }
    warning.classList.toggle("live", live);
    warning.textContent = live ? tr(
      "DeepSeek will receive all input messages, including recorded tool context. Check for private data. Charges may apply.",
      "将向 DeepSeek 发送全部输入消息，包括记录的工具上下文。请检查敏感信息，在线调用可能产生费用。"
    ) : scripted && provider.value === "demo" ? tr("Scripted answers and sample metrics. Custom edits echo locally. No model calls.",
      "两组示例问答和指标均为虚构。自行编辑会在本地回显，不调用模型。")
    : provider.value ? tr("The local demo echoes the prompt without calling a model or incurring charges.",
      "本地演示会回显提示词，不调用模型，不产生费用。") : tr("Select a provider before replaying.", "请先选择重放方式。");
    submit.disabled = !provider.value;
    submit.textContent = live ? tr("Send to DeepSeek", "发送至 DeepSeek") :
      provider.value ? tr("Run local demo", "开始本地演示") : tr("Replay", "重放");
  };
  provider.onchange = update;
  if (example) {
    fields.addEventListener("input", update);
    example.onclick = () => {
      const question = inputs.find(({ index }) => index === 1)?.input;
      if (!question || question.readOnly) return;
      question.value = data.example_prompt;
      question.focus();
      update();
    };
  }
  reset.onclick = () => {
    for (const { input, original } of inputs) input.value = original;
    update();
    inputs[0]?.input.focus();
  };
  update();
  submit.onclick = async () => {
    if (state.replaying || !provider.value) return;
    const blank = inputs.find(({ input }) => !input.value.trim());
    if (blank) {
      error.textContent = replayReason("invalid_edit");
      blank.input.focus();
      return;
    }
    const edits = inputs.filter(({ input, original }) => input.value !== original)
      .map(({ input, index }) => ({ index, content: input.value }));
    const payload = { ...source, revision: data.revision, provider: provider.value, edits };
    state.replaying = true;
    submit.disabled = reset.disabled = provider.disabled = true;
    if (example) example.disabled = true;
    for (const { input } of inputs) input.readOnly = true;
    submit.textContent = tr("Replaying…", "正在重放…");
    error.textContent = "";
    let result;
    try {
      result = await api("/api/replay", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      });
    } catch (e) {
      const message = `${tr("Replay failed", "重放失败")} · ${replayFailure(e)}`;
      if (!panel.isConnected) return showToast(message, "error");
      if (e.message.startsWith("409")) return retry(tr("The trace changed. Review the latest messages before retrying.",
        "原记录已更新，请重新加载并核对消息后再重放。"));
      error.textContent = message;
      reset.disabled = provider.disabled = false;
      for (const { input } of inputs) input.readOnly = false;
      update();
      return;
    } finally {
      state.replaying = false;
    }
    // A successful POST must never be retried just because refreshing the list failed.
    const compare = async () => {
      submit.disabled = true;
      submit.textContent = tr("Opening comparison…", "正在打开对比…");
      try {
        const { runs } = await api("/api/runs");
        for (const id of new Set([result.run_id, result.source_run_id, state.runId])) {
          if (!id || runs.some((r) => r.run_id === id)) continue;
          const row = await findRunRow(id);
          if (!row) throw new Error("Run unavailable");
          runs.push(row);
        }
        state.runs = runs;
        renderRunList();
      } catch (e) {
        const message = `${tr("Run saved. Could not refresh the list", "已保存重放结果，刷新列表失败")} · ${result.run_id}`;
        if (!panel.isConnected) return showToast(message, "error");
        error.textContent = message;
        submit.textContent = tr("Retry comparison", "重新打开对比");
        submit.onclick = compare;
        submit.disabled = false;
        return;
      }
      if (!panel.isConnected) return showToast(`${tr("Replay saved", "重放记录已保存")} · ${result.run_id}`);
      closeDetail();
      state.replayResult = result;
      state.diffA = result.source_run_id;
      state.diffB = result.run_id;
      state.diff = null;
      state.diffChangedOnly = false;
      switchTab("diff");
    };
    await compare();
  };
}

/* ------------------------------------------------------------------ diff */
const DIFF_PAGE_SIZE = 50;
let diffRequest = null;

function releaseDiff() {
  diffRequest?.abort();
  diffRequest = null;
  if (state.tab === "diff" && state.selected) closeDetail();
  if (state.diff?.counts) state.diff = null;
}

// Preserve exact message text. Bound the LCS table for long prompts, where a
// common prefix and suffix still isolate the surrounding unchanged text.
function inlineDiff(before, after) {
  const byLine = before.length + after.length > 160000;
  const split = (text) => text.match(byLine ? /[^\n]*\n|[^\n]+$/g : /[\p{Script=Han}]|[a-zA-Z0-9_]+|\s+|./gu) || [];
  const a = split(before), b = split(after);
  let start = 0, endA = a.length, endB = b.length;
  while (start < endA && start < endB && a[start] === b[start]) start++;
  while (start < endA && start < endB && a[endA - 1] === b[endB - 1]) { endA--; endB--; }
  const left = [], right = [];
  const emit = (i, j, nextI, nextJ) => {
    if (i < nextI) left.push(`<del>${esc(a.slice(i, nextI).join(""))}</del>`);
    if (j < nextJ) right.push(`<ins>${esc(b.slice(j, nextJ).join(""))}</ins>`);
  };
  const n = endA - start, m = endB - start;
  if (n && m && (n + 1) * (m + 1) <= 500000) {
    const table = new Uint32Array((n + 1) * (m + 1));
    const pos = (i, j) => (i - start) * (m + 1) + j - start;
    for (let i = endA - 1; i >= start; i--) {
      for (let j = endB - 1; j >= start; j--) {
        table[pos(i, j)] = a[i] === b[j] ? table[pos(i + 1, j + 1)] + 1
          : Math.max(table[pos(i + 1, j)], table[pos(i, j + 1)]);
      }
    }
    let i = start, j = start, x = start, y = start;
    while (i < endA && j < endB) {
      if (a[i] === b[j]) {
        emit(x, y, i, j);
        left.push(esc(a[i]));
        right.push(esc(b[j]));
        x = ++i;
        y = ++j;
      } else if (table[pos(i + 1, j)] >= table[pos(i, j + 1)]) i++;
      else j++;
    }
    emit(x, y, endA, endB);
  } else emit(start, start, endA, endB);
  const prefix = esc(a.slice(0, start).join(""));
  const suffix = esc(a.slice(endA).join(""));
  return [prefix + left.join("") + suffix, prefix + right.join("") + suffix];
}

function comparisonText(span) {
  const events = span.events || [];
  const messages = events.filter((e) => /^gen_ai\.(system|user|assistant|tool)\.message$/.test(e.name));
  const count = span.atv?.input_message_count;
  const boundary = Number.isInteger(count) && count >= 0 && count <= messages.length ? count :
    messages.length - Number(span.status !== "error" && messages.at(-1)?.name === "gen_ai.assistant.message");
  const serialize = (v) => typeof v === "string" ? v : JSON.stringify(v, null, 2);
  const message = (e) => {
    const body = e.body || {};
    const role = e.name.split(".")[1];
    const text = serialize(body.content ?? "");
    const calls = Array.isArray(body.tool_calls) ? body.tool_calls.map((call) => {
      if (!call || typeof call !== "object") return call;
      const { id, tool_call_id, ...rest } = call;
      return rest;
    }) : body.tool_calls;
    return `[${role}] ${text}${calls && calls.length !== 0 ? "\n" + serialize(calls) : ""}`;
  };
  const render = (items) => items.map(message).join("\n\n");
  const bodies = (name) => events.filter((e) => e.name === name).map((e) => serialize(e.body)).join("\n\n");
  return {
    prompt: span.operation === "execute_tool" ? bodies("gen_ai.tool.input")
      : render(messages.slice(0, boundary)) || bodies("gen_ai.agent.input"),
    response: span.operation === "execute_tool" ? render(messages)
      : render(messages.slice(boundary)) || bodies("gen_ai.agent.output"),
    error: span.error ? serialize(span.error) : "",
  };
}

function replayInfo(diff, pair) {
  const a = diff.spans_a[pair.a_span_id], b = diff.spans_b[pair.b_span_id];
  if (!a || !b) return null;
  const result = state.replayResult;
  for (const [source, target, side] of [[a, b, "B"], [b, a, "A"]]) {
    const origin = target.atv?.replay_of;
    if (target.atv?.replay_mode === "executed" && origin?.run_id === source.run_id && origin.span_id === source.span_id) {
      return { provider: target.atv.replay_provider, side };
    }
    if (result && result.run_id === target.run_id && result.span_id === target.span_id &&
        result.source_run_id === source.run_id && result.source_span_id === source.span_id) {
      return { provider: result.provider, side };
    }
  }
  return null;
}

function compareStep(diff, pair, replay) {
  const a = diff.spans_a[pair.a_span_id], b = diff.spans_b[pair.b_span_id];
  const left = comparisonText(a), right = comparisonText(b);
  const tool = a.operation === "execute_tool";
  const sections = [
    ["prompt", tool ? tr("Tool input", "工具输入") : tr("Prompt", "提示词")],
    ["response", tool ? tr("Tool result", "工具结果") : tr("Response", "回复")],
    ["error", tr("Error", "错误")],
  ].map(([key, label]) => {
    if (!left[key] && !right[key]) return "";
    const changed = left[key] !== right[key];
    const text = changed ? inlineDiff(left[key], right[key]) : [esc(left[key])];
    return `<details class="text-change" ${changed ? "open" : ""}>
      <summary>${label} · ${changed ? tr("Changed", "有变化") : tr("Unchanged", "无变化")}</summary>
      <div class="text-columns">${text.map((value, i) => `<div>
        <strong>${!changed ? "A = B" : i ? "B" : "A"}</strong>
        <pre tabindex="0"><span>${value || tr("No message", "无消息")}</span></pre>
      </div>`).join("")}</div>
    </details>`;
  }).join("");
  const model = (span) => span.attributes?.["gen_ai.response.model"] || span.attributes?.["gen_ai.request.model"] || operationLabel(span.operation);
  return `<section class="step-compare" ${replay ? 'id="replayComparison" tabindex="-1"' : ""}>
    <div class="step-heading">
      <div><h3>${esc(a.name)}</h3><p>A · ${esc(model(a))} → B · ${esc(model(b))}</p></div>
      ${replay ? `<strong>${replay.side} · ${replayLabel(replay.provider)}</strong>` : ""}
    </div>
    ${replay && a.atv?.museum_demo && b.atv?.museum_demo ? `<p class="replay-scope">${tr("Museum demo · Fictional replies and metrics. Only the selected step changes. No tools ran.",
      "博物馆演示 · 示例回复和指标均为虚构。只重放选中步骤，未执行工具。")}</p>`
      : replay ? `<p class="replay-scope">${tr("Only this model step was replayed. All other steps are copies. No tools ran.",
      "只重放了这一次模型调用，其余步骤均复制自原记录，未执行工具。")}</p>` : ""}
    ${pair.ambiguous ? `<p class="match-warning">${tr("Multiple steps matched. Check this time-based pairing before drawing conclusions.",
      "有多个候选步骤，此处按时间顺序配对，请先核对。")}</p>` : ""}
    ${diffMetrics({ spans_a: [a], spans_b: [b], duration_ms_a: a.duration_ms, duration_ms_b: b.duration_ms }, true)}
    ${sections || `<p>${tr("No message text was recorded for this pair.", "这对步骤未记录消息文本。")}</p>`}
  </section>`;
}

function diffMetrics(diff, step = false) {
  const totals = (index, serverElapsed) => {
    let start = Infinity, end = -Infinity, errors = 0, cost = 0;
    const spans = Object.values(index);
    for (const span of spans) {
      // A parent and its children share the same clock. Never sum their durations.
      start = Math.min(start, span.start_time_ns);
      end = Math.max(end, span.end_time_ns ?? span.start_time_ns + (span.duration_ms || 0) * 1e6);
      if (span.status === "error") errors++;
      cost += span.cost_usd;
    }
    return {
      elapsed: serverElapsed ?? (spans.length ? Math.round((end - start) / 1000) / 1000 : 0),
      ...tokenUsage(spans, false), errors, cost: Number(cost.toFixed(9)), spans,
      costText: formatCost(cost, spans), incompleteCost: spans.some(isUnpriced),
    };
  };
  // A page can contain only one side. Always compare whole-run metrics.
  const summary = (m) => {
    const tokens = (m.input_tokens ?? 0) + (m.output_tokens ?? 0);
    return {
      elapsed: m.duration_ms, errors: m.error_count, tokens, coverage: m.token_coverage,
      total: tokenLabel(tokens, m.token_coverage, false),
      cost: m.total_cost_usd, incompleteCost: m.cost_coverage !== "complete",
      costText: m.cost_coverage === "missing" ? "—" : fmtUsd(m.total_cost_usd) + (m.cost_coverage === "partial" ? "*" : ""),
    };
  };
  const a = diff.metrics_a ? summary(diff.metrics_a) : totals(diff.spans_a, diff.duration_ms_a);
  const b = diff.metrics_b ? summary(diff.metrics_b) : totals(diff.spans_b, diff.duration_ms_b);
  const incompleteCost = a.incompleteCost || b.incompleteCost;
  const incompleteTokens = a.coverage !== "complete" || b.coverage !== "complete";
  const count = (n) => n.toLocaleString(language);
  const metric = (label, key, format, before = format(a[key]), after = format(b[key]), incomplete = false) => {
    const delta = incomplete ? null : Number((b[key] - a[key]).toFixed(9));
    const change = delta == null ? tr("Unavailable", "无法比较") : delta === 0 ? tr("No change", "无变化") :
      (delta > 0 ? "+" : "−") + format(Math.abs(delta));
    return `<div class="diff-metric">
      <span>${label}</span>
      <strong class="${delta > 0 ? "increase" : delta < 0 ? "decrease" : ""}">${esc(change)}</strong>
      <small><span>${esc(before)}</span> → <span>${esc(after)}</span></small>
    </div>`;
  };
  const showSplit = step && (isModelSpan(a.spans[0]) || isModelSpan(b.spans[0]));
  return `<div class="diff-metrics ${showSplit ? "split" : ""}" role="group" aria-label="${step ? tr("Step changes", "步骤变化") : tr("Change from run A to B", "运行记录 A 到 B 的变化")}">
      ${metric(step ? tr("Step duration", "步骤耗时") : tr("Elapsed time", "总耗时"), "elapsed", fmtMs)}
      ${showSplit ? metric(tr("Input tokens", "输入 Token"), "inputCount", count, a.input, b.input, a.inputCount == null || b.inputCount == null)
        + metric(tr("Output tokens", "输出 Token"), "outputCount", count, a.output, b.output, a.outputCount == null || b.outputCount == null) : ""}
      ${metric(tr("Total tokens", "Token 总量"), "tokens", count, a.total, b.total, incompleteTokens)}
      ${metric(tr("Est. cost", "预估费用"), "cost", fmtUsd, a.costText, b.costText, incompleteCost)}
      ${showSplit ? "" : metric(tr("Errors", "错误数"), "errors", count)}
    </div>
    ${incompleteCost || incompleteTokens ? `<p class="diff-note">${tr(
      "— means unavailable. * marks a partial total. Changes are shown only for complete metrics.",
      "— 表示缺少数据，* 表示只计入已知数据。只有数据完整的指标才会计算差值。"
    )}</p>` : ""}`;
}

function renderDiff(main) {
  diffRequest?.abort();
  const sel = (key, label, value) => `
    <label class="diff-pick">${esc(label)}
      <select data-sel="${key}">${state.runs.map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === value ? "selected" : ""}>${esc(r.run_id)}</option>`).join("")}</select>
    </label>`;
  main.innerHTML = `
    <section class="view-head">
      <h2>${tr("Compare runs", "对比运行记录")}</h2>
      <span class="view-count">${tr("Changes from A to B", "从 A 到 B 的变化")}</span>
    </section>
    <div class="diff-controls">
      ${sel("Run A", tr("Run A", "运行记录 A"), state.diffA)}
      <button type="button" class="icon-btn" id="swapRuns" title="${tr("Swap runs", "交换运行记录")}" aria-label="${tr("Swap runs", "交换运行记录")}" ${state.diffA === state.diffB ? "disabled" : ""}>${icon("diff")}</button>
      ${sel("Run B", tr("Run B", "运行记录 B"), state.diffB)}
    </div>
    <div id="diffBody"></div>`;
  const aSel = main.querySelector('select[data-sel="Run A"]');
  const bSel = main.querySelector('select[data-sel="Run B"]');
  const choose = (a, b, focus) => {
    releaseDiff();
    state.diffA = a;
    state.diffB = b;
    state.diff = null;
    renderDiff(main);
    main.querySelector(focus).focus({ preventScroll: true });
  };
  aSel.addEventListener("change", () => choose(aSel.value, bSel.value, 'select[data-sel="Run A"]'));
  bSel.addEventListener("change", () => choose(aSel.value, bSel.value, 'select[data-sel="Run B"]'));
  main.querySelector("#swapRuns").addEventListener("click", () => choose(bSel.value, aSel.value, "#swapRuns"));
  const body = main.querySelector("#diffBody");
  if (state.runs.length < 2 || !state.diffA || !state.diffB) {
    body.innerHTML = `<div class="empty" role="status">${tr("Open a directory containing at least two runs to compare traces.", "请打开包含至少两条运行记录的目录进行对比。")}</div>`;
    return;
  }
  if (state.diffA === state.diffB) {
    body.innerHTML = `<div class="empty" role="status">${tr("Pick two different runs.", "请选择两条不同的运行记录。")}</div>`;
    return;
  }
  // Both picks can differ from the sidebar selection.
  const paged = state.runs.some((r) => r.compact && (r.run_id === state.diffA || r.run_id === state.diffB));
  let offset = state.diff?.offset || 0;
  const load = async (start) => {
    releaseDiff();
    const controller = diffRequest = new AbortController();
    const current = () => !controller.signal.aborted && body.isConnected && state.tab === "diff";
    offset = start;
    const params = new URLSearchParams({ a: state.diffA, b: state.diffB });
    if (paged) {
      params.set("offset", start);
      params.set("limit", DIFF_PAGE_SIZE);
      params.set("changed_only", state.diffChangedOnly);
    }
    const rows = body.querySelector("#diffRows");
    if (rows) {
      // Drop previous payloads and expanded text while leaving the controls usable.
      rows.replaceChildren();
      body.querySelector("#diffStatus").textContent = tr("Loading rows…", "正在加载对比行…");
      const page = body.querySelector("#diffPage");
      if (page) {
        page.value = start / DIFF_PAGE_SIZE + 1;
        body.querySelector("#diffPrev").disabled = !start;
        body.querySelector("#diffNext").disabled = page.value === page.max;
      }
    } else body.innerHTML = renderLoading(tr("Aligning runs", "正在对齐两次运行的步骤"));
    try {
      const result = await api(`/api/diff?${params}`, { signal: controller.signal });
      if (!current()) return;
      if (result.run_a !== state.diffA || result.run_b !== state.diffB ||
          (paged && (!result.counts || !result.metrics_a || !result.metrics_b ||
            result.offset !== start || result.limit !== DIFF_PAGE_SIZE || result.changed_only !== state.diffChangedOnly))) {
        throw new Error(tr("The comparison changed. Reload the runs.", "对比记录已变化，请重新加载。"));
      }
      if (paged && start && start >= result.total) return load(0);
      const focusId = body.contains(document.activeElement) ? document.activeElement.id : "";
      state.diff = result;
      drawDiff(body);
      if (focusId) {
        const target = document.getElementById(focusId);
        (target && !target.disabled ? target : body.querySelector("#diffPage"))?.focus({ preventScroll: true });
      }
    } catch (e) {
      if (!current()) return;
      state.diff = null;
      body.innerHTML = `<div class="empty" role="alert">${tr("Comparison failed", "对比失败")} · ${esc(e.message)}
        <button type="button" class="mini-btn">${tr("Retry comparison", "重新打开对比")}</button></div>`;
      body.querySelector("button").onclick = () => load(start);
    } finally {
      if (diffRequest === controller) diffRequest = null;
    }
  };
  if (paged) {
    body.onchange = (event) => {
      if (event.target.id !== "diffChangedOnly") return;
      state.diffChangedOnly = event.target.checked;
      body.querySelector(".diff-pager")?.remove();
      load(0);
    };
    body.onsubmit = (event) => {
      event.preventDefault();
      const page = body.querySelector("#diffPage");
      if (page.checkValidity()) load((page.valueAsNumber - 1) * DIFF_PAGE_SIZE);
    };
    body.onclick = (event) => {
      const button = event.target.closest("[data-diff-step]");
      if (!button) return;
      const step = Number(button.dataset.diffStep);
      const page = body.querySelector("#diffPage");
      const start = offset + step * DIFF_PAGE_SIZE;
      if (!page || start < 0 || start >= Number(page.max) * DIFF_PAGE_SIZE) return;
      const target = body.querySelector(step < 0 ? "#diffPrev" : "#diffNext");
      // The bottom controls navigate back to the first row of the new page.
      if (button !== target) target.scrollIntoView({ block: "center" });
      if (!start || start / DIFF_PAGE_SIZE + 1 === Number(page.max)) page.focus({ preventScroll: true });
      else target.focus({ preventScroll: true });
      load(start);
    };
  }
  if (state.diff) drawDiff(body);
  else load(0);
}

function drawDiff(body) {
  const d = state.diff;
  const replayPair = d.replay_pair || d.aligned_pairs.find((pair) => replayInfo(d, pair));
  const cell = (span) => {
    if (!span) return '<div class="diff-cell muted">—</div>';
    const tokens = isModelSpan(span) ? ` · ${esc(tokenUsage([span], false).total)} ${tr("tok", "Token")}` : "";
    const error = span.status === "error" ? `<b class="error-text">${statusLabel("error")} · </b>` : "";
    return `<button type="button" class="diff-cell" data-run="${span.run_id === d.run_b ? "b" : "a"}" data-span="${esc(span.span_id)}" title="${esc(span.name)}">
      <div class="diff-name">${esc(span.name)} ${opBadge(span.operation)}</div>
      <div class="diff-meta">${error}${fmtMs(span.duration_ms)}${tokens} · ${formatCost(span.cost_usd, span)}</div>
    </button>`;
  };
  const labels = {
    identical: tr("identical", "一致"),
    prompt_changed: tr("prompt changed", "提示词变化"),
    response_changed: tr("response changed", "回复变化"),
    tool_args_changed: tr("tool arguments changed", "工具参数变化"),
    tool_result_changed: tr("tool result changed", "工具结果变化"),
    tokens_changed: tr("token usage changed", "Token 用量变化"),
    model_changed: tr("model changed", "模型变化"),
    status_changed: tr("status changed", "状态变化"),
    error_changed: tr("error changed", "错误变化"),
    changed: tr("changed", "有变化"),
    "only in A": tr("only in A", "仅 A 有"),
    "only in B": tr("only in B", "仅 B 有"),
  };
  const badge = (type) => `<span class="diff-badge" style="--change:${DIFF_COLORS[type] || DIFF_COLORS.changed}">${esc(labels[type] || type)}</span>`;
  const basis = {
    step: tr("Step name", "步骤名称"), arguments: tr("Tool input", "工具参数"),
    prompt: tr("Prompt", "提示词"), order: tr("Call order", "调用顺序"),
    replay: tr("Replay link", "重放来源"),
  };
  const badges = (pair, index) => {
    const types = pair.changed_fields?.length ? pair.changed_fields : [pair.diff_type];
    const reason = Object.hasOwn(basis, pair.match_basis) ? basis[pair.match_basis] : "";
    const similarity = pair.similarity == null ? "" : tr(`${Math.round(pair.similarity * 100)}% similar`, `相似度 ${Math.round(pair.similarity * 100)}%`);
    return types.map(badge).join("") + `<span>${reason}</span><span>${similarity}</span>
      ${pair.ambiguous ? `<strong class="match-warning">${tr("Ambiguous · by order", "多个候选 · 按顺序")}</strong>` : ""}
      ${pair.a_span_id === replayPair?.a_span_id && pair.b_span_id === replayPair?.b_span_id ? `<strong class="replayed">${tr("Replayed", "已重放")}</strong>` : `
        <button type="button" class="inspect-pair" data-pair="${index}" aria-expanded="false" aria-controls="pair-${index}">${tr("Inspect", "查看差异")}</button>`}`;
  };
  const counts = d.counts || {
    aligned: d.aligned_pairs.length, changed: d.aligned_pairs.filter((p) => p.diff_type !== "identical").length,
    only_in_a: d.only_in_a.length, only_in_b: d.only_in_b.length,
  };
  const differences = counts.changed + counts.only_in_a + counts.only_in_b;
  const total = counts.aligned + counts.only_in_a + counts.only_in_b;
  const pages = d.counts ? Math.ceil(d.total / DIFF_PAGE_SIZE) : 0;
  const page = pages ? d.offset / DIFF_PAGE_SIZE + 1 : 1;
  const prev = tr("Previous", "上一页"), next = tr("Next", "下一页");
  const simulated = ["a", "b"].map((side) =>
    d[`metrics_${side}`]?.museum_demo ?? Object.values(d[`spans_${side}`]).some((s) => s.atv?.museum_demo));
  const sampleSide = simulated[0] && simulated[1] ? "A + B" : simulated[0] ? "A" : simulated[1] ? "B" : "";
  const rows = [
    sampleSide && !(replayPair && simulated.every(Boolean))
      ? `<p class="replay-context">${sampleSide} · ${tr("Museum demo with fictional replies and metrics.",
        "博物馆示例，回复和指标均为虚构。")}</p>` : "",
    replayPair ? compareStep(d, replayPair, replayInfo(d, replayPair)) + `<details class="run-totals">
      <summary>${tr("Full run totals, including copied steps", "整条运行记录的汇总（包含复制的步骤）")}</summary>${diffMetrics(d)}</details>` : diffMetrics(d),
    `<div class="diff-summary">
      <span>${tr("Aligned", "已对齐")} <strong>${counts.aligned}</strong></span>
      <span>${tr("Changed pairs", "其中有变化")} <strong>${counts.changed}</strong></span>
      <span>${tr("Only in A", "仅 A 有")} <strong>${counts.only_in_a}</strong></span>
      <span>${tr("Only in B", "仅 B 有")} <strong>${counts.only_in_b}</strong></span>
      <label><input type="checkbox" id="diffChangedOnly" ${state.diffChangedOnly ? "checked" : ""}> ${tr("Changes only", "只看变化")}</label>
    </div>
    <div class="diff-navigation">
      <div id="diffStatus" role="status"></div>
      ${pages > 1 ? `<form class="diff-pager">
        <button type="button" class="mini-btn" id="diffPrev" data-diff-step="-1" ${page === 1 ? "disabled" : ""}>${prev}</button>
        <label>${tr("Page", "页码")} <input id="diffPage" type="number" inputmode="numeric" min="1" max="${pages}" value="${page}" required> / ${pages}</label>
        <button type="submit" class="mini-btn" id="diffGo">${tr("Go", "跳转")}</button>
        <button type="button" class="mini-btn" id="diffNext" data-diff-step="1" ${page === pages ? "disabled" : ""}>${next}</button>
      </form>` : ""}
    </div>
    <div id="diffRows">
    <div class="diff-head"><div>A · ${esc(d.run_a)}</div><div>${tr("Match basis", "配对依据")}</div><div>B · ${esc(d.run_b)}</div></div>`,
    ...d.aligned_pairs.map((p, i) => `
      <div class="diff-row ${p.diff_type === "identical" ? "identical" : ""}">
        ${cell(d.spans_a[p.a_span_id])}<div class="diff-center">${badges(p, i)}</div>${cell(d.spans_b[p.b_span_id])}
        <div class="pair-comparison" id="pair-${i}" hidden></div>
      </div>`),
    ...d.only_in_a.map((sid) => `
      <div class="diff-row">${cell(d.spans_a[sid])}<div class="diff-center">${badge("only in A")}</div>${cell(null)}</div>`),
    ...d.only_in_b.map((sid) => `
      <div class="diff-row">${cell(null)}<div class="diff-center">${badge("only in B")}</div>${cell(d.spans_b[sid])}</div>`),
    pages > 1 ? `<div class="diff-footer">
      <button type="button" class="mini-btn" data-diff-step="-1" ${page === 1 ? "disabled" : ""}>${prev}</button>
      <span>${page} / ${pages}</span>
      <button type="button" class="mini-btn" data-diff-step="1" ${page === pages ? "disabled" : ""}>${next}</button>
    </div>` : "",
    "</div>",
  ];
  body.innerHTML = rows.join("");
  if (replayPair && document.activeElement?.dataset.tab === "diff") {
    body.querySelector("#replayComparison").focus({ preventScroll: true });
  }
  body.querySelectorAll("[data-pair]").forEach((button) => {
    button.onclick = () => {
      const panel = body.querySelector(`#pair-${button.dataset.pair}`);
      if (d.counts && panel.hidden) {
        const open = body.querySelector('[data-pair][aria-expanded="true"]');
        if (open) open.click();
      }
      if (!panel.firstChild) panel.innerHTML = compareStep(d, d.aligned_pairs[button.dataset.pair]);
      panel.hidden = !panel.hidden;
      if (d.counts && panel.hidden) panel.replaceChildren();
      button.setAttribute("aria-expanded", String(!panel.hidden));
      button.textContent = panel.hidden ? tr("Inspect", "查看差异") : tr("Collapse", "收起差异");
    };
  });
  const filter = body.querySelector("#diffChangedOnly");
  const applyFilter = () => {
    state.diffChangedOnly = filter.checked;
    const shown = d.counts ? d.total : filter.checked ? differences : total;
    body.classList.toggle("changes-only", !d.counts && filter.checked);
    body.querySelector(".diff-head").hidden = !shown;
    body.querySelector("#diffStatus").textContent = !total ? tr("Neither run has spans.", "两条运行记录均无步骤。")
      : !shown ? tr("No span changes. Clear the filter to see matching pairs.", "步骤内容无变化。取消筛选可查看所有配对。")
      : d.counts ? tr(`Rows ${d.offset + 1}–${Math.min(d.offset + d.limit, shown)} of ${shown}`,
        `第 ${d.offset + 1}–${Math.min(d.offset + d.limit, shown)} 行，共 ${shown} 行`)
      : tr(`Showing ${shown} of ${total} rows`, `显示 ${shown} / ${total} 行`);
  };
  if (!d.counts) filter.addEventListener("change", applyFilter);
  applyFilter();
  body.querySelectorAll(".diff-cell[data-span]").forEach((el) => {
    el.addEventListener("click", () => {
      state.selected = el.dataset.span;
      state.selectedRun = el.dataset.run;
      renderDetail();
    });
  });
}

/* ------------------------------------------------------------------ raw */
// Fetch one message section at a time. Local traces and comparisons already
// have the full text, but their DOM follows the same Unicode boundaries.
const PART_SIZE = 4096;
const RAW_PART_SIZE = 16384;
let detailContent = null;

function textOffsets(text, size) {
  const offsets = [0];
  let total = 0;
  for (let i = 0; i < text.length; total++) {
    if (total && total % size === 0) offsets.push(i);
    i += text.codePointAt(i) > 0xffff ? 2 : 1;
  }
  return { offsets, total };
}

async function copyText(text, notice) {
  try { await navigator.clipboard.writeText(text); showToast(notice); }
  catch (_) { showToast(tr("Clipboard is unavailable", "无法访问剪贴板"), "error"); }
}

function mountTextParts(root, text, { remote, raw = false, json = false, signal } = {}) {
  const size = raw ? RAW_PART_SIZE : PART_SIZE;
  const { offsets, total } = remote || textOffsets(text, size);
  // A shared preview budget can make the first section shorter or empty.
  const first = remote?.end || Math.min(total, size);
  const last = Math.ceil((total - first) / size);
  const label = raw || json || remote?.kind === "json" ? tr("JSON text", "JSON 文本") : tr("Text", "文本");
  const action = (id, name) => `<button type="button" class="mini-btn" data-part="${id}">${name}</button>`;
  root.classList.add("text-parts");
  root.setAttribute("role", "group");
  const eventNumber = root.closest(".event-card")?.querySelector(".event-head > span")?.textContent;
  root.setAttribute("aria-label", eventNumber ? tr(`Event ${eventNumber} · ${label}`, `事件 ${eventNumber} · ${label}`) : label);
  root.innerHTML = `
    <div class="text-tools">
      <div class="text-info"><span class="text-range" role="status"></span>
        ${action("copy", tr("Copy section", "复制本段文本"))}</div>
      <form class="text-nav">
        ${action("first", tr("First", "首段"))}
        ${action("prev", tr("Previous", "上一段"))}
        ${action("next", tr("Next", "下一段"))}
        ${action("last", tr("Last", "末段"))}
        <label><input data-part-page type="number" inputmode="numeric" min="1" max="${last + 1}" required
          aria-label="${tr("Section number", "段号")}"> / ${last + 1}</label>
        <button type="submit" class="mini-btn">${tr("Go", "跳转")}</button>
      </form>
      <div class="text-failure" hidden><span role="alert"></span>${action("retry", tr("Retry", "重试"))}</div>
    </div>
    <pre tabindex="0"></pre>`;
  const button = (name) => root.querySelector(`[data-part="${name}"]`);
  const input = root.querySelector("[data-part-page]"), pre = root.querySelector("pre");
  const status = root.querySelector(".text-range"), failure = root.querySelector(".text-failure");
  if (raw) pre.className = root.closest("#detail") ? "raw wrap detail-raw" : state.rawWrap ? "raw wrap" : "raw";
  let index = 0, request;
  if (remote) signal?.addEventListener("abort", () => request?.abort(), { once: true });
  const show = async (i, toEnd = false) => {
    if (!Number.isInteger(i) || i < 0 || i > last || signal?.aborted) return;
    request?.abort();
    index = i;
    const start = i ? first + (i - 1) * size : 0;
    const end = Math.min(first + i * size, total);
    const focus = root.contains(document.activeElement) && document.activeElement;
    input.value = i + 1;
    button("first").disabled = button("prev").disabled = !i;
    button("last").disabled = button("next").disabled = i === last;
    button("copy").disabled = true;
    if (focus && (focus.disabled || failure.contains(focus))) input.focus({ preventScroll: true });
    failure.hidden = true;
    if (!remote) pre.textContent = text.slice(offsets[i], offsets[i + 1]);
    else if (!i && remote.end) pre.textContent = text;
    else {
      pre.textContent = "";
      status.textContent = tr("Loading section…", "正在加载本段…");
      const controller = request = new AbortController();
      const current = () => !controller.signal.aborted && root.isConnected;
      const { span_id, event_index, revision } = remote;
      const params = new URLSearchParams({ span_id, event_index, revision, offset: start, limit: size });
      try {
        const data = await api(`/api/runs/${encodeURIComponent(remote.run_id)}/records/content?${params}`,
          { signal: controller.signal });
        if (!current()) return;
        if (data.span_id !== span_id || data.event_index !== event_index || data.revision !== revision ||
            data.offset !== start || data.end !== end || data.total !== total || data.kind !== remote.kind ||
            typeof data.content !== "string" || data.content.length > size * 2 ||
            textOffsets(data.content, size).total !== end - start) throw new Error("409");
        pre.textContent = data.content;
      } catch (e) {
        if (!current()) return;
        const changed = e.message.startsWith("409");
        status.textContent = "";
        failure.querySelector("span").textContent = changed
          ? tr("The recording changed. Reopen this step.", "记录已变化，请重新打开此步骤。")
          : tr("Could not load this section.", "本段加载失败。");
        button("retry").hidden = changed;
        failure.hidden = false;
        return;
      }
    }
    pre.scrollTop = toEnd ? pre.scrollHeight : 0;
    button("copy").disabled = false;
    status.textContent = tr(`${label} · characters ${start + 1}–${end} of ${total}`,
      `${label} · 第 ${start + 1}–${end} 个字符，共 ${total} 个`);
  };
  button("first").onclick = () => show(0);
  button("prev").onclick = () => show(index - 1);
  button("next").onclick = () => show(index + 1);
  button("last").onclick = () => show(last, true);
  button("retry").onclick = () => show(index);
  input.form.onsubmit = (event) => { event.preventDefault(); if (input.checkValidity()) show(input.valueAsNumber - 1); };
  button("copy").onclick = () => copyText(pre.textContent, tr("Section copied", "已复制本段文本"));
  if (remote?.end === 0) {
    // Do not fan out requests for all later events in a long conversation.
    status.textContent = tr(`${label} · ${total} characters. Choose a section.`, `${label} · 共 ${total} 个字符，请选择段落。`);
    button("copy").disabled = button("prev").disabled = true;
    button("next").disabled = !last;
    input.value = 1;
  } else show(0);
}

function showRawJSON(root, value, { scope, copy, omitted = 0, loadFull, signal }) {
  const step = scope === "step";
  const json = JSON.stringify(value, null, 2);
  const copyLabel = omitted
    ? step ? tr("Copy step preview JSON", "复制此步骤预览 JSON") : tr("Copy page preview JSON", "复制本页预览 JSON")
    : step ? tr("Copy step JSON", "复制此步骤 JSON") : scope === "page"
      ? tr("Copy page JSON", "复制本页 JSON") : tr("Copy run JSON", "复制全部步骤 JSON");
  const detail = !copy;
  if (!detail && !state.compact) {
    let count = 1;
    for (let i = json.indexOf("\n"); i !== -1; i = json.indexOf("\n", i + 1)) count++;
    const lines = count.toLocaleString(language);
    root.parentElement.querySelector("#rawRange").textContent = tr(`JSON · ${lines} lines`, `JSON · ${lines} 行`);
  }
  root.innerHTML = `
    ${omitted ? `<div class="raw-preview">
      <strong>${tr("JSON preview", "JSON 预览")}</strong>
      <p>${tr(`${omitted} ${omitted === 1 ? "event has" : "events have"} only a text preview. Loading full JSON may use more memory.`,
        `${omitted} 个事件只显示文本预览。加载完整 JSON 可能占用较多内存。`)}</p>
      <button type="button" class="mini-btn" data-full-json>${step
        ? tr("Load full step JSON", "加载完整步骤 JSON") : tr("Load full page JSON", "加载本页完整 JSON")}</button>
      <span role="alert"></span>
    </div>` : ""}
    ${detail ? '<button type="button" class="mini-btn" data-copy-json></button>' : ""}
    <div class="raw-view"></div>`;
  const view = root.querySelector(".raw-view");
  const control = copy || root.querySelector("[data-copy-json]");
  control.textContent = copyLabel;
  control.onclick = () => copyText(json, omitted ? tr("Preview JSON copied", "已复制预览 JSON")
    : step ? tr("Step JSON copied", "已复制此步骤 JSON") : scope === "page"
      ? tr("Page JSON copied", "已复制本页 JSON") : tr("Raw trace copied", "已复制原始运行记录"));
  if (json.length > 65536) mountTextParts(view, json, { raw: true });
  else {
    const pre = document.createElement("pre");
    pre.tabIndex = 0;
    pre.className = detail ? "raw wrap detail-raw" : state.rawWrap ? "raw wrap" : "raw";
    pre.innerHTML = renderJson(json);
    view.append(pre);
  }
  if (!omitted) return;
  const button = root.querySelector("[data-full-json]");
  const warning = root.querySelector(".raw-preview [role=alert]");
  button.onclick = async () => {
    button.disabled = true;
    warning.textContent = "";
    button.textContent = tr("Loading full JSON…", "正在加载完整 JSON…");
    try {
      const full = await loadFull();
      if (!button.isConnected || signal.aborted) return;
      showRawJSON(root, full, { scope, copy });
      (root.querySelector("[data-copy-json]") || copy)?.focus({ preventScroll: true });
    } catch (e) {
      if (!button.isConnected || signal.aborted) return;
      const changed = e.message.startsWith("409");
      warning.textContent = changed
        ? tr("The recording changed. Reopen this view.", "记录已变化，请重新打开此视图。")
        : tr("Could not load full JSON.", "无法加载完整 JSON。");
      button.hidden = changed;
      button.disabled = false;
      button.textContent = tr("Retry", "重试");
    }
  };
}

async function readFullJSON(run, headers, scope, offset, revision, signal) {
  const params = scope === "page" ? { offset, limit: RAW_PAGE_SIZE } : { span_id: headers[0].span_id };
  if (revision) params.revision = revision;
  const { spans } = await loadRecords(run, params, signal);
  if (spans.length !== headers.length ||
      spans.some((s, i) => s.run_id !== run || s.span_id !== headers[i].span_id)) throw new Error("409");
  return scope === "page" ? spans : spans[0];
}

function renderJson(json) {
  // Larger payloads use the section reader, which renders plain text.
  return json.replace(/"(?:\\.|[^"\\])*"|true|false|null|-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi,
    (token, pos) => {
      const kind = token[0] !== '"' ? "literal" : json[pos + token.length] === ":" ? "key" : "string";
      return `<span class="json-${kind}">${esc(token)}</span>`;
    });
}

const RAW_PAGE_SIZE = 25;
let rawPage = { sequence: -1, index: 0 };
let rawRequest = null;

function loadRecords(run, params, signal) {
  return api(`/api/runs/${encodeURIComponent(run)}/records?${new URLSearchParams(params)}`, { signal });
}

function renderRawPage(main) {
  const run = state.runId, sequence = state.requestSeq;
  if (rawPage.sequence !== sequence) rawPage = { sequence, index: 0 };
  const total = state.trace.length;
  const pages = Math.ceil(total / RAW_PAGE_SIZE);
  if (!pages) {
    main.innerHTML = `<div class="empty" role="status">${tr("No recorded steps.", "暂无步骤记录。")}</div>`;
    return;
  }
  main.innerHTML = `
    <section class="view-head">
      <div><h2>${tr("Raw trace", "原始运行记录")}</h2>
        <p>${tr("Use Export → JSON for the complete run.", "请使用顶部的导出功能，选择 JSON 获取完整记录。")}</p>
      </div>
      <div class="view-actions">
        <button type="button" class="mini-btn" id="wrapRaw" aria-pressed="${state.rawWrap}">${tr("Wrap lines", "自动换行")}</button>
        <button type="button" class="mini-btn" id="copyRaw" disabled>${tr("Copy page JSON", "复制本页 JSON")}</button>
      </div>
    </section>
    <form class="raw-pager">
      <button type="button" class="mini-btn" id="rawPrev">${tr("Previous", "上一页")}</button>
      <label>${tr("Page", "页码")} <input id="rawPage" type="number" inputmode="numeric" min="1" max="${pages}" required> / ${pages}</label>
      <button type="submit" class="mini-btn">${tr("Go", "跳转")}</button>
      <button type="button" class="mini-btn" id="rawNext">${tr("Next", "下一页")}</button>
    </form>
    <div class="raw-shell paged">
      <div class="raw-gutter">
        <select id="rawSpan" aria-label="${tr("Select a step on this page", "选择本页步骤")}"></select>
        <span id="rawRange" role="status"></span>
      </div>
      <div id="rawContent"></div>
    </div>`;
  const page = main.querySelector("#rawPage"), picker = main.querySelector("#rawSpan");
  const prev = main.querySelector("#rawPrev"), next = main.querySelector("#rawNext");
  const copy = main.querySelector("#copyRaw"), content = main.querySelector("#rawContent");
  const range = main.querySelector("#rawRange");
  const load = async (index) => {
    if (!Number.isInteger(index) || index < 0 || index >= pages) return;
    const offset = index * RAW_PAGE_SIZE;
    const headers = state.trace.slice(offset, offset + RAW_PAGE_SIZE);
    const last = offset + headers.length;
    rawPage.index = index;
    page.value = index + 1;
    prev.disabled = index === 0;
    next.disabled = index + 1 === pages;
    picker.disabled = copy.disabled = true;
    picker.innerHTML = `<option value="">${tr(`Page · steps ${offset + 1}–${last}`, `本页 · 第 ${offset + 1}–${last} 步`)}</option>`;
    picker.onchange = null;
    copy.onclick = null;
    range.textContent = tr("Loading JSON…", "正在加载 JSON…");
    content.replaceChildren();
    rawRequest?.abort();
    const controller = rawRequest = new AbortController();
    const current = () => !controller.signal.aborted && content.isConnected &&
      sequence === state.requestSeq && state.tab === "raw";
    try {
      const data = await loadRecords(run, { offset, limit: RAW_PAGE_SIZE, preview: true }, controller.signal);
      if (!current()) return;
      const rows = data.spans;
      if (data.total !== total || rows.length !== headers.length ||
          rows.some((r, i) => r.run_id !== run || r.span_id !== headers[i].span_id)) {
        range.textContent = tr("The trace changed. Reload this run.", "记录已变化，请重新加载本次运行。");
        return;
      }
      picker.insertAdjacentHTML("beforeend", rows.map((s, i) => `<option value="${esc(s.span_id)}">
        ${offset + i + 1} · ${esc(s.name)} · ${esc(s.span_id)}</option>`).join(""));
      picker.value = rows.some((r) => r.span_id === state.rawSpan) ? state.rawSpan : "";
      const display = () => {
        state.rawSpan = picker.value;
        const span = rows.find((s) => s.span_id === state.rawSpan);
        const step = span ? offset + picker.selectedIndex : `${offset + 1}–${last}`;
        range.textContent = tr(`${span ? "Step" : "Steps"} ${step} of ${total}`, `第 ${step} 步，共 ${total} 步`);
        rawRequest?.abort();
        const { signal } = rawRequest = new AbortController();
        const scope = span ? "step" : "page";
        const previews = (data.previews || []).filter((p) => !span || span.span_id === p.span_id);
        const omitted = previews.reduce((sum, p) => sum + p.events.length, 0);
        showRawJSON(content, span || rows, {
          copy, scope, omitted, signal,
          loadFull: () => readFullJSON(run, span ? [span] : headers, scope, offset,
            data.revision || previews[0]?.revision, signal),
        });
      };
      picker.onchange = display;
      display();
      picker.disabled = copy.disabled = false;
    } catch (_) {
      if (!current()) return;
      range.textContent = tr("Could not load this page.", "本页加载失败。");
      content.innerHTML = `<button type="button" class="mini-btn">${tr("Retry", "重试")}</button>`;
      content.firstElementChild.onclick = () => { page.focus(); load(index); };
    } finally {
      if (rawRequest === controller) rawRequest = null;
    }
  };
  main.querySelector(".raw-pager").onsubmit = (event) => {
    event.preventDefault();
    load(page.valueAsNumber - 1);
  };
  prev.onclick = () => { load(rawPage.index - 1); if (prev.disabled) page.focus(); };
  next.onclick = () => { load(rawPage.index + 1); if (next.disabled) page.focus(); };
  main.querySelector("#wrapRaw").onclick = (event) => {
    state.rawWrap = !state.rawWrap;
    event.currentTarget.setAttribute("aria-pressed", String(state.rawWrap));
    content.querySelector("pre")?.classList.toggle("wrap", state.rawWrap);
  };
  load(Math.min(rawPage.index, pages - 1));
}

function renderRaw(main) {
  if (state.compact) return renderRawPage(main);
  const selected = state.trace.find((span) => span.span_id === state.rawSpan);
  main.innerHTML = `
    <section class="view-head">
      <h2>${tr("Raw trace", "原始运行记录")}</h2>
      <div class="view-actions">
        <button type="button" class="mini-btn" id="wrapRaw" aria-pressed="${state.rawWrap}">${tr("Wrap lines", "自动换行")}</button>
        <button type="button" class="mini-btn" id="copyRaw">${tr("Copy JSON", "复制 JSON")}</button>
      </div>
    </section>
    <div class="raw-shell">
      <div class="raw-gutter">
        <select id="rawSpan" aria-label="${tr("Select JSON records", "选择要查看的 JSON 记录")}">
          <option value="">${tr(`All spans (${state.trace.length})`, `全部步骤（${state.trace.length}）`)}</option>
          ${state.trace.map((span, i) => `<option value="${esc(span.span_id)}" ${span === selected ? "selected" : ""}>${i + 1} · ${esc(span.name)}</option>`).join("")}
        </select>
        <span id="rawRange"></span>
      </div>
      <div id="rawContent"></div>
    </div>`;
  showRawJSON(main.querySelector("#rawContent"), selected || state.trace, {
    scope: selected ? "step" : "run", copy: main.querySelector("#copyRaw"),
  });
  document.getElementById("rawSpan").addEventListener("change", (event) => {
    state.rawSpan = event.target.value;
    renderRaw(main);
    document.getElementById("rawSpan").focus();
  });
  document.getElementById("wrapRaw").addEventListener("click", (event) => {
    state.rawWrap = !state.rawWrap;
    event.currentTarget.setAttribute("aria-pressed", String(state.rawWrap));
    main.querySelector("pre.raw").classList.toggle("wrap", state.rawWrap);
  });
}

/* --------------------------------------------------------------- detail */
// Keep only the open drawer's preview. It never enters the compact index.
let detailRecord = null;

async function loadDetailRecord(el, header, focus = "#detailClose") {
  detailRecord?.controller.abort();
  const controller = new AbortController();
  const run = state.runId, id = header.span_id;
  const ticket = detailRecord = { controller, id, tab: state.tab, sequence: state.requestSeq };
  const current = () => detailRecord === ticket && state.selected === id && state.runId === run &&
    state.requestSeq === ticket.sequence && state.tab === ticket.tab;
  el.innerHTML = `
    <div class="drawer-head">
      <div class="drawer-title"><h3>${esc(header.name)}</h3></div>
      <button type="button" class="close-btn" id="detailClose" aria-label="${tr("Close details", "关闭步骤详情")}">✕</button>
    </div>
    <div class="detail-panel"><p role="status">${tr("Loading step details…", "正在加载步骤详情…")}</p></div>`;
  const close = el.querySelector("#detailClose");
  close.onclick = closeDetail;
  close.focus({ preventScroll: true });
  try {
    const result = await loadRecords(run, { span_id: id, preview: true }, controller.signal);
    if (!current()) return;
    const span = result.spans[0];
    if (result.spans.length !== 1 || span?.run_id !== run || span.span_id !== id) throw new Error();
    ticket.span = span;
    ticket.preview = result.previews?.find((item) => item.span_id === id);
    ticket.revision = result.revision || ticket.preview?.revision;
  } catch (_) {
    if (!current()) return;
    const panel = el.querySelector(".detail-panel");
    panel.innerHTML = `<p role="alert">${tr("Could not load this step.", "无法加载此步骤。")}</p>
      <button type="button" class="mini-btn">${tr("Retry", "重试")}</button>`;
    panel.querySelector("button").onclick = () => loadDetailRecord(el, header);
    return;
  }
  renderDetail();
  (el.querySelector(focus) || el.querySelector("#detailClose"))?.focus({ preventScroll: true });
}

let detailOrigin = null;
function renderDetail() {
  detailContent?.abort();
  detailContent = null;
  const el = document.getElementById("detail");
  const backdrop = document.getElementById("detailBackdrop");
  if (state.tab !== "raw" || !state.trace) rawRequest?.abort();
  const compact = state.compact && state.tab !== "diff";
  if (detailRecord && (!compact || detailRecord.id !== state.selected ||
      detailRecord.sequence !== state.requestSeq || detailRecord.tab !== state.tab)) {
    if (detailRecord.tab !== state.tab && detailRecord.id === state.selected) {
      state.selected = null;
      state.detailTab = "overview";
      detailOrigin = null;
    }
    detailRecord.controller.abort();
    detailRecord = null;
  }
  const span = detailRecord?.span || spanByName(state.selected, state.selectedRun);
  const opening = el.classList.contains("hidden") && span;
  if (opening) detailOrigin = document.activeElement;
  document.querySelectorAll(".topbar, #main, #runList, #runToggle").forEach((node) => {
    node.inert = Boolean(span);
  });
  if (!span) {
    el.classList.add("hidden");
    backdrop.classList.add("hidden");
    el.innerHTML = "";
    return;
  }
  el.classList.remove("hidden");
  backdrop.classList.remove("hidden");
  if (compact && (!detailRecord?.span || detailRecord.stale)) {
    if (!detailRecord || detailRecord.stale) loadDetailRecord(el, span);
    return;
  }
  const preview = detailRecord?.preview;
  const parts = [];
  const section = (text, options) => {
    const index = parts.push({ text, options }) - 1;
    return `<div data-text-part="${index}"></div>`;
  };
  const byEvent = new Map((preview?.events || []).map((p) => [p.event_index, p]));
  const attrs = state.detailTab === "attributes" ? Object.entries(span.attributes || {}) : [];
  const eventLabels = {
    system: tr("system", "系统"), user: tr("user", "用户"),
    assistant: tr("assistant", "助手"), tool: tr("tool", "工具"),
    "gen_ai.system.message": tr("System message", "系统消息"),
    "gen_ai.user.message": tr("User message", "用户消息"),
    "gen_ai.assistant.message": tr("Assistant message", "助手消息"),
    "gen_ai.tool.input": tr("Tool input", "工具输入"),
    "gen_ai.tool.message": tr("Tool result", "工具结果"),
    "gen_ai.agent.input": tr("Agent input", "智能体输入"),
    "gen_ai.agent.output": tr("Agent output", "智能体输出"),
    "gen_ai.agent.action": tr("Agent action", "智能体操作"),
    "gen_ai.agent.finish": tr("Agent finish", "智能体完成"),
    "gen_ai.retrieval.query": tr("Retrieval query", "检索请求"),
    "gen_ai.retrieval.documents": tr("Retrieved documents", "检索结果"),
    "atv.retry": tr("Retry", "重试"),
    "atv.custom": tr("Custom event", "自定义事件"),
  };
  const events = (state.detailTab === "events" ? span.events || [] : []).map((e, index) => {
    const b = e.body || {};
    const role = b.role || e.name;
    const label = Object.hasOwn(eventLabels, role) ? eventLabels[role] : role;
    const calls = b.tool_calls;
    const hasCalls = Array.isArray(calls) ? calls.length > 0 : calls != null;
    const content = b.content !== undefined || hasCalls ? b.content : b;
    const rendered = typeof content === "string" ? content : JSON.stringify(content, null, 2);
    const meta = byEvent.get(index);
    const remote = meta && { ...meta, run_id: span.run_id, span_id: span.span_id, revision: detailRecord.revision };
    const message = remote || rendered?.length > PART_SIZE
      ? section(rendered, { remote, json: typeof content !== "string" })
      : hasCalls && (content == null || content === "") ? "" : `<pre>${esc(rendered)}</pre>`;
    const args = hasCalls ? JSON.stringify(calls, null, 2) : "";
    const callLabel = tr("Tool calls", "工具调用");
    const toolCalls = args.length > PART_SIZE
      ? `<pre><strong>${callLabel}</strong></pre>${section(args, { json: true })}`
      : hasCalls ? `<pre><strong>${callLabel}</strong>\n${esc(args)}</pre>` : "";
    const time = new Date(Number(e.timestamp_ns) / 1e6).toLocaleTimeString(tr("en-US", "zh-CN"));
    return `<article class="event-card"><div class="event-head"><span>${index + 1}</span><strong title="${esc(e.name)}">${esc(label)}</strong><time>${esc(time)}</time></div>${message}${toolCalls}</article>`;
  }).join("");
  const runTag = state.tab !== "diff" ? `<span class="muted">${esc(span.run_id)}</span>` :
    state.selectedRun === "b" ? `<span class="badge warn">${tr("Run B", "运行记录 B")}</span>` : `<span class="badge ok">${tr("Run A", "运行记录 A")}</span>`;
  const tokensIn = span.input_tokens ?? span.attributes?.["gen_ai.usage.input_tokens"] ?? null;
  const tokensOut = span.output_tokens ?? span.attributes?.["gen_ai.usage.output_tokens"] ?? null;
  const notes = Array.isArray(span.atv?.notes) ? span.atv.notes : [];
  const costSources = {
    computed: tr("Local estimate", "本地估算"),
    reported: span.atv?.museum_demo ? tr("Simulated", "示例模拟") : tr("Reported", "记录中提供"),
    unavailable: tr("Unavailable", "暂无数据"),
  };
  const source = span.atv?.cost_source || "unavailable";
  const estimate = span.atv?.cost_estimate;
  const cacheLabel = estimate?.cache_assumed_miss
    ? tr("Unknown, estimated as a miss", "未知，按未命中估算")
    : `${esc(estimate?.cache_hit_tokens)} Token`;
  const overview = state.detailTab === "overview" ? `<div class="detail-metrics">
      <div><span>${tr("Latency", "耗时")}</span><strong>${fmtMs(span.duration_ms)}</strong></div>
      <div><span>${tr("Tokens", "Token 用量")}</span><strong>${tokensIn == null && tokensOut == null ? "—" : tokenUsage([span]).total}</strong></div>
      <div><span>${tr("Cost", "费用")}</span><strong>${formatCost(span.cost_usd, span)}</strong></div>
    </div>
    <dl class="kv detail-kv">
      <dt>${tr("Status", "状态")}</dt><dd><span class="badge ${esc(span.status)}">${esc(statusLabel(span.status))}</span></dd>
      <dt>${tr("Operation", "操作")}</dt><dd>${opBadge(span.operation)}</dd>
      <dt>${tr("Input / output", "输入 / 输出")}</dt><dd>${esc(tokensIn ?? "—")} / ${esc(tokensOut ?? "—")} ${tr("tokens", "Token")}</dd>
      <dt>${tr("Cost source", "费用来源")}</dt><dd>${esc(Object.hasOwn(costSources, source) ? costSources[source] : source)}</dd>
      ${estimate?.cache_hit_tokens != null || estimate?.cache_assumed_miss
        ? `<dt>${tr("Cache hits", "缓存命中")}</dt><dd>${cacheLabel}</dd>` : ""}
      ${estimate?.rate_period
        ? `<dt>${tr("Rate period", "计价时段")}</dt><dd>${estimate.rate_period === "peak"
          ? tr("Peak", "高峰时段") : tr("Off-peak", "空闲时段")}${estimate.holiday_caveat
          ? tr(" (holidays not excluded)", "（未扣除法定节假日）") : ""}</dd>` : ""}
      <dt>${tr("Parent span", "父步骤")}</dt><dd class="mono">${esc(span.parent_span_id || tr("root", "根步骤"))}</dd>
      <dt>${tr("Trace ID", "追踪 ID")}</dt><dd class="mono truncate">${esc(span.trace_id || "—")}</dd>
    </dl>
    ${span.error ? `<div class="err-box"><b>${esc(span.error.type)}</b><span>${esc(span.error.message)}</span></div>` : ""}
    <section class="notes-section"><div class="section-title"><span>${tr("Notes", "备注")}</span><small>${notes.length}</small></div>
      ${notes.map((note) => `<div class="saved-note"><p>${esc(note.text)}</p><time>${esc(note.created_at ? fmtDate(note.created_at) : "")}</time></div>`).join("")}
      <div class="note-compose"><textarea id="noteText" maxlength="10000" placeholder="${tr("Add a debugging note…", "添加调试备注…")}" aria-label="${tr("Debugging note", "调试备注")}"></textarea><button type="button" id="saveNote">${tr("Save note", "保存备注")}</button></div>
    </section>` : "";
  const attributesPanel = attrs.length
    ? `<dl class="attribute-list">${attrs.map(([key, value]) => `<div><dt>${esc(key)}</dt><dd>${esc(typeof value === "string" ? value : JSON.stringify(value))}</dd></div>`).join("")}</dl>`
    : `<div class="empty-state"><strong>${tr("No attributes", "暂无属性")}</strong></div>`;
  const panels = {
    overview,
    replay: '<div class="replay-editor" aria-live="polite"></div>',
    events: events || `<div class="empty-state"><strong>${tr("No captured events", "未采集到事件")}</strong><span>${tr("This span contains timing and metadata only.", "此步骤仅包含耗时和元数据。")}</span></div>`,
    attributes: attributesPanel,
    raw: '<div class="step-json"></div>',
  };
  el.innerHTML = `
    <div class="drawer-head">
      <div class="drawer-title"><span class="drawer-op" style="background:${OP_COLORS[span.operation] || OP_COLORS.unknown}"></span><div><span>${runTag}</span><h3>${esc(span.name)}</h3><code>${esc(span.span_id)}</code></div></div>
      <div class="drawer-actions"><button type="button" class="copy-btn" id="copySpanId" title="${tr("Copy span ID", "复制步骤 ID")}">${tr("Copy ID", "复制 ID")}</button><button type="button" class="close-btn" id="detailClose" title="${tr("Close", "关闭")}" aria-label="${tr("Close details", "关闭步骤详情")}">✕</button></div>
    </div>
    <nav class="detail-tabs" aria-label="${tr("Span detail sections", "步骤详情选项卡")}">${[
      ["overview", tr("Overview", "概览")],
      ...(canReplay(span) ? [["replay", tr("Replay", "重放")]] : []),
      ["events", `${tr("Events", "事件")} · ${(span.events || []).length}`],
      ["attributes", tr("Attributes", "属性")], ["raw", tr("Raw", "原始数据")],
    ].map(([id, label]) => `<button type="button" data-detail-tab="${id}" aria-pressed="${state.detailTab === id}" class="${state.detailTab === id ? "active" : ""}">${label}</button>`).join("")}</nav>
    <div class="detail-panel">${panels[state.detailTab]}</div>`;
  const closeBtn = document.getElementById("detailClose");
  if (parts.length || state.detailTab === "raw") {
    const { signal } = detailContent = new AbortController();
    el.querySelectorAll("[data-text-part]").forEach((node) => {
      const part = parts[node.dataset.textPart];
      mountTextParts(node, part.text, { ...part.options, signal });
    });
    if (state.detailTab === "raw") {
      const revision = detailRecord?.revision;
      showRawJSON(el.querySelector(".step-json"), span, {
        scope: "step", omitted: preview?.events.length || 0, signal,
        loadFull: () => readFullJSON(span.run_id, [span], "step", 0, revision, signal),
      });
    }
  }
  if (state.detailTab === "replay" && canReplay(span)) renderReplay(el.querySelector(".replay-editor"), span);
  closeBtn.addEventListener("click", closeDetail);
  if (opening) closeBtn.focus({ preventScroll: true });
  document.getElementById("copySpanId").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(span.span_id); showToast(tr("Span ID copied", "已复制步骤 ID")); }
    catch (_) { showToast(tr("Clipboard is unavailable", "无法访问剪贴板"), "error"); }
  });
  el.querySelectorAll("[data-detail-tab]").forEach((button) => {
    button.addEventListener("click", () => {
      state.detailTab = button.dataset.detailTab;
      renderDetail();
      el.querySelector(".detail-tabs .active")?.focus();
    });
  });
  const saveNote = document.getElementById("saveNote");
  if (saveNote) saveNote.addEventListener("click", async () => {
    const textarea = document.getElementById("noteText");
    const text = textarea.value.trim();
    if (!text) { showToast(tr("Write a note first", "请先输入备注"), "error"); return; }
    saveNote.disabled = true;
    try {
      await api(`/api/runs/${encodeURIComponent(span.run_id)}/spans/${encodeURIComponent(span.span_id)}/note`, {
        method: "POST", headers: { "Content-Type": "application/json", Accept: "application/json" }, body: JSON.stringify({ text }),
      });
      span.atv = span.atv || {};
      span.atv.notes = [...(span.atv.notes || []), { text, created_at: new Date().toISOString() }];
      showToast(tr("Note saved", "备注已保存"));
      // Saving a note changes the file revision used for message sections.
      if (preview && detailRecord?.span === span) {
        if (saveNote.isConnected) loadDetailRecord(el, span, "#noteText");
        else detailRecord.stale = true;
        return;
      }
      if (saveNote.isConnected) {
        renderDetail();
        el.querySelector("#noteText")?.focus({ preventScroll: true });
      }
    } catch (error) { showToast(`${tr("Could not save note", "无法保存备注")} · ${error.message}`, "error"); }
    finally { saveNote.disabled = false; }
  });
}

function closeDetail() {
  state.selected = null;
  state.detailTab = "overview";
  renderDetail();
  document.querySelectorAll(".waterfall-row.selected, .trace-node.selected").forEach((node) => node.classList.remove("selected"));
  if (detailOrigin?.isConnected) detailOrigin.focus({ preventScroll: true });
  detailOrigin = null;
}

/* ---------------------------------------------------------------- export */
function renderExportControls() {
  const hint = state.tab === "diff" ? tr(
    "Export supports one run at a time. Switch to Timeline to export the selected run.",
    "导出仅支持单条运行记录。请切换到时间线，导出选中的记录。"
  ) : "";
  const btn = document.getElementById("exportBtn");
  const format = document.getElementById("exportFormat");
  btn.parentElement.title = hint;
  btn.disabled = format.disabled = Boolean(hint) || !state.trace || state.exporting;
  btn.textContent = state.exporting ? tr("Exporting…", "正在导出…") : tr("Export", "导出");
  btn.title = hint || tr("Export current run", "导出当前记录");
  format.title = hint || tr("Export format", "导出格式");
  btn.setAttribute("aria-label", btn.title);
  format.setAttribute("aria-label", format.title);
}

async function exportRun() {
  if (!state.runId || !state.trace || state.tab === "diff" || state.exporting) return;
  const fmt = (document.getElementById("exportFormat") || {}).value || "html";
  state.exporting = true;
  renderExportControls();
  try {
    const data = await api("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: state.runId, format: fmt, lang: language }),
    });
    const link = document.createElement("a");
    link.href = data.url;
    link.download = data.filename || "";
    if (fmt === "html") {
      link.target = "_blank";
      link.rel = "noopener";
    }
    link.click();
    showToast(tr(`${fmt.toUpperCase()} export ready`, `${fmt.toUpperCase()} 已导出`));
  } catch (e) {
    showToast(tr(`Export failed · ${e.message}`, `导出失败 · ${e.message}`), "error");
  } finally {
    state.exporting = false;
    renderExportControls();
  }
}

document.getElementById("exportBtn").addEventListener("click", exportRun);
document.getElementById("detailBackdrop").addEventListener("click", closeDetail);
const themeButton = document.getElementById("themeBtn");
function renderTheme() {
  document.documentElement.dataset.theme = state.theme;
  themeButton.innerHTML = icon(state.theme === "dark" ? "sun" : "moon");
  themeButton.setAttribute("aria-pressed", String(state.theme === "light"));
}

themeButton.addEventListener("click", () => {
  state.theme = state.theme === "dark" ? "light" : "dark";
  renderTheme();
  try { localStorage.setItem("atv-theme", state.theme); } catch (_) { /* Keep in memory. */ }
});

const runToggle = document.getElementById("runToggle");
runToggle.addEventListener("click", () => toggleRuns(runToggle.getAttribute("aria-expanded") !== "true"));

document.addEventListener("keydown", (event) => {
  if (event.isComposing || event.ctrlKey || event.altKey || event.metaKey) return;
  if (state.selected) {
    if (event.key === "Escape") closeDetail();
    if (event.key === "Tab") {
      const controls = document.querySelectorAll("#detail button:enabled, #detail input:enabled, #detail textarea:enabled, #detail select:enabled, #detail [tabindex='0']");
      const first = controls[0], last = controls[controls.length - 1];
      if (document.activeElement === (event.shiftKey ? first : last)) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
      }
    }
    return;
  }
  if (event.key === "Escape" && runToggle.getAttribute("aria-expanded") === "true") {
    toggleRuns(false);
    runToggle.focus();
    return;
  }
  const target = event.target;
  if (target?.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target?.tagName)) return;
  const tab = TABS.find((item) => item.shortcut === event.key);
  if (tab) switchTab(tab.id);
  if (event.key === "/") {
    event.preventDefault();
    const focusId = { timeline: "spanSearch", find: "findText", live: "liveFile", raw: "rawSpan" }[state.tab] || "runSearch";
    if (focusId === "runSearch" && runToggle.offsetWidth) toggleRuns(true);
    document.getElementById(focusId)?.focus();
  }
});

function renderLanguage() {
  document.documentElement.lang = language;
  const button = document.getElementById("langBtn");
  button.textContent = tr("中文", "EN");
  button.lang = tr("zh-CN", "en");
  const next = tr("切换至简体中文", "Switch to English");
  button.setAttribute("aria-label", next);
  button.title = next;
  document.title = tr("agent-trace-viz", "agent-trace-viz · 智能体调用记录");
  for (const [id, label] of Object.entries({
    tabs: tr("Trace views", "运行视图"), themeBtn: tr("Toggle color theme", "切换明暗主题"),
    runList: tr("Trace runs", "运行记录"), detailBackdrop: tr("Close span details", "关闭步骤详情"),
    detail: tr("Span details", "步骤详情"),
  })) {
    const node = document.getElementById(id);
    node.setAttribute("aria-label", label);
    if (node.hasAttribute("title")) node.title = label;
  }
  if (!state.runId) runToggle.textContent = tr("Trace runs", "运行记录");
  renderExportControls();
}

document.getElementById("langBtn").addEventListener("click", () => {
  language = tr("zh-CN", "en");
  try { localStorage.setItem("atv-lang", language); } catch (_) { /* In-memory fallback. */ }
  const url = new URL(window.location.href);
  url.searchParams.set("lang", language);
  window.history.replaceState(null, "", url);
  renderLanguage();
  renderRunList();
  if (state.trace || !state.runId) render();
  else selectRun(state.runId).catch(renderFatal);
});

renderLanguage();
renderTheme();
loadRuns().catch(renderFatal);
