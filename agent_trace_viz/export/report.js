// Runs from a local file. Recorded strings always enter the DOM as text.
(() => {
  "use strict";
  const root = document.getElementById("report");
  if (typeof DecompressionStream !== "function") return;
  const zh = document.documentElement.lang === "zh-CN";
  const tr = (en, cn) => zh ? cn : en;
  const size = Number(root.dataset.size);
  const total = Number(root.dataset.total);
  const issues = Number(root.dataset.issues);
  const number = n => n.toLocaleString(zh ? "zh-CN" : "en-US");
  const failure = tr("Cannot read this part of the file. Export a fresh copy.", "此段数据无法读取，请重新导出。");

  function el(tag, text, cls) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  }

  async function read(id) {
    const text = atob(document.getElementById(id).textContent);
    const bytes = Uint8Array.from(text, c => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const buffer = await new Response(stream).arrayBuffer();
    // A part may legitimately start with U+FEFF in the middle of a message.
    return new TextDecoder("utf-8", {fatal: true, ignoreBOM: true}).decode(buffer);
  }

  function pager(label, count, describe, change, parts = false) {
    let index = -1;
    const bar = el("nav", null, "pager");
    bar.setAttribute("aria-label", label);
    const range = el("span", null, "range");
    range.setAttribute("aria-live", "polite");
    const input = el("input");
    input.type = "number";
    input.min = "1";
    input.max = String(count);
    input.setAttribute("aria-label", label);
    input.addEventListener("change", () => go(input.valueAsNumber - 1));
    input.addEventListener("keydown", event => {
      if (event.key === "Enter") go(input.valueAsNumber - 1);
    });
    function button(action, text, value) {
      const b = el("button", text);
      b.dataset.action = action;
      b.type = "button";
      b.addEventListener("click", () => go(value()));
      return b;
    }
    const first = button("first", tr("First", parts ? "首段" : "首页"), () => 0);
    const prev = button("prev", tr("Previous", parts ? "上一段" : "上一页"), () => index - 1);
    const next = button("next", tr("Next", parts ? "下一段" : "下一页"), () => index + 1);
    const last = button("last", tr("Last", parts ? "末段" : "末页"), () => count - 1);
    function go(target) {
      const previous = index;
      if (Number.isInteger(target)) index = Math.max(0, Math.min(count - 1, target));
      range.textContent = describe(index);
      input.value = String(index + 1);
      prev.disabled = first.disabled = index === 0;
      next.disabled = last.disabled = index === count - 1;
      if (index !== previous) change(index);
    }
    bar.append(range);
    if (count > 1) bar.append(first, prev, input, el("span", "/ " + number(count)), next, last);
    go(0);
    return bar;
  }

  function payload(raw, index) {
    const panel = el("div", null, "reader");
    const pre = el("pre");
    pre.tabIndex = 0;
    if (typeof raw === "string") {
      pre.textContent = raw;
      panel.append(pre);
      return panel;
    }
    const choose = el("select");
    choose.setAttribute("aria-label", tr("Message or step JSON", "消息或步骤 JSON"));
    for (const [event, , , length] of raw.messages) {
      choose.append(el("option", tr("Message ", "消息 ") + (event + 1) +
        " · " + number(length) + tr(" characters", " 字符")));
    }
    choose.append(el("option", tr("Step JSON", "步骤 JSON")));
    const slot = el("div");
    panel.append(choose, slot, pre);
    let ticket = 0;
    function select() {
      const message = raw.messages[choose.selectedIndex];
      const start = message ? message[1] : 0;
      const count = message ? message[2] - start : raw.parts;
      const label = tr("Part", "分段");
      slot.replaceChildren(pager(label, count, i => label + " " + number(i + 1) + " / " + number(count), async i => {
        const current = ++ticket;
        const part = i + start;
        pre.textContent = tr("Reading…", "读取中…");
        try {
          let data = await read("part-" + index + "-" + part);
          if (ticket !== current) return;
          if (!message && raw.messages.some(([, a, b]) => a <= part && part < b)) {
            data = JSON.stringify(data).slice(1, -1);
          }
          pre.textContent = data;
          pre.scrollTop = i === count - 1 ? pre.scrollHeight : 0;
        } catch {
          if (ticket === current) pre.textContent = failure;
        }
      }, true));
    }
    choose.addEventListener("change", select);
    select();
    return panel;
  }

  function step(row, index) {
    const details = el("details", null, row.error ? "span error" : "span");
    details.style.setProperty("--depth", row.depth);
    const summary = el("summary");
    const dot = el("span", null, "status");
    dot.setAttribute("aria-label", row.status);
    const title = el("span", null, "span-title");
    title.append(el("strong", row.name), el("small", "#" + number(index + 1) + " · " + (row.model || row.id)));
    summary.append(dot, title, el("span", row.op, "badge " + row.type),
      ...[row.time, row.tokens, row.cost].map(value => el("span", value, "metric")));
    const track = el("div", null, "waterfall");
    const bar = el("span");
    bar.style.left = row.left + "%";
    bar.style.width = row.width + "%";
    track.append(bar);
    details.append(summary, track);
    details.addEventListener("toggle", () => {
      details.querySelector(".span-body")?.remove();
      if (!details.open) return;
      const body = el("div", null, "span-body");
      const list = el("dl");
      const labels = zh ? ["步骤 ID", "父步骤", "耗时", "用量", "费用", "状态"]
                        : ["Span ID", "Parent", "Latency", "Usage", "Cost", "Status"];
      [row.id, row.parent, row.time, row.usage, row.cost, row.status].forEach((value, i) => {
        list.append(el("dt", labels[i]), el("dd", value));
      });
      body.append(list, payload(row.raw, index));
      details.append(body);
    });
    return details;
  }

  function section(key, count, heading) {
    const timeline = key === "steps";
    const group = el("section", null, timeline ? "" : "notice");
    group.append(el("h2", heading));
    if (timeline) group.append(el("small", tr(
      "Open a step for its full JSON. Long messages are split into parts.",
      "展开步骤查看完整 JSON。长消息可以分段阅读。")));
    const list = el(timeline ? "div" : "ul");
    list.id = timeline ? "rows" : "findings";
    let ticket = 0;
    const nav = pager(heading, Math.ceil(count / size), i =>
      number(i * size + 1) + " – " + number(Math.min((i + 1) * size, count)) + " / " + number(count),
      async page => {
        const current = ++ticket;
        list.setAttribute("aria-busy", "true");
        try {
          const items = JSON.parse(await read(key + "-" + page));
          if (current !== ticket) return;
          list.replaceChildren(...items.map((item, i) => {
            if (timeline) return step(item, page * size + i);
            const li = el("li", null, item[2]);
            li.append(el("strong", item[0]), el("span", item[1]));
            return li;
          }));
          list.dataset.page = String(page + 1);
          if (timeline && group.getBoundingClientRect().top < 0) group.scrollIntoView();
        } catch {
          if (current === ticket) list.textContent = failure;
        } finally {
          if (current === ticket) list.removeAttribute("aria-busy");
        }
      });
    nav.id = key + "-nav";
    group.append(nav);
    if (timeline) {
      const trace = el("div", null, "trace");
      const header = el("div", null, "column-head");
      const titles = zh ? ["步骤", "操作", "耗时", "Token", "费用"] : ["Span", "Operation", "Latency", "Tokens", "Cost"];
      header.append(...titles.map(title => el("span", title)));
      trace.append(header, list);
      group.append(trace);
    } else group.append(list);
    root.append(group);
  }

  root.replaceChildren();
  if (issues) section("issues", issues, tr("Structural findings", "问题提示"));
  if (total) section("steps", total, tr("Execution timeline", "执行时间线"));
})();
