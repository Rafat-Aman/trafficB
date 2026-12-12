/* Small hand-written SVG charts for the control room (no library). One accent and greys, thin flat marks, hairline
   grids, values labelled on the marks, a tooltip on hover, one short grow-in on first draw, and an empty state that
   draws the axes with a note instead of a big 0. Colours are CSS variables (dashboard.css), so light and dark mode
   both work. Every chart is an <svg role="img"> whose label lists its values, so nothing needs hovering to be read.
   Text from the server goes in through textContent / createTextNode only.

   Viz.bars(el, rows, opts)       horizontal bars        rows: [{label, value, href?}]
   Viz.columns(el, rows, opts)    vertical columns       rows: [{label, value, tip?}]; opts.ref {value, label}
   Viz.hist(el, h, opts)          histogram              h: {step, counts}; opts.unit, opts.marks [{value, label}]
   Viz.multiples(el, m, opts)     small multiples        m: {labels, series: [{name, values}]}
   Viz.donut(el, parts, opts)     donut, <= 5 parts      parts: [{label, value, colour}]
   Viz.meters(el, rows, opts)     meter list             rows: [{label, value, max, sub?}]
   Viz.heat(el, grid, opts)       heat strip             grid: rows x cols numbers; opts.rows, opts.cols
   Viz.spark(el, values, opts)    sparkline              (headline tiles)
   Viz.mini(el, rows, opts)       mini columns           rows: [{label, value}] (headline tiles)
   opts.interactive === false: no tooltip, no links, no handlers (the visitor's blurred sample). */
(() => {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const fmt = (n) => (n === null || n === undefined || Number.isNaN(n) ? "–" : Number(n).toLocaleString("en-GB", { maximumFractionDigits: 1 }));
  const compact = (n) => (Math.abs(n) >= 10000 ? `${Math.round(n / 1000)}K` : fmt(n));
  function el(name, attrs, parent, text) {
    const n = document.createElementNS(NS, name);
    for (const k in attrs || {}) if (attrs[k] !== undefined && attrs[k] !== null) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  // round ticks (1, 2, 2.5 or 5 x 10^n): of the interval counts allowed, the one whose top wastes least room
  function niceScale(max, counts = [3, 4, 5]) {
    let best = null;
    for (const n of [].concat(counts)) {
      const raw = Math.max(1, max) / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
      const step = Math.max(1, [1, 2, 2.5, 5, 10].map((m) => m * p).find((x) => x >= raw));
      const top = step * Math.ceil(Math.max(1, max) / step);
      if (!best || top < best.top) best = { step, top };
    }
    return best;
  }
  const width = (box) => Math.max(140, Math.round(box.clientWidth || box.getBoundingClientRect().width || 320));
  // label widths without a layout pass: ~0.56 em per character at the chart's font size
  const textW = (s, px = 12) => String(s).length * px * 0.56;

  // ---- the svg, with its accessible name; the label lists the values so a screen reader reads the chart
  function svg(box, w, h, label) {
    box.replaceChildren();
    const s = el("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, role: "img", "aria-label": label, class: "viz" }, box);
    el("title", {}, s, label);
    return s;
  }
  function animate(box, s) {                      // one grow-in, the first time this box draws (<= 280 ms)
    if (box._vizDone || reduced.matches) return;
    box._vizDone = true;
    s.classList.add("viz-anim");
  }
  function empty(s, w, h, note) {
    const g = el("g", { class: "viz-grid" }, s);
    for (let k = 0; k <= 3; k++) el("line", { x1: 8, x2: w - 8, y1: 10 + ((h - 34) * k) / 3, y2: 10 + ((h - 34) * k) / 3 }, g);
    el("line", { class: "viz-axis", x1: 8, x2: w - 8, y1: h - 24, y2: h - 24 }, s);
    el("text", { x: w / 2, y: (h - 24) / 2 + 4, "text-anchor": "middle", class: "viz-note" }, s, note || "Nothing yet");
  }

  // ---- tooltip: one for the page; the value leads, the label follows
  let tip = null;
  function showTip(evt, value, label) {
    if (!tip) { tip = document.createElement("div"); tip.className = "viz-tip"; tip.setAttribute("role", "presentation"); document.body.appendChild(tip); }
    const b = document.createElement("b"), s = document.createElement("span");
    b.textContent = value; s.textContent = label;
    tip.replaceChildren(b, s);
    tip.style.display = "block";
    const r = evt.target.getBoundingClientRect ? evt.target.getBoundingClientRect() : null;
    const x = evt.clientX || (r ? r.left + r.width / 2 : 0), y = evt.clientY || (r ? r.top : 0);
    tip.style.left = Math.min(window.innerWidth - 190, Math.max(6, x + 12)) + "px";
    tip.style.top = Math.max(6, y - 40) + "px";
  }
  function hideTip() { if (tip) tip.style.display = "none"; }
  function hover(node, o, value, label, href) {
    if (o.interactive === false) return;
    node.addEventListener("pointermove", (e) => showTip(e, value, label));
    node.addEventListener("pointerleave", hideTip);
    node.addEventListener("focus", (e) => showTip(e, value, label));
    node.addEventListener("blur", hideTip);
    if (href) {
      node.style.cursor = "pointer";
      node.setAttribute("tabindex", "0");
      node.setAttribute("aria-label", `${label}: ${value}`);
      const go = () => { location.hash = href; };
      node.addEventListener("click", go);
      node.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
    }
  }

  // rounded data end, square at the baseline (horizontal: the right end; vertical: the top)
  function hbar(x0, y, len, t, r = 4) {
    const x1 = x0 + Math.max(0, len), rr = Math.min(r, len / 2, t / 2);
    return `M${x0} ${y}H${x1 - rr}Q${x1} ${y} ${x1} ${y + rr}V${y + t - rr}Q${x1} ${y + t} ${x1 - rr} ${y + t}H${x0}Z`;
  }
  function vbar(x, y1, h, t, r = 4) {                 // y1 = the baseline
    const y0 = y1 - Math.max(0, h), rr = Math.min(r, h / 2, t / 2);
    return `M${x} ${y1}V${y0 + rr}Q${x} ${y0} ${x + rr} ${y0}H${x + t - rr}Q${x + t} ${y0} ${x + t} ${y0 + rr}V${y1}Z`;
  }

  // ---- registry: charts redraw at their new width when their box changes size
  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver((entries) => {
    for (const e of entries) {
      const box = e.target, v = box._viz;
      if (v && Math.abs(width(box) - v.w) > 6) { v.w = width(box); v.fn(box, v.w, ...v.args); }
    }
  }) : null;
  function mount(fn) {
    return (box, ...args) => {
      if (!box) return;
      const w = width(box);
      box._viz = { fn, args, w };
      fn(box, w, ...args);
      if (ro) ro.observe(box);
    };
  }

  // ------------------------------------------------------------------ horizontal bars
  function drawBars(box, w, rows, o = {}) {
    const rowH = o.rowH || 24, t = Math.min(16, rowH - 8), h = rows.length * rowH + 6;
    const total = rows.reduce((a, r) => a + (+r.value || 0), 0);
    const label = `${o.title || "Bars"}: ` + rows.map((r) => `${r.label} ${fmt(r.value)}`).join(", ");
    const s = svg(box, w, Math.max(h, 60), label);
    if (!total && o.empty !== false) { empty(s, w, Math.max(h, 90), o.note || "No cases yet"); return; }
    const lw = Math.min(w * 0.46, Math.max(...rows.map((r) => textW(r.label))) + 10);
    const vw = Math.max(...rows.map((r) => textW(fmt(r.value) + (o.unit || ""), 12))) + 10;
    const max = o.max || Math.max(1, ...rows.map((r) => +r.value || 0)), x0 = lw, span = Math.max(10, w - lw - vw);
    const tracks = el("g", {}, s), g = el("g", { class: "viz-marks viz-h" }, s);
    el("line", { class: "viz-axis", x1: x0, x2: x0, y1: 2, y2: h - 4 }, s);
    rows.forEach((r, i) => {
      const y = 3 + i * rowH, len = ((+r.value || 0) / max) * span;
      el("text", { x: lw - 8, y: y + rowH / 2 + 1, "text-anchor": "end", "dominant-baseline": "middle", class: "viz-label" + (r.muted ? " muted" : "") }, s, r.label);
      el("rect", { x: x0, y: y + (rowH - t) / 2, width: span, height: t, rx: 3, class: "viz-track" }, tracks);
      if (len > 0) el("path", { d: hbar(x0, y + (rowH - t) / 2, Math.max(2, len), t), class: "viz-fill" + (r.grey ? " grey" : "") }, g);
      el("text", { x: x0 + Math.max(2, len) + 6, y: y + rowH / 2 + 1, "dominant-baseline": "middle", class: "viz-value" }, s, fmt(r.value) + (o.unit || ""));
      const hit = el("rect", { x: 0, y, width: w, height: rowH, class: "viz-hit" }, s);
      hover(hit, o, fmt(r.value) + (o.unit || ""), r.tip || r.label, o.interactive === false ? null : r.href);
    });
    animate(box, s);
  }

  // ------------------------------------------------------------------ vertical columns (and histograms)
  function drawColumns(box, w, rows, o = {}) {
    const h = o.height || 170, L = 30, R = 10, T = 14, B = 26, n = rows.length;
    const vals = rows.map((r) => +r.value || 0), total = vals.reduce((a, b) => a + b, 0);
    const label = `${o.title || "Columns"}: ` + rows.map((r) => `${r.label} ${fmt(r.value)}`).join(", ");
    const s = svg(box, w, h, label);
    if (!total) { empty(s, w, h, o.note || "No cases yet"); xTicks(s, rows, o, (i) => L + ((i + 0.5) * (w - L - R)) / n, h); return; }
    const sc = niceScale(Math.max(...vals, o.ref ? o.ref.value : 0) * 1.08, h < 130 ? [2, 3] : [3, 4, 5]), top = sc.top;
    const y = (v) => T + (h - T - B) * (1 - v / top), slot = (w - L - R) / n, t = Math.max(2, Math.min(24, slot - 2));
    const g = el("g", { class: "viz-grid" }, s);
    for (let v = 0; v <= top + 1e-9; v += sc.step) {
      el("line", { x1: L, x2: w - R, y1: y(v), y2: y(v) }, g);
      el("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end", class: "viz-tick" }, s, compact(v));
    }
    const m = el("g", { class: "viz-marks viz-v" }, s);
    let hi = 0;
    vals.forEach((v, i) => { if (v > vals[hi]) hi = i; });
    rows.forEach((r, i) => {
      const x = L + i * slot + (slot - t) / 2, v = vals[i];
      if (v > 0) el("path", { d: vbar(x, y(0), y(0) - y(v), t), class: "viz-fill" + (o.emphasis && i !== hi ? " grey" : "") }, m);
      const hit = el("rect", { x: L + i * slot, y: T, width: slot, height: h - T - B, class: "viz-hit" }, s);
      hover(hit, o, fmt(v) + (o.unit ? " " + o.unit : ""), r.tip || r.label, o.interactive === false ? null : r.href);
    });
    el("line", { class: "viz-axis", x1: L, x2: w - R, y1: y(0), y2: y(0) }, s);
    if (o.ref && o.ref.value > 0) {                    // reference: dashed, secondary ink, named at its end
      el("line", { class: "viz-ref", x1: L, x2: w - R, y1: y(o.ref.value), y2: y(o.ref.value) }, s);
      el("text", { x: w - R, y: y(o.ref.value) - 5, "text-anchor": "end", class: "viz-tick viz-halo" }, s, o.ref.label);
    }
    if (o.peakLabel !== false && vals[hi] > 0) {       // the one direct label: the largest column
      const x = L + hi * slot + slot / 2;
      el("text", { x, y: y(vals[hi]) - 5, "text-anchor": x < 30 ? "start" : x > w - 30 ? "end" : "middle", class: "viz-value" }, s, fmt(vals[hi]));
    }
    xTicks(s, rows, o, (i) => L + (i + 0.5) * slot, h);
    animate(box, s);
  }
  function xTicks(s, rows, o, xAt, h) {
    const every = o.every || Math.max(1, Math.ceil(rows.length / 8));
    rows.forEach((r, i) => {
      if (i % every && i !== rows.length - 1) return;
      if (i === rows.length - 1 && i % every && rows.length - 1 - Math.floor(i / every) * every < every / 2) return;
      const txt = r.short !== undefined ? r.short : r.label;
      if (txt) el("text", { x: xAt(i), y: h - 8, "text-anchor": "middle", class: "viz-tick" }, s, txt);
    });
  }
  function drawHist(box, w, hist, o = {}) {
    const rows = hist.counts.map((c, i) => {
      const a = i * hist.step, b = a + hist.step, last = i === hist.counts.length - 1;
      return { label: `${a}–${last ? "+" : b} ${o.unit || ""}`.trim(), short: i % (o.tickEvery || 4) === 0 ? String(a) : "", value: c,
               tip: last ? `${a} ${o.unit || ""} or more` : `${a}–${b} ${o.unit || ""}` };
    });
    drawColumns(box, w, rows, { ...o, every: 1, peakLabel: false, height: o.height || 120 });
    const s = box.querySelector("svg");
    if (!s || !hist.counts.some((c) => c)) return;
    const h = +s.getAttribute("height"), L = 30, R = 10, span = w - L - R, max = hist.counts.length * hist.step;
    if (o.unit) el("text", { x: w - R, y: h - 8, "text-anchor": "end", class: "viz-tick" }, s, o.unit);
    let lastEnd = -1e9, row = 0;
    const marks = (o.marks || []).filter((mk) => mk.value !== null && mk.value !== undefined).sort((a, b) => a.value - b.value);
    for (const mk of marks) {
      const x = L + Math.min(1, mk.value / max) * span, right = x > w - 90;
      const x0 = right ? x - textW(mk.label, 11) - 4 : x + 4;
      row = x0 < lastEnd + 6 ? row + 1 : 0;
      const ty = 10 + row * 13;
      el("line", { class: "viz-ref", x1: x, x2: x, y1: ty + 3, y2: h - 26 }, s);
      el("text", { x: right ? x - 4 : x + 4, y: ty, "text-anchor": right ? "end" : "start", class: "viz-tick viz-halo" }, s, mk.label);
      lastEnd = x0 + textW(mk.label, 11);
    }
  }

  // ------------------------------------------------------------------ small multiples: one area per series, one scale
  function drawMultiples(box, w, m, o = {}) {
    const n = m.labels.length, L = 92, R = 44, rowH = o.rowH || 46, B = 20, h = m.series.length * rowH + B;
    const max = Math.max(1, ...m.series.flatMap((s) => s.values));
    const label = `${o.title || "Per minute"}: ` + m.series.map((s) => `${s.name} peak ${fmt(Math.max(0, ...s.values))}`).join(", ");
    const s = svg(box, w, h, label);
    const total = m.series.reduce((a, x) => a + x.values.reduce((p, q) => p + q, 0), 0);
    if (!total || n < 2) { empty(s, w, h, o.note || "No data yet"); return; }
    const x = (i) => L + (i * (w - L - R)) / (n - 1);
    m.series.forEach((ser, k) => {
      const y0 = k * rowH + rowH - 6, y = (v) => y0 - ((rowH - 14) * v) / max;
      el("line", { class: "viz-axis", x1: L, x2: w - R, y1: y0, y2: y0 }, s);
      el("text", { x: L - 10, y: y0 - (rowH - 14) / 2 + 2, "text-anchor": "end", "dominant-baseline": "middle", class: "viz-label" }, s, ser.name);
      const pts = ser.values.map((v, i) => `${x(i).toFixed(1)} ${y(v).toFixed(1)}`);
      const g = el("g", { class: "viz-marks viz-l" }, s);
      el("path", { d: `M${pts.join("L")}L${x(n - 1)} ${y0}L${x(0)} ${y0}Z`, class: "viz-area" }, g);
      el("path", { d: `M${pts.join("L")}`, class: "viz-line" }, g);
      let hi = 0;
      ser.values.forEach((v, i) => { if (v > ser.values[hi]) hi = i; });
      el("circle", { cx: x(hi), cy: y(ser.values[hi]), r: 3.5, class: "viz-dot" }, s);
      el("text", { x: w - R + 6, y: y0 - (rowH - 14) / 2 + 2, "dominant-baseline": "middle", class: "viz-value" }, s, fmt(ser.values[hi]));
    });
    [0, Math.floor((n - 1) / 2), n - 1].forEach((i) => el("text", { x: x(i), y: h - 5, "text-anchor": i === 0 ? "start" : i === n - 1 ? "end" : "middle", class: "viz-tick" }, s, m.labels[i]));
    if (o.interactive !== false) {                    // crosshair: every series at the minute under the pointer
      const cross = el("line", { class: "viz-cross", x1: L, x2: L, y1: 2, y2: h - B, opacity: 0 }, s);
      const hit = el("rect", { x: L, y: 0, width: w - L - R, height: h - B, class: "viz-hit" }, s);
      hit.addEventListener("pointermove", (e) => {
        const r = s.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * w;
        const i = Math.max(0, Math.min(n - 1, Math.round(((px - L) / (w - L - R)) * (n - 1))));
        cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("opacity", 1);
        showTip(e, m.series.map((q) => `${q.name} ${fmt(q.values[i])}`).join(" · "), `${m.labels[i]}${o.unit ? ", " + o.unit : ""}`);
      });
      hit.addEventListener("pointerleave", () => { cross.setAttribute("opacity", 0); hideTip(); });
    }
    animate(box, s);
  }

  // ------------------------------------------------------------------ donut (<= 5 parts), named beside
  function drawDonut(box, w, parts, o = {}) {
    const total = parts.reduce((a, p) => a + (+p.value || 0), 0), D = Math.min(132, Math.max(96, w * 0.36)), rO = D / 2, rI = rO - 15;
    const h = Math.max(D + 8, parts.length * 34 + 8);
    const label = `${o.title || "Share"}: ` + parts.map((p) => `${p.label} ${fmt(p.value)}${total ? ` (${Math.round((100 * p.value) / total)}%)` : ""}`).join(", ");
    const s = svg(box, w, h, label);
    const cx = rO + 4, cy = h / 2;
    if (!total) {
      el("circle", { cx, cy, r: (rO + rI) / 2, class: "viz-track-ring", "stroke-width": rO - rI }, s);
      el("text", { x: cx, y: cy + 4, "text-anchor": "middle", class: "viz-note" }, s, o.note || "None yet");
    } else {
      const g = el("g", { class: "viz-marks viz-d" }, s);
      let a = -Math.PI / 2;
      parts.forEach((p) => {
        const v = +p.value || 0;
        if (!v) return;
        const da = (v / total) * Math.PI * 2, a1 = a + da, big = da > Math.PI ? 1 : 0;
        const P = (r, t) => `${(cx + r * Math.cos(t)).toFixed(2)} ${(cy + r * Math.sin(t)).toFixed(2)}`;
        const d = da >= Math.PI * 2 - 1e-6
          ? `M${P(rO, 0)}A${rO} ${rO} 0 1 1 ${P(rO, Math.PI)}A${rO} ${rO} 0 1 1 ${P(rO, 0)}M${P(rI, 0)}A${rI} ${rI} 0 1 0 ${P(rI, Math.PI)}A${rI} ${rI} 0 1 0 ${P(rI, 0)}Z`
          : `M${P(rO, a)}A${rO} ${rO} 0 ${big} 1 ${P(rO, a1)}L${P(rI, a1)}A${rI} ${rI} 0 ${big} 0 ${P(rI, a)}Z`;
        const path = el("path", { d, style: `fill:${p.colour}`, class: "viz-slice", "fill-rule": "evenodd" }, g);
        hover(path, o, `${fmt(v)} (${Math.round((100 * v) / total)}%)`, p.label, null);
        a = a1;
      });
      el("text", { x: cx, y: cy - 1, "text-anchor": "middle", class: "viz-centre" }, s, compact(total));
      el("text", { x: cx, y: cy + 15, "text-anchor": "middle", class: "viz-tick" }, s, o.unit || "");
    }
    // names, amounts and shares beside the ring (direct labels: no colour matching needed)
    const lx = cx + rO + 18, top = cy - (parts.length * 34) / 2 + 17;
    parts.forEach((p, i) => {
      const y = top + i * 34;
      el("rect", { x: lx, y: y - 12, width: 10, height: 10, rx: 2, style: `fill:${p.colour}`, class: "viz-key" }, s);
      el("text", { x: lx + 16, y: y - 3, class: "viz-label" }, s, p.label);
      el("text", { x: lx + 16, y: y + 12, class: "viz-value" }, s,
         `${fmt(p.value)}${total ? `  ·  ${Math.round((100 * (+p.value || 0)) / total)}%` : ""}`);
    });
    animate(box, s);
  }

  // ------------------------------------------------------------------ meter list: name, bar, share
  function drawMeters(box, w, rows, o = {}) {
    const rowH = 40, h = rows.length * rowH + 4;
    const label = `${o.title || "Shares"}: ` + rows.map((r) => `${r.label} ${r.max ? Math.round((100 * r.value) / r.max) : 0}%`).join(", ");
    const s = svg(box, w, Math.max(h, 60), label);
    if (!rows.length) { empty(s, w, 90, o.note || "Nothing yet"); return; }
    const tracks = el("g", {}, s), g = el("g", { class: "viz-marks viz-h" }, s);
    rows.forEach((r, i) => {
      const y = 4 + i * rowH, share = r.max ? r.value / r.max : 0, span = w - 52;
      el("text", { x: 0, y: y + 11, class: "viz-label" }, s, r.label);
      if (r.sub) el("text", { x: w - 52, y: y + 11, "text-anchor": "end", class: "viz-tick" }, s, r.sub);
      el("text", { x: w, y: y + 27, "text-anchor": "end", class: "viz-value" }, s, `${Math.round(share * 100)}%`);
      el("rect", { x: 0, y: y + 19, width: span, height: 10, rx: 5, class: "viz-track" }, tracks);
      if (share > 0) el("path", { d: hbar(0, y + 19, Math.max(4, share * span), 10, 5), class: "viz-fill" }, g);
      const hit = el("rect", { x: 0, y, width: w, height: rowH, class: "viz-hit" }, s);
      hover(hit, o, `${Math.round(share * 100)}%  (${fmt(r.value)} of ${fmt(r.max)})`, r.label, null);
    });
    animate(box, s);
  }

  // ------------------------------------------------------------------ heat strip: rows x hours, one hue, light -> dark
  function drawHeat(box, w, grid, o = {}) {
    const cols = grid[0] ? grid[0].length : 24, L = 34, cellH = 15, gap = 2, B = 44, h = grid.length * (cellH + gap) + B;
    const cw = (w - L - 4) / cols, max = Math.max(0, ...grid.flat());
    const s = svg(box, w, h, `${o.title || "Heat"}: no cases yet`);      // the label is set below, once the busiest cell is known
    let best = null;
    grid.forEach((row, ri) => {
      el("text", { x: L - 6, y: ri * (cellH + gap) + cellH - 3, "text-anchor": "end", class: "viz-tick" }, s, o.rows[ri]);
      row.forEach((v, ci) => {
        const step = !max || !v ? 0 : Math.min(4, 1 + Math.floor((v / max) * 3.999));
        const c = el("rect", { x: L + ci * cw + gap / 2, y: ri * (cellH + gap), width: Math.max(1, cw - gap), height: cellH, rx: 2, class: `viz-heat s${step}` }, s);
        hover(c, o, `${fmt(v)} case${v === 1 ? "" : "s"}`, `${o.rows[ri]} ${String(ci).padStart(2, "0")}:00–${String(ci + 1).padStart(2, "0")}:00`, null);
        if (v && (!best || v > best.v)) best = { v, ri, ci };
      });
    });
    [0, 6, 12, 18].forEach((hh) => el("text", { x: L + hh * cw + gap / 2, y: h - B + 13, "text-anchor": "start", class: "viz-tick" }, s, `${String(hh).padStart(2, "0")}:00`));
    // scale: fewer -> more (the steps used)
    const ly = h - 9;
    el("text", { x: L, y: ly, class: "viz-tick" }, s, "fewer");
    for (let k = 0; k <= 4; k++) el("rect", { x: L + 40 + k * 16, y: ly - 9, width: 14, height: 10, rx: 2, class: `viz-heat s${k}` }, s);
    el("text", { x: L + 40 + 5 * 16 + 4, y: ly, class: "viz-tick" }, s, "more");
    if (!max) el("text", { x: w - 4, y: ly, "text-anchor": "end", class: "viz-note" }, s, o.note || "No cases yet");
    else if (best) el("text", { x: w - 4, y: ly, "text-anchor": "end", class: "viz-tick" }, s,
                      `busiest: ${o.rows[best.ri]} ${String(best.ci).padStart(2, "0")}:00 (${fmt(best.v)})`);
    s.setAttribute("aria-label", `${o.title || "Heat"}: ` + (best ? `busiest ${o.rows[best.ri]} ${String(best.ci).padStart(2, "0")}:00 with ${best.v}` : "no cases yet"));
    animate(box, s);
  }

  // ------------------------------------------------------------------ headline tiles: a sparkline, mini columns
  function drawSpark(box, w, values, o = {}) {
    const h = o.height || Math.max(44, Math.min(110, box.clientHeight || 44)), n = values.length, max = Math.max(1, ...values);
    const s = svg(box, w, h, `${o.title || "Trend"}: ` + (n ? `from ${fmt(values[0])} to ${fmt(values[n - 1])}, peak ${fmt(Math.max(...values))}` : "no data"));
    el("line", { class: "viz-axis", x1: 0, x2: w, y1: h - 1, y2: h - 1 }, s);
    if (!values.some((v) => v)) { el("text", { x: 0, y: h - 8, class: "viz-note" }, s, o.note || "No cases yet"); return; }
    const x = (i) => (n < 2 ? w / 2 : (i * (w - 6)) / (n - 1) + 3), y = (v) => h - 3 - ((h - 8) * v) / max;
    const pts = values.map((v, i) => `${x(i).toFixed(1)} ${y(v).toFixed(1)}`);
    const g = el("g", { class: "viz-marks viz-l" }, s);
    el("path", { d: `M${pts.join("L")}L${x(n - 1)} ${h - 1}L${x(0)} ${h - 1}Z`, class: "viz-area" }, g);
    el("path", { d: `M${pts.join("L")}`, class: "viz-line" }, g);
    el("circle", { cx: x(n - 1), cy: y(values[n - 1]), r: 3.5, class: "viz-dot" }, s);
    animate(box, s);
  }
  function drawMini(box, w, rows, o = {}) {
    const h = o.height || Math.max(54, Math.min(110, box.clientHeight || 54)), n = rows.length, max = o.max || Math.max(1, ...rows.map((r) => r.value)), slot = w / Math.max(1, n), t = Math.min(26, slot - 10);
    const s = svg(box, w, h, `${o.title || "Values"}: ` + rows.map((r) => `${r.label} ${fmt(r.value)}${o.unit || ""}`).join(", "));
    el("line", { class: "viz-axis", x1: 0, x2: w, y1: h - 14, y2: h - 14 }, s);
    const g = el("g", { class: "viz-marks viz-v" }, s);
    rows.forEach((r, i) => {
      const x = i * slot + (slot - t) / 2, bh = ((h - 30) * r.value) / max;
      if (r.value > 0) el("path", { d: vbar(x, h - 14, bh, t, 3), class: "viz-fill" }, g);
      el("text", { x: x + t / 2, y: h - 14 - bh - 3, "text-anchor": "middle", class: "viz-value small" }, s, `${fmt(r.value)}${o.unit || ""}`);
      el("text", { x: x + t / 2, y: h - 2, "text-anchor": "middle", class: "viz-tick" }, s, r.label);
    });
    animate(box, s);
  }

  window.Viz = { bars: mount(drawBars), columns: mount(drawColumns), hist: mount(drawHist), multiples: mount(drawMultiples),
                 donut: mount(drawDonut), meters: mount(drawMeters), heat: mount(drawHeat), spark: mount(drawSpark),
                 mini: mount(drawMini), fmt, hideTip };
})();
