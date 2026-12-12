/* Control-room overview helper (used by app.js pageDashboard): a line chart with its average, highest and lowest
   points. Text from the server goes in through textContent. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  function el(name, attrs, parent) {
    const n = document.createElementNS(NS, name);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function niceMax(v) {
    if (v <= 4) return 4;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }

  let tip = null;
  function showTip(evt, head, line) {
    if (!tip) { tip = document.createElement("div"); tip.className = "chart-tip"; document.body.appendChild(tip); }
    const b = document.createElement("b"), s = document.createElement("span");
    b.textContent = head; s.textContent = line;
    tip.replaceChildren(b, s);
    tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 170, evt.clientX + 14) + "px";
    tip.style.top = evt.clientY - 12 + "px";
  }
  const hideTip = () => { if (tip) tip.style.display = "none"; };

  /* lineChart(box, { values: [number|null], labels: [string], average: [number] (optional), unit: "cases",
                     xTicks: [index...], describe: (i, v) => "text for the tooltip" })
     Draws a filled line, a dashed average line, and marks the highest (amber) and lowest (blue) point. */
  function lineChart(box, o) {
    const W = 520, H = 190, L = 30, R = 8, T = 10, B = 26;
    const vals = o.values, n = vals.length;
    box.replaceChildren();
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.label || "" }, box);
    const real = vals.filter((v) => v !== null && v !== undefined);
    const top = niceMax(Math.max(1, ...real, ...(o.average || [0])));
    const x = (i) => L + (n <= 1 ? 0 : (i * (W - L - R)) / (n - 1));
    const y = (v) => T + (H - T - B) * (1 - v / top);
    const g = el("g", { class: "grid" }, svg);
    for (let k = 0; k <= 4; k++) {
      const v = (top * k) / 4, yy = y(v);
      el("line", { x1: L, x2: W - R, y1: yy, y2: yy }, g);
      const t = el("text", { x: L - 8, y: yy + 4, "text-anchor": "end" }, svg);
      t.textContent = Number.isInteger(v) ? v : v.toFixed(1);
    }
    (o.xTicks || []).forEach((i) => {
      const t = el("text", { x: x(i), y: H - 6, "text-anchor": i === 0 ? "start" : i === n - 1 ? "end" : "middle" }, svg);
      t.textContent = o.labels[i];
    });
    const pts = vals.map((v, i) => (v === null || v === undefined ? null : [x(i), y(v)]));
    // runs of consecutive known points (a gap where the camera was not measuring)
    const runs = [];
    let cur = [];
    pts.forEach((p) => { if (p) cur.push(p); else if (cur.length) { runs.push(cur); cur = []; } });
    if (cur.length) runs.push(cur);
    const base = y(0);
    const defs = el("defs", {}, svg);
    const gid = "lg" + Math.random().toString(36).slice(2, 8);
    const grad = el("linearGradient", { id: gid, x1: 0, x2: 0, y1: 0, y2: 1 }, defs);
    el("stop", { offset: "0", "stop-color": "var(--lime)", "stop-opacity": "0.32" }, grad);
    el("stop", { offset: "1", "stop-color": "var(--lime)", "stop-opacity": "0.02" }, grad);
    runs.forEach((r) => {
      const d = r.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
      if (r.length > 1) el("path", { d: `${d} L${r[r.length - 1][0].toFixed(1)} ${base} L${r[0][0].toFixed(1)} ${base} Z`, fill: `url(#${gid})` }, svg);
      el("path", { d, class: "ln", fill: "none" }, svg);
    });
    if (o.average && o.average.length === n) {
      const d = o.average.map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1)).join(" ");
      el("path", { d, class: "avg", fill: "none" }, svg);
    }
    if (real.length > 1) {
      let hi = -1, lo = -1;
      vals.forEach((v, i) => {
        if (v === null || v === undefined) return;
        if (hi < 0 || v > vals[hi]) hi = i;
        if (lo < 0 || v < vals[lo]) lo = i;
      });
      if (vals[hi] !== vals[lo]) {
        el("circle", { cx: x(lo), cy: y(vals[lo]), r: 4, class: "mk-min" }, svg);
        el("circle", { cx: x(hi), cy: y(vals[hi]), r: 4, class: "mk-max" }, svg);
      }
    }
    // hover: the nearest point
    const cursor = el("line", { class: "cursor", y1: T, y2: base, x1: L, x2: L, opacity: 0 }, svg);
    const hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * W;
      const i = Math.max(0, Math.min(n - 1, Math.round(((px - L) / (W - L - R)) * (n - 1))));
      cursor.setAttribute("x1", x(i)); cursor.setAttribute("x2", x(i)); cursor.setAttribute("opacity", 1);
      const v = vals[i];
      showTip(e, o.labels[i], o.describe ? o.describe(i, v) : String(v ?? "no data"));
    });
    hit.addEventListener("mouseleave", () => { hideTip(); cursor.setAttribute("opacity", 0); });
  }

  window.Dash = { lineChart };
})();
