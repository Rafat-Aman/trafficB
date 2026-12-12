/* The control room's charts, laid out from one data object shaped like GET /api/dashboard (surveillance/api_dashboard.py):
   four headline numbers, each with a small chart, beside the map; then the corridor, enforcement, time and system
   charts. The real dashboard draws the server's answer; the visitor's blurred sample (preview.js) draws made-up data
   of the same shape with { interactive: false }, so the two look alike.

   DashCharts.headline(box, data, opts)   the four headline tiles
   DashCharts.sections(box, data, opts)   the chart cards
   Every card can switch to a table of the same numbers (not in the sample). Text goes in through textContent. */
(() => {
  "use strict";
  const V = () => window.Viz;
  const fmt = (n) => (n === null || n === undefined ? "–" : Number(n).toLocaleString("en-GB", { maximumFractionDigits: 1 }));
  const pct = (a, b) => (b ? Math.round((100 * a) / b) : 0);
  function node(tag, cls, text) { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; }
  const ago = (t) => {
    if (!t) return null;
    const s = Math.max(0, Date.now() / 1000 - t);
    return s < 90 ? "just now" : s < 5400 ? `${Math.round(s / 60)} min ago` : s < 172800 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} days ago`;
  };
  const dhaka = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Dhaka", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false });
  const GPU = { uploaded: "Uploaded", queued: "Queued", running: "Running", importing: "Importing", reviewing: "AI review",
                done: "Done", failed: "Failed", cancelled: "Cancelled" };

  // ---- a card: title, one short note, the chart; and (interactive) a button that swaps in a table of the numbers
  function card(parent, title, note, table, opts, cls = "") {
    const c = node("article", "vcard" + (cls ? " " + cls : ""));
    const head = node("header", "vcard-head");
    head.append(node("h3", "", title));
    if (note) head.append(node("span", "vcard-note", note));
    const body = node("div", "vcard-body");
    if (table && opts.interactive !== false) {
      const b = node("button", "vcard-table-btn", "Table");
      b.type = "button";
      b.setAttribute("aria-pressed", "false");
      const tbl = node("div", "vcard-table hidden");
      const t = node("table", "kv wide");
      const tr = node("tr");
      table.head.forEach((h) => tr.append(node("th", "", h)));
      t.append(tr);
      table.rows.forEach((r) => { const row = node("tr"); r.forEach((x) => row.append(node("td", "", fmtCell(x)))); t.append(row); });
      tbl.append(t);
      b.addEventListener("click", () => {
        const on = tbl.classList.toggle("hidden") === false;
        body.classList.toggle("hidden", on);
        b.textContent = on ? "Chart" : "Table";
        b.setAttribute("aria-pressed", String(on));
      });
      head.append(b);
      c.append(head, body, tbl);
    } else c.append(head, body);
    parent.append(c);
    return body;
  }
  const fmtCell = (x) => (typeof x === "number" ? fmt(x) : String(x ?? ""));
  function section(parent, title, sub) {
    const s = node("section", "vsec");
    const h = node("div", "sec-head");
    h.append(node("h2", "", title));
    if (sub) h.append(node("span", "muted small", sub));
    const grid = node("div", "vgrid");
    s.append(h, grid);
    parent.append(s);
    return grid;
  }

  // ---------------------------------------------------------------- headline: four numbers, each with a small chart
  function headline(box, d, opts = {}) {
    box.replaceChildren();
    const c = d.corridor || {}, e = d.enforcement || {};
    const tile = (label, value, sub, draw, emptyNote) => {
      const t = node("div", "hl");
      t.append(node("span", "hl-label", label));
      if (value === null) t.append(node("span", "hl-empty", emptyNote));
      else t.append(node("b", "hl-val", value));
      const chart = node("div", "hl-chart");
      t.append(chart);
      if (sub) t.append(node("span", "hl-sub", sub));
      box.append(t);
      if (draw) draw(chart);
    };
    if (c.available) {
      const total = c.per_minute.labels.map((_, i) => c.per_minute.series.reduce((a, s) => a + (s.values[i] || 0), 0));
      tile("Vehicles tracked", fmt(c.vehicles), `per minute, ${c.per_minute.labels[0]}–${c.per_minute.labels[c.per_minute.labels.length - 1]} · ${fmt(c.sightings)} sightings at ${c.cameras.length} footbridges`,
           (el) => V().spark(el, total, { title: "Vehicles per minute, all cameras", interactive: opts.interactive }));
      const legs = (c.legs || []).map((j) => `${j.from_name} → ${j.to_name} ${Math.round(j.travel_s)} s`).join(", ");
      tile("Median speed between footbridges", c.speed.median !== null ? `${fmt(c.speed.median)} km/h` : null, `spread 0–80 km/h · ${legs}`,
           (el) => V().spark(el, c.speed.counts, { title: "Spread of speeds, 0 to 80 km/h", interactive: opts.interactive }), "No journeys yet");
    } else {
      tile("Vehicles tracked", null, "The corridor's 3D data is not on this server yet.", null, "No corridor data");
      tile("Median speed between footbridges", null, "", null, "No journeys yet");
    }
    const days = (e.per_day || []).map((x) => x.n);
    tile("Waiting for review", e.total ? fmt((e.by_status || []).find((s) => s.key === "pending").n) : null,
         e.total ? `cases per day, last 30 days · ${fmt(e.detected_24h)} found in 24 h · ${fmt((e.disputes || {}).open)} open disputes` : "Cases appear here as cameras and videos find them.",
         (el) => V().spark(el, days, { title: "Cases per day, last 30 days", note: "No cases yet", interactive: opts.interactive }), "No cases yet");
    const pb = c.plates_by_camera || [];
    tile("Plates read", c.available ? `${pct(c.plates, c.vehicles)}%` : null,
         c.available ? `${pb.length ? "read at each camera · " : ""}${fmt(c.plates)} of ${fmt(c.vehicles)} vehicles` : "",
         pb.length ? (el) => V().mini(el, pb.map((p) => ({ label: p.name, value: pct(p.read, p.sightings) })), { unit: "%", max: 100, title: "Plates read at each camera", interactive: opts.interactive }) : null,
         "No corridor data");
  }

  // ---------------------------------------------------------------- the chart sections
  function sections(box, d, opts = {}) {
    box.replaceChildren();
    const o = { interactive: opts.interactive };
    const c = d.corridor || {}, e = d.enforcement || {}, t = d.time || {}, sys = d.system || {};

    // corridor
    if (c.available) {
      const span = `${c.per_minute.labels[0]}–${c.per_minute.labels[c.per_minute.labels.length - 1]}`;
      const g = section(box, "Corridor", `${c.cameras.map((x) => x.name).join(" → ")} · ${span}`);
      let best = null;
      c.per_minute.series.forEach((s) => s.values.forEach((v, i) => { if (!best || v > best.v) best = { v, s: s.name, i }; }));
      V().multiples(card(g, "Vehicles per minute at each camera", best ? `busiest: ${best.s} ${c.per_minute.labels[best.i]}, ${best.v}` : "",
                         { head: ["Minute", ...c.per_minute.series.map((s) => s.name)], rows: c.per_minute.labels.map((l, i) => [l, ...c.per_minute.series.map((s) => s.values[i])]) }, o, "wide"),
                    c.per_minute, { ...o, unit: "vehicles per minute", title: "Vehicles per minute at each camera" });
      const seen = [1, 2, 3].map((k) => ({ label: k === 3 ? "All three cameras" : `${k} camera${k > 1 ? "s" : ""}`, value: c.seen_by[String(k)] || 0, colour: `var(--viz-ord-${k})` }));
      V().donut(card(g, "Seen by how many cameras", `${fmt(c.followed)} followed across cameras`,
                     { head: ["Seen by", "Vehicles"], rows: seen.map((p) => [p.label, p.value]) }, o),
                seen, { ...o, unit: "vehicles", title: "Vehicles by how many cameras saw them" });
      const pb = c.plates_by_camera || [];
      V().meters(card(g, "Plates read at each camera", pb.length ? "share of the vehicles it saw" : "",
                      { head: ["Camera", "Read", "Vehicles seen"], rows: pb.map((p) => [p.name, p.read, p.sightings]) }, o),
                 pb.map((p) => ({ label: p.name, value: p.read, max: p.sightings, sub: `${fmt(p.read)} of ${fmt(p.sightings)}` })),
                 { ...o, title: "Plates read at each camera", note: "Import the corridor's results (Passed vehicles)" });
      const jt = card(g, "Journey time between footbridges", "median marked", { head: ["Leg", "Vehicles", "Median s", "Median km/h"],
                      rows: (c.legs || []).map((j) => [`${j.from_name} → ${j.to_name}`, j.vehicles, j.travel_s, j.kmh]) }, o);
      (c.legs || []).forEach((j) => {
        jt.append(node("div", "vleg", `${j.from_name} → ${j.to_name} · ${fmt(j.vehicles)} vehicles`));
        const b = node("div", "vleg-chart"); jt.append(b);
        V().hist(b, j.travel_hist, { ...o, unit: "s", height: 100, tickEvery: 4, title: `Journey times ${j.from_name} to ${j.to_name}`,
                                     marks: [{ value: j.travel_s, label: `median ${Math.round(j.travel_s)} s` }] });
      });
      V().hist(card(g, "Speed between footbridges", `${fmt(c.speed.n)} journeys`, { head: ["km/h", "Journeys"],
                    rows: c.speed.counts.map((n, i) => [`${i * c.speed.step}–${(i + 1) * c.speed.step}`, n]) }, o),
               c.speed, { ...o, unit: "km/h", height: 190, title: "Speeds between footbridges",
                          marks: [{ value: c.speed.median, label: `median ${fmt(c.speed.median)}` }, { value: c.speed.limit, label: `limit ${c.speed.limit}` }] });
      V().bars(card(g, "Vehicle classes", `${fmt(c.vehicles)} vehicles`, { head: ["Class", "Vehicles"], rows: c.classes.map((x) => [x.label, x.n]) }, o),
               c.classes.map((x) => ({ label: x.label, value: x.n })), { ...o, title: "Vehicle classes in the corridor" });
      const sbc = c.speed_by_class || [];
      V().bars(card(g, "Median speed by class", "between footbridges", { head: ["Class", "Median km/h", "Journeys"], rows: sbc.map((x) => [x.label, x.kmh, x.n]) }, o),
               sbc.map((x) => ({ label: x.label, value: x.kmh, tip: `${x.label}, ${fmt(x.n)} journeys` })), { ...o, unit: " km/h", title: "Median speed by class" });
    }

    // enforcement
    const g2 = section(box, "Enforcement", e.total ? `${fmt(e.total)} cases in all` : "no cases yet");
    const LINK = { pending: "#/review", disputed: "#/disputes" };
    V().bars(card(g2, "Cases by status", "a paid case is also confirmed", { head: ["Status", "Cases"], rows: (e.by_status || []).map((s) => [s.label, s.n]) }, o),
             (e.by_status || []).map((s) => ({ label: s.label, value: s.n, href: LINK[s.key] })), { ...o, title: "Cases by status" });
    const codes = (e.by_code || []);
    V().bars(card(g2, "Violations by rule", "all time", { head: ["Rule", "Cases"], rows: codes.map((x) => [`${x.code} ${x.label}`, x.n]) }, o, "tall"),
             codes.map((x) => {
               const rn = opts.ruleNote ? opts.ruleNote(x.code) : null;
               return { label: `${x.code} ${x.label}${rn && rn.off ? " (off)" : ""}`, value: x.n, href: `#/review?code=${x.code}`,
                        muted: !x.n || (rn && rn.off), tip: rn ? `${x.code} ${x.label}: ${rn.text}` : `${x.code} ${x.label}` };
             }),
             { ...o, rowH: 22, title: "Violations by rule" });
    const w = e.wait || { labels: [], counts: [] };
    V().columns(card(g2, "Time to a decision", w.median_h !== null && w.median_h !== undefined ? `median ${w.median_h < 1 ? Math.round(w.median_h * 60) + " min" : fmt(w.median_h) + " h"}${w.pending ? ` · ${fmt(w.pending)} waiting, oldest ${fmt(Math.round(w.oldest_pending_h))} h` : ""}` : "",
                     { head: ["Waited", "Cases"], rows: w.labels.map((l, i) => [l, w.counts[i]]) }, o),
                w.labels.map((l, i) => ({ label: l, value: w.counts[i] })), { ...o, every: 1, height: 150, note: "No decisions yet", title: "How long cases waited for a decision" });
    const pd = e.per_day || [];
    const avg = pd.length ? pd.reduce((a, x) => a + x.n, 0) / pd.length : 0;
    const dayLabel = (iso) => new Date(iso + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" });
    V().columns(card(g2, "Cases per day, last 30 days", avg ? `average ${fmt(Math.round(avg * 10) / 10)} a day` : "",
                     { head: ["Day", "Cases"], rows: pd.map((x) => [x.day, x.n]) }, o, "wide"),
                pd.map((x, i) => ({ label: dayLabel(x.day), short: i % 5 === 0 || i === pd.length - 1 ? dayLabel(x.day) : "", value: x.n })),
                { ...o, every: 1, ref: avg ? { value: avg, label: `average ${fmt(Math.round(avg * 10) / 10)}` } : null, title: "Cases per day, last 30 days" });
    const ai = e.ai || {};
    const aiParts = [{ label: "Issued by the AI", value: ai.issued || 0, colour: "var(--viz-accent)" },
                     { label: "Sent to police (unsure)", value: ai.police || 0, colour: "var(--viz-grey)" },
                     { label: "AI: not a violation", value: ai.not_violation || 0, colour: "var(--viz-grey-2)" }];
    V().donut(card(g2, "AI review", "every case it did not issue goes to the police", { head: ["Outcome", "Cases"], rows: aiParts.map((p) => [p.label, p.value]) }, o),
              aiParts, { ...o, unit: "reviewed", note: "No AI reviews yet", title: "AI review outcome" });
    const ds = e.disputes || {};
    const dParts = [{ label: "Upheld", value: ds.upheld || 0, colour: "var(--viz-accent)" }, { label: "Accepted (withdrawn)", value: ds.accepted || 0, colour: "var(--viz-grey)" },
                    { label: "Open", value: ds.open || 0, colour: "var(--viz-grey-2)" }];
    if (ds.moot) dParts.push({ label: "No longer needed", value: ds.moot, colour: "var(--viz-grey-3)" });
    V().donut(card(g2, "Disputes", "decided by police; the AI only advises", { head: ["Outcome", "Disputes"], rows: dParts.map((p) => [p.label, p.value]) }, o),
              dParts, { ...o, unit: "disputes", note: "No disputes yet", title: "Dispute outcomes" });

    // time
    const g3 = section(box, "Time", "when the cases happened, on the camera's clock");
    const hrs = t.by_hour || [];
    let peak = 0;
    hrs.forEach((v, i) => { if (v > hrs[peak]) peak = i; });
    V().columns(card(g3, "Cases by hour of day", hrs.some((v) => v) ? `busiest: ${String(peak).padStart(2, "0")}:00` : "",
                     { head: ["Hour", "Cases"], rows: hrs.map((v, i) => [`${String(i).padStart(2, "0")}:00`, v]) }, o, "wide"),
                hrs.map((v, i) => ({ label: `${String(i).padStart(2, "0")}:00`, short: i % 3 === 0 ? `${String(i).padStart(2, "0")}:00` : "", value: v })),
                { ...o, every: 1, height: 160, title: "Cases by hour of day" });
    V().heat(card(g3, "Weekday by hour", "Saturday to Friday", { head: ["Day", ...Array.from({ length: 24 }, (_, i) => String(i).padStart(2, "0"))],
                  rows: (t.weekday_hour || []).map((r, i) => [t.weekdays[i], ...r]) }, o, "wide"),
             t.weekday_hour || [], { ...o, rows: t.weekdays || [], title: "Cases by weekday and hour" });

    // system
    const g4 = section(box, "System", "");
    const jobs = sys.gpu_jobs || [];
    V().bars(card(g4, "GPU jobs", jobs.length ? `${fmt(jobs.reduce((a, j) => a + j.n, 0))} in all` : "", { head: ["State", "Jobs"], rows: jobs.map((j) => [GPU[j.status] || j.status, j.n]) }, o),
             jobs.map((j) => ({ label: GPU[j.status] || j.status, value: j.n, grey: j.status !== "done" && j.status !== "running" })),
             { ...o, note: "No GPU jobs yet", title: "GPU jobs by state" });
    const cp = sys.copies || {};
    const list = card(g4, "Copies and backups", "Dhaka time", null, o);
    const ul = node("ul", "vstatus");
    [["Database copy", cp.database, 2], ["Data backup", cp.backup, 3], ["3D data pulled", cp.corridor, 8]].forEach(([name, at, lateH]) => {
      const li = node("li");
      const late = at && Date.now() / 1000 - at > lateH * 3600;
      const pill = node("span", "pill " + (!at ? "idle" : late ? "warn" : "good"), !at ? "Not set up here" : late ? "Late" : "OK");
      li.append(node("span", "vstatus-name", name), node("span", "vstatus-when", at ? `${ago(at)} · ${dhaka.format(new Date(at * 1000))}` : "never on this server"), pill);
      ul.append(li);
    });
    list.append(ul);
    const disk = sys.disk;
    const sto = card(g4, "Storage", disk ? `${(disk.free / 1e9).toFixed(1)} GB free` : "", disk ? { head: ["What", "GB"],
                     rows: [["Disk used", +(disk.used / 1e9).toFixed(1)], ["Disk size", +(disk.total / 1e9).toFixed(1)], ["Database", +((sys.database_bytes || 0) / 1e9).toFixed(3)]] } : null, o);
    V().meters(sto, disk ? [{ label: "Disk used", value: disk.used, max: disk.total, sub: `${(disk.used / 1e9).toFixed(1)} of ${(disk.total / 1e9).toFixed(1)} GB` }] : [],
               { ...o, title: "Disk used", note: "Disk space unknown" });
    const facts = node("div", "vfacts");
    const fact = (k, v) => { const sp = node("span", "", k + " "); sp.append(node("b", "", v)); facts.append(sp); };
    fact("Database", `${((sys.database_bytes || 0) / 1e6).toFixed(1)} MB`);
    if (disk) fact("Free", `${(disk.free / 1e9).toFixed(1)} GB`);
    sto.append(facts);
    const acc = sys.accounts || [];
    V().bars(card(g4, "Accounts", "active, by role", { head: ["Role", "Accounts"], rows: acc.map((a) => [a.label, a.n]) }, o),
             acc.map((a) => ({ label: a.label, value: a.n })), { ...o, note: "No accounts", title: "Accounts by role" });
  }

  window.DashCharts = { headline, sections };
})();
