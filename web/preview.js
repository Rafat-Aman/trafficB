/* What a signed-out visitor sees behind the sign-in card: the control room's dense overview, drawn from MADE-UP data
   and blurred, so they get the idea without seeing anything real.

   Rules (tests/test_public_shell.py checks them on this file):
     - nothing here asks the server for anything: every number, name and plate is generated below;
     - nothing real: plates are "DEMO-XX" plates (no city, no real series letter), cameras are "Sample camera A/B/C";
     - inert: the markup has no links, buttons, inputs or tab stops; the page puts it in a container marked
       aria-hidden="true" and inert, and blurs it.
   Used by app.js pageDashboardVisitor. */
(() => {
  "use strict";
  // a fixed seed: the same made-up picture every time (nothing to read into it)
  let seed = 0x5eed;
  const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t ^= t + Math.imul(t ^ (t >>> 7), 61 | t); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const pick = (a) => a[Math.floor(rnd() * a.length)];
  const int = (a, b) => a + Math.floor(rnd() * (b - a + 1));
  const fmt = (n) => n.toLocaleString("en-GB");
  const plate = () => `DEMO-XX ${String(int(10, 99))}-${String(int(1000, 9999))}`;   // obviously not a real plate
  const CAMS = ["Sample camera A", "Sample camera B", "Sample camera C"];
  const RULES = [["V1", "Bus stopping"], ["V2", "Speeding"], ["V3", "Kerb parking"], ["V4", "Wrong side"], ["V5", "Solid line"],
                 ["V6", "No helmet"], ["V7", "Lane blocking"], ["V8", "Banned vehicle"], ["V9", "Bus lane"]];

  function tile(label, value, sub) {
    return `<div class="stat"><span class="stat-label">${label}</span><b class="stat-val">${value}</b>${sub ? `<span class="stat-sub">${sub}</span>` : ""}</div>`;
  }

  // the numbers column beside the map
  function stats() {
    seed = 0x5eed;
    const veh = int(3000, 4200), fol = Math.round(veh * 0.6);
    return `<div class="stat-group"><div class="stat-head"><h2>Corridor</h2><span class="muted small">${CAMS.join(" → ")} · sample day</span></div>
      <div class="stat-grid">
        ${tile("Vehicles tracked", fmt(veh), `${fmt(veh * 2)} sightings at 3 cameras`)}
        ${tile("Followed across cameras", fmt(fol), `${fmt(Math.round(fol * 0.4))} at all 3`)}
        ${tile("Camera A → Camera B", `${int(30, 45)}<small>s</small>`, `median ${int(38, 52)}.${int(0, 9)} km/h`)}
        ${tile("Camera B → Camera C", `${int(22, 35)}<small>s</small>`, `median ${int(38, 52)}.${int(0, 9)} km/h`)}
        ${tile("Plates read", fmt(Math.round(veh * 0.45)), "45% of the vehicles")}
        ${tile("Most seen", "Car", "Car · Motorbike · CNG")}
      </div></div>
      <div class="stat-group"><div class="stat-head"><h2>Enforcement</h2><span class="muted small">sample data</span></div>
      <div class="stat-grid">
        ${tile("Waiting for review", String(int(12, 40)), "cases")}
        ${tile("Detected, last 24 h", String(int(40, 90)), "cases")}
        ${tile("Confirmed by police", `${int(80, 94)}%`, `${int(150, 400)} reviewed`)}
        ${tile("Open disputes", String(int(2, 8)), "")}
        ${tile("Cameras running", `${int(2, 3)}<small>/ 3</small>`, "")}
        ${tile("Plates on cases", `${int(25, 36)}<small>/ 40</small>`, "read, latest cases")}
      </div></div>`;
  }

  // a line chart as plain SVG (no hover handlers: nothing here reacts)
  function line(values, w = 520, h = 170) {
    const max = Math.max(...values) * 1.15, n = values.length;
    const x = (i) => 30 + (i * (w - 40)) / (n - 1), y = (v) => 10 + (h - 36) * (1 - v / max);
    const d = values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");
    const grid = [0, 1, 2, 3].map((k) => `<line x1="30" x2="${w - 10}" y1="${(10 + (h - 36) * k / 3).toFixed(1)}" y2="${(10 + (h - 36) * k / 3).toFixed(1)}"/>`).join("");
    return `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true" focusable="false"><g class="grid">${grid}</g>
      <path d="${d} L${x(n - 1).toFixed(1)} ${h - 26} L30 ${h - 26} Z" fill="var(--lime)" fill-opacity="0.18"/>
      <path class="ln" fill="none" d="${d}"/></svg>`;
  }

  // the dense overview: camera panel, tabs, insight cards, the latest case and its trail, the rules
  function dashboard() {
    seed = 0xfeed;
    const hours = Array.from({ length: 24 }, (_, h) => Math.max(0, Math.round(4 + 6 * Math.sin((h - 6) / 3.8) + rnd() * 4)));
    const speeds = Array.from({ length: 30 }, () => 28 + rnd() * 22);
    const caseNo = int(1200, 1900);
    const pill = (cls, t) => `<span class="pill ${cls}">${t}</span>`;
    const trail = [["Detected by camera", "good", "Done"], ["Number plate", "good", "Read"], ["AI check", "good", "Likely real"],
                   ["Police review", "warn", "Waiting"], ["Citation", "idle", "Not yet"], ["Fine payment", "idle", "–"]];
    return `<div class="dash">
      <div class="place">
        <div class="place-head"><div class="cam-pick static"><b>${CAMS[0]}</b></div>
          <div class="place-sub">${pill("good", '<span class="dot"></span>Running')}<span class="muted small">sample</span></div></div>
        <div class="place-facts"><div><div class="muted small">Location</div><b>Sample road</b></div><div><div class="muted small">Source</div><b>Live camera</b></div></div>
        <div class="preview-video"><span>${CAMS[0]}</span></div>
        <div class="place-act"><span class="btn small">Stop</span><span class="btn small">Zones</span></div>
      </div>
      <div class="dash-main">
        <div class="dash-bar"><div class="dash-tabs"><span class="on">Overview</span><span>Live cameras</span><span>Alerts</span></div>
          <span class="spacer"></span><span class="btn">Review queue</span></div>
        <div class="sec-head"><h2>Traffic insights</h2></div>
        <div class="ins-grid">
          <div class="ins-card"><div class="ins-head"><span class="ins-title">Violations by hour</span></div>
            <div class="ins-num"><div class="big"><b>${hours.reduce((a, b) => a + b, 0)}</b><span>cases</span></div></div>
            <div class="chart-box">${line(hours)}</div></div>
          <div class="ins-card"><div class="ins-head"><span class="ins-title">Road speed</span></div>
            <div class="ins-num"><div class="big"><b>${Math.round(speeds[speeds.length - 1])}</b><span>km/h</span></div></div>
            <div class="chart-box">${line(speeds)}</div></div>
          <div class="ins-card"><div class="ins-head"><span class="ins-title">Latest case</span><span class="spacer"></span><span class="muted small">Case ${caseNo}</span></div>
            <div class="case-title"><h3>${pick(["Kerb parking", "Wrong side", "Solid line crossed"])}</h3></div>
            <div class="case-body"><div class="case-left"><div class="preview-shot"></div>
              <p class="case-sum">A sample vehicle in a sample place. Nothing here is real.</p></div>
              <dl class="facts"><div><dt>Vehicle</dt><dd>Car</dd></div><div><dt>Plate</dt><dd><span class="plate-chip">${plate()}</span></dd></div>
                <div><dt>Camera</dt><dd>${CAMS[1]}</dd></div><div><dt>Seen</dt><dd>sample time</dd></div></dl></div></div>
          <div class="ins-card"><div class="ins-head"><span class="ins-title">Case trail</span></div>
            <ol class="trail">${trail.map(([n, c, t]) => `<li class="${c}"><span class="trail-name">${n}</span>${pill(c, t)}</li>`).join("")}</ol></div>
        </div>
        <div class="sec-head"><h2>By rule</h2></div>
        <div class="vtypes">${RULES.map(([code, name]) => `<div class="vtype"><div class="vt-head"><span class="code" data-v="${code}">${code}</span>
          <span class="vt-name">${name}</span></div><div class="vt-num"><b>${int(0, 60)}</b><span class="muted small"> total</span></div></div>`).join("")}</div>
        <div class="card feed-card"><div class="card-head"><h2>Live alerts</h2></div>
          ${[0, 1, 2].map(() => `<div class="feed-item"><div class="preview-thumb"></div><div class="feed-body"><div class="t">${pick(RULES)[1]}</div>
            <div class="m">Car · <span class="plate-chip">${plate()}</span> · ${pick(CAMS)}</div></div></div>`).join("")}</div>
      </div></div>`;
  }

  window.Preview = { stats, dashboard, plate };
})();
