/* What a signed-out visitor sees behind the sign-in card: the control room drawn from MADE-UP data and blurred, so
   they get the idea without seeing anything real. The charts are the real dashboard's (web/dashcharts.js), fed an
   invented object of the same shape as the server's answer, so the two look alike.

   Rules (tests/test_public_shell.py checks them on this file):
     - nothing here asks the server for anything: every number, name and plate is generated below;
     - nothing real: plates are "DEMO-XX" plates (no city, no real series letter), cameras are "Sample camera A/B/C";
     - inert: the markup has no links, buttons, inputs or tab stops, the charts are drawn with { interactive: false },
       and the page puts all of it in containers marked aria-hidden="true" and inert, and blurs them.
   Used by app.js pageDashboardVisitor: Preview.render(sideBox, mainBox). */
(() => {
  "use strict";
  // a fixed seed: the same made-up picture every time (nothing to read into it)
  let seed = 0x5eed;
  const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t ^= t + Math.imul(t ^ (t >>> 7), 61 | t); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const int = (a, b) => a + Math.floor(rnd() * (b - a + 1));
  const pick = (a) => a[Math.floor(rnd() * a.length)];
  const plate = () => `DEMO-XX ${String(int(10, 99))}-${String(int(1000, 9999))}`;   // obviously not a real plate
  const CAMS = [{ id: "a", name: "Sample camera A" }, { id: "b", name: "Sample camera B" }, { id: "c", name: "Sample camera C" }];
  const RULES = [["V1", "Bus stopping"], ["V2", "Speeding"], ["V3", "Kerb parking"], ["V4", "Wrong side"], ["V5", "Solid line"],
                 ["V6", "No helmet"], ["V7", "Lane blocking"], ["V8", "Banned vehicle"], ["V9", "Bus lane"], ["V10", "Erratic"],
                 ["V11", "Near-collision"], ["V12", "No indicator"], ["V13", "Prohibited turn"]];
  const bell = (n, centre, spread, total) => Array.from({ length: n }, (_, i) => Math.max(0, Math.round(total * Math.exp(-((i - centre) ** 2) / (2 * spread * spread)) + rnd() * 4)));

  // an invented answer, shaped like the server's dashboard answer (surveillance/api_dashboard.py)
  function data() {
    seed = 0x5eed;
    const minutes = Array.from({ length: 22 }, (_, i) => `08:${String(i).padStart(2, "0")}`);
    const series = CAMS.map((c) => { let v = int(60, 120); return { id: c.id, name: c.name, values: minutes.map(() => (v = Math.max(20, v + int(-25, 25)))) }; });
    const legs = [[0, 1], [1, 2]].map(([a, b]) => ({ from: CAMS[a].id, to: CAMS[b].id, from_name: CAMS[a].name, to_name: CAMS[b].name, adjacent: true,
      vehicles: int(600, 1500), travel_s: int(25, 40), kmh: 40 + int(0, 9) + 0.5, travel_hist: { step: 5, top: 120, counts: bell(24, int(5, 8), 2, 300) } }));
    const speed = { step: 5, top: 80, counts: bell(16, 9, 2.2, 420), median: 44.5, limit: 60, n: 2100 };
    const veh = int(3200, 3900);
    const today = new Date();
    const per_day = Array.from({ length: 30 }, (_, i) => {
      const d = new Date(today.getTime() - (29 - i) * 86400000);
      return { day: d.toISOString().slice(0, 10), n: int(3, 14) };
    });
    const hours = [1, 1, 0, 0, 1, 2, 5, 9, 14, 13, 10, 9, 9, 10, 11, 12, 13, 14, 11, 8, 5, 3, 2, 1].map((v) => v + int(0, 3));
    return {
      corridor: { available: true, cameras: CAMS, vehicles: veh, sightings: veh * 2, followed: Math.round(veh * 0.6),
                  seen_by: { 1: Math.round(veh * 0.4), 2: Math.round(veh * 0.33), 3: Math.round(veh * 0.27) }, links: veh, plates: Math.round(veh * 0.45),
                  per_minute: { labels: minutes, series }, legs, speed,
                  classes: [["Car", 900], ["Motorbike", 850], ["CNG", 700], ["Bus", 260], ["MPV", 240], ["Pickup", 120], ["Other", 90]].map(([label, n]) => ({ label, n })),
                  speed_by_class: [["Motorbike", 48], ["Car", 46], ["CNG", 44], ["Pickup", 43], ["Bus", 27]].map(([label, kmh]) => ({ label, kmh, n: 100 })),
                  plates_by_camera: CAMS.map((c) => { const s = int(900, 2000); return { name: c.name, sightings: s, read: Math.round(s * (0.3 + rnd() * 0.2)) }; }) },
      enforcement: { total: 312, detected_24h: 17, per_day,
                     by_status: [["pending", "Waiting for review", 41], ["auto_issued", "Issued by the AI", 96], ["confirmed", "Confirmed by police", 88], ["rejected", "Rejected", 30],
                                 ["disputed", "Disputed", 19], ["withdrawn", "Citation withdrawn", 9], ["paid", "Fine paid", 64]].map(([key, label, n]) => ({ key, label, n })),
                     by_code: RULES.map(([code, label]) => ({ code, label, n: int(2, 50) })),
                     ai: { issued: 96, police: 120, not_violation: 24, not_reviewed: 30 }, disputes: { open: 4, upheld: 11, accepted: 4, moot: 0 },
                     wait: { labels: ["under 1 h", "1–6 h", "6–24 h", "1–3 days", "over 3 days"], counts: [150, 40, 30, 22, 6], median_h: 0.6, decided: 248, pending: 41, oldest_pending_h: 52 } },
      time: { by_hour: hours, weekdays: ["Sat", "Sun", "Mon", "Tue", "Wed", "Thu", "Fri"],
              weekday_hour: Array.from({ length: 7 }, () => hours.map((v) => Math.max(0, Math.round(v / 5 + rnd() * 2 - 0.6)))) },
      system: { gpu_jobs: [{ status: "done", n: 14 }, { status: "failed", n: 2 }, { status: "queued", n: 1 }],
                copies: { database: Date.now() / 1000 - 600, backup: Date.now() / 1000 - 2400, corridor: Date.now() / 1000 - 9000 },
                disk: { total: 64e9, used: 21e9, free: 43e9 }, database_bytes: 9e6,
                accounts: [["admin", "Administrators", 2], ["controller", "Traffic police", 6], ["driver", "Drivers", 14]].map(([role, label, n]) => ({ role, label, n })) },
    };
  }

  // the dense overview around the charts: the camera panel, the tabs, the latest case and its trail
  function frame() {
    seed = 0xfeed;
    const pill = (cls, t) => `<span class="pill ${cls}">${t}</span>`;
    const trail = [["Detected by camera", "good", "Done"], ["Number plate", "good", "Read"], ["AI check", "good", "Likely real"],
                   ["Police review", "warn", "Waiting"], ["Citation", "idle", "Not yet"], ["Fine payment", "idle", "–"]];
    return `<div class="dash">
      <div class="place">
        <div class="place-head"><div class="cam-pick static"><b>${CAMS[0].name}</b></div>
          <div class="place-sub">${pill("good", '<span class="dot"></span>Running')}<span class="muted small">sample</span></div></div>
        <div class="place-facts"><div><div class="muted small">Location</div><b>Sample road</b></div><div><div class="muted small">Source</div><b>Live camera</b></div></div>
        <div class="preview-video"><span>${CAMS[0].name}</span></div>
        <div class="place-act"><span class="btn small">Stop</span><span class="btn small">Zones</span></div>
      </div>
      <div class="dash-main">
        <div class="dash-bar"><div class="dash-tabs"><span class="on">Overview</span><span>Live cameras</span><span>Alerts</span></div>
          <span class="spacer"></span><span class="btn">Review queue</span></div>
        <div class="ins-grid">
          <div class="ins-card"><div class="ins-head"><span class="ins-title">Latest case</span><span class="spacer"></span><span class="muted small">Case ${int(1200, 1900)}</span></div>
            <div class="case-title"><h3>${pick(["Kerb parking", "Wrong side", "Solid line crossed"])}</h3></div>
            <div class="case-body"><div class="case-left"><div class="preview-shot"></div>
              <p class="case-sum">A sample vehicle in a sample place. Nothing here is real.</p></div>
              <dl class="facts"><div><dt>Vehicle</dt><dd>Car</dd></div><div><dt>Plate</dt><dd><span class="plate-chip">${plate()}</span></dd></div>
                <div><dt>Camera</dt><dd>${CAMS[1].name}</dd></div><div><dt>Seen</dt><dd>sample time</dd></div></dl></div></div>
          <div class="ins-card"><div class="ins-head"><span class="ins-title">Case trail</span></div>
            <ol class="trail">${trail.map(([n, c, t]) => `<li class="${c}"><span class="trail-name">${n}</span>${pill(c, t)}</li>`).join("")}</ol></div>
        </div>
        <div class="dash-charts preview-charts"></div>
      </div></div>`;
  }

  function render(side, main) {
    const d = data();
    if (side && window.DashCharts) window.DashCharts.headline(side, d, { interactive: false });
    if (main) {
      main.innerHTML = frame();
      if (window.DashCharts) window.DashCharts.sections(main.querySelector(".preview-charts"), d, { interactive: false });
    }
  }

  window.Preview = { render, data, plate };
})();
