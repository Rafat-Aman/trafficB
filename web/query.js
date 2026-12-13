/* Natural-language query page (R-3), two modes:
   - Corridor videos (the default when the server has their facts): questions about the 11 Dec 2026 recordings of
     the three footbridge cameras. Qwen (or the rule parser) turns the question into a plan, the program computes
     the answer from stored facts, and for why / look questions Qwen looks at a few stored pictures and must cite
     them (surveillance/corridor_ask.py, docs/QUERY.md "Corridor mode").
   - Uploaded videos: Stage A shows what was understood (editable); Stage B separates what was computed from the
     index from what a vision-language model said, with the evidence and its limits. */
(() => {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const S = { me: null, cams: [], last: null, busy: false, mode: "corridor", corridor: null };
  const CLASSES = ["Bicycle", "Bus", "Bhotbhoti", "Car", "CNG", "Easybike", "Leguna", "Motorbike", "MPV", "Pedestrian", "Pickup", "PowerTiller", "Rickshaw", "Van", "Truck", "Wheelbarrow"];
  const COLOURS = ["white", "black", "grey", "red", "orange", "yellow", "green", "blue", "purple"];
  const CODES = { ANY: "any violation", V1: "V1 bus outside stop", V2: "V2 speeding", V3: "V3 parked", V4: "V4 wrong way", V5: "V5 lane line", V6: "V6 no helmet", V7: "V7 blocking lane", V8: "V8 banned vehicle", V9: "V9 bus lane", V10: "V10 erratic", V11: "V11 near-collision" };
  const BEHAVIOURS = ["stopped", "slow", "congestion"];
  const EXAMPLES = [
    "how many buses stopped at camera 2 between 5 and 6 pm?",
    "show white cars going wrong way yesterday",
    "why did traffic back up at 5:40?",
    "CNGs over 40 km/h in the last hour",
    "bus with plate 11-2233",
    "what time did vehicle 5 pass camera 1?",
  ];
  // shown until the server's own list arrives (and to visitors, who cannot load it)
  const CORRIDOR_EXAMPLES = [
    "How many buses passed Kuril between 12:30 and 12:40?",
    "Which vehicles went over 60 km/h between Kuril and Shewra?",
    "Which buses stopped in the second lane at Kurmitola?",
    "Which vehicles were parked in the bus bay for more than 2 minutes?",
    "Why did traffic slow down at Kurmitola around 12:40?",
    "What does vehicle 2149 look like?",
  ];

  async function api(path, opts = {}) {
    const init = { method: opts.method || "GET", headers: {} };
    if (opts.body !== undefined) { init.headers["content-type"] = "application/json"; init.body = JSON.stringify(opts.body); }
    const res = await AuthGate.fetch(path, init);       // signed out: refused here, or the sign-in popup first
    if (!res.ok) {
      let msg = res.statusText;
      try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (e) { /* not json */ }
      throw new Error(msg);
    }
    return res.json();
  }
  function toast(msg) {
    const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
    clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.add("hidden"), 4500);
  }
  const camName = (id) => (S.cams.find((c) => c.id === id) || {}).name || `camera ${id}`;

  // ------------------------------------------------------------------ the parsed query
  function chips(p) {
    const items = [
      ["vehicle", (p.classes || []).join(" / ")],
      ["colour", (p.colours || []).join(" / ")],
      ["behaviour", [...(p.codes || []).map((c) => CODES[c] || c), ...(p.behaviours || [])].join(", ")],
      ["camera", (p.camera_ids || []).map(camName).join(", ")],
      ["when", p.t0_local ? `${p.t0_local.replace("T", " ")} to ${p.t1_local.replace("T", " ")}` : ""],
      ["plate", p.plate || ""],
      ["vehicle id", p.global_id ? `#${p.global_id}` : ""],
      ["speed", p.min_kph != null ? `≥ ${p.min_kph} km/h` : (p.max_kph != null ? `≤ ${p.max_kph} km/h` : "")],
      ["direction", p.direction ? (p.direction === "incoming" ? "toward the camera" : "away from the camera") : ""],
      ["words", (p.keywords || []).join(" ")],
    ];
    return items.map(([k, v]) => `<span class="q-chip${v ? "" : " none"}"><i>${k}</i> <b>${v ? esc(v) : "any"}</b></span>`).join("");
  }
  function renderParsed(p) {
    $("#parsed-card").classList.remove("hidden");
    $("#understood").innerHTML = chips(p);
    const notes = [...(p.notes || []).map((n) => `<li>${esc(n)}</li>`),
      ...(p.llm_rejected || []).map((n) => `<li class="llm">language model: ${esc(n)}</li>`)];
    if (p.llm_used) notes.push(`<li class="llm">the language model filled in fields the rules left empty (each one validated)</li>`);
    $("#notes").innerHTML = notes.join("");
    fillForm(p);
  }
  function multi(id, label, options, chosen, labels = {}) {
    return `<label>${label}<select id="${id}" multiple>${options.map((o) => `<option value="${esc(o)}"${chosen.includes(o) ? " selected" : ""}>${esc(labels[o] || o)}</option>`).join("")}</select></label>`;
  }
  function fillForm(p) {
    const camOpts = S.cams.map((c) => c.id);
    $("#form").innerHTML =
      multi("f-classes", "Vehicle classes", CLASSES, p.classes || []) +
      multi("f-colours", "Colours (estimated)", COLOURS, p.colours || []) +
      multi("f-codes", "Violation codes", Object.keys(CODES), p.codes || [], CODES) +
      multi("f-beh", "Behaviours", BEHAVIOURS, p.behaviours || []) +
      multi("f-cams", "Cameras", camOpts, p.camera_ids || [], Object.fromEntries(S.cams.map((c) => [c.id, c.name]))) +
      `<label>From (Dhaka time)<input id="f-t0" type="datetime-local" value="${esc(p.t0_local || "")}"></label>
       <label>To (Dhaka time)<input id="f-t1" type="datetime-local" value="${esc(p.t1_local || "")}"></label>
       <label>Plate contains<input id="f-plate" value="${esc(p.plate || "")}" maxlength="24"></label>
       <label>Vehicle id (global)<input id="f-gid" type="number" min="1" value="${p.global_id || ""}"></label>
       <label>Speed at least (km/h)<input id="f-min" type="number" min="0" max="250" value="${p.min_kph ?? ""}"></label>
       <label>Speed at most (km/h)<input id="f-max" type="number" min="0" max="250" value="${p.max_kph ?? ""}"></label>
       <label>Direction<select id="f-dir"><option value="">any</option><option value="incoming"${p.direction === "incoming" ? " selected" : ""}>toward the camera</option><option value="outgoing"${p.direction === "outgoing" ? " selected" : ""}>away from the camera</option></select></label>
       <label>Answer as<select id="f-agg">${["list", "count", "speed", "when"].map((a) => `<option${p.agg === a ? " selected" : ""}>${a}</option>`).join("")}</select></label>`;
    S.pointKept = p.point; S.t0Shown = p.t0_local; S.t1Shown = p.t1_local;
  }
  const picked = (id) => [...$(id).selectedOptions].map((o) => o.value);
  function editedParse() {
    const p = { question: $("#question").value.trim() };
    p.classes = picked("#f-classes"); p.colours = picked("#f-colours"); p.codes = picked("#f-codes"); p.behaviours = picked("#f-beh");
    p.camera_ids = picked("#f-cams").map(Number);
    const t0 = $("#f-t0").value, t1 = $("#f-t1").value;
    if (t0 && t1) { p.t0 = t0; p.t1 = t1; if (t0 === S.t0Shown && t1 === S.t1Shown && S.pointKept) p.point = S.pointKept; }
    p.plate = $("#f-plate").value.trim() || null;
    p.global_id = $("#f-gid").value ? Number($("#f-gid").value) : null;
    p.min_kph = $("#f-min").value !== "" ? Number($("#f-min").value) : null;
    p.max_kph = $("#f-max").value !== "" ? Number($("#f-max").value) : null;
    p.direction = $("#f-dir").value || null;
    p.agg = $("#f-agg").value;
    return p;
  }

  // ------------------------------------------------------------------ answer
  const fmtKph = (v) => (v == null ? "" : `${Number(v).toFixed(0)} km/h`);
  function links(row) {
    const out = [];
    if (row.violation_id) out.push(`<a href="/#/review/${row.violation_id}">open in review</a>`);
    if (row.global_id) out.push(`<a href="/#/cameras?journey=${row.global_id}">vehicle #${row.global_id} journey</a>`);
    return out.join(" · ");
  }
  function renderAnswer(r) {
    const a = r.answer, card = $("#answer-card");
    card.classList.remove("hidden");
    const route = `<div class="route"><span class="tag ${a.mode === "vlm" ? "vlm" : a.mode}">${a.mode === "index" ? "counted from stored records" : a.mode === "vlm" ? "AI looked at the video" : "not enough evidence"}</span>
      <span>How it was answered: <b>${esc(r.route.intent)}</b> question: ${esc((r.route.why || []).join("; "))} &rarr; ${esc(r.route.stage_b)}.</span></div>`;
    let body = "";
    if (a.mode === "index") {
      const bd = a.breakdown || {};
      const parts = Object.entries(bd.by_class || {}).map(([k, v]) => `${esc(k)} ${v}`).join(", ");
      body = `<div class="ans-box index"><h3>Counted from stored records</h3>
        <div class="q-ans">${a.value != null && a.stats == null ? `<div class="big">${a.value}</div>` : ""}<div><p>${esc(a.text)}</p>
        ${parts ? `<p class="small muted">${parts}</p>` : ""}</div></div>
        ${(a.rows || []).length ? `<ul class="rows">${a.rows.map((x) => `<li>${esc(x.text)} <span class="muted">(${esc(camName(x.camera_id))})</span> <a href="#seg-${x.window_id}" data-seg="${x.window_id}">segment</a>${links(x) ? " · " + links(x) : ""}</li>`).join("")}</ul>` : ""}
        ${(a.caveats || []).length ? `<ul class="caveats">${a.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>` : ""}</div>`;
    } else if (a.mode === "vlm") {
      body = `<div class="ans-box vlm"><h3>The AI looked at ${a.evidence.length} video moment${a.evidence.length === 1 ? "" : "s"}</h3>
        <p>${esc(a.text)}</p>
        <p class="small secondary">Cites ${a.citations.map((c) => `<a href="#seg-${c}" data-seg="${c}">segment ${c}</a>`).join(", ")}${a.confidence != null ? ` · model confidence ${Math.round(a.confidence * 100)}%` : ""}${a.seconds ? ` · ${a.seconds} s` : ""}</p>
        <div class="q-evidence">${a.evidence.map((e) => `<a href="#seg-${e.segment_id}" data-seg="${e.segment_id}"><img alt="frame from segment ${e.segment_id}" src="/api/query/segments/${e.segment_id}/thumb" onerror="this.replaceWith(Object.assign(document.createElement('div'),{className:'thumb-missing',textContent:'no frame'}))">segment ${e.segment_id}: ${e.frames} frame${e.frames === 1 ? "" : "s"} (${esc(e.frame_source)})</a>`).join("")}</div>
        <ul class="caveats">${(a.limits || []).map((c) => `<li>${esc(c)}</li>`).join("")}</ul></div>`;
    } else {
      body = `<div class="ans-box insufficient"><h3>Not enough evidence to answer</h3><p>${esc(a.text)}</p>
        ${(a.evidence || []).length ? `<p class="small muted">${a.evidence.map((e) => `segment ${e.segment_id}: ${esc(e.note || e.frame_source)}`).join(" · ")}</p>` : ""}
        ${(a.limits || []).length ? `<ul class="caveats">${a.limits.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>` : ""}</div>`;
    }
    card.innerHTML = route + body;
    card.querySelectorAll("[data-seg]").forEach((el) => el.onclick = (e) => { e.preventDefault(); const t = document.getElementById("seg-" + el.dataset.seg); if (t) { t.scrollIntoView({ behavior: "smooth", block: "center" }); t.style.outline = "2px solid var(--accent)"; setTimeout(() => t.style.outline = "", 2500); } });
  }

  function renderSegments(r) {
    const segs = r.segments || [], wrap = $("#results-wrap");
    wrap.classList.remove("hidden");
    $("#results-h").textContent = "Matching video moments";
    $("#results2-head").classList.add("hidden"); $("#results2").innerHTML = "";
    const rt = r.retrieval || {};
    $("#results-note").textContent = `${segs.length} shown · ${rt.mode} retrieval · ${rt.total_rows} candidate rows` + ((rt.notes || []).length ? " · " + rt.notes.join("; ") : "");
    if (!segs.length) { $("#results").innerHTML = `<div class="card muted">No video moments matched. Open “Change what was understood” above and remove a condition, or pick other cameras or times.</div>`; return; }
    const max = Math.max(...segs.map((s) => s.score), 0.01);
    $("#results").innerHTML = segs.map((s) => `
      <article class="q-seg${s.cited ? " cited" : ""}" id="seg-${s.id}">
        <div class="thumbbox"><img class="thumb" alt="segment ${s.id}" loading="lazy" src="/api/query/segments/${s.id}/thumb" data-seg="${s.id}"></div>
        <div>
          <h3>${esc(s.camera)} <span class="mono">${esc(s.start)} &ndash; ${esc(s.end)}</span>
            <span class="score" style="width:${Math.max(6, Math.round(70 * s.score / max))}px" title="score ${s.score}"></span>
            <span class="muted small">score ${s.score}</span>
            ${s.cited ? `<span class="tag vlm">cited</span>` : (s.given_to_reasoner ? `<span class="tag">seen by the reasoner</span>` : "")}</h3>
          <div class="why">${(s.reasons || []).map((x) => `<span>${esc(x)}</span>`).join("")}</div>
          <div class="small muted">${esc(s.summary || "")}</div>
          ${(s.matches || []).slice(0, 4).map((m) => `<div class="veh"><span>${esc(m.text)}</span>${links(m) ? `<span>${links(m)}</span>` : ""}</div>`).join("")}
          ${(s.n_matches || 0) > 4 ? `<div class="small muted">+ ${s.n_matches - 4} more in this segment</div>` : ""}
          <button class="btn small ghost" type="button" data-frames="${s.id}">Show frames</button>
          <div class="frames" id="frames-${s.id}"></div>
        </div>
      </article>`).join("");
    $("#results").querySelectorAll("img.thumb").forEach((img) => img.onerror = () => {
      img.replaceWith(Object.assign(document.createElement("div"), { className: "thumb-missing", textContent: "no frame: the stored video is not available" }));
    });
    $("#results").querySelectorAll("[data-frames]").forEach((b) => b.onclick = () => {
      const id = b.dataset.frames, box = $("#frames-" + id);
      if (box.dataset.open) { box.innerHTML = ""; delete box.dataset.open; b.textContent = "Show frames"; return; }
      box.dataset.open = "1"; b.textContent = "Hide frames";
      box.innerHTML = [0, 1, 2].map((i) => `<img alt="frame ${i + 1}" src="/api/query/segments/${id}/frame?i=${i}&n=3" onerror="this.remove()">`).join("");
    });
  }

  // ------------------------------------------------------------------ modes
  function syncUrl(q) {
    const p = new URLSearchParams();
    if (S.mode === "uploads") p.set("mode", "uploads");
    if (q) p.set("q", q);
    const s = p.toString();
    history.replaceState(null, "", s ? "?" + s : location.pathname);
  }
  function renderExamples() {
    const list = S.mode === "corridor" ? ((S.corridor && S.corridor.examples) || CORRIDOR_EXAMPLES) : EXAMPLES;
    $("#examples").innerHTML = list.map((x) => `<button type="button" class="q-ex">${esc(x)}</button>`).join("");
    $("#examples").querySelectorAll(".q-ex").forEach((b) => b.onclick = () => { $("#question").value = b.textContent; ask(false); });
  }
  function setMode(m, keepUrl) {
    S.mode = m;
    document.body.dataset.mode = m;
    $("#mode-corridor").setAttribute("aria-selected", String(m === "corridor"));
    $("#mode-uploads").setAttribute("aria-selected", String(m === "uploads"));
    $("#opts-corridor").classList.toggle("hidden", m !== "corridor");
    $("#opts-uploads").classList.toggle("hidden", m !== "uploads");
    $("#corridor-intro").classList.toggle("hidden", m !== "corridor");
    $("#rebuild").classList.toggle("hidden", !(m === "uploads" && S.me && S.me.role === "admin"));
    $("#question").placeholder = m === "corridor" ? "e.g. which buses did not stop in the bus bay at Kurmitola?"
      : "e.g. how many buses stopped at camera 2 between 5 and 6 pm?…";
    ["#parsed-card", "#answer-card", "#results-wrap"].forEach((x) => $(x).classList.add("hidden"));
    renderExamples();
    if (m === "corridor") corridorHeader();
    else if (S.me && S.me.signed_in) { $("#index-note").textContent = "Loading the search index…"; loadStatus(); }
    else $("#index-note").textContent = "Visitor view: sign in to ask. Answers come from the analysed video, which only signed-in staff can see.";
    if (!keepUrl) syncUrl("");
  }

  // ------------------------------------------------------------------ corridor mode
  const nf = (n) => (n == null ? "?" : Number(n).toLocaleString("en-US"));
  const hm = (t) => String(t || "").slice(0, 5);
  const pic = (rel) => "/api/corridor/" + String(rel).split("/").map(encodeURIComponent).join("/");
  const TASK_LABEL = { count: "how many", list: "list vehicles", vehicle: "one vehicle's story", journey: "trip times between cameras",
    traffic: "traffic over time", busstop: "bus-stand check", why: "why (Qwen looks at pictures)", look: "what it looks like (Qwen looks at pictures)" };
  const KIND_LABEL = { violations: "both violations", bus_outside_bay: "buses stopped outside the bay", standing_in_bay: "other vehicles in the bay",
    bus_in_bay: "buses stopped in the bay", all: "every stop" };
  const EVENT_LABEL = { bus_outside_bay: "Bus stopped outside the bay", standing_in_bay: "Standing in the bus bay", bus_in_bay: "Bus stopped in the bay" };
  const SOURCE = { qwen: ["vlm", "read by Qwen"], rules: ["index", "read by the rule parser"], edited: ["index", "your edited plan"] };

  function corridorHeader() {
    const s = S.corridor, note = $("#index-note"), qn = $("#qwen-note"), box = $("#use-qwen");
    const cams = s && s.cameras ? s.cameras.map((c) => `${c.name} (${c.recordings.map((r) => `${hm(r.from)}–${hm(r.to)}`).join(", ")})`).join(" → ")
      : "Kuril → Shewra → Kurmitola";
    $("#corridor-intro").textContent = `Three footbridge cameras on New Airport Road filmed the same traffic on ${s && s.date ? s.date : "11 Dec 2026"}: ${cams}. `
      + "Every vehicle, plate read, speed and trip, and a check of the Kurmitola bus stand, were stored once, so the program counts each answer from them. "
      + "Qwen reads your question, and for “why” and “what does it look like” questions it looks at a few stored pictures.";
    if (!S.me || !S.me.signed_in) { note.textContent = "Visitor view: sign in to ask. The corridor videos are shown to signed-in staff only."; qn.textContent = ""; return; }
    if (!s) { note.textContent = "Loading…"; return; }
    if (!s.available) { note.textContent = `Corridor videos: ${s.note || "not on this server"}. Switch to Uploaded videos to search those.`; qn.textContent = ""; return; }
    const n = s.counts || {};
    note.textContent = `${s.date}, ${hm(s.start)}–${hm(s.end)} · ${nf(n.vehicles)} vehicles · ${nf(n.plates)} plates read`
      + (s.descriptions ? ` · ${nf(s.descriptions)} described by Qwen` : "");
    box.disabled = !s.qwen;
    if (!s.qwen) { box.checked = false; qn.textContent = "Qwen is not set up on this server: the rule parser reads questions and no picture is looked at."; }
    else qn.textContent = s.model ? `(${s.model})` : "";
  }

  async function askCorridor(q, edited) {
    if (S.me && S.me.signed_in && S.corridor && !S.corridor.available) { toast("The corridor facts are not on this server yet."); return; }
    S.busy = true; $("#go").disabled = true; $("#rerun").disabled = true; $("#go").textContent = "Asking…";
    const useQwen = $("#use-qwen").checked && !$("#use-qwen").disabled;
    const card = $("#answer-card");
    $("#parsed-card").classList.add("hidden"); $("#results-wrap").classList.add("hidden");
    card.classList.remove("hidden");
    card.innerHTML = `<div class="q-working" role="status"><span class="spin" aria-hidden="true"></span><span>${useQwen
      ? "Qwen is reading the question, then the program counts from the stored facts. A “why” or “what does it look like” question also sends a few stored pictures to Qwen, which can take up to a minute."
      : "Counting from the stored facts…"}</span></div>`;
    try {
      const body = { question: q, use_qwen: useQwen };
      if (edited) body.plan = editedPlan();
      const r = await api("/api/query/corridor", { method: "POST", body });
      if (S.mode !== "corridor") return;            // switched while it was being answered
      S.last = r;
      renderCorridorParsed(r); renderCorridorAnswer(r); renderCorridorResults(r);
      syncUrl(q);
    } catch (e) { card.classList.add("hidden"); toast("Could not answer: " + e.message); }
    finally { S.busy = false; $("#go").disabled = false; $("#rerun").disabled = false; $("#go").textContent = "Ask"; }
  }

  function renderCorridorParsed(r) {
    $("#parsed-card").classList.remove("hidden");
    const [cls, label] = SOURCE[r.plan_source] || ["index", r.plan_source];
    $("#understood").innerHTML = `<span class="tag ${cls}">${esc(label)}</span>` + (r.understood || []).map(([k, v]) =>
      `<span class="q-chip"><i>${esc(k)}</i> <b>${esc(k === "task" ? (TASK_LABEL[v] || v) : v)}</b></span>`).join("");
    const left = r.plan_source === "qwen" ? "left out of Qwen's plan: " : "left out: ";
    $("#notes").innerHTML = [...(r.notes || []).map((n) => `<li>${esc(n)}</li>`),
      ...(r.dropped || []).map((d) => `<li class="llm">${esc(left + d)}</li>`)].join("");
    fillCorridorForm(r.plan || {}, r.times);
  }
  function one(id, label, options, chosen, labels = {}, blank = null) {
    return `<label>${label}<select id="${id}">${blank !== null ? `<option value="">${esc(blank)}</option>` : ""}${options.map((o) =>
      `<option value="${esc(o)}"${chosen === o ? " selected" : ""}>${esc(labels[o] || o)}</option>`).join("")}</select></label>`;
  }
  function fillCorridorForm(p, times) {
    const v = (S.corridor && S.corridor.vocab) || { tasks: Object.keys(TASK_LABEL), classes: CLASSES, colours: COLOURS,
      sorts: ["time", "fastest", "slowest", "longest", "shortest"], busstop_kinds: Object.keys(KIND_LABEL) };
    const cams = (S.corridor && S.corridor.cameras) || [];
    const ids = cams.map((c) => c.id), names = Object.fromEntries(cams.map((c) => [c.id, c.name]));
    $("#form").innerHTML =
      one("c-task", "What to work out", v.tasks, p.task || "list", TASK_LABEL) +
      multi("c-classes", "Vehicle classes", v.classes, p.classes || []) +
      multi("c-colours", "Colours (estimated)", v.colours, p.colours || []) +
      multi("c-cams", "Seen at cameras", ids, p.cameras || [], names) +
      `<label class="chk"><input type="checkbox" id="c-all"${p.all_cameras ? " checked" : ""}> seen by every camera named (all three if none is)</label>` +
      one("c-from", "Trip from", ids, p.from_camera || "", names, "no trip") +
      one("c-to", "Trip to", ids, p.to_camera || "", names, "no trip") +
      `<label>From (Dhaka time)<input id="c-t0" type="time" step="1" value="${esc(times ? times.from : "")}"></label>
       <label>To (Dhaka time)<input id="c-t1" type="time" step="1" value="${esc(times ? times.to : "")}"></label>
       <label>Plate contains<input id="c-plate" value="${esc(p.plate || "")}" maxlength="24"></label>
       <label>Vehicle number (DV-…)<input id="c-vid" type="number" min="1" value="${p.vehicle_id ?? ""}"></label>
       <label>Speed at least (km/h)<input id="c-min" type="number" min="0" max="200" value="${p.min_kmh ?? ""}"></label>
       <label>Speed at most (km/h)<input id="c-max" type="number" min="0" max="200" value="${p.max_kmh ?? ""}"></label>` +
      one("c-speedof", "Speed measured", ["camera", "trip"], p.speed_of || "", { camera: "in a camera's view", trip: "over the trip between cameras" }, "as fits the question") +
      `<label class="chk"><input type="checkbox" id="c-standing"${p.standing ? " checked" : ""}> stood still 3 s or more</label>` +
      one("c-bus", "Bus-stand check", v.busstop_kinds, p.busstop_kind || "", KIND_LABEL, "not asked") +
      `<label>Looks (words, comma separated)<input id="c-look" value="${esc((p.appearance || []).join(", "))}" maxlength="120"></label>` +
      one("c-sort", "Order", v.sorts, p.sort || "", {}, "as fits the question") +
      `<label>How many to show<input id="c-limit" type="number" min="1" max="50" value="${p.limit ?? ""}"></label>`;
  }
  function editedPlan() {
    const val = (id) => $(id).value.trim();
    const num = (id) => (val(id) === "" ? undefined : Number(val(id)));
    const p = { task: val("#c-task") };
    const cls = picked("#c-classes"), col = picked("#c-colours"), cams = picked("#c-cams");
    if (cls.length) p.classes = cls;
    if (col.length) p.colours = col;
    if (cams.length) p.cameras = cams;
    if ($("#c-all").checked) p.all_cameras = true;
    if (val("#c-from")) p.from_camera = val("#c-from");
    if (val("#c-to")) p.to_camera = val("#c-to");
    if (val("#c-t0")) p.t_from = val("#c-t0");
    if (val("#c-t1")) p.t_to = val("#c-t1");
    if (val("#c-plate")) p.plate = val("#c-plate");
    if (num("#c-vid") !== undefined) p.vehicle_id = num("#c-vid");
    if (num("#c-min") !== undefined) p.min_kmh = num("#c-min");
    if (num("#c-max") !== undefined) p.max_kmh = num("#c-max");
    if (val("#c-speedof")) p.speed_of = val("#c-speedof");
    if ($("#c-standing").checked) p.standing = true;
    if (val("#c-bus")) p.busstop_kind = val("#c-bus");
    const look = val("#c-look").split(",").map((x) => x.trim()).filter(Boolean);
    if (look.length) p.appearance = look;
    if (val("#c-sort")) p.sort = val("#c-sort");
    if (num("#c-limit") !== undefined) p.limit = Math.round(num("#c-limit"));
    return p;
  }

  function trafficTable(rows, times) {
    if (!rows || !rows.length) return "";
    const max = Math.max(...rows.map((r) => r.per_min), 1);
    const inWin = (m) => times && m >= hm(times.from) && m <= hm(times.to);
    return `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Camera</th><th>Minute</th><th>Vehicles a minute</th><th>Median speed</th><th>Stood still 3 s+</th></tr></thead><tbody>${
      rows.map((r) => `<tr${inWin(r.minute) ? ' class="win"' : ""}><td>${esc(r.camera)}</td><td class="mono">${esc(r.minute)}</td>
        <td class="mono"><span class="bar" style="width:${Math.max(2, Math.round(60 * r.per_min / max))}px"></span>${nf(r.per_min)}</td>
        <td class="mono">${r.kmh == null ? "" : Math.round(r.kmh) + " km/h"}</td><td class="mono">${nf(r.standing)}</td></tr>`).join("")}</tbody></table></div>`;
  }
  function journeyTable(rows) {
    if (!rows || !rows.length) return "";
    return `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Class</th><th>Vehicles followed</th><th>Median trip</th><th>Median speed</th></tr></thead><tbody>${
      rows.map((r) => `<tr><td>${esc(r.class)}</td><td class="mono">${nf(r.n)}</td><td class="mono">${Math.round(r.travel_s)} s</td><td class="mono">${Math.round(r.kmh)} km/h</td></tr>`).join("")}</tbody></table></div>`;
  }
  function lookBox(L) {
    if (!L) return "";
    const pics = L.pictures || [], cites = new Set(L.cites || []), n = pics.length;
    const head = L.mode === "ai" ? `Qwen looked at ${n} stored picture${n === 1 ? "" : "s"}`
      : L.mode === "unavailable" ? "Qwen did not look at any picture"
        : n ? `Qwen looked at ${n} stored picture${n === 1 ? "" : "s"}: not enough to answer` : "Nothing to look at";
    const meta = [L.confidence != null ? `model confidence ${Math.round(L.confidence * 100)}%` : "", L.seconds ? `${L.seconds} s` : "",
      L.tokens_in ? `${nf((L.tokens_in || 0) + (L.tokens_out || 0))} tokens` : "", L.model || ""].filter(Boolean).join(" · ");
    return `<div class="ans-box ${L.mode === "ai" ? "vlm" : "insufficient"}"><h3>${esc(head)}</h3>
      <p>${esc(L.text)}</p>
      ${(L.cites || []).length ? `<p class="small secondary">Rests on ${L.cites.map(esc).join(", ")} (outlined below)${meta ? " · " + esc(meta) : ""}</p>` : (meta ? `<p class="small muted">${esc(meta)}</p>` : "")}
      ${n ? `<div class="look-pics">${pics.map((p) => `<a class="pic${cites.has(p.id) ? " cited" : ""}" href="${pic(p.url)}" target="_blank" rel="noopener" title="${esc(p.label)}">
        <img alt="${esc(p.id + ": " + p.label)}" loading="lazy" src="${pic(p.url)}"><span><b>${esc(p.id)}</b> ${esc(p.label)}</span></a>`).join("")}</div>` : ""}
      ${L.limits ? `<ul class="caveats"><li>${esc(L.limits)}</li></ul>` : ""}</div>`;
  }
  function renderCorridorAnswer(r) {
    const a = r.answer || {}, card = $("#answer-card"), ok = a.mode === "computed";
    card.classList.remove("hidden");
    const steps = [{ qwen: "Qwen read the question", rules: "the rule parser read the question", edited: "your edited plan was used" }[r.plan_source] || "",
      ok ? "the program computed the answer from the stored facts" : "the program found it cannot be answered from them"];
    if (r.look && (r.look.pictures || []).length) steps.push(`Qwen looked at ${r.look.pictures.length} stored picture${r.look.pictures.length === 1 ? "" : "s"}`);
    const meta = [`${r.seconds} s`, r.tokens ? `${nf(r.tokens)} Qwen tokens` : ""].filter(Boolean).join(" · ");
    const route = `<div class="route"><span class="tag ${ok ? "index" : "insufficient"}">${ok ? "counted from the stored facts" : "not enough evidence"}</span>
      <span>How it was answered: ${esc(steps.filter(Boolean).join(", then "))}. <span class="muted">${esc(meta)}</span></span></div>`;
    let big = "";
    if (ok && r.plan && r.plan.task === "count" && a.value != null) big = `<div class="big">${nf(a.value)}</div>`;
    if (ok && a.stats && a.stats.travel_s) {
      big = `<div class="bigs"><div><div class="big">${Math.round(a.stats.travel_s.median)} s</div><div class="small muted">median trip</div></div>
        <div><div class="big">${Math.round(a.stats.kmh.median)}</div><div class="small muted">km/h on average</div></div></div>`;
    }
    const bd = a.breakdown || {};
    const byClass = Object.entries(bd.by_class || {}).map(([k, v]) => `${esc(k)} ${nf(v)}`).join(", ");
    const byCam = Object.entries(bd.by_camera || {}).map(([k, v]) => `${esc(k)} ${nf(v)}`).join(", ");
    card.innerHTML = route + `<div class="ans-box ${ok ? "index" : "insufficient"}"><h3>${ok ? "Counted from the stored facts" : "Not enough evidence to answer"}</h3>
      <div class="q-ans${big ? "" : " solo"}">${big}<div><p>${esc(a.text)}</p>
        ${byClass && a.value > 0 ? `<p class="small muted">By class: ${byClass}${byCam ? ` · by camera: ${byCam}` : ""}</p>` : ""}
        ${(a.notes || []).length ? `<p class="small muted">${esc(a.notes.join("; "))}</p>` : ""}
        ${a.rule ? `<p class="small muted">How it was checked: the bus bay is ${esc(a.rule.bay)}, ${esc(a.rule.stretch)}; ${esc(a.rule.standing)}.</p>` : ""}</div></div>
      ${a.stats ? journeyTable(a.table) : trafficTable(a.table, r.times)}
      ${(r.caveats || []).length ? `<ul class="caveats">${r.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>` : ""}</div>` + lookBox(r.look);
    wireImages(card);
  }

  function vehicleCard(v) {
    const allCams = (S.corridor && S.corridor.cameras) || [];
    const crops = v.sightings.filter((s) => s.crop).map((s) => `<figure${v.matched_at === s.cam ? ' class="hit"' : ""}>
      <img alt="${esc(v.label + " at " + s.camera)}" loading="lazy" src="${pic(s.crop)}"><figcaption>${esc(s.camera)}</figcaption></figure>`).join("");
    const seen = v.sightings.map((s) => {
      const bits = [`<span class="mono">${esc(s.time)}</span>`];
      if (s.kmh != null) bits.push(`${Math.round(s.kmh)} km/h`);
      if (s.lane) bits.push(`lane ${esc(s.lane)}`);
      if (s.stand_s >= 3) bits.push(`stood ${Math.round(s.stand_s)} s`);
      if (s.plate) bits.push(`plate read <span class="mono">${esc(s.plate)}</span>`);
      return `<li${v.matched_at === s.cam ? ' class="hit"' : ""}><b>${esc(s.camera)}</b> ${bits.join(" · ")}</li>`;
    }).join("");
    const missed = allCams.filter((c) => !(v.seen || []).includes(c.id)).map((c) => c.name);
    const trip = v.trip ? `<span class="tag trip">trip ${Math.round(v.trip.travel_s)} s · ${Math.round(v.trip.kmh)} km/h</span>` : "";
    return `<article class="cv">
      <div class="cv-crops">${crops || '<div class="thumb-missing">no picture</div>'}</div>
      <div class="cv-body">
        <h3><span class="mono">${esc(v.label)}</span> <span>${esc([v.colour, v.cls].filter(Boolean).join(" "))}</span>${v.plate ? ` <span class="plate mono">${esc(v.plate)}</span>` : ""} ${trip}</h3>
        <ul class="cv-seen">${seen}</ul>
        ${missed.length ? `<div class="small muted">not matched at ${esc(missed.join(", "))}</div>` : ""}
        ${v.description ? `<p class="cv-desc">${esc(v.description)} <span class="muted">(described by Qwen from the pictures)</span></p>` : ""}
        <a class="btn small ghost" href="${esc(v.link)}">Open in Corridor 3D</a>
      </div></article>`;
  }
  const word = (cls) => (["CNG", "MPV"].includes(cls) ? cls : String(cls || "").toLowerCase());
  const brief = (x) => (x.cls ? `${esc([x.colour === "mixed" ? "" : x.colour, word(x.cls)].filter(Boolean).join(" "))} from <span class="mono">${esc(hm(x.time))}</span> for ${Math.round(x.seconds)} s` : esc(x.id));
  function eventCard(e) {
    const held = (e.bay_held_by || []).map(brief).join(", "), out = (e.buses_outside_meanwhile || []).map(brief).join(", ");
    return `<article class="ce ${esc(e.kind)}">
      ${e.picture ? `<a class="ce-pic" href="${pic(e.picture)}" target="_blank" rel="noopener" title="Open the picture"><img alt="${esc("bus-stand check, " + e.time)}" loading="lazy" src="${pic(e.picture)}"></a>` : '<div class="thumb-missing">no picture</div>'}
      <div class="ce-body">
        <h3><span class="tag ${e.violation ? "bad" : "ok"}">${esc(EVENT_LABEL[e.kind] || e.kind)}</span>
          <span class="mono">${esc(e.time)} – ${esc(e.until)}</span><span class="muted">${Math.round(e.seconds)} s</span>
          ${e.parked ? '<span class="tag warn">over a minute: parked</span>' : ""}</h3>
        <p>${esc(e.text)}</p>
        ${held ? `<p class="small secondary">In the bay meanwhile: ${held}</p>` : ""}
        ${out ? `<p class="small secondary">Buses stopped outside the bay meanwhile: ${out}</p>` : ""}
        ${(e.crops || []).length ? `<div class="ce-crops">${e.crops.slice(0, 4).map((x) => `<img alt="the vehicle" loading="lazy" src="${pic(x)}">`).join("")}</div>` : ""}
        <a class="btn small ghost" href="${esc(e.link)}">Open in Corridor 3D</a>
      </div></article>`;
  }
  const shownOf = (n, total) => (total > n ? `${nf(n)} of ${nf(total)} shown` : `${nf(n)} shown`);
  function renderCorridorResults(r) {
    const wrap = $("#results-wrap"), ev = r.events || [], vs = r.vehicles || [];
    wrap.classList.toggle("hidden", !ev.length && !vs.length);
    $("#results-h").textContent = ev.length ? "Bus-stand stops" : "Vehicles";
    $("#results-note").textContent = ev.length
      ? `${ev.length} shown · in each picture: red box = bus outside the bay, orange = other vehicle in the bay, green = bus in the bay, shaded strip = the bus bay`
      : `${shownOf(vs.length, r.answer && r.answer.value)} · pictures are the cameras' crops; the outlined one is where the question matched`;
    $("#results").innerHTML = ev.length ? ev.map(eventCard).join("") : vs.map(vehicleCard).join("");
    const both = ev.length > 0 && vs.length > 0;
    $("#results2-head").classList.toggle("hidden", !both);
    $("#results2").innerHTML = both ? vs.map(vehicleCard).join("") : "";
    $("#results2-note").textContent = both ? `${vs.length} shown` : "";
    wireImages(wrap);
  }
  // a picture that is not on the server: a small note in its place (crops of bus-stand vehicles just go)
  function wireImages(root) {
    root.querySelectorAll("img").forEach((im) => {
      if (im.dataset.w) return;
      im.dataset.w = "1";
      im.addEventListener("error", () => {
        if (im.closest(".ce-crops")) { im.remove(); return; }
        const box = im.closest("figure, a.pic, a.ce-pic") || im;
        box.replaceWith(Object.assign(document.createElement("div"), { className: "thumb-missing", textContent: "picture not available" }));
      });
    });
  }

  // ------------------------------------------------------------------ asking
  async function ask(edited) {
    const q = $("#question").value.trim();
    if (!q || S.busy) return;
    if (S.mode === "corridor") return askCorridor(q, edited);
    S.busy = true; $("#go").disabled = true; $("#rerun").disabled = true; $("#go").textContent = "Asking…";
    try {
      const body = { question: q, use_llm: $("#use-llm").checked };
      if ($("#intent").value) body.intent = $("#intent").value;
      if (edited) body.parsed = editedParse();
      const r = await api("/api/query", { method: "POST", body });
      S.last = r;
      if (S.mode !== "uploads") return;              // switched while it was being answered
      renderParsed(r.parsed); renderAnswer(r); renderSegments(r);
      syncUrl(q);
    } catch (e) { toast("Could not answer: " + e.message); }
    finally { S.busy = false; $("#go").disabled = false; $("#rerun").disabled = false; $("#go").textContent = "Ask"; }
  }

  async function loadStatus() {
    if (S.mode !== "uploads") return;
    try {
      const s = await api("/api/query/index/status");
      if (S.mode !== "uploads") return;
      const when = s.built_at ? new Date(s.built_at * 1000).toLocaleString() : "never";
      $("#index-note").textContent = s.windows
        ? `Search index: ${s.windows} time slices of ${s.window_s} s · ${s.vehicle_rows} vehicle passes · updated ${when}${s.fts ? "" : " · simple text search"}${s.unindexed_tracklets ? ` · ${s.unindexed_tracklets} vehicle tracks not added yet` : ""}`
        : "Nothing to search yet: no video has been analysed" + (S.me && S.me.role === "admin" ? ". After analysing one, press Rebuild search index." : ". Ask an administrator to analyse a video first.");
      if (!s.reasoner) $("#index-note").textContent += " · the AI that looks at video is not running, so “why” questions cannot be answered now";
      if (s.job && s.job.state === "running") setTimeout(loadStatus, 1500);
      else if (s.job && s.job.state === "failed") toast("Rebuilding the search index failed: " + s.job.error + ". Try again; if it keeps failing, check the server log.");
    } catch (e) { $("#index-note").textContent = e.message; }
  }

  // What needs a session: the camera list, the index's state and the admin's rebuild button. Run on arrival when
  // signed in, or after signing in through the popup (then the question that opened it is already on its way).
  async function signedInParts() {
    try { S.cams = await api("/api/cameras"); } catch (e) { S.cams = []; }
    try { S.corridor = await api("/api/query/corridor"); } catch (e) { S.corridor = { available: false, note: e.message }; }
    if (!S.corridor.available && !S.modeAsked) S.mode = "uploads";
    setMode(S.mode, true);
    if (S.me.role === "admin") {
      const rb = $("#rebuild"); rb.classList.toggle("hidden", S.mode !== "uploads");
      rb.onclick = async () => {
        try { await api("/api/query/index/rebuild", { method: "POST", body: {} }); toast("Rebuilding the search index in the background…"); setTimeout(loadStatus, 800); }
        catch (e) { toast(e.message); }
      };
    }
    await loadStatus();
  }

  async function start() {
    S.me = await AuthGate.ready;
    if (S.me.signed_in && S.me.role === "driver") { location.href = "/portal"; return; }
    AuthGate.onSignIn(async (me) => { S.me = me; if (window.Session) window.Session.refresh(); await signedInParts(); });
    const params = new URLSearchParams(location.search);
    if (params.get("mode") === "uploads") { S.mode = "uploads"; S.modeAsked = true; }
    else if (params.get("mode") === "corridor") S.modeAsked = true;
    $("#mode-corridor").onclick = () => { S.modeAsked = true; setMode("corridor"); };
    $("#mode-uploads").onclick = () => { S.modeAsked = true; setMode("uploads"); };
    $("#ask").onsubmit = (e) => { e.preventDefault(); ask(false); };
    $("#rerun").onclick = () => ask(true);
    const q = params.get("q");
    if (!S.me.signed_in) {          // the form is there to use; asking opens the sign-in popup, nothing is asked before
      setMode(S.mode, true);
      if (q) $("#question").value = q;
      return;
    }
    await signedInParts();
    if (q) { $("#question").value = q; ask(false); } else $("#question").focus();
  }
  document.addEventListener("DOMContentLoaded", () => { try { const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) { /* storage blocked */ } start(); });
})();
