/* Traffic Surveillance dashboard: routing, live updates, cameras, review queue and statistics.
   The zone editor is in editor.js. All user / database text goes through esc() or textContent. */
(function () {
  "use strict";

  // ------------------------------------------------------------------ helpers
  const $ = (s, root = document) => root.querySelector(s);
  const $$ = (s, root = document) => Array.from(root.querySelectorAll(s));
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  async function api(path, opts = {}) {
    const init = { method: opts.method || "GET", headers: {} };
    if (opts.body !== undefined) {
      init.headers["content-type"] = "application/json";
      init.body = JSON.stringify(opts.body);
    }
    // Through the sign-in gate (authgate.js): signed out, a read is refused without a request and anything else
    // waits for the sign-in popup and is then sent as it is; a session that ends on the way asks again.
    let res;
    try { res = await AuthGate.fetch(path, init); }
    catch (e) {
      if (e && e.signedOut) throw e;
      throw new Error("Could not reach the server. Check your internet connection, then try again.");
    }
    if (!res.ok) {
      let msg = "";
      try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (e) { /* not json */ }
      const err = new Error(msg || httpProblem(res.status));
      err.status = res.status;
      throw err;
    }
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) return res.json();
    return res.blob();
  }

  // When the server gives no reason of its own: what the status means for the person, and what to do next.
  function httpProblem(status) {
    if (status === 403) return "Your account is not allowed to do this. Ask an administrator if you need it.";
    if (status === 404) return "Not found: it may have been deleted. Reload the page to see the current list.";
    if (status === 413) return "The file is too large for the server to accept.";
    if (status === 429) return "Too many requests at once. Wait a minute, then try again.";
    if (status >= 500) return `The server had a problem (error ${status}). Try again in a minute; if it keeps happening, tell an administrator.`;
    return `The request was refused (error ${status}). Reload the page and try again.`;
  }

  const ICON = {
    play: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 4v16l13-8z"/></svg>',
    stop: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="1"/></svg>',
    zones: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 20L9 4h6l5 16z"/><path d="M12 6v3M12 12v3M12 18v2"/></svg>',
    plus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M12 5v14M5 12h14"/></svg>',
    check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><path d="M5 12l5 5 9-10"/></svg>',
    cross: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><path d="M6 6l12 12M18 6L6 18"/></svg>',
    clock: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    cam: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M3 8h12l4-3v14l-4-3H3z"/></svg>',
    print: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 9V3h12v6M6 18H4v-7h16v7h-2M6 14h12v7H6z"/></svg>',
    trash: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/></svg>',
    download: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3v12M7 10l5 5 5-5M4 20h16"/></svg>',
    edit: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 20h4L19 9l-4-4L4 16z"/><path d="M13 7l4 4"/></svg>',
    auto: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3l1.8 4.7L18.5 9.5l-4.7 1.8L12 16l-1.8-4.7L5.5 9.5l4.7-1.8z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/></svg>',
    pin: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 21s-6-5.5-6-11a6 6 0 0112 0c0 5.5-6 11-6 11z"/><circle cx="12" cy="10" r="2"/></svg>',
    expand: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>',
    brain: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M9 4a3 3 0 00-3 3 3 3 0 00-1 5.8V15a3 3 0 003 3 2 2 0 004 0V6a2 2 0 00-3-2z"/><path d="M15 4a3 3 0 013 3 3 3 0 011 5.8V15a3 3 0 01-3 3 2 2 0 01-4 0"/></svg>',
    alert: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M12 3.5L2.5 20h19z"/><path d="M12 10v4.5M12 17.2v.3"/></svg>',
    gauge: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4.5 17a8.5 8.5 0 1115 0"/><path d="M12 13l4-4"/></svg>',
    trail: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="6" cy="6" r="2.2"/><circle cx="18" cy="18" r="2.2"/><path d="M8.2 6H15a3 3 0 010 6H9a3 3 0 000 6h6.8"/></svg>',
    chev: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M6 9l6 6 6-6"/></svg>',
    lock: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 018 0v3"/></svg>',
  };
  for (const k in ICON) ICON[k] = ICON[k].replace("<svg", '<svg aria-hidden="true" focusable="false"');
  // Short names for the violation types (the full titles come from the server).
  const VSHORT = { V1: "Bus stopping", V2: "Speeding", V3: "Kerb parking", V4: "Wrong side", V5: "Solid line", V6: "No helmet", V7: "Lane blocking", V8: "Banned vehicle", V9: "Bus lane", V10: "Erratic", V11: "Near-collision" };
  const vcode = (c) => `<span class="code" data-v="${esc(c)}"${VSHORT[c] ? ` title="${esc(VSHORT[c])}"` : ""}>${esc(c)}</span>`;
  // The code with its name beside it, for places that would otherwise show the bare code.
  const vlabel = (c, title) => `${vcode(c)} <span class="vname">${esc(VSHORT[c] || title || "")}</span>`;
  // Codes the project report keeps out of enforcement (speed): detected, reviewed and shown here, never cited.
  // The server decides and refuses; this only settles what the page offers.
  const isAdvisory = (c) => ((state.meta && state.meta.advisory_codes) || []).includes(c);
  const hasLiveCitation = (v) => !!v.citation_no && v.citation_status !== "withdrawn";
  const STATUS_ICON = { confirmed: ICON.check, rejected: ICON.cross, pending: ICON.clock };
  const STATE_LABEL = { idle: "Idle", starting: "Starting", running: "Running", reconnecting: "Reconnecting", done: "Finished", stopped: "Stopped", error: "Error" };

  // Warnings that change while a camera runs (refreshed on every status message, see updateCamViews)
  function camFlags(st) {
    return (st && st.state === "running" && st.speed_paused ? '<span class="chip reconnecting">Speed check paused</span>' : "") + viewChip(st);
  }
  // Camera movement relative to the view the zones were drawn on (surveillance/camera_motion.py)
  function viewChip(st) {
    const v = st && st.state === "running" && st.view;
    if (!v || v.state === "stable") return "";
    if (v.state === "compensated") return `<span class="chip" title="The picture moved ${esc(v.shift_px)} px (zoom ${esc(v.zoom)}); vehicle positions are mapped back onto the zones">Camera moved: zones re-aligned</span>`;
    if (v.state === "lost") return '<span class="chip reconnecting" title="The view changed so much that the zones no longer match it. Point the camera back or redraw the zones.">View changed: enforcement paused</span>';
    return '<span class="chip" title="The view could not be checked just now (dark / low contrast); the camera is assumed not to have moved">View not verified</span>';
  }
  function statusBadge(s) {
    return `<span class="status-badge ${esc(s)}">${STATUS_ICON[s] || ""}${esc(s[0].toUpperCase() + s.slice(1))}</span>`;
  }
  function stateChip(st) {
    const s = (st && st.state) || "idle";
    return `<span class="chip ${esc(s)}"><span class="dot"></span>${esc(STATE_LABEL[s] || s)}</span>`;
  }
  function when(v) {
    if (v.wall_time) return v.wall_time;
    const t = v.video_time_s || 0;
    return `video ${Math.floor(t / 60)}:${String((t % 60).toFixed(1)).padStart(4, "0")}`;
  }
  function plateChip(v) {
    const st = v.plate_status || "";
    if (st === "read" || st === "partial") return `<span class="plate-chip" title="${esc(v.plate_text_en)}">${esc(v.plate_text)}</span>`;
    if (st === "pending") return '<span class="plate-chip muted">plate…</span>';
    if (st === "unreadable") return '<span class="plate-chip muted" title="Plate not readable in the video">no plate</span>';
    return "";
  }
  function media(p) { return p ? "/media/" + p.split("/").map(encodeURIComponent).join("/") : ""; }
  // A number from a detail field, or null: summary() must never print "undefined" or "NaN".
  const fin = (x) => (x !== null && x !== undefined && x !== "" && Number.isFinite(+x) ? +x : null);
  const n0 = (x) => { const n = fin(x); return n === null ? null : String(Math.round(n)); };
  const n1 = (x) => { const n = fin(x); return n === null ? null : String(Math.round(n * 10) / 10); };
  const joined = (...parts) => parts.filter(Boolean).join(" · ");
  function summary(v) {
    const d = v.details || {};
    switch (v.code) {
      case "V2": {
        const k = n0(d.kph ?? v.kph), lim = n0(d.limit_kph);
        return k && lim ? `${k} km/h in a ${lim} km/h zone` : k ? `${k} km/h, over the limit` : "over the speed limit";
      }
      case "V1": { const s = n0(d.dwell_s); return joined(s ? `stood ${s} s` : "stood outside a bus stop", d.where || (s ? "no bus stop" : "")); }
      case "V3": { const s = n0(d.dwell_s); return joined(s ? `parked ${s} s at the kerb` : "parked at the kerb", d.enforced_because); }
      case "V7": {
        const s = n0(d.dwell_s), p = n0(d.vehicles_passed);
        return joined(s ? `stood ${s} s in a lane` : "stood in a running lane", p ? `${p} vehicles went round` : "");
      }
      case "V4": { const m = n1(d.wrong_way_m); return m ? `${m} m against traffic` : "driving against the traffic"; }
      case "V5": return d.line ? `crossed ${d.line}` : "crossed a solid line";
      case "V6": { const n = n0(d.bare_head_sightings); return n ? `${n} bare-head sighting${n === "1" ? "" : "s"}` : "rider without a helmet"; }
      case "V8": return v.zone ? `banned on ${v.zone}` : "banned on this road";
      case "V9": {
        const m = n0(d.metres_in_lane), s = n0(d.seconds_in_lane);
        return m && s ? `drove ${m} m along the bus lane in ${s} s` : s ? `in the bus lane for ${s} s` : "drove in a bus lane";
      }
      case "V10": {
        const lat = n1(d.lateral_m), win = n1(d.window_s), peak = n1(d.peak_lateral_mps), sp = n0(d.speed_kph);
        const what = lat && win ? `swerved ${lat} m sideways in ${win} s` : lat ? `swerved ${lat} m sideways`
          : peak ? `sideways at up to ${peak} m/s` : "unsafe or erratic movement";
        return joined(what, sp ? `at ${sp} km/h` : "");
      }
      case "V11": {
        const head = d.kind === "collision" ? "collision" : d.kind === "near_collision" ? "near-collision" : "near-collision or collision";
        const other = d.other_cls ? ` with ${d.other_cls}${fin(d.other_tid) !== null ? " #" + d.other_tid : ""}` : "";
        const ttc = n1(d.ttc_s), cl = fin(d.closing_speed_mps), dec = n1(d.decel_mps2);
        return joined(head + other, ttc ? `${ttc} s to impact` : "", cl !== null ? `closing at ${Math.round(cl * 3.6)} km/h` : "", dec ? `braked ${dec} m/s²` : "");
      }
    }
    return v.zone || "";
  }
  const QNAMES = { queue_m: "Queue", speed_kph: "Mean speed", occupancy: "Occupancy", density: "Density", wait_s: "Waiting time" };
  // V10 / V11 start as candidates from motion measurements; the vision-language model decides whether they are real.
  const isCandidate = (v) => { const d = v.details || {}; return d.decided_by === "vlm" || !!d.needs_review; };
  const candidateChip = (v) => (isCandidate(v) ? ' <span class="chip candidate" title="Found from how the vehicle moved, not yet from the pictures. Press Run AI check: it looks at the photographs and says whether it is real.">unconfirmed: AI check needed</span>' : "");
  // Priority for the operator (surveillance/impact.py): a band from the measured impact, history only moves it inside the band.
  function prioChip(v) {
    const p = v.priority, i = v.impact;
    if (!p) return "";
    const scored = !!(i && i.meaningful !== false && i.score !== null && i.score !== undefined);
    if (!scored && p.severity === "low") return `<span class="chip prio none" title="${esc(i ? "The traffic impact could not be measured for this case" : "No traffic impact has been measured for this case")}">not scored</span>`;
    return `<span class="chip prio ${esc(p.severity)}" title="${esc(p.reason)}">${esc(p.severity[0].toUpperCase() + p.severity.slice(1))} ${Math.round(p.priority)}${scored ? "" : " · rule only"}</span>`;
  }

  // The AI check of a case (surveillance/vlm_review.py; staff see it as "AI check", the data still says "qwen_review")
  // is kept in v.vlm. It is advice for the police: verdict, confidence, a note for them, an explanation for the driver
  // and where the case was routed.
  const qwenOf = (v) => (v.vlm && v.vlm.source === "qwen_review" ? v.vlm : null);
  const QWEN_VERDICT = { violation: ["ok", "likely a violation"], unsure: ["warn", "not sure"], not_violation: ["bad", "probably not a violation"] };
  const QWEN_ROUTE = { auto_issued: ["ok", "Citation issued automatically"], police: ["warn", "Waiting for the police"],
                       police_not_violation: ["warn", "Police: the AI check thinks it is not a violation"] };
  function qwenChip(v) {
    const x = qwenOf(v);
    if (!x) return "";
    if (x.error) return `<span class="chip warn" title="${esc(x.error)}">AI check: no answer</span>`;
    const [cls, label] = QWEN_VERDICT[x.verdict] || QWEN_VERDICT.unsure;
    return `<span class="chip ${cls}" title="The AI check is advice only. ${esc(x.police_note || "")}">AI check: ${label} ${Math.round((x.confidence || 0) * 100)}%</span>`;
  }
  // How sure, in words: the percentage stays in the detailed notes.
  const sureWord = (c) => (c >= 0.8 ? "high confidence" : c >= 0.5 ? "medium confidence" : "low confidence");
  // One plain line for the review screen: what the AI check (either kind) made of the case. [box class, text]
  function aiLine(v) {
    if (v.vlm_status === "pending") return ["pending", "AI check: looking at the photos now…"];
    const x = v.vlm;
    if (!x) return ["", "AI check: not run for this case yet. Press Run AI check above, or decide from the photos."];
    if (x.source === "qwen_review") {
      if (x.error) return ["warn", "AI check: no answer for this case. Decide from the photos."];
      const [cls] = QWEN_VERDICT[x.verdict] || QWEN_VERDICT.unsure;
      const words = { violation: "likely a violation", not_violation: "probably not a violation" }[x.verdict] || "not sure";
      return [cls, `AI check: ${words}${x.verdict in { violation: 1, not_violation: 1 } ? ` (${sureWord(x.confidence || 0)})` : ""}`];
    }
    if (!x.ok) return ["warn", "AI check: could not look at this case. Decide from the photos."];
    if (x.decided_by === "prescreen" || x.decided_by === "screen") return ["warn", "AI check: only a quick screen, no full check. Look at the photos yourself."];
    const words = { supported: ["ok", "likely a violation"], contradicted: ["bad", "probably not a violation"] }[x.assessment];
    return words ? [words[0], `AI check: ${words[1]} (${sureWord(x.confidence || 0)})`] : ["warn", "AI check: not sure"];
  }
  function qwenBlock(x) {
    const [cls, label] = QWEN_VERDICT[x.verdict] || QWEN_VERDICT.unsure;
    const route = QWEN_ROUTE[x.route];
    const part = (name, text) => (text ? `<div class="vlm-part"><span>${name}</span><p>${esc(text)}</p></div>` : "");
    return `<div class="vlm-box ${x.error ? "warn" : cls}">
      <div class="vlm-head">${ICON.brain}<b>AI check: ${x.error ? "no answer" : label}</b>
        ${x.error ? "" : `<span class="vlm-conf">confidence ${Math.round((x.confidence || 0) * 100)}%</span>`}
        <span class="spacer"></span>${route ? `<span class="chip ${route[0]}">${esc(route[1])}</span>` : ""}</div>
      ${x.error ? `<div class="vlm-overruled">${esc(x.error)}</div>` : ""}
      ${part("For the police", x.police_note)}
      ${part("Told to the driver", x.driver_explanation)}
      ${x.route_reason ? part("Why this route", x.route_reason) : ""}
      <div class="small muted vlm-foot">AI check${x.model ? ` (model: ${esc(x.model)})` : ""} · ${x.reviewed_at ? esc(x.reviewed_at.replace("T", " ")) + " · " : ""}Written by an AI model from the photographs.
        It is advice only: nothing is dropped because of it, and a police officer can confirm or reject any case.</div></div>`;
  }

  function toast(msg, kind = "", onclick = null, ms = 5000) {
    const t = document.createElement("div");
    t.className = "toast " + kind;
    t.innerHTML = `<button type="button" class="toast-close" aria-label="Dismiss">×</button>${msg}`;
    t.querySelector(".toast-close").addEventListener("click", (e) => { e.stopPropagation(); t.remove(); });
    if (onclick) t.addEventListener("click", () => { onclick(); t.remove(); });
    $("#toasts").appendChild(t);
    setTimeout(() => t.remove(), kind === "error" ? Math.max(ms, 10000) : ms);   // an error needs time to be read
    return t;
  }
  let undoToast = null;      // the one "Case … confirmed. [Undo]" on screen; a newer decision replaces it
  const fail = (e) => toast(esc(e.message || e), "error");

  let modalSeq = 0;
  function modal(html, cls = "", onClose = null) {
    const back = document.createElement("div");
    const opener = document.activeElement;
    back.className = "modal-back";
    back.innerHTML = `<div class="modal ${cls}" role="dialog" aria-modal="true" tabindex="-1">${html}</div>`;
    const box = back.firstElementChild, head = box.querySelector("h2");
    if (head) { head.id = head.id || `modal-title-${++modalSeq}`; box.setAttribute("aria-labelledby", head.id); }
    $$("[data-close]", back).forEach((b) => { if (!b.textContent.trim()) b.setAttribute("aria-label", "Close"); });
    document.body.appendChild(back);
    box.focus();
    const close = () => {
      back.remove(); document.removeEventListener("keydown", onKey); if (onClose) onClose();
      if (opener && opener.isConnected && opener.focus) opener.focus();
    };
    const onKey = (e) => { if (e.key === "Escape") close(); };
    document.addEventListener("keydown", onKey);
    back.addEventListener("mousedown", (e) => { if (e.target === back) close(); });
    $$("[data-close]", back).forEach((b) => b.addEventListener("click", close));
    return { el: back.firstElementChild, close };
  }

  function confirmBox(text, okLabel = "Delete") {
    return new Promise((resolve) => {
      let answer = false;
      const m = modal(`<div class="modal-head"><h2>Are you sure?</h2></div><p class="secondary">${text}</p>
        <div class="row" style="justify-content:flex-end"><button class="btn" type="button" data-close>Cancel</button><button class="btn bad" type="button" id="ok">${esc(okLabel)}</button></div>`,
        "", () => resolve(answer));
      $("#ok", m.el).onclick = () => { answer = true; m.close(); };
    });
  }

  // ------------------------------------------------------------------ app state, live events
  const state = { meta: null, status: {}, pending: 0, sse: null, page: null, me: null };
  // Hiding a control is a courtesy to the user, not a security measure: the server refuses the request
  // regardless of what the page chose to draw.
  const isAdmin = () => state.me && state.me.role === "admin";
  const EMBEDDED = new Set(["map", "city", "corridor", "query", "storage", "passed", "payments"]);
  // ANALYSIS_BACKEND=runpod: videos are analysed on the GPU service (web/gpu.js), so the controls that start, stop or
  // set up a camera on this machine are not offered. The server answers 410 to them anyway.
  // Signed out there is no /api/meta; the page itself says which kind of analysis the server runs (server.py index).
  const gpuMode = () => (state.meta ? state.meta.analysis_backend === "runpod" : document.documentElement.dataset.analysis === "runpod");
  const signedIn = () => !!(state.me && state.me.signed_in);
  const listeners = new Set(); // page-level handlers for live messages

  function connectEvents() {
    if (state.sse) state.sse.close();            // signed in again after a session ended: one stream, not two
    const es = new EventSource("/api/events");
    state.sse = es;
    es.onopen = () => { $("#sse-dot").classList.add("on"); $("#sse-text").textContent = "Live updates on"; };
    es.onerror = () => { $("#sse-dot").classList.remove("on"); $("#sse-text").textContent = "Live updates paused, reconnecting…"; };
    es.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      if (msg.type === "violation") {
        const v = msg.violation;
        state.pending += 1;
        renderPendingCount();
        toast(`<b>${esc(v.code)} ${esc(v.title)}</b><br><span class="muted">${esc(v.cls)} · ${esc(v.camera_name)} · ${esc(summary(v))}</span>`,
          "violation", () => go(`#/review/${v.id}`));
      }
      if (msg.type === "autozone" && ["done", "error"].includes(msg.status.state)) {
        const ok = msg.status.state === "done";
        toast(ok ? `<b>Zones learned automatically</b><br><span class="muted">${esc(msg.status.message)}</span>`
          : `<b>Automatic zone setup failed</b><br><span class="muted">${esc(msg.status.message)}</span>`, ok ? "ok" : "error",
          () => go(`#/camera/${msg.camera_id}`), 9000);
      }
      if (msg.type === "plate") {  // a feed item on any page gets its plate as soon as it is read
        $$(`.feed-item[data-vid="${msg.violation.id}"]`).forEach((el) => { el.outerHTML = feedItem(msg.violation); });
      }
      if (msg.type === "dispute") refreshDisputes();
      listeners.forEach((fn) => fn(msg));
    };
  }

  async function refreshPending() {
    try {
      const r = await api("/api/violations?status=pending&limit=1");
      state.pending = r.total;
      renderPendingCount();
    } catch (e) { /* server restarting */ }
  }
  function renderPendingCount() {
    const el = $("#pending-count");
    el.textContent = state.pending;
    el.classList.toggle("hidden", !state.pending);
    const bell = $("#bell-count");
    if (bell) bell.textContent = state.pending ? (state.pending > 99 ? "99+" : state.pending) : "";
    const b = $("#bell");
    if (b) b.setAttribute("aria-label", state.pending ? `${state.pending} case${state.pending === 1 ? "" : "s"} waiting for review` : "No cases waiting for review");
  }

  // Open disputes waiting for a decision: the badge in the nav, like Review's.
  async function refreshDisputes() {
    try {
      const r = await api("/api/disputes?status=open&limit=1");
      const el = $("#dispute-count");
      el.textContent = r.open;
      el.classList.toggle("hidden", !r.open);
    } catch (e) { /* server restarting */ }
  }

  // Poll camera status while a page shows cameras; pages register an update callback.
  let statusTimer = null;
  function pollStatus(fn) {
    clearInterval(statusTimer);
    const tick = async () => {
      try { state.status = await api("/api/status"); fn(state.status); } catch (e) { /* ignore */ }
    };
    tick();
    statusTimer = setInterval(tick, 1500);
  }

  // ------------------------------------------------------------------ router
  let cleanups = [];
  let leaveGuard = null, currentHash = location.hash;
  function onLeave(fn) { cleanups.push(fn); }
  function setLeaveGuard(fn) { leaveGuard = fn; }
  function go(hash) { if (location.hash === hash) route(); else location.hash = hash; }

  async function route() {
    if (leaveGuard && location.hash !== currentHash && !leaveGuard()) {
      history.replaceState(null, "", currentHash); // stay on the page
      return;
    }
    leaveGuard = null;
    currentHash = location.hash;
    cleanups.forEach((fn) => { try { fn(); } catch (e) { /* ignore */ } });
    cleanups = [];
    listeners.clear();
    clearInterval(statusTimer);
    $$("img.stream").forEach((img) => { img.src = ""; }); // close MJPEG connections
    const parts = location.hash.replace(/^#\/?/, "").split("?")[0].split("/").filter(Boolean);  // "?…" = page options
    const main = $("#main");
    main.innerHTML = "";
    const name = parts[0] || "dashboard";
    $(".content").classList.toggle("embed", EMBEDDED.has(name));
    document.body.dataset.page = name;
    $$("#nav a").forEach((a) => {
      const on = a.dataset.route === (name === "camera" ? "cameras" : name);
      a.classList.toggle("active", on);
      if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    try {
      if (EMBEDDED.has(name)) pageEmbedded(main, name);
      else if (name === "dashboard") await pageDashboard(main);
      else if (name === "cameras") await pageCameras(main);
      else if (name === "camera" && parts[2] === "zones") {
        if (!isAdmin()) { go(`#/camera/${+parts[1]}`); return; }   // the zone editor edits cameras: administrators only
        await window.Editor.render(main, +parts[1], App);
      }
      else if (name === "camera") await pageCamera(main, +parts[1]);
      else if (name === "review") await pageReview(main, parts[1] ? +parts[1] : null);
      else if (name === "disputes") await pageDisputes(main, parts[1] ? +parts[1] : null);
      else if (name === "vehicles") await pageVehicles(main, parts[1] ? +parts[1] : null);
      else if (name === "admin") await pageAdmin(main);
      else if (name === "stats") await pageStats(main);
      else main.innerHTML = `<div class="empty">This page does not exist. <a href="#/">Go to the dashboard</a></div>`;
    } catch (e) {
      if (e && e.signedOut) { signedOutPage(main, name); return; }
      main.innerHTML = `<div class="card errors">Could not load this page: ${esc(e.message)}
        <div style="margin-top:10px"><button class="btn small" type="button" id="retry-page">Try again</button></div></div>`;
      const again = $("#retry-page");
      if (again) again.onclick = () => route();
    }
  }

  // ------------------------------------------------------------------ camera tile (dashboard + camera page)
  const LEARNING = ["starting", "observing", "analysing"];
  const isLearning = (st) => !!(st && st.learning && LEARNING.includes(st.learning.state));
  const zonesReady = (cam, st) => cam.zones_ready || !!(st && st.learning && st.learning.state === "done" && st.learning.version);
  function camView(cam, st, big = false) {
    const live = st && ["running", "starting", "reconnecting"].includes(st.state);
    const learn = isLearning(st);
    const L = learn ? st.learning : null;
    const idleText = gpuMode() ? "Analysed on the GPU service"
      : learn ? `Learning the road layout from traffic…<br><span class="small">${esc(L.message || "")}</span>`
      : cam.zones_ready ? (st && st.state === "done" ? "Analysis finished" : "Not running")
      : "Set up the road zones to start: learn them automatically or draw them";
    const inner = live
      ? `<img class="stream" alt="Live view of ${esc(cam.name)}" src="/api/cameras/${cam.id}/stream?ts=${Date.now()}">`
      : `${cam.kind === "file" ? `<img class="poster" alt="" src="/api/cameras/${cam.id}/frame?t=5" loading="lazy" onerror="this.remove()">` : ""}
        <div class="placeholder">${ICON.cam.replace("<svg", '<svg width="40" height="40"')}<br>${idleText}</div>`;
    const p = learn ? L.progress : st && st.progress;
    const prog = p != null ? `<div class="progress${learn ? " learn" : ""}"><div style="width:${(p * 100).toFixed(1)}%"></div></div>` : "";
    return `<div class="cam-view${big ? " big" : ""}" data-cam-view="${cam.id}" data-live="${live ? 1 : 0}" data-learn="${learn ? 1 : 0}">${inner}
      <div class="overlay-top">${learn ? `<span class="chip learning"><span class="dot"></span>Learning zones ${Math.round((L.progress || 0) * 100)}%</span>` : stateChip(st)}
        <span class="spacer"></span>${cam.zone_mode === "auto" ? '<span class="chip">Auto zones</span>' : ""}<span class="cam-flags">${camFlags(st)}</span></div></div>${prog}`;
  }
  function camStatsText(cam, st) {
    if (isLearning(st)) return st.learning.message || "Learning the zones";
    if (st && st.learning && st.learning.state === "error" && !cam.zones_ready) return "Automatic zones failed: " + st.learning.message;
    if (!st || st.state === "idle") return gpuMode() ? "Video analysed on the GPU" : cam.kind === "file" ? "Video file" : "Live camera";
    const parts = [];
    if (st.fps) parts.push(`${st.fps} FPS`);
    if (st.speed_x) parts.push(`${st.speed_x}× real time`);
    if (cam.kind === "live" && st.lag != null && st.state === "running") parts.push(`lag ${st.lag}s`);
    if (st.tracks != null && st.state === "running") parts.push(`${st.tracks} vehicles`);
    if (st.progress != null && st.state === "running") parts.push(`${Math.round(st.progress * 100)}%`);
    if (st.message && st.state !== "running") parts.push(st.message);
    return parts.join(" · ");
  }
  function camButtons(cam, st) {
    if (gpuMode()) return "";
    const running = st && ["running", "starting", "reconnecting"].includes(st.state);
    if (isLearning(st)) return isAdmin() ? `<button class="btn small" data-act="cancel-learn" data-id="${cam.id}">${ICON.stop}Cancel learning</button>` : "";
    const startLabel = cam.kind === "file" ? (st && st.state === "done" ? "Analyse again" : "Analyse video") : "Start live";
    if (!running && !zonesReady(cam, st)) {
      if (!isAdmin()) return '<span class="small muted">Zones not set up: ask an administrator</span>';
      return `<button class="btn small primary" data-act="learn" data-id="${cam.id}">${ICON.auto}Learn zones automatically</button>
        <a class="btn small" href="#/camera/${cam.id}/zones">${ICON.zones}Draw zones</a>`;
    }
    return `${running
      ? `<button class="btn small" data-act="stop" data-id="${cam.id}">${ICON.stop}Stop</button>`
      : `<button class="btn small primary" data-act="start" data-id="${cam.id}">${ICON.play}${startLabel}</button>`}
      ${isAdmin() ? `<a class="btn small" href="#/camera/${cam.id}/zones">${ICON.zones}Zones</a>` : ""}`;
  }
  async function camAction(act, id) {
    try {
      if (act === "start") { await api(`/api/cameras/${id}/start`, { method: "POST" }); toast("Starting the camera…", "ok", null, 2500); }
      if (act === "stop") { await api(`/api/cameras/${id}/stop`, { method: "POST" }); }
      if (act === "learn") {
        await api(`/api/cameras/${id}/auto-zones`, { method: "POST", body: { apply: true, start: true } });
        toast("Learning the road layout from traffic. The camera starts by itself when the zones are ready.", "ok", null, 5000);
      }
      if (act === "cancel-learn") { await api(`/api/cameras/${id}/auto-zones`, { method: "DELETE" }); }
    } catch (e) { fail(e); }
  }
  function bindCamButtons(root) {
    root.addEventListener("click", (e) => {
      const b = e.target.closest("[data-act]");
      if (b && ["start", "stop", "learn", "cancel-learn"].includes(b.dataset.act)) camAction(b.dataset.act, +b.dataset.id);
    });
  }
  // Re-render a camera's view when its running state changes; otherwise only update the text.
  function updateCamViews(cams, status) {
    cams.forEach((cam) => {
      const st = status[cam.id];
      $$(`[data-cam-view="${cam.id}"]`).forEach((view) => {
        const live = st && ["running", "starting", "reconnecting"].includes(st.state) ? "1" : "0";
        const learn = isLearning(st) ? "1" : "0";
        if (learn === "1") {
          const chip = view.querySelector(".chip.learning");
          if (chip) chip.lastChild.textContent = `Learning zones ${Math.round((st.learning.progress || 0) * 100)}%`;
          const sm = view.querySelector(".placeholder .small");
          if (sm) sm.textContent = st.learning.message || "";
          const bar = view.nextElementSibling && view.nextElementSibling.querySelector(":scope > div");
          if (bar) bar.style.width = ((st.learning.progress || 0) * 100).toFixed(1) + "%";
        }
        if (view.dataset.learn !== learn || (learn === "0" && (view.dataset.live !== live || !view.querySelector(".chip." + (st ? st.state : "idle"))))) {
          const old = view.querySelector("img.stream");
          if (old) old.src = "";
          const tmp = document.createElement("div");
          tmp.innerHTML = camView(cam, st, view.classList.contains("big"));
          const oldProg = view.nextElementSibling && view.nextElementSibling.classList.contains("progress") ? view.nextElementSibling : null;
          if (oldProg) oldProg.remove();
          view.replaceWith(...tmp.childNodes);
        } else {
          const flags = view.querySelector(".cam-flags"), html = camFlags(st);
          if (flags && flags.innerHTML !== html) flags.innerHTML = html;
          const bar = view.nextElementSibling && view.nextElementSibling.querySelector(":scope > div");
          if (bar && st.progress != null) bar.style.width = (st.progress * 100).toFixed(1) + "%";
          else if (!bar && st && st.progress != null) view.insertAdjacentHTML("afterend", `<div class="progress"><div style="width:${(st.progress * 100).toFixed(1)}%"></div></div>`);
        }
      });
      // status text and buttons can sit outside the view's card (camera page header): find them by camera id
      $$(`[data-cam-stats="${cam.id}"]`).forEach((meta) => { meta.textContent = camStatsText(cam, st); });
      const key = (st ? st.state : "idle") + (isLearning(st) ? "-learn" : "") + (zonesReady(cam, st) ? "-z" : "");
      $$(`[data-cam-btns="${cam.id}"]`).forEach((btns) => {
        if (btns.dataset.state !== key) { btns.innerHTML = camButtons(cam, st); btns.dataset.state = key; }
      });
    });
  }

  function feedItem(v, isNew) {
    const n = 1 + (v.crop ? 1 : 0) + (v.evidence || []).length + (v.clip ? 1 : 0) + (v.plate_img ? 1 : 0);
    return `<a class="feed-item${isNew ? " new" : ""}" href="#/review/${v.id}" data-vid="${v.id}" data-code="${esc(v.code)}">
      <img src="${media(v.crop || v.snapshot)}" alt="" loading="lazy" width="76" height="56">
      <div class="feed-body"><div class="t">${vcode(v.code)} ${esc(v.title)}${statusBadge(v.status)}</div>
      <div class="m">${esc(v.cls)} · ${esc(summary(v))} ${plateChip(v)}${candidateChip(v)}</div>
      <div class="m">${ICON.pin.replace("<svg", '<svg class="i"')}${esc(v.camera_name)} · ${esc(when(v))} · ${n} picture${n === 1 ? "" : "s"} &amp; clips</div></div></a>`;
  }

  // ------------------------------------------------------------------ live traffic state (surveillance/traffic_state.py)
  function trafficHtml(t) {
    if (!t || !t.running) return `<div class="small muted">${esc((t && t.message) || "Not running")}</div>`;
    const zs = Object.entries(t.zones || {});
    if (!zs.length) return '<div class="small muted">No road zone measured yet.</div>';
    const num = (x, f) => (fin(x) === null ? "–" : f(+x));
    return zs.map(([name, z]) => `<div class="tz"><div class="tz-head"><b>${esc(name)}</b><span class="muted small">${z.vehicles} in view</span></div>
      <div class="tz-nums"><span><i>Queue</i>${num(z.queue_m, (x) => Math.round(x) + " m")}</span><span><i>Speed</i>${num(z.speed_kph, (x) => Math.round(x) + " km/h")}</span>
        <span><i>Occupancy</i>${num(z.occupancy, (x) => Math.round(x * 100) + "%")}</span><span><i>Density</i>${num(z.density, (x) => Math.round(x))}<small>/km/lane</small></span>
        <span><i>Waiting</i>${num(z.wait_s, (x) => Math.round(x) + " s")}</span></div>
      <div class="small muted">${z.baseline && z.baseline.source === "history" ? `compared with ${z.baseline.days} day(s) of this time of day` : "no time-of-day baseline yet: events are compared with the minutes before them"}</div></div>`).join("");
  }
  // Poll the traffic endpoint of every running camera every few seconds, only while the tab is visible.
  function watchTraffic(render, ms = 4000) {
    const tick = async () => {
      if (document.hidden) return;
      const running = Object.entries(state.status).filter(([, st]) => st && st.state === "running").map(([id]) => +id);
      const ids = new Set($$("[data-traffic]").map((el) => +el.dataset.traffic));
      for (const id of ids) {
        try { render(id, running.includes(id) ? await api(`/api/cameras/${id}/traffic`) : null); } catch (e) { /* ignore */ }
      }
    };
    const timer = setInterval(tick, ms);
    onLeave(() => clearInterval(timer));
    setTimeout(tick, 1800);
  }
  const drawTraffic = (id, t) => $$(`[data-traffic="${id}"]`).forEach((el) => {
    el.classList.toggle("hidden", !t && el.dataset.hide === "1");
    el.innerHTML = trafficHtml(t);
  });

  // ------------------------------------------------------------------ dashboard
  // The map, 3D city, Ask, Storage, Passed vehicles and Fines & payments are pages of their own; they open inside the
  // control room's main area so the menu and the top bar stay. Each page hides its own "Back to dashboard" link and
  // sign-out box there, and asks this page to show the sign-in popup (authgate.js). "#/query?q=…" passes the "?…" on.
  function pageEmbedded(main, name) {
    if (name === "payments" && signedIn() && !isAdmin()) {
      main.innerHTML = `<div class="card errors">Fines &amp; payments is for administrators. Ask an administrator if you need it.</div>`;
      $(".content").classList.remove("embed");
      return;
    }
    const opts = location.hash.split("?")[1];
    const f = document.createElement("iframe");
    f.className = "embed-frame";
    f.title = $(`#nav a[data-route="${name}"]`)?.textContent.trim() || name;
    f.src = "/" + name + (opts ? "?" + opts : "");
    main.append(f);
  }

  // Signed out, every page of the dashboard is its heading and a sign-in prompt: no request is made for its data.
  const PAGE_TITLE = { dashboard: "Control room", cameras: "Cameras", camera: "Camera", review: "Review", disputes: "Disputes",
                       vehicles: "Vehicle journeys", admin: "Accounts", stats: "Statistics" };
  function signedOutPage(main, name) {
    main.innerHTML = `<div class="page-head"><div><h1>${esc(PAGE_TITLE[name] || "Traffic Surveillance")}</h1></div></div><div id="locked"></div>`;
    AuthGate.prompt($("#locked"), "Sign in as traffic police or staff to see this page. Cases, number plates and evidence are shown only to signed-in staff.");
  }

  // Signed out, the control room shows its shape without its data: the public map (where the cameras are), and beside
  // and below it a blurred preview of the overview drawn from made-up numbers (web/preview.js), under a sign-in card.
  // The preview is inert (aria-hidden, no tab stops, no links) and nothing is requested for it.
  function pageDashboardVisitor(main) {
    const blurred = (html) => `<div class="preview" aria-hidden="true" inert>${html}</div>`;
    main.innerHTML = `
      <div class="dash-top">
        <section class="landing" id="landing" aria-label="Cameras on the map"></section>
        <section class="dash-stats preview-zone preview-side" aria-label="Statistics (staff only)">
          ${blurred(window.Preview ? window.Preview.stats() : "")}
          <div class="preview-badge">${ICON.lock}<span>Live numbers are for signed-in staff</span></div>
        </section>
      </div>
      <section class="preview-zone preview-main" aria-labelledby="cta-h">
        ${blurred(window.Preview ? window.Preview.dashboard() : "")}
        <div class="preview-cta card">
          <h1 id="cta-h">The control room</h1>
          <p>Traffic police and administrators see the cameras, the cases they find, number plates, evidence and the
            statistics here. Behind this card is a blurred sample made of invented data.</p>
          <button class="btn primary" type="button" id="cta-signin">Sign in</button>
          <p class="small muted">Sign-in is by invitation. A driver sees their own citations on the driver portal.</p>
        </div>
      </section>`;
    $("#cta-signin").onclick = () => AuthGate.require().catch(() => { /* cancelled */ });
    if (window.Landing) window.Landing.mount($("#landing"), { signedIn: false });
  }

  // ---- pieces of the overview
  const LIVE_STATES = ["running", "starting", "reconnecting"];
  const isLive = (st) => !!st && LIVE_STATES.includes(st.state);
  const dhakaTime = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Dhaka", hour: "2-digit", minute: "2-digit", hour12: false });
  const dhakaSecs = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Dhaka", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  function statePill(st) {
    const s = (st && st.state) || "idle";
    const cls = isLive(st) ? (s === "running" ? "good" : "warn") : s === "error" ? "bad" : "idle";
    return `<span class="pill ${cls}">${cls === "good" ? '<span class="dot"></span>' : ""}${esc(STATE_LABEL[s] || s)}</span>`;
  }
  const SEVERITY = ["low", "medium", "high", "critical"];
  function severityMeter(v) {
    const sev = (v.priority && v.priority.severity) || "low";
    const n = SEVERITY.indexOf(sev) + 1 || 1;
    return `<span class="sev sev-${esc(sev)}" title="${esc((v.priority && v.priority.reason) || "")}">
      <span class="sev-bars" aria-hidden="true">${SEVERITY.map((_, i) => `<i${i < n ? ' class="on"' : ""}></i>`).join("")}</span>
      <span>Severity: ${esc(sev[0].toUpperCase() + sev.slice(1))}</span></span>`;
  }
  // One sentence about the case: the AI check's summary when it has one, otherwise the measured facts.
  function caseSentence(v) {
    const x = v.vlm;
    if (x && x.summary && !x.error) return x.summary;
    if (x && x.police_note && !x.error) return x.police_note;
    const s = summary(v);
    return `${v.cls ? v.cls + ": " : ""}${s || v.title}.`;
  }
  function caseCard(v) {
    if (!v) return `<header class="ins-head"><span class="ins-title">${ICON.alert}Latest case</span></header>
      <div class="ins-empty">No violations yet. The newest one appears here the moment a camera or video detects it.</div>`;
    const plate = v.plate_status === "read" || v.plate_status === "partial" ? plateChip(v) : `<span class="muted">${v.plate_status === "pending" ? "being read" : "not readable"}</span>`;
    return `<header class="ins-head"><span class="ins-title">${ICON.alert}Latest case</span><span class="spacer"></span>
        <span class="muted small">Case ${esc(v.id)}</span></header>
      <div class="case-title"><h3>${esc(v.title)}</h3>${severityMeter(v)}</div>
      <div class="case-body">
        <div class="case-left">
          ${v.crop || v.snapshot ? `<button type="button" class="case-shot" data-zoom="${esc(media(v.snapshot || v.crop))}" aria-label="Show the full picture"><img src="${media(v.crop || v.snapshot)}" alt="Vehicle in case ${esc(v.id)}" loading="lazy"></button>` : ""}
          <p class="case-sum">${esc(caseSentence(v))}</p>
        </div>
        <dl class="facts">
          <div><dt>Rule</dt><dd>${vlabel(v.code, v.title)}</dd></div>
          <div><dt>Vehicle</dt><dd>${esc(v.cls || "–")}</dd></div>
          <div><dt>Plate</dt><dd>${plate}</dd></div>
          <div><dt>Camera</dt><dd>${esc(v.camera_name || "–")}</dd></div>
          ${v.zone ? `<div><dt>Zone</dt><dd>${esc(v.zone)}</dd></div>` : ""}
          <div><dt>Seen</dt><dd>${esc(when(v))}</dd></div>
        </dl>
      </div>
      <div class="ins-foot"><a class="btn small primary" href="#/review/${v.id}">Open case</a><a class="btn small ghost" href="/notice/${v.id}" target="_blank" rel="noopener">Notice</a></div>`;
  }
  // Where a case stands, step by step: camera, plate, AI check, police, citation, payment.
  function trailRows(v) {
    const ps = v.plate_status;
    const plate = ps === "read" ? ["good", "Read"] : ps === "partial" ? ["warn", "Partly read"] : ps === "pending" ? ["warn", "Reading"]
      : ps === "unreadable" ? ["bad", "Not readable"] : ["idle", "Not tried"];
    const [aiCls, aiText] = aiLine(v);
    const ai = v.vlm_status === "pending" ? ["warn", "Checking"] : !v.vlm ? ["idle", "Not run"]
      : aiCls === "ok" ? ["good", "Likely real"] : aiCls === "bad" ? ["bad", "Doubtful"] : ["warn", "Not sure"];
    const police = v.status === "confirmed" ? ["good", "Confirmed"] : v.status === "rejected" ? ["bad", "Rejected"] : ["warn", "Waiting"];
    const cs = v.citation_status;
    const cite = cs === "paid" || cs === "issued" ? ["good", "Issued"] : cs === "withdrawn" ? ["idle", "Withdrawn"]
      : isAdvisory(v.code) ? ["idle", "Advisory only"] : v.status === "rejected" ? ["idle", "None"] : ["idle", "Not yet"];
    const pay = cs === "paid" ? ["good", "Paid"] : cs === "issued" ? ["warn", "Due"] : ["idle", "–"];
    return [
      ["Detected by camera", ["good", "Done"], v.camera_name],
      ["Number plate", plate, ps === "read" || ps === "partial" ? v.plate_text_en || "" : ""],
      ["AI check", ai, v.vlm && v.vlm_status !== "pending" ? aiText.replace(/^AI check: /, "") : ""],
      ["Police review", police, v.reviewed_by_name || ""],
      ["Citation", cite, v.citation_no || ""],
      ["Fine payment", pay, v.citation_fine_bdt ? `${v.citation_fine_bdt} taka` : ""],
    ];
  }
  function trailCard(v) {
    if (!v) return `<header class="ins-head"><span class="ins-title">${ICON.trail}Case trail</span></header>
      <div class="ins-empty">Each case moves from the camera to the AI check, the police and the citation. Its steps show here.</div>`;
    return `<header class="ins-head"><span class="ins-title">${ICON.trail}Case trail</span><span class="spacer"></span>
        <span class="muted small">Case ${esc(v.id)}</span></header>
      <ol class="trail">${trailRows(v).map(([name, [cls, label], note]) => `
        <li class="${cls}"><span class="trail-name">${esc(name)}${note ? `<small title="${esc(note)}">${esc(note)}</small>` : ""}</span>
          <span class="pill ${cls}">${esc(label)}</span></li>`).join("")}</ol>`;
  }

  // ---- the numbers beside the map: the corridor (vehicles, journeys, plates) and the enforcement queue
  const nf = (n) => (n === null || n === undefined ? "–" : Number(n).toLocaleString("en-GB"));
  function stat(label, value, sub, href, id) {
    const tag = href ? "a" : "div";
    return `<${tag} class="stat"${href ? ` href="${href}"` : ""}><span class="stat-label">${label}</span>
      <b class="stat-val"${id ? ` id="${id}"` : ""}>${value}</b>${sub ? `<span class="stat-sub">${sub}</span>` : ""}</${tag}>`;
  }
  function corridorTiles(c) {
    if (!c || !c.available) return "";
    const day = c.recorded && c.recorded.start ? new Date(c.recorded.start).toLocaleDateString("en-GB", { timeZone: "Asia/Dhaka", day: "numeric", month: "short", year: "numeric" }) : "";
    const span = c.recorded && c.recorded.start ? `${c.recorded.start.slice(11, 16)}–${c.recorded.end.slice(11, 16)}` : "";
    const legs = c.journeys.filter((j) => j.adjacent).slice(0, 2);
    const three = c.seen_by[String(c.cameras.length)] || 0;
    const top = Object.entries(c.classes || {}).filter(([k]) => k !== "?").sort((a, b) => b[1] - a[1]);
    return `<div class="stat-group"><div class="stat-head"><h2>Corridor</h2><span class="muted small">${esc(c.cameras.map((x) => x.name).join(" → "))} · ${esc(day)}, ${esc(span)}</span></div>
      <div class="stat-grid">
        ${stat("Vehicles tracked", nf(c.vehicles), `${nf(c.sightings)} sightings at ${c.cameras.length} footbridges`, "#/passed")}
        ${stat("Followed across cameras", nf(c.followed), `${nf(three)} at all ${c.cameras.length} · ${nf(c.links)} links`, "#/corridor?panel=journeys")}
        ${legs.map((j) => stat(`${esc(j.from_name)} → ${esc(j.to_name)}`, `${Math.round(j.travel_s)}<small>s</small>`,
            `median ${j.kmh.toFixed(1)} km/h · ${nf(j.vehicles)} vehicles`, "#/corridor?panel=journeys")).join("")}
        ${stat("Plates read", nf(c.plates), `${c.vehicles ? Math.round((100 * c.plates) / c.vehicles) : 0}% of the vehicles`, "#/passed")}
        ${top.length ? stat("Most seen", esc(top[0][0]), top.slice(0, 3).map(([k, n]) => `${esc(k)} ${nf(n)}`).join(" · "), "#/passed") : ""}
      </div></div>`;
  }

  async function pageDashboard(main) {
    if (!signedIn()) return pageDashboardVisitor(main);
    const [cams, recent, today, week, all, disp, corridor] = await Promise.all([
      api("/api/cameras"), api("/api/violations?limit=40"), api("/api/stats?days=1&basis=detected"),
      api("/api/stats?days=7&basis=detected"), api("/api/stats?days=36500&include_rejected=true"),
      api("/api/disputes?status=open&limit=1").catch(() => ({ open: 0 })), api("/api/corridor/summary").catch(() => null)]);
    const gpu = gpuMode();
    const byStatus = Object.fromEntries(all.by_status.map((r) => [r.status, r.n]));
    const reviewed = (byStatus.confirmed || 0) + (byStatus.rejected || 0);
    const precision = reviewed ? Math.round((100 * (byStatus.confirmed || 0)) / reviewed) + "%" : "–";
    const todayN = today.by_code.reduce((a, r) => a + r.n, 0);
    const allBy = Object.fromEntries(all.by_code.map((r) => [r.code, r.n]));
    const todayBy = Object.fromEntries(today.by_code.map((r) => [r.code, r.n]));
    const rules = Object.values(state.meta.rules).sort((a, b) => a.code.localeCompare(b.code, "en", { numeric: true }));
    const coverage = (code) => {
      const withZones = cams.filter((c) => c.zones_ready);
      const on = withZones.filter((c) => c.rules && !c.rules[code]);
      if (!withZones.length) return { on: 0, text: "no camera set up" };
      if (on.length) return { on: on.length, text: `on ${on.length} of ${withZones.length} camera${withZones.length === 1 ? "" : "s"}` };
      const why = withZones[0].rules ? withZones[0].rules[code] : "";
      return { on: 0, text: "off: " + why };
    };
    const plates = recent.items.filter((v) => v.plate_status === "read" || v.plate_status === "partial").length;
    let latest = recent.items[0] || null;

    // the camera shown in the left panel: the last one picked here, else the first
    let sel = null;
    try { sel = +localStorage.getItem("dash.cam") || null; } catch (e) { /* storage blocked */ }
    if (!cams.some((c) => c.id === sel)) sel = cams.length ? cams[0].id : null;
    const camOf = (id) => cams.find((c) => c.id === id);
    const tabFromHash = (location.hash.split("?")[1] || "").match(/(?:^|&)tab=(\w+)/);
    let tab = tabFromHash && ["overview", "live", "alerts"].includes(tabFromHash[1]) ? tabFromHash[1] : "overview";
    const TABS = [["overview", "Overview"], ["live", gpu ? "GPU service" : "Live cameras"], ["alerts", "Alerts"]];

    const camTiles = cams.length ? cams.map((c) => `
          <div class="cam-tile">${camView(c, c.status)}
            <div class="cam-meta"><div class="cam-title"><a class="name" href="#/camera/${c.id}" data-cam-name="${c.id}">${esc(c.name)}</a>
                ${isAdmin() ? `<button class="btn ghost small" data-edit="${c.id}" title="Change the camera's name and location">${ICON.edit}Edit name &amp; location</button>` : ""}
                <div class="small muted" data-cam-loc="${c.id}">${ICON.pin.replace("<svg", '<svg class="i"')}${esc(c.location || "No location set")}</div></div>
              <span class="spacer"></span>
              <span class="row" data-cam-btns="${c.id}" data-state="${esc(c.status.state)}">${camButtons(c, c.status)}</span>
              <div class="stats" data-cam-stats="${c.id}">${esc(camStatsText(c, c.status))}</div></div>
            <div class="traffic-strip hidden" data-traffic="${c.id}" data-hide="1"></div></div>`).join("")
      : `<div class="card empty">${ICON.cam}<br>No cameras yet.${isAdmin() ? `<br><br><a class="btn primary" href="#/cameras?add=1">${ICON.plus}Add a camera or video</a>` : "<br>An administrator adds them."}</div>`;

    main.innerHTML = `
      <div class="dash-top">
        <section class="landing" id="landing" aria-label="Cameras on the map"></section>
        <section class="dash-stats" aria-label="Key numbers">
          ${corridorTiles(corridor)}
          <div class="stat-group"><div class="stat-head"><h2>Enforcement</h2><span class="muted small">cases from every camera and video</span></div>
            <div class="stat-grid">
              ${stat("Waiting for review", `<span id="k-pending">${nf(byStatus.pending || 0)}</span>`, "cases", "#/review")}
              ${stat("Detected, last 24 h", `<span id="k-today2">${nf(todayN)}</span>`, "cases")}
              ${stat("Confirmed by police", precision, `${nf(reviewed)} reviewed`, "#/stats")}
              ${stat("Open disputes", nf(disp.open || 0), "", "#/disputes")}
              ${gpu ? stat("Videos analysed", nf(cams.length), "on the GPU service", "#/cameras")
                : stat("Cameras running", `<span id="k-running">0</span><small>/ ${cams.length}</small>`, "", "#/cameras")}
              ${stat("Plates on cases", `${plates}<small>/ ${recent.items.length}</small>`, "read, latest cases")}
            </div></div>
        </section>
      </div>
      <div class="dash">
        <section class="place" aria-label="Selected camera">
          ${cams.length ? `
          <div class="place-head">
            <label class="cam-pick"><span class="sr-only">Camera shown</span>
              <select id="cam-pick">${cams.map((c) => `<option value="${c.id}"${c.id === sel ? " selected" : ""}>${esc(c.name)}</option>`).join("")}</select>
              <span class="cam-pick-chev" aria-hidden="true">${ICON.chev}</span></label>
            <div class="place-sub"><span id="place-state"></span><span class="muted small" id="place-upd"></span></div>
          </div>
          <dl class="place-facts">
            <div><dt>Location</dt><dd id="place-loc"></dd></div>
            <div><dt>Source</dt><dd id="place-src"></dd></div>
          </dl>
          <div class="place-view" id="place-view"></div>`
          : `<div class="place-head"><div class="cam-pick static"><b>No cameras yet</b></div></div>
             <p class="muted small place-note">${isAdmin() ? `Add a recorded video or a live camera to start. <a href="#/cameras?add=1">Add camera</a>` : "An administrator adds the cameras."}</p>`}
        </section>

        <div class="dash-main">
          <div class="dash-bar">
            <div class="dash-tabs" role="tablist" aria-label="Dashboard views">${TABS.map(([k, l]) => `<button type="button" role="tab" id="tab-${k}"
              aria-controls="pane-${k}" data-tab="${k}">${l}${k === "alerts" ? '<span class="tab-count" id="alert-new"></span>' : ""}</button>`).join("")}</div>
            <span class="spacer"></span>
            <a class="btn" href="#/review">${ICON.check}Review queue</a>
            ${isAdmin() && !gpu ? `<a class="btn primary" href="#/cameras?add=1">${ICON.plus}Add camera</a>` : ""}
          </div>

          <div class="pane" id="pane-overview" role="tabpanel" aria-labelledby="tab-overview">
            <div class="sec-head"><h2>Traffic insights</h2></div>
            <div class="ins-grid">
              <article class="ins-card">
                <header class="ins-head"><span class="ins-title">${ICON.alert}Violations by hour</span><span class="spacer"></span>
                  <a class="small" href="#/stats">Statistics</a></header>
                <div class="ins-sub muted small">Last 24 hours, by hour of day</div>
                <div class="ins-num"><div class="big"><b id="k-today">${todayN}</b><span>cases</span></div>
                  <ul class="legend"><li class="lg-avg">7-day average</li><li class="lg-max">Busiest hour</li><li class="lg-min">Quietest hour</li></ul></div>
                <div class="chart-box" id="ch-hour"></div>
              </article>
              <article class="ins-card">
                <header class="ins-head"><span class="ins-title">${ICON.gauge}Road speed</span><span class="spacer"></span>
                  <span class="muted small" id="spd-cam"></span></header>
                <div class="ins-sub muted small" id="spd-sub">Mean speed of the vehicles in view, while the camera runs</div>
                <div class="ins-num"><div class="big"><b id="spd-now">–</b><span>km/h</span></div>
                  <ul class="legend"><li class="lg-max">Fastest</li><li class="lg-min">Slowest</li></ul></div>
                <div class="chart-box" id="ch-speed"></div>
                <div class="spd-facts" id="spd-facts"></div>
              </article>
              <article class="ins-card" id="case-card">${caseCard(latest)}</article>
              <article class="ins-card" id="trail-card">${trailCard(latest)}</article>
            </div>

            <div class="sec-head"><h2>By rule</h2><span class="muted small">all time, and today</span></div>
            <div class="vtypes" id="vtypes">${rules.map((r) => {
              const cv = coverage(r.code);
              return `<a class="vtype${cv.on ? "" : " off"}" href="#/review?code=${r.code}" data-vt="${r.code}" title="${esc(r.title)}: ${esc(cv.text)}">
                <div class="vt-head">${vcode(r.code)}<span class="vt-name">${esc(VSHORT[r.code] || r.title)}</span></div>
                <div class="vt-num"><b data-vt-all="${r.code}">${allBy[r.code] || 0}</b><span class="muted small"> total, <span data-vt-today="${r.code}">${todayBy[r.code] || 0}</span> today</span></div>
                <div class="vt-cov small ${cv.on ? "muted" : "warn"}">${esc(cv.text)}</div></a>`;
            }).join("")}</div>
          </div>

          <div class="pane" id="pane-live" role="tabpanel" aria-labelledby="tab-live" hidden>
            ${gpu ? '<div id="gpu-root" class="gpu-root"></div>' : `<div class="cams" id="cams">${camTiles}</div>`}
          </div>

          <div class="pane" id="pane-alerts" role="tabpanel" aria-labelledby="tab-alerts" hidden>
            <div class="card feed-card"><div class="card-head"><h2>Live alerts</h2><span class="live-dot"></span><span class="spacer"></span><a class="small" href="#/review">Review all</a></div>
              <div class="chips" id="feed-filter" role="group" aria-label="Show alerts of one type"><button type="button" class="on" data-f="" aria-pressed="true">All</button>${rules.map((r) => `<button type="button" data-f="${r.code}" aria-pressed="false" title="${esc(r.title)}">${r.code} ${esc(VSHORT[r.code] || r.title)}</button>`).join("")}</div>
              <div class="feed" id="feed">${recent.items.length ? recent.items.map((v) => feedItem(v)).join("") : `<div class="empty">No violations yet. They appear here the moment a camera or video detects one.</div>`}</div></div>
          </div>
        </div>
      </div>`;

    // ---- tabs (arrow keys move between them; the choice stays in the address so a reload keeps it)
    let unseen = 0;
    function showTab(k, focus) {
      tab = k;
      $$(".dash-tabs [role=tab]").forEach((b) => {
        const on = b.dataset.tab === k;
        b.setAttribute("aria-selected", String(on));
        b.tabIndex = on ? 0 : -1;
        if (on && focus) b.focus();
      });
      TABS.forEach(([t]) => { $("#pane-" + t).hidden = t !== k; });
      if (k === "alerts") { unseen = 0; $("#alert-new").textContent = ""; }
      history.replaceState(null, "", k === "overview" ? "#/" : "#/?tab=" + k);
      if (k === "overview") drawHourChart();
    }
    $(".dash-tabs").addEventListener("click", (e) => { const b = e.target.closest("[data-tab]"); if (b) showTab(b.dataset.tab); });
    $(".dash-tabs").addEventListener("keydown", (e) => {
      const keys = TABS.map(([k]) => k), i = keys.indexOf(tab);
      const j = e.key === "ArrowRight" ? (i + 1) % keys.length : e.key === "ArrowLeft" ? (i - 1 + keys.length) % keys.length
        : e.key === "Home" ? 0 : e.key === "End" ? keys.length - 1 : -1;
      if (j >= 0) { e.preventDefault(); showTab(keys[j], true); }
    });

    // ---- violations by hour: the last 24 hours against the 7-day average for the same hour
    const hourly = Array(24).fill(0), avg = Array(24).fill(0);
    today.by_hour.forEach((r) => { if (r.hour != null) hourly[r.hour] = r.n; });
    week.by_hour.forEach((r) => { if (r.hour != null) avg[r.hour] = r.n / 7; });
    const hourLabels = hourly.map((_, h) => String(h).padStart(2, "0") + ":00");
    function drawHourChart() {
      if ($("#pane-overview").hidden) return;
      window.Dash.lineChart($("#ch-hour"), { values: hourly, average: avg, labels: hourLabels, xTicks: [0, 4, 8, 12, 16, 20, 23],
        label: "Violations by hour of day, last 24 hours",
        describe: (i, v) => `${v} case${v === 1 ? "" : "s"}, 7-day average ${avg[i].toFixed(1)}` });
    }

    // ---- road speed of the selected camera, sampled while this page is open
    let samples = [];
    function speedOf(t) {
      const zs = Object.values((t && t.zones) || {});
      let w = 0, sum = 0, veh = 0, queue = null, occ = [];
      zs.forEach((z) => {
        const n = +z.vehicles || 0;
        veh += n;
        if (fin(z.speed_kph) !== null) { sum += +z.speed_kph * Math.max(1, n); w += Math.max(1, n); }
        if (fin(z.queue_m) !== null) queue = Math.max(queue || 0, +z.queue_m);
        if (fin(z.occupancy) !== null) occ.push(+z.occupancy);
      });
      return { kph: w ? sum / w : null, veh, queue, occ: occ.length ? occ.reduce((a, b) => a + b, 0) / occ.length : null, zones: zs.length };
    }
    function drawSpeed(t) {
      const cam = camOf(sel);
      $("#spd-cam").textContent = cam ? cam.name : "";
      const box = $("#ch-speed");
      if (!t || !t.running) {
        $("#spd-now").textContent = "–";
        $("#spd-facts").innerHTML = "";
        if (!samples.length) {
          box.innerHTML = `<div class="ins-empty">${esc(gpu ? "Speeds measured in the corridor's videos are in the 3D corridor (Stats); a GPU run's own speeds are in its report."
            : (t && t.message) || "The camera is not running.")} ${gpu ? "" : "Start it from the camera panel to see the speed here."}</div>`;
        }
        return;
      }
      const s = speedOf(t);
      samples.push({ at: new Date(), kph: s.kph });
      if (samples.length > 90) samples = samples.slice(-90);
      $("#spd-now").textContent = s.kph === null ? "–" : Math.round(s.kph);
      $("#spd-facts").innerHTML = `<span><i>In view</i>${s.veh}</span><span><i>Longest queue</i>${s.queue === null ? "–" : Math.round(s.queue) + " m"}</span>
        <span><i>Occupancy</i>${s.occ === null ? "–" : Math.round(s.occ * 100) + "%"}</span>`;
      if (samples.length < 2) { box.innerHTML = '<div class="ins-empty">Measuring… the line starts with the next reading.</div>'; return; }
      const n = samples.length;
      window.Dash.lineChart(box, { values: samples.map((x) => (x.kph === null ? null : Math.round(x.kph * 10) / 10)),
        labels: samples.map((x) => dhakaSecs.format(x.at)), xTicks: [0, Math.floor((n - 1) / 2), n - 1],
        label: "Mean road speed over the last minutes", describe: (i, v) => (v === null ? "no vehicle measured" : `${v} km/h`) });
    }

    // ---- left panel: the selected camera and its live view (where it stands is on the map above)
    function drawPlace() {
      const cam = camOf(sel);
      if (!cam) return;
      const st = state.status[cam.id] || cam.status;
      $("#place-state").innerHTML = statePill(st);
      $("#place-upd").textContent = "Updated " + dhakaTime.format(new Date());
      $("#place-loc").textContent = cam.location || "No location set";
      $("#place-src").textContent = cam.kind === "file" ? "Recorded video" : "Live camera";
      $("#place-view").innerHTML = `${camView(cam, st)}
        <div class="place-act"><span class="row" data-cam-btns="${cam.id}" data-state="">${camButtons(cam, st)}</span>
          <span class="spacer"></span><a class="small" href="#/camera/${cam.id}">Camera page</a></div>
        <div class="small muted place-stats" data-cam-stats="${cam.id}">${esc(camStatsText(cam, st))}</div>`;
    }
    if (cams.length) {
      drawPlace();
      bindCamButtons($("#place-view"));
      $("#cam-pick").onchange = (e) => {
        sel = +e.target.value;
        try { localStorage.setItem("dash.cam", sel); } catch (err) { /* storage blocked */ }
        samples = [];
        drawPlace();
        drawSpeed(null);
      };
    }
    drawSpeed(null);
    // the map: the corridor's cameras, and this site's cameras where an administrator placed them; tapping one of
    // those shows it in the panel on the left
    if (window.Landing) window.Landing.mount($("#landing"), { signedIn: true, onCamera: (id) => {
      if (!camOf(id)) return;
      $("#cam-pick").value = id; $("#cam-pick").dispatchEvent(new Event("change"));
      $(".place").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } }).then((m) => { if ($("#landing")) onLeave(() => m.destroy()); else m.destroy(); });

    showTab(tab);

    if (gpu) window.Gpu.render($("#gpu-root"), App);
    else {
      bindCamButtons($("#cams"));
      $("#cams").addEventListener("click", (e) => {
        const b = e.target.closest("[data-edit]");
        if (!b) return;
        const cam = camOf(+b.dataset.edit);
        editCameraModal(cam, (upd) => {
          Object.assign(cam, { name: upd.name, location: upd.location, source: upd.source });
          $(`[data-cam-name="${cam.id}"]`).textContent = upd.name;
          $(`[data-cam-loc="${cam.id}"]`).innerHTML = ICON.pin.replace("<svg", '<svg class="i"') + esc(upd.location || "No location set");
          const opt = $(`#cam-pick option[value="${cam.id}"]`);
          if (opt) opt.textContent = upd.name;
          if (cam.id === sel) drawPlace();
        });
      });
    }
    $("#case-card").addEventListener("click", (e) => {
      const z = e.target.closest("[data-zoom]");
      if (z) lightbox(z.dataset.zoom, latest ? latest.title : "");
    });
    let filter = "";
    const applyFilter = () => $$("#feed .feed-item").forEach((it) => it.classList.toggle("hidden", !!filter && it.dataset.code !== filter));
    $("#feed-filter").onclick = (e) => {
      const b = e.target.closest("[data-f]");
      if (!b) return;
      filter = b.dataset.f;
      $$("#feed-filter button").forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", String(x === b)); });
      applyFilter();
    };
    $("#feed").addEventListener("click", (e) => {
      const it = e.target.closest("[data-vid]");
      if (it && !(e.metaKey || e.ctrlKey || e.shiftKey)) { e.preventDefault(); go(`#/review/${it.dataset.vid}`); }
    });
    if (!gpu) {
      watchTraffic((id, t) => { drawTraffic(id, t); if (id === sel) drawSpeed(t); });
      let lastKey = "";
      pollStatus((status) => {
        updateCamViews(cams, status);
        const running = cams.filter((c) => isLive(status[c.id]));
        $("#k-running").textContent = running.length;
        const st = status[sel];
        const key = st ? st.state : "idle";
        if ($("#place-state") && key !== lastKey) { lastKey = key; $("#place-state").innerHTML = statePill(st); }
        if ($("#place-upd")) $("#place-upd").textContent = "Updated " + dhakaTime.format(new Date());
      });
    }
    const redrawCase = () => { $("#case-card").innerHTML = caseCard(latest); $("#trail-card").innerHTML = trailCard(latest); };
    listeners.add((msg) => {
      if ((msg.type === "plate" || msg.type === "explanation") && msg.violation && latest && msg.violation.id === latest.id) {
        latest = { ...latest, ...msg.violation };
        redrawCase();
      }
      if (msg.type !== "violation") return;
      const feed = $("#feed");
      if (!feed) return;
      if (!feed.querySelector("[data-vid]")) feed.innerHTML = "";
      feed.insertAdjacentHTML("afterbegin", feedItem(msg.violation, true));
      applyFilter();
      latest = msg.violation;
      redrawCase();
      if (tab !== "alerts") { unseen += 1; $("#alert-new").textContent = unseen; }
      const c = msg.violation.code;
      ["#k-today", "#k-today2", "#k-pending"].forEach((k) => { const el = $(k); if (el) el.textContent = +el.textContent + 1; });
      const h = +dhakaTime.format(new Date()).slice(0, 2);
      hourly[h] += 1;
      drawHourChart();
      const a = $(`[data-vt-all="${c}"]`), t = $(`[data-vt-today="${c}"]`);
      if (a) a.textContent = +a.textContent + 1;
      if (t) t.textContent = +t.textContent + 1;
      const card = $(`[data-vt="${c}"]`);
      if (card) { card.classList.remove("pulse"); void card.offsetWidth; card.classList.add("pulse"); }
    });
  }

  // ------------------------------------------------------------------ cameras list + add
  async function pageCameras(main) {
    const cams = await api("/api/cameras");
    main.innerHTML = `
      <div class="page-head"><div><h1>Cameras</h1><p>${gpuMode() ? "Every video sent to the GPU service is a camera position of its own. Send a new video from the Dashboard." : "Each camera position has its own road zones. Recorded videos are analysed completely; live cameras in real time."}</p></div>
        <span class="spacer"></span>${gpuMode() ? `<a class="btn primary" href="#/">${ICON.plus}Analyse a video (GPU)</a>` : isAdmin() ? `<button class="btn primary" id="add">${ICON.plus}Add camera</button>` : ""}</div>
      <div class="card flush">${cams.length ? `<table class="list"><tr><th>Camera</th><th>Source</th><th>Zones</th><th>Status</th><th>Violations</th><th></th></tr>
        ${cams.map((c) => `<tr>
          <td><a href="#/camera/${c.id}"><b>${esc(c.name)}</b></a><div class="small muted">${esc(c.location || "No location set")}</div></td>
          <td><span class="chip">${c.kind === "file" ? "Video file" : "Live"}</span><div class="small muted" title="${esc(c.source)}">${esc(c.source.length > 46 ? "…" + c.source.slice(-45) : c.source)}</div></td>
          <td>${gpuMode() ? '<span class="muted">not needed</span>' : c.zones_ready ? `v${c.zone_version} <span class="chip">${c.zone_mode === "auto" ? "automatic" : "manual"}</span>` : isLearning(c.status) ? '<span class="chip learning">learning…</span>' : (isAdmin() ? `<a href="#/camera/${c.id}/zones">Set up zones</a>` : '<span class="muted">not set up</span>')}</td>
          <td data-state-of="${c.id}">${stateChip(c.status)}</td>
          <td class="mono">${c.total}${c.pending ? ` <span class="small muted">(${c.pending} pending)</span>` : ""}</td>
          <td><div class="row" style="justify-content:flex-end"><span class="row" data-cam-btns="${c.id}">${camButtons(c, c.status)}</span>
            ${isAdmin() ? `<button class="btn small ghost" data-edit="${c.id}" title="Rename / edit camera position">${ICON.edit}Edit</button>
            <button class="btn small ghost danger" data-del="${c.id}" title="Delete camera" aria-label="Delete camera ${esc(c.name)}">${ICON.trash}</button>` : ""}</div></td></tr>`).join("")}</table>`
        : `<div class="empty">${ICON.cam}<br>No cameras yet. Add a recorded video or a live phone camera to begin.</div>`}</div>`;
    if ($("#add")) $("#add").onclick = () => addCameraModal();
    bindCamButtons(main);
    main.addEventListener("click", async (e) => {
      const ed = e.target.closest("[data-edit]");
      if (ed) { editCameraModal(cams.find((c) => c.id === +ed.dataset.edit), () => route()); return; }
      const d = e.target.closest("[data-del]");
      if (!d) return;
      const cam = cams.find((c) => c.id === +d.dataset.del);
      if (await confirmBox(`Delete <b>${esc(cam.name)}</b> with its zones, ${cam.total} violations and all evidence files?`)) {
        try { await api(`/api/cameras/${cam.id}`, { method: "DELETE" }); route(); } catch (err) { fail(err); }
      }
    });
    pollStatus((status) => cams.forEach((c) => {
      const st = status[c.id];
      const cell = $(`[data-state-of="${c.id}"]`);
      if (cell) cell.innerHTML = stateChip(st);
      const btns = $(`[data-cam-btns="${c.id}"]`);
      const key = (st ? st.state : "idle") + (isLearning(st) ? "-learn" : "") + (zonesReady(c, st) ? "-z" : "");
      if (btns && btns.dataset.state !== key) { btns.innerHTML = camButtons(c, st); btns.dataset.state = key; }
    }));
    if (isAdmin() && !gpuMode() && location.hash.includes("add=1")) { history.replaceState(null, "", "#/cameras"); addCameraModal(); }
  }

  function addCameraModal() {
    const m = modal(`
      <div class="modal-head"><h2>Add camera</h2><span class="spacer"></span><button class="btn ghost small" data-close>${ICON.cross}</button></div>
      <div class="tabs"><button class="on" data-tab="file">Recorded video</button><button data-tab="phone">Phone camera (Wi-Fi)</button><button data-tab="device">iPhone / Mac camera</button></div>
      <div class="grid2" style="margin-bottom:12px">
        <label class="field">Name<input id="c-name" placeholder="e.g. Banani Kakoli footbridge – north view" maxlength="80"></label>
        <label class="field">Location<input id="c-loc" placeholder="e.g. Kakoli, Banani, Dhaka" maxlength="120"></label>
      </div>
      <div data-pane="file" class="stack">
        <label class="field">Video file on this Mac<input id="c-path" placeholder="/Users/you/Desktop/traffic.mp4">
          <span class="hint">Fastest for big CCTV exports: the file is read in place. Tip: drag the file onto Terminal to copy its path.</span></label>
        <div class="muted small" style="text-align:center">or</div>
        <label class="field">Upload a video<input type="file" id="c-file" accept="video/*,.mp4,.mov,.mkv,.avi,.ts,.webm,.ogv,.mpg,.wmv,.3gp"></label>
        <label class="field">Recording start time (optional)<input type="datetime-local" step="1" id="c-start">
          <span class="hint">Leave empty to read it from the file name or video metadata. Needed for real times on notices and peak-hour parking rules.</span></label>
        <div id="up-prog" class="progress hidden"><div style="width:0"></div></div>
      </div>
      <div data-pane="phone" class="stack hidden">
        <div class="howto"><b>Android</b> – install <i>IP Webcam</i>, tap <i>Start server</i>, then enter the address it shows plus <code>/video</code>,
          e.g. <code>http://192.168.0.105:8080/video</code>. <i>DroidCam</i>: <code>http://PHONE-IP:4747/video</code>.<br>
          <b>iPhone</b> – an RTSP camera app (e.g. <i>IP Camera Lite</i>) gives an <code>rtsp://…</code> address, or use the <i>iPhone / Mac camera</i> tab (Continuity Camera).<br>
          Phone and Mac must be on the same Wi-Fi. Mount the phone high and steady, looking along the road.</div>
        <label class="field">Stream address<input id="c-url" placeholder="http://192.168.0.105:8080/video"></label>
        <div class="row"><button class="btn" id="test-url">Test connection</button><span class="small muted" id="test-msg"></span></div>
        <div class="preview hidden" id="url-prev"><img alt="Camera preview"></div>
      </div>
      <div data-pane="device" class="stack hidden">
        <div class="howto"><b>iPhone as a webcam (Continuity Camera)</b><ol><li>iPhone and Mac signed in to the same Apple ID, Wi-Fi and Bluetooth on.</li>
          <li>Place the iPhone in landscape on a stand near the Mac, screen off.</li><li>Click <i>Find cameras</i>; macOS may ask to allow camera access for Terminal / Python.</li></ol></div>
        <div class="row"><button class="btn" id="find-dev">Find cameras</button><span class="small muted" id="dev-msg"></span></div>
        <div id="dev-list" class="stack"></div>
      </div>
      <div class="field" style="margin-top:14px">Road zones
        <div class="modes" id="c-mode">
          <label class="mode on"><input type="radio" name="zmode" value="auto" checked>
            <b>Automatic</b><span>The AI watches 2–5 minutes of traffic and sets up the zones itself: carriageways and
            directions, kerb no-parking strips, junctions, bus stops, signal queues. Then it starts.</span></label>
          <label class="mode"><input type="radio" name="zmode" value="manual">
            <b>Manual</b><span>Draw the zones yourself in the zone editor and type the measured road sizes. Most exact for
            speed.</span></label>
        </div>
        <span class="hint">Either way you can change the zones later in the editor, or switch to the other method.</span></div>
      <div class="row" style="justify-content:flex-end;margin-top:16px"><span class="errors" id="c-err"></span><span class="spacer"></span>
        <button class="btn" data-close>Cancel</button><button class="btn primary" id="c-save">Add and learn zones</button></div>`, "wide");
    const el = m.el;
    let tab = "file", deviceSource = null, zoneMode = "auto";
    $$("input[name=zmode]", el).forEach((r) => r.onchange = () => {
      zoneMode = r.value;
      $$(".mode", el).forEach((x) => x.classList.toggle("on", x.contains(r)));
      $("#c-save", el).textContent = zoneMode === "auto" ? "Add and learn zones" : "Add and draw zones";
    });
    $$(".tabs button", el).forEach((b) => b.onclick = () => {
      tab = b.dataset.tab;
      $$(".tabs button", el).forEach((x) => x.classList.toggle("on", x === b));
      $$("[data-pane]", el).forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== tab));
    });
    const preview = async (source, imgBox, msg) => {
      msg.textContent = "Connecting (up to 10 s)…";
      try {
        const blob = await api("/api/test-source", { method: "POST", body: { name: "test", source } });
        imgBox.classList.remove("hidden");
        imgBox.querySelector("img").src = URL.createObjectURL(blob);
        msg.textContent = "Connected";
        return true;
      } catch (e) { msg.textContent = e.message; return false; }
    };
    $("#test-url", el).onclick = () => preview($("#c-url", el).value.trim(), $("#url-prev", el), $("#test-msg", el));
    $("#find-dev", el).onclick = async () => {
      $("#dev-msg", el).textContent = "Looking for cameras…";
      try {
        const devs = await api("/api/devices");
        $("#dev-msg", el).textContent = devs.length ? `${devs.length} found – pick the iPhone (usually not camera 0, the built-in one)` : "No cameras found";
        $("#dev-list", el).innerHTML = devs.map((d) => `<label class="row"><input type="radio" name="dev" value="${d.index}"> Camera ${d.index} <span class="muted small">${d.width}×${d.height}</span>
          <button class="btn small" data-prev="${d.index}">Preview</button></label><div class="preview hidden" data-prevbox="${d.index}"><img alt=""></div>`).join("");
        $$("input[name=dev]", el).forEach((r) => r.onchange = () => { deviceSource = r.value; });
        $$("[data-prev]", el).forEach((b) => b.onclick = (e) => { e.preventDefault(); preview(b.dataset.prev, $(`[data-prevbox="${b.dataset.prev}"]`, el), $("#dev-msg", el)); });
      } catch (e) { $("#dev-msg", el).textContent = e.message; }
    };
    $("#c-save", el).onclick = async () => {
      const name = $("#c-name", el).value.trim() || "Camera";
      const location = $("#c-loc", el).value.trim();
      const err = $("#c-err", el);
      err.textContent = "";
      const btn = $("#c-save", el), label = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Adding…";
      try {
        let cam;
        if (tab === "file") {
          const file = $("#c-file", el).files[0];
          const start = $("#c-start", el).value || null;
          if (file) cam = await upload(file, name, location, start, $("#up-prog", el), zoneMode);
          else {
            const path = $("#c-path", el).value.trim().replace(/^['"]|['"]$/g, "");
            if (!path) throw new Error("Enter the path of a video file on this computer, or choose a file to upload.");
            cam = await api("/api/cameras", { method: "POST", body: { name, location, source: path, start_time: start, zone_mode: zoneMode } });
          }
        } else if (tab === "phone") {
          const url = $("#c-url", el).value.trim();
          if (!url) throw new Error("Enter the stream address shown by the camera app, e.g. http://192.168.0.105:8080/video");
          cam = await api("/api/cameras", { method: "POST", body: { name, location, source: url, zone_mode: zoneMode } });
        } else {
          if (deviceSource == null) throw new Error("Press Find cameras, then pick one from the list.");
          cam = await api("/api/cameras", { method: "POST", body: { name, location, source: String(deviceSource), zone_mode: zoneMode } });
        }
        m.close();
        if (zoneMode === "auto") {
          toast(`Added <b>${esc(cam.name)}</b>. Learning the road layout from traffic…`, "ok");
          go(`#/camera/${cam.id}`);
        } else {
          toast(`Added <b>${esc(cam.name)}</b>. Now mark the road zones.`, "ok");
          go(`#/camera/${cam.id}/zones`);
        }
      } catch (e) { err.textContent = e.message; btn.disabled = false; btn.textContent = label; }
    };
  }

  function editCameraModal(cam, onSaved) {
    const m = modal(`
      <div class="modal-head"><h2>Camera name &amp; location</h2><span class="spacer"></span><button class="btn ghost small" data-close>${ICON.cross}</button></div>
      <div class="stack">
        <label class="field">Camera name<input id="e-name" value="${esc(cam.name)}" maxlength="80" placeholder="e.g. Banani Kakoli footbridge – north view"></label>
        <label class="field">Position / location<input id="e-loc" value="${esc(cam.location || "")}" maxlength="120" placeholder="e.g. Kakoli, Banani, Dhaka">
          <span class="hint">Printed on violation notices and shown on every case from this camera.</span></label>
        <label class="field">${cam.kind === "file" ? "Video file" : "Stream address"}<input id="e-src" value="${esc(cam.source)}">
          <span class="hint">${cam.kind === "file" ? "Point the camera at a different recording of the same position." : "Change if the phone's IP address changed."} The camera must be stopped.</span></label>
        <div class="row" style="justify-content:flex-end"><span class="errors" id="e-err"></span><span class="spacer"></span>
          <button class="btn" data-close>Cancel</button><button class="btn primary" id="e-save">Save</button></div>
      </div>`);
    const el = m.el;
    setTimeout(() => $("#e-name", el).select(), 30);
    const save = async () => {
      try {
        const upd = await api(`/api/cameras/${cam.id}`, { method: "PATCH", body: { name: $("#e-name", el).value, location: $("#e-loc", el).value, source: $("#e-src", el).value } });
        m.close();
        toast(`Saved <b>${esc(upd.name)}</b>`, "ok", null, 2500);
        if (onSaved) onSaved(upd);
      } catch (e) { $("#e-err", el).textContent = e.message; }
    };
    $("#e-save", el).onclick = save;
    $$("input", el).forEach((i) => i.addEventListener("keydown", (e) => { if (e.key === "Enter") save(); }));
  }

  function lightbox(src, caption) {
    modal(`<div class="modal-head"><h2>${esc(caption)}</h2><span class="spacer"></span><a class="btn small" href="${src}" target="_blank" rel="noopener">Open full size</a>
      <button class="btn ghost small" data-close>${ICON.cross}</button></div><img class="lightbox-img" src="${src}" alt="${esc(caption)}">`, "wide");
  }
  document.addEventListener("click", (e) => {
    const im = e.target.closest("[data-zoom]");
    if (im) { e.preventDefault(); lightbox(im.dataset.zoom, im.dataset.caption || "Evidence"); }
  });

  // An upload's request, rejected with the HTTP status on the error so the sign-in gate can tell a 401.
  function xhrError(xhr) {
    let msg = xhr.statusText;
    try { msg = JSON.parse(xhr.responseText).detail || msg; } catch (e) { /* not json */ }
    const err = new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    err.status = xhr.status;
    return err;
  }

  // Form-data POST with upload progress, for anything that is not the single-camera form. Nothing is sent before
  // the person is signed in: the gate opens the sign-in popup first and then sends the same form.
  function postForm(url, fd, onPct) {
    return AuthGate.guard(() => new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", url);
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && onPct) onPct(Math.round(100 * e.loaded / e.total));
      };
      xhr.onload = () => {
        if (xhr.status < 300) resolve(xhr.responseText ? JSON.parse(xhr.responseText) : {});
        else reject(xhrError(xhr));
      };
      xhr.onerror = () => reject(new Error("Upload failed"));
      xhr.send(fd);
    }));
  }

  function upload(file, name, location, start, prog, zoneMode = "manual") {
    return AuthGate.guard(() => new Promise((resolve, reject) => {
      const fd = new FormData();
      fd.append("name", name); fd.append("location", location); fd.append("start_time", start || ""); fd.append("zone_mode", zoneMode); fd.append("file", file);
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/cameras/upload");
      prog.classList.remove("hidden");
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) prog.firstElementChild.style.width = (100 * e.loaded / e.total).toFixed(1) + "%"; };
      xhr.onload = () => {
        if (xhr.status < 300) resolve(JSON.parse(xhr.responseText));
        else reject(xhrError(xhr));
      };
      xhr.onerror = () => reject(new Error("Upload failed"));
      xhr.send(fd);
    }));
  }

  // ------------------------------------------------------------------ automatic zone report
  function autoReport(rep, compact = false) {
    if (!rep) return "";
    const c = rep.calibration || {};
    const unc = c.speed_uncertainty_pct;
    const flag60 = unc ? Math.round(60 * (1 + Math.max(5, 1.5 * unc) / 100)) : null;
    const cws = (rep.carriageways || []).map((cw) => `<li>${esc({ toward_camera: "Toward the camera", away_from_camera: "Away from the camera", both: "Two-way" }[cw.direction] || cw.direction)}
      – ${cw.width_m} m wide, ${cw.lanes || "?"} lane${cw.lanes === 1 ? "" : "s"}, ${cw.vehicles} vehicles (${Math.round(cw.one_way_share * 100)}% one way)</li>`).join("");
    const f = rep.found || {};
    const found = [["intersections", "junction"], ["bus_stops", "bus stop"], ["signal_queues", "signal queue"], ["uturns", "U-turn opening"]]
      .map(([k, l]) => `${f[k] || 0} ${l}${(f[k] || 0) === 1 ? "" : "s"}`).join(" · ");
    return `<div class="auto-report">
      <div><b>Camera calibration</b> <span class="muted small">(${esc(c.lens || "")})</span><br>
        Field of view ${c.hfov_deg}°, camera ${c.camera_height_m} m above the road, tilted ${c.tilt_deg}° down, roll ${c.roll_deg}°.<br>
        Speeds accurate to about <b>±${unc}%</b>${flag60 ? ` – so in a 60 km/h zone only vehicles above <b>${flag60} km/h</b> are reported` : ""}.
        ${c.warning ? `<div class="warnline">${esc(c.warning)}</div>` : ""}</div>
      ${compact ? "" : `<div><b>Carriageways</b><ul>${cws}</ul></div>`}
      <div><b>Found from traffic:</b> ${found}</div>
      ${(rep.notes || []).map((n) => `<div class="warnline">${esc(n)}</div>`).join("")}
      <div class="muted small">Learned from ${rep.moving_vehicles} moving vehicles in ${Math.round(rep.observed_s)} s of video. Legal facts – banned vehicle classes, legal parking bays, lower local speed limits – cannot be seen: set them in the zone editor.</div>
    </div>`;
  }

  function zonesCard(cam, st) {
    const L = st && st.learning;
    const learn = isLearning(st);
    let body;
    if (learn) {
      body = `<div class="small">${esc(L.message || "Learning…")}</div>
        <div class="progress learn" style="margin:8px 0"><div style="width:${((L.progress || 0) * 100).toFixed(1)}%"></div></div>
        <div class="small muted">${L.moving_vehicles || 0} moving vehicles seen in ${Math.round(L.seconds || 0)} s (needs about 300 and 90 s).</div>
        ${isAdmin() && !gpuMode() ? `<button class="btn small" data-zact="cancel">${ICON.stop}Cancel</button>` : ""}`;
    } else {
      const err = L && L.state === "error" ? `<div class="errors">Automatic setup failed: ${esc(L.message)}</div>` : "";
      const mode = cam.zones_ready ? `<span class="chip">${cam.zone_mode === "auto" ? "Automatic" : "Manual"}</span> version ${cam.zone_version}` : "Not set up yet";
      body = `<div class="row small">${mode}</div>${err}
        ${cam.zone_mode === "auto" && cam.auto_preview ? `<img class="zone-preview" src="${media(cam.auto_preview)}" data-zoom="${media(cam.auto_preview)}" data-caption="Automatically learned zones" alt="Learned zones">` : ""}
        ${cam.zone_mode === "auto" ? autoReport(cam.auto_report, true) : ""}
        ${!isAdmin() || gpuMode() ? "" : `<div class="row"><button class="btn small ${cam.zones_ready ? "" : "primary"}" data-zact="learn">${ICON.auto}${cam.zones_ready ? "Learn again automatically" : "Learn zones automatically"}</button>
          <a class="btn small" href="#/camera/${cam.id}/zones">${ICON.zones}${cam.zones_ready ? "Open zone editor" : "Draw zones manually"}</a></div>`}`;
    }
    return `<div class="card-head"><h2>Road zones</h2></div><div class="stack" style="gap:10px">${body}</div>`;
  }

  // ------------------------------------------------------------------ camera page
  async function pageCamera(main, id) {
    const cam = await api(`/api/cameras/${id}`);
    const recent = await api(`/api/violations?camera_id=${id}&limit=20`);
    const s = cam.settings;
    const ruleNames = Object.fromEntries(Object.values(state.meta.rules).map((r) => [r.code, r.title]));
    main.innerHTML = `
      <div class="page-head"><div><h1 class="row" style="gap:6px">${esc(cam.name)}${isAdmin() ? `<button class="btn ghost small" id="edit-cam" title="Change the camera's name and location">${ICON.edit}Edit name &amp; location</button>` : ""}</h1>
        <p>${ICON.pin.replace("<svg", '<svg class="i"')}${esc(cam.location || "No location set")} ${cam.kind === "file" ? "· recorded video" : "· live camera"}</p></div>
        <span class="spacer"></span><span class="row" data-cam-btns="${id}" data-state="${esc(cam.status.state)}">${camButtons(cam, cam.status)}</span>
        ${isAdmin() ? `<button class="btn danger" id="clear">${ICON.trash}Clear results</button>` : ""}</div>
      <div class="cam-page">
        <div class="stack">
          <div class="card flush"><div>${camView(cam, cam.status, true)}</div>
            <div class="cam-meta"><span class="stats" data-cam-stats="${id}">${esc(camStatsText(cam, cam.status))}</span></div></div>
          <div class="card"><div class="card-head"><h2>Violations from this camera</h2><span class="spacer"></span><a class="small" href="#/review?camera=${id}">Review</a></div>
            <div class="feed" id="feed" style="max-height:none">${recent.items.length ? recent.items.map((v) => feedItem(v)).join("") : '<div class="empty">No violations from this camera yet. They appear here while it runs.</div>'}</div></div>
        </div>
        <div class="stack">
          <div class="card" id="zones-card"></div>
          <div class="card"><div class="card-head"><h2>Traffic now</h2></div><div data-traffic="${id}"></div></div>
          <div class="card"><div class="card-head"><h2>Status</h2></div><table class="kv" id="kv"></table></div>
          <div class="card"><div class="card-head"><h2>Rules</h2></div><div id="rules" class="small"></div></div>
          <div class="card"><div class="card-head"><h2>Settings</h2></div>
            <div class="stack">
              <label class="field">Detector input size
                <span class="seg" id="imgsz">${[640, 960].map((v) => `<button data-v="${v}" class="${s.imgsz === v ? "on" : ""}">${v} px${v === 640 ? " · fast" : " · accurate"}</button>`).join("")}</span>
                <span class="hint">960 px sees smaller, farther vehicles and measures more of each zone reliably (~30 FPS on an M5). 640 px runs ~60 FPS: best for live cameras.</span></label>
              <label class="field">Analysis resolution<select id="maxw">${[[0, "Full resolution (needed for helmets and plates)"], [1920, "1920 px (faster on 4K video)"], [1280, "1280 px (fastest)"]].map(([v, l]) => `<option value="${v}" ${s.max_width === v ? "selected" : ""}>${l}</option>`).join("")}</select></label>
              <label class="row small"><input type="checkbox" id="anpr" ${s.anpr ? "checked" : ""} ${state.meta.features.anpr ? "" : "disabled"}> Read number plates of violators${state.meta.features.anpr ? "" : " (plate models not installed)"}</label>
              <label class="row small"><input type="checkbox" id="passed" ${s.passed !== false ? "checked" : ""}> Record every passing vehicle (class, colour, photo; kept 30 days)</label>
              <label class="row small"><input type="checkbox" id="anpr_all" ${s.anpr_all ? "checked" : ""} ${state.meta.features.anpr ? "" : "disabled"}> Also read the plate of every passing vehicle (about 0.5 s of CPU per vehicle, up to 9% fewer frames/s)</label>
              <label class="row small"><input type="checkbox" id="impact" ${s.impact !== false ? "checked" : ""}> Measure the traffic impact of each violation (queue, speed, occupancy)</label>
              <label class="row small"><input type="checkbox" id="helmet" ${s.helmet ? "checked" : ""} ${state.meta.features.helmet ? "" : "disabled"}> Detect riders without helmet (V6)${state.meta.features.helmet ? "" : " (helmet model not installed)"}</label>
              ${cam.kind === "file" ? `
              <label class="field">Recording start time<input type="datetime-local" step="1" id="start" value="${esc(cam.start_time || "")}">
                <span class="hint">${cam.start_time ? "Found from: " + esc(cam.start_time_source) + ". Check it against the clock shown in the video." : "Unknown: notices will show video time instead of real time."}</span></label>
              <label class="field">Frames analysed per second<select id="afps">${[15, 20, 25, 30].map((v) => `<option ${s.analysis_fps === v ? "selected" : ""}>${v}</option>`).join("")}</select>
                <span class="hint">30 recommended. Lower is faster; below 15 speeds become less precise.</span></label>
              <label class="row small"><input type="checkbox" id="realtime" ${s.realtime ? "checked" : ""}> Play at real speed (behave like a live camera)</label>` : ""}
              ${isAdmin() ? '<div class="row"><button class="btn primary small" id="save-set">Save settings</button><span class="small muted" id="set-msg"></span></div>' : '<div class="small muted">Only an administrator can change these settings.</div>'}
            </div></div>
          <div class="card"><div class="card-head"><h2>Analysis history</h2></div>${cam.runs.length ? `<table class="list small"><tr><th>Started</th><th>Mode</th><th>Frames</th><th>Result</th></tr>
            ${cam.runs.map((r) => `<tr><td>${esc(r.started_at.replace("T", " "))}</td><td>${esc(r.mode)}</td><td class="mono">${r.frames}</td>
              <td>${esc(r.status)} · <a href="#/review?run=${r.id}">${r.violations}</a></td></tr>`).join("")}</table>` : '<div class="muted small">Not run yet</div>'}</div>
        </div>
      </div>`;
    bindCamButtons(main);
    if (!isAdmin()) $$(".cam-page #imgsz button, .cam-page .card input, .cam-page .card select").forEach((el) => { el.disabled = true; });
    if ($("#edit-cam")) $("#edit-cam").onclick = () => editCameraModal(cam, () => route());
    let imgsz = s.imgsz;
    $$("#imgsz button").forEach((b) => b.onclick = () => { imgsz = +b.dataset.v; $$("#imgsz button").forEach((x) => x.classList.toggle("on", x === b)); });
    if (isAdmin()) $("#save-set").onclick = async () => {
      const body = { settings: { imgsz, max_width: +$("#maxw").value, anpr: $("#anpr").checked, passed: $("#passed").checked, anpr_all: $("#anpr_all").checked, helmet: $("#helmet").checked, impact: $("#impact").checked } };
      if (cam.kind === "file") {
        body.settings.analysis_fps = +$("#afps").value;
        body.settings.realtime = $("#realtime").checked;
        body.start_time = $("#start").value || "";
      }
      try { await api(`/api/cameras/${id}`, { method: "PATCH", body }); $("#set-msg").textContent = "Saved. Used the next time the camera starts."; }
      catch (e) { $("#set-msg").textContent = e.message; }
    };
    if (isAdmin()) $("#clear").onclick = async () => {
      if (await confirmBox(`Delete all ${cam.total} violations, runs and evidence files of <b>${esc(cam.name)}</b>? Zones are kept.`, "Clear")) {
        try { await api(`/api/cameras/${id}/violations`, { method: "DELETE" }); route(); } catch (e) { fail(e); }
      }
    };
    $("#feed").addEventListener("click", (e) => {
      const it = e.target.closest("[data-vid]");
      if (it && !(e.metaKey || e.ctrlKey || e.shiftKey)) { e.preventDefault(); go(`#/review/${it.dataset.vid}`); }
    });
    watchTraffic(drawTraffic);
    const renderStatus = (st) => {
      const rows = [["State", STATE_LABEL[st.state] || st.state], ["Detector", st.backend || "–"],
        ["Processing", st.fps ? `${st.fps} FPS${st.speed_x ? ` (${st.speed_x}× real time)` : ""}` : "–"],
        [cam.kind === "live" ? "Delay" : "Video time", cam.kind === "live" ? (st.lag != null ? st.lag + " s" : "–") : (st.video_time != null ? st.video_time + " s" : "–")],
        ["Vehicles in view", st.tracks ?? "–"], ["Violations this run", st.violations ?? "–"]];
      if (st.embed && (st.embed.queued || st.embed.done || st.embed.waiting)) {
        const e = st.embed;
        rows.push(["Vehicle matching", `${e.done} done, ${e.dropped} dropped, ~${e.mean_ms != null ? (e.mean_ms / 1000).toFixed(1) : "?"} s/vehicle`]);
      }
      if (st.message) rows.push(["Message", st.message]);
      $("#kv").innerHTML = rows.map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join("");
      const inactive = st.state === "idle" || !st.inactive ? (cam.rules || {}) : st.inactive;
      const codes = Object.keys(ruleNames).sort();
      $("#rules").innerHTML = `<ul class="reasons">${codes.map((c) => inactive[c]
          ? `<li class="off">${vcode(c)} ${esc(ruleNames[c])}<div class="small muted">off: ${esc(inactive[c])}</div></li>`
          : `<li>${vcode(c)} ${esc(ruleNames[c])}${c === "V2" && st.speed_paused ? ' <b style="color:var(--warning-ink)">paused: frame rate too low</b>' : ""}</li>`).join("")}</ul>
        ${isAdmin() ? `<a class="small" href="#/camera/${id}/zones">Change zones to switch rules on</a>` : ""}`;
    };
    renderStatus(cam.status);
    let lastLearn = JSON.stringify(cam.status.learning || {});
    const renderZones = (st) => { $("#zones-card").innerHTML = zonesCard(cam, st); };
    renderZones(cam.status);
    $("#zones-card").addEventListener("click", async (e) => {
      const b = e.target.closest("[data-zact]");
      if (!b) return;
      if (b.dataset.zact === "learn") {
        if (cam.zones_ready && !(await confirmBox(`Learn the zones of <b>${esc(cam.name)}</b> again from traffic? The result is saved as a new zone version (the current one stays in the history).`, "Learn again"))) return;
        try {
          await api(`/api/cameras/${id}/auto-zones`, { method: "POST", body: { apply: true, start: cam.kind === "live" } });
          toast("Learning the road layout from traffic…", "ok", null, 3000);
        } catch (err) { fail(err); }
      }
      if (b.dataset.zact === "cancel") { try { await api(`/api/cameras/${id}/auto-zones`, { method: "DELETE" }); } catch (err) { fail(err); } }
    });
    pollStatus((status) => {
      const st = status[id] || { state: "idle" };
      updateCamViews([cam], status);
      renderStatus(st);
      const key = JSON.stringify(st.learning || {});
      if (key !== lastLearn) {
        const wasLearning = (JSON.parse(lastLearn).state || "") && LEARNING.includes(JSON.parse(lastLearn).state);
        lastLearn = key;
        if (wasLearning && st.learning && st.learning.state === "done") { route(); return; }  // new zones: reload page
        renderZones(st);
      }
    });
    listeners.add((msg) => {
      if (msg.type === "violation" && msg.camera_id === id) {
        const feed = $("#feed");
        if (!feed.querySelector("[data-vid]")) feed.innerHTML = "";
        feed.insertAdjacentHTML("afterbegin", feedItem(msg.violation, true));
      }
    });
  }

  // ------------------------------------------------------------------ review queue
  async function pageReview(main, selectId) {
    const q = new URLSearchParams(location.hash.split("?")[1] || "");
    const cams = await api("/api/cameras");
    // Quick filters over the Qwen review (client side, on the cases loaded). A case Qwen issued is already confirmed.
    const QF = {
      police: (v) => v.status === "pending" && !hasLiveCitation(v),
      notviol: (v) => { const x = qwenOf(v); return !!x && (x.route === "police_not_violation" || (x.verdict === "not_violation" && !x.error)); },
      auto: (v) => { const x = qwenOf(v); return !!x && x.route === "auto_issued"; },
    };
    let qf = QF[q.get("qwen")] ? q.get("qwen") : "";
    const f = { camera_id: q.get("camera") || "", code: q.get("code") || "", status: q.get("run") || q.get("code") || q.get("plate") || selectId || qf === "auto" ? "" : "pending", run_id: q.get("run") || "", plate: q.get("plate") || "" };
    const codes = Object.values(state.meta.rules).map((r) => [r.code, r.title]).sort();
    main.innerHTML = `
      <div class="page-head"><div><h1>Review</h1><p>Every detection is checked by a person before it becomes a notice. Keys: <kbd>C</kbd> confirm · <kbd>R</kbd> reject · <kbd>↑</kbd><kbd>↓</kbd> move</p></div>
        <span class="spacer"></span><a class="btn" id="export" href="/api/export.csv">${ICON.download}Export CSV</a></div>
      <div class="row" style="margin-bottom:12px">
        <select id="f-cam" aria-label="Camera"><option value="">All cameras</option>${cams.map((c) => `<option value="${c.id}">${esc(c.name)}</option>`).join("")}</select>
        <select id="f-code" aria-label="Violation type"><option value="">All violation types</option>${codes.map(([c, t]) => `<option value="${c}">${c} ${esc(t)}</option>`).join("")}</select>
        <span class="seg" id="f-status" role="group" aria-label="Review status">${["pending", "confirmed", "rejected", ""].map((s) => `<button data-v="${s}">${s ? s[0].toUpperCase() + s.slice(1) : "All"}</button>`).join("")}</span>
        <span class="seg" id="f-qwen" role="group" aria-label="AI check result" title="The AI check looks at every case the GPU finds">${[["", "All"], ["police", "Needs police review"], ["notviol", "AI check: not a violation"], ["auto", "Issued by the AI check"]].map(([v, l]) => `<button data-v="${v}">${l}</button>`).join("")}</span>
        <span class="seg" id="f-sort" title="Order of the list">${[["new", "Newest"], ["prio", "Priority"]].map(([v, l]) => `<button data-v="${v}">${l}</button>`).join("")}</span>
        <input id="f-plate" type="search" placeholder="Search plate (Bangla or e.g. 12-3456)…" aria-label="Search by number plate" autocomplete="off" spellcheck="false" style="width:250px;max-width:100%">
        <span class="muted small" id="f-count"></span>
      </div>
      <div class="review"><div class="rv-list" id="list"></div><div id="detail"></div></div>`;
    $("#f-cam").value = f.camera_id;
    $("#f-code").value = f.code;
    $("#f-plate").value = f.plate;
    let items = [], sel = null, sortBy = "new";
    const setSort = () => $$("#f-sort button").forEach((b) => b.classList.toggle("on", b.dataset.v === sortBy));
    setSort();
    // Client-side, over the cases loaded: the highest priority first; cases with no impact measurement come after
    // the scored ones (a rule-only priority is shown but ranks below a measured one of the same value).
    const prioKey = (v) => (v.priority ? v.priority.priority + (v.impact && v.impact.meaningful !== false && v.impact.score != null ? 0.05 : 0) : -1);
    const sortItems = () => items.sort(sortBy === "prio" ? (a, b) => prioKey(b) - prioKey(a) || b.id - a.id : (a, b) => b.id - a.id);
    const renderList = () => {
      $("#list").innerHTML = items.length ? items.map((v) => rvItem(v)).join("") : `<div class="card empty">${emptyText()}</div>`;
      $$(".rv-item").forEach((el) => el.classList.toggle("sel", !!sel && +el.dataset.vid === sel.id));
    };
    // Why the list is empty, and what to do about it.
    const emptyText = () => {
      const filtered = f.camera_id || f.code || f.plate || f.run_id || qf;
      if (f.status === "pending" && !filtered) return "Nothing is waiting for review. New detections appear here by themselves.";
      const what = f.status ? `${f.status} cases` : "cases";
      return `No ${esc(what)} match these filters.<br><span class="small">Choose <b>All</b> above, another camera or type, or clear the plate search.</span>`;
    };
    const setSeg = () => $$("#f-status button").forEach((b) => { b.classList.toggle("on", b.dataset.v === f.status); b.setAttribute("aria-pressed", String(b.dataset.v === f.status)); });
    setSeg();
    const setQf = () => $$("#f-qwen button").forEach((b) => b.classList.toggle("on", b.dataset.v === qf));
    setQf();

    async function load(keepId) {
      const p = new URLSearchParams({ limit: 300 });
      for (const k of ["camera_id", "code", "status", "run_id", "plate"]) if (f[k]) p.set(k, f[k]);
      const r = await api("/api/violations?" + p);
      items = qf ? r.items.filter(QF[qf]) : r.items;
      const total = qf ? items.length : r.total;
      $("#f-count").textContent = `${total} case${total === 1 ? "" : "s"}`;
      $("#export").href = "/api/export.csv?" + new URLSearchParams(Object.fromEntries(Object.entries({ camera_id: f.camera_id, status: f.status }).filter(([, v]) => v)));
      sortItems();
      renderList();
      let target = items.find((v) => v.id === keepId) || items[0];
      if (keepId && !qf && !items.find((v) => v.id === keepId)) {
        try { const v = await api(`/api/violations/${keepId}`); items.unshift(v); target = v; sortItems(); renderList(); } catch (e) { /* deleted */ }
      }
      select(target ? target.id : null);
    }

    function citeChip(v) {
      if (v.citation_no) return ` <span class="chip" title="Citation ${esc(v.citation_no)}">${esc(v.citation_no)}${v.citation_status === "withdrawn" ? " · withdrawn" : ""}</span>`;
      if (isAdvisory(v.code)) return ' <span class="chip" title="Detected and reviewable, but never cited">advisory</span>';
      return "";
    }

    function rvItem(v) {
      return `<div class="rv-item" data-vid="${v.id}" role="button" tabindex="0" aria-label="Case TV-${v.id}: ${esc(VSHORT[v.code] || v.title)}, ${esc(v.cls)}, ${esc(v.status)}"><img src="${media(v.crop || v.snapshot)}" alt="" loading="lazy" width="64" height="48">
        <div><div class="small">${vlabel(v.code, v.title)} · <b>${esc(v.cls)}</b> ${statusBadge(v.status)}${citeChip(v)}</div>
        <div class="small muted">${esc(summary(v))}${candidateChip(v)}</div><div class="small muted">${esc(v.camera_name)} · ${esc(when(v))}</div>
        <div class="small">${qwenChip(v)}</div>
        <div class="small" data-plate-of="${v.id}">${plateChip(v)}</div><div class="small" data-prio-of="${v.id}">${prioChip(v)}</div></div></div>`;
    }

    function plateBlock(v) {
      const st = v.plate_status || "";
      if (!st) return "";
      const img = v.plate_img ? `<img class="plate-img" src="${media(v.plate_img)}" alt="Number plate">` : "";
      let body;
      if (st === "pending") body = `<div class="muted">Reading the plate from the best frames of this vehicle…</div>`;
      else if (st === "unreadable") body = `<div><b>Not readable in the video</b></div><div class="small muted">The plate was too small or blurred to read reliably${v.plate_img ? " – best view shown" : ""}. Identify the vehicle from the images.</div>`;
      else body = `<div class="plate-text">${esc(v.plate_text)}</div><div class="small muted">${esc(v.plate_text_en)} · confidence ${Math.round((v.plate_conf || 0) * 100)}%</div>
        <div class="small muted">The six-digit number is read automatically (checked on several frames).
        ${st === "partial" ? "City and class letter could not be read" : "City and class letter are a suggestion"} – confirm them on the plate image.</div>`;
      return `<div class="plate-box">${img}<div>${body}</div></div>`;
    }

    // The vision-language model's reading of the case: what happened, why, and whether the photos back the
    // rule up. "Insufficient evidence" is a real answer and is shown as such, never as agreement.
    const VERDICT = {
      supported: { label: "Evidence supports the finding", cls: "ok" },
      insufficient: { label: "Not enough evidence to judge", cls: "warn" },
      contradicted: { label: "Evidence contradicts the finding", cls: "bad" },
    };

    // Latest progress event per case ("explain_stage" over /api/events); cleared when the answer arrives.
    const stageOf = {};
    const STAGE_STEPS = ["prescreen_done", "screening", "escalated", "loading_reasoner", "reasoning"];
    function stageLine(g) {
      if (!g) return `<div class="small">Waiting for the reasoning queue…</div>
        <div class="small muted">A case screened out by the small model finishes in about 15 s; one sent to the large model takes minutes. This line updates as it moves.</div>`;
      const n = STAGE_STEPS.indexOf(g.stage) + 1;
      const eta = g.eta_s ? `<span id="vlm-eta" data-at="${g.at}" data-eta="${g.eta_s}"></span>
        <span class="muted"> (${esc(g.eta_basis || "estimate")}; the real time can be longer)</span>` : "";
      return `<div class="small"><b>Step ${n} of ${STAGE_STEPS.length}:</b> ${esc(g.message)}</div>
        <div class="small muted">${eta}</div>`;
    }
    function tickEta() {
      const el = $("#vlm-eta");
      if (!el) return;
      const run = Math.max(0, Date.now() / 1000 - (+el.dataset.at)), eta = +el.dataset.eta;
      el.textContent = `running ${Math.round(run)} s · usually about ${eta} s for this step` + (run > eta * 1.5 ? " · taking longer than usual, still working" : "");
    }

    function vlmBlock(v) {
      const st = v.vlm_status || "";
      if (st === "pending") {
        return `<div class="vlm-box pending"><div class="vlm-head">${ICON.brain}<b>Reading the evidence…</b></div>
          ${stageLine(stageOf[v.id])}</div>`;
      }
      const x = v.vlm;
      if (!x) return "";
      if (x.source === "qwen_review") return qwenBlock(x);
      if (!x.ok) {
        return `<div class="vlm-box bad"><div class="vlm-head">${ICON.brain}<b>AI check: could not look at this case</b></div>
          <div class="small muted">${esc(x.error || "unknown error")}</div></div>`;
      }
      const again = `<button class="btn small" id="vlm-again" title="Run the AI check on this case again">${ICON.auto}Check again</button>`;
      const stages = vlmStages(x);
      // The two-tier cascade: a case that never reached the reasoner must not look like the reasoner's verdict.
      if (x.decided_by === "prescreen" || x.decided_by === "screen") {
        const unavailable = !!x.reasoner_unavailable;
        const title = x.decided_by === "prescreen" ? "AI check: screened out before any model looked"
          : unavailable ? "AI check: the full check was not available" : "AI check: screened out by the quick check";
        return `<div class="vlm-box ${unavailable ? "warn" : ""}">
          <div class="vlm-head">${ICON.brain}<b>${esc(title)}</b><span class="spacer"></span>${again}</div>
          <div class="vlm-summary">${esc(x.summary || "")}</div>${stages}
          <div class="small muted vlm-foot">No reasoned verdict exists for this case. ${unavailable
            ? "Start the reasoning model or free memory, then press Check again."
            : "A screening decision is weaker than a reasoned one: review the photographs yourself."}</div></div>`;
      }
      const verdict = VERDICT[x.assessment] || VERDICT.insufficient;
      const part = (label, text) => text ? `<div class="vlm-part"><span>${label}</span><p>${esc(text)}</p></div>` : "";
      return `<div class="vlm-box ${verdict.cls}">
        <div class="vlm-head">${ICON.brain}<b>${esc(verdict.label)}</b>
          <span class="vlm-conf">confidence ${Math.round((x.confidence || 0) * 100)}%</span>
          <span class="spacer"></span>${again}</div>
        ${x.downgraded ? `<div class="vlm-overruled">${esc(x.downgraded)}</div>` : ""}
        <div class="vlm-summary">${esc(x.summary || "")}</div>
        ${part("In the photos", x.visible)}
        ${x.other_cameras && !/^(nothing|not applicable|n\/a)\.?$/i.test(x.other_cameras.trim())
            ? part("Other cameras", x.other_cameras) : ""}
        ${part("Before", x.pre_event)}${part("The event", x.event)}
        ${part("After", x.aftermath)}${part("Probable cause", x.cause)}${stages}
        <div class="small muted vlm-foot">AI check (model: ${esc(x.model || "unknown")}${x.backend ? `, ${esc(x.backend)}` : ""}) ·
          ${esc(String(x.seconds || 0))} s · ${esc(String(x.images || 0))} photo(s).
          Written by an AI model from the photographs and the measurements above. Check it against the
          evidence before relying on it; it is not itself evidence.</div></div>`;
    }

    // Which stages looked at this case, with each model and its time. Empty on the single-model path.
    function vlmStages(x) {
      const st = x.stages || [];
      if (!st.length) return "";
      const rows = st.map((g) => {
        if (g.stage === "prescreen") {
          return `<tr><td>Motion pre-screen</td><td>no model</td><td>${g.send ? "passed on" : "stopped"} · score ${esc(String(g.score))}</td><td></td></tr>`;
        }
        if (g.stage === "screen") {
          const said = { yes: "event shown", no: "no event seen", cannot_tell: "cannot tell", unavailable: "no answer" }[g.verdict] || g.verdict;
          return `<tr><td>Screen</td><td>${esc(g.model || "")}</td><td>${esc(said)}${g.verdict !== "unavailable" ? ` · ${Math.round((g.confidence || 0) * 100)}%` : ""}${g.image_label ? ` · looked at: ${esc(g.image_label)}` : ""}${g.error ? ` · ${esc(g.error)}` : ""}</td><td>${esc(String(g.seconds))} s</td></tr>`;
        }
        const vv = g.verdict ? (VERDICT[g.verdict] || {}).label || g.verdict : (g.error ? "not run: " + g.error : "");
        return `<tr><td>Reasoner</td><td>${esc(g.model || "–")}</td><td>${esc(vv)}${g.started_server ? ` · model loaded in ${esc(String(g.load_seconds))} s` : ""}</td><td>${g.seconds ? esc(String(g.seconds)) + " s" : ""}</td></tr>`;
      }).join("");
      const route = x.decided_by === "reasoner" ? "Escalated to the reasoner" : x.decided_by === "screen" ? (x.escalated ? "Escalated, reasoner not reached" : "Stopped at the screen") : "Stopped before any model";
      return `<details class="vlm-stages"><summary>${esc(route)}</summary>
        <table class="kv"><tr><th>Stage</th><th>Model</th><th>Result</th><th>Time</th></tr>${rows}</table>
        <div class="small muted">${esc(x.escalation_reason || "")}</div></details>`;
    }

    // The effect of the event on the traffic around it (surveillance/impact.py): measured against what is normal for
    // this approach at this time of day, scored once the seconds after the event had been seen.
    const qfmt = (q, x) => (fin(x) === null ? "–" : q === "occupancy" ? Math.round(x * 100) + "%" : q === "speed_kph" ? Math.round(x) + " km/h"
      : q === "queue_m" ? Math.round(x) + " m" : q === "wait_s" ? Math.round(x) + " s" : (Math.round(x * 10) / 10) + " /km/lane");
    const SOURCES = { history: (i) => `the usual traffic at this time of day (${(i.baseline_detail && i.baseline_detail.days) || "?"} day(s) of history)`,
      "pre-event": () => "the minutes just before the event (no time-of-day history yet)", none: () => "none" };
    function impactBlock(v) {
      const i = v.impact;
      const head = (extra = "") => `<div class="vlm-head"><b>Traffic impact</b>${extra}</div>`;
      if (!i) return `<div class="vlm-box"> ${head()}<div class="small muted">Not measured yet. The effect on traffic is scored 30 s of video after the event; a case recorded before this was switched on, or outside the road zones, has none.</div></div>`;
      if (i.error || i.meaningful === false) {
        return `<div class="vlm-box warn">${head()}<div class="small muted">No score for this case: ${esc(i.error || (i.notes || []).join("; ") || "nothing could be compared")}</div>${severityBox(i)}</div>`;
      }
      const after = i.window && fin(v.video_time_s) !== null ? Math.round(i.window.t1 - v.video_time_s) : null;
      const seen = i.during && i.during.samples, span = i.window && i.window.seconds;
      const cut = fin(seen) !== null && fin(span) !== null && seen < span - 3;
      const p = v.priority;
      const rows = Object.keys(QNAMES).map((q) => `<tr><th>${QNAMES[q]}</th><td>${qfmt(q, i.during && i.during[q])}</td><td>${qfmt(q, i.baseline && i.baseline[q])}</td>
        <td>${fin(i.deltas && i.deltas[q]) === null ? "–" : (i.deltas[q] > 0 ? "+" : "") + i.deltas[q].toFixed(1)}</td></tr>`).join("");
      return `<div class="vlm-box ${p && p.severity === "high" ? "bad" : p && p.severity === "medium" ? "warn" : "ok"}">
        ${head(`<span class="spacer"></span>${prioChip(v)}`)}
        <div class="vlm-summary">Score ${i.score} <span class="muted small">· ${i.calibrated ? `calibrated (${esc(i.weights_source)}), in vehicle-seconds of excess delay` : "equal weights (uncalibrated): a mean departure, good for ranking only"}</span></div>
        ${p ? `<div class="small secondary">${esc(p.reason)}</div>` : ""}
        <table class="kv impact-kv"><tr><th></th><th>During</th><th>Typical</th><th>Worse by</th></tr>${rows}</table>
        <div class="small muted">“Worse by” is in units of this approach's normal variation; a fall in speed counts as worse. Typical = ${SOURCES[i.baseline_source] ? SOURCES[i.baseline_source](i) : esc(i.baseline_source)}.</div>
        ${fin(i.excess_delay_veh_s) !== null ? `<div class="small">Excess vehicle-delay: <b>${Math.round(i.excess_delay_veh_s)} veh·s</b> over ${fin(i.vehicles_seen) !== null ? i.vehicles_seen : "?"} other vehicles (${i.vehicles_affected || 0} stood still for 3 s or more).
          <span class="muted">A single event's delay is a noisy estimate (it depends on the baseline speed): use it to rank and to fit, not as a measurement to the vehicle-second.</span></div>` : ""}
        <div class="small muted">Zone ${esc(i.zone)} · ${after !== null ? `scored ${after} s after the event` : "scored after the event"}${cut ? `; only ${seen} of ${Math.round(span)} s of that window were seen (the video ended)` : ""}.
          The vehicle that is the event is left out of its own impact.</div>
        ${severityBox(i)}</div>`;
    }
    function severityBox(i) {
      const cur = i.human_severity;
      const names = ["minor", "noticeable", "moderate", "serious", "severe"];
      return `<div class="sev-box"><span class="small secondary">Your severity rating <span class="muted">(1 minor … 5 severe; checks the score, never changes it)</span></span>
        <span class="seg" id="sev">${[1, 2, 3, 4, 5].map((g) => `<button data-g="${g}" title="${names[g - 1]}" class="${cur === g ? "on" : ""}">${g}</button>`).join("")}</span></div>`;
    }
    function bindImpact() {
      $$("#sev button").forEach((b) => b.onclick = async () => {
        if (!sel) return;
        const g = +b.dataset.g, id = sel.id, again = sel.impact && sel.impact.human_severity === g;
        try {
          const v = await api(`/api/violations/${id}/severity`, { method: "POST", body: { grade: again ? null : g } });
          mergeImpact(id, v.impact, v.priority);
        } catch (e) { fail(e); }
      });
    }
    // An impact (or a changed rating) arrived for a case: show it in the list and the open pane, keep the order.
    function mergeImpact(id, impact, priority) {
      const i = items.findIndex((x) => x.id === id);
      if (i < 0) return;
      items[i] = { ...items[i], impact, priority };
      const chip = $(`[data-prio-of="${id}"]`);
      if (chip) chip.innerHTML = prioChip(items[i]);
      if (sel && sel.id === id) { sel = items[i]; const box = $("#impact-block"); if (box) { box.innerHTML = impactBlock(sel); bindImpact(); } }
      if (sortBy === "prio") { sortItems(); renderList(); }
    }

    function select(id) {
      sel = items.find((v) => v.id === id) || null;
      $$(".rv-item").forEach((el) => el.classList.toggle("sel", +el.dataset.vid === id));
      const cur = $(`.rv-item[data-vid="${id}"]`);
      if (cur) cur.scrollIntoView({ block: "nearest" });
      if (id) history.replaceState(null, "", `#/review/${id}`);
      renderDetail();
    }

    function evidenceItems(v) {
      const at = (e) => e.wall_time || `video ${(+e.time_s).toFixed(1)} s`;
      const out = [];
      (v.evidence || []).forEach((e) => out.push({ type: "img", src: media(e.path), label: e.label === "stopped" ? "Stopped" : e.label, sub: at(e) }));
      out.push({ type: "img", src: media(v.snapshot), label: "Scene", sub: (v.code === "V6" ? "best view · " : "reported · ") + when(v) });
      if (v.crop) out.push({ type: "img", src: media(v.crop), label: "Close-up", sub: "full resolution" });
      if (v.clip) out.push({ type: "video", src: media(v.clip), label: "Video clip", sub: "10 s around the event" });
      if (v.plate_img) out.push({ type: "img", src: media(v.plate_img), label: "Plate", sub: "best plate view" });
      return out;
    }

    function timeline(v) {
      const d = v.details || {};
      if (!["V1", "V3", "V7"].includes(v.code) || !d.started) return "";
      const stopped = (v.evidence || []).find((e) => e.label === "stopped");
      return `<div class="timeline">
        <div><span class="tl-dot"></span><b>Stopped</b><span class="muted small">${esc(d.started)}</span></div>
        ${stopped ? `<div><span class="tl-dot"></span><b>Photo 1</b><span class="muted small">${esc(stopped.wall_time || "video " + stopped.time_s + " s")}</span></div>` : ""}
        <div><span class="tl-dot"></span><b>${esc(d.vehicles_passed)} vehicles passed it</b><span class="muted small">traffic moving ${esc(d.traffic_moving_s)} s · queued ${esc(d.queued_s)} s</span></div>
        <div><span class="tl-dot hot"></span><b>Reported after ${Math.round(d.dwell_s)} s</b><span class="muted small">${esc(when(v))}</span></div></div>`;
    }

    // The officer's own three checks. They guide and never block, and they are not sent anywhere.
    const CHECKS = [["vehicle", "The marked vehicle is the right one"], ["visible", "The violation is clearly visible"],
                    ["plate", "The number plate is readable"]];
    const plateNow = (v) => {
      const st = v.plate_status || "";
      if (st === "read" || st === "partial") return `read as <b>${esc(v.plate_text)}</b>${v.plate_text_en ? ` (${esc(v.plate_text_en)})` : ""}`;
      if (st === "pending") return "the camera is still reading it";
      if (st === "unreadable") return "the camera could not read it";
      return "";
    };
    function drawAiLine() {
      const box = $("#ai-line");
      if (!box || !sel) return;
      const [cls, text] = aiLine(sel);
      box.className = "ai-line " + cls;
      box.innerHTML = `${ICON.brain}<span>${esc(text)}</span>`;
    }
    function bindChecks() {
      const answers = {};
      $$("#rv-check [data-q]").forEach((b) => b.onclick = () => {
        answers[b.dataset.q] = b.dataset.a;
        $$(`#rv-check [data-q="${b.dataset.q}"]`).forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", String(x === b)); });
        const noes = CHECKS.filter(([k]) => answers[k] === "no").map(([, q]) => `“${q}”`);
        $("#rv-hint").innerHTML = noes.length
          ? `You answered <b>No</b> to ${esc(noes.join(" and "))}. <b>Reject</b> may be the right decision; add a short reason in the note.`
          : "";
      });
    }

    function renderDetail() {
      const d = $("#detail");
      if (!sel) { d.innerHTML = `<div class="card empty">${ICON.check.replace("<svg", '<svg width="34" height="34"')}<br>All caught up.</div>`; return; }
      const v = sel;
      const ev = evidenceItems(v);
      const main = Math.max(0, ev.findIndex((x) => x.label === "Scene"));
      const rows = Object.entries(v.details).filter(([k]) => k !== "started").map(([k, val]) => [k.replace(/_/g, " "), val]);
      // While a citation stands the decision behind it cannot change (the server refuses too): say why here.
      const lock = hasLiveCitation(v) ? ' disabled title="A citation stands for this case. An administrator has to withdraw it before the decision can change."' : "";
      const tl = timeline(v);
      // Evidence first and large; then the AI check in one line, the officer's checks, the decision. Everything
      // technical is folded away (closed) below; the blocks inside keep their ids, so live updates still reach them.
      d.innerHTML = `<div class="card stack rv-case">
        <div class="row rv-head">${vcode(v.code)}<h2>${esc(v.title)}</h2>${statusBadge(v.status)}<span class="spacer"></span>
          <span class="small muted">Case TV-${v.id}</span>
          ${!v.vlm && v.vlm_status !== "pending"
            ? `<button class="btn small" id="explain" type="button" title="Ask the AI check to look at this case's photographs">${ICON.brain}Run AI check</button>` : ""}
          ${isAdvisory(v.code) ? "" : `<a class="btn small" href="/notice/${v.id}" target="_blank" rel="noopener">${ICON.print}Notice</a>`}</div>
        <div class="evidence">
          <div class="ev-main" id="ev-main"></div>
          <div class="ev-thumbs">${ev.map((x, i) => `<button class="ev-thumb" type="button" data-ev="${i}">
            ${x.type === "video" ? `<span class="ev-vid">▶</span>` : `<img src="${x.src}" alt="" loading="lazy">`}
            <span class="ev-label">${esc(x.label)}</span></button>`).join("")}</div>
          <div class="small muted" id="clip-note"></div>
        </div>
        <div class="ai-line" id="ai-line" role="status"></div>
        <div class="small secondary">${esc(summary(v))}${candidateChip(v)}</div>
        <div id="cite-block"></div>
        <fieldset class="rv-check" id="rv-check"><legend>Before you decide</legend>
          ${CHECKS.map(([k, q]) => `<div class="rv-q"><span class="rv-qtext">${esc(q)}${k === "plate" ? ` <span class="small muted" id="rv-plate-now">${plateNow(v) ? "– " + plateNow(v) : ""}</span>` : ""}</span>
            <span class="seg" role="group" aria-label="${esc(q)}"><button type="button" data-q="${k}" data-a="yes" aria-pressed="false">Yes</button><button type="button" data-q="${k}" data-a="no" aria-pressed="false">No</button></span></div>`).join("")}
          <div class="rv-hint" id="rv-hint" role="status"></div>
          <div class="small muted">Only a guide for you: the answers are not saved and never stop a decision.</div>
        </fieldset>
        <details class="rv-more"><summary>AI check: full notes</summary><div id="vlm-block">${vlmBlock(v)}</div></details>
        <details class="rv-more"><summary>Traffic impact</summary><div id="impact-block">${impactBlock(v)}</div></details>
        <details class="rv-more" id="plate-more"${v.plate_status ? "" : " hidden"}><summary>Number plate details</summary><div id="plate-block">${plateBlock(v)}</div></details>
        ${tl ? `<details class="rv-more"><summary>Timeline</summary>${tl}</details>` : ""}
        <details class="rv-more"><summary>Case details (vehicle, camera, measurements)</summary><div class="grid2"><table class="kv">
            <tr><th>Vehicle</th><td>${esc(v.cls)} #${v.track_id} <span class="muted">(class ${Math.round(v.class_conf * 100)}% consistent)</span></td></tr>
            <tr><th>Time</th><td>${esc(when(v))}</td></tr><tr><th>Camera</th><td>${esc(v.camera_name)}</td></tr>
            <tr><th>Position</th><td>${esc(v.camera_location || "–")}</td></tr>
            <tr><th>Zone</th><td>${esc(v.zone)}${v.areas ? ` · ${esc(v.areas.replace(/_/g, " "))}` : ""}</td></tr></table>
          <table class="kv">${rows.map(([k, val]) => `<tr><th>${esc(k)}</th><td>${esc(val)}</td></tr>`).join("")}</table></div></details>
        <div class="rv-decide" id="rv-decide">
          <label class="field">Reviewer note<input id="note" value="${esc(v.note || "")}" placeholder="Optional, e.g. plate number or reason for rejecting…" autocomplete="off"></label>
          <div class="rv-actions"><button class="btn good" type="button" id="ok"${lock}>${ICON.check}Confirm <kbd>C</kbd></button>
            <button class="btn bad" type="button" id="no"${lock}>${ICON.cross}Reject <kbd>R</kbd></button>
            ${v.status !== "pending" ? `<button class="btn" type="button" id="undo"${lock}>Reopen case</button>` : ""}
            <span class="spacer"></span><span class="small muted rv-foot">Rejected cases are kept out of statistics and show how accurate each rule is.</span></div></div></div>`;
      drawAiLine();
      bindChecks();
      const show = (i) => {
        const x = ev[i];
        $$(".ev-thumb", d).forEach((b) => b.classList.toggle("on", +b.dataset.ev === i));
        $("#ev-main").innerHTML = x.type === "video"
          ? `<video src="${x.src}" controls muted autoplay loop playsinline preload="auto"></video>`
          : `<img src="${x.src}" alt="${esc(x.label)}" data-zoom="${x.src}" data-caption="${esc(x.label + " · " + x.sub)}" title="Click to enlarge">`;
        $("#ev-main").insertAdjacentHTML("beforeend", `<div class="ev-caption"><b>${esc(x.label)}</b> · ${esc(x.sub)}${x.type === "img" ? ` <span class="muted">· click to enlarge</span>` : ""}</div>`);
        const vid = $("video", $("#ev-main"));
        $("#clip-note").textContent = "";
        if (vid) vid.onerror = () => { $("#clip-note").textContent = "Clip is still being prepared (a few seconds after the event) or unavailable."; };
      };
      $$(".ev-thumb", d).forEach((b) => b.onclick = () => show(+b.dataset.ev));
      show(main);
      $("#ok").onclick = () => decide("confirmed");
      $("#no").onclick = () => decide("rejected");
      if ($("#undo")) $("#undo").onclick = () => decide("pending");
      if ($("#explain")) $("#explain").onclick = () => explain(false);
      if ($("#vlm-again")) $("#vlm-again").onclick = () => explain(true);
      renderCite();
      bindImpact();
    }

    // ---- e-prosecution: what this case can be as a citation, and what has been done with it.
    // (The boxes reuse the model-verdict box styles: ok / warn / bad on the left edge.)
    function citationBlock(v) {
      if (isAdvisory(v.code)) {
        return `<div class="vlm-box warn"><div class="vlm-head"><b>Advisory — not citable</b></div>
          <div class="small muted">${esc(v.code)} (${esc(VSHORT[v.code] || v.title)}) is detected and reviewed so that its accuracy can be measured, but it never supports a
          citation: it has no notice and does not appear in a driver's portal.</div></div>`;
      }
      if (v.citation_no) {
        const withdrawn = v.citation_status === "withdrawn";
        return `<div class="vlm-box ${withdrawn ? "bad" : "ok"}"><div class="vlm-head"><b>Citation ${esc(v.citation_no)}</b>
            <span class="vlm-conf">${esc(v.citation_status || "")}</span><span class="spacer"></span>
            <button class="btn small" id="verify">Verify evidence</button>
            ${isAdmin() && v.citation_status === "issued" ? '<button class="btn small bad" id="withdraw">Withdraw</button>' : ""}</div>
          <div class="small muted">Every evidence file was hashed when this citation was issued. Verify hashes them again now and names any that differ.</div>
          ${v.citation_explanation ? `<div class="vlm-part" style="margin-top:8px"><span>Told to the driver</span><p>${esc(v.citation_explanation)}</p></div>` : ""}
          <div id="verify-out"></div></div>`;
      }
      if (v.status !== "confirmed") return "";
      if (v.plate_status === "read" || v.plate_status === "partial") {
        return `<div class="vlm-box"><div class="vlm-head"><b>Confirmed — ready for a citation</b><span class="spacer"></span>
            <button class="btn small good" id="cite">Issue citation</button></div>
          <div class="small muted">Issuing numbers the citation, seals every evidence file with a SHA-256 hash, and makes the smaller copy of the clip that the driver is shown.</div></div>`;
      }
      return `<div class="vlm-box warn"><div class="vlm-head"><b>Cannot be cited yet</b></div>
        <div class="small muted">${v.plate_status === "pending" ? "The number plate is still being read." : "The number plate could not be read, so the vehicle cannot be named in a citation."}</div></div>`;
    }

    function renderCite() {
      const box = $("#cite-block");
      if (!box || !sel) return;
      box.innerHTML = citationBlock(sel);
      if ($("#cite")) $("#cite").onclick = issueCitation;
      if ($("#verify")) $("#verify").onclick = verifyCitation;
      if ($("#withdraw")) $("#withdraw").onclick = withdrawCitation;
    }

    // Put a changed citation into the list and the open pane without losing the reviewer's place.
    function citationChanged(id, fields) {
      const i = items.findIndex((x) => x.id === id);
      if (i < 0) return;
      items[i] = { ...items[i], ...fields };
      const row = $(`.rv-item[data-vid="${id}"]`);
      if (row) row.outerHTML = rvItem(items[i]);
      if (sel && sel.id === id) select(id);
    }

    async function issueCitation() {
      if (!sel) return;
      const id = sel.id, btn = $("#cite");
      btn.disabled = true;
      btn.textContent = "Issuing…";             // it hashes the files and makes the driver's copy: a few seconds
      try {
        const c = await api(`/api/violations/${id}/citation`, { method: "POST" });
        (c.warnings || []).forEach((w) => toast(esc(w), "error", null, 9000));
        toast(`Citation ${esc(c.citation_no)} ${c.created ? "issued" : "already issued"}`);
        citationChanged(id, { citation_no: c.citation_no, citation_status: c.status, delivery_clip: c.delivery_clip });
      } catch (e) {
        if ($("#cite")) { $("#cite").disabled = false; $("#cite").textContent = "Issue citation"; }
        fail(e);
      }
    }

    async function verifyCitation() {
      if (!sel || !sel.citation_no) return;
      const out = $("#verify-out");
      out.innerHTML = '<div class="small muted" style="margin-top:6px">Checking every file…</div>';
      try {
        const r = await api(`/api/citations/${encodeURIComponent(sel.citation_no)}/verify`);
        const bad = r.files.filter((f) => f.status !== "match");
        const caseBad = Object.entries(r.case).filter(([, s]) => s !== "match");
        out.innerHTML = r.ok
          ? `<div class="small" style="margin-top:6px"><b>Intact.</b> All ${r.counts.match} files match what was sealed, and the sealed record is unchanged.</div>`
          : `<div class="small" style="margin-top:6px;color:var(--critical-ink)"><b>Not intact.</b>
              ${r.bundle.status !== "match" ? "<div>The sealed record itself has been altered.</div>" : ""}
              ${bad.map((f) => `<div>${esc(f.status)}: ${esc(f.path)}</div>`).join("")}
              ${caseBad.map(([k, s]) => `<div>case ${esc(k.replace(/_/g, " "))}: ${esc(s)}</div>`).join("")}</div>`;
      } catch (e) { out.innerHTML = ""; fail(e); }
    }

    function withdrawCitation() {
      if (!sel || !sel.citation_no) return;
      const id = sel.id, no = sel.citation_no;
      const m = modal(`<div class="modal-head"><h2>Withdraw ${esc(no)}?</h2></div>
        <p class="secondary">The citation stops applying and the driver sees it as withdrawn. It stays on record with your name and the reason, and its number is never used again. Say why:</p>
        <label class="field">Reason for withdrawing<input id="why" maxlength="500" placeholder="e.g. plate misread on review…" autocomplete="off"></label>
        <div class="errors" id="why-err" role="alert"></div>
        <div class="row" style="justify-content:flex-end"><button class="btn" type="button" data-close>Cancel</button><button class="btn bad" type="button" id="go">Withdraw citation</button></div>`);
      setTimeout(() => $("#why", m.el).focus(), 0);
      $("#go", m.el).onclick = async () => {
        const btn = $("#go", m.el), reason = $("#why", m.el).value.trim();
        if (!reason) { $("#why-err", m.el).textContent = "Write the reason first: it is kept on record and the driver can see it."; $("#why", m.el).focus(); return; }
        btn.disabled = true; btn.textContent = "Withdrawing…";
        try {
          const c = await api(`/api/citations/${encodeURIComponent(no)}/withdraw`, { method: "POST", body: { reason } });
          m.close();
          toast(`Citation ${esc(no)} withdrawn`, "ok");
          citationChanged(id, { citation_status: c.status });
        } catch (e) { $("#why-err", m.el).textContent = e.message; btn.disabled = false; btn.textContent = "Withdraw citation"; }
      };
    }

    async function explain(force) {
      if (!sel) return;
      const id = sel.id;
      try {
        const r = await api(`/api/violations/${id}/explain`, { method: "POST", body: { force } });
        patch(r.violation);
      } catch (e) { fail(e); }
    }

    // Merge a server copy of a case into the list and the open detail pane, without losing the reviewer's
    // unsaved note or overwriting a review decision made while the model was thinking.
    function patch(v) {
      const i = items.findIndex((x) => x.id === v.id);
      if (i < 0) return;
      items[i] = { ...items[i], ...v, status: items[i].status, note: items[i].note };
      if (sel && sel.id === v.id) {
        sel = items[i];
        const box = $("#vlm-block");
        if (box) box.innerHTML = vlmBlock(sel);
        drawAiLine();
        const btn = $("#explain");
        if (btn && (sel.vlm || sel.vlm_status === "pending")) btn.remove();
        if ($("#vlm-again")) $("#vlm-again").onclick = () => explain(true);
      }
    }

    let deciding = false, alive = true;
    onLeave(() => { alive = false; });
    async function decide(status) {
      if (!sel || deciding) return;
      const before = { id: sel.id, status: sel.status, note: sel.note || "" };
      deciding = true;
      try {
        const v = await api(`/api/violations/${sel.id}`, { method: "PATCH", body: { status, note: $("#note").value } });
        const idx = items.findIndex((x) => x.id === before.id);
        if (before.status === "pending" && status !== "pending") { state.pending = Math.max(0, state.pending - 1); renderPendingCount(); }
        if (f.status && f.status !== status) {
          items.splice(idx, 1);
          $(`.rv-item[data-vid="${v.id}"]`).remove();
          const next = items[idx] || items[idx - 1];
          select(next ? next.id : null);
        } else {
          items[idx] = v;
          const el = $(`.rv-item[data-vid="${v.id}"] .status-badge`);
          if (el) el.outerHTML = statusBadge(v.status);
          const next = items[idx + 1];
          select(next ? next.id : v.id);
        }
        offerUndo(before, v, idx);
      } catch (e) { fail(e); } finally { deciding = false; }
    }

    // "Case TV-123 confirmed. [Undo]" for 10 s. Undo puts back the status and the note the case had before; the
    // server refuses (409) if a citation has been issued in the meantime, and the page says so in plain words.
    function offerUndo(before, after, idx) {
      if (undoToast) undoToast.remove();
      const word = { confirmed: "confirmed", rejected: "rejected", pending: "reopened" }[after.status] || after.status;
      const t = toast(`<span>Case TV-${before.id} ${esc(word)}.</span> <button type="button" class="btn small toast-undo">Undo</button>`, "ok", null, 10000);
      undoToast = t;
      t.querySelector(".toast-undo").addEventListener("click", async (e) => {
        e.stopPropagation();
        const b = e.currentTarget;
        b.disabled = true; b.textContent = "Undoing…";
        const done = () => { t.remove(); if (undoToast === t) undoToast = null; };
        try {
          const v = await api(`/api/violations/${before.id}`, { method: "PATCH", body: { status: before.status, note: before.note } });
          done();
          refreshPending();                       // the true count from the server, whatever happened meanwhile
          if (alive) restoreCase(v, idx);
          toast(`Undone: case TV-${v.id} is ${esc(v.status)} again.`, "ok", null, 3000);
        } catch (err) {
          done();
          toast(esc(err.status === 409 ? `Could not undo. ${err.message} The decision stays as it is.` : `Could not undo: ${err.message}`), "error");
        }
      });
    }
    // Put an undone case back where it was in the list and open it again.
    function restoreCase(v, idx) {
      const i = items.findIndex((x) => x.id === v.id);
      if (i >= 0) items[i] = v;
      else if (!f.status || f.status === v.status) items.splice(Math.max(0, Math.min(idx, items.length)), 0, v);
      sortItems();
      renderList();
      if (items.some((x) => x.id === v.id)) select(v.id);
    }

    // On a phone the case opens under the list: bring it into view when one is tapped.
    const showDetail = () => { if (matchMedia("(max-width: 1100px)").matches) $("#detail").scrollIntoView({ block: "start" }); };
    $("#list").addEventListener("click", (e) => { const it = e.target.closest("[data-vid]"); if (it) { select(+it.dataset.vid); showDetail(); } });
    $("#list").addEventListener("keydown", (e) => {
      const it = e.target.closest("[data-vid]");
      if (it && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); select(+it.dataset.vid); }
    });
    $("#f-cam").onchange = () => { f.camera_id = $("#f-cam").value; f.run_id = ""; load(); };
    $("#f-code").onchange = () => { f.code = $("#f-code").value; load(); };
    $$("#f-sort button").forEach((b) => b.onclick = () => { sortBy = b.dataset.v; setSort(); sortItems(); renderList(); });
    let pt = null;
    $("#f-plate").oninput = () => { clearTimeout(pt); pt = setTimeout(() => { f.plate = $("#f-plate").value.trim(); if (f.plate) f.status = ""; setSeg(); load(); }, 300); };
    $$("#f-status button").forEach((b) => b.onclick = () => { f.status = b.dataset.v; setSeg(); load(); });
    $$("#f-qwen button").forEach((b) => b.onclick = () => {
      qf = b.dataset.v;
      if (qf === "police" || qf === "notviol") f.status = "pending";      // what still waits for a person
      else if (qf === "auto") f.status = "";                              // issued cases are confirmed, not pending
      setSeg(); setQf(); load();
    });
    const onKey = (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName) || e.metaKey || e.ctrlKey) return;
      const idx = items.findIndex((x) => sel && x.id === sel.id);
      if (e.key === "c" || e.key === "C") decide("confirmed");
      else if (e.key === "r" || e.key === "R") decide("rejected");
      else if (e.key === "ArrowDown" || e.key === "j") { if (items[idx + 1]) select(items[idx + 1].id); e.preventDefault(); }
      else if (e.key === "ArrowUp" || e.key === "k") { if (items[idx - 1]) select(items[idx - 1].id); e.preventDefault(); }
    };
    document.addEventListener("keydown", onKey);
    const etaTimer = setInterval(tickEta, 1000);
    onLeave(() => { document.removeEventListener("keydown", onKey); clearInterval(etaTimer); });
    listeners.add((msg) => {
      if (msg.type === "plate") {
        const v = msg.violation, i = items.findIndex((x) => x.id === v.id);
        if (i < 0) return;
        items[i] = { ...items[i], ...v, status: items[i].status, note: items[i].note };
        const chip = $(`[data-plate-of="${v.id}"]`);
        if (chip) chip.innerHTML = plateChip(v);
        if (sel && sel.id === v.id) {
          sel = items[i];
          $("#plate-block").innerHTML = plateBlock(sel);
          if ($("#plate-more")) $("#plate-more").hidden = !sel.plate_status;
          if ($("#rv-plate-now")) $("#rv-plate-now").innerHTML = plateNow(sel) ? "– " + plateNow(sel) : "";
        }
      }
      if (msg.type === "explanation") { delete stageOf[msg.violation.id]; patch(msg.violation); }
      if (msg.type === "explain_stage") {
        stageOf[msg.violation_id] = msg;
        const box = $("#vlm-block");
        if (sel && sel.id === msg.violation_id && sel.vlm_status === "pending" && box) { box.innerHTML = vlmBlock(sel); tickEta(); drawAiLine(); }
      }
      if (msg.type === "impact") {
        mergeImpact(msg.violation_id, msg.impact, msg.priority);
        if (msg.priority && msg.priority.severity === "high") toast(`<b>High-impact case TV-${msg.violation_id}</b><br><span class="muted">${esc(msg.priority.reason)}</span>`, "violation", () => go(`#/review/${msg.violation_id}`), 9000);
      }
    });
    listeners.add((msg) => {
      if (msg.type === "violation" && (!f.status || f.status === "pending") && (!f.camera_id || +f.camera_id === msg.camera_id)
          && (!qf || QF[qf](msg.violation))) {
        const v = msg.violation;
        items.unshift(v);
        $("#list").querySelector(".empty")?.remove();
        $("#list").insertAdjacentHTML("afterbegin", rvItem(v));
        if (!sel) select(v.id);
      }
    });
    await load(selectId);
  }

  // ------------------------------------------------------------------ statistics
  // ---------------------------------------------------------------- vehicles across cameras
  // ------------------------------------------------------------------ disputes
  // A driver contests an issued citation. The model's reading is advisory (it only orders this list); a controller
  // or administrator decides, with a reason the driver is shown.
  const D_MODEL = { evidence_supports_driver: ["bad", "AI check: the evidence does not seem to show the violation"],
                    evidence_supports_citation: ["ok", "AI check: the evidence seems to support the citation"],
                    insufficient: ["", "AI check: the evidence cannot settle it"] };
  const D_STATUS = { open: "Open", upheld: "Upheld", accepted: "Accepted (citation withdrawn)", moot: "Moot (citation withdrawn)" };

  async function pageDisputes(main, selectId) {
    main.innerHTML = `<div class="page-head"><h1>Disputes</h1><span class="spacer"></span>
        <select id="d-filter" aria-label="Which disputes"><option value="open">Open</option><option value="decided">Decided</option><option value="all">All</option></select></div>
      <div class="review-grid"><div class="card" id="d-list" style="max-height:78vh;overflow:auto"></div><div id="d-detail"></div></div>`;
    const filter = $("#d-filter");
    let items = [], sel = selectId;

    const modelChip = (d) => {
      const m = d.model && D_MODEL[d.model.assessment];
      return m ? `<span class="chip ${m[0]}" title="Advice only: a person decides">${esc(m[1])}</span>` : `<span class="chip" title="Advice only: a person decides">${esc(d.model_label)}</span>`;
    };
    const row = (d) => `<a class="feed-item${d.id === sel ? " active" : ""}" href="#/disputes/${d.id}" data-id="${d.id}" style="display:block;padding:9px 6px;border-top:1px solid var(--border)">
        <div><b>${esc(d.citation_no)}</b> ${d.code ? vlabel(d.code) : ""} <span class="muted small">${esc(d.plate || "")}</span></div>
        <div class="small muted">Filed ${esc((d.filed_at || "").replace("T", " "))} · ${esc(D_STATUS[d.status] || d.status)}</div>
        ${d.status === "open" ? `<div style="margin-top:3px">${modelChip(d)}</div>` : ""}</a>`;

    async function load() {
      const r = await api(`/api/disputes?status=${filter.value}&limit=200`);
      items = r.items;
      $("#d-list").innerHTML = items.length ? items.map(row).join("")
        : `<div class="empty">${filter.value === "open" ? "No open disputes. When a driver disputes a citation it appears here." : "No disputes in this list."}</div>`;
      $$("#d-list .feed-item").forEach((el) => el.onclick = (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey) return;
        e.preventDefault(); sel = +el.dataset.id; go(`#/disputes/${sel}`);
      });
      if (sel) await show(sel); else $("#d-detail").innerHTML = '<div class="card empty">Pick a dispute. Those the AI check thinks the evidence does not support are listed first; the AI check never decides.</div>';
      refreshDisputes();
    }
    filter.onchange = () => { sel = null; load().catch(fail); };

    async function show(id) {
      let d;
      try { d = await api(`/api/disputes/${id}`); } catch (e) { $("#d-detail").innerHTML = `<div class="card errors">${esc(e.message)}</div>`; return; }
      const c = d.case, ct = d.citation, m = d.model;
      const imgs = c ? [[c.snapshot, "The scene, vehicle outlined"], [c.crop, "Close-up"], ...(c.evidence || []).map((e) => [e.path, e.label]),
                        [c.plate_img, "Number plate as read"]].filter((x) => x[0]) : [];
      const open = d.status === "open";
      $("#d-detail").innerHTML = `<div class="card">
        <div class="card-head"><h2>Dispute of ${esc(d.citation_no)}</h2><span class="spacer" style="flex:1"></span>
          <span class="chip">${esc(D_STATUS[d.status] || d.status)}</span></div>
        ${c ? `<div class="small"><b>${esc(c.code)} ${esc(c.title)}</b> · ${esc(c.cls || "")} · ${esc(c.plate_text_en || "")} · ${esc(c.wall_time || "")} · ${esc(c.camera_name || "")}
          · <a href="#/review/${c.id}">open the case</a></div>
          <div class="small muted" style="margin-top:3px">The rule claims: ${esc(c.code_claim)}</div>` : '<div class="small muted">The case itself is no longer on the server.</div>'}
        ${ct ? `<div class="small muted" style="margin-top:3px">Citation issued ${esc((ct.issued_at || "").replace("T", " "))} by ${esc(ct.issued_by_name || "")} · status ${esc(ct.status)} · fine ${esc(ct.fine_text)}${c && c.reviewed_by_name ? " · case confirmed by " + esc(c.reviewed_by_name) : ""}</div>` : ""}
        <div class="ev" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin:12px 0">
          ${imgs.map(([p, cap]) => `<figure style="margin:0"><a href="${esc(media(p))}" target="_blank" rel="noopener"><img src="${esc(media(p))}" alt="${esc(cap)}" style="width:100%;border-radius:8px" loading="lazy"></a><figcaption class="small muted">${esc(cap)}</figcaption></figure>`).join("")}
          ${c && c.clip ? `<figure style="margin:0"><video src="${esc(media(c.clip))}" controls muted playsinline preload="metadata" style="width:100%;border-radius:8px"></video><figcaption class="small muted">Video clip</figcaption></figure>` : ""}</div>
        <div class="vlm-box"><div class="vlm-head"><b>The driver's statement</b><span class="spacer"></span><span class="small muted">filed ${esc((d.filed_at || "").replace("T", " "))}</span></div>
          <div style="white-space:pre-wrap;margin-top:5px">${esc(d.statement)}</div></div>
        <div class="vlm-box ${m ? (D_MODEL[m.assessment] || [""])[0] : ""}"><div class="vlm-head"><b>${esc(d.model_label)}</b><span class="spacer"></span>
            ${m ? `<span class="vlm-conf">confidence ${Math.round(m.confidence * 100)}%</span>` : ""}
            ${open ? '<button class="btn small" id="recheck">Check again</button>' : ""}</div>
          ${m ? `<div class="small" style="margin-top:5px"><b>What the AI check says the images show:</b> ${esc(m.what_the_images_show)}</div>
            <div class="small" style="margin-top:4px"><b>Does the statement match:</b> ${esc(m.does_the_statement_match_the_images)}</div>
            ${m.guard_note ? `<div class="small" style="margin-top:4px;color:var(--warning-ink)">${esc(m.guard_note)}</div>` : ""}
            ${m.statement_addresses_model ? '<div class="small" style="margin-top:4px;color:var(--warning-ink)">The statement seems to address the AI check rather than describe the incident; it was treated as data and ignored as instructions.</div>' : ""}
            <div class="small muted" style="margin-top:4px">AI check (model: ${esc(m.model)}, via ${esc(m.backend)}) · ${m.images} image(s) · ${m.seconds} s</div>` : (d.model_error ? `<div class="small muted">${esc(d.model_error)}</div>` : "")}
          <div class="small muted" style="margin-top:6px">${esc(d.model_limits)}</div></div>
        ${open ? `<div class="vlm-box"><b>Your decision</b>
            <div class="small muted" style="margin:4px 0">The driver is shown your reason. Accepting withdraws the citation (reason recorded as “dispute accepted: …”); upholding keeps it.</div>
            <label class="sr-only" for="d-reason">Reason for your decision</label>
            <textarea id="d-reason" maxlength="450" placeholder="Reason, at least 10 characters…" style="width:100%;min-height:70px;box-sizing:border-box"></textarea>
            <div class="errors" id="d-err" role="alert"></div>
            <div class="row" style="justify-content:flex-end;margin-top:6px"><button class="btn bad" type="button" id="d-accept">Accept dispute (withdraw citation)</button>
              <button class="btn good" type="button" id="d-uphold">Uphold citation</button></div></div>`
          : `<div class="vlm-box"><b>Decided</b>${d.decided_by_name ? " by " + esc(d.decided_by_name) : ""} ${esc((d.decided_at || "").replace("T", " "))}
            <div class="small" style="margin-top:4px">${esc(d.decision_reason)}</div></div>`}
        <details style="margin-top:8px"><summary class="small muted">History (${(d.trail || []).length})</summary>
          ${(d.trail || []).map((a) => `<div class="small muted">${esc(a.at.replace("T", " "))} · ${esc(a.who)} · ${esc(a.action)} · ${esc(a.detail)}</div>`).join("")}</details></div>`;
      const decide = async (decision) => {
        const reason = $("#d-reason").value.trim(), err = $("#d-err");
        err.textContent = "";
        if (reason.length < 10) { err.textContent = "Write a reason of at least 10 characters first: the driver is shown it."; $("#d-reason").focus(); return; }
        if (decision === "accept" && !(await confirmBox(`This withdraws citation ${esc(d.citation_no)}. The driver sees it as void.`, "Withdraw it"))) return;
        const btns = [$("#d-accept"), $("#d-uphold")];
        btns.forEach((b) => { b.disabled = true; });
        try { await api(`/api/disputes/${id}/decide`, { method: "POST", body: { decision, reason } });
              toast(decision === "accept" ? "Dispute accepted; citation withdrawn" : "Citation upheld", "ok"); await load(); }
        catch (e) { err.textContent = e.message; btns.forEach((b) => { if (b.isConnected) b.disabled = false; }); }
      };
      if (open) {
        $("#d-uphold").onclick = () => decide("uphold");
        $("#d-accept").onclick = () => decide("accept");
        $("#recheck").onclick = async () => { try { await api(`/api/disputes/${id}/recheck`, { method: "POST" }); toast("Model check queued"); } catch (e) { fail(e); } };
      }
    }
    listeners.add((msg) => { if (msg.type === "dispute") load().catch(() => {}); });
    await load();
  }

  async function pageVehicles(root, selected) {
    const fmtTime = (t) => t ? new Date(t * 1000).toLocaleString() : "-";
    root.innerHTML = `<div class="row page-head"><h1>Vehicles across cameras</h1><span class="spacer"></span>
        <span class="small muted" id="v-routes"></span>
        ${isAdmin() ? `<button class="btn" id="v-add">${ICON.plus}Add camera views</button>` : ""}
        <button class="btn primary" id="v-link">${ICON.auto}Match vehicles across cameras</button></div>
      <div class="card" id="v-upload" hidden>
        <div class="card-head"><h2>Several views of one place</h2><span class="spacer"></span>
          <button class="btn small" id="v-cancel">${ICON.cross}Close</button></div>
        <div class="small secondary">Choose every video of the same junction or stretch of road. Each becomes
          its own camera, they are analysed one after another, and the vehicles are matched across them at the
          end. Recording times are read from the file names where possible - matching is most accurate when
          the clips overlap in real time.</div>
        <label class="field">Place<input id="v-site" placeholder="e.g. Kakoli footbridge"></label>
        <label class="field">Location note<input id="v-loc" placeholder="optional, e.g. Banani"></label>
        <label class="field">Videos
          <input id="v-files" type="file" multiple accept="video/*,.mp4,.mov,.mkv,.avi,.ts,.webm"></label>
        <div id="v-chosen" class="small muted"></div>
        <div class="row"><button class="btn primary" id="v-go">${ICON.play}Upload and analyse</button>
          <span class="small muted" id="v-prog"></span></div>
      </div>
      <div class="card" id="v-site-status" hidden></div>
      <div class="card" id="v-status" hidden></div>
      <div class="card"><div class="small secondary">A vehicle is recognised on a second camera from where
        and when it crossed, how fast it was going, how wide it is, its class, and the colour of its body -
        or of the rider's clothing on a two-wheeler. Matching happens in metres on the road, so it is the
        same test at every camera. Where two vehicles cannot be told apart, nothing is linked.</div></div>
      <div id="v-body"></div>`;

    async function refreshStatus() {
      const st = await api("/api/link");
      $("#v-routes").textContent = st.routes_known ? `${st.routes_known} route(s) learned` : "";
      const box = $("#v-status");
      if (st.state === "running") {
        box.hidden = false;
        box.innerHTML = `<div class="row"><b>Matching…</b><span class="muted small">${esc(st.message || "")}</span></div>
          <pre class="small muted vlog">${esc((st.log || []).slice(-8).join("\n"))}</pre>`;
        setTimeout(refreshStatus, 1200);
      } else if (st.result) {
        const r = st.result;
        box.hidden = false;
        box.innerHTML = `<div class="small"><b>${esc(st.message || "")}</b></div>
          <div class="small muted">${r.tracklets} vehicle passes · ${r.linked} links · ${r.multi_camera || 0} seen by more than one camera${st.seconds ? ` · ${st.seconds}s` : ""}</div>
          ${(r.flows || []).map((f) => `<div class="small muted">route ${esc(f.name)}: camera ${f.from_camera} (${esc(f.from_direction)}) → camera ${f.to_camera} (${esc(f.to_direction)}), ${f.gap_m} m apart${f.refused && f.refused.length ? ` · ${esc(f.refused.join(", "))} too alike to link` : ""}</div>`).join("")}`;
      } else { box.hidden = true; }
    }

    async function load() {
      const r = await api("/api/vehicles?min_cameras=2&limit=100");
      const body = $("#v-body");
      if (!r.items.length) {
        body.innerHTML = `<div class="card empty">No vehicle has been matched across cameras yet.<br>
          <span class="small muted">${r.tracklets} vehicle pass(es) recorded. Analyse at least two cameras,
          then press <b>Match vehicles across cameras</b>.</span></div>`;
        return;
      }
      body.innerHTML = `<div class="card"><table class="kv wide"><tr><th>Vehicle</th><th>Class</th>
        <th>Cameras</th><th>Passes</th><th>First seen</th><th>Last seen</th></tr>
        ${r.items.map((v) => `<tr class="vrow" data-gid="${v.global_id}"><td><b>${esc(v.display_id || "V-" + v.global_id)}</b></td>
          <td>${esc((v.classes || "").split(",")[0])}</td><td>${v.cameras}</td><td>${v.passes}</td>
          <td class="small">${esc(fmtTime(v.first_seen))}</td><td class="small">${esc(fmtTime(v.last_seen))}</td></tr>`).join("")}
        </table></div><div id="v-journey"></div>`;
      $$(".vrow").forEach((el) => el.onclick = () => go(`#/vehicles/${el.dataset.gid}`));
      if (selected) showJourney(selected);
    }

    async function showJourney(gid) {
      const j = await api(`/api/vehicles/${gid}`);
      $("#v-journey").innerHTML = `<div class="card"><div class="card-head"><h2>Vehicle ${esc(j.display_id || "V-" + gid)}${(j.merged_ids || []).length ? ` <span class="small muted">(also ${j.merged_ids.map((m) => "DV-" + String(m).padStart(6, "0")).join(", ")})</span>` : ""}</h2>
        <span class="spacer"></span><span class="small muted">${j.passes.length} camera(s), in order</span></div>
        <div class="timeline">${j.passes.map((p, i) => `<div><span class="tl-dot${i ? "" : " hot"}"></span>
          <b>${esc(p.camera_name)}</b>
          <span class="muted small">${esc(p.camera_location || "")} · ${esc(fmtTime(p.t_cross))} ·
          ${Math.round((p.speed || 0) * 3.6)} km/h · ${esc(p.cls || "")}${p.seconds_from_previous !== undefined
            ? ` · ${p.seconds_from_previous}s after the previous camera` : ""}
          ${p.link_source ? ` · linked ${esc(p.link_source)}` : ""}</span></div>`).join("")}</div></div>`;
      $("#v-journey").scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    if ($("#v-add")) $("#v-add").onclick = () => { $("#v-upload").hidden = !$("#v-upload").hidden; };
    $("#v-cancel").onclick = () => { $("#v-upload").hidden = true; };
    $("#v-files").onchange = () => {
      const f = [...($("#v-files").files || [])];
      $("#v-chosen").textContent = f.length
        ? `${f.length} video(s): ` + f.map((x) => `${x.name} (${(x.size / 1e6).toFixed(0)} MB)`).join(", ")
        : "";
    };
    $("#v-go").onclick = async () => {
      const files = [...($("#v-files").files || [])];
      if (!files.length) return fail(new Error("Choose at least one video"));
      const fd = new FormData();
      fd.append("name", $("#v-site").value);
      fd.append("location", $("#v-loc").value);
      fd.append("zone_mode", "auto");
      files.forEach((f) => fd.append("files", f));
      $("#v-go").disabled = true;
      try {
        await postForm("/api/sites/upload", fd, (pct) => { $("#v-prog").textContent = `uploading ${pct}%`; });
        $("#v-prog").textContent = "";
        $("#v-upload").hidden = true;
        siteStatus();
      } catch (e) { fail(e); } finally { $("#v-go").disabled = false; }
    };

    async function siteStatus() {
      let sites;
      try { sites = await api("/api/sites"); } catch (e) { return; }
      const names = Object.keys(sites);
      const box = $("#v-site-status");
      if (!names.length) { box.hidden = true; return; }
      box.hidden = false;
      box.innerHTML = names.map((n) => {
        const j = sites[n];
        const pct = Math.round(100 * (j.done || []).length / Math.max(j.total || 1, 1));
        return `<div><div class="row"><b>${esc(n)}</b>
          <span class="muted small">${esc(j.message || "")}</span><span class="spacer"></span>
          <span class="small muted">${(j.done || []).length}/${j.total} camera(s)</span></div>
          <div class="bar"><div style="width:${pct}%"></div></div></div>`;
      }).join("");
      if (names.some((n) => !["done", "error"].includes(sites[n].state))) setTimeout(siteStatus, 2000);
      else { refreshStatus(); load(); }
    }

    $("#v-link").onclick = async () => {
      try { await api("/api/link", { method: "POST", body: {} }); refreshStatus();
            setTimeout(load, 2500); } catch (e) { fail(e); }
    };
    listeners.add((msg) => {
      if (msg.type === "link") { refreshStatus(); load(); }
      if (msg.type === "site") siteStatus();
      if (msg.type === "vehicle_linked") load();
    });
    await refreshStatus();
    await siteStatus();
    await load();
  }

  // ---------------------------------------------------------------- accounts, registry, audit (admin)
  async function pageAdmin(root) {
    if (!isAdmin()) { root.innerHTML = `<div class="card empty">Administrators only.</div>`; return; }
    const fmt = (t) => t ? new Date(t).toLocaleString() : "-";
    root.innerHTML = `<div class="row page-head"><h1>Accounts</h1><span class="spacer"></span>
        <span class="seg" id="a-tabs">${[["people", "People"], ["vehicles", "Vehicles"], ["impact", "Impact"], ["reasoning", "AI check"], ["activity", "Activity"]].map(([k, l], i) =>
          `<button data-v="${k}"${i ? "" : ' class="on"'}>${l}</button>`).join("")}</span></div>
      <div id="a-body"></div>`;
    let tab = "people";
    $$("#a-tabs button").forEach((b) => b.onclick = () => {
      tab = b.dataset.v;
      $$("#a-tabs button").forEach((x) => x.classList.toggle("on", x === b));
      render();
    });

    async function render() {
      const body = $("#a-body");
      if (tab === "people") {
        const [r, inv] = await Promise.all([api("/api/users"), api("/api/invites")]);
        const ROLE_NAME = { admin: "Administrator", controller: "Traffic police", driver: "Driver" };
        const pwd = inv.methods.includes("password"), otp = inv.methods.includes("otp");
        const listed = new Set(inv.items.map((i) => i.email));
        const acctState = (a) => !a ? '<span class="muted">no account</span>'
          : !a.active ? '<span class="chip">Disabled</span>'
          : a.google_linked ? `Signed in${a.last_login ? ` <span class="muted">· last ${esc(fmt(a.last_login))}</span>` : ""}` : '<span class="muted">Not signed in yet</span>';
        const lockIc = '<svg aria-hidden="true" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 018 0v3"/></svg>';
        const invRows = inv.items.map((i) => `<tr><td><b>${esc(i.email)}</b>${i.name ? `<div class="small muted">${esc(i.name)}</div>` : ""}</td>
            <td><span class="role-chip ${esc(i.role)}">${esc(ROLE_NAME[i.role] || i.role)}</span></td>
            <td class="small">${i.source === "server" ? `<span class="muted" title="SITE_ADMIN_EMAILS / SITE_POLICE_EMAILS / SITE_DRIVER_EMAILS in the server's settings file">${lockIc} Server settings</span>`
              : `${esc(i.added_by_name || "")}<div class="muted">${esc(fmt(i.added_at))}</div>`}</td>
            <td class="small">${acctState(i.account)}</td>
            <td>${i.source === "site" ? `<button class="btn small danger" type="button" data-uninvite="${esc(i.email)}">Remove</button>`
              : '<span class="small muted">Change it on the server</span>'}</td></tr>`).join("")
          || '<tr><td colspan="5" class="muted small">Nobody yet.</td></tr>';
        body.innerHTML = `<div class="card invites">
          <div class="card-head"><h2>Who can sign in with Google</h2><span class="spacer"></span>
            <span class="small muted">${inv.invite_only ? (inv.drivers_open ? "Staff by invitation; any Google account may sign in as a driver" : "Invitation only") : "Open: any Google account signs in as a driver"}</span></div>
          <p class="small secondary">Add a person's Google address and choose their role. They sign in with <b>Sign in with Google</b> on any page:
            no username, no password. Removing someone signs them out at once. Addresses set in the server's settings file show a lock and are changed there.</p>
          ${inv.google ? "" : '<p class="small warn-text">Google sign-in is not set up on this server (GOOGLE_CLIENT_ID), so an invitation cannot be used yet.</p>'}
          <form class="invite-form" id="inv-form" novalidate>
            <label class="field">Google address<input id="inv-email" type="email" required placeholder="name@gmail.com…" autocomplete="off" spellcheck="false" autocapitalize="none"></label>
            <label class="field">Role<select id="inv-role"><option value="controller">Traffic police</option><option value="driver">Driver</option></select></label>
            <label class="field">Name<input id="inv-name" placeholder="optional" autocomplete="off"></label>
            <button class="btn primary" type="submit" id="inv-add">Add</button>
          </form>
          <div class="table-scroll"><table class="kv wide invite-table"><tr><th>Google address</th><th>Role</th><th>Added by</th><th>Account</th><th></th></tr>${invRows}</table></div></div>
          <div class="card">
          <div class="card-head"><h2>People</h2><span class="spacer"></span><span class="small muted">${r.items.length} account${r.items.length === 1 ? "" : "s"}</span></div>
          <div class="table-scroll"><table class="kv wide people-table"><tr><th>Name</th><th>Role</th><th>Signs in with</th><th>Last seen</th><th></th></tr>
          ${r.items.map((u) => {
            const ways = [u.username, u.licence_no, u.phone].filter(Boolean).map(esc);
            if (u.email) ways.push(`Google ${esc(u.email)}${u.google_linked ? "" : " <span class=\"muted\">(not used yet)</span>"}`);
            const fixed = u.email && listed.has(u.email);
            return `<tr><td>${esc(u.name || "-")}</td><td>${esc(ROLE_NAME[u.role] || u.role)}</td>
            <td class="small">${ways.join(" · ") || "-"}</td>
            <td class="small muted">${esc(fmt(u.last_login))}</td>
            <td class="row" style="gap:6px;flex-wrap:nowrap">${fixed ? "" : `<button class="btn small" data-email="${u.id}">Google email</button>`}
              <button class="btn small${u.active ? " danger" : ""}" data-toggle="${u.id}" data-active="${u.active}">${
              u.active ? "Disable" : "Enable"}</button></td></tr>`; }).join("")}</table></div></div>
          ${otp || pwd ? `<details class="card other-signin"><summary><b>Other ways to sign in</b> <span class="small muted">(${[otp && "licence + SMS code for drivers", pwd && "username + password for staff"].filter(Boolean).join(", ")} - on in this server's LOGIN_METHODS)</span></summary>
          <div class="grid2">
            ${otp ? `<div><h3>Add a driver with a licence</h3>
              <label class="field">Name<input id="d-name" autocomplete="off"></label>
              <label class="field">Driving licence number<input id="d-lic" placeholder="DK-1234567…" autocomplete="off" spellcheck="false" autocapitalize="characters"></label>
              <label class="field">Mobile (receives the sign-in code)<input id="d-phone" type="tel" inputmode="tel" placeholder="+8801…" autocomplete="off"></label>
              <button class="btn primary" id="d-add">Add driver</button></div>` : ""}
            ${pwd ? `<div><h3>Add staff with a password</h3>
              <label class="field">Name<input id="s-name" autocomplete="off"></label>
              <label class="field">Username<input id="s-user" autocomplete="off" spellcheck="false" autocapitalize="none"></label>
              <label class="field">Password<input id="s-pass" type="password" autocomplete="new-password"></label>
              <label class="field">Role<select id="s-role"><option value="controller">Traffic police (controller)</option>
                <option value="admin">Administrator</option></select></label>
              <button class="btn primary" id="s-add">Add staff</button></div>` : ""}
          </div></details>` : ""}`;
        $("#inv-form").onsubmit = async (e) => {
          e.preventDefault();
          const email = $("#inv-email").value.trim();
          if (!email) { $("#inv-email").focus(); return; }
          $("#inv-add").disabled = true;
          try {
            const out = await api("/api/invites", { method: "POST", body: { email, role: $("#inv-role").value, name: $("#inv-name").value } });
            toast(`${esc(out.email)} can now sign in with Google as ${esc(ROLE_NAME[out.role] || out.role)}`, "ok", null, 4000);
            render();
          } catch (err) { fail(err); $("#inv-add").disabled = false; }
        };
        $$("[data-uninvite]").forEach((b) => b.onclick = async () => {
          const email = b.dataset.uninvite;
          if (!(await confirmBox(`Remove <b>${esc(email)}</b>? Their account is disabled and they are signed out at once.`, "Remove"))) return;
          try { await api(`/api/invites/${encodeURIComponent(email)}`, { method: "DELETE" }); toast("Removed", "ok", null, 2500); render(); } catch (err) { fail(err); }
        });
        $$("[data-toggle]").forEach((b) => b.onclick = async () => {
          const on = b.dataset.active !== "1", u = r.items.find((x) => String(x.id) === b.dataset.toggle) || {};
          if (!on && !(await confirmBox(`Disable <b>${esc(u.name || u.username || "this account")}</b>? They are signed out and cannot sign in until you enable the account again.`, "Disable"))) return;
          try { await api(`/api/users/${b.dataset.toggle}`, { method: "PATCH",
                  body: { active: on } }); render(); } catch (e) { fail(e); }
        });
        $$("[data-email]").forEach((b) => b.onclick = () => {
          const u = r.items.find((x) => String(x.id) === b.dataset.email);
          const m = modal(`<div class="modal-head"><h2>Google sign-in for ${esc(u.name || u.username || "this account")}</h2></div>
            <p class="secondary small">Whoever signs in with Google using this address becomes this ${esc(u.role)}.
              Changing or clearing it signs them out and unlinks the Google account that used the old address.</p>
            <label class="field">Google email<input id="m-email" type="email" value="${esc(u.email || "")}" placeholder="name@gmail.com"></label>
            <div class="row" style="justify-content:flex-end"><button class="btn" data-close>Cancel</button>
              <button class="btn primary" id="m-save">Save</button></div>`);
          $("#m-save", m.el).onclick = async () => {
            try { await api(`/api/users/${u.id}`, { method: "PATCH", body: { email: $("#m-email", m.el).value } });
                  m.close(); render(); } catch (e) { fail(e); }
          };
        });
        if ($("#d-add")) $("#d-add").onclick = async () => {
          $("#d-add").disabled = true;
          try { await api("/api/users", { method: "POST", body: { role: "driver", name: $("#d-name").value,
                  licence_no: $("#d-lic").value, phone: $("#d-phone").value } });
                toast("Driver added", "ok", null, 2500); render(); } catch (e) { fail(e); $("#d-add").disabled = false; }
        };
        if ($("#s-add")) $("#s-add").onclick = async () => {
          $("#s-add").disabled = true;
          try { await api("/api/users", { method: "POST", body: { role: $("#s-role").value,
                  name: $("#s-name").value, username: $("#s-user").value, password: $("#s-pass").value } });
                toast("Staff account added", "ok", null, 2500); render(); } catch (e) { fail(e); $("#s-add").disabled = false; }
        };
      } else if (tab === "vehicles") {
        const r = await api("/api/registry");
        const pending = r.items.filter((v) => !v.verified).length;
        body.innerHTML = `<div class="card">
          <div class="card-head"><h2>Registered vehicles</h2><span class="spacer"></span>
            <span class="small muted">${pending} awaiting verification</span></div>
          <div class="small secondary">A driver only sees violations for a plate once it is verified here.
            Verifying a plate someone claimed wrongly hands them another person's record, so check it
            against the registration document.</div>
          <table class="kv wide"><tr><th>Plate</th><th>Keeper</th><th>Added</th><th>Status</th><th></th></tr>
          ${r.items.map((v) => `<tr><td><b>${esc(v.plate_en || v.plate_key)}</b></td>
            <td>${esc(v.owner_name || "-")}<span class="small muted"> ${esc(v.owner_licence || "")}</span></td>
            <td class="small muted">${esc(v.source)}</td>
            <td>${v.verified ? '<span class="small">verified</span>' : '<span class="small" style="color:var(--warning-ink)">claimed, unverified</span>'}</td>
            <td>${v.verified ? "" : `<button class="btn small good" data-ok="${v.id}">Verify</button>`}
              <button class="btn small danger" data-rm="${v.id}">Remove</button></td></tr>`).join("")
            || '<tr><td colspan="5" class="muted small">Nothing registered yet.</td></tr>'}</table></div>
          <div class="card"><div class="card-head"><h2>Link a plate to a licence</h2></div>
            <div class="row"><input id="r-plate" placeholder="DHAKA METRO-GA 12-3456…" aria-label="Number plate" autocomplete="off" spellcheck="false" style="flex:1">
              <input id="r-lic" placeholder="Licence number…" aria-label="Driving licence number" autocomplete="off" spellcheck="false" style="flex:1">
              <button class="btn primary" id="r-add">Link</button></div></div>`;
        $$("[data-ok]").forEach((b) => b.onclick = async () => {
          try { await api(`/api/registry/${b.dataset.ok}/verify`, { method: "POST" }); render(); } catch (e) { fail(e); }
        });
        $$("[data-rm]").forEach((b) => b.onclick = async () => {
          const v = r.items.find((x) => String(x.id) === b.dataset.rm) || {};
          if (!(await confirmBox(`Remove <b>${esc(v.plate_en || v.plate_key || "this plate")}</b> from ${esc(v.owner_name || "this driver")}'s account? They stop seeing its violations.`, "Remove"))) return;
          try { await api(`/api/registry/${b.dataset.rm}`, { method: "DELETE" }); render(); } catch (e) { fail(e); }
        });
        $("#r-add").onclick = async () => {
          try { await api("/api/registry", { method: "POST", body: { plate: $("#r-plate").value,
                  licence_no: $("#r-lic").value } }); render(); } catch (e) { fail(e); }
        };
      } else if (tab === "reasoning") {
        const r = await api("/api/vlm/settings");
        const S = r.settings, O = r.options, c = r.cascade;
        const sel = (k) => `<select data-k="${k}">${O[k].map((o) => `<option${S[k] === o ? " selected" : ""}>${esc(o)}</option>`).join("")}</select>`;
        const txt = (k) => `<input data-k="${k}" value="${esc(String(S[k]))}">`;
        const num = (k, step) => `<input data-k="${k}" type="number" step="${step}" min="${O[k].min}" max="${O[k].max}" value="${esc(String(S[k]))}">`;
        const srv = c.reason.server || {};
        body.innerHTML = `<div class="card"><div class="card-head"><h2>AI check: models on this server</h2></div>
          <div class="small secondary">Every case is first looked at by a small screening model (always on). Only the cases it
            escalates are given to the large reasoning model, which is started when needed and stopped after it has been idle.</div>
          <table class="kv">
            <tr><th>Screening model</th><td>${esc(c.screen.model)} · ${c.screen.up ? "running" : c.screen.installed ? "installed, not running" : "not installed"}</td></tr>
            <tr><th>Reasoning model</th><td>${esc(c.reason.model)} · ${c.reason.installed ? "installed" : "not installed"} · ${esc(srv.state || "off")}${srv.idle_stop_in !== null && srv.idle_stop_in !== undefined ? ` · stops in ${Math.round(srv.idle_stop_in)} s` : ""}
              <div class="small muted">needs about ${esc(String(c.reason.need_gb))} GB of free memory; ${esc(String(c.reason.free_gb))} GB free now${srv.error ? " · last problem: " + esc(srv.error) : ""}</div></td></tr>
            <tr><th>In use</th><td>${c.active ? "two-tier cascade" : "single model (the reasoning model is not available)"}</td></tr></table>
          <div class="grid2">
            <div><label class="field">Mode ${sel("vlm_mode")}</label>
              <label class="field">Escalation policy ${sel("vlm_escalation")}</label>
              <label class="field">Pre-screen score below which a confident “no” may stop a case ${num("vlm_stop_score", 0.05)}</label>
              <label class="field">A “no” counts as confident from ${num("vlm_no_confidence", 0.05)}</label>
              <label class="field">Reasoner source ${sel("vlm_reason_backend")}</label></div>
            <div><label class="field">Screening model name ${txt("vlm_screen_model")}</label>
              <label class="field">Screening server ${txt("vlm_screen_url")}</label>
              <label class="field">Reasoning model name ${txt("vlm_reason_model")}</label>
              <label class="field">Reasoning server ${txt("vlm_reason_url")}</label>
              <label class="field">Stop the reasoning model after idle seconds ${num("vlm_reason_idle_sec", 30)}</label></div></div>
          <div class="small muted">Asymmetric: a confident “no” stops only a case whose motion evidence is weak; anything the screen is unsure about,
            or any rule-decided case, goes to the reasoner. Balanced: any confident “no” stops. Always: the screen only annotates.</div>
          <div class="row"><button class="btn primary" id="vlm-save">Save</button><span id="vlm-msg" class="small muted"></span></div></div>`;
        $("#vlm-save").onclick = async () => {
          const out = {};
          $$("[data-k]").forEach((el) => { out[el.dataset.k] = el.type === "number" ? Number(el.value) : el.value; });
          try { await api("/api/vlm/settings", { method: "PUT", body: { settings: out } }); $("#vlm-msg").textContent = "Saved. Used from the next AI check."; }
          catch (e) { fail(e); }
        };
      } else if (tab === "impact") {
        const v = await api("/api/impact/validation");
        const rho = (x) => (x && x.rho !== null && x.rho !== undefined ? `${x.rho.toFixed(2)}${x.ci95 ? ` (95% ${x.ci95[0].toFixed(2)} to ${x.ci95[1].toFixed(2)})` : ""}` : "not defined yet");
        const wview = (w) => `<b>${esc(w.label)}</b>${w.calibrated ? [["default", w.default], ...Object.entries(w.by_code)].map(([k, ws]) =>
          `<div class="small">${esc(k === "default" ? "all other types" : k)}: ${esc(ws.source)}, ${ws.n_events} events — ${Object.entries(ws.values).map(([q, x]) => `${QNAMES[q]} ${x.toFixed(2)}`).join(", ")}</div>`).join("") : ""}`;
        body.innerHTML = `<div class="card"><div class="card-head"><h2>Impact calibration</h2></div>
          <div class="small secondary">Each case's impact is five departures from normal traffic, combined with weights. Until enough events exist the weights are equal and the score is only
            good for ranking. Calibration fits the weights to the vehicle-seconds of delay the events caused, and uses them only if they agree with your controllers' severity ratings better than equal weights do
            (at least ${v.min_graded} rated cases). New weights apply to cases scored from the next camera start.</div>
          <table class="kv"><tr><th>Cases scored</th><td>${v.n_scored} of ${v.n_impacts}</td></tr><tr><th>Rated by a controller</th><td>${v.n_graded}</td></tr>
            <tr><th>Agreement with ratings (Spearman ρ), equal weights</th><td>${rho(v.equal)}</td></tr>
            <tr><th>…with the weights in use</th><td>${rho(v.in_use)}</td></tr>
            <tr><th>Weights in use</th><td>${wview(v.weights_in_use)}</td></tr></table>
          <div class="row"><button class="btn primary" id="cal-run">Run calibration</button></div><div id="cal-out"></div>
          <div class="small muted">Nothing here has been validated on real traffic yet: the machinery is tested on simulated roads only.</div></div>`;
        $("#cal-run").onclick = async () => {
          $("#cal-run").disabled = true;
          try {
            const r = await api("/api/impact/calibrate", { method: "POST" });
            const c = r.comparison;
            $("#cal-out").innerHTML = `<div class="vlm-box ${r.adopted ? "ok" : "warn"}"><div class="vlm-head"><b>${r.adopted ? "Calibrated weights adopted" : "Equal weights kept"}</b></div>
              <div class="small">${esc(r.reason)}.</div>
              <div class="small muted">${r.n_events} events fitted${r.n_skipped ? ` (${r.n_skipped} unusable)` : ""} · ${c.n_graded} rated cases compared · ρ fitted ${rho(c.candidate)} vs equal ${rho(c.equal)}</div>
              <div class="small">In use now: ${wview(r.weights_in_use)}</div></div>`;
          } catch (e) { fail(e); }
          $("#cal-run").disabled = false;
        };
      } else {
        const r = await api("/api/audit?limit=300");
        body.innerHTML = `<div class="card"><div class="card-head"><h2>Activity</h2></div>
          <div class="small secondary">Every decision recorded against the person who made it. A case with
            nobody's name on it is not evidence of anything, so this is written on each confirm, reject,
            registration and sign-in.</div>
          <table class="kv wide"><tr><th>When</th><th>Who</th><th>Did what</th><th>To</th><th>Detail</th></tr>
          ${r.items.map((a) => `<tr><td class="small muted">${esc(fmt(a.at))}</td>
            <td>${esc(a.who)}<span class="small muted"> ${esc(a.role)}</span></td>
            <td><code class="small">${esc(a.action)}</code></td>
            <td class="small">${esc(a.object_type)}${a.object_id ? " " + esc(a.object_id) : ""}</td>
            <td class="small muted">${esc(a.detail || "")}</td></tr>`).join("")}</table></div>`;
      }
    }
    await render();
  }

  async function pageStats(main) {
    const cams = await api("/api/cameras");
    const f = { camera_id: "", days: 30, include_rejected: false };
    main.innerHTML = `
      <div class="page-head"><div><h1>Statistics</h1><p>Where, when and which vehicles break the rules, by the time they happened. Rejected cases are excluded unless you include them.</p></div></div>
      <div class="row" style="margin-bottom:14px">
        <span class="seg" id="days">${[[1, "Today"], [7, "7 days"], [30, "30 days"], [365, "1 year"]].map(([d, l]) => `<button data-v="${d}" class="${d === 30 ? "on" : ""}">${l}</button>`).join("")}</span>
        <select id="s-cam" aria-label="Camera"><option value="">All cameras</option>${cams.map((c) => `<option value="${c.id}">${esc(c.name)}</option>`).join("")}</select>
        <label class="row small"><input type="checkbox" id="rej"> Include rejected</label>
      </div>
      <div class="tiles" id="tiles"></div>
      <div class="charts" id="charts"></div>`;
    const chartCard = (id, title, sub) => `<div class="chart-card"><div class="card-head"><div><h3>${esc(title)}</h3><div class="small muted">${esc(sub)}</div></div>
      <button class="btn small ghost" data-table="${id}">Table</button></div><div class="chart" id="${id}"></div></div>`;
    $("#charts").innerHTML = chartCard("c-type", "By violation type", "cases") + chartCard("c-hour", "By hour of day", "cases, real time when known") +
      chartCard("c-class", "By vehicle class", "cases") + chartCard("c-day", "Per day", "cases") + chartCard("c-cam", "By camera", "cases");
    const data = {};
    const draw = {
      "c-type": (el) => Charts.bars(el, data.type, { labelWidth: 230 }),
      "c-hour": (el) => Charts.columns(el, data.hour, { labelEvery: 3 }),
      "c-class": (el) => Charts.bars(el, data.cls, { labelWidth: 110 }),
      "c-day": (el) => Charts.columns(el, data.day),
      "c-cam": (el) => Charts.bars(el, data.cam, { labelWidth: 170 }),
    };
    const tables = new Set();
    async function load() {
      const p = new URLSearchParams({ days: f.days, include_rejected: f.include_rejected });
      if (f.camera_id) p.set("camera_id", f.camera_id);
      $("#charts").style.opacity = 0.6;
      const s = await api("/api/stats?" + p);
      $("#charts").style.opacity = 1;
      data.type = s.by_code.map((r) => ({ label: `${r.code} ${r.title}`, value: r.n }));
      const hours = Object.fromEntries(s.by_hour.map((r) => [r.hour, r.n]));
      data.hour = Array.from({ length: 24 }, (_, h) => ({ label: String(h).padStart(2, "0"), value: hours[h] || 0, tip: `${String(h).padStart(2, "0")}:00–${String(h + 1).padStart(2, "0")}:00` }));
      data.cls = s.by_class.map((r) => ({ label: r.cls, value: r.n }));
      const days = {};
      s.by_day.forEach((r) => { days[r.day] = (days[r.day] || 0) + r.n; });
      data.day = Object.keys(days).sort().map((d) => ({ label: d.slice(5), value: days[d], tip: d }));
      data.cam = s.by_camera.map((r) => ({ label: r.camera, value: r.n }));
      const st = Object.fromEntries(s.by_status.map((r) => [r.status, r.n]));
      const total = data.type.reduce((a, d) => a + d.value, 0);
      const reviewed = (st.confirmed || 0) + (st.rejected || 0);
      $("#tiles").innerHTML = `
        <div class="tile"><div class="label">Cases in period</div><div class="value">${total}</div></div>
        <div class="tile"><div class="label">Confirmed</div><div class="value">${st.confirmed || 0}</div><div class="sub">${statusBadge("confirmed")}</div></div>
        <div class="tile"><div class="label">Waiting for review</div><div class="value">${st.pending || 0}</div><div class="sub">${statusBadge("pending")}</div></div>
        <div class="tile"><div class="label">Detection precision</div><div class="value">${reviewed ? Math.round(100 * (st.confirmed || 0) / reviewed) + "%" : "–"}</div>
          <div class="sub">confirmed ÷ reviewed (${reviewed})</div></div>`;
      for (const id in draw) {
        const el = $("#" + id);
        if (tables.has(id)) Charts.table(el, { "c-type": data.type, "c-hour": data.hour, "c-class": data.cls, "c-day": data.day, "c-cam": data.cam }[id], ["Category", "Cases"]);
        else draw[id](el);
      }
    }
    let rt = null;
    const onResize = () => { clearTimeout(rt); rt = setTimeout(() => { for (const id in draw) if (!tables.has(id) && data.type && $("#" + id)) draw[id]($("#" + id)); }, 150); };
    window.addEventListener("resize", onResize);
    onLeave(() => { window.removeEventListener("resize", onResize); clearTimeout(rt); });   // no redraw after leaving the page
    $$("#days button").forEach((b) => b.onclick = () => { f.days = +b.dataset.v; $$("#days button").forEach((x) => x.classList.toggle("on", x === b)); load(); });
    $("#s-cam").onchange = () => { f.camera_id = $("#s-cam").value; load(); };
    $("#rej").onchange = () => { f.include_rejected = $("#rej").checked; load(); };
    $("#charts").addEventListener("click", (e) => {
      const b = e.target.closest("[data-table]");
      if (!b) return;
      const id = b.dataset.table;
      if (tables.has(id)) { tables.delete(id); b.textContent = "Table"; } else { tables.add(id); b.textContent = "Chart"; }
      load();
    });
    await load();
  }

  // ------------------------------------------------------------------ boot
  const App = { api, esc, toast, fail, modal, confirmBox, go, route, signedIn, onLeave, setLeaveGuard, pollStatus, ICON, state, media, editCameraModal, autoReport, postForm };
  window.App = App;

  $("#theme-btn").onclick = () => {
    const cur = document.documentElement.dataset.theme || "light";
    const next = cur === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) { /* storage blocked */ }
    const f = $("#main iframe.embed-frame");              // the page open inside the control room follows
    try { if (f && f.contentDocument) f.contentDocument.documentElement.dataset.theme = next; } catch (e) { /* not loaded */ }
  };
  try { const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) { /* storage blocked */ }

  // Control-room clock in Bangladesh time, whatever the Mac's time zone.
  const clockFmt = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Dhaka", weekday: "short", day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  const tickClock = () => { const el = $("#clock"); if (el) el.textContent = clockFmt.format(new Date()) + " BST"; };
  tickClock();
  setInterval(tickClock, 1000);
  const tickOnline = async () => {
    if (!state.me) return;                        // not known yet
    if (!signedIn()) { $("#online").innerHTML = '<span class="dot"></span>Visitor view: sign in to see the cameras'; return; }
    try {
      if (gpuMode()) {
        const r = await api("/api/gpu/jobs?limit=50");
        const n = (r.items || []).filter((j) => ["queued", "running", "importing", "reviewing"].includes(j.status)).length;
        $("#online").innerHTML = `<span class="dot${n ? " on" : ""}"></span>${n ? `${n} GPU job${n === 1 ? "" : "s"} in progress` : "GPU idle"}`;
        return;
      }
      const st = await api("/api/status");
      const n = Object.values(st).filter((x) => ["running", "starting", "reconnecting"].includes(x.state)).length;
      $("#online").innerHTML = `<span class="dot${n ? " on" : ""}"></span>${n} of ${Object.keys(st).length} camera${Object.keys(st).length === 1 ? "" : "s"} running`;
    } catch (e) { /* server restarting */ }
  };
  tickOnline();
  setInterval(tickOnline, 3000);
  $("#plate-search").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.target.value.trim()) { go("#/review?plate=" + encodeURIComponent(e.target.value.trim())); e.target.value = ""; }
  });

  // ---- the phone menu (<= 760 px): a drawer with the whole sidebar. Opens from the Menu button; closes on Escape,
  // on a tap outside it, on choosing a page, and whenever the page changes. Focus goes into it and back to the button.
  const phoneMQ = matchMedia("(max-width: 760px)");
  const sidebar = $(".sidebar"), drawer = $("#side-drawer"), menuBtn = $("#menu-btn"), drawerBack = $("#drawer-back");
  const menuOpen = () => sidebar.classList.contains("menu-open");
  const focusables = () => $$("a[href], button:not([disabled]), input, select", drawer).filter((el) => el.offsetParent !== null);
  function menuKey(e) {
    if (e.key === "Escape") { e.preventDefault(); closeMenu(true); return; }
    if (e.key !== "Tab") return;
    const f = focusables();                       // keep Tab inside the open drawer
    if (!f.length) return;
    if (e.shiftKey && document.activeElement === f[0]) { e.preventDefault(); f[f.length - 1].focus(); }
    else if (!e.shiftKey && document.activeElement === f[f.length - 1]) { e.preventDefault(); f[0].focus(); }
  }
  function openMenu() {
    sidebar.classList.add("menu-open");
    drawerBack.hidden = false;
    menuBtn.setAttribute("aria-expanded", "true");
    drawer.setAttribute("role", "dialog"); drawer.setAttribute("aria-modal", "true"); drawer.setAttribute("aria-label", "Menu");
    document.addEventListener("keydown", menuKey);
    setTimeout(() => { const a = $("#nav a.active", drawer) || focusables()[0]; if (a) a.focus(); }, 30);
  }
  function closeMenu(returnFocus) {
    if (!menuOpen()) return;
    sidebar.classList.remove("menu-open");
    drawerBack.hidden = true;
    menuBtn.setAttribute("aria-expanded", "false");
    ["role", "aria-modal", "aria-label"].forEach((a) => drawer.removeAttribute(a));
    document.removeEventListener("keydown", menuKey);
    if (returnFocus) menuBtn.focus();
  }
  menuBtn.addEventListener("click", () => (menuOpen() ? closeMenu(true) : openMenu()));
  drawerBack.addEventListener("click", () => closeMenu(true));
  drawer.addEventListener("click", (e) => { if (e.target.closest("a[href]")) closeMenu(false); });
  // Who is signed in sits in the phone's top bar, and back in the dashboard's top bar on a wider screen.
  const placeWho = () => {
    (phoneMQ.matches ? $("#phone-session") : $(".topbar")).appendChild($("#who-box"));
    if (!phoneMQ.matches) closeMenu(false);
  };
  phoneMQ.addEventListener("change", placeWho);
  placeWho();
  window.addEventListener("hashchange", () => closeMenu(false));

  window.addEventListener("hashchange", route);
  // Signed out: the visitor's switch (control room / driver portal) and a Sign in button where the name would be.
  // Nothing is fetched: no live stream, no counts, no settings.
  const whoHTML = $("#who-box").innerHTML;
  function bootVisitor() {
    $("#who-box").hidden = false;
    $("#bell").hidden = true;
    AuthGate.visitorBox($("#who-box"), "dashboard");
    $("#sse-text").textContent = "Sign in for live updates";
    tickOnline();
  }
  // Signed in (on arrival, or through the popup): who it is, the settings, the live stream and the counts.
  async function bootSignedIn() {
    $("#who-box").innerHTML = whoHTML;
    $("#who-box").hidden = false;
    $("#who-name").textContent = state.me.name || state.me.username || "";
    $("#who-role").textContent = state.me.role === "admin" ? "Administrator" : "Traffic police";
    const nm = (state.me.name || state.me.username || "?").trim();
    $("#who-avatar").textContent = nm.split(/\s+/).slice(0, 2).map((w) => w[0]).join("").toUpperCase();
    $("#bell").hidden = false;
    $("#nav-admin").hidden = !isAdmin();
    $("#nav-payments").hidden = !isAdmin();
    $("#signout").onclick = async () => {
      const b = $("#signout");
      b.disabled = true; b.textContent = "Signing out…"; $("#signout-err").textContent = "";
      try { await AuthGate.signOut(); }
      catch (e) { b.disabled = false; b.textContent = "Sign out"; $("#signout-err").textContent = e.message; }
    };
    try { state.meta = await api("/api/meta"); } catch (e) { $("#main").innerHTML = `<div class="card errors">The server is not answering: ${esc(e.message)}<br>Reload the page in a minute.</div>`; return false; }
    if (state.meta.lan_url) $("#lan-url").innerHTML = `Phone / LAN: <a href="${esc(state.meta.lan_url)}">${esc(state.meta.lan_url.replace("http://", ""))}</a>`;
    connectEvents();
    refreshPending();
    refreshDisputes();
    tickOnline();
    return true;
  }

  window.addEventListener("DOMContentLoaded", async () => {
    state.me = await AuthGate.ready;
    if (state.me.signed_in && state.me.role === "driver") { location.href = "/portal"; return; }
    // After signing in through the popup. When an action is waiting to be sent (resuming), the page is left as it
    // is, so the form the person filled in is still there to show the result; otherwise it is drawn with the data.
    AuthGate.onSignIn(async (me, ctx) => {
      state.me = me;
      const ok = await bootSignedIn();
      if (ok && !ctx.resuming) route();
    });
    if (!signedIn()) { bootVisitor(); route(); return; }
    if (await bootSignedIn()) route();
  });
})();
