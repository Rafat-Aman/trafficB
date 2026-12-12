/* Passed vehicles: every vehicle the processed videos saw, not only the ones that broke a rule. A row is one vehicle
   at one place: its photo, its number plate as the OCR read it there (with the reading's confidence), when (Dhaka
   time), where, its class and colour. Rows come from this site's own cameras (surveillance/passed.py) and from
   results processed elsewhere and imported (surveillance/passed_import.py): the three-camera corridor and the field
   tests. Search, filter and sort sightings across the full list, one page of 50 at a time.
   Staff only; the server refuses drivers. All server text goes in through esc(). */
(() => {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const PAGE = 50;
  const S = { q: "", place: "", cls: "", day: "", run: "", status: "", colour: "", confidence: "", sort: "first_newest",
              offset: 0, total: 0, items: [], sel: null, facets: null, me: null };
  let loadVersion = 0;
  const SWATCH = { white: "#f4f4f4", silver: "#c4c7cc", grey: "#8a8d93", black: "#1a1a1a", red: "#d33", orange: "#ee8a1c",
                   yellow: "#f0d020", green: "#2f9e44", blue: "#2f6fdb", purple: "#8450c8", brown: "#7a4a24", mixed: "linear-gradient(90deg,#d33,#2f9e44,#2f6fdb)" };
  // How each plate result reads on the page, and what it means.
  const STATUS = {
    read: ["Plate read", "every part of the plate was read"], partial: ["Number only", "the six digits were read; the city or series letter was not"],
    conflict: ["Readings disagree", "the plate's pictures gave different numbers; the likelier one is shown"],
    unreadable: ["Not readable", "a plate was seen but could not be read"], "no plate seen": ["No plate seen", "no plate was close enough to try"],
    pending: ["Being read", "waiting for the plate reader"], "skipped: busy": ["Skipped (busy)", "the plate reader was busy"],
    "skipped: small": ["Too small", "the vehicle was too far away for its plate"], "skipped: pedal": ["No plate", "pedal vehicles carry no plate"],
    "not read": ["Not read", "plate reading is off for this camera"],
  };
  const SOURCE = { corridor: "Corridor, 11 Dec 2026", fieldtest: "Field tests", camera: "This site's cameras" };
  const dhaka = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Dhaka", day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  const dhakaDay = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Dhaka", weekday: "short", day: "numeric", month: "short", year: "numeric" });
  const num = (n) => Number(n || 0).toLocaleString("en-GB");

  async function api(path, init) {
    const res = await AuthGate.fetch(path, init);   // signed out: a read is refused here, no request is made
    if (!res.ok) {
      let msg = res.statusText;
      try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (e) { /* not json */ }
      const err = new Error(msg || `error ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return res.json();
  }
  function toast(msg) {
    const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
    clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.add("hidden"), 4500);
  }
  const qs = (o) => Object.entries(o).filter(([, v]) => v !== "" && v != null).map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");
  const tagClass = (s) => (s || "").startsWith("skipped") ? "skipped" : (s || "").replace(/\W+/g, "-");
  const statusLabel = (s) => (STATUS[s] || [s || "–"])[0];
  const colour = (c) => c ? `<span class="sw" style="background:${SWATCH[c] || "transparent"}"></span>${esc(c)}` : "";
  const percent = (n) => Math.floor((n + Number.EPSILON) * 100);
  const conf = (r) => r.plate_conf != null && r.plate_status !== "no plate seen" ? percent(r.plate_conf) : null;
  const when = (epoch, wall, video) => epoch != null ? esc(dhaka.format(new Date(epoch * 1000)))
    : wall ? esc(wall) : video != null ? `video ${Math.floor(video / 60)}:${String(Math.round(video % 60)).padStart(2, "0")}` : "–";
  // a corridor vehicle's number as the 3D page shows it (DV-001000); this site's own linker's ids stay G12
  const vehicleId = (r) => r.vehicle_ref ? "DV-" + String(r.vehicle_ref).padStart(6, "0") : r.global_id ? "G" + r.global_id : "";

  function plateBlock(r, withPicture) {
    const c = conf(r);
    return `${withPicture && r.plate_img_url ? `<img class="v-plate-img" loading="lazy" alt="Number plate as the camera saw it" src="${esc(r.plate_img_url)}">` : ""}
      ${r.plate ? `<div class="v-plate">${esc(r.plate)}</div>` : ""}
      <div class="v-conf">${c !== null ? `<span class="cbar" aria-hidden="true"><i style="width:${c}%"></i></span><span class="cval" title="OCR confidence">${c}%</span>` : ""}
        <span class="tag ${tagClass(r.plate_status)}" title="${esc((STATUS[r.plate_status] || [])[1] || "")}">${esc(statusLabel(r.plate_status))}</span></div>`;
  }
  function photo(r) {
    // a field-test row's only picture is its plate; the others show the vehicle
    const src = r.source === "fieldtest" ? r.plate_img_url : r.thumb_url;
    return src ? `<img class="th${r.source === "fieldtest" ? " plate" : ""}" loading="lazy" alt="" src="${esc(src)}">` : '<div class="th none" aria-hidden="true"></div>';
  }
  function placeCell(r) {
    const sub = r.camera_id != null ? (r.camera_location || "camera") : r.source === "corridor" ? "corridor camera" : "field test";
    return `<div class="v-place">${esc(r.camera_name || "–")}</div><div class="muted small">${esc(sub)}</div>`;
  }
  function sameCell(r) {
    const id = vehicleId(r);
    if (r.vehicle_ref) return `<a href="#" class="vref" data-open="${esc(r.id)}" title="Where else it was seen">${esc(id)}</a>
      <div class="muted small">${esc(r.n_sightings || 1)} camera${r.n_sightings === 1 ? "" : "s"}</div>`;
    if (r.global_id) return `<a class="gid" href="#" data-gid="${esc(r.global_id)}" title="Find this vehicle on every camera">${esc(id)}</a>`;
    return '<span class="muted">–</span>';
  }

  // ---------------------------------------------------------------- filters
  async function loadFacets() {
    const f = await api("/api/passed/facets");
    S.facets = f;
    const groups = {};
    const ROUTE = ["kuril", "shewra", "kurmitola"];            // the corridor's footbridges in the direction of travel
    const rank = (p) => { const i = ROUTE.findIndex((w) => p.name.toLowerCase().startsWith(w)); return i < 0 ? 99 : i; };
    f.places.slice().sort((a, b) => (a.source === "corridor" && b.source === "corridor" ? rank(a) - rank(b) : 0))
      .forEach((p) => { (groups[p.source] = groups[p.source] || []).push(p); });
    $("#place").innerHTML = '<option value="">All places</option>' + Object.entries(groups).map(([src, ps]) =>
      `<optgroup label="${esc(SOURCE[src] || src)}">${ps.map((p) => `<option value="${esc(p.key)}">${esc(p.name)} (${num(p.vehicles)})</option>`).join("")}</optgroup>`).join("");
    $("#cls").innerHTML = '<option value="">All vehicles</option>' + f.classes.map((c) => `<option value="${esc(c.cls)}">${esc(c.cls)} (${num(c.n)})</option>`).join("");
    $("#day").innerHTML = '<option value="">Any day</option>' + f.days.map((d) => `<option value="${esc(d.day)}">${esc(dhakaDay.format(new Date(d.day + "T12:00:00+06:00")))} (${num(d.n)})</option>`).join("");
    $("#colour").innerHTML = '<option value="">All colours</option>' +
      f.colours.map((c) => `<option value="${esc(c)}">${esc(c[0].toUpperCase() + c.slice(1))}</option>`).join("");
    $("#place").value = S.place; $("#cls").value = S.cls; $("#day").value = S.day;
    $("#colour").value = S.colour;
    const places = f.places.length;
    $("#summary").textContent = f.total ? `${num(f.total)} sightings at ${places} place${places === 1 ? "" : "s"} · ${num(f.plates_read)} plate readings` +
      (f.linked_vehicles ? ` · ${num(f.linked_vehicles)} vehicles followed from one footbridge to the next` : "") : "";
  }
  async function loadRuns() {
    const place = S.place, cam = place.startsWith("cam:") ? place.slice(4) : "";
    const select = $("#run");
    $("#run-wrap").classList.toggle("hidden", !cam);
    if (!cam) { S.run = ""; return; }
    select.innerHTML = '<option value="">Latest analysis</option>';
    select.disabled = true;
    const d = await api("/api/passed/runs?" + qs({ camera_id: cam }));
    if (S.place !== place) return;
    select.innerHTML = '<option value="">Latest analysis</option><option value="all">All analyses</option>' +
      d.items.map((r) => `<option value="${esc(r.run_id)}">Analysis ${esc(r.run_id)} · ${esc(r.vehicles)} vehicles${r.first_seen ? " · " + esc(r.first_seen) : ""}</option>`).join("");
    select.value = S.run;
    select.disabled = false;
  }
  const params = () => ({ q: S.q, place: S.place, cls: S.cls, day: S.day, run_id: S.run, status: S.status,
                           colour: S.colour, confidence: S.confidence });

  // ---------------------------------------------------------------- the list
  async function load() {
    const version = ++loadVersion, filters = params();
    $("#csv").href = "/api/passed/export.csv?" + qs(filters);
    $("#note").textContent = "Loading…";
    $("#prev").disabled = $("#next").disabled = true;
    try {
      const d = await api("/api/passed?" + qs({ ...filters, sort: S.sort, limit: PAGE, offset: S.offset }));
      if (version !== loadVersion) return;
      S.items = d.items; S.total = d.total;
      if (S.sel !== null && !S.items.some((r) => r.id === S.sel)) closeDetail();
      render(d);
    } catch (e) {
      if (version === loadVersion) $("#note").innerHTML = `<span class="err">Could not load the list: ${esc(e.message)}. Try again, or reload the page.</span>`;
    }
  }

  function render(d) {
    const filtered = Object.values(params()).some(Boolean);
    const seenKey = S.sort.startsWith("last_") ? "last" : "first";
    const seenLabel = seenKey === "last" ? "Last seen" : "First seen";
    $("#seen-heading").textContent = `${seenLabel} (Dhaka time)`;
    $("#rows").innerHTML = S.items.map((r) => `<tr data-id="${esc(r.id)}" class="${S.sel === r.id ? "sel" : ""}" tabindex="0" aria-label="${esc((r.plate || r.cls || "Vehicle") + ", " + (r.camera_name || ""))}">
      <td class="c-photo">${photo(r)}</td>
      <td class="c-plate" data-label="Plate">${plateBlock(r, r.source !== "fieldtest")}</td>
      <td data-label="Vehicle"><b>${esc(r.cls || "–")}</b><div class="small">${colour(r.colour)}${r.speed_kmh != null ? `${r.colour ? " · " : ""}${Math.round(r.speed_kmh)} km/h` : ""}</div>
        ${r.class_conf != null ? `<div class="muted small">${percent(r.class_conf)}% class confidence</div>` : ""}
        ${S.sort === "vehicle" ? `<div class="muted small">Track ${esc(r.track_id)}</div>` : ""}</td>
      <td class="num" data-label="${seenLabel}">${when(r[`${seenKey}_epoch`], r[`${seenKey}_wall`], r[`${seenKey}_video_t`])}</td>
      <td data-label="Place">${placeCell(r)}</td>
      <td data-label="Same vehicle">${sameCell(r)}</td></tr>`).join("") ||
      `<tr><td colspan="6" class="muted v-empty">${filtered
        ? "No vehicles match. Clear the filters, or search for fewer digits."
        : "No passing vehicles yet. They appear after a camera has been analysed with “Record every passing vehicle” on, or after an administrator imports processed results (Import results, top right)."}</td></tr>`;
    const a = S.total ? S.offset + 1 : 0, b = Math.min(S.total, S.offset + PAGE);
    $("#page-note").textContent = `${num(a)}–${num(b)} of ${num(S.total)}`;
    $("#prev").disabled = S.offset === 0;
    $("#next").disabled = b >= S.total;
    const counts = d.plate_status_counts || {};
    const order = Object.keys(STATUS);
    $("#status-chips").innerHTML = Object.entries(counts).sort((x, y) => order.indexOf(x[0]) - order.indexOf(y[0])).map(([k, n]) =>
      `<button type="button" data-status="${esc(k)}" class="${S.status === k ? "on" : ""}" aria-pressed="${S.status === k}" title="${esc((STATUS[k] || [])[1] || "")}">${esc(statusLabel(k))} ${num(n)}</button>`).join("");
    const keep = S.facets ? S.facets.retention_days : 30;
    $("#note").textContent = `${num(S.total)} sighting${S.total === 1 ? "" : "s"}${filtered ? " match" : ""}. Plates are personal data: staff only. ` +
      `This site's own camera records expire after ${keep} days; imported results stay until an administrator removes them.`;
  }

  // ---------------------------------------------------------------- one vehicle
  async function openDetail(id) {
    S.sel = id;
    document.querySelectorAll("#rows tr").forEach((tr) => tr.classList.toggle("sel", tr.dataset.id === String(id)));
    const box = $("#detail");
    box.classList.remove("hidden"); $(".v-cols").classList.add("open");
    box.innerHTML = '<p class="muted small">Loading…</p>';
    try {
      const r = await api(`/api/passed/${id}`);
      if (S.sel !== id) return;
      const c = conf(r);
      const pics = [r.source !== "fieldtest" && r.thumb_url ? `<img class="v-detail-img" alt="The vehicle" src="${esc(r.thumb_url)}">` : "",
                    r.plate_img_url ? `<img class="v-detail-plate" alt="Its number plate as the camera saw it" src="${esc(r.plate_img_url)}">` : ""].join("");
      const span = r.first_epoch != null && r.last_epoch != null ? Math.max(0, Math.round(r.last_epoch - r.first_epoch)) : null;
      box.innerHTML = `<div class="card-head"><h2>${esc(r.cls || "Vehicle")}${r.plate ? ` <span class="v-plate">${esc(r.plate)}</span>` : ""}</h2><span class="spacer"></span>
          <button class="btn small ghost" id="d-close" type="button">Close</button></div>
        ${pics ? `<div class="v-detail-pics">${pics}</div>` : ""}
        <table class="kv"><tbody>
          <tr><th>Plate (OCR)</th><td>${r.plate ? esc(r.plate) : "–"}<div class="small muted">${esc(statusLabel(r.plate_status))}: ${esc((STATUS[r.plate_status] || [])[1] || "")}</div></td></tr>
          ${c !== null ? `<tr><th>OCR confidence</th><td><span class="cbar" aria-hidden="true"><i style="width:${c}%"></i></span> ${c}%${r.plate_px ? `<span class="muted small"> · plate ${esc(r.plate_px)} px wide</span>` : ""}</td></tr>` : ""}
          <tr><th>Class / colour</th><td>${esc(r.cls || "–")}${r.colour ? " · " + colour(r.colour) : ""}${r.look_vlm ? ` · ${esc(r.look_vlm)}` : ""}</td></tr>
          <tr><th>Class confidence</th><td>${r.class_conf == null ? "Unknown" : `${percent(r.class_conf)}% of tracked frames agreed`}</td></tr>
          <tr><th>Seen</th><td>${when(r.first_epoch, r.first_wall, r.first_video_t)}${span !== null ? `<span class="muted small"> · in view ${span} s</span>` : ""}</td></tr>
          ${r.speed_kmh != null ? `<tr><th>Speed there</th><td>${Math.round(r.speed_kmh)} km/h</td></tr>` : ""}
          <tr><th>Place</th><td>${esc(r.camera_name || "–")}${r.camera_location ? " · " + esc(r.camera_location) : ""}</td></tr>
          <tr><th>Video</th><td>${esc(r.recording || (r.run_id != null ? "analysis " + r.run_id : "–"))}${r.track_id != null ? `<span class="muted small"> · track ${esc(r.track_id)}</span>` : ""}</td></tr>
          <tr><th>From</th><td>${esc(SOURCE[r.source] || r.source || "")}</td></tr>
        </tbody></table>
        ${journeyBlock(r)}
        ${r.tracklet_id ? `<div class="card-head v-look-head"><h3>Look-alikes</h3><span class="spacer"></span><span class="muted small">suggestions only - nothing is linked</span></div>
          <div id="look" class="muted small">Searching…</div>` : ""}`;
      $("#d-close").onclick = closeDetail;
      if (r.tracklet_id) loadLookalikes(id);
      if (matchMedia("(max-width: 900px)").matches) box.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) { box.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }
  function journeyBlock(r) {
    if (r.sightings && r.sightings.length > 1) {
      let prev = null;
      const items = r.sightings.map((x) => {
        const gap = prev && prev.last_epoch != null && x.first_epoch != null ? Math.round(x.first_epoch - prev.last_epoch) : null;
        prev = x;
        return `<li class="${x.id === r.id ? "here" : ""}">${gap !== null ? `<span class="v-gap">${gap} s later</span>` : ""}
          <button type="button" class="linkish" data-open="${esc(x.id)}"><b>${esc(x.place)}</b></button> · ${when(x.first_epoch, x.first_wall, null)}
          ${x.speed_kmh != null ? ` · ${Math.round(x.speed_kmh)} km/h` : ""}
          <div class="small">${x.plate_en ? `${esc(x.plate_en)}${x.plate_conf != null ? ` (${Math.round(x.plate_conf * 100)}%)` : ""}` : `<span class="muted">${esc(statusLabel(x.plate_status))}</span>`}</div></li>`;
      }).join("");
      const link = r.source === "corridor" ? `<a class="btn small" href="/corridor?vehicle=${encodeURIComponent(r.vehicle_ref)}">Follow it in the 3D corridor</a>` : "";
      return `<h3 class="v-sub">The same vehicle at ${r.sightings.length} cameras <span class="muted small">(${esc(vehicleId(r))}, matched by the corridor's re-ID)</span></h3>
        <ol class="v-journey">${items}</ol>${link}`;
    }
    if (r.journey && r.journey.length) {
      return `<h3 class="v-sub">Journey</h3>` + r.journey.map((j) =>
        `<div class="small">${esc(j.camera_name || "camera " + j.camera_id)} · ${j.t_cross ? esc(dhaka.format(new Date(j.t_cross * 1000))) : ""}</div>`).join("");
    }
    return r.source === "corridor" ? `<p class="muted small">Only this camera saw it.</p><a class="btn small" href="/corridor?vehicle=${encodeURIComponent(r.vehicle_ref)}">Show it in the 3D corridor</a>` : "";
  }
  function closeDetail() {
    S.sel = null; $("#detail").classList.add("hidden"); $(".v-cols").classList.remove("open");
    document.querySelectorAll("#rows tr.sel").forEach((tr) => tr.classList.remove("sel"));
  }
  async function loadLookalikes(id) {
    const el = $("#look");
    try {
      const d = await api(`/api/passed/${id}/similar?k=8`);
      if (S.sel !== id || !el) return;
      if (!d.items.length) { el.textContent = d.reason || "Nothing similar is stored."; return; }
      el.className = "";
      el.innerHTML = `<div class="v-look">` + d.items.map((i) => `<figure>
        ${i.thumb_url ? `<img loading="lazy" alt="" src="${esc(i.thumb_url)}">` : '<div style="height:66px"></div>'}
        <figcaption><b>${Math.round(i.score * 100)}%</b> ${esc(i.cls)}${i.colour ? ", " + esc(i.colour) : ""}<br>${esc(i.camera_name || "")}
        ${i.global_id ? `<br><a class="gid" href="#" data-gid="${esc(i.global_id)}">G${esc(i.global_id)}</a>${i.same_global_id ? " (same vehicle)" : ""}` : ""}</figcaption></figure>`).join("") + `</div>
        <p class="muted small">Searched ${esc(d.searched)} vectors in ${esc(d.ms)} ms${d.left_out_by_cap ? `; ${esc(d.left_out_by_cap)} older ones are over the cap` : ""}.</p>`;
    } catch (e) { el.innerHTML = `<span class="err">${esc(e.message)}</span>`; }
  }

  // A cross-camera id of this site's own linker: where else that vehicle was seen.
  async function findGid(gid) {
    const card = $("#found-card"), out = $("#found");
    card.classList.remove("hidden"); out.innerHTML = '<p class="muted small">Searching every camera…</p>';
    try {
      const d = await api("/api/passed/find?" + qs({ gid }));
      out.innerHTML = d.items.length ? d.items.map((i) => `<div class="v-found">
        ${i.thumb_url ? `<img alt="" loading="lazy" src="${esc(i.thumb_url)}">` : '<div style="width:72px;height:54px"></div>'}
        <div><div><b>${esc(i.cls || "vehicle")}</b> ${esc(i.colour)} ${i.plate ? `<span class="v-plate">${esc(i.plate)}</span>` : ""}</div>
        <div class="where">Last seen at <b>${esc(i.last_seen.camera_name || "camera " + i.last_seen.camera_id)}</b>${i.last_seen.wall ? " at " + esc(i.last_seen.wall) : ""}.
          ${esc(i.sightings)} sighting${i.sightings === 1 ? "" : "s"} on ${esc(i.cameras)} camera${i.cameras === 1 ? "" : "s"}.</div></div></div>`).join("")
        : '<p class="muted">Nothing found. A vehicle is only listed here if it was recorded and its record has not expired.</p>';
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (e) { out.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }

  // ---------------------------------------------------------------- import (administrators)
  async function openImport() {
    const m = $("#import-modal");
    m.classList.remove("hidden");
    $("#import-out").innerHTML = "";
    $("#import-file").focus();
    try {
      const st = await api("/api/passed/import");
      $("#import-name").textContent = st.bundle_name;
      $("#import-state").innerHTML = (st.imports.length ? `<table class="kv wide"><tr><th>Imported</th><th>Rows</th><th>When</th><th>By</th></tr>${st.imports.map((i) =>
        `<tr><td>${esc(i.title || i.dataset)}<div class="muted small">${esc(i.dataset)}</div></td><td>${num(i.rows)}</td><td class="small">${esc(dhaka.format(new Date(i.imported_at * 1000)))}</td><td class="small">${esc(i.imported_by || "")}</td></tr>`).join("")}</table>`
        : '<p class="muted">Nothing imported yet.</p>') +
        (st.pending ? `<p>${st.pending.loaded ? "The bundle waiting on the server is already loaded." : `A bundle waits on the server (${(st.pending.bytes / 1e6).toFixed(1)} MB) and is not loaded yet.`}</p>` : "");
      $("#import-pending").classList.toggle("hidden", !st.pending || st.pending.loaded);
    } catch (e) { $("#import-state").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }
  function closeImport() { $("#import-modal").classList.add("hidden"); $("#import-btn").focus(); }
  async function runImport(dry, fromServer) {
    const file = $("#import-file").files[0];
    if (!fromServer && !file) { $("#import-out").innerHTML = '<p class="err">Choose the bundle file first.</p>'; return; }
    const btns = ["#import-dry", "#import-go", "#import-pending"].map((s) => $(s));
    btns.forEach((b) => { b.disabled = true; });
    $("#import-out").innerHTML = `<p class="muted">${fromServer ? "Loading the waiting file…" : `Sending ${(file.size / 1e6).toFixed(1)} MB…`}</p>`;
    try {
      const out = await api("/api/passed/import" + (dry ? "?dry_run=true" : ""), { method: "POST", body: fromServer ? "" : file,
                                                                                    headers: { "content-type": "application/octet-stream" } });
      $("#import-out").innerHTML = `<p><b>${dry ? "Dry run: nothing was changed." : "Imported."}</b></p><table class="kv wide"><tr><th>Dataset</th><th>Rows</th><th>New</th><th>Changed</th><th>Removed</th></tr>
        ${out.datasets.map((d) => `<tr><td>${esc(d.title || d.id)}</td><td>${num(d.rows)}</td><td>${num(d.inserted)}</td><td>${num(d.updated)}</td><td>${num(d.deleted)}</td></tr>`).join("")}</table>
        <p class="muted">Plate pictures: ${num(out.pictures_written)} ${dry ? "to write" : "written"}, ${num(out.pictures_removed)} ${dry ? "to remove" : "removed"}.</p>`;
      if (!dry) { await loadFacets(); S.offset = 0; load(); openImport(); toast("Import finished"); }
    } catch (e) { $("#import-out").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
    btns.forEach((b) => { b.disabled = false; });
  }

  // ---------------------------------------------------------------- wiring
  const refilter = () => { S.offset = 0; closeDetail(); load(); };
  $("#place").onchange = (e) => {
    S.place = e.target.value; S.run = "";
    loadRuns().catch(() => toast("Could not load the analyses for this camera."));
    refilter();
  };
  for (const key of ["cls", "day", "run", "colour", "confidence", "sort"]) {
    $(`#${key}`).onchange = (e) => { S[key] = e.target.value; refilter(); };
  }
  $("#search").onsubmit = (e) => { e.preventDefault(); S.q = $("#q").value.trim(); refilter(); };
  $("#reset").onclick = () => {
    for (const key of ["q", "place", "cls", "day", "run", "colour", "confidence"]) S[key] = $(`#${key}`).value = "";
    S.status = "";
    $("#run-wrap").classList.add("hidden");
    refilter();
  };
  $("#found-close").onclick = () => $("#found-card").classList.add("hidden");
  $("#prev").onclick = () => { S.offset = Math.max(0, S.offset - PAGE); load(); $("#table").scrollIntoView({ block: "nearest" }); };
  $("#next").onclick = () => { S.offset += PAGE; load(); $("#table").scrollIntoView({ block: "nearest" }); };
  document.addEventListener("click", (e) => {
    const g = e.target.closest("a.gid");
    if (g) { e.preventDefault(); findGid(g.dataset.gid); return; }
    const o = e.target.closest("[data-open]");
    if (o) { e.preventDefault(); openDetail(+o.dataset.open); return; }
    const chip = e.target.closest("#status-chips button");
    if (chip) { S.status = S.status === chip.dataset.status ? "" : chip.dataset.status; refilter(); return; }
    const tr = e.target.closest("#rows tr[data-id]");
    if (tr && !e.target.closest("a, button")) openDetail(+tr.dataset.id);
  });
  $("#rows").addEventListener("keydown", (e) => {        // a row opens with Enter or Space too (each row is focusable)
    const tr = e.target.closest("tr[data-id]");
    if (tr && e.target === tr && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); openDetail(+tr.dataset.id); }
  });
  $("#import-btn").onclick = openImport;
  $("#import-modal").addEventListener("click", (e) => { if (e.target.id === "import-modal" || e.target.closest("[data-close]")) closeImport(); });
  $("#import-modal").addEventListener("keydown", (e) => { if (e.key === "Escape") closeImport(); });
  $("#import-dry").onclick = () => runImport(true, false);
  $("#import-go").onclick = () => runImport(false, false);
  $("#import-pending").onclick = () => runImport(false, true);

  (async () => {
    const me = await AuthGate.ready;
    S.me = me;
    if (!me.signed_in) {
      $("#note").textContent = "";
      AuthGate.prompt(document.querySelector("main"), "Sign in as traffic police or staff to see the vehicles the cameras recorded and their number plates.", { prepend: true });
      return;
    }
    $("#import-btn").classList.toggle("hidden", me.role !== "admin");
    const q = new URLSearchParams(location.search);          // ?q=12-3456 (a plate lookup from elsewhere)
    if (q.get("q")) { S.q = q.get("q").slice(0, 120); $("#q").value = S.q; }
    try { await loadFacets(); await load(); }
    catch (e) { $("#note").innerHTML = `<span class="err">${esc(e.message)}</span>`; }
  })();
})();
