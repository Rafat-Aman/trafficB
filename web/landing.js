/* The landing map: where the cameras are working, on a map of Dhaka with everything else greyed out.

   For the demo these are the three footbridge cameras on New Airport Road (Kuril, Shewra, Kurmitola) that recorded at
   the same time on 11 Dec 2026. Tapping one opens its card: the recorded clip (standing in for the live feed) and the
   way into the 3D road (/corridor), which shows only the stretch these cameras cover.

   Who sees what: the map and the camera places are public (/api/landing/sites holds no vehicles, plates or pictures);
   the clip and the 3D need a staff sign-in, like the rest of the site (AuthGate asks).

   Map provider: /api/landing/map-config says "google" while this month's landing loads stay under the free amount the
   server counts, then "osm" (OpenStreetMap via Leaflet). Both draw the same overlays. */
(() => {
  "use strict";
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const COL = { kuril: "#2f7de1", shewra: "#1f9d55", kurmitola: "#d9822b" };
  const colour = (id) => COL[id] || "#0f7b50";
  const clock = (iso) => (iso || "").slice(11, 16);
  const R = 6371000, rad = (d) => d * Math.PI / 180;

  async function publicJSON(path) {                 // public routes: no session needed, so no AuthGate in the way
    const r = await fetch(path, { credentials: "same-origin", headers: { accept: "application/json" } });
    if (!r.ok) throw new Error(`${path}: ${r.status}`);
    return r.json();
  }

  /* a band around the corridor's centre line, as a ring of [lat, lon] (for the "everything else greyed out" mask) */
  function band(line, half) {
    const left = [], right = [];
    for (let i = 0; i < line.length; i++) {
      const a = line[Math.max(0, i - 1)], b = line[Math.min(line.length - 1, i + 1)];
      const kx = Math.cos(rad(line[i][0])) * R * Math.PI / 180, ky = R * Math.PI / 180;
      let dx = (b[1] - a[1]) * kx, dy = (b[0] - a[0]) * ky; const L = Math.hypot(dx, dy) || 1; dx /= L; dy /= L;
      left.push([line[i][0] + (dx * half) / ky, line[i][1] - (dy * half) / kx]);
      right.push([line[i][0] - (dx * half) / ky, line[i][1] + (dy * half) / kx]);
    }
    return left.concat(right.reverse());
  }
  const WORLD = [[24.6, 89.6], [24.6, 91.4], [23.0, 91.4], [23.0, 89.6]];

  // ------------------------------------------------------------------ providers (same small interface)
  let leafletReady = null, googleReady = null;
  function tag(name, attrs) {
    return new Promise((resolve, reject) => {
      const n = document.createElement(name);
      Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
      n.onload = resolve; n.onerror = () => reject(new Error("the map library did not load"));
      document.head.appendChild(n);
    });
  }
  function loadLeaflet() {
    if (window.L) return Promise.resolve();
    leafletReady = leafletReady || Promise.all([
      tag("link", { rel: "stylesheet", href: "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css",
                    integrity: "sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=", crossorigin: "anonymous" }),
      tag("script", { src: "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js",
                      integrity: "sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=", crossorigin: "anonymous" }),
    ]).catch((e) => { leafletReady = null; throw e; });
    return leafletReady;
  }
  function loadGoogle(key) {
    if (window.google && window.google.maps) return Promise.resolve();
    googleReady = googleReady || new Promise((resolve, reject) => {
      window.__landingGm = resolve;
      const s = document.createElement("script");
      s.src = "https://maps.googleapis.com/maps/api/js?key=" + encodeURIComponent(key) + "&v=weekly&callback=__landingGm";
      s.async = true; s.onerror = () => { googleReady = null; reject(new Error("Google Maps did not load")); };
      document.head.appendChild(s);
    });
    return googleReady;
  }

  function leafletMap(box, cfg) {
    // Google-Maps-like handling: the wheel zooms in small smooth steps around the pointer, drag pans, pinch and
    // double-click zoom. Overlays go on one canvas (cheaper than SVG paths while zooming), and the greying is one
    // filter on the whole tile layer rather than one per tile.
    const map = L.map(box, { zoomControl: false, attributionControl: true, preferCanvas: true, scrollWheelZoom: true,
                             zoomSnap: 0.25, zoomDelta: 0.5, wheelPxPerZoomLevel: 120, wheelDebounceTime: 20,
                             inertia: true, maxZoom: 19, minZoom: 11 }).setView(cfg.centre, cfg.zoom);
    L.control.zoom({ position: "topright" }).addTo(map);
    map.getPane("tilePane").classList.add("landing-tiles");
    L.tileLayer(cfg.osm.url, { maxZoom: cfg.osm.max_zoom, attribution: cfg.osm.attribution, keepBuffer: 4,
                               updateWhenZooming: false }).addTo(map);
    return {
      kind: "osm",
      mask(ring) { L.polygon([WORLD, ring], { stroke: false, fillColor: "#6b7280", fillOpacity: 0.38, interactive: false }).addTo(map); },
      line(pts, c, w) { L.polyline(pts, { color: c, weight: w, opacity: 0.9, interactive: false }).addTo(map); },
      area(pts, c) { return L.polygon(pts, { color: c, weight: 1.5, fillColor: c, fillOpacity: 0.28, interactive: false }).addTo(map); },
      marker(pos, c, title, big, onClick) {
        const html = `<span class="landing-pin${big ? " on" : ""}" style="--pin:${c}"></span>`;
        const m = L.marker(pos, { title, keyboard: true, icon: L.divIcon({ className: "landing-pin-wrap", html, iconSize: [26, 26], iconAnchor: [13, 13] }) }).addTo(map);
        if (onClick) m.on("click", onClick);
        return { select(on) { const e = m.getElement(); if (e) e.classList.toggle("sel", on); } };
      },
      fit(pts) { map.fitBounds(pts, { padding: [50, 50], maxZoom: 16 }); },
      focus(pos) { map.setView(pos, Math.max(map.getZoom(), 17), { animate: true }); },
      resize() { map.invalidateSize(); },
      destroy() { map.remove(); },
    };
  }

  function googleMap(box, cfg) {
    const g = google.maps;
    const map = new g.Map(box, {
      center: { lat: cfg.centre[0], lng: cfg.centre[1] }, zoom: cfg.zoom, clickableIcons: false, streetViewControl: false,
      mapTypeControl: false, fullscreenControl: false, gestureHandling: "greedy", isFractionalZoomEnabled: true,
      styles: [{ stylers: [{ saturation: -100 }, { lightness: 8 }] }, { featureType: "poi", stylers: [{ visibility: "off" }] }] });
    const ll = (p) => ({ lat: p[0], lng: p[1] });
    return {
      kind: "google",
      mask(ring) { new g.Polygon({ map, paths: [WORLD.map(ll), ring.slice().reverse().map(ll)], strokeWeight: 0, fillColor: "#6b7280", fillOpacity: 0.38, clickable: false }); },
      line(pts, c, w) { new g.Polyline({ map, path: pts.map(ll), strokeColor: c, strokeWeight: w, strokeOpacity: 0.9, clickable: false }); },
      area(pts, c) { return new g.Polygon({ map, paths: pts.map(ll), strokeColor: c, strokeWeight: 1.5, fillColor: c, fillOpacity: 0.28, clickable: false }); },
      marker(pos, c, title, big, onClick) {
        const icon = (sel) => ({ path: g.SymbolPath.CIRCLE, scale: big ? (sel ? 11 : 9) : 5, fillColor: c, fillOpacity: 1, strokeColor: "#fff", strokeWeight: sel ? 4 : 2 });
        const m = new g.Marker({ map, position: ll(pos), title, icon: icon(false), zIndex: big ? 10 : 1 });
        if (onClick) m.addListener("click", onClick);
        return { select(on) { m.setIcon(icon(on)); } };
      },
      fit(pts) { const b = new g.LatLngBounds(); pts.forEach((p) => b.extend(ll(p))); map.fitBounds(b, 50); },
      focus(pos) { map.panTo(ll(pos)); if (map.getZoom() < 17) map.setZoom(17); },
      resize() { /* Google redraws on its own */ },
      destroy() { box.replaceChildren(); },
    };
  }

  // ------------------------------------------------------------------ the card beside the map
  function videoTime(rec, t) {          // timeline second -> seconds into the recording's clip (web/corridor.js)
    const span = Math.max(1e-6, rec.video_t_last - rec.video_t_first);
    return Math.max(0, (t - rec.video_t_first) * ((rec.video_frames - 1) / rec.video_fps) / span);
  }
  function recordingAt(cam, t) { return cam.recordings.find((r) => t >= r.t0 && t <= r.t1 && r.video) || cam.recordings.find((r) => r.video); }

  /* mount(box, { signedIn }) -> { destroy() }. `box` gets the map and the card; nothing outside it is touched. */
  async function mount(box, opts = {}) {
    box.innerHTML = `
      <div class="landing-map" role="region" aria-label="Map of Dhaka with the working cameras highlighted"></div>
      <aside class="landing-card" aria-live="polite"><p class="muted small">Loading the map…</p></aside>`;
    const mapEl = box.querySelector(".landing-map"), card = box.querySelector(".landing-card");
    let sites, cfg;
    try {
      [sites, cfg] = await Promise.all([publicJSON("/api/landing/sites"), publicJSON("/api/landing/map-config")]);
    } catch (e) {
      card.innerHTML = `<p class="err small">The camera map could not load (${esc(e.message)}).</p>`;
      return { destroy() {} };
    }
    let map;
    try {
      if (cfg.provider === "google" && cfg.google_browser_key) { await loadGoogle(cfg.google_browser_key); map = googleMap(mapEl, cfg); }
      else { await loadLeaflet(); map = leafletMap(mapEl, cfg); }
    } catch (e) {                                    // Google refused or did not load: OpenStreetMap instead
      try { await loadLeaflet(); mapEl.replaceChildren(); map = leafletMap(mapEl, cfg); }
      catch (e2) { card.innerHTML = `<p class="err small">The map library did not load. Check the internet connection.</p>`; return { destroy() {} }; }
    }
    box.dataset.provider = map.kind;

    const cams = (sites.cameras || []).filter((c) => c.lat != null);
    const all3 = sites.all_three;
    if (sites.corridor && sites.corridor.length > 1) {
      map.mask(band(sites.corridor, 260));
      map.line(sites.corridor, "#0f7b50", 7);
    }
    const marks = {};
    for (const c of cams) {
      const rec = all3 ? recordingAt(c, all3.t0) : c.recordings[0];
      if (rec && rec.footprint && rec.footprint.length > 2) map.area(rec.footprint, colour(c.id));
      marks[c.id] = map.marker([c.lat, c.lon], colour(c.id), `${c.name} camera`, true, () => select(c.id));
    }
    // staff also see this site's own cameras where an administrator placed them (Cameras page), in grey: positions
    // are not public. Tapping one hands it to the page (the dashboard shows it in its camera panel).
    if (opts.signedIn) {
      try {
        const placed = await window.AuthGate.fetch("/api/map/cameras").then((r) => (r.ok ? r.json() : { cameras: [] }));
        for (const p of placed.cameras || []) {
          if (p.geo && p.geo.lat != null) map.marker([p.geo.lat, p.geo.lon], "#9aa1a9", `${p.name} (this site's camera)`, false,
                                                     opts.onCamera ? () => opts.onCamera(p.id) : null);
        }
      } catch (e) { /* the demo cameras are enough */ }
    }
    if (cams.length) map.fit(cams.map((c) => [c.lat, c.lon]).concat(sites.corridor || []));

    let current = null;
    function overview() {
      current = null;
      Object.values(marks).forEach((m) => m.select(false));
      card.innerHTML = `
        <div class="landing-kicker">Demo · ${esc(sites.title || "New Airport Road")}</div>
        <h2 class="landing-h">Three cameras recording at once</h2>
        <p class="small">${all3 ? `Kuril, Shewra and Kurmitola footbridges filmed the same traffic from <b>${clock(all3.start)}</b> to <b>${clock(all3.end)}</b> on 11 Dec 2026 (Dhaka time).` : "The three footbridge cameras on New Airport Road."}
          Vehicles drive from Kuril towards Kurmitola. Everywhere else on the map is greyed out: no camera works there yet.</p>
        <ul class="landing-list">${cams.map((c) => `<li><button type="button" data-cam="${esc(c.id)}"><span class="landing-dot" style="--pin:${colour(c.id)}"></span>${esc(c.name)}</button></li>`).join("")}</ul>
        <p class="muted small">Tap a camera to watch it.</p>`;
      card.querySelectorAll("[data-cam]").forEach((b) => b.addEventListener("click", () => select(b.dataset.cam)));
    }
    function enter3D(c) {
      const url = `/corridor?focus=${encodeURIComponent(c.id)}${all3 ? `&t=${Math.round(all3.t0)}` : ""}`;
      if (window.AuthGate && !window.AuthGate.signedIn()) {
        window.AuthGate.require({ resuming: true }).then(() => { location.href = url; }).catch(() => { /* cancelled */ });
      } else location.href = url;
    }
    function select(id) {
      const c = cams.find((x) => x.id === id); if (!c) return;
      current = id;
      Object.entries(marks).forEach(([k, m]) => m.select(k === id));
      map.focus([c.lat, c.lon]);
      const rec = all3 ? recordingAt(c, all3.t0) : c.recordings[0];
      const i = cams.indexOf(c);
      card.innerHTML = `
        <div class="landing-top"><button type="button" class="btn ghost small" data-back>&larr; All cameras</button>
          <span class="spacer"></span>
          <button type="button" class="btn ghost small" data-step="-1" aria-label="Previous camera"${i === 0 ? " disabled" : ""}>&lsaquo;</button>
          <button type="button" class="btn ghost small" data-step="1" aria-label="Next camera"${i === cams.length - 1 ? " disabled" : ""}>&rsaquo;</button></div>
        <div class="landing-kicker"><span class="landing-dot" style="--pin:${colour(c.id)}"></span>Camera ${i + 1} of ${cams.length}</div>
        <h2 class="landing-h">${esc(c.name)} footbridge</h2>
        <div class="landing-feed" data-feed></div>
        <p class="small muted">${rec ? `Recorded ${clock(rec.start)}–${clock(rec.end)} (Dhaka time), 11 Dec 2026. ` : ""}This recording stands in for the live feed in the demo.</p>
        <button type="button" class="btn primary" data-3d>Enter the 3D road</button>
        <p class="small muted">The 3D view shows only the stretch these three cameras cover, with the vehicles they saw.</p>`;
      card.querySelector("[data-back]").onclick = overview;
      card.querySelectorAll("[data-step]").forEach((b) => b.addEventListener("click", () => select(cams[i + +b.dataset.step].id)));
      card.querySelector("[data-3d]").onclick = () => enter3D(c);
      const feed = card.querySelector("[data-feed]");
      if (!opts.signedIn || !rec || !rec.video) {
        if (window.AuthGate && !opts.signedIn) window.AuthGate.prompt(feed, "Sign in as traffic police or staff to watch this camera.");
        else feed.innerHTML = `<p class="muted small">No clip for this camera.</p>`;
        return;
      }
      const v = document.createElement("video");
      v.muted = true; v.playsInline = true; v.controls = true; v.preload = "metadata";
      v.setAttribute("aria-label", `${c.name} camera, recorded clip`);
      v.src = "/api/corridor/" + rec.video;
      const start = all3 ? videoTime(rec, Math.max(all3.t0, rec.t0)) : 0;
      v.addEventListener("loadedmetadata", () => { try { v.currentTime = start; } catch (e) { /* not seekable yet */ } v.play().catch(() => {}); }, { once: true });
      feed.append(v);
    }
    overview();
    const ro = new ResizeObserver(() => map.resize());
    ro.observe(mapEl);
    return { select, destroy() { ro.disconnect(); map.destroy(); } };
  }

  window.Landing = { mount };
})();
