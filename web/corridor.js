/* Corridor 3D: New Airport Road from Kuril to Kurmitola, rebuilt from three footbridge videos.
 *
 * Data (tools/corridor.py build, surveillance/corridor/export.py): scene.json (OSM road model, cameras, lane lines
 * measured from paint), vehicles.json (every vehicle as "seen" segments, measured by a camera, and "estimated"
 * segments between two sightings of the same vehicle), stats.json, boxes/<stem>.json, video/, thumbs/.
 * Coordinates: corridor metres, s along the OSM way and d to the right of the direction of travel; local map metres
 * x east, y north; three.js X = x, Y = up, Z = -y.
 * Honesty rules: a vehicle is solid only where a camera saw it; between cameras it is see-through and labelled
 * estimated; a vehicle no other camera matched fades out where its camera stopped seeing it. Lane lines come from
 * the paint each camera measured (elsewhere: OSM's lane count). Nothing is drawn that was not observed or mapped.
 */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { modelFor, vehicleGeometry, vehicleSize, vehicleMaterial, vehicleShadow, unknownBadge, setVehicleTheme, setVehicleColour } from "./vehicle3d.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const PARAMS = new URLSearchParams(location.search);
const DATA = PARAMS.get("data") || window.CORRIDOR_DATA || (location.pathname.startsWith("/corridor") ? "/api/corridor/" : "/data/");
const CAM_ORDER = ["kuril", "shewra", "kurmitola"];
const CAM_NAME = { kuril: "Kuril", shewra: "Shewra", kurmitola: "Kurmitola" };
const CAM_COLOUR = { kuril: 0x3e8cff, shewra: 0x3ddc97, kurmitola: 0xf2b84b };
const DHAKA_START = Date.parse("2026-12-11T12:25:05+06:00");
const LANE_W = 3.5, HALF_CW = 7.25, MEDIAN_MIN = 2.6, FOOTPATH_W = 4.0;

function toast(msg, ms = 4000) {
  const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.add("hidden"), ms);
}
async function getJSON(name) {
  const url = DATA + name;
  const viaGate = DATA.startsWith("/api/") && window.AuthGate;
  const res = viaGate ? await window.AuthGate.fetch(url) : await fetch(url, { cache: "no-cache" });
  if (!res || !res.ok) throw new Error(`${name}: ${res ? res.status : "refused (sign in)"}`);
  return res.json();
}
const fileURL = (rel) => DATA + rel;

/* ------------------------------------------------------------------ the loading card (web/corridor.html #loading)
 * Each step has a share of the bar; the vehicle file is nearly all of it (about 12 MB before compression). Progress
 * counts the bytes as they arrive, against the file's size: X-Raw-Length from the website (its answers are compressed,
 * so Content-Length is gone), Content-Length from a plain file server on the laptop, neither: a moving stripe. */
const LOAD = { share: { scene: [0, 0.05], vehicles: [0.05, 0.93], stats: [0.93, 0.97], build: [0.97, 1] }, started: 0, slowTimer: 0 };
const mb = (n) => (n / 1048576).toFixed(n < 10485760 ? 1 : 0);
function loadStep(step, text) {
  const order = Object.keys(LOAD.share), at = order.indexOf(step);
  document.querySelectorAll("#loading .load-steps li").forEach((li) => {
    const i = order.indexOf(li.dataset.step);
    li.classList.toggle("done", i < at); li.classList.toggle("active", i === at);
  });
  LOAD.started = performance.now();
  loadBar(LOAD.share[step][0], text, "");
  clearTimeout(LOAD.slowTimer);
  if (step === "vehicles") LOAD.slowTimer = setTimeout(() => { const n = $("#load-note"); if (n) n.hidden = false; }, 6000);
}
function loadBar(frac, text, eta) {
  const bar = $("#load-bar"), fill = $("#load-fill");
  if (!bar || !fill) return;                    // the card was replaced (sign-in box, an error)
  bar.classList.toggle("unknown", frac === null);
  if (frac !== null) { fill.style.width = (frac * 100).toFixed(1) + "%"; bar.setAttribute("aria-valuenow", String(Math.round(frac * 100))); }
  if (text !== undefined) $("#load-text").textContent = text;
  if (eta !== undefined) $("#load-eta").textContent = eta;
}
function loadBytes(step, got, total) {
  const [a, b] = LOAD.share[step];
  if (!total) { loadBar(null, `${mb(got)} MB received`, ""); return; }
  const f = Math.min(1, got / total), secs = (performance.now() - LOAD.started) / 1000;
  let eta = "";
  if (secs > 1.5 && f > 0.02 && f < 1) {
    const left = Math.round(secs * (1 - f) / f);
    eta = left < 5 ? "a few seconds left" : left < 60 ? `about ${Math.ceil(left / 5) * 5} s left` : `about ${Math.round(left / 60)} min left`;
  }
  loadBar(a + (b - a) * f, `${mb(got)} of ${mb(total)} MB`, eta);
}
/* getJSON with the bytes counted as they arrive (falls back to res.json() where a browser cannot stream a body) */
async function getJSONLoading(name, step) {
  const url = DATA + name;
  const viaGate = DATA.startsWith("/api/") && window.AuthGate;
  const res = viaGate ? await window.AuthGate.fetch(url) : await fetch(url, { cache: "no-cache" });
  if (!res || !res.ok) throw new Error(`${name}: ${res ? res.status : "refused (sign in)"}`);
  const total = +res.headers.get("X-Raw-Length") || (res.headers.get("Content-Encoding") ? 0 : +res.headers.get("Content-Length")) || 0;
  if (!res.body || !res.body.getReader) return res.json();
  const reader = res.body.getReader(), parts = [];
  let got = 0, shown = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (got - shown > 65536) { shown = got; loadBytes(step, got, total); }
  }
  loadBytes(step, got, total || got);
  const all = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { all.set(p, o); o += p.length; }
  return JSON.parse(new TextDecoder().decode(all));
}

/* ------------------------------------------------------------------ corridor geometry (the OSM way) */
class Line {
  constructor(pts) {
    this.p = pts.map((q) => [q[0], q[1]]);
    this.cum = [0]; this.dir = [];
    for (let i = 1; i < this.p.length; i++) {
      const dx = this.p[i][0] - this.p[i - 1][0], dy = this.p[i][1] - this.p[i - 1][1];
      const L = Math.hypot(dx, dy) || 1e-9;
      this.cum.push(this.cum[i - 1] + L); this.dir.push([dx / L, dy / L]);
    }
    this.length = this.cum[this.cum.length - 1];
  }
  seg(s) {
    let lo = 0, hi = this.dir.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (this.cum[m] <= s) lo = m; else hi = m - 1; }
    return lo;
  }
  /* point (x, y) and unit direction at arc length s; past the ends the line goes on straight */
  at(s) {
    const i = this.seg(Math.max(0, Math.min(this.length, s)));
    const d = this.dir[i], o = s - this.cum[i];
    return { x: this.p[i][0] + d[0] * o, y: this.p[i][1] + d[1] * o, dx: d[0], dy: d[1] };
  }
  /* smoothed direction (chord over +-half m): steadier headings across the polyline's corners */
  heading(s, half = 6) {
    const a = this.at(s - half), b = this.at(s + half);
    const dx = b.x - a.x, dy = b.y - a.y, L = Math.hypot(dx, dy) || 1;
    return { dx: dx / L, dy: dy / L };
  }
  xy(s, d) {
    const a = this.at(s), h = this.heading(s);
    return [a.x + h.dy * d, a.y - h.dx * d];       // right of travel = (dy, -dx)
  }
  world(s, d, h = 0) { const [x, y] = this.xy(s, d); return new THREE.Vector3(x, h, -y); }
  /* arc length s and offset d (right of travel) of the nearest point of the line to (x, y) */
  project(x, y) {
    let best = { s: 0, d: 0, dist: Infinity };
    for (let i = 0; i < this.dir.length; i++) {
      const p = this.p[i], u = this.dir[i], L = this.cum[i + 1] - this.cum[i];
      const t = Math.max(0, Math.min(L, (x - p[0]) * u[0] + (y - p[1]) * u[1]));
      const cx = p[0] + u[0] * t, cy = p[1] + u[1] * t, dist = Math.hypot(x - cx, y - cy);
      if (dist < best.dist) best = { s: this.cum[i] + t, d: (x - cx) * u[1] - (y - cy) * u[0], dist };
    }
    return best;
  }
}

/* The page shows only the stretch the cameras cover (from a little before Kuril to a little past Kurmitola) and the
   view cannot leave it: the rest of the city is not drawn. ?city shows the whole map again (for checking). */
const WHOLE_CITY = PARAMS.has("city");
const CORR = { s0: 0, s1: 0, keep: 150, move: 45 };
function corridorOnly(sc) {
  if (WHOLE_CITY) return;
  const L = new Line(sc.corridor.line), camS = sc.cameras.map((c) => c.s);
  CORR.s0 = Math.min(...camS) - 130; CORR.s1 = Math.max(...camS) + 190;
  const near = (x, y, pad = 0) => { const p = L.project(x, y); return p.s >= CORR.s0 - 80 - pad && p.s <= CORR.s1 + 80 + pad && Math.abs(p.d) <= CORR.keep + pad; };
  const centre = (poly) => poly.reduce((a, p) => [a[0] + p[0] / poly.length, a[1] + p[1] / poly.length], [0, 0]);
  sc.buildings = sc.buildings.filter((b) => b.poly.length && near(...centre(b.poly)));
  sc.areas = sc.areas.filter((a) => a.poly.length && a.poly.some((p) => near(p[0], p[1])));
  sc.roads = sc.roads.filter((r) => r.id === sc.corridor.way || r.line.some((p) => near(p[0], p[1])));
  sc.footbridges = sc.footbridges.filter((f) => (f.line || f.poly || [[0, 0]]).some((p) => near(p[0], p[1], 40)));
  if (sc.stops) sc.stops = sc.stops.filter((s) => s.xy && near(s.xy[0], s.xy[1]));
}
/* keep the overview's point of interest on the covered stretch, moving the camera with it */
function clampView() {
  if (WHOLE_CITY || !CORR.s1) return;
  const t = controls.target, p = line.project(t.x, -t.z);
  const s = Math.max(CORR.s0, Math.min(CORR.s1, p.s)), d = Math.max(-CORR.move, Math.min(CORR.move, p.d));
  if (s === p.s && d === p.d) return;
  const want = line.world(s, d, t.y), shift = want.clone().sub(t);
  t.add(shift); camera.position.add(shift);
}

/* flat strips must face UP: lit from above and not culled. Flip the winding if the first triangle faces down, and
   give every vertex the up normal (the strips are level). */
function faceUp(g) {
  const P = g.attributes.position, I = g.index;
  if (I && I.count >= 3) {
    const a = new THREE.Vector3().fromBufferAttribute(P, I.getX(0)), b = new THREE.Vector3().fromBufferAttribute(P, I.getX(1)),
      c = new THREE.Vector3().fromBufferAttribute(P, I.getX(2));
    const n = b.sub(a).cross(c.sub(a));
    if (n.y < 0) { const arr = I.array; for (let i = 0; i < arr.length; i += 3) { const t = arr[i + 1]; arr[i + 1] = arr[i + 2]; arr[i + 2] = t; } I.needsUpdate = true; }
  }
  const nrm = new Float32Array(P.count * 3); for (let i = 0; i < P.count; i++) nrm[3 * i + 1] = 1;
  g.setAttribute("normal", new THREE.BufferAttribute(nrm, 3));
  return g;
}

/* a strip between two lateral offsets along the corridor, as triangles (y = height above the road) */
function ribbon(line, s0, s1, dl, dr, y, step = 2) {
  const pos = [], idx = [];
  const n = Math.max(2, Math.ceil((s1 - s0) / step) + 1);
  for (let i = 0; i < n; i++) {
    const s = s0 + (s1 - s0) * i / (n - 1);
    const L = typeof dl === "function" ? dl(s) : dl, R = typeof dr === "function" ? dr(s) : dr;
    const a = line.xy(s, L), b = line.xy(s, R);
    pos.push(a[0], y, -a[1], b[0], y, -b[1]);
    if (i) { const k = 2 * i; idx.push(k - 2, k, k - 1, k - 1, k, k + 1); }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  return faceUp(g);
}
/* a strip along an arbitrary polyline (OSM roads): half-width w/2 */
function polyRibbon(pts, w, y) {
  const pos = [], idx = [];
  for (let i = 0; i < pts.length; i++) {
    const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)];
    let dx = b[0] - a[0], dy = b[1] - a[1]; const L = Math.hypot(dx, dy) || 1; dx /= L; dy /= L;
    const rx = dy * w / 2, ry = -dx * w / 2;
    pos.push(pts[i][0] - rx, y, -(pts[i][1] - ry), pts[i][0] + rx, y, -(pts[i][1] + ry));
    if (i) { const k = 2 * i; idx.push(k - 2, k - 1, k, k - 1, k + 1, k); }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  return faceUp(g);
}
function colourGeom(g, hex) {
  const c = new THREE.Color(hex), n = g.attributes.position.count, a = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { a[3 * i] = c.r; a[3 * i + 1] = c.g; a[3 * i + 2] = c.b; }
  g.setAttribute("color", new THREE.BufferAttribute(a, 3));
  if (g.index === null) return g;
  return g;
}
function box(w, h, l, x, y, z, hex) {        // l along X (forward), h up, w across (Z)
  const g = new THREE.BoxGeometry(l, h, w); g.translate(x + l / 2, y + h / 2, z);
  return colourGeom(g.toNonIndexed(), hex);
}
function cyl(r, len, x, y, z, hex, axis = "z", seg = 10) {
  const g = new THREE.CylinderGeometry(r, r, len, seg);
  if (axis === "z") g.rotateX(Math.PI / 2); else if (axis === "x") g.rotateZ(Math.PI / 2);
  g.translate(x, y, z); return colourGeom(g.toNonIndexed(), hex);
}
function ball(r, x, y, z, hex) { const g = new THREE.SphereGeometry(r, 10, 8); g.translate(x, y, z); return colourGeom(g.toNonIndexed(), hex); }
function merge(parts) {
  const clean = parts.map((g) => { for (const k of Object.keys(g.attributes)) if (!["position", "normal", "color"].includes(k)) g.deleteAttribute(k); return g; });
  return mergeGeometries(clean, false);
}

/* vehicle models: web/vehicle3d.js (smooth shells; colour on/off; head, tail, brake and indicator lamps) */

/* ------------------------------------------------------------------ the static world */
let scene, renderer, camera, controls, line, S0, S1, sceneData, vehicles = [], stats = null, world = null, overlay = null;
const solidMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.05 });
/* the vehicles' materials (web/vehicle3d.js): seen, seen and braking, estimated (see-through), fading in or out */
const VMAT = { solid: vehicleMaterial(), brake: vehicleMaterial({ brake: true }), ghost: vehicleMaterial({ opacity: 0.32, depthWrite: false }),
  fades: [1, 2, 3, 4, 5, 6, 7, 8].map((k) => vehicleMaterial({ opacity: k / 9, depthWrite: k > 5 })) };
let medianAt = () => MEDIAN_MIN;
/* the road and ground take day or night colours (setTheme): the night palette is the one built with, the day one
   below, or a lighter mix of it; vertex-coloured meshes are brightened by a factor instead */
const THEMED = [];
const DAY_OF = { 0x141a20: 0xc5c8c4, 0x434b55: 0x5d646c, 0x353c45: 0x676d74, 0x63666a: 0x9ea1a3, 0x7d8085: 0xaaadb0, 0xa9adb1: 0xd5d7d9 };
function themeWorld(day) {
  const light = new THREE.Color(0xc5c8c4);
  for (const x of THEMED) {
    if (x.scale) x.m.color.setScalar(day ? x.scale : 1);
    else if (day) x.m.color.set(DAY_OF[x.night] ?? new THREE.Color(x.night).lerp(light, 0.6).getHex());
    else x.m.color.set(x.night);
  }
}

function buildWorld(sc) {
  const grp = new THREE.Group(); scene.add(grp);
  line = new Line(sc.corridor.line);
  const camS = sc.cameras.map((c) => c.s);
  S0 = Math.max(0, Math.min(...camS) - 260); S1 = Math.min(line.length, Math.max(...camS) + 360);
  const cs = (sc.cross_section || []).filter((r) => r[1] !== null);
  medianAt = (s) => {
    if (!cs.length) return MEDIAN_MIN;
    let best = cs[0]; for (const r of cs) if (Math.abs(r[0] - s) < Math.abs(best[0] - s)) best = r;
    return Math.max(MEDIAN_MIN, Math.min(8, best[1] - 2 * HALF_CW));
  };
  const mat = (hex, extra = {}) => { const m = new THREE.MeshLambertMaterial({ color: hex, side: THREE.DoubleSide, ...extra }); THEMED.push({ m, night: hex }); return m; };
  // ground, a little larger than the stretch
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(6000, 6000), mat(0x141a20));
  ground.rotation.x = -Math.PI / 2; ground.position.y = -0.05; grp.add(ground); ground.userData.ground = true;
  // green and water areas
  const areaCol = { park: 0x232a26, golf: 0x252c27, grass: 0x232a26, trees: 0x222924, pitch: 0x252c27, water: 0x1b2632, parking: 0x262b31, military: 0x23282a, rail: 0x28282a };
  for (const a of sc.areas) {
    if (a.poly.length < 3) continue;
    const sh = new THREE.Shape(a.poly.map((p) => new THREE.Vector2(p[0], p[1])));
    const g = new THREE.ShapeGeometry(sh); g.rotateX(-Math.PI / 2);
    const m = new THREE.Mesh(g, mat(areaCol[a.kind] || 0x23282b)); m.position.y = -0.02; grp.add(m);
  }
  // OSM roads that are not this carriageway or its twin (those are drawn from the corridor frame below)
  const roadCol = { trunk: 0x30363d, primary: 0x30363d, secondary: 0x2c3238, tertiary: 0x2c3238, residential: 0x2a3036,
    service: 0x282d33, motorway: 0x353b42, trunk_link: 0x30363d, motorway_link: 0x353b42, primary_link: 0x30363d, footway: 0x3a3f45, pedestrian: 0x3a3f45 };
  const roadParts = [], elevated = [];
  for (const r of sc.roads) {
    if (r.id === sc.corridor.way) continue;
    // this road's other carriageway is drawn from the corridor frame (so the median lines up): skip its OSM way
    if (r.cls === "trunk" && r.oneway && !r.bridge && parallelToCorridor(r.line)) continue;
    const near = r.line;
    const y = r.bridge ? Math.max(1, r.layer) * (r.cls.startsWith("motorway") ? 12 : 7) : 0.01 + (r.cls === "trunk" ? 0.01 : 0);
    const g = polyRibbon(near, r.width, y); colourGeom(g, r.bridge ? 0x262b31 : (roadCol[r.cls] || 0x2a3036));
    if (r.bridge) elevated.push({ r, y });
    roadParts.push(g.index ? g.toNonIndexed() : g);
  }
  for (const g of roadParts) for (const k of Object.keys(g.attributes)) if (!["position", "normal", "color"].includes(k)) g.deleteAttribute(k);
  if (roadParts.length) { const rm = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide }); THEMED.push({ m: rm, scale: 1.8 }); grp.add(new THREE.Mesh(mergeGeometries(roadParts), rm)); }
  // pillars under elevated roads (the expressway and the flyover ramps)
  const pil = [];
  for (const { r, y } of elevated) {
    let acc = 0;
    for (let i = 1; i < r.line.length; i++) {
      const a = r.line[i - 1], b = r.line[i], L = Math.hypot(b[0] - a[0], b[1] - a[1]);
      for (let t = (40 - acc) % 40; t < L; t += 40) { const f = t / L; const x = a[0] + (b[0] - a[0]) * f, z = -(a[1] + (b[1] - a[1]) * f); const g = new THREE.CylinderGeometry(0.55, 0.7, y, 8); g.translate(x, y / 2, z); pil.push(colourGeom(g.toNonIndexed(), 0x3b4148)); }
      acc = (acc + L) % 40;
    }
  }
  if (pil.length) grp.add(new THREE.Mesh(merge(pil), solidMat));
  // this carriageway, its footpath, the median and the other carriageway, all in the corridor frame
  const asphalt = mat(0x434b55), asphalt2 = mat(0x353c45);
  grp.add(new THREE.Mesh(ribbon(line, S0, S1, -HALF_CW - 0.3, HALF_CW, 0.02), asphalt));
  grp.add(new THREE.Mesh(ribbon(line, S0, S1, -HALF_CW - 0.3 - FOOTPATH_W, -HALF_CW - 0.3, 0.18), mat(0x63666a)));
  const medL = HALF_CW, medR = (s) => HALF_CW + medianAt(s);
  grp.add(new THREE.Mesh(ribbon(line, S0, S1, medL, medR, 0.32, 3), mat(0x7d8085)));
  grp.add(new THREE.Mesh(ribbon(line, S0, S1, medR, (s) => medR(s) + 2 * HALF_CW, 0.02, 3), asphalt2));
  // the median's kerb: a light concrete edge
  grp.add(new THREE.Mesh(ribbon(line, S0, S1, medL - 0.05, medL + 0.25, 0.34, 3), mat(0xa9adb1)));
  grp.add(new THREE.Mesh(ribbon(line, S0, S1, (s) => medR(s) - 0.25, (s) => medR(s) + 0.05, 0.34, 3), mat(0xa9adb1)));
  // lane paint: measured by the cameras near them, OSM's four lanes elsewhere
  grp.add(lanePaint(sc));
  // footbridges (all OSM ones over this road), with the three camera spots marked
  for (const fb of sc.footbridges) footbridge(fb, sc, grp);
  // buildings
  buildings(sc, grp);
  // railway
  for (const r of sc.rail) {
    const g = polyRibbon(r.line, 3.0, 0.03); colourGeom(g, 0x3a332c);
    grp.add(new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true })));
    for (const off of [-0.72, 0.72]) {
      const pts = r.line.map((p, i) => { const a = r.line[Math.max(0, i - 1)], b = r.line[Math.min(r.line.length - 1, i + 1)]; let dx = b[0] - a[0], dy = b[1] - a[1]; const L = Math.hypot(dx, dy) || 1; return [p[0] + dy / L * off, p[1] - dx / L * off]; });
      const g2 = polyRibbon(pts, 0.12, 0.12); colourGeom(g2, 0x9aa0a6); grp.add(new THREE.Mesh(g2, solidMat));
    }
  }
  // camera view footprints and phone markers: our own data, also shown over Google's 3D
  overlay = new THREE.Group(); scene.add(overlay);
  for (const c of sc.cameras) cameraMarkers(c, overlay);
  return grp;
}
function parallelToCorridor(pts) {
  let near = 0;
  for (const p of pts) { const q = projectS(p); if (q && q.dist < 45 && q.s > S0 - 50 && q.s < S1 + 50) near++; }
  return near >= Math.max(2, pts.length * 0.5);
}
function projectS(p) {      // corridor (s, d, dist) of a map point, coarse
  let best = null;
  for (let i = 0; i < line.dir.length; i++) {
    const a = line.p[i], d = line.dir[i], L = line.cum[i + 1] - line.cum[i];
    const t = Math.max(0, Math.min(L, (p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]));
    const cx = a[0] + d[0] * t, cy = a[1] + d[1] * t, dist = Math.hypot(p[0] - cx, p[1] - cy);
    if (!best || dist < best.dist) best = { s: line.cum[i] + t, d: (p[0] - cx) * d[1] - (p[1] - cy) * d[0], dist };
  }
  return best;
}

function lanePaint(sc) {
  const parts = [];
  const dash = (s0, s1, d, w = 0.2) => parts.push(colourGeom(ribbon(line, s0, s1, d - w / 2, d + w / 2, 0.035, 1).toNonIndexed(), 0xe8e8e2));
  // where each camera measured the paint (its view footprint's s range), and how strongly that measurement applies
  const zones = [];
  for (const c of sc.cameras) {
    let lo = Infinity, hi = -Infinity;
    for (const r of c.recordings) for (const [s] of r.footprint || []) { lo = Math.min(lo, s); hi = Math.max(hi, s); }
    if (!isFinite(lo)) continue;
    const dashed = (c.lines || []).filter((l) => l.kind === "dash").map((l) => l.d).sort((a, b) => a - b);
    const P = c.dash && c.dash.period && c.dash.period > 3 && c.dash.period < 12 ? c.dash.period : 6.0;
    const Ld = c.dash && c.dash.length ? Math.min(0.62 * P, Math.max(1.0, c.dash.length)) : 3.0;
    zones.push({ lo, hi, dashed, P, Ld });
  }
  const generic = [-LANE_W, 0, LANE_W];
  const weight = (z, s) => s >= z.lo && s <= z.hi ? 1 : Math.max(0, 1 - Math.min(Math.abs(s - z.lo), Math.abs(s - z.hi)) / 40);
  const lineD = (k, s) => {        // k = 0, 1, 2 (left, middle, right dashed line)
    let d = generic[k];
    for (const z of zones) {
      if (z.dashed.length !== 3) continue;
      const w = weight(z, s); if (w > 0) d = d * (1 - w) + z.dashed[k] * w;
    }
    return d;
  };
  for (let k = 0; k < 3; k++) {
    let s = S0;
    while (s < S1) {
      const z = zones.find((zz) => s >= zz.lo - 5 && s <= zz.hi + 5);
      const P = z ? z.P : 6.0, Ld = z ? z.Ld : 3.0;
      dash(s, Math.min(S1, s + Ld), lineD(k, s + Ld / 2));
      s += P;
    }
  }
  // solid edge lines
  parts.push(colourGeom(ribbon(line, S0, S1, -HALF_CW + 0.1, -HALF_CW + 0.25, 0.035, 3).toNonIndexed(), 0xe8e8e2));
  parts.push(colourGeom(ribbon(line, S0, S1, HALF_CW - 0.3, HALF_CW - 0.15, 0.035, 3).toNonIndexed(), 0xe8e8e2));
  // the other carriageway (not tracked): plain lines
  for (const off of [LANE_W, 2 * LANE_W, 3 * LANE_W]) {
    for (let s = S0; s < S1; s += 6) dash(s, s + 3, HALF_CW + medianAt(s) + 0.25 + off);
  }
  const m = new THREE.Mesh(merge(parts), new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }));
  return m;
}


function footbridge(fb, sc, grp) {
  const pts = fb.line; if (pts.length < 2) return;
  const cam = sc.cameras.find((c) => c.bridge_osm === fb.id);
  const H = 6.2, parts = [];
  const deck = polyRibbon(pts, 2.6, H); colourGeom(deck, cam ? 0x8a8f96 : 0x6c7178);
  const under = polyRibbon(pts, 2.6, H - 0.45); colourGeom(under, 0x4d5157);
  parts.push(deck.toNonIndexed(), under.toNonIndexed());
  for (const off of [-1.25, 1.25]) {
    const rail = polyRibbon(pts.map((p, i) => { const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)]; let dx = b[0] - a[0], dy = b[1] - a[1]; const L = Math.hypot(dx, dy) || 1; return [p[0] + dy / L * off, p[1] - dx / L * off]; }), 0.08, H + 1.05);
    colourGeom(rail, 0x9aa3ad); parts.push(rail.toNonIndexed());
  }
  for (const p of [pts[0], pts[pts.length - 1]]) { const g = new THREE.BoxGeometry(1.0, H, 1.0); g.translate(p[0], H / 2, -p[1]); parts.push(colourGeom(g.toNonIndexed(), 0x6c7178)); }
  grp.add(new THREE.Mesh(merge(parts), new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide })));
}

/* the road as each camera photographed it: the recording's traffic-free background, laid flat onto the road through
   the calibration (export.ground_texture), fading out where the picture gets coarse and at the road strip's sides.
   One per recording; the one whose recording covers the clock is shown (else the camera's first). */
const roadPhotos = [];
const texLoader = new THREE.TextureLoader();
function roadPhotoMeshes(c, grp) {
  for (const r of c.recordings) {
    const g = r.ground; if (!g) continue;
    const [s0, s1, d0, d1] = g.box, STEP = 1.0;
    const ns = Math.max(2, Math.ceil((s1 - s0) / STEP) + 1), nd = Math.max(2, Math.ceil((d1 - d0) / STEP) + 1);
    const pos = new Float32Array(ns * nd * 3), uv = new Float32Array(ns * nd * 2), idx = [];
    for (let i = 0; i < ns; i++) for (let j = 0; j < nd; j++) {
      const s = s0 + (s1 - s0) * i / (ns - 1), d = d0 + (d1 - d0) * j / (nd - 1), k = i * nd + j;
      const p = line.world(s, d, 0.09); pos.set([p.x, p.y, p.z], k * 3);
      uv.set([j / (nd - 1), i / (ns - 1)], k * 2);          // texture row 0 = s0 (flipY off), column 0 = d0
      if (i && j) { const a = (i - 1) * nd + j - 1, b = a + 1, cc = i * nd + j - 1, dd = cc + 1; idx.push(a, cc, b, b, cc, dd); }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3)); geo.setAttribute("uv", new THREE.BufferAttribute(uv, 2)); geo.setIndex(idx);
    const mat = new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, opacity: 0 });
    texLoader.load(fileURL(g.file), (tex) => {
      tex.flipY = false; tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
      mat.map = tex; mat.opacity = 1; mat.needsUpdate = true;
    });
    const m = new THREE.Mesh(geo, mat); m.renderOrder = 1; m.visible = false; grp.add(m);
    roadPhotos.push({ cam: c.id, rec: r, mesh: m, first: r === c.recordings.find((x) => x.ground) });
  }
}
function updateRoadPhotos(T) {
  const active = new Set();
  for (const p of roadPhotos) if (T >= p.rec.t0 && T <= p.rec.t1) active.add(p.cam);
  for (const p of roadPhotos) p.mesh.visible = active.has(p.cam) ? (T >= p.rec.t0 && T <= p.rec.t1) : p.first;
}

function cameraMarkers(c, grp) {
  roadPhotoMeshes(c, grp);
  const col = CAM_COLOUR[c.id];
  for (const r of c.recordings.slice(0, 1)) {
    if (!r.footprint || r.footprint.length < 3) continue;
    const sh = new THREE.Shape(r.footprint.map(([s, d]) => { const [x, y] = line.xy(s, d); return new THREE.Vector2(x, y); }));
    const g = new THREE.ShapeGeometry(sh); g.rotateX(-Math.PI / 2);
    const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.10, depthWrite: false }));
    m.position.y = 0.06; grp.add(m);
    const pose = r.pose || { d: 0, h: 8 };
    const p = line.world(c.s, pose.d, pose.h);
    const phone = new THREE.Mesh(new THREE.BoxGeometry(0.25, 0.45, 0.1), new THREE.MeshBasicMaterial({ color: col }));
    phone.position.copy(p); grp.add(phone);
    const glow = new THREE.Mesh(new THREE.SphereGeometry(0.6, 12, 10), new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.35 }));
    glow.position.copy(p); grp.add(glow);
    // lines from the phone to the far corners of what it sees
    const fp = r.footprint, far = fp.reduce((a, b) => (b[0] > a[0] ? b : a)), near = fp.reduce((a, b) => (b[0] < a[0] ? b : a));
    const lg = new THREE.BufferGeometry().setFromPoints([p, line.world(far[0], far[1], 0.1), p, line.world(near[0], near[1], 0.1)]);
    grp.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.5 })));
    c._label = p.clone().add(new THREE.Vector3(0, 1.6, 0));
  }
}

function buildings(sc, grp) {
  const geoms = [];
  for (const b of sc.buildings) {
    if (b.poly.length < 3) continue;
    const sh = new THREE.Shape(b.poly.map((p) => new THREE.Vector2(p[0], p[1])));
    const h = Math.max(3, b.h - (b.min || 0));
    let g;
    try { g = new THREE.ExtrudeGeometry(sh, { depth: h, bevelEnabled: false }); } catch (e) { continue; }
    g.rotateX(-Math.PI / 2); g.translate(0, b.min || 0, 0);
    g.deleteAttribute("uv"); geoms.push(colourGeom(g.index ? g.toNonIndexed() : g, 0x39424d));
  }
  if (!geoms.length) return;
  const bm = new THREE.MeshLambertMaterial({ vertexColors: true }); THEMED.push({ m: bm, scale: 2.3 });
  const m = new THREE.Mesh(mergeGeometries(geoms), bm);
  grp.add(m);
  // window lights as a faint grid on the walls (night only)
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry, 30), new THREE.LineBasicMaterial({ color: 0x5f7187, transparent: true, opacity: 0.35 }));
  grp.add(edges);
}

/* ------------------------------------------------------------------ vehicles on the clock */
function prepVehicles(list) {
  for (const v of list) {
    v.model = modelFor(v);                     // its class, or an unidentified shape when the type is not settled
    [v.len, , v.height] = vehicleSize(v.model.kind);
    v.mesh = null;
  }
  list.sort((a, b) => a.t0 - b.t0);
  return list;
}
function sampleSeg(seg, T) {
  const t = seg.t; let lo = 0, hi = t.length - 1;
  if (T <= t[0]) return [seg.s[0], seg.d[0], seg.v[0]];
  if (T >= t[hi]) return [seg.s[hi], seg.d[hi], seg.v[hi]];
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (t[m] <= T) lo = m; else hi = m; }
  const f = (T - t[lo]) / Math.max(1e-6, t[hi] - t[lo]);
  return [seg.s[lo] + (seg.s[hi] - seg.s[lo]) * f, seg.d[lo] + (seg.d[hi] - seg.d[lo]) * f, seg.v[lo] + (seg.v[hi] - seg.v[lo]) * f];
}
const FADE_S = 0.6;
function stateAt(v, T) {
  const segs = v.segments, first = segs[0], last = segs[segs.length - 1];
  const tA = first.t[0], tB = last.t[last.t.length - 1];
  if (T < tA - FADE_S || T > tB + FADE_S) return null;
  let seg = segs.find((g) => T >= g.t[0] && T <= g.t[g.t.length - 1]);
  let fade = 1;
  if (!seg) {
    // just before the first sighting or after the last: keep driving at the measured speed while fading
    if (T < tA) { seg = first; fade = 1 - (tA - T) / FADE_S; }
    else if (T > tB) { seg = last; fade = 1 - (T - tB) / FADE_S; }
    else { seg = segs.reduce((a, g) => (Math.abs(g.t[0] - T) < Math.abs(a.t[0] - T) ? g : a)); }
  }
  let [s, d, sp] = sampleSeg(seg, T);
  if (T < tA) s -= (tA - T) * Math.max(0, first.v[0]);
  if (T > tB) s += (T - tB) * Math.max(0, last.v[last.v.length - 1]);
  return { s, d, v: sp, seg, fade };
}
let selected = null, nowStates = new Map();
let beacons = null;
function makeBeacons(n) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  beacons = new THREE.Points(g, new THREE.PointsMaterial({ size: 4, sizeAttenuation: false, vertexColors: true, transparent: true, opacity: 0.75, depthWrite: false }));
  beacons.frustumCulled = false;
  scene.add(beacons);
}
const C_SEEN = new THREE.Color(0x6cc9a4), C_EST = new THREE.Color(0xd6b36e);
/* a vehicle's model, made the first time it is on screen (with its contact shadow, and a "?" when unidentified) */
function vehicleMesh(v) {
  if (v.mesh) return v.mesh;
  v.mesh = new THREE.Mesh(vehicleGeometry(v.model.kind, v.colour, v.id), VMAT.solid);
  v.shadow = vehicleShadow(v.model.kind); v.mesh.add(v.shadow);
  if (v.model.unidentified) v.mesh.add(unknownBadge(v.model.kind));
  v.mesh.visible = false; v.mesh.userData.vehicle = v;
  scene.add(v.mesh);
  return v.mesh;
}
const BRAKE_STOP = 0.6, BRAKE_DECEL = 1.2;     // m/s and m/s2: the brake lamps light when stopped or slowing harder
function placeVehicles(T) {
  nowStates.clear();
  let seen = 0, est = 0, nb = 0;
  const bp = beacons.geometry.attributes.position, bc = beacons.geometry.attributes.color;
  for (const v of vehicles) {
    if (v.t0 - 2 > T || v.t1 + 2 < T) { if (v.mesh && v.mesh.visible) v.mesh.visible = false; continue; }
    const st = stateAt(v, T);
    if (!st) { if (v.mesh) v.mesh.visible = false; continue; }
    vehicleMesh(v);
    nowStates.set(v, st);
    const ahead = st.s + v.len / 2;            // the measured point is the vehicle's rear; the model's origin too
    const p = line.world(st.s, st.d, 0), h = line.heading(ahead);
    v.mesh.position.copy(p);
    v.mesh.rotation.y = Math.atan2(h.dy, h.dx);
    const isEst = st.seg.kind === "estimated";
    // brake lamps from the measured speed (seen stretches only: between cameras the speed is an estimate)
    const fading = st.fade < 0.999;
    let brake = false;
    if (!isEst && !fading) brake = st.v < BRAKE_STOP || (st.v - sampleSeg(st.seg, T - 0.6)[2]) / 0.6 < -BRAKE_DECEL;
    v.mesh.material = isEst ? VMAT.ghost : fading ? VMAT.fades[Math.max(0, Math.min(7, Math.floor(st.fade * 8)))] : brake ? VMAT.brake : VMAT.solid;
    v.shadow.visible = !isEst && !fading;
    v.mesh.visible = true;
    if (isEst) est++; else seen++;
    if (nb < bp.count) {
      bp.setXYZ(nb, p.x, v.height + 2.2, p.z);
      const c = isEst ? C_EST : C_SEEN; bc.setXYZ(nb, c.r, c.g, c.b); nb++;
    }
  }
  beacons.geometry.setDrawRange(0, nb); bp.needsUpdate = true; bc.needsUpdate = true;
  // locator dots only when looking from far away, where the vehicles themselves are too small to see
  beacons.visible = mode === "overview" && camera.position.distanceTo(controls.target) > 160;
  return { seen, est };
}

/* ------------------------------------------------------------------ selection, path ribbon, follow camera */
const ring = new THREE.Mesh(new THREE.RingGeometry(1.5, 1.62, 48), new THREE.MeshBasicMaterial({ color: 0x8fb8ff, transparent: true, opacity: 0.85, depthWrite: false }));
ring.rotation.x = -Math.PI / 2;
let pathMesh = null;
function updatePath(T) {
  if (pathMesh) { scene.remove(pathMesh); pathMesh.geometry.dispose(); pathMesh = null; }
  if (!selected) return;
  const pts = [];
  for (let k = 0; k <= 24; k++) { const st = stateAt(selected, T + k * 0.4); if (st) pts.push(st); }
  if (pts.length < 2) return;
  const pos = [], idx = [];
  pts.forEach((st, i) => {
    const a = line.xy(st.s + selected.len, st.d - 0.3), b = line.xy(st.s + selected.len, st.d + 0.3);
    pos.push(a[0], 0.07, -a[1], b[0], 0.07, -b[1]);
    if (i) { const k = 2 * i; idx.push(k - 2, k, k - 1, k - 1, k, k + 1); }
  });
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx);
  pathMesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0x6fa3ff, transparent: true, opacity: 0.3, depthWrite: false, side: THREE.DoubleSide }));
  scene.add(pathMesh);
}
function select(v, follow = false) {
  selected = v;
  if (v) { scene.add(ring); if (follow) setMode("follow"); } else scene.remove(ring);
  updateHud(T, true); drawBoxesAll();
  if (!$("#journeys").classList.contains("hidden")) markJourney();
}
let mode = "overview", camPick = "kuril";
function setMode(m) {
  mode = m;
  $$(".modes button").forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
  $("#camera-pick").classList.toggle("hidden", m !== "camera");
  controls.enabled = m === "overview";
  if (m === "camera") cameraView(); else { camera.fov = 50; camera.updateProjectionMatrix(); }
  if (m === "overview") { controls.target.copy(selected && nowStates.get(selected) ? line.world(nowStates.get(selected).s, 0, 0) : controls.target); }
}
function cameraView() {
  const c = sceneData.cameras.find((x) => x.id === camPick);
  const r = c.recordings.find((x) => T >= x.t0 && T <= x.t1 && x.pose) || c.recordings.find((x) => x.pose);
  if (!r) return;
  const P = r.pose, th = P.pitch * Math.PI / 180, ps = P.yaw * Math.PI / 180, ph = P.roll * Math.PI / 180;
  // camera axes in the road frame (X right, Y along, Z up): surveillance/corridor/calib.py rotation()
  let z = [Math.sin(ps) * Math.cos(th), Math.cos(ps) * Math.cos(th), -Math.sin(th)];
  let x = [Math.cos(ps), -Math.sin(ps), 0];
  let y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  const cph = Math.cos(ph), sph = Math.sin(ph);
  [x, y] = [x.map((v, i) => cph * v + sph * y[i]), y.map((v, i) => -sph * x[i] + cph * v)];
  const hd = line.heading(c.s), right = [hd.dy, -hd.dx], fwd = [hd.dx, hd.dy];
  const toWorld = (v) => new THREE.Vector3(v[0] * right[0] + v[1] * fwd[0], v[2], -(v[0] * right[1] + v[1] * fwd[1]));
  const R = toWorld(x), U = toWorld(y).multiplyScalar(-1), B = toWorld(z).multiplyScalar(-1);
  camera.position.copy(line.world(c.s, P.d, P.h));
  camera.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(R, U, B));
  camera.fov = P.vfov * (P.aspect < 1 ? 1 : 1); camera.updateProjectionMatrix();
}
const chase = { pos: new THREE.Vector3(), look: new THREE.Vector3(), init: false };
function followCam() {
  const st = selected && nowStates.get(selected);
  if (!st) return;
  const h = line.heading(st.s), fwd = new THREE.Vector3(h.dx, 0, -h.dy);
  const base = line.world(st.s + selected.len / 2, st.d, 0);
  const want = base.clone().addScaledVector(fwd, -13).add(new THREE.Vector3(0, 5.5, 0));
  const look = base.clone().addScaledVector(fwd, 22).add(new THREE.Vector3(0, 0.5, 0));
  if (!chase.init) { chase.pos.copy(want); chase.look.copy(look); chase.init = true; }
  chase.pos.lerp(want, 0.12); chase.look.lerp(look, 0.15);
  camera.position.copy(chase.pos); camera.lookAt(chase.look);
}

/* ------------------------------------------------------------------ HUD */
const fmtClock = (t) => { const d = new Date(DHAKA_START + t * 1000); const p = (n) => String(n).padStart(2, "0"); return `${p((d.getUTCHours() + 6) % 24)}:${p(d.getUTCMinutes())}:${p(d.getUTCSeconds())}`; };
/* what each camera measured of one vehicle: when it came into view, its speed and its lane there. Lanes are counted
   from the left between the painted lines that camera measured, and only where it measured all of them (the road
   has four lanes each way here: five lines); otherwise the lane would be a guess. */
function sightings(v) {
  const out = [];
  for (const seg of v.segments || []) {
    if (seg.kind !== "seen" || !seg.t || seg.t.length < 2) continue;
    const cam = sceneData.cameras.find((c) => c.id === seg.camera); if (!cam) continue;
    const n = seg.t.length, t = seg.t, s = seg.s;
    const kmh = (s[n - 1] - s[0]) / Math.max(0.1, t[n - 1] - t[0]) * 3.6;
    let lane = "";
    if (seg.d && seg.d.length) {
      const d = [...seg.d].sort((a, b) => a - b)[Math.floor(seg.d.length / 2)];
      const L = [...(cam.lines_d || [])].sort((a, b) => a - b);
      if (L.length >= 5) {
        if (d < L[0]) lane = "left edge"; else if (d > L[L.length - 1]) lane = "right edge";
        else { let k = 0; while (k < L.length - 1 && d > L[k + 1]) k++; lane = `${k + 1} of ${L.length - 1}`; }
      }
    }
    out.push({ cam: seg.camera, t: t[0], kmh, lane, t0: t[0], t1: t[n - 1] });
  }
  return out;
}
function describeVehicle(v) {
  const desc = $("#hud-desc"), tbl = $("#hud-seen"), body = $("tbody", tbl);
  $("#hud-close").classList.remove("hidden");
  const rows = sightings(v);
  body.replaceChildren();
  for (const r of rows) {
    const tr = document.createElement("tr");
    for (const txt of [CAM_NAME[r.cam], fmtClock(r.t), `${Math.round(r.kmh)} km/h`, r.lane || "–"]) { const td = document.createElement("td"); td.textContent = txt; tr.append(td); }
    tr.title = `In this camera's view ${fmtClock(r.t0)}–${fmtClock(r.t1)} (${Math.round(r.t1 - r.t0)} s)${r.lane ? "" : "; lane: this camera did not measure every lane line, so no lane is given"}`;
    body.append(tr);
  }
  tbl.classList.toggle("hidden", !rows.length);
  const what = v.model && v.model.unidentified ? [v.colour, `vehicle of unsettled type (the detector said ${v.cls || "nothing"} for only part of its frames)`].filter(Boolean).join(" ")
    : [v.colour, v.cls ? v.cls.toLowerCase() : "vehicle"].filter(Boolean).join(" ");
  const parts = [`${what[0].toUpperCase()}${what.slice(1)}${v.width_m ? `, about ${v.width_m.toFixed(1)} m wide` : ""}.`];
  if (rows.length) parts.push(`Seen by ${rows.map((r) => `${CAM_NAME[r.cam]} at ${fmtClock(r.t)}`).join(", ")}.`);
  const missing = CAM_ORDER.filter((c) => !v.seen.includes(c));
  if (v.seen.length > 1) parts.push("Between cameras its position is estimated (see-through on the road).");
  if (missing.length && v.seen.length) parts.push(`Not matched at ${missing.map((c) => CAM_NAME[c]).join(" or ")}: it may have been missed, hidden behind other traffic, or turned off the road.`);
  const j = Object.values(v.journey || {}); if (j.length) parts.push(`Average ${Math.round(j.reduce((a, x) => a + x.kmh, 0) / j.length)} km/h between cameras.`);
  desc.textContent = parts.join(" "); desc.classList.remove("hidden");
}
function updateHud(T, full = false) {
  $("#clock").textContent = fmtClock(T);
  const st = selected && nowStates.get(selected);
  if (!selected) {
    $("#hud-kmh").textContent = "--";
    $("#hud-what").textContent = `${countNow.seen} seen, ${countNow.est} estimated on the road now`;
    $("#hud-plate").classList.add("hidden");
    for (const id of ["#hud-desc", "#hud-seen", "#hud-close"]) $(id).classList.add("hidden");
    $("#hud-state").textContent = "Click a vehicle, or press 'Next 3-camera vehicle'"; $("#hud-state").className = "hud-state";
    $$("#hud-route li").forEach((li) => li.classList.remove("yes", "now"));
    $("#hud-journey").replaceChildren(); $("#hud-thumbs").replaceChildren();
    return;
  }
  $("#hud-kmh").textContent = st ? Math.round(Math.max(0, st.v) * 3.6) : "--";
  if (full) describeVehicle(selected);
  if (full) {
    const what = [selected.colour, selected.cls].filter(Boolean).join(" ");
    $("#hud-what").textContent = `${what} · DV-${String(selected.id).padStart(6, "0")}`;
    const pl = $("#hud-plate"); if (selected.plate) { pl.textContent = selected.plate; pl.classList.remove("hidden"); } else pl.classList.add("hidden");
    $$("#hud-route li").forEach((li) => li.classList.toggle("yes", selected.seen.includes(li.dataset.cam)));
    const j = $("#hud-journey"); j.replaceChildren();
    for (const [k, x] of Object.entries(selected.journey || {})) {
      const [a, b] = k.split("->"); const row = document.createElement("div");
      const bb = document.createElement("b"); bb.textContent = `${CAM_NAME[a]} → ${CAM_NAME[b]}`;
      row.append(bb, ` ${x.travel_s} s for ${Math.round(x.dist_m)} m · ${x.kmh} km/h average`); j.append(row);
    }
    const th = $("#hud-thumbs"); th.replaceChildren();
    for (const cam of CAM_ORDER) {
      if (!selected.thumbs || !selected.thumbs[cam]) continue;
      const f = document.createElement("figure"), img = document.createElement("img"), cap = document.createElement("figcaption");
      img.src = fileURL(selected.thumbs[cam]); img.alt = `${CAM_NAME[cam]} camera view of this vehicle`; img.loading = "lazy";
      cap.textContent = CAM_NAME[cam]; f.append(img, cap); th.append(f);
    }
  }
  const stEl = $("#hud-state");
  if (!st) { stEl.textContent = selected.t0 > T ? "not on this stretch yet" : "has left the stretch"; stEl.className = "hud-state"; }
  else if (st.seg.kind === "seen") { stEl.textContent = `Seen now by the ${CAM_NAME[st.seg.camera]} camera`; stEl.className = "hud-state seen"; }
  else { stEl.textContent = `Estimated: between ${CAM_NAME[st.seg.from]} and ${CAM_NAME[st.seg.to]} (no camera sees this stretch)`; stEl.className = "hud-state est"; }
  $$("#hud-route li").forEach((li) => li.classList.toggle("now", !!(st && st.seg.kind === "seen" && st.seg.camera === li.dataset.cam)));
}

/* ------------------------------------------------------------------ timeline */
let T = 0, playing = false, speed = 1, duration = 1361;
function setupTimeline() {
  for (const c of sceneData.cameras) {
    const bar = $(`.cov[data-cam="${c.id}"]`);
    for (const r of c.recordings) { const i = document.createElement("i"); i.style.left = `${100 * r.t0 / duration}%`; i.style.width = `${100 * (r.t1 - r.t0) / duration}%`; i.title = `${CAM_NAME[c.id]} ${fmtClock(r.t0)}–${fmtClock(r.t1)}`; bar.append(i); }
  }
  const track = $("#track");
  const toT = (e) => { const r = track.getBoundingClientRect(); return Math.max(0, Math.min(duration, (e.clientX - r.left) / r.width * duration)); };
  let drag = false;
  track.addEventListener("pointerdown", (e) => { drag = true; track.setPointerCapture(e.pointerId); seek(toT(e)); });
  track.addEventListener("pointermove", (e) => { if (drag) seek(toT(e)); });
  track.addEventListener("pointerup", () => { drag = false; });
  track.addEventListener("keydown", (e) => { if (e.key === "ArrowRight") seek(T + 5); if (e.key === "ArrowLeft") seek(T - 5); });
  $("#play").addEventListener("click", () => setPlaying(!playing));
  $("#speed").addEventListener("change", (e) => { speed = +e.target.value; syncVideos(true); });
  document.addEventListener("keydown", (e) => { if (e.target.closest("input,select,textarea")) return; if (e.code === "Space") { e.preventDefault(); setPlaying(!playing); } });
}
function seek(t) { T = Math.max(0, Math.min(duration, t)); chase.init = false; syncVideos(true); }
function setPlaying(p) { playing = p; $("#play").innerHTML = p ? "&#10074;&#10074;" : "&#9654;"; $("#play").setAttribute("aria-label", p ? "Pause" : "Play"); syncVideos(true); }

/* ------------------------------------------------------------------ the real videos, in step */
const vids = {};
const boxCache = new Map();
async function boxesFor(stem) {
  if (!boxCache.has(stem)) boxCache.set(stem, getJSON(`boxes/${stem}.json`).catch(() => ({})));
  return boxCache.get(stem);
}
function setupVideos() {
  for (const cam of CAM_ORDER) {
    const el = $(`.vid[data-cam="${cam}"]`);
    vids[cam] = { el, video: $("video", el), canvas: $("canvas", el), rec: null, boxes: null };
    vids[cam].canvas.addEventListener("click", (e) => pickInVideo(cam, e));
  }
  $("#btn-videos").addEventListener("click", () => { togglePanel("videos"); syncVideos(true); });
}
function recAt(cam, t) { const c = sceneData.cameras.find((x) => x.id === cam); return c && c.recordings.find((r) => r.video && t >= r.t0 && t <= r.t1); }
function videoTime(rec, t) {
  const v = rec.video; const span = Math.max(1e-6, v.t_last - v.t_first);
  return Math.max(0, (t - v.t_first) * ((v.frames - 1) / v.fps) / span);
}
async function syncVideos(hard = false) {
  if ($("#videos").classList.contains("hidden")) { for (const k in vids) vids[k].video.pause(); return; }
  for (const cam of CAM_ORDER) {
    const V = vids[cam], rec = recAt(cam, T);
    V.el.classList.toggle("off", !rec);
    if (!rec) { V.video.pause(); V.rec = null; continue; }
    if (V.rec !== rec) { V.rec = rec; V.video.src = fileURL(rec.video.file); V.boxes = null; boxesFor(rec.stem).then((b) => { if (V.rec === rec) V.boxes = b; }); hard = true; }
    $(".vid-label span", V.el).textContent = rec.stem;
    const want = videoTime(rec, T);
    if (hard || Math.abs(V.video.currentTime - want) > 0.35) { try { V.video.currentTime = want; } catch (e) { /* not loaded yet */ } }
    V.video.playbackRate = Math.min(4, speed);
    if (playing && speed <= 4) { if (V.video.paused) V.video.play().catch(() => {}); } else V.video.pause();
  }
}
function frameOf(rec, vt) { return rec.video.f0 + rec.video.step * Math.round(vt * rec.video.fps); }
function boxAt(entry, f) {
  const fs = entry.f; let lo = 0, hi = fs.length - 1;
  if (f < fs[0] - 4 || f > fs[hi] + 4) return null;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (fs[m] <= f) lo = m; else hi = m; }
  const k = Math.abs(fs[lo] - f) <= Math.abs(fs[hi] - f) ? lo : hi;
  return Math.abs(fs[k] - f) <= 6 ? entry.b[k] : null;
}
function drawBoxes(cam) {
  const V = vids[cam]; if (!V || !V.rec || !V.boxes) return;
  const cv = V.canvas, r = cv.getBoundingClientRect();
  if (cv.width !== Math.round(r.width) || cv.height !== Math.round(r.height)) { cv.width = Math.round(r.width); cv.height = Math.round(r.height); }
  const ctx = cv.getContext("2d"); ctx.clearRect(0, 0, cv.width, cv.height);
  const vw = V.video.videoWidth || V.rec.video.size[0], vh = V.video.videoHeight || V.rec.video.size[1];
  const k = Math.min(cv.width / vw, cv.height / vh), ox = (cv.width - vw * k) / 2, oy = (cv.height - vh * k) / 2;
  const f = frameOf(V.rec, V.video.currentTime), sc = V.rec.video.scale * k;
  for (const [gid, entry] of Object.entries(V.boxes)) {
    const b = boxAt(entry, f); if (!b) continue;
    const isSel = selected && String(selected.id) === gid;
    ctx.strokeStyle = isSel ? "#3e8cff" : "rgba(255,255,255,0.35)"; ctx.lineWidth = isSel ? 3 : 1;
    ctx.strokeRect(ox + b[0] * sc, oy + b[1] * sc, (b[2] - b[0]) * sc, (b[3] - b[1]) * sc);
    if (isSel) { ctx.fillStyle = "#3e8cff"; ctx.font = "600 11px system-ui"; ctx.fillText(`DV-${String(gid).padStart(6, "0")}`, ox + b[0] * sc, oy + b[1] * sc - 4); }
  }
}
function drawBoxesAll() { for (const cam of CAM_ORDER) drawBoxes(cam); }
function pickInVideo(cam, e) {
  const V = vids[cam]; if (!V.rec || !V.boxes) return;
  const r = V.canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const vw = V.video.videoWidth || V.rec.video.size[0], vh = V.video.videoHeight || V.rec.video.size[1];
  const k = Math.min(r.width / vw, r.height / vh), ox = (r.width - vw * k) / 2, oy = (r.height - vh * k) / 2, sc = V.rec.video.scale * k;
  const f = frameOf(V.rec, V.video.currentTime);
  let best = null;
  for (const [gid, entry] of Object.entries(V.boxes)) {
    const b = boxAt(entry, f); if (!b) continue;
    if (x >= ox + b[0] * sc && x <= ox + b[2] * sc && y >= oy + b[1] * sc && y <= oy + b[3] * sc) { const area = (b[2] - b[0]) * (b[3] - b[1]); if (!best || area < best.area) best = { gid, area }; }
  }
  if (best) select(vehicles.find((v) => String(v.id) === best.gid), true);
}

/* ------------------------------------------------------------------ stats panel */
function svgEl(n, a, p) { const e = document.createElementNS("http://www.w3.org/2000/svg", n); for (const k in a) e.setAttribute(k, a[k]); if (p) p.append(e); return e; }
function histogram(values, bins, lo, hi, w = 380, h = 90, colour = "#3e8cff", unit = "") {
  const svg = svgEl("svg", { width: w, height: h + 16, viewBox: `0 0 ${w} ${h + 16}`, role: "img" });
  const cnt = new Array(bins).fill(0);
  for (const v of values) { const i = Math.floor((v - lo) / (hi - lo) * bins); if (i >= 0 && i < bins) cnt[i]++; }
  const mx = Math.max(1, ...cnt), bw = w / bins;
  cnt.forEach((c, i) => { const bh = c / mx * h; const r = svgEl("rect", { x: i * bw + 1, y: h - bh, width: bw - 2, height: bh, fill: colour, rx: 2 }, svg); svgEl("title", {}, r).textContent = `${(lo + i * (hi - lo) / bins).toFixed(0)}–${(lo + (i + 1) * (hi - lo) / bins).toFixed(0)}${unit}: ${c}`; });
  svgEl("text", { x: 0, y: h + 13 }, svg).textContent = `${lo}${unit}`;
  svgEl("text", { x: w, y: h + 13, "text-anchor": "end" }, svg).textContent = `${hi}${unit}`;
  return svg;
}
function renderStats() {
  const body = $("#stats-body"); body.replaceChildren();
  if (!stats) { body.textContent = "No statistics yet."; return; }
  const m = stats.matching, sb = m.seen_by || {};
  const p = document.createElement("p"); p.className = "note";
  p.textContent = `${m.vehicles} vehicles on this carriageway; seen by one camera ${sb["1"] || 0}, two ${sb["2"] || 0}, all three ${sb["3"] || 0}. Times are from the shared clock; distances along the road between where one camera last saw a vehicle and where the next first saw it.`;
  body.append(p);
  for (const [k, j] of Object.entries(stats.journeys || {})) {
    const [a, b] = k.split("->");
    const box = document.createElement("div"); box.className = "chart";
    const h = document.createElement("h3"); h.textContent = `${CAM_NAME[a]} → ${CAM_NAME[b]} · ${j.n} vehicles`; box.append(h);
    const kv = document.createElement("div"); kv.className = "kv";
    const row = (k1, v1) => { const x = document.createElement("span"); x.textContent = k1; const y = document.createElement("b"); y.textContent = v1; kv.append(x, y); };
    row("travel time", `${j.travel_s.median} s (most between ${j.travel_s.p15} and ${j.travel_s.p85} s)`);
    row("average speed", `${j.kmh.median} km/h (${j.kmh.p15}–${j.kmh.p85})`);
    row("by class", Object.entries(j.by_class).map(([c, v]) => `${c} ${v}`).join(" · "));
    box.append(kv, histogram(j.samples.map((x) => x[1]), 16, 0, 80, 380, 70, "#3ddc97", " km/h"));
    body.append(box);
  }
  for (const cam of CAM_ORDER) {
    const per = (stats.per_minute || {})[cam]; if (!per) continue;
    const box = document.createElement("div"); box.className = "chart";
    const h = document.createElement("h3"); h.textContent = `${CAM_NAME[cam]}: vehicles per minute`; box.append(h);
    const mins = Object.keys(per).map(Number).sort((a, b) => a - b);
    const tot = mins.map((mm) => Object.values(per[mm]).reduce((a, b) => a + b, 0));
    const w = 380, hh = 60, svg = svgEl("svg", { width: w, height: hh + 14, viewBox: `0 0 ${w} ${hh + 14}`, role: "img" });
    const mx = Math.max(1, ...tot), lo = 0, hi = Math.ceil(duration / 60), bw = w / hi;
    mins.forEach((mm, i) => { const bh = tot[i] / mx * hh; const r = svgEl("rect", { x: mm * bw + 1, y: hh - bh, width: bw - 2, height: bh, fill: "#" + CAM_COLOUR[cam].toString(16).padStart(6, "0"), rx: 1 }, svg); svgEl("title", {}, r).textContent = `${fmtClock(mm * 60).slice(0, 5)}: ${tot[i]} (${Object.entries(per[mm]).map(([c, n]) => `${c} ${n}`).join(", ")})`; });
    svgEl("text", { x: 0, y: hh + 12 }, svg).textContent = fmtClock(0).slice(0, 5);
    svgEl("text", { x: w, y: hh + 12, "text-anchor": "end" }, svg).textContent = fmtClock(duration).slice(0, 5);
    box.append(svg); body.append(box);
  }
}

/* ------------------------------------------------------------------ Google 3D (Map Tiles API, streamed, never stored)
 * Google's terms: the tiles may not be pre-fetched, stored or used offline, and nothing may be traced or modelled from
 * them; our own objects may be drawn over them, and the Google logo plus the tiles' credits must be on screen. So this
 * view loads the photorealistic tiles live (one billed root request per session of up to 3 hours), hides every
 * OpenStreetMap layer, and keeps only what the cameras measured: vehicles, camera markers, view footprints. */
const GOOGLE = { on: false, tiles: null, group: null, alignedAt: 0, alignTries: 0, failed: false };
const D2R = Math.PI / 180;
async function googleKey() {
  try {
    if (DATA.startsWith("/api/")) { const j = await getJSON("../map/config"); return j.google_browser_key || null; }
    const j = await getJSON("google.json"); return j.key || null;
  } catch (e) { return null; }
}
async function setGoogle(on) {
  if (on && !GOOGLE.tiles) {
    const key = await googleKey();
    if (!key) { toast("No Google key is set up for this page (the camera map's browser key on the website; mapAPI on the laptop)."); return; }
    try {
      const { TilesRenderer } = await import("3d-tiles-renderer/three");
      const { ReorientationPlugin, GLTFExtensionsPlugin } = await import("3d-tiles-renderer/three/plugins");
      const { GoogleCloudAuthPlugin } = await import("3d-tiles-renderer/core/plugins");
      const { DRACOLoader } = await import("three/addons/loaders/DRACOLoader.js");
      const tiles = new TilesRenderer();
      tiles.registerPlugin(new GoogleCloudAuthPlugin({ apiToken: key, autoRefreshToken: true,
        logoUrl: "https://maps.gstatic.com/mapfiles/api-3/images/google_white5_hdpi.png" }));
      tiles.registerPlugin(new GLTFExtensionsPlugin({ dracoLoader: new DRACOLoader().setDecoderPath("/static/vendor/three-r170/addons/libs/draco/gltf/") }));
      // the scene's origin (surveillance/corridor/osm.py ORIGIN) becomes three.js (0, 0, 0), up +Y; the ground height
      // is then measured on the tiles (alignGround), not assumed
      tiles.registerPlugin(new ReorientationPlugin({ lat: sceneData.origin.lat * D2R, lon: sceneData.origin.lon * D2R, height: 0, recenter: true }));
      tiles.setCamera(camera); tiles.setResolutionFromRenderer(camera, renderer);
      tiles.addEventListener("load-error", (e) => {
        if (GOOGLE.failed) return; GOOGLE.failed = true;
        const msg = String((e && (e.error && e.error.message)) || e.message || "").slice(0, 140);
        toast(`Google 3D could not load${msg ? ": " + msg : ""}. Is billing and the Map Tiles API enabled for this key?`, 9000);
      });
      // ReorientationPlugin leaves X facing WEST and Z facing NORTH; this scene has X east and Z south (Z = -north):
      // half a turn about the vertical axis maps one onto the other (x -> -x, z -> -z)
      GOOGLE.group = new THREE.Group(); GOOGLE.group.rotation.y = Math.PI; GOOGLE.group.add(tiles.group); scene.add(GOOGLE.group);
      GOOGLE.tiles = tiles;
    } catch (e) { toast(`Google 3D failed to start: ${e.message}`); return; }
  }
  GOOGLE.on = on && !!GOOGLE.tiles;
  if (GOOGLE.group) GOOGLE.group.visible = GOOGLE.on;
  if (world) world.visible = !GOOGLE.on;
  document.body.classList.toggle("google", GOOGLE.on);
  $("#gattrib").classList.toggle("hidden", !GOOGLE.on);
  $("#btn-google").classList.toggle("on", GOOGLE.on);
  setTheme(document.body.classList.contains("day"));
  if (GOOGLE.on) { GOOGLE.alignTries = 0; GOOGLE.alignedAt = 0; }
}
/* the road surface in Google's mesh: rays straight down onto the carriageway at a few places along the stretch; the
   tiles are moved so that surface is at height 0, where our vehicles drive. Repeated while finer tiles arrive. */
const downRay = new THREE.Raycaster();
function alignGround() {
  if (!GOOGLE.tiles || GOOGLE.alignTries > 12) return;
  GOOGLE.alignTries++;
  const hs = [];
  const target = selected && nowStates.get(selected) ? nowStates.get(selected).s : (sceneData.cameras.find((c) => c.id === "shewra") || sceneData.cameras[0]).s;
  for (const ds of [-60, -30, 0, 30, 60]) {
    const p = line.world(target + ds, -1.75, 400);
    downRay.set(p, new THREE.Vector3(0, -1, 0)); downRay.far = 900;
    const hit = downRay.intersectObject(GOOGLE.tiles.group, true)[0];
    if (hit) hs.push(hit.point.y - GOOGLE.group.position.y);
  }
  if (hs.length >= 3) { hs.sort((a, b) => a - b); GOOGLE.group.position.y = -hs[Math.floor(hs.length / 2)]; GOOGLE.alignedAt = performance.now(); }
}
function updateGoogleCredits() {
  if (!GOOGLE.tiles) return;
  const parts = [];
  for (const a of GOOGLE.tiles.getAttributions ? GOOGLE.tiles.getAttributions() : []) if (a.type === "string" && a.value) parts.push(a.value);
  $("#gattrib-text").textContent = `3D scene: Google Maps${parts.length ? " · " + parts.join("; ") : ""} · vehicles and camera markers: our three footbridge cameras`;
}

/* ------------------------------------------------------------------ main */
let countNow = { seen: 0, est: 0 };
async function main() {
  scene = new THREE.Scene();
  renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: PARAMS.has("shot") });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
  renderer.setSize(window.innerWidth, window.innerHeight);
  $("#stage").append(renderer.domElement);
  camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.3, 8000);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.49;
  if (!WHOLE_CITY) { controls.maxDistance = 320; controls.minDistance = 6; }
  setupControls();
  setTheme(PARAMS.get("theme") === "day");
  if (DATA.startsWith("/api/") && window.AuthGate) {     // on the website: the data is for signed-in staff only
    const me = await window.AuthGate.ready;
    if (!me.signed_in) {
      const box = $("#loading"); box.textContent = "";
      window.AuthGate.prompt(box, "Sign in as traffic police or staff to see the corridor: the vehicles the three cameras saw, their journeys and number plates.");
      return;
    }
    if (me.role === "driver") { location.href = "/portal"; return; }
  }
  try {
    loadStep("scene", "Road and cameras");
    sceneData = await getJSONLoading("scene.json", "scene");
  } catch (e) {
    $("#loading").textContent = `Could not load the corridor (${e.message}).`; return;
  }
  duration = sceneData.duration || duration;
  corridorOnly(sceneData);
  world = buildWorld(sceneData);
  themeWorld(document.body.classList.contains("day"));
  loadStep("vehicles", "Vehicles");
  try { vehicles = prepVehicles((await getJSONLoading("vehicles.json", "vehicles")).vehicles); } catch (e) { toast(`No vehicles: ${e.message}`); }
  makeBeacons(Math.max(1, vehicles.length));
  loadStep("stats", "Statistics");
  try { stats = await getJSONLoading("stats.json", "stats"); } catch (e) { stats = null; }
  loadStep("build", `${vehicles.length.toLocaleString("en")} vehicles`);
  await new Promise((r) => requestAnimationFrame(() => r()));     // let the card show the last step before the busy part
  setupTimeline(); setupVideos(); renderStats(); setupMinimap();
  // start: the first moment all three cameras record, looking down on Shewra (or on ?focus=<camera>: the landing
  // map opens the 3D at the camera that was tapped)
  const first3 = vehicles.find((v) => v.seen.length === 3);
  T = +(PARAMS.get("t") || (first3 ? first3.t0 : 140));
  const mid = sceneData.cameras.find((c) => c.id === (PARAMS.get("focus") || "shewra")) || sceneData.cameras[0];
  const c0 = line.world(mid.s + 30, 0, 0);
  camera.position.copy(line.world(mid.s - 110, -18, 42)); controls.target.copy(c0); controls.update();
  $$(".modes button").forEach((b) => b.addEventListener("click", () => { if (b.dataset.mode === "follow" && !selected) { nextMatched(); return; } setMode(b.dataset.mode); }));
  $("#camera-pick").addEventListener("change", (e) => { camPick = e.target.value; cameraView(); });
  $("#btn-stats").addEventListener("click", () => { togglePanel("stats"); syncVideos(); });
  $("#btn-journeys").addEventListener("click", () => { togglePanel("journeys"); syncVideos(); });
  setupJourneys();
  $("#btn-theme").addEventListener("click", () => setTheme(!document.body.classList.contains("day")));
  // colour on: each vehicle in the colour its cameras measured; off: one grey for all, lamps still lit (as Tesla shows traffic)
  const setColour = (on, keep = true) => {
    setVehicleColour(on); $("#btn-colour").classList.toggle("on", on);
    if (keep) try { localStorage.setItem("corridor.colour", on ? "on" : "off"); } catch (e) { /* private mode */ }
  };
  let colourPref = null; try { colourPref = localStorage.getItem("corridor.colour"); } catch (e) { /* private mode */ }
  setColour(PARAMS.has("mono") ? false : colourPref !== "off", false);
  $("#btn-colour").addEventListener("click", () => setColour(!$("#btn-colour").classList.contains("on")));
  $("#btn-google").addEventListener("click", () => setGoogle(!GOOGLE.on));
  $("#next-matched").addEventListener("click", nextMatched);
  $("#hud-close").addEventListener("click", () => select(null));
  $("#btn-keys").addEventListener("click", () => toggleKeysHelp());
  if (PARAMS.has("debug")) window.__corr = { controls, camera, line, get mode() { return mode; } };   // for automated checks
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  renderer.domElement.addEventListener("click", (e) => {
    if (dragged(e)) return;                       // the end of a pan or a turn, not a click on a vehicle
    ndc.set(e.clientX / window.innerWidth * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hits = ray.intersectObjects(vehicles.filter((v) => v.mesh && v.mesh.visible).map((v) => v.mesh), false);
    if (hits.length) select(hits[0].object.userData.vehicle); else if (!e.shiftKey) select(null);
  });
  window.addEventListener("resize", () => { renderer.setSize(window.innerWidth, window.innerHeight); camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix(); if (mode === "camera") cameraView(); });
  if (PARAMS.get("select")) { const v = vehicles.find((x) => String(x.id) === PARAMS.get("select")); if (v) select(v); }
  // ?vehicle=<id>: ride with that vehicle (Passed vehicles links here); ?panel=journeys opens the list
  if (PARAMS.get("vehicle")) {
    const v = vehicles.find((x) => String(x.id) === PARAMS.get("vehicle"));
    if (v) ride(v, false); else toast(`No vehicle DV-${String(PARAMS.get("vehicle")).padStart(6, "0")} in this corridor.`);
  }
  if (PARAMS.get("panel") === "journeys") togglePanel("journeys", true);
  if (PARAMS.get("mode")) { camPick = PARAMS.get("cam") || camPick; $("#camera-pick").value = camPick; setMode(PARAMS.get("mode")); }
  if (PARAMS.has("videos")) $("#videos").classList.remove("hidden");
  if (PARAMS.has("clean")) document.body.classList.add("clean");      // no panels: for comparing with the real video
  if (PARAMS.has("w") && PARAMS.has("h") && !PARAMS.has("render")) {
    const w = +PARAMS.get("w"), h = +PARAMS.get("h");
    renderer.setPixelRatio(1); renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
    if (mode === "camera") cameraView();
  }
  if (PARAMS.has("stats")) $("#stats").classList.remove("hidden");
  if (PARAMS.has("google")) setGoogle(true);
  // the loading card stays up until the first frame is on screen: that frame compiles every shader and can take seconds
  let firstFrame = true;
  let last = performance.now(), hudTick = 0;
  const loop = (now) => {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (playing) { T += dt * speed; if (T >= duration) { T = duration; setPlaying(false); } }
    countNow = placeVehicles(T); updateRoadPhotos(T);
    if (selected) { const st = nowStates.get(selected); ring.visible = !!st; if (st) ring.position.copy(line.world(st.s + selected.len / 2, st.d, 0.08)); }
    if (mode === "follow") followCam(); else if (mode === "camera") { /* fixed */ } else { controls.update(); clampView(); }
    if (GOOGLE.on && GOOGLE.tiles) {
      camera.updateMatrixWorld(); GOOGLE.tiles.update();
      if ((GOOGLE.tick = (GOOGLE.tick || 0) + dt) > 1.5) { GOOGLE.tick = 0; alignGround(); updateGoogleCredits(); }
    }
    if ((hudTick += dt) > 0.15) { hudTick = 0; updateHud(T); updatePath(T); drawMinimap(); $("#head").style.left = `${100 * T / duration}%`; if (!$("#videos").classList.contains("hidden")) { syncVideos(); drawBoxesAll(); } }
    renderer.render(scene, camera);
    if (firstFrame) { firstFrame = false; $("#loading").classList.add("hidden"); }
    requestAnimationFrame(loop);
  };
  updateHud(T, true); syncVideos(true);
  window.__corridorReady = true;
  if (PARAMS.has("render")) {
    document.body.classList.add("clean");
    const w = +(PARAMS.get("w") || window.innerWidth), h = +(PARAMS.get("h") || window.innerHeight);
    renderer.setPixelRatio(1); renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
    if (mode === "camera") cameraView();
    $("#loading").classList.add("hidden");
    await renderClip(); return;
  }
  requestAnimationFrame(loop);
}

/* ------------------------------------------------------------------ Google-Maps-style handling of the 3D view
   Mouse: drag pans over the ground, Ctrl/Shift/Cmd-drag or right-drag turns and tilts, the wheel zooms toward the
   pointer, double-click zooms in on that spot. Touch: one finger pans, two fingers zoom and turn.
   Keys: arrows pan, Shift+arrows turn (left/right) and tilt (up/down), + and - zoom, Page Up/Down and Home/End pan
   further, N faces north and U looks straight down (Google Earth's), ? lists them. Space still plays and pauses.
   Any of these while following a vehicle or looking through a camera continues from that view in Overview. */
const down = { x: 0, y: 0 };
const dragged = (e) => Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5;
function groundAt(nx, ny) {                       // where the screen point (normalised -1..1) meets the road plane
  const r = new THREE.Raycaster(); r.setFromCamera(new THREE.Vector2(nx, ny), camera);
  const t = -r.ray.origin.y / r.ray.direction.y;
  if (t > 0 && t < 1500) return r.ray.at(t, new THREE.Vector3());
  const d = new THREE.Vector3(); camera.getWorldDirection(d); d.y = 0; d.normalize();
  return camera.position.clone().addScaledVector(d, 60).setY(0);
}
function toOverviewHere() {                       // keep the current picture, orbit around what is in its middle
  if (mode === "overview") return;
  const pos = camera.position.clone(), g = groundAt(0, 0);
  setMode("overview");
  camera.position.copy(pos); controls.target.copy(g); camera.lookAt(g); controls.update();
}
function setupControls() {
  controls.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };
  controls.touches = { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_ROTATE };
  controls.screenSpacePanning = false;            // a drag slides over the ground, as on a map
  controls.zoomToCursor = true;
  controls.zoomSpeed = 1.1; controls.rotateSpeed = 0.6;
  const el = renderer.domElement;
  // capture phase: runs before OrbitControls' own listener, so a drag or wheel in Follow / Camera starts at once
  el.addEventListener("pointerdown", (e) => {
    down.x = e.clientX; down.y = e.clientY;
    if (mode === "overview") return;
    const r = el.getBoundingClientRect(), n = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    const ray = new THREE.Raycaster(); ray.setFromCamera(n, camera);
    if (ray.intersectObjects(vehicles.filter((v) => v.mesh && v.mesh.visible).map((v) => v.mesh), false).length) return;   // a click on a vehicle
    toOverviewHere();
  }, { capture: true });
  el.addEventListener("wheel", () => toOverviewHere(), { capture: true, passive: true });
  el.addEventListener("dblclick", (e) => {
    toOverviewHere();
    controls._updateZoomParameters(e.clientX, e.clientY);
    controls._dollyIn(0.5); controls.update();
  });
  window.addEventListener("keydown", onNavKey);
}
const NAV_KEYS = new Set(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "+", "=", "-", "_", "PageUp", "PageDown", "Home", "End", "n", "N", "u", "U"]);
function onNavKey(e) {
  if (e.target.closest && e.target.closest("input, select, textarea, [contenteditable]")) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;                 // the browser's own shortcuts (Ctrl + / - zoom the page)
  if (e.key === "?") { e.preventDefault(); toggleKeysHelp(); return; }
  if (e.key === "Escape") { toggleKeysHelp(false); return; }
  if (e.target.closest && e.target.closest("#track, #minimap")) return;   // the timeline and the map have their own keys
  if (!NAV_KEYS.has(e.key)) return;
  e.preventDefault();
  toOverviewHere();
  const el = renderer.domElement, H = el.clientHeight, W = el.clientWidth, r = el.getBoundingClientRect();
  const step = 45, turn = 0.07;
  switch (e.key) {
    case "ArrowUp": if (e.shiftKey) controls._rotateUp(turn); else controls._pan(0, step); break;
    case "ArrowDown": if (e.shiftKey) controls._rotateUp(-turn); else controls._pan(0, -step); break;
    case "ArrowLeft": if (e.shiftKey) controls._rotateLeft(turn); else controls._pan(step, 0); break;
    case "ArrowRight": if (e.shiftKey) controls._rotateLeft(-turn); else controls._pan(-step, 0); break;
    case "PageUp": controls._pan(0, 0.75 * H); break;
    case "PageDown": controls._pan(0, -0.75 * H); break;
    case "Home": controls._pan(0.75 * W, 0); break;
    case "End": controls._pan(-0.75 * W, 0); break;
    case "+": case "=": controls._updateZoomParameters(r.left + W / 2, r.top + H / 2); controls._dollyIn(0.8); break;
    case "-": case "_": controls._updateZoomParameters(r.left + W / 2, r.top + H / 2); controls._dollyOut(0.8); break;
    case "n": case "N": {                          // north up: the camera moves to the south of what it looks at
      const off = camera.position.clone().sub(controls.target), h = Math.hypot(off.x, off.z);
      camera.position.set(controls.target.x, controls.target.y + off.y, controls.target.z + h); break;
    }
    case "u": case "U": {                          // straight down (as far as the tilt limit allows)
      const dist = camera.position.distanceTo(controls.target), a = new THREE.Vector3(camera.position.x - controls.target.x, 0, camera.position.z - controls.target.z).normalize();
      camera.position.copy(controls.target).addScaledVector(a, dist * 0.02).add(new THREE.Vector3(0, dist, 0)); break;
    }
  }
  controls.update();
}
function toggleKeysHelp(show) {
  const box = $("#keys-help"); if (!box) return;
  box.classList.toggle("hidden", show === undefined ? !box.classList.contains("hidden") : !show);
}

/* ------------------------------------------------------------------ minimap: the real map, zoomable, with a pin
   OpenStreetMap under the stretch, the band the 3D view may move in, the cameras and what they see, the vehicles,
   and a pin for where the 3D view is looking (with a cone for which way). Drag the pin, or click the map, to move the
   3D view there; zoom and pan the map like any web map. Falls back to the drawn minimap when Leaflet cannot load. */
const R_EARTH = 6371008.8;                         // surveillance/corridor/osm.py, same projection
const KM = () => Math.PI / 180 * R_EARTH;
function toLatLon(x, y) { const o = sceneData.origin; return [o.lat + y / KM(), o.lon + x / (KM() * Math.cos(o.lat * Math.PI / 180))]; }
function toXY(lat, lon) { const o = sceneData.origin; return [(lon - o.lon) * KM() * Math.cos(o.lat * Math.PI / 180), (lat - o.lat) * KM()]; }
const LM = { map: null, pin: null, cone: null, dots: new Map(), userAt: 0, dragging: false, box: null };
let leafletReady = null;
function loadLeaflet() {
  if (window.L) return Promise.resolve();
  const tag = (name, attrs) => new Promise((resolve, reject) => {
    const n = document.createElement(name); Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    n.onload = resolve; n.onerror = () => reject(new Error("Leaflet did not load")); document.head.append(n);
  });
  leafletReady = leafletReady || Promise.all([
    tag("link", { rel: "stylesheet", href: "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css", integrity: "sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=", crossorigin: "anonymous" }),
    tag("script", { src: "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js", integrity: "sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=", crossorigin: "anonymous" }),
  ]);
  return leafletReady;
}
const hexCol = (n) => "#" + n.toString(16).padStart(6, "0");
async function setupMinimap() {
  if (PARAMS.has("clean") || PARAMS.has("render")) return;
  const box = document.createElement("div"); box.id = "minimap";
  box.setAttribute("role", "application"); box.setAttribute("aria-label", "Map of the stretch: drag the pin or click to move the 3D view; scroll to zoom");
  document.body.append(box); LM.box = box;
  try { await loadLeaflet(); } catch (e) { box.remove(); setupCanvasMinimap(); return; }
  const map = L.map(box, { zoomControl: false, attributionControl: false, preferCanvas: true, zoomSnap: 0.25, zoomDelta: 0.5,
                           wheelPxPerZoomLevel: 120, minZoom: 13, maxZoom: 19, inertia: true });
  LM.map = map;
  L.control.zoom({ position: "topright" }).addTo(map);
  map.getPane("tilePane").classList.add("mm-tiles");
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, keepBuffer: 3 }).addTo(map);
  const ll = (s, d) => toLatLon(...line.xy(s, d));
  // where the 3D view may go (WHOLE_CITY: no limit drawn)
  if (CORR.s1) {
    const left = [], right = [];
    for (let s = CORR.s0; s <= CORR.s1; s += 10) { left.push(ll(s, -CORR.move)); right.push(ll(s, CORR.move)); }
    L.polygon(left.concat(right.reverse()), { color: "#3e8cff", weight: 1, dashArray: "4 5", fillOpacity: 0.05, interactive: false }).addTo(map);
  }
  const road = []; for (let s = S0; s <= S1; s += 10) road.push(ll(s, 0));
  L.polyline(road, { color: "#3e8cff", weight: 3, opacity: 0.35, interactive: false }).addTo(map);
  for (const c of sceneData.cameras) {
    const fp = (c.recordings.find((r) => r.footprint && r.footprint.length > 2) || {}).footprint;
    if (fp) L.polygon(fp.map(([s, d]) => ll(s, d)), { color: hexCol(CAM_COLOUR[c.id]), weight: 1, fillOpacity: 0.3, interactive: false }).addTo(map);
    const pose = (c.recordings.find((r) => r.pose) || {}).pose || { d: 0 };
    L.circleMarker(ll(c.s, pose.d), { radius: 5, color: "#fff", weight: 2, fillColor: hexCol(CAM_COLOUR[c.id]), fillOpacity: 1 })
      .bindTooltip(CAM_NAME[c.id], { permanent: true, direction: "right", className: "mm-label", offset: [6, 0] }).addTo(map);
  }
  LM.cone = L.polygon([[0, 0]], { color: "#3e8cff", weight: 0, fillOpacity: 0.16, interactive: false }).addTo(map);
  const pinIcon = L.divIcon({ className: "mm-pin", iconSize: [26, 36], iconAnchor: [13, 34],
    html: '<svg viewBox="0 0 26 36" width="26" height="36" aria-hidden="true"><path d="M13 35C13 35 2 21.5 2 13a11 11 0 0 1 22 0c0 8.5-11 22-11 22z" fill="#3e8cff" stroke="#fff" stroke-width="2"/><circle cx="13" cy="13" r="4.2" fill="#fff"/></svg>' });
  LM.pin = L.marker(ll((S0 + S1) / 2, 0), { draggable: true, icon: pinIcon, keyboard: true, zIndexOffset: 1000,
                                             title: "Where the 3D view looks: drag to move it", autoPan: true }).addTo(map);
  LM.pin.on("dragstart", () => { LM.dragging = true; });
  LM.pin.on("drag", (e) => lookAtLatLng(e.latlng));
  LM.pin.on("dragend", () => { LM.dragging = false; drawMapMinimap(); });
  map.on("click", (e) => { lookAtLatLng(e.latlng); drawMapMinimap(); });
  for (const ev of ["pointerdown", "wheel", "touchstart"]) box.addEventListener(ev, () => { LM.userAt = performance.now(); }, { passive: true });
  // a button to make the map bigger or smaller
  const Big = L.Control.extend({ options: { position: "topleft" }, onAdd() {
    const b = L.DomUtil.create("button", "mm-size"); b.type = "button"; b.title = "Bigger map"; b.setAttribute("aria-label", "Bigger map"); b.textContent = "⤢";
    L.DomEvent.disableClickPropagation(b);
    b.onclick = () => { const big = box.classList.toggle("big"); b.title = big ? "Smaller map" : "Bigger map"; b.setAttribute("aria-label", b.title); setTimeout(() => map.invalidateSize(), 220); };
    return b; } });
  new Big().addTo(map);
  map.fitBounds(L.latLngBounds(road), { padding: [12, 12] });
  drawMapMinimap();
}
function lookAtLatLng(latlng) {
  const [x, y] = toXY(latlng.lat, latlng.lng);
  toOverviewHere();
  const off = camera.position.clone().sub(controls.target);
  controls.target.set(x, 0, -y); camera.position.copy(controls.target).add(off);
  clampView(); controls.update();
}
function drawMapMinimap() {
  const map = LM.map; if (!map) return;
  // the pin: what the view looks at (overview), the followed vehicle, or the camera's own spot
  let tgt = controls.target;
  if (mode === "follow" && selected && nowStates.get(selected)) { const st = nowStates.get(selected); tgt = line.world(st.s, st.d, 0); }
  else if (mode === "camera") tgt = groundAt(0, 0);
  const pinLL = toLatLon(tgt.x, -tgt.z);
  if (!LM.dragging) LM.pin.setLatLng(pinLL);
  // the cone: from the camera's spot on the ground, the way it faces, as wide as the picture
  const dir = new THREE.Vector3(); camera.getWorldDirection(dir);
  const yaw = Math.atan2(dir.x, -dir.z), half = Math.atan(Math.tan(camera.fov * Math.PI / 360) * camera.aspect);
  const len = Math.max(40, Math.min(450, camera.position.distanceTo(tgt) * 1.5));
  const ax = camera.position.x, ay = -camera.position.z, pts = [toLatLon(ax, ay)];
  for (let k = -6; k <= 6; k++) { const a = yaw + half * k / 6; pts.push(toLatLon(ax + Math.sin(a) * len, ay + Math.cos(a) * len)); }
  LM.cone.setLatLngs(pts);
  // vehicles
  const seen = new Set();
  for (const [v, st] of nowStates) {
    seen.add(v);
    const p = toLatLon(...line.xy(st.s, st.d));
    const col = v === selected ? "#3e8cff" : st.seg.kind === "estimated" ? "#d6b36e" : "#3fb985";
    let m = LM.dots.get(v);
    if (!m) { m = L.circleMarker(p, { radius: 3, weight: 0, fillOpacity: 0.95, interactive: false }).addTo(map); LM.dots.set(v, m); }
    m.setLatLng(p); m.setStyle({ fillColor: col, radius: v === selected ? 5 : 3 });
  }
  for (const [v, m] of LM.dots) if (!seen.has(v)) { m.remove(); LM.dots.delete(v); }
  // keep the pin in sight, unless the user is looking around the map
  if (!LM.dragging && performance.now() - LM.userAt > 4000 && !map.getBounds().pad(-0.2).contains(pinLL)) map.panTo(pinLL, { animate: true });
}

/* ------------------------------------------------------------------ minimap (north up, the stretch fitted in) */
const MM = { cv: null, ctx: null, box: null, k: 1, dpr: 1, path: [] };
function setupCanvasMinimap() {
  const cv = document.createElement("canvas"); cv.id = "minimap"; cv.title = "The stretch from above: click to look there";
  cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "Map of the stretch with the cameras and vehicles");
  document.body.append(cv);
  MM.dpr = Math.min(2, window.devicePixelRatio || 1); cv.width = 210 * MM.dpr; cv.height = 210 * MM.dpr;
  MM.cv = cv; MM.ctx = cv.getContext("2d");
  for (let s = S0; s <= S1; s += 10) MM.path.push(line.xy(s, 0));
  const xs = MM.path.map((p) => p[0]), ys = MM.path.map((p) => p[1]);
  const pad = 60, x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  MM.k = Math.min(cv.width / (x1 - x0), cv.height / (y1 - y0));
  MM.box = { x0: x0 - (cv.width / MM.k - (x1 - x0)) / 2, y1: y1 + (cv.height / MM.k - (y1 - y0)) / 2 };
  cv.addEventListener("click", (e) => {
    const r = cv.getBoundingClientRect(), mx = (e.clientX - r.left) * MM.dpr, my = (e.clientY - r.top) * MM.dpr;
    const x = MM.box.x0 + mx / MM.k, y = MM.box.y1 - my / MM.k;
    if (mode !== "overview") setMode("overview");
    const off = camera.position.clone().sub(controls.target);
    controls.target.set(x, 0, -y); camera.position.copy(controls.target).add(off); controls.update();
  });
}
function drawMinimap() { if (LM.map) drawMapMinimap(); else drawCanvasMinimap(); }
function drawCanvasMinimap() {
  if (!MM.ctx) return;
  const g = MM.ctx, W = MM.cv.width, H = MM.cv.height, P = (x, y) => [(x - MM.box.x0) * MM.k, (MM.box.y1 - y) * MM.k];
  g.clearRect(0, 0, W, H);
  g.lineCap = "round"; g.lineJoin = "round";
  g.strokeStyle = "rgba(150,165,180,0.55)"; g.lineWidth = 6 * MM.dpr; g.beginPath();
  MM.path.forEach((p, i) => { const [u, v] = P(p[0], p[1]); if (i) g.lineTo(u, v); else g.moveTo(u, v); }); g.stroke();
  for (const c of sceneData.cameras) {                         // the zones the cameras see, then the phones
    const fp = (c.recordings.find((r) => T >= r.t0 && T <= r.t1) || c.recordings[0] || {}).footprint || [];
    if (fp.length) {
      const ss = fp.map((q) => q[0]), lo = Math.min(...ss), hi = Math.max(...ss);
      g.strokeStyle = "#" + CAM_COLOUR[c.id].toString(16).padStart(6, "0"); g.lineWidth = 6 * MM.dpr; g.beginPath();
      for (let s = lo; s <= hi; s += 5) { const [u, v] = P(...line.xy(s, 0)); if (s === lo) g.moveTo(u, v); else g.lineTo(u, v); }
      g.stroke();
    }
    const [u, v] = P(...line.xy(c.s, 0));
    g.fillStyle = "#" + CAM_COLOUR[c.id].toString(16).padStart(6, "0"); g.beginPath(); g.arc(u, v, 4.5 * MM.dpr, 0, 7); g.fill();
    g.font = `${10 * MM.dpr}px system-ui`; g.fillStyle = "#cfd8e3"; g.fillText(CAM_NAME[c.id], u + 7 * MM.dpr, v + 3 * MM.dpr);
  }
  for (const [v, st] of nowStates) {
    const [u, w] = P(...line.xy(st.s, st.d));
    g.fillStyle = v === selected ? "#3e8cff" : st.seg.kind === "estimated" ? "#f2b84b" : "#3ddc97";
    g.beginPath(); g.arc(u, w, (v === selected ? 3.5 : 2) * MM.dpr, 0, 7); g.fill();
  }
}

/* ------------------------------------------------------------------ MP4 render (tools/corridor.py render)
 * ?render=1&t0=&t1=&fps=&select=&mode=: the clock steps exactly 1/fps per frame (never wall time), every frame gets the
 * clock, the vehicle card and the credits drawn into it, and goes to the local server, which feeds ffmpeg. */
async function renderClip() {
  const fps = +(PARAMS.get("fps") || 30), t0 = +(PARAMS.get("t0") || T), t1 = +(PARAMS.get("t1") || t0 + 20);
  const n = Math.max(1, Math.round((t1 - t0) * fps));
  const W = renderer.domElement.width, H = renderer.domElement.height;
  const c2 = document.createElement("canvas"); c2.width = W; c2.height = H;
  const g = c2.getContext("2d");
  await fetch("/render/start", { method: "POST", body: JSON.stringify({ fps, n, w: W, h: H }) });
  for (let k = 0; k < n; k++) {
    T = t0 + k / fps;
    countNow = placeVehicles(T); updateRoadPhotos(T);
    if (selected) { const st = nowStates.get(selected); ring.visible = !!st; if (st) ring.position.copy(line.world(st.s + selected.len / 2, st.d, 0.08)); }
    if (k % 3 === 0) updatePath(T);
    if (mode === "follow") followCam(); else if (mode === "overview") controls.update();
    renderer.render(scene, camera);
    g.drawImage(renderer.domElement, 0, 0);
    drawCard(g, W, H);
    const blob = await new Promise((res) => c2.toBlob(res, "image/jpeg", 0.92));
    await fetch(`/render/frame?k=${k}`, { method: "POST", body: blob });
  }
  await fetch("/render/done", { method: "POST" });
  window.__renderDone = true;
}
function drawCard(g, W, H) {
  const k = H / 720;
  const font = (px, w = 600) => `${w} ${Math.round(px * k)}px system-ui, sans-serif`;
  const box = (x, y, w, h) => { g.fillStyle = "rgba(14,20,28,0.78)"; g.beginPath(); g.roundRect(x * k, y * k, w * k, h * k, 12 * k); g.fill(); };
  // clock and place, top centre
  box(W / k / 2 - 150, 14, 300, 50);
  g.fillStyle = "#e8edf3"; g.textAlign = "center"; g.font = font(24, 700); g.fillText(fmtClock(T), W / 2, 44 * k);
  g.font = font(11, 500); g.fillStyle = "#93a1b1"; g.fillText("New Airport Road · Kuril → Shewra → Kurmitola · 11 Dec 2026", W / 2, 58 * k);
  g.textAlign = "left";
  // the selected vehicle, top left, like a car's dashboard
  const st = selected && nowStates.get(selected);
  if (selected) {
    box(16, 14, 290, 116);
    g.fillStyle = "#e8edf3"; g.font = font(44, 800); g.fillText(st ? String(Math.round(Math.max(0, st.v) * 3.6)) : "--", 30 * k, 62 * k);
    g.font = font(11, 600); g.fillStyle = "#93a1b1"; g.fillText("KM/H", 32 * k, 78 * k);
    g.fillStyle = "#e8edf3"; g.font = font(15, 700);
    g.fillText(`${[selected.colour, selected.cls].filter(Boolean).join(" ")} · DV-${String(selected.id).padStart(6, "0")}`, 30 * k, 100 * k);
    g.font = font(12, 600);
    if (st && st.seg.kind === "seen") { g.fillStyle = "#3ddc97"; g.fillText(`Seen by the ${CAM_NAME[st.seg.camera]} camera`, 30 * k, 120 * k); }
    else if (st) { g.fillStyle = "#f2b84b"; g.fillText(`Estimated between ${CAM_NAME[st.seg.from]} and ${CAM_NAME[st.seg.to]}`, 30 * k, 120 * k); }
  }
  // legend and credits, bottom
  g.font = font(11, 500); g.fillStyle = "rgba(232,237,243,0.9)";
  g.fillText("Solid: seen by a footbridge camera · see-through: estimated between cameras", 16 * k, H - 30 * k);
  g.fillText(GOOGLE.on ? $("#gattrib-text").textContent : "Map data © OpenStreetMap contributors · vehicles from three footbridge videos", 16 * k, H - 14 * k);
}

/* ------------------------------------------------------------------ Journeys: every vehicle seen by two or more cameras.
   Find one by plate digits or number (C-101), keep one route or class, and ride with it. Text goes in by textContent. */
const PANELS = ["videos", "stats", "journeys"];
function togglePanel(id, open) {
  const show = open === undefined ? $("#" + id).classList.contains("hidden") : open;
  for (const p of PANELS) $("#" + p).classList.toggle("hidden", !(p === id && show));
  if (id === "journeys" && show) renderJourneys();
}
const J = { shown: 120, q: "", route: "", cls: "" };
function journeyList() {
  const digits = J.q.replace(/\D/g, ""), num = J.q.trim().replace(/^(dv|c)-?0*/i, "");
  let list = vehicles.filter((v) => v.seen.length > 1);
  if (J.route) { const want = J.route.split(","); list = list.filter((v) => v.seen.length === want.length && want.every((c, i) => v.seen[i] === c)); }
  if (J.cls) list = list.filter((v) => v.cls === J.cls);
  if (J.q) list = list.filter((v) => String(v.id) === num || (digits.length >= 2 && (v.plate || "").replace(/\D/g, "").includes(digits)));
  return list;
}
function el(tag, cls, text) { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; }
function renderJourneys() {
  const list = journeyList();
  $("#j-count").textContent = `${list.length.toLocaleString("en-GB")} vehicle${list.length === 1 ? "" : "s"}`;
  const ol = $("#j-list"); ol.replaceChildren();
  for (const v of list.slice(0, J.shown)) {
    const b = el("button", selected === v ? "on" : ""); b.type = "button"; b.dataset.id = v.id;
    const top = el("div", "j-top");
    top.append(el("b", "", `DV-${String(v.id).padStart(6, "0")}`), el("span", "", [v.colour, v.cls].filter(Boolean).join(" ")),
               el("span", "dim j-time", fmtClock(v.t0)));
    if (v.plate) b.append(top, el("div", "j-plate", v.plate)); else b.append(top);
    const legs = el("div", "j-legs");
    for (const [k, j] of Object.entries(v.journey || {})) {
      const [a, c] = k.split("->");
      legs.append(el("span", "", `${CAM_NAME[a]} → ${CAM_NAME[c]} ${Math.round(j.travel_s)} s${j.kmh ? ` · ${Math.round(j.kmh)} km/h` : ""}`));
    }
    b.append(legs);
    b.addEventListener("click", () => ride(v));
    const li = el("li"); li.append(b); ol.append(li);
  }
  if (!list.length) ol.append(el("li", "dim", J.q ? "No vehicle matches. Plates are read for about half the vehicles; try its number (DV-…)." : "No vehicle here."));
  $("#j-more").classList.toggle("hidden", list.length <= J.shown);
}
function markJourney() { document.querySelectorAll("#j-list button").forEach((b) => b.classList.toggle("on", !!selected && b.dataset.id === String(selected.id))); }
function ride(v, play = true) { seek(v.t0 - 1.5); select(v, true); if (play) setPlaying(true); }
function setupJourneys() {
  const counts = {};
  vehicles.filter((v) => v.seen.length > 1).forEach((v) => { counts[v.cls] = (counts[v.cls] || 0) + 1; });
  Object.entries(counts).sort((a, b) => b[1] - a[1]).forEach(([c, n]) => { const o = el("option", "", `${c} (${n})`); o.value = c; $("#j-cls").append(o); });
  let deb = null;
  $("#j-q").addEventListener("input", (e) => { clearTimeout(deb); deb = setTimeout(() => { J.q = e.target.value; J.shown = 120; renderJourneys(); }, 150); });
  $("#j-route").addEventListener("change", (e) => { J.route = e.target.value; J.shown = 120; renderJourneys(); });
  $("#j-cls").addEventListener("change", (e) => { J.cls = e.target.value; J.shown = 120; renderJourneys(); });
  $("#j-more").addEventListener("click", () => { J.shown += 240; renderJourneys(); });
}

function nextMatched() {
  const list = vehicles.filter((v) => v.seen.length === 3);
  if (!list.length) { toast("No vehicle was matched at all three cameras."); return; }
  const v = list.find((x) => x.t0 > T + 1) || list[0];
  seek(v.t0 - 1.5); select(v, true); setPlaying(true);
}
function setTheme(day) {
  document.body.classList.toggle("day", day);
  $("#btn-theme").textContent = day ? "Night" : "Day";
  const g = typeof GOOGLE !== "undefined" && GOOGLE.on;
  scene.background = new THREE.Color(g ? 0x9fb7cc : day ? 0xb9c7d3 : 0x0b1016);
  for (const p of roadPhotos) p.mesh.material.color.setScalar(day || g ? 1 : 0.5);     // the photos are daylight
  themeWorld(day);
  setVehicleTheme(renderer, day);
  scene.fog = g ? null : new THREE.Fog(day ? 0xb9c7d3 : 0x0b1016, WHOLE_CITY ? 250 : 200, WHOLE_CITY ? 1400 : 900);
  scene.children.filter((o) => o.isLight).forEach((l) => scene.remove(l));
  scene.add(new THREE.HemisphereLight(day ? 0xffffff : 0xa9bedc, day ? 0x6b6457 : 0x262c35, day ? 2.4 : 2.0));
  const sun = new THREE.DirectionalLight(day ? 0xfff4e0 : 0xc6d4ff, day ? 2.2 : 1.3); sun.position.set(-300, 500, 200); scene.add(sun);
}
main();
