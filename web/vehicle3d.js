/* Vehicle models for the 3D pages (corridor.js, fleet.html).
 *
 * One model for each class the Bangladesh vehicle detector reports (models/bd_vehicles_best: Car, MPV, Pickup, Bus,
 * Truck, CNG, Easybike, Leguna, Motorbike, Bicycle, Rickshaw, Van, Wheelbarrow, Bhotbhoti, PowerTiller, Pedestrian),
 * and four generic "unidentified" shapes, by size, for a vehicle whose type the detector could not settle.
 *
 * In the manner of Tesla's driving visualisation: bodies are smooth shells (lofts: superellipse cross-sections along
 * the length, leaning in above the belt, rounded off at both ends), and their windows, lamps, number plates and trim
 * are regions the shader paints onto the shell, so their edges stay crisp at any distance. Wheel arches are cut by
 * the shader too. Every part of a vehicle is one merged geometry drawn in a single call by one patched
 * MeshPhysicalMaterial; per vertex it carries its colour, surface (roughness, metalness, clear coat, glow), a "kind"
 * (paint, glass, lamp, ...) and the id of the body it belongs to.
 *
 * Colour on: the paint is the colour the colour classifier named for the vehicle (PAINT). Colour off
 * (setVehicleColour(false)): every vehicle in one light grey, the glass dark, only the lamps in colour, the way Tesla
 * draws other road users. Lamps: headlamps, tail lamps, indicators; the tail lamps brighten on a vehicle drawn with a
 * braking material (vehicleMaterial({brake: true})).
 *
 * Built in code, nothing downloaded: nothing to license, nothing extra to fetch.
 * Frame: metres; X forward with the vehicle's REAR at x = 0 (the point the corridor measures), Y up from the ground,
 * Z to the vehicle's right. Bangladesh drives on the left: bus doors are on the left (-Z).
 */
import * as THREE from "three";
import { mergeGeometries, toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";

const TAU = Math.PI * 2;

/* ------------------------------------------------------------------ surfaces, kinds, colours */
// kinds (what a surface becomes with colour off): 0 body paint, 1 other coloured part, 2 dark (tyres, trim), 3 glass,
// 4 metal, 5 white lamp, 6 tail / brake lamp, 7 indicator, 8 person, 9 number plate, 10 dark opening
const SURF = {
  paint: { s: [0.38, 0.06, 1, 0], k: 0 }, metal: { s: [0.3, 0.55, 1, 0], k: 0 }, fixed: { s: [0.36, 0.06, 1, 0], k: 0 },
  glass: { s: [0.05, 0, 1, 0], k: 3 }, trim: { s: [0.55, 0, 0.1, 0], k: 2 }, rubber: { s: [0.9, 0, 0, 0], k: 2 },
  chrome: { s: [0.1, 1, 0.2, 0], k: 4 }, alloy: { s: [0.25, 0.9, 0.4, 0], k: 4 }, steel: { s: [0.42, 0.75, 0, 0], k: 4 },
  head: { s: [0.1, 0, 1, 1], k: 5 }, lens: { s: [0.1, 0, 1, 0.2], k: 5 }, tail: { s: [0.15, 0, 1, 0.3], k: 6 },
  ind: { s: [0.15, 0, 1, 0.2], k: 7 }, matte: { s: [0.8, 0, 0, 0], k: 1 }, satin: { s: [0.5, 0.05, 0.45, 0], k: 1 },
  cloth: { s: [0.9, 0, 0, 0], k: 8 }, skin: { s: [0.6, 0, 0, 0], k: 8 }, wood: { s: [0.78, 0, 0, 0], k: 1 },
  plate: { s: [0.45, 0, 0.6, 0.05], k: 9 }, dark: { s: [0.85, 0, 0, 0], k: 10 },
};
/* the colour names of the colour classifier, as paint (metallic where cars usually are) */
export const PAINT = {
  white: [0xe9ebed, "paint"], silver: [0xb9bec4, "metal"], grey: [0x6f767e, "metal"], black: [0x1b1e22, "paint"],
  red: [0xa31f1f, "paint"], orange: [0xd2671d, "paint"], yellow: [0xe3b11f, "paint"], green: [0x2e6b45, "paint"],
  blue: [0x214d8a, "metal"], purple: [0x5a427f, "metal"], brown: [0x6b4a33, "metal"], mixed: [0xa7acb1, "metal"],
};
const NO_PAINT = [0xc2c6cb, "satin"];          // colour not measured: a plain primer grey
const NEUTRAL = 0xb4bac1;                       // the unidentified shapes: plain light silver
const C = {
  glass: 0x0b1118, trim: 0x16181b, tyre: 0x131416, alloy: 0xc5cad0, chrome: 0xdfe3e8, head: 0xffffff, tail: 0xc8141e,
  amber: 0xff9a1a, plate: 0xf1f1ec, steel: 0x5c626a, steelRim: 0x8f959c, seat: 0x1f2124, well: 0x0e0f11,
  cng: 0x2c7a4b, wood: 0x8b5e37, woodDark: 0x5e3d22, skin: 0x8a5a3c, hair: 0x15120f,
};
const SHIRTS = [0x2f4f7f, 0xd8d3c4, 0x5b6470, 0x3e6a4b, 0x2a3644, 0x7b6a55, 0x6b2f35, 0x9ba4ad];
const PANTS = [0x23272c, 0x3a3f47, 0x2d3a52, 0x4a3b2c];
const HELMETS = [0x141619, 0xe9e9e6, 0xb11f1b, 0x1e3e7a, 0x2c2c2c, 0xc9a227];
const LUNGI = [0x2c4a6b, 0x3f5e3a, 0x5a3550, 0x4b4f7a];
const pick = (arr, k) => arr[((k % arr.length) + arr.length) % arr.length];

/* ------------------------------------------------------------------ geometry helpers */
const v2 = (x, y) => new THREE.Vector2(x, y);
const smoothstep = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/* a smooth curve through key points [[x, v], ...] (monotone cubic, so it never overshoots); a number is a constant */
function curve(pts) {
  if (typeof pts === "number") return () => pts;
  const n = pts.length, xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  if (n === 1) return () => ys[0];
  const d = [], m = new Array(n);
  for (let i = 0; i < n - 1; i++) d.push((ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]));
  m[0] = d[0]; m[n - 1] = d[n - 2];
  for (let i = 1; i < n - 1; i++) m[i] = d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2;
  for (let i = 0; i < n - 1; i++) {
    if (d[i] === 0) { m[i] = 0; m[i + 1] = 0; continue; }
    const a = m[i] / d[i], b = m[i + 1] / d[i], h = a * a + b * b;
    if (h > 9) { const t = 3 / Math.sqrt(h); m[i] = t * a * d[i]; m[i + 1] = t * b * d[i]; }
  }
  return (x) => {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    let i = 0;
    while (x > xs[i + 1]) i++;
    const h = xs[i + 1] - xs[i], t = (x - xs[i]) / h, t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h * m[i] + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h * m[i + 1];
  };
}
/* A closed side outline (x forward, y up) from corner points [x, y, round] and wheel arches {arch: [cx, cy, R, base]},
   listed rear-bottom -> front-bottom -> front -> top -> rear, so the arches are cut going forward. Keep a rounding at
   least as large as the bevel it gets extruded with. */
function outline(items) {
  const sh = new THREE.Shape(), n = items.length;
  let started = false;
  const go = (x, y) => { if (started) sh.lineTo(x, y); else { sh.moveTo(x, y); started = true; } };
  const ends = (it) => {
    const [cx, cy, R, b] = it.arch, a = Math.sqrt(Math.max(0, R * R - (cy - b) ** 2));
    return [[cx - a, b], [cx + a, b]];
  };
  const pt = (it, last) => (it.arch ? ends(it)[last ? 1 : 0] : it);
  for (let i = 0; i < n; i++) {
    const it = items[i];
    if (it.arch) {
      const [cx, cy, R, b] = it.arch, as = Math.asin(Math.min(1, (cy - b) / R));
      if (!started) { const s = ends(it)[0]; sh.moveTo(s[0], s[1]); started = true; }
      sh.absarc(cx, cy, R, Math.PI + as, -as, true);
      continue;
    }
    const [x, y, r = 0] = it;
    if (!r) { go(x, y); continue; }
    const p = pt(items[(i - 1 + n) % n], true), q = pt(items[(i + 1) % n], false);
    const a = toward(x, y, p, r), b = toward(x, y, q, r);
    go(a[0], a[1]); sh.quadraticCurveTo(x, y, b[0], b[1]);
  }
  sh.closePath();
  return sh;
}
function toward(x, y, q, r) {
  const dx = q[0] - x, dy = q[1] - y, L = Math.hypot(dx, dy) || 1, k = Math.min(r, 0.45 * L) / L;
  return [x + dx * k, y + dy * k];
}
/* a profile extruded across the vehicle, centred on z = 0, total width W, every edge rounded by r */
function extrude(shape, W, r, o = {}) {
  r = Math.max(0, Math.min(r, W / 2 - 0.002));
  const depth = Math.max(0.002, W - 2 * r);
  const g = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: r > 0, bevelThickness: r, bevelSize: r, bevelOffset: -r,
    bevelSegments: o.seg ?? 3, curveSegments: o.curve ?? 8, steps: 1 });
  g.translate(0, 0, -depth / 2);
  return g;
}
const smooth = (g, crease = 0.62) => toCreasedNormals(g.index ? g.toNonIndexed() : g, crease);
/* rounded box centred at `at`: lx along X, ly up, lz across */
function rbox(lx, ly, lz, r, at = [0, 0, 0]) {
  r = Math.max(0, Math.min(r, lx / 2 - 1e-3, ly / 2 - 1e-3, lz / 2 - 1e-3));
  let g;
  if (r < 0.004) g = new THREE.BoxGeometry(lx, ly, lz);
  else {
    const x0 = -lx / 2, y0 = -ly / 2;
    g = smooth(extrude(outline([[x0, y0, r], [x0 + lx, y0, r], [x0 + lx, y0 + ly, r], [x0, y0 + ly, r]]), lz, r, { seg: 2, curve: 3 }));
  }
  g.translate(at[0], at[1], at[2]);
  return g;
}
/* a plan outline [x, z, round] extruded upward from y0 by h, edges rounded by r */
function slab(items, y0, h, r, o = {}) {
  const g = extrude(outline(items.map(([x, z, k]) => [x, -z, k])), h, r, { seg: o.seg ?? 3, curve: o.curve ?? 6 });
  g.rotateX(-Math.PI / 2); g.translate(0, y0 + h / 2, 0);
  return smooth(g);
}
const sq = (x0, x1, z0, z1, r) => [[x0, z0, r], [x1, z0, r], [x1, z1, r], [x0, z1, r]];
function rod(a, b, r, radial = 6, closed = false) {
  const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), d = B.clone().sub(A), len = d.length();
  const g = new THREE.CylinderGeometry(r, r, Math.max(1e-3, len), radial, 1, !closed);
  g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize()));
  g.translate((A.x + B.x) / 2, (A.y + B.y) / 2, (A.z + B.z) / 2);
  return g;
}
function limb(a, b, r, sz = 1, radial = 8) {        // capsule between two points; sz widens it across (torsos)
  const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), d = B.clone().sub(A), len = d.length();
  const g = new THREE.CapsuleGeometry(r, Math.max(1e-3, len), 3, radial);
  if (sz !== 1) g.scale(1, 1, sz);
  g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize()));
  g.translate((A.x + B.x) / 2, (A.y + B.y) / 2, (A.z + B.z) / 2);
  return g;
}
function ball(r, at, s = [1, 1, 1], seg = 12) {
  const g = new THREE.SphereGeometry(r, seg, Math.max(6, seg * 0.7 | 0));
  g.scale(...s); g.translate(...at);
  return g;
}
/* a strip of a cylinder with its axis along Z, between angles phi0..phi1 degrees (from +X toward +Y) */
function arcShell(R, w, phi0, phi1, seg = 10) {
  const a = phi0 * Math.PI / 180, b = phi1 * Math.PI / 180;
  const g = new THREE.CylinderGeometry(R, R, w, seg, 1, true, a + Math.PI / 2, b - a);
  g.rotateX(Math.PI / 2);
  return g;
}
function discX(r, t, at, back = false, seg = 16) {   // disc facing +X (or -X)
  const g = new THREE.CylinderGeometry(r, r, t, seg); g.rotateZ(back ? Math.PI / 2 : -Math.PI / 2); g.translate(...at);
  return g;
}
function swapCorners(g) {
  for (const a of Object.values(g.attributes)) {
    const s = a.itemSize, arr = a.array;
    for (let t = 0; t < a.count; t += 3) for (let k = 0; k < s; k++) {
      const i1 = (t + 1) * s + k, i2 = (t + 2) * s + k, x = arr[i1]; arr[i1] = arr[i2]; arr[i2] = x;
    }
    a.needsUpdate = true;
  }
  return g;
}
function mirrorZ(g) {
  const p = g.attributes.position, nm = g.attributes.normal;
  for (let i = 0; i < p.count; i++) { p.setZ(i, -p.getZ(i)); nm.setZ(i, -nm.getZ(i)); }
  return swapCorners(g);                 // a mirror image turns every triangle inside out
}
function flipFaces(g) {                  // show the inside of a shell (wheel arch liners)
  g = g.index ? g.toNonIndexed() : g;
  const nm = g.attributes.normal;
  for (let i = 0; i < nm.count; i++) nm.setXYZ(i, -nm.getX(i), -nm.getY(i), -nm.getZ(i));
  return swapCorners(g);
}
function area2(p) { let a = 0; for (let i = 0; i < p.length; i++) { const q = p[(i + 1) % p.length]; a += p[i][0] * q[1] - q[0] * p[i][1]; } return a; }

/* ------------------------------------------------------------------ smooth bodies (lofts) */
/* S: { x0, L, top, bot, mid, wid, belt, nt, nb, tumble, shoulder, gh, front: {R, n, y}, rear: {R, n, y}, N, M }.
   top / bot: the side view's upper and lower lines; mid: the height of the widest line; wid: half width there; belt:
   where the glasshouse starts leaning in (tumble: how much narrower it gets over gh metres; shoulder: a soft step in at
   the belt); nt / nb: squareness of the upper and lower halves of the section (2 round .. 8 boxy). The ends are
   rounded off over R metres toward height y (n: 2 round nose .. 6 flat face). Key-point lists [[x, v], ...] or numbers. */
function sectionFn(S) {
  if (S._sec) return S._sec;
  const F = { top: curve(S.top), bot: curve(S.bot), mid: curve(S.mid), wid: curve(S.wid), belt: curve(S.belt ?? 99),
    nt: curve(S.nt ?? 4), nb: curve(S.nb ?? 4) };
  const f = S.front || { R: 0.3, n: 2.5 }, r = S.rear || { R: 0.3, n: 2.5 };
  const yf = f.y ?? (F.top(S.L - f.R) + F.bot(S.L - f.R)) / 2, yr = r.y ?? (F.top(r.R) + F.bot(r.R)) / 2;
  S._sec = (x) => {
    let yt = F.top(x), yb = F.bot(x), ym = F.mid(x), w = F.wid(x), e = 1, yn = 0;
    if (x > S.L - f.R) { const t = Math.min(1, (x - (S.L - f.R)) / f.R); e = Math.pow(Math.max(0, 1 - Math.pow(t, f.n)), 1 / f.n); yn = yf; }
    else if (x < r.R) { const t = Math.min(1, (r.R - x) / r.R); e = Math.pow(Math.max(0, 1 - Math.pow(t, r.n)), 1 / r.n); yn = yr; }
    if (e < 1) { yt = yn + (yt - yn) * e; yb = yn + (yb - yn) * e; ym = yn + (ym - yn) * e; w *= e; }
    return { yt, yb, ym, w, belt: F.belt(x), nt: F.nt(x), nb: F.nb(x), T: S.tumble ?? 0, sh: S.shoulder ?? 0, gh: S.gh ?? 0.5 };
  };
  return S._sec;
}
function sectionPt(P, th) {              // -> [y, z] at angle th (0 = right side, PI/2 = top)
  const c = Math.cos(th), s = Math.sin(th);
  let y, z;
  if (s >= 0) { z = P.w * Math.sign(c) * Math.pow(Math.abs(c), 2 / P.nt); y = P.ym + (P.yt - P.ym) * Math.pow(s, 2 / P.nt); }
  else { z = P.w * Math.sign(c) * Math.pow(Math.abs(c), 2 / P.nb); y = P.ym - (P.ym - P.yb) * Math.pow(-s, 2 / P.nb); }
  if (y > P.belt) {
    const h = (y - P.belt) / P.gh;
    z *= (1 - P.T * Math.pow(Math.min(1, h), 1.5)) * (1 - P.sh * smoothstep(0, 0.2, h));
  }
  return [y, z];
}
function loft(S) {
  const sec = sectionFn(S), N = S.N ?? 64, M = S.M ?? 64, x0 = S.x0 ?? 0, xs = [];
  for (let i = 0; i <= N; i++) { const u = i / N; xs.push(S.L * (0.45 * u + 0.55 * (0.5 - 0.5 * Math.cos(Math.PI * u)))); }
  const pos = new Float32Array((N + 1) * M * 3);
  for (let i = 0; i <= N; i++) {
    const P = sec(xs[i]);
    for (let j = 0; j < M; j++) { const [y, z] = sectionPt(P, (j / M) * TAU); pos.set([xs[i] + x0, y, z], (i * M + j) * 3); }
  }
  const idx = [];
  for (let i = 0; i < N; i++) for (let j = 0; j < M; j++) {
    const a = i * M + j, b = i * M + (j + 1) % M, c = (i + 1) * M + j, d = (i + 1) * M + (j + 1) % M;
    idx.push(a, d, b, a, c, d);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setIndex(idx);
  g.computeVertexNormals();
  const nm = g.attributes.normal;            // the two end points: one normal for all the copies of the point
  for (const i of [0, N]) {
    const s = new THREE.Vector3();
    for (let j = 0; j < M; j++) s.add(new THREE.Vector3().fromBufferAttribute(nm, i * M + j));
    s.normalize();
    for (let j = 0; j < M; j++) nm.setXYZ(i * M + j, s.x, s.y, s.z);
  }
  return g;
}
/* the body's half width at (x, y) on its side: to set things onto the shell (grilles, bars) */
function surfZ(S, x, y) {
  const P = sectionFn(S)(x - (S.x0 ?? 0));
  let lo = y >= P.ym ? 0 : -Math.PI / 2, hi = y >= P.ym ? Math.PI / 2 : 0;
  for (let k = 0; k < 28; k++) { const m = (lo + hi) / 2; if (sectionPt(P, m)[0] < y) lo = m; else hi = m; }
  return sectionPt(P, (lo + hi) / 2)[1];
}

/* ------------------------------------------------------------------ parts -> one geometry */
function prep(g) {
  if (g.index) g = g.toNonIndexed();
  if (!g.attributes.normal) g.computeVertexNormals();
  for (const k of Object.keys(g.attributes)) if (k !== "position" && k !== "normal") g.deleteAttribute(k);
  return g;
}
function setAttrs(g, hex, s, kind, mid) {
  const n = g.attributes.position.count, c = new THREE.Color(hex);
  const col = new Float32Array(n * 3), sf = new Float32Array(n * 4), kd = new Float32Array(n).fill(kind), md = new Float32Array(n).fill(mid);
  for (let i = 0; i < n; i++) { col[3 * i] = c.r; col[3 * i + 1] = c.g; col[3 * i + 2] = c.b; sf.set(s, 4 * i); }
  g.setAttribute("color", new THREE.BufferAttribute(col, 3)); g.setAttribute("surf", new THREE.BufferAttribute(sf, 4));
  g.setAttribute("vkind", new THREE.BufferAttribute(kd, 1)); g.setAttribute("mid", new THREE.BufferAttribute(md, 1));
}
class Parts {
  constructor() { this.geos = []; this.roles = []; }
  /* colour: a hex, or "paint" / "paintDark" (the vehicle's colour, filled in later per colour name) */
  add(g, colour, surf, o = {}) {
    g = prep(g);
    const role = colour === "paint" ? 1 : colour === "paintDark" ? 2 : 0, S = SURF[surf] || SURF[role ? "paint" : "trim"];
    setAttrs(g, role ? 0x888888 : colour, S.s, o.kind ?? (role ? 0 : S.k), o.mid ?? 0);
    const roles = new Uint8Array(g.attributes.position.count).fill(role);
    for (const reg of o.regions || []) recolour(g, reg, roles);
    this.geos.push(g); this.roles.push(roles);
    if (o.mirror) { this.geos.push(mirrorZ(g.clone())); this.roles.push(roles.slice()); }
    return this;
  }
  build() {
    const g = mergeGeometries(this.geos, false), roles = new Uint8Array(g.attributes.position.count);
    let o = 0;
    for (const r of this.roles) { roles.set(r, o); o += r.length; }
    g.userData.roles = roles;
    g.computeBoundingBox(); g.computeBoundingSphere();
    return g;
  }
}
function recolour(g, { test, colour, surf }, roles) {        // triangles passing `test` (wheel wells of extruded parts)
  const p = g.attributes.position, nm = g.attributes.normal, col = g.attributes.color, sf = g.attributes.surf, kd = g.attributes.vkind;
  const c = new THREE.Color(colour), S = SURF[surf];
  for (let t = 0; t < p.count; t += 3) {
    let ok = true;
    for (let k = 0; k < 3 && ok; k++) ok = test(p.getX(t + k), p.getY(t + k), p.getZ(t + k), nm.getX(t + k), nm.getY(t + k), nm.getZ(t + k));
    if (!ok) continue;
    for (let k = 0; k < 3; k++) { col.setXYZ(t + k, c.r, c.g, c.b); sf.setXYZW(t + k, ...S.s); kd.setX(t + k, S.k); roles[t + k] = 0; }
  }
}
const wells = (xs, cy, R) => ({ colour: C.well, surf: "matte",
  test: (x, y, z, nx, ny, nz) => Math.abs(nz) < 0.6 && xs.some((cx) => Math.hypot(x - cx, y - cy) < R + 0.012) });

/* ------------------------------------------------------------------ wheels, people */
function tyre(R, w, ri, seg = 20) {
  const hw = w / 2, rr = Math.min(0.05, w * 0.32, (R - ri) * 0.45), pts = [v2(ri, -hw * 0.8), v2(R - rr, -hw)];
  for (let k = 1; k <= 4; k++) { const a = -Math.PI / 2 + k * Math.PI / 8; pts.push(v2(R - rr + rr * Math.cos(a), -hw + rr + rr * Math.sin(a))); }
  pts.push(v2(R, hw - rr));
  for (let k = 1; k <= 4; k++) { const a = k * Math.PI / 8; pts.push(v2(R - rr + rr * Math.cos(a), hw - rr + rr * Math.sin(a))); }
  pts.push(v2(ri, hw * 0.8));
  const g = new THREE.LatheGeometry(pts, seg);
  g.rotateX(Math.PI / 2);
  return g;
}
function wheelFace(ri, style, n) {
  const sh = new THREE.Shape(); sh.absarc(0, 0, ri, 0, TAU, false);
  if (style === "alloy") {
    const gap = TAU / n, sw = Math.min(0.5, 0.42 * gap), ro = ri * 0.84, rn = ri * 0.34;
    for (let k = 0; k < n; k++) {
      const a0 = k * gap + sw / 2, a1 = (k + 1) * gap - sw / 2, h = new THREE.Path();
      h.absarc(0, 0, ro, a0, a1, false); h.absarc(0, 0, rn, a1 - 0.12, a0 + 0.12, true); h.closePath();
      sh.holes.push(h);
    }
  } else if (style === "steel") {
    for (let k = 0; k < n; k++) {
      const a = k * TAU / n, h = new THREE.Path();
      h.absarc(Math.cos(a) * ri * 0.6, Math.sin(a) * ri * 0.6, ri * 0.11, 0, TAU, true);
      sh.holes.push(h);
    }
  }
  return new THREE.ExtrudeGeometry(sh, { depth: 0.022, bevelEnabled: false, curveSegments: 5 });
}
/* a car-type wheel centred at the origin, axle along Z, face toward +Z: [[geometry, colour, surface], ...] */
function carWheel(R, w, o = {}) {
  const style = o.style || "alloy", ri = R * (o.rim ?? 0.64), hw = w / 2, out = [];
  out.push([tyre(R, w, ri * 0.99), C.tyre, "rubber"]);
  const back = new THREE.CircleGeometry(ri, 18); back.translate(0, 0, -hw * 0.2); out.push([back, 0x0d0e10, "trim"]);
  if (style === "alloy") {
    const d = new THREE.CylinderGeometry(ri * 0.7, ri * 0.7, 0.012, 18); d.rotateX(Math.PI / 2); d.translate(0, 0, hw * 0.12);
    out.push([d, 0x6f747a, "steel"]);
  }
  if (style !== "plain") {
    const face = wheelFace(ri * 0.98, style, o.spokes ?? 5); face.translate(0, 0, hw * 0.42);
    out.push([face, o.rimColour ?? (style === "alloy" ? C.alloy : C.steelRim), style === "alloy" ? "alloy" : "satin"]);
  } else {
    const face = new THREE.CircleGeometry(ri * 0.98, 18); face.translate(0, 0, hw * 0.5); out.push([face, 0x2a2e33, "satin"]);
  }
  const cap = new THREE.CylinderGeometry(ri * 0.2, ri * 0.23, 0.03, 12); cap.rotateX(Math.PI / 2); cap.translate(0, 0, hw * 0.42 + 0.025);
  out.push([cap, style === "alloy" ? 0x9aa0a7 : 0x5f656c, "steel"]);
  return out;
}
function wheelsAt(P, xs, R, track, o = {}) {
  for (const x of xs) for (const [g, colour, surf] of carWheel(R, o.w ?? 0.2, o)) { g.translate(x, o.y ?? R, track); P.add(g, colour, surf, { mirror: true }); }
}
/* dark liners inside the arches the shader cuts, so the wheels sit in wells */
function liners(P, xs, cy, R, z0, z1) {
  for (const x of xs) {
    const g = flipFaces(arcShell(R + 0.004, z1 - z0, -25, 205, 16)); g.translate(x, cy, (z0 + z1) / 2);
    P.add(g, C.well, "matte", { mirror: true, kind: 2 });
  }
}
function thinWheel(P, x, R, tube, o = {}) {           // a two-wheeler's wheel in the plane z = o.z
  const z = o.z ?? 0, y = o.y ?? R, rimR = R - 2 * tube - 0.004;
  const t = new THREE.TorusGeometry(R - tube, tube, 10, 32); t.translate(x, y, z); P.add(t, C.tyre, "rubber");
  const rim = new THREE.TorusGeometry(rimR, o.wire ? 0.008 : 0.013, 6, 32); rim.translate(x, y, z);
  P.add(rim, o.wire ? C.chrome : o.plain ? 0x2a2e33 : C.alloy, o.wire ? "chrome" : "alloy");
  const hub = new THREE.CylinderGeometry(0.035, 0.035, o.wire ? 0.1 : 0.12, 10); hub.rotateX(Math.PI / 2); hub.translate(x, y, z);
  P.add(hub, 0x6a6f75, "steel");
  if (o.plain) { const f = new THREE.CircleGeometry(rimR, 16); f.translate(x, y, z); P.add(f, 0x2a2e33, "satin", { mirror: z === 0 }); }
  else if (o.wire) for (let k = 0; k < 16; k++) {
    const a = k * TAU / 16, sd = k % 2 ? 1 : -1;
    P.add(rod([x, y, z + sd * 0.035], [x + Math.cos(a) * rimR, y + Math.sin(a) * rimR, z], 0.0028, 3), C.chrome, "chrome");
  } else for (let k = 0; k < 5; k++) {
    const a = k * TAU / 5 + 0.3;
    P.add(rod([x, y, z], [x + Math.cos(a) * rimR, y + Math.sin(a) * rimR, z], 0.012, 5), C.alloy, "alloy");
  }
  if (o.disc) { const d = new THREE.CylinderGeometry(R * 0.42, R * 0.42, 0.006, 18); d.rotateX(Math.PI / 2); d.translate(x, y, z + 0.06); P.add(d, 0x9ba1a8, "steel"); }
}
/* a person: J has the hips, chest and head centres ([x, y]) and the right/left hands, knees and feet ([x, y, z]) */
function human(P, J, look) {
  const hip = [J.hip[0], J.hip[1], 0], chest = [J.chest[0], J.chest[1], 0], up = [chest[0] - hip[0], chest[1] - hip[1]];
  const ul = Math.hypot(...up), u = [up[0] / ul, up[1] / ul];
  P.add(limb([hip[0] + u[0] * 0.06, hip[1] + u[1] * 0.06, 0], [chest[0] - u[0] * 0.05, chest[1] - u[1] * 0.05, 0], 0.15, 1.3, 12), look.shirt, "cloth");
  P.add(ball(0.14, [hip[0], hip[1], 0], [1, 0.8, 1.15], 14), look.pants, "cloth");
  const neck = [chest[0] + u[0] * 0.08, chest[1] + u[1] * 0.08, 0];
  P.add(limb(neck, [J.head[0], J.head[1] - 0.06, 0], 0.045), C.skin, "skin");
  P.add(ball(0.1, [J.head[0], J.head[1], 0], [1.05, 1.1, 0.95], 14), C.skin, "skin");
  if (look.helmet != null) {
    P.add(ball(0.132, [J.head[0] - 0.005, J.head[1] + 0.03, 0], [1.08, 1, 1], 18), look.helmet, "satin");
    const v = new THREE.SphereGeometry(0.136, 16, 6, Math.PI - 0.95, 1.9, 1.25, 0.55); v.translate(J.head[0] - 0.005, J.head[1] + 0.03, 0);
    P.add(v, C.glass, "glass");
  } else P.add(new THREE.SphereGeometry(0.106, 14, 7, 0, TAU, 0, 1.35).translate(J.head[0] - 0.01, J.head[1] + 0.02, 0), C.hair, "cloth");
  for (const sd of [0, 1]) {
    const z = sd ? -1 : 1, sh = [chest[0] - u[0] * 0.02, chest[1] - u[1] * 0.02, z * 0.2], hand = J.hands[sd];
    const el = [(sh[0] + hand[0]) / 2 - 0.02, (sh[1] + hand[1]) / 2 - 0.09, (sh[2] + hand[2]) / 2 + z * 0.05];
    P.add(limb(sh, el, 0.05), look.shirt, "cloth"); P.add(limb(el, hand, 0.042), look.shirt, "cloth");
    P.add(ball(0.045, hand), C.skin, "skin");
    const hp = [hip[0], hip[1], z * 0.1], kn = J.knees[sd], ft = J.feet[sd];
    P.add(limb(hp, kn, 0.075), look.pants, "cloth"); P.add(limb(kn, ft, 0.058), look.shins ? C.skin : look.pants, look.shins ? "skin" : "cloth");
    P.add(rbox(0.22, 0.07, 0.1, 0.03, [ft[0] + 0.06, ft[1] - 0.03, ft[2]]), look.shoes ?? 0x1c1d20, look.shoes ? "skin" : "cloth");
  }
}
function mirrors(P, x, y, z, colour = "paint") {          // door mirrors, both sides
  P.add(ball(0.1, [x, y, z], [0.62, 0.55, 1], 10), colour, null, { mirror: true });
  P.add(ball(0.06, [x + 0.02, y - 0.04, z - 0.08], [0.8, 0.45, 0.9], 8), C.trim, "trim", { mirror: true });
  P.add(ball(0.088, [x - 0.05, y, z], [0.12, 0.47, 0.9], 8), C.glass, "glass", { mirror: true });
}
/* bars set onto the shell over an opening (the steel mesh doors of a Dhaka CNG) */
function grille(P, S, x0, x1, y0, y1, step, colour) {
  const zs = (x, y) => surfZ(S, x, y) + 0.014, ym = (y0 + y1) / 2;
  for (let x = x0 + step / 2; x < x1 - step / 4; x += step) {
    P.add(rod([x, y0, zs(x, y0)], [x, ym, zs(x, ym)], 0.0065, 4), colour, "fixed", { mirror: true });
    P.add(rod([x, ym, zs(x, ym)], [x, y1, zs(x, y1)], 0.0065, 4), colour, "fixed", { mirror: true });
  }
  for (const y of [y0 + 0.015, ym, y1 - 0.015]) {
    const n = Math.max(2, Math.ceil((x1 - x0) / 0.2));
    for (let k = 0; k < n; k++) {
      const xa = x0 + (x1 - x0) * k / n, xb = x0 + (x1 - x0) * (k + 1) / n;
      P.add(rod([xa, y, zs(xa, y)], [xb, y, zs(xb, y)], 0.011, 6), colour, "fixed", { mirror: true });
    }
  }
}

/* ------------------------------------------------------------------ bodies: shells, painted regions, arches
 * Regions are drawn in their listed order, later over earlier. box: [cx, cy, cz, hx, hy, hz, round] (mirrored in z);
 * poly: a convex side-view polygon [[x, y], ...] with zmin (|z| at least), zmax, zlim [k, c] (|z| + k*y <= c) or
 * zlo [k, c] (|z| + k*y >= c);
 * side: 1 / -1 only that side. t: a type below, or "body" (back to the paint); c overrides the colour. */
const RT = {   // colour, roughness, metalness, clear coat, glow, kind
  glass: [C.glass, 0.05, 0, 1, 0, 3], lens: [0xcfd7e0, 0.08, 0, 1, 0.18, 5], head: [0xffffff, 0.1, 0, 1, 1, 5],
  tail: [C.tail, 0.15, 0, 1, 0.3, 6], ind: [C.amber, 0.15, 0, 1, 0.2, 7], trim: [C.trim, 0.55, 0, 0.1, 0, 2],
  plate: [C.plate, 0.4, 0, 0.5, 0.05, 9], chrome: [0xd8dde3, 0.12, 1, 0.2, 0, 4], open: [0x0a0b0d, 0.85, 0, 0, 0, 10],
  board: [0xffa31a, 0.2, 0, 1, 1, 5], accent: [0xeef0f1, 0.38, 0.06, 1, 0, 0],
};
const box = (t, b, o = {}) => ({ t, box: b, ...o });
const poly = (t, p, o = {}) => ({ t, poly: p, ...o });
function headlamp(x, y, z, hx, hy, hz) {                 // lens, lit lamp toward the outside, indicator at the corner
  return [box("lens", [x, y, z, hx, hy, hz, Math.min(hy, 0.05)]), box("head", [x + hx * 0.3, y, z + hz * 0.3, hx * 0.7, hy * 0.5, hz * 0.4, hy * 0.45]),
    box("ind", [x - hx * 0.25, y, z + hz * 1.25, hx * 0.75, hy * 0.6, hz * 0.28, hy * 0.4])];
}
const seamAt = (x, y0, y1, zc) => box("trim", [x, (y0 + y1) / 2, zc, 0.0045, (y1 - y0) / 2, 0.25, 0.002]);
const BODY = {};

BODY.Car = {       // a saloon, like the Toyota Axio / Allion / Premio that fill Dhaka's roads
  lofts: [{ L: 4.4, N: 60, M: 56,
    top: [[0, 0.92], [0.35, 0.97], [0.95, 1.0], [1.25, 1.18], [1.6, 1.4], [1.95, 1.465], [2.35, 1.46], [2.65, 1.38], [2.95, 1.17], [3.3, 0.97], [3.75, 0.9], [4.4, 0.8]],
    bot: [[0, 0.36], [0.4, 0.25], [1.0, 0.22], [3.5, 0.22], [4.0, 0.25], [4.4, 0.32]], mid: [[0, 0.7], [2.2, 0.72], [4.4, 0.62]],
    wid: [[0, 0.8], [0.5, 0.845], [1.5, 0.86], [3.3, 0.86], [4.0, 0.835], [4.4, 0.79]], belt: [[0, 0.97], [1.1, 0.99], [2.2, 0.98], [3.3, 0.93], [4.4, 0.88]],
    nt: [[0, 4.2], [0.9, 4.2], [1.4, 3.2], [3.0, 3.2], [3.5, 4.4], [4.4, 4.4]], nb: 3.6, tumble: 0.24, shoulder: 0.035, gh: 0.48,
    front: { R: 0.3, n: 3.0, y: 0.55 }, rear: { R: 0.24, n: 2.8, y: 0.66 } }],
  arches: { xs: [0.95, 3.55], y: 0.31, R: 0.37, z: 0.5 },
  regions: [
    box("trim", [2.25, 0.27, 0.86, 0.9, 0.035, 0.1, 0.03]),
    seamAt(1.32, 0.34, 0.96, 0.86), seamAt(2.09, 0.28, 0.98, 0.86), seamAt(3.16, 0.4, 0.95, 0.86),
    box("chrome", [2.55, 0.87, 0.86, 0.06, 0.012, 0.2, 0.008]), box("chrome", [1.62, 0.87, 0.86, 0.06, 0.012, 0.2, 0.008]),
    poly("glass", [[2.14, 1.01], [3.12, 1.01], [2.6, 1.37], [2.14, 1.4]], { zmin: 0.35 }),
    poly("glass", [[1.36, 1.01], [2.04, 1.01], [2.04, 1.4], [1.7, 1.4]], { zmin: 0.35 }),
    box("trim", [2.09, 1.2, 0.86, 0.05, 0.2, 0.3, 0.01]),
    poly("glass", [[2.55, 0.9], [3.45, 0.9], [3.45, 1.4], [2.55, 1.4]], { zlim: [0.349, 1.0385] }),
    poly("glass", [[0.95, 0.95], [1.72, 0.95], [1.72, 1.4], [0.95, 1.4]], { zlim: [0.325, 0.985] }),
    poly("body", [[2.45, 0.9], [3.5, 0.9], [3.5, 1.44], [2.45, 1.44]], { zlo: [0.349, 1.0385], zlim: [0.349, 1.13] }),
    poly("body", [[0.9, 0.9], [1.8, 0.9], [1.8, 1.44], [0.9, 1.44]], { zlo: [0.325, 0.985], zlim: [0.325, 1.1] }),
    box("trim", [4.42, 0.56, 0, 0.12, 0.065, 0.38, 0.04]), box("chrome", [4.42, 0.632, 0, 0.12, 0.008, 0.38, 0.006]),
    box("trim", [4.38, 0.35, 0, 0.12, 0.05, 0.52, 0.04]), box("plate", [4.45, 0.45, 0, 0.1, 0.06, 0.22, 0.01]),
    ...headlamp(4.24, 0.71, 0.56, 0.16, 0.07, 0.17),
    box("ind", [3.78, 0.76, 0.86, 0.04, 0.014, 0.06, 0.01]),
    box("trim", [0.0, 0.33, 0, 0.12, 0.05, 0.6, 0.04]), box("plate", [-0.02, 0.6, 0, 0.1, 0.06, 0.22, 0.01]),
    box("tail", [0.06, 0.84, 0.6, 0.12, 0.06, 0.2, 0.04]), box("ind", [0.04, 0.84, 0.44, 0.1, 0.045, 0.05, 0.02]),
    box("tail", [0.98, 0.99, 0, 0.06, 0.012, 0.12, 0.008]),
  ],
};
BODY.MPV = {       // a one-box microbus like the Toyota Noah / Voxy, its pillars blacked out
  lofts: [{ L: 4.62, N: 60, M: 56,
    top: [[0, 1.78], [0.35, 1.86], [3.1, 1.86], [3.42, 1.72], [3.95, 1.16], [4.3, 1.02], [4.62, 0.86]],
    bot: [[0, 0.32], [0.35, 0.26], [4.2, 0.26], [4.62, 0.34]], mid: [[0, 0.8], [4.62, 0.7]],
    wid: [[0, 0.82], [0.35, 0.86], [3.9, 0.86], [4.62, 0.79]], belt: [[0, 1.12], [3.9, 1.08], [4.62, 1.0]],
    nt: [[0, 5.5], [3.3, 5.0], [3.9, 4.0], [4.62, 4.4]], nb: 4.4, tumble: 0.12, shoulder: 0.03, gh: 0.7,
    front: { R: 0.32, n: 2.6, y: 0.6 }, rear: { R: 0.14, n: 4, y: 1.05 } }],
  arches: { xs: [0.84, 3.66], y: 0.32, R: 0.38, z: 0.5 },
  regions: [
    box("trim", [2.25, 0.3, 0.86, 1.0, 0.04, 0.1, 0.03]), box("trim", [1.3, 1.1, 0.86, 0.5, 0.006, 0.2, 0.003]),
    seamAt(1.84, 0.34, 1.08, 0.86), seamAt(3.0, 0.34, 1.08, 0.86), seamAt(4.0, 0.42, 1.0, 0.86),
    poly("trim", [[0.2, 1.13], [4.0, 1.13], [3.25, 1.79], [0.25, 1.79]], { zmin: 0.4 }),
    poly("glass", [[3.06, 1.16], [3.9, 1.16], [3.28, 1.75], [3.06, 1.75]], { zmin: 0.4 }),
    poly("glass", [[1.9, 1.16], [2.96, 1.16], [2.96, 1.75], [1.9, 1.75]], { zmin: 0.4 }),
    poly("glass", [[0.3, 1.16], [1.8, 1.16], [1.8, 1.75], [0.33, 1.75]], { zmin: 0.4 }),
    poly("glass", [[3.2, 1.05], [4.2, 1.05], [4.2, 1.8], [3.2, 1.8]], { zlim: [0.25, 1.0] }),
    poly("glass", [[-1, 1.16], [0.2, 1.16], [0.2, 1.76], [-1, 1.76]], { zlim: [0, 0.66] }),
    box("chrome", [4.62, 0.66, 0, 0.14, 0.1, 0.42, 0.04]),
    box("trim", [4.63, 0.6, 0, 0.14, 0.01, 0.4, 0.005]), box("trim", [4.63, 0.66, 0, 0.14, 0.01, 0.4, 0.005]), box("trim", [4.63, 0.72, 0, 0.14, 0.01, 0.4, 0.005]),
    box("trim", [4.58, 0.38, 0, 0.14, 0.05, 0.5, 0.04]), box("plate", [4.66, 0.48, 0, 0.1, 0.06, 0.22, 0.01]),
    ...headlamp(4.5, 0.86, 0.56, 0.16, 0.08, 0.17),
    box("ind", [3.98, 0.84, 0.86, 0.04, 0.014, 0.06, 0.01]),
    box("tail", [0.03, 1.28, 0.74, 0.1, 0.26, 0.09, 0.04]), box("ind", [0.03, 0.98, 0.74, 0.1, 0.05, 0.09, 0.03]),
    box("tail", [0.03, 1.8, 0, 0.1, 0.015, 0.16, 0.008]),
    box("trim", [0.0, 0.36, 0, 0.12, 0.06, 0.62, 0.04]), box("plate", [-0.02, 0.68, 0, 0.1, 0.06, 0.22, 0.01]),
  ],
};
BODY.Pickup = {    // the cab and bonnet of a single-cab pickup (the load bed is built of panels)
  lofts: [{ x0: 2.25, L: 2.75, N: 48, M: 56,
    top: [[0, 1.74], [0.12, 1.8], [0.62, 1.81], [0.95, 1.6], [1.32, 1.14], [2.2, 1.07], [2.75, 0.95]],
    bot: [[0, 0.46], [2.75, 0.44]], mid: [[0, 0.9], [2.75, 0.82]], wid: [[0, 0.88], [2.3, 0.89], [2.75, 0.84]],
    belt: [[0, 1.17], [1.3, 1.15], [2.75, 1.1]], nt: [[0, 5], [0.9, 4.0], [1.3, 4.5], [2.75, 4.5]], nb: 4.5, tumble: 0.1,
    shoulder: 0.03, gh: 0.55, front: { R: 0.3, n: 2.6, y: 0.74 }, rear: { R: 0.05, n: 6, y: 1.12 } }],
  arches: { xs: [4.12], y: 0.38, R: 0.42, z: 0.55 },
  regions: [
    seamAt(2.4, 0.5, 1.14, 0.89), seamAt(3.42, 0.5, 1.12, 0.89), box("chrome", [2.62, 1.04, 0.89, 0.06, 0.012, 0.2, 0.008]),
    poly("glass", [[2.42, 1.21], [3.4, 1.21], [3.02, 1.72], [2.42, 1.72]], { zmin: 0.4 }),
    poly("glass", [[2.95, 1.1], [3.8, 1.1], [3.8, 1.75], [2.95, 1.75]], { zlim: [0.22, 1.02] }),
    poly("glass", [[2.0, 1.25], [2.33, 1.25], [2.33, 1.68], [2.0, 1.68]], { zlim: [0, 0.6] }),
    box("chrome", [4.98, 0.84, 0, 0.12, 0.12, 0.42, 0.03]),
    box("trim", [4.99, 0.78, 0, 0.12, 0.012, 0.4, 0.006]), box("trim", [4.99, 0.84, 0, 0.12, 0.012, 0.4, 0.006]), box("trim", [4.99, 0.9, 0, 0.12, 0.012, 0.4, 0.006]),
    ...headlamp(4.86, 0.98, 0.6, 0.14, 0.065, 0.15),
  ],
};
BODY.Leguna = {    // the small human hauler (Mahindra / Tata), open at the back
  lofts: [{ L: 3.85, N: 52, M: 56,
    top: [[0, 1.98], [0.3, 2.02], [2.85, 2.02], [3.2, 1.86], [3.48, 1.2], [3.7, 1.04], [3.85, 0.9]],
    bot: [[0, 0.42], [3.85, 0.4]], mid: 0.86, wid: [[0, 0.79], [3.0, 0.8], [3.85, 0.74]], belt: [[0, 1.2], [3.85, 1.12]],
    nt: [[0, 6], [3.1, 5.5], [3.5, 4], [3.85, 4.5]], nb: 4.5, tumble: 0.06, shoulder: 0.02, gh: 0.8,
    front: { R: 0.26, n: 2.6, y: 0.7 }, rear: { R: 0.1, n: 5, y: 1.2 } }],
  arches: { xs: [0.72, 3.02], y: 0.3, R: 0.36, z: 0.5 },
  regions: [
    poly("accent", [[-1, 0.9], [5, 0.9], [5, 0.98], [-1, 0.98]], { zmin: 0.4 }),
    seamAt(2.58, 0.46, 1.16, 0.8), seamAt(3.42, 0.5, 1.1, 0.8),
    poly("glass", [[0.25, 1.24], [0.95, 1.24], [0.95, 1.84], [0.25, 1.84]], { zmin: 0.4 }),
    poly("glass", [[1.03, 1.24], [1.73, 1.24], [1.73, 1.84], [1.03, 1.84]], { zmin: 0.4 }),
    poly("glass", [[1.81, 1.24], [2.5, 1.24], [2.5, 1.84], [1.81, 1.84]], { zmin: 0.4 }),
    poly("glass", [[2.62, 1.24], [3.4, 1.24], [3.12, 1.84], [2.62, 1.84]], { zmin: 0.4 }),
    poly("glass", [[3.1, 1.1], [4, 1.1], [4, 1.9], [3.1, 1.9]], { zlim: [0.1, 0.8] }),
    poly("open", [[-1, 0.56], [0.25, 0.56], [0.25, 1.86], [-1, 1.86]], { zlim: [0, 0.64] }),
    box("trim", [3.85, 0.68, 0, 0.1, 0.08, 0.34, 0.03]), box("plate", [3.88, 0.47, 0, 0.1, 0.055, 0.18, 0.01]),
    ...headlamp(3.76, 0.88, 0.55, 0.12, 0.065, 0.12),
    box("tail", [0.02, 0.88, 0.7, 0.1, 0.1, 0.05, 0.03]), box("ind", [0.02, 0.72, 0.7, 0.1, 0.04, 0.05, 0.02]),
    box("plate", [-0.02, 0.5, 0, 0.1, 0.055, 0.18, 0.01]),
  ],
};
const busPillars = [];
for (let k = 1; k <= 8; k++) busPillars.push(box("body", [0.45 + k * 1.2, 2.17, 1.25, 0.05, 0.56, 0.5, 0.01]));
BODY.Bus = {       // a Dhaka city bus: white top, window band, doors on the kerb (left) side, route board
  lofts: [{ L: 11.0, N: 84, M: 48, top: [[0, 3.0], [0.4, 3.2], [10.6, 3.2], [11.0, 3.1]], bot: [[0, 0.5], [0.4, 0.42], [10.6, 0.42], [11, 0.5]],
    mid: 1.7, wid: 1.25, nt: 9, nb: 9, front: { R: 0.24, n: 4, y: 1.75 }, rear: { R: 0.2, n: 4, y: 1.75 } }],
  arches: { xs: [2.6, 8.55], y: 0.5, R: 0.6, z: 0.85 },
  regions: [
    poly("accent", [[-1, 2.78], [12, 2.78], [12, 4], [-1, 4]]),
    poly("accent", [[-1, 1.36], [12, 1.36], [12, 1.5], [-1, 1.5]], { zmin: 0.5 }),
    poly("accent", [[-1, 1.27], [12, 1.27], [12, 1.32], [-1, 1.32]], { zmin: 0.5, c: 0xf39a1d }),
    poly("trim", [[-1, -1], [12, -1], [12, 0.6], [-1, 0.6]]),
    poly("glass", [[0.45, 1.62], [10.35, 1.62], [10.35, 2.72], [0.45, 2.72]], { zmin: 0.8 }),
    ...busPillars,
    poly("glass", [[9.3, 0.56], [10.42, 0.56], [10.42, 2.72], [9.3, 2.72]], { zmin: 0.8, side: -1 }),
    poly("glass", [[4.62, 0.56], [5.74, 0.56], [5.74, 2.72], [4.62, 2.72]], { zmin: 0.8, side: -1 }),
    box("trim", [9.86, 1.64, 1.25, 0.012, 1.08, 0.5, 0.004], { side: -1 }), box("trim", [5.18, 1.64, 1.25, 0.012, 1.08, 0.5, 0.004], { side: -1 }),
    poly("glass", [[10.7, 1.35], [11.5, 1.35], [11.5, 2.76], [10.7, 2.76]], { zlim: [0, 1.12] }),
    box("trim", [11.0, 2.05, 0, 0.3, 0.72, 0.018, 0.005]),
    poly("board", [[10.7, 2.82], [11.5, 2.82], [11.5, 3.04], [10.7, 3.04]], { zlim: [0, 0.85] }),
    box("trim", [11.0, 0.5, 0, 0.14, 0.12, 1.3, 0.05]), box("plate", [11.04, 0.62, 0, 0.1, 0.065, 0.26, 0.01]),
    box("lens", [10.98, 0.82, 0.82, 0.1, 0.09, 0.2, 0.05]), box("head", [10.98, 0.82, 0.82, 0.1, 0.06, 0.14, 0.04]),
    box("ind", [10.98, 0.82, 1.1, 0.1, 0.05, 0.06, 0.02]),
    poly("glass", [[-0.5, 1.95], [0.3, 1.95], [0.3, 2.72], [-0.5, 2.72]], { zlim: [0, 1.0] }),
    box("trim", [0.0, 1.05, 0, 0.1, 0.2, 0.7, 0.03]), box("trim", [0.0, 0.5, 0, 0.14, 0.12, 1.3, 0.05]),
    box("plate", [-0.03, 0.62, 0, 0.1, 0.065, 0.26, 0.01]),
    box("tail", [0.02, 1.15, 1.1, 0.1, 0.22, 0.07, 0.03]), box("ind", [0.02, 0.82, 1.1, 0.1, 0.06, 0.07, 0.02]),
    box("tail", [0.02, 2.88, 0, 0.1, 0.02, 0.3, 0.01]),
  ],
};
BODY.Truck = {     // the cab of a Tata-style cab-over truck (its wooden body is built of panels)
  lofts: [{ x0: 6.15, L: 1.85, N: 32, M: 48, top: [[0, 2.82], [0.25, 2.92], [1.45, 2.92], [1.7, 2.78], [1.85, 2.4]],
    bot: [[0, 1.05], [1.85, 1.0]], mid: 1.85, wid: 1.15, nt: 6, nb: 7, front: { R: 0.2, n: 3.2, y: 1.9 }, rear: { R: 0.06, n: 6, y: 1.95 } }],
  regions: [
    seamAt(6.88, 1.1, 2.7, 1.15),
    poly("glass", [[6.95, 1.88], [7.72, 1.88], [7.66, 2.68], [6.95, 2.68]], { zmin: 0.6 }),
    poly("glass", [[7.7, 1.86], [8.3, 1.86], [8.3, 2.72], [7.7, 2.72]], { zlim: [0, 1.0] }),
    box("trim", [7.98, 2.29, 0, 0.3, 0.45, 0.015, 0.005]),
    box("trim", [8.0, 1.38, 0, 0.12, 0.22, 0.78, 0.03]),
    box("chrome", [8.0, 1.25, 0, 0.13, 0.012, 0.76, 0.006]), box("chrome", [8.0, 1.38, 0, 0.13, 0.012, 0.76, 0.006]), box("chrome", [8.0, 1.51, 0, 0.13, 0.012, 0.76, 0.006]),
    box("lens", [7.98, 1.2, 0.9, 0.12, 0.09, 0.15, 0.04]), box("head", [7.98, 1.2, 0.9, 0.12, 0.06, 0.11, 0.04]),
    box("ind", [7.95, 1.2, 1.08, 0.12, 0.05, 0.05, 0.02]), box("trim", [8.0, 1.06, 0, 0.14, 0.06, 1.2, 0.03]),
  ],
};
BODY.CNG = {       // Dhaka's green auto-rickshaw (Bajaj RE): one rounded green shell, steel-mesh doors, round headlamp
  colour: C.cng, surf: "fixed",
  lofts: [{ L: 2.64, N: 48, M: 56,
    top: [[0, 1.5], [0.12, 1.66], [0.35, 1.7], [2.2, 1.7], [2.36, 1.66], [2.46, 1.42], [2.56, 1.12], [2.64, 0.98]],
    bot: [[0, 0.42], [0.2, 0.3], [1.75, 0.3], [2.0, 0.42], [2.15, 0.52], [2.64, 0.55]], mid: [[0, 0.86], [1.9, 0.86], [2.64, 0.78]],
    wid: [[0, 0.6], [0.25, 0.645], [1.7, 0.65], [1.95, 0.62], [2.2, 0.5], [2.42, 0.41], [2.64, 0.37]], belt: [[0, 0.95], [2.64, 1.0]],
    nt: [[0, 4.4], [0.3, 6.5], [2.2, 6.5], [2.4, 5], [2.64, 3.6]], nb: 4, tumble: 0.05, shoulder: 0.015, gh: 0.7,
    front: { R: 0.1, n: 3, y: 0.8 }, rear: { R: 0.16, n: 3, y: 0.95 } }],
  arches: { xs: [0.42], y: 0.235, R: 0.27, z: 0.45 },
  regions: [
    poly("trim", [[-1, -1], [3, -1], [3, 0.37], [-1, 0.37]]),
    poly("open", [[0.22, 0.95], [1.6, 0.95], [1.6, 1.57], [0.22, 1.57]], { zmin: 0.3 }),
    poly("open", [[1.72, 1.0], [2.3, 1.0], [2.38, 1.57], [1.72, 1.57]], { zmin: 0.3 }),
    poly("trim", [[2.3, 1.02], [3, 1.02], [3, 1.66], [2.3, 1.66]], { zlim: [0.12, 0.62] }),
    poly("glass", [[2.3, 1.07], [3, 1.07], [3, 1.6], [2.3, 1.6]], { zlim: [0.12, 0.58] }),
    poly("glass", [[-1, 1.22], [0.14, 1.22], [0.14, 1.5], [-1, 1.5]], { zlim: [0, 0.36] }),
    box("trim", [1.3, 1.6, 0.6, 1.25, 0.006, 0.2, 0.003]),
    box("chrome", [2.64, 0.84, 0, 0.1, 0.095, 0.095, 0.09]), box("head", [2.64, 0.84, 0, 0.1, 0.07, 0.07, 0.068]),
    box("ind", [2.62, 0.98, 0.28, 0.08, 0.03, 0.045, 0.02]), box("plate", [2.66, 0.64, 0, 0.1, 0.05, 0.14, 0.01]),
    box("tail", [0.02, 0.64, 0.5, 0.1, 0.06, 0.07, 0.03]), box("ind", [0.02, 0.64, 0.38, 0.1, 0.04, 0.035, 0.02]),
    box("plate", [-0.02, 0.48, 0, 0.1, 0.06, 0.18, 0.01]),
  ],
};
BODY.Easybike = {  // the battery auto-rickshaw's front fairing
  lofts: [{ x0: 2.05, L: 0.72, N: 24, M: 40, top: [[0, 0.92], [0.25, 1.16], [0.45, 1.2], [0.62, 1.1], [0.72, 0.9]],
    bot: [[0, 0.46], [0.72, 0.5]], mid: [[0, 0.75], [0.72, 0.72]], wid: [[0, 0.36], [0.4, 0.38], [0.72, 0.32]],
    nt: 3.5, nb: 3, front: { R: 0.16, n: 2.4, y: 0.75 }, rear: { R: 0.08, n: 3, y: 0.75 } }],
  regions: [
    box("chrome", [2.77, 0.88, 0, 0.1, 0.085, 0.085, 0.08]), box("head", [2.77, 0.88, 0, 0.1, 0.062, 0.062, 0.06]),
    box("ind", [2.72, 1.05, 0.25, 0.06, 0.03, 0.04, 0.02]), box("plate", [2.78, 0.62, 0, 0.1, 0.05, 0.13, 0.01]),
  ],
};
BODY["Unknown-medium"] = {
  colour: NEUTRAL, surf: "metal",
  lofts: [{ L: 4.4, N: 60, M: 56, top: [[0, 0.9], [0.4, 0.98], [1.0, 1.12], [1.6, 1.44], [2.4, 1.48], [3.0, 1.3], [3.45, 0.98], [4.4, 0.78]],
    bot: [[0, 0.34], [0.5, 0.25], [3.9, 0.25], [4.4, 0.32]], mid: 0.7, wid: [[0, 0.8], [1, 0.87], [3.4, 0.87], [4.4, 0.8]],
    belt: [[0, 1.0], [4.4, 0.92]], nt: [[0, 4], [1.3, 3.0], [3.1, 3.0], [3.6, 4], [4.4, 4]], nb: 3.4, tumble: 0.24, shoulder: 0.03,
    front: { R: 0.4, n: 2.3, y: 0.55 }, rear: { R: 0.32, n: 2.4, y: 0.66 } }],
  arches: { xs: [0.95, 3.5], y: 0.31, R: 0.37, z: 0.5 },
  regions: [
    poly("trim", [[-1, -1], [6, -1], [6, 0.33], [-1, 0.33]]),
    poly("glass", [[1.0, 1.02], [3.35, 1.02], [2.6, 1.41], [1.5, 1.41]], { zmin: 0.3 }),
    poly("glass", [[2.5, 0.9], [3.6, 0.9], [3.6, 1.41], [2.5, 1.41]], { zlim: [0.35, 1.04] }),
    poly("glass", [[0.6, 0.95], [1.5, 0.95], [1.5, 1.41], [0.6, 1.41]], { zlim: [0.33, 0.98] }),
    box("head", [4.3, 0.7, 0, 0.15, 0.022, 0.62, 0.015]), box("tail", [0.08, 0.86, 0, 0.15, 0.022, 0.62, 0.015]),
  ],
};
BODY["Unknown-large"] = {
  colour: NEUTRAL, surf: "metal",
  lofts: [{ L: 9.3, N: 72, M: 48, top: [[0, 2.95], [0.4, 3.1], [8.6, 3.1], [9.3, 2.85]], bot: [[0, 0.5], [0.4, 0.42], [8.9, 0.42], [9.3, 0.5]],
    mid: 1.7, wid: 1.23, nt: 6, nb: 7, front: { R: 0.45, n: 2.6, y: 1.7 }, rear: { R: 0.3, n: 3, y: 1.7 } }],
  arches: { xs: [2.4, 7.3], y: 0.5, R: 0.6, z: 0.85 },
  regions: [
    poly("trim", [[-1, -1], [10, -1], [10, 0.55], [-1, 0.55]]),
    poly("glass", [[0.5, 1.7], [8.6, 1.7], [8.6, 2.62], [0.5, 2.62]], { zmin: 0.8 }),
    poly("glass", [[8.7, 1.5], [10, 1.5], [10, 2.68], [8.7, 2.68]], { zlim: [0, 1.05] }),
    box("head", [9.25, 1.0, 0, 0.2, 0.025, 0.95, 0.015]), box("tail", [0.05, 1.0, 0, 0.2, 0.025, 0.95, 0.015]),
  ],
};
BODY["Unknown-compact"] = {
  colour: NEUTRAL, surf: "metal",
  lofts: [{ L: 2.8, N: 40, M: 48, top: [[0, 1.55], [0.3, 1.7], [2.3, 1.7], [2.8, 1.2]], bot: [[0, 0.3], [2.8, 0.32]], mid: 0.85,
    wid: [[0, 0.62], [0.4, 0.67], [2.3, 0.67], [2.8, 0.58]], belt: 1.0, nt: 4.2, nb: 3.4, tumble: 0.08,
    front: { R: 0.35, n: 2.4, y: 0.85 }, rear: { R: 0.22, n: 3, y: 0.95 } }],
  regions: [
    poly("trim", [[-1, -1], [4, -1], [4, 0.36], [-1, 0.36]]),
    poly("glass", [[0.3, 1.04], [2.4, 1.04], [2.55, 1.5], [0.35, 1.5]], { zmin: 0.3 }),
    poly("glass", [[2.45, 1.0], [3.2, 1.0], [3.2, 1.55], [2.45, 1.55]], { zlim: [0.15, 0.68] }),
    box("head", [2.74, 0.72, 0, 0.12, 0.022, 0.45, 0.015]), box("tail", [0.04, 0.72, 0, 0.12, 0.022, 0.45, 0.015]),
  ],
};
BODY["Unknown-small"] = {
  colour: NEUTRAL, surf: "metal",
  lofts: [{ x0: 0.15, L: 1.7, N: 32, M: 40, top: [[0, 1.05], [0.4, 1.45], [1.0, 1.55], [1.45, 1.3], [1.7, 0.95]],
    bot: [[0, 0.52], [1.7, 0.5]], mid: 0.85, wid: [[0, 0.24], [0.6, 0.3], [1.2, 0.3], [1.7, 0.22]], nt: 2.6, nb: 2.6,
    front: { R: 0.35, n: 2.2, y: 0.8 }, rear: { R: 0.4, n: 2.2, y: 0.85 } }],
  regions: [
    box("glass", [1.45, 1.25, 0, 0.3, 0.16, 0.3, 0.05]),
    box("head", [1.84, 0.85, 0, 0.05, 0.05, 0.07, 0.03]), box("tail", [0.15, 0.9, 0, 0.05, 0.04, 0.08, 0.02]),
  ],
};
const BODY_IDS = Object.fromEntries(Object.keys(BODY).map((k, i) => [k, i + 1]));
function body(P, kind, colour) {                      // the shell(s) of a body, tagged with its id for the shader
  const B = BODY[kind];
  for (const S of B.lofts) P.add(loft(S), colour ?? B.colour ?? "paint", B.surf, { mid: BODY_IDS[kind], kind: 0 });
  return B.lofts[0];
}

/* ------------------------------------------------------------------ the models (P = parts, k = variant) */
const MODELS = {};
MODELS.Car = (P) => {
  body(P, "Car"); mirrors(P, 3.08, 1.07, 0.85);
  liners(P, [0.95, 3.55], 0.31, 0.37, 0.5, 0.84);
  wheelsAt(P, [0.95, 3.55], 0.31, 0.72, { w: 0.195, style: "alloy", spokes: 5 });
};
MODELS.MPV = (P) => {
  body(P, "MPV"); mirrors(P, 3.86, 1.17, 0.86);
  liners(P, [0.84, 3.66], 0.32, 0.38, 0.5, 0.84);
  wheelsAt(P, [0.84, 3.66], 0.32, 0.72, { w: 0.2, style: "alloy", spokes: 6 });
};
MODELS.Pickup = (P) => {
  const W = 1.78, xr = 1.1, R = 0.36;
  body(P, "Pickup"); mirrors(P, 3.42, 1.24, 0.89, C.trim);
  liners(P, [4.12], 0.38, 0.42, 0.55, 0.86);
  // load bed: sides with the rear arch, front wall, tailgate, floor, dark chassis under it
  const side = smooth(extrude(outline([[0.02, 0.46, 0.03], { arch: [xr, 0.38, 0.42, 0.46] }, [2.22, 0.46, 0.03], [2.22, 1.13, 0.03], [0.02, 1.13, 0.03]]), 0.08, 0.03, { seg: 3 }));
  side.translate(0, 0, W / 2 - 0.04);
  P.add(side, "paint", null, { mirror: true, regions: [wells([xr], 0.38, 0.42)] });
  P.add(rbox(0.08, 0.64, W, 0.03, [2.19, 0.82, 0]), "paint");
  P.add(rbox(0.08, 0.64, W, 0.03, [0.05, 0.82, 0]), "paint");
  P.add(rbox(2.1, 0.06, W - 0.12, 0.01, [1.12, 0.79, 0]), 0x2b2e32, "matte");
  P.add(rbox(2.1, 0.3, W - 0.2, 0.02, [1.12, 0.6, 0]), C.trim, "trim");
  for (const z of [-0.45, 0, 0.45]) P.add(rbox(2.0, 0.02, 0.05, 0, [1.12, 0.825, z]), 0x3a3e43, "steel");
  P.add(rbox(0.04, 0.03, W - 0.2, 0.01, [0.0, 1.05, 0]), C.chrome, "chrome");
  P.add(rbox(0.05, 0.3, 0.12, 0.02, [0.02, 0.88, 0.8]), C.tail, "tail", { mirror: true });
  P.add(rbox(0.05, 0.08, 0.12, 0.02, [0.02, 0.68, 0.8]), C.amber, "ind", { mirror: true });
  P.add(rbox(0.04, 0.12, 0.42, 0.01, [0.0, 0.6, 0]), C.plate, "plate");
  P.add(rbox(0.16, 0.16, W + 0.04, 0.06, [4.98, 0.5, 0]), 0x8d9399, "steel");
  P.add(rbox(0.04, 0.11, 0.42, 0.01, [5.075, 0.52, 0]), C.plate, "plate");
  wheelsAt(P, [xr, 4.12], R, 0.74, { w: 0.22, style: "steel", spokes: 6, rimColour: 0x9da3aa });
};
MODELS.Leguna = (P) => {
  body(P, "Leguna"); mirrors(P, 3.3, 1.24, 0.8, C.trim);
  liners(P, [0.72, 3.02], 0.3, 0.36, 0.5, 0.78);
  for (const sd of [1, -1]) P.add(rod([-0.03, 0.9, sd * 0.68], [-0.03, 1.85, sd * 0.68], 0.016), C.chrome, "chrome");
  P.add(rbox(0.28, 0.04, 1.3, 0.015, [-0.1, 0.42, 0]), C.steel, "steel");
  for (const z of [-0.6, 0.6]) P.add(rod([0.3, 2.1, z], [2.7, 2.1, z], 0.018), C.steel, "steel");
  for (const x of [0.5, 1.5, 2.5]) P.add(rod([x, 2.1, -0.6], [x, 2.1, 0.6], 0.015), C.steel, "steel");
  for (const x of [0.5, 2.5]) for (const z of [-0.6, 0.6]) P.add(rod([x, 2.0, z], [x, 2.1, z], 0.015), C.steel, "steel");
  wheelsAt(P, [0.72, 3.02], 0.3, 0.66, { w: 0.18, style: "steel", spokes: 6 });
};
MODELS.Bus = (P) => {
  body(P, "Bus");
  liners(P, [2.6, 8.55], 0.5, 0.6, 0.85, 1.22);
  P.add(rbox(1.0, 0.16, 0.9, 0.06, [4.5, 3.24, 0]), 0xd9dcdf, "satin"); P.add(rbox(0.8, 0.14, 0.8, 0.05, [7.6, 3.23, 0]), 0xd9dcdf, "satin");
  for (const sd of [1, -1]) {
    P.add(rod([10.85, 2.75, sd * 1.18], [11.35, 2.62, sd * 1.32], 0.025), C.trim, "trim");
    P.add(rbox(0.07, 0.38, 0.2, 0.03, [11.38, 2.4, sd * 1.32]), C.trim, "trim");
  }
  wheelsAt(P, [8.55], 0.5, 1.02, { w: 0.3, style: "steel", spokes: 8, rim: 0.6 });
  wheelsAt(P, [2.6], 0.5, 0.92, { w: 0.52, style: "steel", spokes: 8, rim: 0.6 });
};
MODELS.Truck = (P) => {
  const W = 2.42, xr = 2.3, xf = 6.95, R = 0.5;
  body(P, "Truck");
  for (const sd of [1, -1]) {
    P.add(rod([7.9, 2.5, sd * 1.12], [8.1, 2.45, sd * 1.36], 0.022), C.trim, "trim");
    P.add(rbox(0.06, 0.34, 0.16, 0.025, [8.12, 2.26, sd * 1.36]), C.trim, "trim");
    const g = arcShell(0.6, 0.34, 10, 170, 14); g.translate(xf, R, sd * 1.02); P.add(g, C.trim, "trim");
  }
  P.add(rbox(0.35, 0.05, 0.25, 0.015, [6.6, 0.98, 1.05]), C.steel, "steel", { mirror: true });
  P.add(rbox(0.22, 0.26, W + 0.02, 0.06, [8.02, 0.92, 0]), 0x2a2d31, "trim");
  P.add(rbox(0.04, 0.12, 0.5, 0.01, [8.14, 0.92, 0]), C.plate, "plate");
  for (const z of [-0.45, 0.45]) P.add(rbox(7.6, 0.22, 0.12, 0.03, [4.1, 0.82, z]), C.trim, "trim");
  P.add(rod([4.4, 0.72, -1.0], [5.3, 0.72, -1.0], 0.24, 18, true), C.steel, "steel");
  // the wooden body: floor, planked walls with posts, a tall headboard that leans over the cab
  P.add(rbox(5.9, 0.12, W, 0.03, [3.2, 1.08, 0]), C.woodDark, "wood");
  P.add(rbox(5.8, 0.04, W - 0.14, 0.01, [3.2, 1.16, 0]), C.wood, "wood");
  for (const sd of [1, -1]) {
    P.add(rbox(5.9, 1.42, 0.08, 0.035, [3.2, 1.86, sd * (W / 2 - 0.04)]), "paint");
    for (const y of [1.42, 1.72, 2.02, 2.3]) P.add(rbox(5.86, 0.03, 0.016, 0.006, [3.2, y, sd * (W / 2 + 0.002)]), "paintDark");
    for (const x of [0.32, 1.5, 2.68, 3.86, 5.04, 6.1]) P.add(rbox(0.08, 1.46, 0.035, 0.015, [x, 1.86, sd * (W / 2 + 0.008)]), C.steel, "steel");
    P.add(rbox(5.94, 0.08, 0.11, 0.03, [3.2, 2.58, sd * (W / 2 - 0.03)]), 0xe0b01c, "fixed", { kind: 1 });
  }
  P.add(rbox(0.09, 1.42, W, 0.035, [0.29, 1.86, 0]), "paint");
  P.add(rbox(0.016, 0.03, W - 0.1, 0.006, [0.24, 1.6, 0]), "paintDark"); P.add(rbox(0.016, 0.03, W - 0.1, 0.006, [0.24, 2.1, 0]), "paintDark");
  P.add(rbox(0.1, 2.32, W, 0.04, [6.12, 2.24, 0]), "paint");
  P.add(slab(sq(6.02, 6.62, -W / 2, W / 2, 0.1), 3.18, 0.16, 0.05), "paint");
  P.add(rbox(0.04, 0.12, W - 0.1, 0.015, [6.63, 3.26, 0]), 0xe0b01c, "fixed", { kind: 1 });
  P.add(rbox(0.05, 0.14, 0.22, 0.02, [0.25, 0.98, 1.0]), C.tail, "tail", { mirror: true });
  P.add(rbox(0.05, 0.07, 0.22, 0.02, [0.25, 0.85, 1.0]), C.amber, "ind", { mirror: true });
  P.add(rbox(0.04, 0.12, 0.5, 0.01, [0.24, 0.94, 0]), C.plate, "plate");
  wheelsAt(P, [xf], R, 1.02, { w: 0.3, style: "steel", spokes: 8, rim: 0.6, rimColour: 0x7e858c });
  wheelsAt(P, [xr], R, 0.92, { w: 0.54, style: "steel", spokes: 8, rim: 0.6, rimColour: 0x7e858c });
};
MODELS.CNG = (P) => {
  const S = body(P, "CNG"), xr = 0.42, xf = 2.3, R = 0.235;
  liners(P, [xr], 0.235, 0.27, 0.45, 0.66);
  grille(P, S, 0.24, 1.58, 0.97, 1.55, 0.085, 0x23683f);
  grille(P, S, 1.74, 2.28, 1.02, 1.55, 0.085, 0x23683f);
  const fg = arcShell(0.3, 0.18, 15, 165, 14); fg.translate(xf, R, 0); P.add(fg, C.cng, "fixed");
  for (const sd of [1, -1]) P.add(rod([xf, R, sd * 0.07], [2.42, 0.56, sd * 0.07], 0.02), C.steel, "steel");
  thinWheel(P, xf, R, 0.055);
  wheelsAt(P, [xr], R, 0.56, { w: 0.11, style: "steel", spokes: 4, rim: 0.55 });
};
MODELS.Easybike = (P, k) => {
  const W = 1.12;
  body(P, "Easybike");
  P.add(rbox(2.25, 0.08, W - 0.04, 0.03, [1.2, 0.42, 0]), 0x2a2d31, "trim");
  for (const sd of [1, -1]) P.add(rbox(1.8, 0.36, 0.05, 0.025, [0.95, 0.64, sd * (W / 2 - 0.025)]), "paint");
  P.add(rbox(0.05, 0.36, W, 0.025, [0.05, 0.64, 0]), "paint");
  P.add(rbox(0.46, 0.1, W - 0.12, 0.045, [0.34, 0.84, 0]), 0x7a1f26, "satin");
  P.add(rbox(0.08, 0.4, W - 0.12, 0.035, [0.1, 1.06, 0]), 0x7a1f26, "satin");
  P.add(rbox(0.42, 0.1, W - 0.12, 0.045, [1.44, 0.84, 0]), 0x7a1f26, "satin");
  P.add(rbox(0.08, 0.4, W - 0.12, 0.035, [1.68, 1.06, 0]), 0x7a1f26, "satin");
  P.add(rbox(0.32, 0.1, 0.44, 0.045, [1.98, 0.9, 0]), C.seat, "satin");
  P.add(rbox(0.02, 0.48, 0.84, 0.01, [2.56, 1.44, 0]), C.glass, "glass");
  for (const sd of [1, -1]) P.add(rod([2.58, 1.12, sd * 0.43], [2.55, 1.76, sd * 0.45], 0.016), C.steel, "steel");
  for (const x of [0.08, 1.74]) for (const sd of [1, -1]) P.add(rod([x, 0.8, sd * (W / 2 - 0.02)], [x, 1.76, sd * (W / 2 - 0.02)], 0.016), C.steel, "steel");
  P.add(slab(sq(-0.02, 2.7, -0.6, 0.6, 0.16), 1.76, 0.07, 0.03), "paint");
  P.add(rod([2.36, 1.08, -0.3], [2.36, 1.08, 0.3], 0.014), C.trim, "trim");
  for (const sd of [1, -1]) P.add(rod([2.44, 0.24, sd * 0.06], [2.4, 1.05, sd * 0.06], 0.018), C.steel, "steel");
  P.add(rbox(0.04, 0.08, 0.1, 0.02, [0.03, 0.72, 0.45]), C.tail, "tail", { mirror: true });
  P.add(rbox(0.04, 0.05, 0.08, 0.02, [0.03, 0.6, 0.45]), C.amber, "ind", { mirror: true });
  P.add(rbox(0.03, 0.1, 0.3, 0.01, [0.02, 0.56, 0]), C.plate, "plate");
  for (const sd of [1, -1]) { const g = arcShell(0.31, 0.14, 15, 160, 12); g.translate(0.55, 0.26, sd * 0.5); P.add(g, "paintDark"); }
  human(P, { hip: [1.98, 1.0], chest: [2.04, 1.5], head: [2.1, 1.7], hands: [[2.36, 1.1, 0.27], [2.36, 1.1, -0.27]],
    knees: [[2.3, 1.0, 0.14], [2.3, 1.0, -0.14]], feet: [[2.4, 0.52, 0.12], [2.4, 0.52, -0.12]] }, { shirt: pick(SHIRTS, k + 1), pants: pick(PANTS, k) });
  thinWheel(P, 2.42, 0.25, 0.05);
  wheelsAt(P, [0.55], 0.26, 0.5, { w: 0.12, style: "steel", spokes: 5, rim: 0.55 });
};
MODELS.Motorbike = (P, k) => {     // a 100-150 cc commuter bike and its helmeted rider
  const R = 0.3, xr = 0.33, xf = 1.62;
  thinWheel(P, xr, R, 0.055); thinWheel(P, xf, R, 0.05, { disc: true });
  P.add(rbox(0.4, 0.28, 0.24, 0.06, [0.98, 0.45, 0]), 0x4b5057, "steel");
  P.add(rbox(0.18, 0.16, 0.27, 0.05, [0.78, 0.42, 0]), 0x33373c, "steel");
  P.add(rod([xr, R, 0.07], [0.86, 0.46, 0.07], 0.024), C.trim, "trim", { mirror: true });
  P.add(rod([0.33, 0.34, 0.1], [0.36, 0.78, 0.1], 0.026), C.chrome, "chrome", { mirror: true });
  P.add(smooth(extrude(outline([[0.84, 0.74, 0.1], [1.36, 0.8, 0.1], [1.26, 1.0, 0.12], [0.92, 0.96, 0.14]]), 0.34, 0.1, { seg: 4, curve: 10 })), "paint");
  P.add(smooth(extrude(outline([[0.1, 0.74, 0.06], [0.86, 0.66, 0.06], [0.9, 0.84, 0.06], [0.24, 0.92, 0.06], [0.06, 0.88, 0.06]]), 0.24, 0.06, { seg: 3, curve: 8 })), "paint");
  P.add(smooth(extrude(outline([[0.3, 0.88, 0.06], [0.92, 0.93, 0.06], [0.92, 1.0, 0.06], [0.34, 0.99, 0.06]]), 0.27, 0.06, { seg: 3, curve: 8 })), C.seat, "satin");
  P.add(rod([xf, R, 0.075], [1.44, 0.98, 0.075], 0.022), C.chrome, "chrome", { mirror: true });
  P.add(smooth(extrude(outline([[1.4, 0.86, 0.06], [1.58, 0.9, 0.06], [1.56, 1.1, 0.06], [1.42, 1.12, 0.06]]), 0.24, 0.06, { seg: 3, curve: 8 })), "paint");
  P.add(discX(0.065, 0.03, [1.585, 1.0, 0]), C.head, "head");
  P.add(rod([1.38, 1.12, -0.36], [1.38, 1.12, 0.36], 0.013), C.trim, "trim");
  P.add(rod([1.38, 1.12, 0.27], [1.38, 1.12, 0.37], 0.02), 0x111111, "rubber", { mirror: true });
  P.add(rod([1.38, 1.13, 0.24], [1.35, 1.3, 0.28], 0.008), C.chrome, "chrome", { mirror: true });
  P.add(ball(0.05, [1.35, 1.32, 0.28], [0.5, 0.7, 1.2], 8), C.trim, "trim", { mirror: true });
  P.add(ball(0.022, [1.52, 0.98, 0.13], [1.3, 1, 1], 8), C.amber, "ind", { mirror: true });
  P.add(ball(0.02, [0.08, 0.84, 0.1], [1.3, 1, 1], 8), C.amber, "ind", { mirror: true });
  const fm = arcShell(0.34, 0.1, 15, 115, 12); fm.translate(xf, R, 0); P.add(fm, "paint");
  const rm = arcShell(0.35, 0.12, 60, 170, 12); rm.translate(xr, R, 0); P.add(rm, C.trim, "trim");
  P.add(rod([0.92, 0.32, 0.16], [0.56, 0.36, 0.17], 0.03), C.chrome, "chrome");
  P.add(rod([0.56, 0.37, 0.17], [0.12, 0.52, 0.18], 0.05, 12, true), C.chrome, "chrome");
  P.add(rbox(0.04, 0.05, 0.12, 0.015, [0.07, 0.86, 0]), C.tail, "tail");
  P.add(rbox(0.02, 0.12, 0.18, 0.005, [0.08, 0.72, 0]), C.plate, "plate");
  P.add(rod([0.86, 0.42, -0.24], [0.86, 0.42, 0.24], 0.012), C.steel, "steel");
  human(P, { hip: [0.62, 1.02], chest: [0.86, 1.45], head: [0.98, 1.64], hands: [[1.36, 1.12, 0.32], [1.36, 1.12, -0.32]],
    knees: [[1.06, 0.86, 0.2], [1.06, 0.86, -0.2]], feet: [[0.86, 0.45, 0.2], [0.86, 0.45, -0.2]] },
  { shirt: pick(SHIRTS, k), pants: pick(PANTS, k + 1), helmet: pick(HELMETS, k) });
};
MODELS.Bicycle = (P, k) => {
  const R = 0.34, xr = 0.36, xf = 1.44, bb = [0.84, 0.32], seat = [0.7, 0.86], head = [1.27, 0.9];
  thinWheel(P, xr, R, 0.02, { wire: true }); thinWheel(P, xf, R, 0.02, { wire: true });
  for (const [a, b] of [[bb, seat], [seat, head], [bb, [1.25, 0.8]]]) P.add(rod([a[0], a[1], 0], [b[0], b[1], 0], 0.018), "paint");
  for (const sd of [1, -1]) {
    P.add(rod([bb[0], bb[1], sd * 0.03], [xr, R, sd * 0.05], 0.012), "paint");
    P.add(rod([seat[0], seat[1], sd * 0.02], [xr, R, sd * 0.05], 0.011), "paint");
    P.add(rod([head[0], head[1], sd * 0.03], [xf, R, sd * 0.045], 0.014), "paint");
  }
  P.add(rod([1.27, 0.9, 0], [1.24, 1.03, 0], 0.016), C.steel, "steel");
  P.add(rod([1.23, 1.03, -0.28], [1.23, 1.03, 0.28], 0.012), C.steel, "steel");
  P.add(rod([1.23, 1.03, 0.2], [1.23, 1.03, 0.29], 0.018), 0x111111, "rubber", { mirror: true });
  P.add(rbox(0.24, 0.05, 0.13, 0.02, [0.68, 0.9, 0]), C.seat, "satin");
  P.add(rbox(0.02, 0.04, 0.06, 0.008, [0.24, 0.62, 0]), C.tail, "tail");
  P.add(new THREE.CylinderGeometry(0.09, 0.09, 0.02, 14).rotateX(Math.PI / 2).translate(bb[0], bb[1], 0.06), 0x555a60, "steel");
  human(P, { hip: [0.66, 0.98], chest: [0.82, 1.48], head: [0.9, 1.68], hands: [[1.23, 1.04, 0.26], [1.23, 1.04, -0.26]],
    knees: [[1.0, 0.8, 0.13], [0.92, 0.9, -0.13]], feet: [[0.96, 0.27, 0.12], [0.74, 0.4, -0.12]] }, { shirt: pick(SHIRTS, k + 3), pants: pick(PANTS, k) });
};
function pullerFront(P, k, x0) {                    // a cycle rickshaw's or van's front: wheel, fork, frame, saddle, the puller
  const Rw = 0.33, xf = x0 + 0.62;
  thinWheel(P, xf, Rw, 0.022, { wire: true });
  P.add(rod([xf, Rw, 0.04], [x0 + 0.5, 1.0, 0.04], 0.016), C.steel, "steel", { mirror: true });
  P.add(rod([x0 + 0.5, 1.0, 0], [x0 + 0.46, 1.1, 0], 0.018), C.steel, "steel");
  P.add(rod([x0 + 0.44, 1.1, -0.32], [x0 + 0.44, 1.1, 0.32], 0.013), C.steel, "steel");
  P.add(rod([x0 + 0.5, 0.98, 0], [x0 + 0.24, 0.94, 0], 0.022), "paintDark");
  P.add(rod([x0 + 0.24, 0.96, 0], [x0 - 0.45, 0.42, 0], 0.025), "paintDark");
  P.add(rod([x0 + 0.24, 0.96, 0], [x0 + 0.12, 0.38, 0], 0.022), "paintDark");
  P.add(rbox(0.24, 0.06, 0.15, 0.025, [x0 + 0.2, 1.0, 0]), C.seat, "satin");
  const fm = arcShell(0.37, 0.08, 20, 120, 12); fm.translate(xf, Rw, 0); P.add(fm, "paintDark");
  human(P, { hip: [x0 + 0.18, 1.06], chest: [x0 + 0.32, 1.54], head: [x0 + 0.38, 1.74], hands: [[x0 + 0.44, 1.11, 0.3], [x0 + 0.44, 1.11, -0.3]],
    knees: [[x0 + 0.5, 0.86, 0.13], [x0 + 0.42, 0.98, -0.13]], feet: [[x0 + 0.42, 0.33, 0.12], [x0 + 0.2, 0.48, -0.12]] },
  { shirt: pick([0xe8e4d8, 0x9aa4ae, 0x6b7a5a, 0xc8b48a], k), pants: pick(LUNGI, k), shins: true, shoes: C.skin });
}
MODELS.Rickshaw = (P, k) => {      // a Dhaka cycle rickshaw: folding hood (the vehicle's colour), painted seat box, art panel
  const Rw = 0.33, xr = 0.55;
  pullerFront(P, k, 1.58);
  for (const sd of [1, -1]) thinWheel(P, xr, Rw, 0.022, { wire: true, z: sd * 0.5 });
  P.add(rod([xr, Rw, -0.5], [xr, Rw, 0.5], 0.02), C.steel, "steel");
  P.add(rbox(0.86, 0.42, 0.96, 0.06, [0.62, 0.7, 0]), 0x1f6f9a, "fixed", { kind: 1 });
  P.add(rbox(0.02, 0.34, 0.8, 0.01, [0.18, 0.7, 0]), 0xf1c232, "fixed", { kind: 1 });
  for (const [z, c] of [[-0.24, 0xc0262d], [0, 0x2b7a3d], [0.24, 0xd8452b]]) P.add(rbox(0.02, 0.2, 0.18, 0.02, [0.168, 0.7, z]), c, "fixed", { kind: 1 });
  P.add(rbox(0.56, 0.12, 0.98, 0.055, [0.62, 0.97, 0]), 0xa3192b, "satin");
  P.add(rbox(0.1, 0.44, 0.98, 0.045, [0.3, 1.22, 0]), 0xa3192b, "satin");
  P.add(rbox(0.46, 0.04, 0.8, 0.015, [1.28, 0.5, 0]), C.wood, "wood");
  P.add(rbox(0.02, 0.05, 0.08, 0.01, [0.16, 0.55, 0.4]), C.tail, "tail", { mirror: true });
  for (const sd of [1, -1]) { const g = arcShell(0.37, 0.1, 30, 150, 12); g.translate(xr, Rw, sd * 0.5); P.add(g, "paintDark"); }
  const hx = 0.55, hy = 1.3, HR = 0.56, a0 = 25, a1 = 196;
  const hood = arcShell(HR, 1.04, a0, a1, 22); hood.translate(hx, hy, 0); P.add(hood, "paint");
  const side = new THREE.CircleGeometry(HR, 18, a0 * Math.PI / 180, (a1 - a0) * Math.PI / 180); side.translate(hx, hy, 0.52);
  P.add(side, "paintDark", null, { mirror: true });
  for (const a of [55, 95, 135, 175]) {
    const c = Math.cos(a * Math.PI / 180) * (HR + 0.012), s = Math.sin(a * Math.PI / 180) * (HR + 0.012);
    P.add(rod([hx + c, hy + s, -0.53], [hx + c, hy + s, 0.53], 0.012, 6), 0x111316, "trim");
  }
  for (const [i, c] of [0xc0262d, 0xf1c232, 0x2b7a3d, 0x1f5fa8, 0xc0262d, 0xf1c232, 0x2b7a3d].entries()) {
    P.add(rbox(0.06, 0.06, 0.14, 0.025, [hx + HR * Math.cos(a0 * Math.PI / 180), hy + HR * Math.sin(a0 * Math.PI / 180), -0.45 + i * 0.15]), c, "fixed", { kind: 1 });
  }
};
MODELS.Van = (P, k) => {           // a cycle van: the puller's front and a flat wooden deck
  const Rw = 0.33, xr = 0.6;
  pullerFront(P, k, 1.7);
  for (const sd of [1, -1]) thinWheel(P, xr, Rw, 0.022, { wire: true, z: sd * 0.52 });
  P.add(rod([xr, Rw, -0.52], [xr, Rw, 0.52], 0.02), C.steel, "steel");
  P.add(rbox(1.3, 0.06, 1.16, 0.015, [0.68, 0.6, 0]), C.wood, "wood");
  for (const z of [-0.4, -0.2, 0, 0.2, 0.4]) P.add(rbox(1.3, 0.005, 0.01, 0, [0.68, 0.632, z]), C.woodDark, "wood");
  for (const sd of [1, -1]) P.add(rbox(1.3, 0.1, 0.04, 0.015, [0.68, 0.68, sd * 0.56]), "paint");
  P.add(rbox(0.04, 0.1, 1.16, 0.015, [0.04, 0.68, 0]), "paint");
  P.add(rbox(1.2, 0.08, 0.5, 0.02, [0.7, 0.5, 0]), "paintDark");
  P.add(rbox(0.02, 0.05, 0.08, 0.01, [0.02, 0.66, 0.42]), C.tail, "tail", { mirror: true });
};
MODELS.Wheelbarrow = (P, k) => {   // a hand cart (thela gari) pushed by a man walking behind it
  P.add(rbox(1.05, 0.05, 0.74, 0.015, [0.98, 0.56, 0]), C.wood, "wood");
  for (const z of [-0.24, 0, 0.24]) P.add(rbox(1.05, 0.004, 0.01, 0, [0.98, 0.587, z]), C.woodDark, "wood");
  for (const sd of [1, -1]) P.add(rod([1.5, 0.52, sd * 0.33], [0.3, 0.86, sd * 0.3], 0.02), C.woodDark, "wood");
  for (const sd of [1, -1]) P.add(rbox(1.05, 0.08, 0.04, 0.015, [0.98, 0.62, sd * 0.37]), "paint");
  for (const sd of [1, -1]) thinWheel(P, 1.0, 0.28, 0.03, { z: sd * 0.43, wire: true });
  P.add(rod([1.0, 0.28, -0.43], [1.0, 0.28, 0.43], 0.02), C.steel, "steel");
  human(P, { hip: [0.12, 0.92], chest: [0.24, 1.42], head: [0.3, 1.63], hands: [[0.32, 0.86, 0.3], [0.32, 0.86, -0.3]],
    knees: [[0.26, 0.5, 0.11], [0.02, 0.5, -0.11]], feet: [[0.32, 0.06, 0.11], [-0.12, 0.08, -0.11]] },
  { shirt: pick([0xe8e4d8, 0x9aa4ae, 0x6b7a5a], k), pants: pick(LUNGI, k + 1), shins: true, shoes: C.skin });
};
MODELS.Bhotbhoti = (P, k) => {     // a locally built engine van (Nasimon / Karimon): wooden deck, exposed diesel engine
  P.add(rbox(3.3, 0.1, 0.9, 0.03, [1.75, 0.6, 0]), "paintDark");
  P.add(rbox(2.5, 0.08, 1.56, 0.02, [1.3, 0.72, 0]), C.wood, "wood");
  for (const z of [-0.52, -0.26, 0, 0.26, 0.52]) P.add(rbox(2.5, 0.005, 0.012, 0, [1.3, 0.762, z]), C.woodDark, "wood");
  for (const sd of [1, -1]) P.add(rbox(2.5, 0.22, 0.05, 0.02, [1.3, 0.87, sd * 0.78]), "paint");
  P.add(rbox(0.05, 0.22, 1.56, 0.02, [0.06, 0.87, 0]), "paint");
  P.add(rbox(0.5, 0.42, 0.6, 0.08, [3.05, 0.88, 0]), "paint");
  P.add(rbox(0.12, 0.5, 0.66, 0.03, [3.38, 0.92, 0]), 0x2a2d31, "steel");
  for (let y = 0.74; y < 1.12; y += 0.06) P.add(rbox(0.02, 0.015, 0.6, 0, [3.445, y, 0]), 0x6b7178, "steel");
  P.add(new THREE.CylinderGeometry(0.24, 0.24, 0.07, 22).rotateX(Math.PI / 2).translate(2.95, 0.9, 0.34), 0x3a3f45, "steel");
  P.add(rod([3.1, 1.08, -0.2], [3.1, 1.6, -0.2], 0.035, 10, true), 0x2b2b2b, "steel");
  P.add(rbox(0.36, 0.08, 0.5, 0.03, [2.62, 0.92, 0]), C.seat, "satin");
  P.add(rod([2.95, 0.8, 0], [2.82, 1.2, 0], 0.025), C.steel, "steel");
  P.add(new THREE.TorusGeometry(0.17, 0.016, 6, 22).rotateY(Math.PI / 2).rotateZ(0.5).translate(2.8, 1.24, 0), 0x1a1a1a, "rubber");
  P.add(discX(0.06, 0.03, [3.46, 1.18, 0.24]), C.head, "head", { mirror: true });
  P.add(rbox(0.03, 0.05, 0.08, 0.01, [0.04, 0.8, 0.6]), C.tail, "tail", { mirror: true });
  human(P, { hip: [2.58, 1.0], chest: [2.62, 1.5], head: [2.66, 1.7], hands: [[2.78, 1.26, 0.15], [2.78, 1.26, -0.15]],
    knees: [[2.95, 1.0, 0.16], [2.95, 1.0, -0.16]], feet: [[3.0, 0.66, 0.16], [3.0, 0.66, -0.16]] },
  { shirt: pick([0xe8e4d8, 0x9aa4ae, 0x6b7a5a], k + 1), pants: pick(LUNGI, k), shins: true, shoes: C.skin });
  wheelsAt(P, [0.75], 0.34, 0.68, { w: 0.18, style: "steel", spokes: 6, rimColour: 0x7e858c });
  wheelsAt(P, [2.98], 0.32, 0.6, { w: 0.16, style: "steel", spokes: 6, rimColour: 0x7e858c });
};
MODELS.PowerTiller = (P, k) => {   // a two-wheel tractor pulling a trailer, the driver on the trailer's front
  P.add(rbox(0.52, 0.36, 0.42, 0.08, [2.55, 0.82, 0]), 0xb3261e, "fixed", { kind: 1 });
  P.add(rbox(0.2, 0.42, 0.46, 0.04, [2.88, 0.84, 0]), 0x2a2d31, "steel");
  for (let y = 0.68; y < 1.02; y += 0.05) P.add(rbox(0.02, 0.012, 0.42, 0, [2.985, y, 0]), 0x6b7178, "steel");
  P.add(discX(0.05, 0.03, [2.99, 1.08, 0]), C.head, "head");
  P.add(rod([2.5, 1.0, 0.1], [2.5, 1.36, 0.1], 0.03, 10, true), 0x2b2b2b, "steel");
  P.add(rbox(0.3, 0.22, 0.3, 0.05, [2.5, 0.5, 0]), 0x3a3f45, "steel");
  for (const sd of [1, -1]) P.add(rod([2.36, 0.86, sd * 0.18], [1.5, 1.04, sd * 0.36], 0.018), C.steel, "steel");
  P.add(rbox(1.7, 0.32, 1.2, 0.05, [0.85, 0.78, 0]), "paint");
  P.add(rbox(1.62, 0.04, 1.12, 0.015, [0.85, 0.95, 0]), C.woodDark, "wood");
  P.add(rbox(0.3, 0.08, 0.5, 0.03, [1.6, 0.98, 0]), C.seat, "satin");
  P.add(rod([1.7, 0.7, 0], [2.4, 0.5, 0], 0.035), C.steel, "steel");
  P.add(rbox(0.03, 0.05, 0.08, 0.01, [0.0, 0.8, 0.5]), C.tail, "tail", { mirror: true });
  human(P, { hip: [1.58, 1.06], chest: [1.66, 1.56], head: [1.72, 1.76], hands: [[1.55, 1.05, 0.36], [1.55, 1.05, -0.36]],
    knees: [[1.9, 1.02, 0.16], [1.9, 1.02, -0.16]], feet: [[1.95, 0.62, 0.16], [1.95, 0.62, -0.16]] },
  { shirt: pick([0xe8e4d8, 0x9aa4ae, 0x6b7a5a], k), pants: pick(LUNGI, k + 2), shins: true, shoes: C.skin });
  wheelsAt(P, [2.55], 0.36, 0.42, { w: 0.18, style: "steel", spokes: 6, rimColour: 0xb3261e });
  wheelsAt(P, [0.75], 0.3, 0.66, { w: 0.16, style: "steel", spokes: 6 });
};
MODELS.Pedestrian = (P, k) => {
  human(P, { hip: [0.25, 0.92], chest: [0.28, 1.4], head: [0.3, 1.6], hands: [[0.4, 0.84, 0.24], [0.1, 0.86, -0.24]],
    knees: [[0.38, 0.5, 0.1], [0.14, 0.5, -0.1]], feet: [[0.44, 0.06, 0.1], [0.02, 0.08, -0.1]] }, { shirt: pick(SHIRTS, k + 2), pants: pick(PANTS, k + 3) });
};
/* unidentified: smooth generic shells in plain silver, no make-specific details; a white light strip at the front and
   a red one at the back so the direction still reads */
MODELS["Unknown-medium"] = (P) => {
  body(P, "Unknown-medium");
  liners(P, [0.95, 3.5], 0.31, 0.37, 0.5, 0.86);
  wheelsAt(P, [0.95, 3.5], 0.31, 0.73, { w: 0.2, style: "plain" });
};
MODELS["Unknown-large"] = (P) => {
  body(P, "Unknown-large");
  liners(P, [2.4, 7.3], 0.5, 0.6, 0.85, 1.2);
  wheelsAt(P, [7.3], 0.5, 1.0, { w: 0.3, style: "plain", rim: 0.6 });
  wheelsAt(P, [2.4], 0.5, 0.92, { w: 0.5, style: "plain", rim: 0.6 });
};
MODELS["Unknown-compact"] = (P) => {
  body(P, "Unknown-compact");
  for (const [x, z] of [[0.5, 0.52], [0.5, -0.52], [2.25, 0.42], [2.25, -0.42]]) {
    const t = new THREE.TorusGeometry(0.17, 0.055, 8, 24); t.translate(x, 0.225, z); P.add(t, C.tyre, "rubber");
  }
};
MODELS["Unknown-small"] = (P) => {
  body(P, "Unknown-small");
  thinWheel(P, 0.34, 0.3, 0.055, { plain: true }); thinWheel(P, 1.62, 0.3, 0.055, { plain: true });
};

/* ------------------------------------------------------------------ public API */
export const CLASSES = ["Car", "MPV", "Pickup", "Bus", "Truck", "CNG", "Easybike", "Leguna", "Motorbike", "Bicycle",
  "Rickshaw", "Van", "Wheelbarrow", "Bhotbhoti", "PowerTiller", "Pedestrian"];
export const UNIDENTIFIED = ["Unknown-small", "Unknown-compact", "Unknown-medium", "Unknown-large"];
const WITH_PEOPLE = new Set(["Motorbike", "Bicycle", "Rickshaw", "Van", "Wheelbarrow", "Easybike", "Bhotbhoti", "PowerTiller", "Pedestrian"]);
export const VARIANTS = 3;
/* below this share of a vehicle's frames for its class, its type is unsettled and it is drawn as unidentified */
export const UNSURE_SHARE = 0.5;

/* which model a corridor vehicle gets: its class, or an unidentified shape sized by its measured width when it has no
   known class or the detector's votes for its class are split (v.cls_p: share of its frames per class, if exported) */
export function modelFor(v, unsure = UNSURE_SHARE) {
  const share = v.cls_p && v.cls ? v.cls_p[v.cls] : null, known = v.cls && MODELS[v.cls];
  if (known && (share == null || share >= unsure)) return { kind: v.cls, unidentified: false, share };
  const w = v.width_m || 1.7;
  const kind = w < 1.0 ? "Unknown-small" : w < 1.45 ? "Unknown-compact" : w < 2.15 ? "Unknown-medium" : "Unknown-large";
  return { kind, unidentified: true, share, why: known ? "split votes" : "no class" };
}
const baseCache = new Map(), paintCache = new Map();
function baseGeometry(kind, variant) {
  const key = kind + "#" + variant;
  if (!baseCache.has(key)) {
    const P = new Parts();
    (MODELS[kind] || MODELS["Unknown-medium"])(P, variant);
    baseCache.set(key, P.build());
  }
  return baseCache.get(key);
}
/* the geometry for one vehicle: the shape per (kind, variant), repainted per colour name (shape attributes shared) */
export function vehicleGeometry(kind, colour, variant = 0) {
  if (!MODELS[kind]) kind = "Unknown-medium";
  variant = WITH_PEOPLE.has(kind) ? ((variant % VARIANTS) + VARIANTS) % VARIANTS : 0;
  const key = `${kind}#${variant}#${colour}`;
  if (paintCache.has(key)) return paintCache.get(key);
  const base = baseGeometry(kind, variant), roles = base.userData.roles;
  const [hex, sname] = PAINT[colour] || NO_PAINT, s = SURF[sname].s;
  const c = new THREE.Color(hex), d = c.clone().multiplyScalar(0.55);
  const col = base.attributes.color.array.slice(), sf = base.attributes.surf.array.slice();
  for (let i = 0; i < roles.length; i++) {
    if (!roles[i]) continue;
    const q = roles[i] === 1 ? c : d;
    col[3 * i] = q.r; col[3 * i + 1] = q.g; col[3 * i + 2] = q.b;
    sf[4 * i] = s[0]; sf[4 * i + 1] = s[1]; sf[4 * i + 2] = s[2]; sf[4 * i + 3] = s[3];
  }
  const g = new THREE.BufferGeometry();
  for (const k of ["position", "normal", "vkind", "mid"]) g.setAttribute(k, base.attributes[k]);
  g.setAttribute("color", new THREE.BufferAttribute(col, 3)); g.setAttribute("surf", new THREE.BufferAttribute(sf, 4));
  g.boundingBox = base.boundingBox; g.boundingSphere = base.boundingSphere;
  paintCache.set(key, g);
  return g;
}
export function vehicleSize(kind) {          // length (rear at 0 to the front), width, height in metres
  const b = baseGeometry(MODELS[kind] ? kind : "Unknown-medium", 0).boundingBox;
  return [b.max.x, b.max.z - b.min.z, b.max.y];
}
export function triangleCount(kind) { return baseGeometry(kind, 0).attributes.position.count / 3; }

/* ------------------------------------------------------------------ the shader: regions, arches, colour off, lamps */
const g5 = (v) => { const s = (+v).toFixed(5); return s.includes(".") ? s : s + ".0"; };
function regionGLSL(R) {
  const q = R.side ? (R.side > 0 ? "p" : "vec3(p.x, p.y, -p.z)") : "vec3(p.x, p.y, abs(p.z))";
  let d;
  if (R.box) {
    const [cx, cy, cz, hx, hy, hz, r = 0.01] = R.box;
    d = `sdRBox(Q - vec3(${g5(cx)}, ${g5(cy)}, ${g5(cz)}), vec3(${g5(hx)}, ${g5(hy)}, ${g5(hz)}), ${g5(r)})`;
  } else {
    const P = R.poly, n = P.length, sg = area2(P) > 0 ? 1 : -1, terms = [];
    for (let i = 0; i < n; i++) {
      const a = P[i], b = P[(i + 1) % n], dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
      const nx = dy / L * sg, ny = -dx / L * sg;
      terms.push(`dot(Q.xy, vec2(${g5(nx)}, ${g5(ny)})) - ${g5(nx * a[0] + ny * a[1])}`);
    }
    if (R.zmin != null) terms.push(`${g5(R.zmin)} - Q.z`);
    if (R.zmax != null) terms.push(`Q.z - ${g5(R.zmax)}`);
    if (R.zlim) terms.push(`Q.z + ${g5(R.zlim[0])} * Q.y - ${g5(R.zlim[1])}`);
    if (R.zlo) terms.push(`${g5(R.zlo[1])} - Q.z - ${g5(R.zlo[0])} * Q.y`);
    d = terms.reduce((acc, t) => (acc ? `max(${acc}, ${t})` : t), "");
  }
  let apply;
  if (R.t === "body") apply = "col = mix(col, base, a); rough = mix(rough, vSurf.x, a); metal = mix(metal, vSurf.y, a); coat = mix(coat, vSurf.z, a); glow = mix(glow, vSurf.w, a); if (a > 0.5) kind = vKind;";
  else {
    const T = RT[R.t], c = new THREE.Color(R.c ?? T[0]);
    apply = `col = mix(col, vec3(${g5(c.r)}, ${g5(c.g)}, ${g5(c.b)}), a); rough = mix(rough, ${g5(T[1])}, a); metal = mix(metal, ${g5(T[2])}, a); ` +
      `coat = mix(coat, ${g5(T[3])}, a); glow = mix(glow, ${g5(T[4])}, a); if (a > 0.5) kind = ${g5(T[5])};`;
  }
  return `  { vec3 Q = ${q}; float a = cover(${d}); ${apply} }\n`;
}
function buildGLSL() {
  let regions = "void vehRegions(vec3 p, float id, vec3 base, inout vec3 col, inout float rough, inout float metal, inout float coat, inout float glow, inout float kind) {\n";
  let arches = "bool vehArch(vec3 p, float id) {\n";
  for (const [kind, B] of Object.entries(BODY)) {
    const id = BODY_IDS[kind];
    regions += ` if (abs(id - ${g5(id)}) < 0.5) {\n${(B.regions || []).map(regionGLSL).join("")}  return;\n }\n`;
    if (B.arches) {
      const A = B.arches, hits = A.xs.map((x) => `length(p.xy - vec2(${g5(x)}, ${g5(A.y)})) < ${g5(A.R)}`).join(" || ");
      arches += ` if (abs(id - ${g5(id)}) < 0.5) return abs(p.z) > ${g5(A.z)} && (${hits});\n`;
    }
  }
  return regions + "}\n" + arches + " return false;\n}\n";
}
const VEH_GLSL = buildGLSL();
const CLAY = new THREE.Color(0xaab0b8), CLAY_NIGHT = new THREE.Color(0x9ba3ad);
const U = { glow: { value: 0.6 }, mono: { value: 0 }, blink: { value: 0 }, clay: { value: CLAY.clone() } };
const FRAG_HEAD = `
varying vec4 vSurf; varying float vKind; varying float vMid; varying vec3 vLocal;
uniform float uGlow; uniform float uMono; uniform float uBrake; uniform float uBlink; uniform vec3 uClay;
float sdRBox(vec3 p, vec3 h, float r) { vec3 q = abs(p) - h + r; return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r; }
float cover(float d) { return clamp(0.5 - d / max(fwidth(d), 1e-4), 0.0, 1.0); }
${VEH_GLSL}
void vehMono(float k, inout vec3 col, inout float rough, inout float metal, inout float coat) {
  if (k < 1.5) { col = uClay * (k < 0.5 ? 1.0 : 0.93); rough = 0.46; metal = 0.0; coat = 0.4; }
  else if (k < 2.5) { col = vec3(0.04, 0.045, 0.052); }
  else if (k < 3.5) { col = vec3(0.028, 0.034, 0.042); }
  else if (k < 4.5) { col = uClay * 0.8; }
  else if (k < 7.5) { }
  else if (k < 8.5) { col = uClay * 0.8; rough = 0.62; metal = 0.0; coat = 0.1; }
  else if (k < 9.5) { col = uClay * 1.02; }
  else { col = vec3(0.018, 0.02, 0.024); }
}
`;
const MATS = [];
const LOOK = { env: { day: null, night: null }, day: true };
/* the one material every vehicle is drawn with; brake: the tail lamps lit up (a braking vehicle) */
export function vehicleMaterial({ opacity = 1, depthWrite = true, brake = false } = {}) {
  const m = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.5, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.07,
    transparent: opacity < 1, opacity, depthWrite });
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, { uGlow: U.glow, uMono: U.mono, uBlink: U.blink, uClay: U.clay, uBrake: { value: brake ? 1 : 0 } });
    sh.vertexShader = "attribute vec4 surf; attribute float vkind; attribute float mid;\nvarying vec4 vSurf; varying float vKind; varying float vMid; varying vec3 vLocal;\n" +
      sh.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\n\tvSurf = surf; vKind = vkind; vMid = mid; vLocal = position;");
    sh.fragmentShader = FRAG_HEAD + sh.fragmentShader
      .replace("#include <color_fragment>", `#include <color_fragment>
	vec3 vcol = diffuseColor.rgb; float vrough = vSurf.x, vmetal = vSurf.y, vcoat = vSurf.z, vglow = vSurf.w, vkd = vKind;
	if (vMid > 0.5) { if (vehArch(vLocal, vMid)) discard; vehRegions(vLocal, vMid, diffuseColor.rgb, vcol, vrough, vmetal, vcoat, vglow, vkd); }
	if (uMono > 0.5) vehMono(vkd, vcol, vrough, vmetal, vcoat);
	diffuseColor.rgb = vcol;`)
      .replace("#include <roughnessmap_fragment>", "#include <roughnessmap_fragment>\n\troughnessFactor = vrough;")
      .replace("#include <metalnessmap_fragment>", "#include <metalnessmap_fragment>\n\tmetalnessFactor = vmetal;")
      .replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>
	float lampGain = (vkd > 5.5 && vkd < 6.5) ? 1.0 + 3.2 * uBrake : (vkd > 6.5 && vkd < 7.5) ? 1.0 + 5.0 * uBlink : 1.0;
	totalEmissiveRadiance += vcol * vglow * uGlow * lampGain;`)
      .replace("#include <lights_physical_fragment>", THREE.ShaderChunk.lights_physical_fragment.replace("material.clearcoat = clearcoat;", "material.clearcoat = clearcoat * vcoat;"));
  };
  m.customProgramCacheKey = () => "vehicle3d-v2";
  if (LOOK.env.day) { m.envMap = LOOK.day ? LOOK.env.day : LOOK.env.night; m.envMapIntensity = LOOK.day ? 1 : 0.5; }
  MATS.push(m);
  return m;
}
/* colour on: measured paint; off: one light grey for every vehicle, glass dark, lamps still in colour */
export function setVehicleColour(on) { U.mono.value = on ? 0 : 1; }
export function vehicleColourOn() { return U.mono.value < 0.5; }
/* indicators lit (the page blinks them by calling this on and off) */
export function setIndicators(on) { U.blink.value = on ? 1 : 0; }

/* the sky the paint reflects: bright horizon, blue zenith, dark ground, a sun glare and long soft strips */
function skyScene(day) {
  const s = new THREE.Scene(), g = new THREE.SphereGeometry(40, 48, 24), p = g.attributes.position, col = new Float32Array(p.count * 3);
  const zen = new THREE.Color(day ? 0x7fa6d6 : 0x0e1520), hor = new THREE.Color(day ? 0xe8edf2 : 0x263040), gnd = new THREE.Color(day ? 0x45423d : 0x06080b), c = new THREE.Color();
  for (let i = 0; i < p.count; i++) {
    const y = p.getY(i) / 40;
    if (y >= 0) c.copy(hor).lerp(zen, Math.pow(y, 0.55)); else c.copy(hor).lerp(gnd, Math.min(1, Math.pow(-y * 5, 0.6)));
    col[3 * i] = c.r; col[3 * i + 1] = c.g; col[3 * i + 2] = c.b;
  }
  g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  s.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide })));
  const panel = (w, h, x, y, z, k) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color().setScalar(k), side: THREE.DoubleSide }));
    m.position.set(x, y, z); m.lookAt(0, 0, 0); s.add(m);
  };
  if (day) { panel(9, 9, -16, 27, 11, 6); panel(44, 4, 4, 30, -10, 1.8); panel(30, 3, 22, 14, 22, 1.2); panel(36, 2.5, -10, 10, -30, 1.0); }
  else { panel(40, 2.4, 0, 30, 0, 0.8); panel(14, 2, 26, 9, -18, 0.6); panel(14, 2, -26, 9, 18, 0.5); }
  return s;
}
/* call once with the renderer, and again on a day / night change */
export function setVehicleTheme(renderer, day) {
  if (!LOOK.env.day && renderer) {
    const pm = new THREE.PMREMGenerator(renderer);
    LOOK.env.day = pm.fromScene(skyScene(true), 0.02).texture;
    LOOK.env.night = pm.fromScene(skyScene(false), 0.02).texture;
    pm.dispose();
  }
  LOOK.day = day;
  U.glow.value = day ? 0.6 : 2.2;
  U.clay.value.copy(day ? CLAY : CLAY_NIGHT);
  for (const m of MATS) {
    const had = !!m.envMap;
    m.envMap = day ? LOOK.env.day : LOOK.env.night; m.envMapIntensity = day ? 1 : 0.5;
    if (!had) m.needsUpdate = true;
  }
}

let shadowTex = null;
const shadowGeo = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
const shadowMats = [];
function shadowTexture() {
  if (shadowTex) return shadowTex;
  const cv = document.createElement("canvas"); cv.width = cv.height = 128;
  const g = cv.getContext("2d");
  g.filter = "blur(11px)"; g.fillStyle = "#000";
  g.beginPath(); g.roundRect(26, 24, 76, 80, 20); g.fill();
  shadowTex = new THREE.CanvasTexture(cv);
  return shadowTex;
}
/* a soft contact shadow under a vehicle (its own mesh: add it as a child of the vehicle) */
export function vehicleShadow(kind, opacity = 0.55) {
  const [L, W] = vehicleSize(kind);
  let m = shadowMats.find((x) => x.userData.base === opacity);
  if (!m) {
    m = new THREE.MeshBasicMaterial({ map: shadowTexture(), transparent: true, depthWrite: false, opacity, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
    m.userData.base = opacity; shadowMats.push(m);
  }
  const s = new THREE.Mesh(shadowGeo, m);
  s.scale.set(L * 1.12, 1, Math.max(0.7, W * 1.28)); s.position.set(L / 2, 0.1, 0);
  s.renderOrder = 1.5; s.raycast = () => {};
  return s;
}
/* the "?" over an unidentified vehicle: a small sign that always faces the viewer (add it as a child of the vehicle) */
let badgeMat = null;
export function unknownBadge(kind) {
  if (!badgeMat) {
    const cv = document.createElement("canvas"); cv.width = cv.height = 128;
    const g = cv.getContext("2d");
    g.fillStyle = "rgba(24, 31, 40, 0.9)"; g.strokeStyle = "rgba(242, 184, 75, 0.95)"; g.lineWidth = 7;
    g.beginPath(); g.arc(64, 64, 52, 0, TAU); g.fill(); g.stroke();
    g.fillStyle = "#f4f6f8"; g.font = "700 78px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText("?", 64, 68);
    const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace;
    badgeMat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false });
  }
  const [L, , H] = vehicleSize(kind), s = new THREE.Sprite(badgeMat), k = L > 6 ? 1.3 : 0.85;
  s.scale.set(k, k, 1); s.position.set(L / 2, H + 0.25 + k / 2, 0); s.raycast = () => {};
  return s;
}
