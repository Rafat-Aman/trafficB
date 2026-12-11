/* Vehicle models: every model of web/vehicle3d.js laid out in lanes, to review them before and after they go on the
 * corridor 3D page. Lit like the corridor page (same lights, same sky reflections).
 * URL: ?focus=<class> frames one model, ?paint=<colour name> paints them all, ?night, ?spin, ?k=<0..2> riders,
 * ?cam=x,y,z&look=x,y,z an exact view, ?clean no panels, ?shot keeps the picture for screenshots. */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { UNIDENTIFIED, PAINT, VARIANTS, vehicleGeometry, vehicleSize, vehicleMaterial, vehicleShadow, unknownBadge, setVehicleTheme,
  setVehicleColour, setIndicators, triangleCount } from "./vehicle3d.js";

const $ = (s) => document.querySelector(s);
const Q = new URLSearchParams(location.search);
const LANES = [            // back to front: the tall ones at the back so they hide nothing
  { name: "Buses and trucks", kinds: ["Bus", "Truck"] },
  { name: "Unidentified: type not settled", kinds: ["Unknown-large", "Unknown-medium", "Unknown-compact", "Unknown-small"] },
  { name: "Cars, microbuses, pickups, human haulers", kinds: ["Car", "MPV", "Pickup", "Leguna"] },
  { name: "Three-wheelers and local vehicles", kinds: ["CNG", "Easybike", "Bhotbhoti", "PowerTiller"] },
  { name: "Two-wheelers, rickshaws, carts, people", kinds: ["Motorbike", "Bicycle", "Rickshaw", "Van", "Wheelbarrow", "Pedestrian"] },
];
const TYPICAL = { Car: "silver", MPV: "white", Pickup: "grey", Leguna: "green", Bus: "red", Truck: "blue", Easybike: "blue", Bhotbhoti: "blue",
  PowerTiller: "grey", Motorbike: "red", Bicycle: "black", Rickshaw: "black", Van: "blue", Wheelbarrow: "brown" };
const NAME = { MPV: "MPV (microbus)", CNG: "CNG auto-rickshaw", PowerTiller: "Power tiller", Wheelbarrow: "Wheelbarrow (hand cart)",
  "Unknown-small": "Unidentified · small", "Unknown-compact": "Unidentified · compact", "Unknown-medium": "Unidentified · car-sized",
  "Unknown-large": "Unidentified · large" };
const NOTE = {
  Car: "A saloon like the Toyota Axio / Allion / Premio, right-hand drive.",
  MPV: "A one-box microbus like the Toyota Noah / Voxy, with a sliding side door.",
  Pickup: "A single-cab pickup with an open load bed.",
  Bus: "A Dhaka city bus: doors on the left (kerb) side, white roof, route board.",
  Truck: "A cab-over truck with the tall, painted wooden body of Bangladeshi trucks and its headboard over the cab.",
  CNG: "The green auto-rickshaw with steel-mesh doors and the spare wheel on its back. Always green: the colour names a camera gives a CNG are mostly its roof and cage.",
  Easybike: "A battery auto-rickshaw: open sides, light roof on thin posts, benches facing each other.",
  Leguna: "The small human hauler, open at the back, with a roof rack.",
  Motorbike: "A commuter motorbike with a helmeted rider. The paint goes on the tank and side covers.",
  Bicycle: "A bicycle with its rider.",
  Rickshaw: "A cycle rickshaw: folding hood in the vehicle's colour (most of what a camera above sees), painted seat box, rickshaw-art panel.",
  Van: "A cycle van with a flat wooden deck.",
  Wheelbarrow: "A hand cart (thela gari) pushed by a man walking behind it.",
  Bhotbhoti: "A locally built engine van (Nasimon / Karimon): wooden deck, exposed diesel engine, steering wheel.",
  PowerTiller: "A two-wheel tractor pulling a trailer, the driver on the trailer's front.",
  Pedestrian: "A person walking.",
};
const UNKNOWN_NOTE = "Drawn for a vehicle whose type the detector could not settle (its frames split between classes), sized from the width the camera measured: under 1.0 m small, under 1.45 m compact, under 2.15 m car-sized, wider large. Neutral grey, no make-specific details, a ? on the roof; white light strip at the front, red at the back, so its direction still reads.";

let day = !Q.has("night"), spin = Q.has("spin"), variant = +(Q.get("k") || 0), paint = Q.get("paint") || "";
let colourOn = !Q.has("mono"), braking = Q.has("brake"), blinking = Q.has("ind");
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: Q.has("shot") });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
renderer.setSize(window.innerWidth, window.innerHeight);
$("#stage").append(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, window.innerWidth / window.innerHeight, 0.1, 600);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.48; controls.minDistance = 2; controls.maxDistance = 140;
if (Q.has("clean")) document.body.classList.add("clean");
const mat = vehicleMaterial(), matBrake = vehicleMaterial({ brake: true });

/* the floor: one asphalt lane per row, dashed lines between them, a kerb either side */
const LANE_W = 4.8, ROAD_L = 34;
const floor = new THREE.Group(); scene.add(floor);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(400, 400).rotateX(-Math.PI / 2), new THREE.MeshLambertMaterial({ color: 0x141a20 }));
ground.position.y = -0.03; floor.add(ground);
const asphalt = new THREE.MeshLambertMaterial({ color: 0x434b55 });
const road = new THREE.Mesh(new THREE.PlaneGeometry(ROAD_L, LANE_W * LANES.length).rotateX(-Math.PI / 2), asphalt);
road.position.set(0, -0.01, LANE_W * (LANES.length - 1) / 2); floor.add(road);
const paintMat = new THREE.MeshBasicMaterial({ color: 0xe8e8e2 });
for (let i = 0; i <= LANES.length; i++) {
  const z = (i - 0.5) * LANE_W, edge = i === 0 || i === LANES.length;
  for (let x = -ROAD_L / 2; x < ROAD_L / 2; x += edge ? ROAD_L : 6) {
    const len = edge ? ROAD_L : 3, m = new THREE.Mesh(new THREE.PlaneGeometry(len, edge ? 0.18 : 0.14).rotateX(-Math.PI / 2), paintMat);
    m.position.set(x + len / 2, 0.0, z + (i === 0 ? 0.25 : i === LANES.length ? -0.25 : 0)); floor.add(m);
  }
}
const kerbMat = new THREE.MeshLambertMaterial({ color: 0x7d8085 });
for (const z of [-0.5 * LANE_W - 0.4, (LANES.length - 0.5) * LANE_W + 0.4]) {
  const k = new THREE.Mesh(new THREE.BoxGeometry(ROAD_L, 0.18, 0.8), kerbMat); k.position.set(0, 0.06, z); floor.add(k);
}

/* the fleet: each model in a holder at its centre, so it can turn on the spot */
const items = [];
LANES.forEach((lane, li) => {
  const sizes = lane.kinds.map((k) => vehicleSize(k)), gap = 2.0;
  let x = -(sizes.reduce((a, s) => a + s[0], 0) + gap * (sizes.length - 1)) / 2;
  lane.kinds.forEach((kind, i) => {
    const [L, W, H] = sizes[i], z = li * LANE_W;
    const holder = new THREE.Group(); holder.position.set(x + L / 2, 0, z); scene.add(holder);
    const mesh = new THREE.Mesh(vehicleGeometry(kind, colourOf(kind), variant), mat);
    mesh.position.x = -L / 2; mesh.add(vehicleShadow(kind)); holder.add(mesh);
    if (kind.startsWith("Unknown")) mesh.add(unknownBadge(kind));
    const tag = document.createElement("div"); tag.className = "tag" + (kind.startsWith("Unknown") ? " unknown" : ""); tag.textContent = NAME[kind] || kind;
    $("#labels").append(tag);
    items.push({ kind, holder, mesh, L, W, H, tag });
    mesh.userData.item = items[items.length - 1];
    x += L + gap;
  });
  const lt = document.createElement("div"); lt.className = "lane"; lt.textContent = lane.name; $("#labels").append(lt);
  lane.tag = lt; lane.z = li * LANE_W;
});
function colourOf(kind) { return paint === "none" ? null : paint || TYPICAL[kind] || null; }
function repaint() { for (const it of items) it.mesh.geometry = vehicleGeometry(it.kind, colourOf(it.kind), variant); }

/* lights: the corridor page's own (web/corridor.js setTheme) */
let lights = [];
function setTheme(d) {
  day = d;
  document.body.classList.toggle("day", day);
  $("#btn-theme").textContent = day ? "Night" : "Day";
  scene.background = new THREE.Color(day ? 0xb9c7d3 : 0x0b1016);
  scene.fog = new THREE.Fog(day ? 0xb9c7d3 : 0x0b1016, 90, 260);
  ground.material.color.set(day ? 0xc5c8c4 : 0x141a20);
  asphalt.color.set(day ? 0x5d646c : 0x434b55);
  kerbMat.color.set(day ? 0xaaadb0 : 0x7d8085);
  for (const l of lights) scene.remove(l);
  const sun = new THREE.DirectionalLight(day ? 0xfff4e0 : 0xc6d4ff, day ? 2.2 : 1.3); sun.position.set(-300, 500, 200);
  lights = [new THREE.HemisphereLight(day ? 0xffffff : 0xa9bedc, day ? 0x6b6457 : 0x262c35, day ? 2.4 : 2.0), sun];
  for (const l of lights) scene.add(l);
  setVehicleTheme(renderer, day);
}

/* views */
const fly = { on: false, pos: new THREE.Vector3(), look: new THREE.Vector3() };
function overview(now = false) {
  select(null);
  fly.pos.set(12, 40, 44); fly.look.set(0, 0, LANE_W * (LANES.length - 1) / 2 + 0.5);
  go(now);
}
function frame(it, now = false) {
  select(it);
  const c = it.holder.position.clone().add(new THREE.Vector3(0, it.H * 0.45, 0)), d = Math.max(3.2, Math.max(it.L, it.H * 1.6) * 1.45 + 1.2);
  const dir = { rear: [-0.62, 0.42, 0.66], top: [0.12, 1, 0.3], side: [0.05, 0.3, 1] }[Q.get("side")] || [0.62, 0.42, 0.66];
  fly.look.copy(c); fly.pos.copy(c).add(new THREE.Vector3(...dir).normalize().multiplyScalar(d));
  go(now);
}
function go(now) { if (now) { camera.position.copy(fly.pos); controls.target.copy(fly.look); controls.update(); fly.on = false; } else fly.on = true; }
let selected = null;
function select(it) {
  selected = it;
  const box = $("#info");
  if (!it) {
    const n = items.length - UNIDENTIFIED.length;
    box.innerHTML = `<h2>${n} classes + ${UNIDENTIFIED.length} unidentified shapes</h2><p>Click a vehicle to look at it closely. Drag to turn the view, scroll to zoom.</p>
      <p>Smooth shells in the manner of Tesla's driving display; windows, lamps and plates are painted on by the shader, so they stay sharp at any distance. <b>Colour</b> off shows every vehicle in one grey with the lamps still lit; <b>Brakes</b> and <b>Indicators</b> light those lamps (on the corridor page the brake lamps follow the measured speed).</p>
      <p>Built in code (web/vehicle3d.js): nothing downloaded, nothing to license. One draw call per vehicle.</p>`;
    return;
  }
  const unknown = it.kind.startsWith("Unknown");
  box.innerHTML = `<h2></h2><p class="note"></p><div class="kv"><span>Size</span><b>${it.L.toFixed(2)} × ${it.W.toFixed(2)} × ${it.H.toFixed(2)} m</b>
    <span>Triangles</span><b>${Math.round(triangleCount(it.kind)).toLocaleString()}</b><span>Paint</span><b>${unknown || it.kind === "CNG" || it.kind === "Pedestrian" ? "fixed" : colourOf(it.kind) || "not measured (primer grey)"}</b></div>`;
  box.querySelector("h2").textContent = NAME[it.kind] || it.kind;
  box.querySelector(".note").textContent = unknown ? UNKNOWN_NOTE : NOTE[it.kind] || "";
}

/* labels follow their vehicles on screen */
const tmp = new THREE.Vector3();
function placeLabels() {
  const w = window.innerWidth, h = window.innerHeight;
  for (const it of items) {
    tmp.set(it.holder.position.x, 0, it.holder.position.z + it.W / 2 + 0.35).project(camera);
    const vis = tmp.z < 1 && Math.abs(tmp.x) < 1.1 && Math.abs(tmp.y) < 1.1;
    it.tag.style.display = vis ? "" : "none";
    if (vis) { it.tag.style.left = `${(tmp.x + 1) / 2 * w}px`; it.tag.style.top = `${(1 - tmp.y) / 2 * h}px`; }
  }
  for (const lane of LANES) {
    tmp.set(-ROAD_L / 2 + 0.6, 0, lane.z - LANE_W * 0.36).project(camera);
    const vis = tmp.z < 1 && !selected;
    lane.tag.style.display = vis ? "" : "none";
    if (vis) { lane.tag.style.left = `${(tmp.x + 1) / 2 * w}px`; lane.tag.style.top = `${(1 - tmp.y) / 2 * h}px`; }
  }
}

/* controls */
const sel = $("#paint");
sel.append(new Option("typical for each class", ""));
for (const k of Object.keys(PAINT)) sel.append(new Option(k, k));
sel.append(new Option("not measured", "none"));
sel.value = paint;
sel.addEventListener("change", () => { paint = sel.value; repaint(); select(selected); });
$("#btn-people").addEventListener("click", () => { variant = (variant + 1) % VARIANTS; repaint(); });
$("#btn-spin").addEventListener("click", () => { spin = !spin; $("#btn-spin").classList.toggle("on", spin); if (!spin) for (const it of items) it.holder.rotation.y = 0; });
$("#btn-spin").classList.toggle("on", spin);
$("#btn-theme").addEventListener("click", () => setTheme(!day));
function syncToggles() {
  setVehicleColour(colourOn); $("#btn-colour").classList.toggle("on", colourOn); sel.disabled = !colourOn;
  for (const it of items) it.mesh.material = braking ? matBrake : mat;
  $("#btn-brake").classList.toggle("on", braking); $("#btn-ind").classList.toggle("on", blinking);
  if (!blinking) setIndicators(false);
}
$("#btn-colour").addEventListener("click", () => { colourOn = !colourOn; syncToggles(); });
$("#btn-brake").addEventListener("click", () => { braking = !braking; syncToggles(); });
$("#btn-ind").addEventListener("click", () => { blinking = !blinking; syncToggles(); });
$("#btn-reset").addEventListener("click", () => overview());
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
let down = null;
renderer.domElement.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener("click", (e) => {
  if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;      // a drag, not a click
  ndc.set(e.clientX / window.innerWidth * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  const hit = ray.intersectObjects(items.map((it) => it.mesh), false)[0];
  if (hit) frame(hit.object.userData.item);
});
controls.addEventListener("start", () => { fly.on = false; });
window.addEventListener("resize", () => { renderer.setSize(window.innerWidth, window.innerHeight); camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix(); });

setTheme(day);
syncToggles();
const focus = Q.get("focus") && items.find((it) => it.kind.toLowerCase() === Q.get("focus").toLowerCase());
if (Q.get("cam") && Q.get("look")) {
  camera.position.set(...Q.get("cam").split(",").map(Number)); controls.target.set(...Q.get("look").split(",").map(Number)); controls.update();
  select(focus || null);
} else if (focus) frame(focus, true); else overview(true);
let last = performance.now();
renderer.setAnimationLoop((now) => {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (fly.on) {
    camera.position.lerp(fly.pos, 0.08); controls.target.lerp(fly.look, 0.1);
    if (camera.position.distanceTo(fly.pos) < 0.02) fly.on = false;
  }
  if (spin) for (const it of items) it.holder.rotation.y += dt * 0.5;
  if (blinking) setIndicators(Q.has("shot") || Math.floor(now / 420) % 2 === 0);
  controls.update();
  renderer.render(scene, camera);
  placeLabels();
});
window.__fleetReady = true;
if (Q.has("tris")) {         // ?tris: triangle count per model, for checking the cost of a crowded road
  const pre = document.createElement("pre"); pre.id = "tris";
  pre.textContent = JSON.stringify(Object.fromEntries(items.map((it) => [it.kind, Math.round(triangleCount(it.kind))])));
  document.body.append(pre);
}
