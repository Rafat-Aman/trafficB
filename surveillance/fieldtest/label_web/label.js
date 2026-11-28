"use strict";
// Plate labelling page. Everything shown comes from this server; nothing is written as HTML (textContent only).

const $ = (id) => document.getElementById(id);
const VIEW_TITLES = {raw: "Real frame", fused: "Stacked", final: "Sharpened"};
const SPLIT_TITLES = {test: "Test", val: "Validation", train: "Train"};
const BANGLA_DIGITS = "০১২৩৪৫৬৭৮৯";
const LETTER_TEXT = {};
const S = {split: null, item: null, history: [], shownAt: 0, busy: false, splits: [],
           choice: {district: "", metro: "", letter: ""}, districts: []};
// Districts shown as buttons straight away (Dhaka is about 95% of the model's reads); the rest are under "Other".
const QUICK_DISTRICTS = ["Dhaka", "Chattogram", "Gazipur"];
const CANT = {value: "?", text: "Can't tell"};
const METRO_OPTIONS = [{value: "yes", text: "Metro · মেট্রো"}, {value: "no", text: "No Metro"}, CANT];

async function api(path, opts = {}) {
  const headers = {"X-Label": "1"};
  if (opts.body !== undefined) headers["Content-Type"] = "application/json";
  const r = await fetch(path, {
    method: opts.method || "GET", credentials: "same-origin", headers,
    body: opts.body === undefined ? undefined : JSON.stringify(opts.body),
  });
  if (r.status === 401) { location.replace("/login"); throw new Error("Signed out."); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `Error ${r.status}`);
  return j;
}

function chip(value, text, onPick, cls) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "chip" + (cls ? " " + cls : "");
  b.dataset.value = value;
  b.setAttribute("aria-pressed", "false");
  if (typeof text === "string") b.textContent = text; else b.append(...text);
  b.addEventListener("click", () => onPick(value));
  return b;
}

function letterFace(o) {
  const g = document.createElement("span");
  g.className = "g";
  g.textContent = LETTER_TEXT[o.value];
  const n = document.createElement("span");
  n.className = "n";
  n.textContent = o.value;
  return [g, n];
}

// Buttons in every group show which one is chosen; "Other" shows the district picked from the full list.
function refreshChoices() {
  for (const id of ["district", "metro", "letter", "districtList"]) {
    const key = id === "districtList" ? "district" : id;
    for (const b of $(id).children) {
      if (!b.dataset.value) continue;
      const on = b.dataset.value === S.choice[key];
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    }
  }
  const d = S.choice.district, other = $("districtOther");
  const elsewhere = Boolean(d) && d !== "?" && !QUICK_DISTRICTS.includes(d);
  other.textContent = elsewhere ? `${(S.districts.find((o) => o.value === d) || {text: d}).text} ▾` : "Other ▾";
  other.classList.toggle("on", elsewhere);
  other.setAttribute("aria-expanded", $("districtAll").hidden ? "false" : "true");
}

function pick(key, value) {
  S.choice[key] = S.choice[key] === value ? "" : value;     // tapping the chosen one again clears it
  if (key === "district") $("districtAll").hidden = true;
  $("err").textContent = "";
  refreshChoices();
}

function setChoice(key, value, allowed) {
  const v = value == null ? "" : String(value);
  S.choice[key] = allowed.includes(v) ? v : "";
}

function filterDistricts() {
  const q = $("districtFilter").value.trim().toLowerCase();
  for (const b of $("districtList").children) b.hidden = q !== "" && !b.textContent.toLowerCase().includes(q);
}

function buildChoices(sum) {
  S.districts = sum.districts;
  sum.letters.forEach((o) => { LETTER_TEXT[o.value] = o.text.split(/\s+/)[0]; });

  const d = $("district");
  d.replaceChildren();
  for (const k of QUICK_DISTRICTS) {
    const o = sum.districts.find((x) => x.value === k);
    if (o) d.append(chip(o.value, o.text, (v) => pick("district", v)));
  }
  const other = document.createElement("button");
  other.type = "button";
  other.id = "districtOther";
  other.className = "chip";
  other.addEventListener("click", () => {
    const all = $("districtAll");
    all.hidden = !all.hidden;
    if (!all.hidden) { $("districtFilter").value = ""; filterDistricts(); $("districtFilter").focus(); }
    refreshChoices();
  });
  d.append(other, chip(CANT.value, CANT.text, (v) => pick("district", v), "cant"));

  $("districtList").replaceChildren(...sum.districts.map((o) => chip(o.value, o.text, (v) => pick("district", v))));

  $("metro").replaceChildren(...METRO_OPTIONS.map((o) =>
    chip(o.value, o.text, (v) => pick("metro", v), o.value === "?" ? "cant" : "")));

  $("letter").replaceChildren(
    ...sum.letters.map((o) => chip(o.value, letterFace(o), (v) => pick("letter", v), "letter")),
    chip(CANT.value, CANT.text, (v) => pick("letter", v), "cant wide"));
  refreshChoices();
}

function renderSplits() {
  const nav = $("splits");
  nav.replaceChildren();
  for (const s of S.splits) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "split" + (s.name === S.split ? " on" : "");
    b.setAttribute("aria-pressed", s.name === S.split ? "true" : "false");
    const t = document.createElement("span");
    t.className = "t";
    t.textContent = SPLIT_TITLES[s.name] + (s.blind ? " · blind" : "");
    const c = document.createElement("span");
    c.className = "c";
    c.textContent = `${s.done} / ${s.total}`;
    b.append(t, c);
    b.addEventListener("click", () => chooseSplit(s.name));
    nav.append(b);
  }
}

function updateCount(split, done) {
  const s = S.splits.find((x) => x.name === split);
  if (s && s.done !== done) { s.done = done; renderSplits(); }
}

function setButtons(on) {
  for (const id of ["save", "unreadable", "notplate", "skip"]) $(id).disabled = !on;
  $("back").disabled = !on || S.history.length === 0;
}

function chooseSplit(name) {
  if (S.busy || name === S.split) return;
  S.split = name;
  localStorage.setItem("split", name);
  S.history = [];
  renderSplits();
  loadNext(-1);
}

async function loadNext(after) {
  S.busy = true;
  setButtons(false);
  try {
    const it = await api(`/api/next?split=${encodeURIComponent(S.split)}&after=${after}`);
    if (it.finished) showFinished(it); else show(it);
  } catch (e) {
    $("err").textContent = e.message;
  }
  S.busy = false;
  setButtons(true);
}

function setProgress(it) {
  $("progress").textContent = `${SPLIT_TITLES[it.split]}: ${it.done} of ${it.total} labelled`
    + (it.blind ? " · blind: the model's reading is hidden" : " · the model's reading is filled in: check it");
}

function showFinished(it) {
  S.item = null;
  $("work").hidden = true;
  $("finished").hidden = false;
  setProgress(it);
  updateCount(it.split, it.done);
}

function setView(kind) {
  if (!S.item) return;
  const im = S.item.images.find((x) => x.kind === kind) || S.item.images[0];
  $("plate").src = im.url;
  $("plate").alt = `Number plate, ${VIEW_TITLES[im.kind]}`;
  for (const b of $("views").children) {
    const on = b.dataset.kind === im.kind;
    b.classList.toggle("on", on);
    b.setAttribute("aria-pressed", on ? "true" : "false");
  }
}

function formatDigits(v) {
  const d = String(v || "").replace(/[০-৯]/g, (c) => String(BANGLA_DIGITS.indexOf(c))).replace(/\D/g, "").slice(0, 6);
  return d.length > 2 ? `${d.slice(0, 2)}-${d.slice(2)}` : d;
}

function labelText(lab) {
  if (lab.status === "unreadable") return "Can't read";
  if (lab.status === "not_plate") return "Not a plate";
  const district = lab.district === "?" ? "district ?" : lab.district;
  const metro = {yes: " Metro", no: "", "?": " Metro?"}[lab.metro] || "";
  const letter = lab.letter === "?" ? "letter ?" : (LETTER_TEXT[lab.letter] || lab.letter);
  return `${district}${metro}, ${letter}, ${formatDigits(lab.digits)}`;
}

function show(it) {
  S.item = it;
  S.shownAt = performance.now();
  $("work").hidden = false;
  $("finished").hidden = true;
  $("err").textContent = "";
  setProgress(it);
  updateCount(it.split, it.done);

  const views = $("views");
  views.replaceChildren();
  it.images.forEach((im, k) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "view";
    b.dataset.kind = im.kind;
    b.textContent = `${k + 1} · ${VIEW_TITLES[im.kind]}`;
    b.addEventListener("click", () => setView(im.kind));
    views.append(b);
  });
  setView("raw");
  $("meta").textContent = `${it.video} · track ${it.track} · plate ${it.width} px${it.vehicle ? " · " + it.vehicle : ""}`;

  const sug = it.suggestion, lab = it.label;
  const src = lab && lab.status === "ok" ? lab : (sug && sug.digits ? sug : null);
  setChoice("district", src && src.district, ["?", ...S.districts.map((o) => o.value)]);
  setChoice("metro", src && src.metro, METRO_OPTIONS.map((o) => o.value));
  setChoice("letter", src && src.letter, ["?", ...Object.keys(LETTER_TEXT)]);
  $("districtAll").hidden = true;
  refreshChoices();
  $("digits").value = src ? formatDigits(src.digits) : "";

  const hint = $("hint");
  hint.hidden = it.blind;
  if (!it.blind) {
    if (sug && sug.text) {
      let t = `Model read: ${sug.text} (${Math.round((sug.confidence || 0) * 100)}%). Check every character.`;
      if (sug.letter_choices && sug.letter_choices.length > 1 && !(lab && lab.status === "ok")) {
        t += ` Letter: ${sug.letter_choices.map((k) => LETTER_TEXT[k] || k).join(" or ")}? Its text can't tell them apart.`;
      }
      hint.textContent = t;
    } else {
      hint.textContent = "The model could not read this plate. Type it if you can.";
    }
  }
  const earlier = $("earlier");
  earlier.hidden = !lab;
  if (lab) earlier.textContent = `Saved earlier: ${labelText(lab)}. Saving again replaces it.`;
  window.scrollTo({top: 0});
}

async function submit(status) {
  if (S.busy || !S.item) return;
  const body = {id: S.item.id, status, ms: Math.round(performance.now() - S.shownAt)};
  if (status === "ok") {
    body.district = S.choice.district;
    body.metro = S.choice.metro;
    body.letter = S.choice.letter;
    body.digits = formatDigits($("digits").value).replace("-", "");
    if (body.digits.length !== 6) {
      $("err").textContent = "Type all six digits, or tap \"Can't read\".";
      $("digits").focus();
      return;
    }
    const missing = [["district", "district"], ["metro", "Metro"], ["letter", "letter"]]
      .filter(([k]) => !body[k]).map(([, name]) => name);
    if (missing.length) {
      $("err").textContent = `Tap the ${missing.join(", ")} (or "Can't tell").`;
      return;
    }
  }
  S.busy = true;
  setButtons(false);
  let saved = null;
  try {
    saved = await api("/api/label", {method: "POST", body});
  } catch (e) {
    $("err").textContent = e.message;
  }
  S.busy = false;
  setButtons(true);
  if (!saved) return;
  updateCount(S.item.split, saved.done);
  S.history.push(S.item.id);
  await loadNext(S.item.pos);
}

async function skip() {
  if (S.busy || !S.item) return;
  S.history.push(S.item.id);
  await loadNext(S.item.pos);
}

async function back() {
  if (S.busy || !S.history.length) return;
  S.busy = true;
  setButtons(false);
  const id = S.history.pop();
  try {
    show(await api(`/api/item/${encodeURIComponent(id)}`));
  } catch (e) {
    $("err").textContent = e.message;
  }
  S.busy = false;
  setButtons(true);
}

$("form").addEventListener("submit", (e) => { e.preventDefault(); submit("ok"); });
$("unreadable").addEventListener("click", () => submit("unreadable"));
$("notplate").addEventListener("click", () => submit("not_plate"));
$("skip").addEventListener("click", skip);
$("back").addEventListener("click", back);
$("digits").addEventListener("input", (e) => {
  const v = formatDigits(e.target.value);
  if (v !== e.target.value) e.target.value = v;
});
$("districtFilter").addEventListener("input", filterDistricts);
$("districtFilter").addEventListener("keydown", (e) => {
  if (e.key !== "Enter") return;
  e.preventDefault();                                // Enter here picks the only match; it never saves the form
  const shown = [...$("districtList").children].filter((b) => !b.hidden);
  if (shown.length === 1) pick("district", shown[0].dataset.value);
});
$("pixels").checked = localStorage.getItem("pixels") === "1";
$("plate").classList.toggle("pixelated", $("pixels").checked);
$("pixels").addEventListener("change", (e) => {
  $("plate").classList.toggle("pixelated", e.target.checked);
  localStorage.setItem("pixels", e.target.checked ? "1" : "0");
});
$("logout").addEventListener("click", async () => {
  try { await api("/api/logout", {method: "POST", body: {}}); } catch (e) { /* signed out anyway */ }
  location.replace("/login");
});
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "select" || tag === "textarea") return;
  const k = e.key;
  if (k === "u" || k === "U") { e.preventDefault(); submit("unreadable"); }
  else if (k === "n" || k === "N") { e.preventDefault(); submit("not_plate"); }
  else if (k === "ArrowRight") { e.preventDefault(); skip(); }
  else if (k === "ArrowLeft") { e.preventDefault(); back(); }
  else if (k === "1" || k === "2" || k === "3") {
    const im = S.item && S.item.images[Number(k) - 1];
    if (im) setView(im.kind);
  }
});

// Light / dark switch: Auto (follow the device) → Dark → Light, remembered on this device.
const THEMES = ["auto", "dark", "light"];
const THEME_TEXT = {auto: "◐ Auto", dark: "● Dark", light: "○ Light"};
function applyTheme(t) {
  if (t === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.dataset.theme = t;
  $("theme").textContent = THEME_TEXT[t];
  $("theme").title = `Theme: ${t}. Tap to change.`;
}
let theme = THEMES.includes(localStorage.getItem("theme")) ? localStorage.getItem("theme") : "auto";
applyTheme(theme);
$("theme").addEventListener("click", () => {
  theme = THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length];
  localStorage.setItem("theme", theme);
  applyTheme(theme);
});

(async function init() {
  try {
    const sum = await api("/api/summary");
    S.splits = sum.splits;
    buildChoices(sum);
    const saved = localStorage.getItem("split");
    S.split = sum.splits.some((s) => s.name === saved) ? saved : "test";
    renderSplits();
    await loadNext(-1);
  } catch (e) {
    $("err").textContent = e.message;
  }
})();
