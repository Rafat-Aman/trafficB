/* Who is signed in, and a way out, on the staff pages outside the dashboard (map, 3D city, Ask, Passed vehicles,
   Storage, Fines & payments, the printable notice). A page marks the spot with <div data-session></div>; this fills it
   with the person's name, their role and a Sign out button. It also applies the light / dark choice made on the
   dashboard, so every page looks the same. Text from the server only ever goes in through textContent.

   Signing out is POST /api/logout and then the sign-in page. If the request does not get through, the page says so
   and stays: going to /login with the session still alive would just bounce the person back here, signed in. */
(() => {
  "use strict";
  try { const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) { /* storage blocked */ }

  const ROLE = { admin: "Administrator", controller: "Traffic police", driver: "Driver" };
  // On a page that loads i18n.js (the printable notice) the block follows the English / Bangla switch.
  const T = (key, en) => (window.I18N ? window.I18N.t(key) : en);

  async function signOut(btn, errBox) {
    if (btn.disabled) return;
    btn.disabled = true;
    btn.textContent = T("s.signingout", "Signing out…");
    if (errBox) errBox.textContent = "";
    try {
      const r = await fetch("/api/logout", { method: "POST" });
      if (!r.ok && r.status !== 401) throw new Error(String(r.status));
      location.href = "/login";
    } catch (e) {
      btn.disabled = false;
      btn.textContent = T("s.signout", "Sign out");
      if (errBox) errBox.textContent = T("s.outfail", "Could not sign out: the server did not answer. Check your connection and try again.");
    }
  }

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  // The button goes in at once, so there is always a way out even before (or without) /api/me answering.
  function build(box) {
    box.classList.add("session");
    box.textContent = "";
    const who = el("span", "session-who");
    const name = el("b", "session-name", "");
    const role = el("span", "session-role", "");
    const sr = el("span", "sr-only", T("s.signedinas", "Signed in as "));
    who.append(sr, name, role);
    const btn = el("button", "btn small session-out", T("s.signout", "Sign out"));
    btn.type = "button";
    if (window.I18N) { sr.dataset.i18n = "s.signedinas"; btn.dataset.i18n = "s.signout"; }
    const err = el("span", "session-err");
    err.setAttribute("role", "alert");
    btn.addEventListener("click", () => signOut(btn, err));
    box.append(who, btn, err);
    return { who, name, role };
  }

  async function start() {
    const parts = Array.from(document.querySelectorAll("[data-session]")).map(build);
    if (!parts.length) return;
    let me = null;
    try { const r = await fetch("/api/me"); if (r.ok) me = await r.json(); } catch (e) { /* offline: the button still works when it is back */ }
    if (!me || !me.signed_in) return;          // the page's own script sends anyone signed out to /login
    const name = me.name || me.username || me.licence_no || "";
    parts.forEach((p) => {
      p.name.textContent = name;
      p.name.title = name;
      p.role.textContent = ROLE[me.role] || me.role || "";
      if (window.I18N && ROLE[me.role]) { p.role.dataset.i18n = "role." + me.role; p.role.textContent = window.I18N.t("role." + me.role); }
    });
  }

  window.Session = { signOut };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
