/* The sign-in gate shared by every page.

   The site is open to look at: anyone can open any page and move around it. What is behind the lock is the data and
   the work - every /api/ call except the sign-in ones needs a session, and the server refuses (401) without one,
   whatever this file does. This file is the courtesy on top of that lock:

   - Signed out, a page asks for nothing: AuthGate.fetch refuses a read (GET) without sending it, so a page can show an
     empty "Sign in to see ..." state instead of data, and no request leaves the browser.
   - An action (POST / PUT / PATCH / DELETE, an upload, a question) opens the sign-in popup instead. When the person
     signs in, the same request is sent with the same body - nothing has to be typed or chosen again. Closing the
     popup, or a sign-in that fails or gives an account of the wrong kind, drops the action: it is never sent.
   - A session that ends while a page is open (401) opens the same popup, and the request is sent again after it.
   - Signing out reloads the page, which throws away everything it had loaded.

   A page says which accounts it serves on its <script> tag: data-roles="admin controller" (the default, staff pages)
   or data-roles="driver" (the driver portal). Text from the server only ever goes in through textContent. */
(() => {
  "use strict";
  const script = document.currentScript;
  const ROLES = ((script && script.dataset.roles) || "admin controller").split(/\s+/).filter(Boolean);
  const HOME = { driver: "/portal", admin: "/", controller: "/" };

  // Pages that open inside the control room (app.js pageEmbedded). Opened on their own, they go to the control room
  // at that page, so the menu is always there; inside it, they hand sign-in to the control room's own gate (`host`).
  const EMBEDDABLE = { "/map": "map", "/city": "city", "/corridor": "corridor", "/query": "query", "/storage": "storage", "/passed": "passed", "/payments": "payments" };
  let host = null;
  try {
    if (window.parent !== window && window.parent.location.origin === location.origin && window.parent.AuthGate) host = window.parent.AuthGate;
  } catch (e) { /* a page of another site around this one: no host */ }
  const page = EMBEDDABLE[location.pathname.replace(/\/$/, "")];
  if (!host && page && window.parent === window) {
    location.replace("/#/" + page + (location.search ? "?" + location.search.slice(1) : ""));
  }
  if (host && (location.pathname === "/" || location.pathname === "/portal")) {
    window.top.location.replace(location.href);      // the server sent this frame home: the whole window goes instead
  }
  if (host) {
    document.documentElement.classList.add("ag-embedded");
    // A link to another of these pages moves the control room to it, rather than opening it inside this frame.
    document.addEventListener("click", (e) => {
      const a = e.target.closest && e.target.closest("a[href]");
      if (!a || a.target || e.ctrlKey || e.metaKey || e.shiftKey) return;
      const u = new URL(a.href, location.href);
      const name = u.origin === location.origin && EMBEDDABLE[u.pathname.replace(/\/$/, "")];
      if (!name) return;
      e.preventDefault();
      window.parent.location.hash = "#/" + name + (u.search ? "?" + u.search.slice(1) : "");
    });
  }

  // Words: from i18n.js when the page loads it (the portal, the notice), else English.
  const EN = {
    "g.title": "Sign in to continue", "g.why": "You need to be signed in to do this. Nothing has been sent yet.",
    "g.expired": "Your session has ended. Sign in again to carry on; what you were doing is kept.",
    "g.cancel": "Cancel", "g.close": "Close", "g.prompt": "Sign in to see this.", "g.signin": "Sign in",
    "g.cancelled": "Sign-in was cancelled, so nothing was done.", "g.needsignin": "Sign in to see this.",
    "g.wrongdriver": "You are signed in with a driver account. This page is for traffic police and staff; your own citations are on the driver portal.",
    "g.wrongstaff": "You are signed in with a staff account. The driver portal is for drivers; your work is in the control room.",
    "g.openportal": "Open my citations", "g.opendash": "Open the control room",
    "g.visitor": "Visitor view", "g.dash": "Control room", "g.portal": "Driver portal",
    "l.tdriver": "I am a driver", "l.tstaff": "Traffic police / staff", "l.who": "Who is signing in",
    "l.licence": "Driving licence number", "l.licenceph": "e.g. DK-1234567…", "l.code": "The 6-digit code sent to your mobile",
    "l.sendcode": "Send me a code", "l.sending": "Sending the code…", "l.signin": "Sign in", "l.signingin": "Signing in…",
    "l.restart": "Use a different licence number", "l.user": "Username", "l.pass": "Password", "l.or": "or",
    "l.gnew": "New here? Signing in with Google creates your driver account.", "l.invite": "This site is invite-only for now.",
    "l.needlicence": "Type your driving licence number first, e.g. DK-1234567.", "l.needcode": "Type the 6-digit code from the text message.",
    "l.needboth": "Type your username and password.", "l.fail": "Sign-in did not work (error {n}). Please try again.",
    "l.demo": "Shown because this server is in demonstration mode. A hosted one sends it by SMS and never displays it.",
    "err.offline": "We could not reach the server. Check your internet connection and try again.",
    "err.server": "Something went wrong on our side. Please try again in a few minutes.",
    "s.signout": "Sign out", "s.signingout": "Signing out…",
    "s.outfail": "Could not sign out: the server did not answer. Check your connection and try again.",
  };
  const T = (k, v) => {
    if (window.I18N && window.I18N.has(k)) return window.I18N.t(k, v);
    return String(EN[k] || k).replace(/\{(\w+)\}/g, (_, n) => (v && v[n] !== undefined ? v[n] : ""));
  };

  let me = null;                                 // /api/me, once known: { signed_in, role, name, ... }
  const signInHandlers = [];
  let pending = null;                            // the open popup's promise, shared by every caller that waits on it

  class SignInNeeded extends Error {
    constructor(msg) { super(msg || T("g.needsignin")); this.signedOut = true; this.status = 401; }
  }

  // The one request a signed-out page makes: who am I. /api/me is public and answers {signed_in:false}.
  async function loadMe() {
    try {
      const r = await fetch("/api/me", { cache: "no-store", credentials: "same-origin" });
      me = r.ok ? await r.json() : { signed_in: false };
    } catch (e) { me = { signed_in: false, offline: true }; }
    return me;
  }
  const ready = loadMe();
  const signedIn = () => !!(me && me.signed_in);
  const roleOk = (m) => !!(m && m.signed_in && ROLES.includes(m.role));

  // ---------------------------------------------------------------- the popup
  const CSS = `
  .ag-dialog { border: 0; padding: 0; border-radius: 14px; width: min(440px, calc(100vw - 24px)); max-height: calc(100vh - 24px);
    background: var(--surface-1, #fff); color: var(--text-primary, #111); box-shadow: 0 20px 60px rgba(0,0,0,.35); }
  .ag-dialog::backdrop { background: rgba(0,0,0,.5); }
  .ag-in { padding: 20px 22px 18px; }
  .ag-head { display: flex; align-items: flex-start; gap: 10px; margin-bottom: 6px; }
  .ag-head h2 { font-size: 18px; margin: 0; flex: 1; }
  .ag-x { background: none; border: 0; color: var(--text-muted, #666); font-size: 22px; line-height: 1; cursor: pointer; padding: 0 4px; }
  .ag-sub { color: var(--text-muted, #666); font-size: 13px; line-height: 1.5; margin: 0 0 14px; }
  .ag-tabs { display: flex; gap: 4px; background: var(--surface-2, #eee); padding: 4px; border-radius: 9px; margin-bottom: 14px; }
  .ag-tabs button { flex: 1; padding: 8px; border: 0; border-radius: 6px; background: transparent; color: var(--text-secondary, #444);
    font: inherit; font-size: 13px; cursor: pointer; }
  .ag-tabs button.on { background: var(--surface-1, #fff); color: var(--text-primary, #111); font-weight: 600; box-shadow: var(--shadow, none); }
  .ag-dialog .field { display: block; margin-bottom: 12px; }
  .ag-dialog input { width: 100%; font-size: 16px; }
  .ag-dialog .btn.ag-wide { width: 100%; justify-content: center; margin-top: 4px; }
  .ag-msg { font-size: 13px; padding: 9px 11px; border-radius: 7px; margin-bottom: 12px; line-height: 1.45; }
  .ag-msg.err { background: color-mix(in srgb, var(--critical-ink, #c00) 14%, transparent); color: var(--critical-ink, #c00); }
  .ag-msg.ok { background: color-mix(in srgb, var(--accent, #2a6) 14%, transparent); color: var(--accent, #2a6); }
  .ag-code { font-size: 24px; letter-spacing: 7px; font-weight: 700; text-align: center; padding: 8px; background: var(--surface-3, #ddd);
    border-radius: 7px; margin: 8px 0; }
  .ag-g { display: flex; justify-content: center; min-height: 44px; }
  .ag-note { font-size: 12px; color: var(--text-muted, #666); text-align: center; margin-top: 8px; line-height: 1.45; }
  .ag-or { display: flex; align-items: center; gap: 10px; margin: 14px 0; color: var(--text-muted, #666); font-size: 12px; }
  .ag-or::before, .ag-or::after { content: ""; flex: 1; height: 1px; background: var(--border, var(--surface-3, #ddd)); }
  .ag-link { background: none; border: 0; padding: 6px 0; color: var(--accent, #2a6); font: inherit; font-size: 13px; cursor: pointer; text-decoration: underline; }
  .ag-foot { display: flex; justify-content: flex-end; gap: 8px; margin-top: 12px; }
  .ag-hide { display: none !important; }
  .ag-prompt { text-align: center; padding: 28px 18px; }
  .ag-prompt p { margin: 0 0 12px; color: var(--text-secondary, #444); line-height: 1.5; }
  .ag-visitor { display: inline-flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .ag-switch { display: inline-flex; background: var(--surface-2, #eee); padding: 3px; border-radius: 8px; gap: 2px; }
  .ag-switch a { padding: 4px 10px; border-radius: 6px; font-size: 12px; color: var(--text-secondary, #444); text-decoration: none; }
  .ag-switch a[aria-current] { background: var(--surface-1, #fff); color: var(--text-primary, #111); font-weight: 600; box-shadow: var(--shadow, none); }
  .ag-tag { font-size: 12px; color: var(--text-muted, #666); }
  .ag-embedded [data-session], .ag-embedded .embed-hide { display: none !important; }`;
  function styles() {
    if (document.getElementById("ag-css")) return;
    const s = document.createElement("style");
    s.id = "ag-css";
    s.textContent = CSS;
    document.head.appendChild(s);
  }
  const el = (tag, attrs = {}, text) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v; else if (k === "hidden") n.hidden = !!v; else n.setAttribute(k, v);
    }
    if (text !== undefined) n.textContent = text;
    return n;
  };

  let options = null;                            // /api/login/options: which methods, and Google's public client id
  async function loginOptions() {
    if (options) return options;
    try { const r = await fetch("/api/login/options", { cache: "no-store" }); options = r.ok ? await r.json() : {}; }
    catch (e) { options = {}; }
    return options;
  }

  async function post(url, body) {
    let r;
    try {
      r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
                             credentials: "same-origin", cache: "no-store" });
    } catch (e) { throw new Error(T("err.offline")); }
    let data = {}; try { data = await r.json(); } catch (e) { /* no body */ }
    if (!r.ok) throw new Error((typeof data.detail === "string" && data.detail) || (r.status >= 500 ? T("err.server") : T("l.fail", { n: r.status })));
    return data;
  }

  // Builds the dialog; resolves with the signed-in /api/me, or rejects (SignInNeeded) when it is closed.
  function popup(reason) {
    styles();
    return new Promise((resolve, reject) => {
      const dlg = el("dialog", { class: "ag-dialog", "aria-labelledby": "ag-h" });
      const box = el("div", { class: "ag-in" });
      const head = el("div", { class: "ag-head" });
      const h = el("h2", { id: "ag-h" }, T("g.title"));
      const x = el("button", { type: "button", class: "ag-x", "aria-label": T("g.close") }, "×");
      head.append(h, x);
      const sub = el("p", { class: "ag-sub" }, T(reason === "expired" ? "g.expired" : "g.why"));
      const msg = el("div", { "aria-live": "polite" });
      const say = (text, kind = "err") => {
        msg.textContent = "";
        if (!text) return;
        const d = el("div", { class: "ag-msg " + kind }, text);
        if (kind === "err") d.setAttribute("role", "alert");
        msg.appendChild(d);
      };

      // Google
      const gBlock = el("div", { hidden: true });
      const gBtn = el("div", { class: "ag-g" });
      const gNote = el("div", { class: "ag-note" }, T("l.gnew"));
      const gOr = el("div", { class: "ag-or" }, T("l.or"));
      gBlock.append(gBtn, gNote, gOr);

      // Licence + code (drivers) and username + password (staff)
      const others = el("div");
      const tabs = el("div", { class: "ag-tabs", role: "group", "aria-label": T("l.who") });
      const tDrv = el("button", { type: "button", class: "on", "aria-pressed": "true" }, T("l.tdriver"));
      const tStf = el("button", { type: "button", "aria-pressed": "false" }, T("l.tstaff"));
      tabs.append(tDrv, tStf);
      const fDrv = el("form", { novalidate: "" });
      const licL = el("label", { class: "field" }); licL.append(el("span", {}, T("l.licence")));
      const lic = el("input", { autocomplete: "username", placeholder: T("l.licenceph"), spellcheck: "false", autocapitalize: "characters" });
      licL.append(lic);
      const codeStep = el("div", { hidden: true });
      const codeShown = el("div");
      const codeL = el("label", { class: "field" }); codeL.append(el("span", {}, T("l.code")));
      const code = el("input", { inputmode: "numeric", maxlength: "6", autocomplete: "one-time-code", placeholder: "000000", spellcheck: "false" });
      codeL.append(code);
      codeStep.append(codeShown, codeL);
      const dGo = el("button", { type: "submit", class: "btn primary ag-wide" }, T("l.sendcode"));
      const restart = el("button", { type: "button", class: "ag-link", hidden: true }, T("l.restart"));
      fDrv.append(licL, codeStep, dGo, restart);
      const fStf = el("form", { novalidate: "", hidden: true });
      const userL = el("label", { class: "field" }); userL.append(el("span", {}, T("l.user")));
      const user = el("input", { autocomplete: "username", spellcheck: "false", autocapitalize: "none" });
      userL.append(user);
      const passL = el("label", { class: "field" }); passL.append(el("span", {}, T("l.pass")));
      const pass = el("input", { type: "password", autocomplete: "current-password" });
      passL.append(pass);
      const sGo = el("button", { type: "submit", class: "btn primary ag-wide" }, T("l.signin"));
      fStf.append(userL, passL, sGo);
      others.append(tabs, fDrv, fStf);

      // After a sign-in with an account this page does not serve: say so, and where that account belongs.
      const wrong = el("div", { hidden: true });

      const foot = el("div", { class: "ag-foot" });
      const cancel = el("button", { type: "button", class: "btn" }, T("g.cancel"));
      foot.append(cancel);
      box.append(head, sub, msg, gBlock, others, wrong, foot);
      dlg.append(box);
      document.body.appendChild(dlg);

      let done = false;
      const finish = (ok, value) => {
        if (done) return;
        done = true;
        try { dlg.close(); } catch (e) { /* already closed */ }
        dlg.remove();
        if (ok) resolve(value); else reject(new SignInNeeded(T("g.cancelled")));
      };
      x.onclick = () => finish(false);
      cancel.onclick = () => finish(false);
      dlg.addEventListener("cancel", (e) => { e.preventDefault(); finish(false); });     // Escape
      dlg.addEventListener("click", (e) => { if (e.target === dlg) finish(false); });     // a click on the backdrop

      // Signed in: check the account suits this page before anything is resumed.
      async function signedInNow() {
        const m = await loadMe();
        if (!m.signed_in) { say(T("l.fail", { n: 401 })); return; }
        if (roleOk(m)) { finish(true, m); return; }
        sub.textContent = "";
        gBlock.hidden = true; others.hidden = true; msg.textContent = "";
        wrong.textContent = "";
        wrong.hidden = false;
        wrong.append(el("div", { class: "ag-msg err", role: "alert" }, T(m.role === "driver" ? "g.wrongdriver" : "g.wrongstaff")));
        const go = el("a", { class: "btn primary ag-wide", href: HOME[m.role] || "/" }, T(m.role === "driver" ? "g.openportal" : "g.opendash"));
        wrong.append(go);
        cancel.textContent = T("g.close");
      }

      const busy = async (btn, text, fn, restore) => {
        btn.disabled = true; btn.textContent = text;
        try { return await fn(); } finally { btn.disabled = false; restore(); }
      };
      let stage = "licence";
      const dLabel = () => { dGo.textContent = T(stage === "code" ? "l.signin" : "l.sendcode"); };
      const tab = (driver) => {
        tDrv.classList.toggle("on", driver); tStf.classList.toggle("on", !driver);
        tDrv.setAttribute("aria-pressed", String(driver)); tStf.setAttribute("aria-pressed", String(!driver));
        fDrv.hidden = !driver; fStf.hidden = driver; say("");
      };
      tDrv.onclick = () => tab(true);
      tStf.onclick = () => tab(false);
      fDrv.onsubmit = async (e) => {
        e.preventDefault();
        if (dGo.disabled) return;
        const licence = lic.value.trim();
        if (!licence) { say(T("l.needlicence")); lic.focus(); return; }
        try {
          if (stage === "licence") {
            const r = await busy(dGo, T("l.sending"), () => post("/api/login/code", { licence_no: licence }), dLabel);
            stage = "code"; codeStep.hidden = false; restart.hidden = false; lic.readOnly = true; dLabel(); code.focus();
            say(r.message, "ok");
            codeShown.textContent = "";
            if (r.demo_code) {
              codeShown.append(el("div", { class: "ag-code", translate: "no" }, r.demo_code), el("div", { class: "ag-note" }, T("l.demo")));
            }
          } else {
            const c = code.value.replace(/\s+/g, "");
            if (!/^\d{6}$/.test(c)) { say(T("l.needcode")); code.focus(); return; }
            await busy(dGo, T("l.signingin"), () => post("/api/login/verify", { licence_no: licence, code: c }), dLabel);
            await signedInNow();
          }
        } catch (err) { say(err.message); }
      };
      restart.onclick = () => {
        stage = "licence"; codeStep.hidden = true; restart.hidden = true; codeShown.textContent = "";
        code.value = ""; lic.readOnly = false; dLabel(); say(""); lic.focus();
      };
      fStf.onsubmit = async (e) => {
        e.preventDefault();
        if (sGo.disabled) return;
        if (!user.value.trim() || !pass.value) { say(T("l.needboth")); (user.value.trim() ? pass : user).focus(); return; }
        try {
          await busy(sGo, T("l.signingin"), () => post("/api/login", { username: user.value.trim(), password: pass.value }),
                     () => { sGo.textContent = T("l.signin"); });
          await signedInNow();
        } catch (err) { say(err.message); pass.select(); }
      };

      // Which methods the server allows, and Google's button when it has a client id. Google's script is only
      // fetched now that someone has asked to sign in, never on a plain visit.
      loginOptions().then((o) => {
        const methods = Array.isArray(o.methods) ? o.methods : ["password", "otp", "google"];
        const pw = methods.includes("password"), otp = methods.includes("otp");
        if (!pw && !otp) { others.hidden = true; gOr.classList.add("ag-hide"); }
        else if (!pw) { tabs.classList.add("ag-hide"); fStf.hidden = true; }
        else if (!otp) { tabs.classList.add("ag-hide"); fDrv.hidden = true; fStf.hidden = false; }
        if (methods.length === 1 && methods[0] === "google") gNote.textContent = T("l.invite");
        if (!o.google_client_id || !methods.includes("google")) return;
        const draw = () => {
          gBlock.hidden = false;
          window.google.accounts.id.initialize({
            client_id: o.google_client_id, ux_mode: "popup", auto_select: false, cancel_on_tap_outside: true,
            callback: async (resp) => {
              try { await post("/api/login/google", { credential: resp.credential }); await signedInNow(); }
              catch (err) { say(err.message); }
            },
          });
          gBtn.textContent = "";
          window.google.accounts.id.renderButton(gBtn, { type: "standard", theme: "outline", size: "large", text: "continue_with",
            shape: "rectangular", width: Math.min(380, Math.max(200, box.clientWidth - 44)),
            locale: window.I18N ? window.I18N.lang() : "en" });
        };
        if (window.google && window.google.accounts) { draw(); return; }
        const s = document.createElement("script");
        s.src = "https://accounts.google.com/gsi/client";
        s.async = true;
        s.onload = () => { if (!done) draw(); };
        document.head.appendChild(s);
      });

      dlg.showModal();
      if (matchMedia("(pointer: fine)").matches) setTimeout(() => (fDrv.hidden ? (fStf.hidden ? cancel : user) : lic).focus(), 30);
    });
  }

  // Resolves with /api/me once a suitable account is signed in (at once if one already is). `resuming` tells the
  // page's sign-in handlers that an action is about to be sent again, so they should not redraw the page under it.
  async function require({ reason = "", resuming = false } = {}) {
    await ready;
    if (roleOk(me) && reason !== "expired") return me;
    if (host) return viaHost(reason, resuming);
    if (!pending) {
      pending = popup(reason).then(async (m) => {
        const fns = signInHandlers.length ? signInHandlers : [reloadUnlessResuming];
        for (const fn of fns) { try { await fn(m, { resuming }); } catch (e) { /* a page's own trouble */ } }
        return m;
      }).finally(() => { pending = null; });
    }
    return pending;
  }

  // Inside the control room the popup is the control room's, over the whole window. Without an action waiting, the
  // control room draws this page again after the sign-in (this frame is replaced); with one, this page carries on,
  // runs its own sign-in handlers and then sends the action.
  function viaHost(reason, resuming) {
    if (!pending) {
      pending = host.require({ reason, resuming }).then(async (m) => {
        me = await loadMe();
        if (!roleOk(me)) throw new SignInNeeded(T(me.role === "driver" ? "g.wrongdriver" : "g.needsignin"));
        if (resuming) {
          for (const fn of signInHandlers) { try { await fn(me, { resuming }); } catch (e) { /* a page's own trouble */ } }
        }
        return me;
      }).finally(() => { pending = null; });
    }
    return pending;
  }

  // fn() is the action; it runs only with a session. A 401 from it (the session ended) asks for sign-in again and
  // runs it once more. Errors carry .status, as the pages' own helpers set it.
  async function guard(fn) {
    await ready;
    if (!roleOk(me)) await require({ resuming: true });
    try { return await fn(); }
    catch (e) {
      if (e && e.status === 401) {
        me = { signed_in: false };
        await require({ reason: "expired", resuming: true });
        return fn();
      }
      throw e;
    }
  }

  // fetch() for /api/: a read while signed out is refused here, without a request; anything else waits for sign-in.
  // Returns the Response, like fetch, never a 401 one.
  async function gatedFetch(url, init = {}) {
    await ready;
    const method = (init.method || "GET").toUpperCase();
    if (!roleOk(me) && (method === "GET" || method === "HEAD")) throw new SignInNeeded();
    return guard(async () => {
      const r = await fetch(url, { credentials: "same-origin", ...init });
      if (r.status === 401) { const e = new SignInNeeded(); throw e; }
      return r;
    });
  }

  async function signOut() {
    if (host) return host.signOut();               // the whole control room signs out and reloads
    try {
      const r = await fetch("/api/logout", { method: "POST", credentials: "same-origin", cache: "no-store" });
      if (!r.ok && r.status !== 401) throw new Error(String(r.status));
    } catch (e) { throw new Error(T("s.outfail")); }
    me = { signed_in: false };
    try { sessionStorage.clear(); } catch (e) { /* storage blocked */ }
    // A fresh load of the page, without the hash or query (they can name a case or a question): nothing the
    // signed-in page held survives in memory.
    location.replace(location.pathname);
  }

  // "Sign in to see this" in place of data. The button opens the popup; after sign-in the page's handlers redraw it.
  function prompt(container, text, { prepend = false } = {}) {
    styles();
    const card = el("div", { class: "card ag-prompt", "data-signed-out": "" });
    card.append(el("p", {}, text || T("g.prompt")));
    const b = el("button", { type: "button", class: "btn primary" }, T("g.signin"));
    b.onclick = () => require().catch(() => { /* cancelled: stay */ });
    card.append(b);
    if (!container) return card;
    if (prepend) container.prepend(card); else { container.textContent = ""; container.append(card); }
    return card;
  }

  // The signed-out visitor's corner of the header: switch between the control room and the driver portal, and sign in.
  function visitorBox(container, current) {
    styles();
    container.textContent = "";
    const wrap = el("span", { class: "ag-visitor" });
    wrap.append(el("span", { class: "ag-tag" }, T("g.visitor")));
    const sw = el("span", { class: "ag-switch", role: "group", "aria-label": T("g.visitor") });
    const a1 = el("a", { href: "/" }, T("g.dash"));
    const a2 = el("a", { href: "/portal" }, T("g.portal"));
    (current === "portal" ? a2 : a1).setAttribute("aria-current", "page");
    sw.append(a1, a2);
    const b = el("button", { type: "button", class: "btn small primary" }, T("g.signin"));
    b.onclick = () => require().catch(() => { /* cancelled */ });
    wrap.append(sw, b);
    container.append(wrap);
    return wrap;
  }

  // What a page does once someone signs in through the popup. With no handler of its own a page reloads (which
  // only happens when no action is waiting to be resumed: an action resumes in the page as it stands).
  function onSignIn(fn) { signInHandlers.push(fn); }
  function reloadUnlessResuming(m, ctx) { if (!ctx.resuming) location.reload(); }

  // /login (an old bookmark, or a link) arrives as ?signin=1: open the popup once, then tidy the address.
  ready.then(() => {
    const q = new URLSearchParams(location.search);
    if (!q.has("signin")) return;
    q.delete("signin");
    history.replaceState(null, "", location.pathname + (q.toString() ? "?" + q : "") + location.hash);
    if (!roleOk(me)) {
      const open = () => require().catch(() => { /* cancelled */ });
      if (document.readyState === "complete") open(); else window.addEventListener("load", open);
    }
  });

  if (host) styles();                            // hides the page's own back link and sign-out box at once

  window.AuthGate = { ready, me: () => me, signedIn, roleOk: () => roleOk(me), require, guard, fetch: gatedFetch,
                      signOut, prompt, visitorBox, onSignIn, SignInNeeded, t: T };
})();
