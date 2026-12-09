(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  // Every word the page writes itself comes from i18n.js (English / Bangla). What the server writes - the AI's
  // explanation, its messages, the fine schedule's text - is shown as it comes, in English.
  const T = (k, v) => I18N.t(k, v);
  const H = (k, v) => I18N.html(k, v);
  const bn = () => I18N.lang() === "bn";
  const N = (n) => I18N.num(n);
  // Marks text that stays in English on the Bangla page (hidden on the English page by CSS).
  const enNote = () => `<span class="en-note" data-i18n="inEnglish">${esc(T("inEnglish"))}</span>`;

  // Pictures and the clip arrive as signed links that expire (an hour), already complete URLs: nothing here
  // builds a path to a file, and there is no path in the page to build one from.
  const api = async (u, o) => {
    let r;
    // Through the sign-in gate (authgate.js): signed out, nothing is sent; an action waits for the popup.
    try { r = await AuthGate.fetch(u, { headers: { "Content-Type": "application/json" }, ...o }); }
    catch (e) { if (e && e.signedOut) throw e; throw new Error(T("err.offline")); }
    let d = {}; try { d = await r.json(); } catch (e) { /* empty */ }
    if (!r.ok) throw new Error((typeof d.detail === "string" && d.detail) || (r.status >= 500 ? T("err.server") : T("err.generic")));
    return d;
  };
  // Show a message in a box, as text (never as markup).
  const say = (el, text, kind = "") => { if (!el) return; el.className = "p-msg" + (kind ? " " + kind : ""); el.textContent = text || ""; };
  const when = (v) => v.wall_time || (v.video_time_s != null ? T("p.secs", { n: N(Math.round(+v.video_time_s)) }) : "");
  const stamp = (s) => (s || "").replace("T", " ");
  // The violation's and the vehicle's names in Bangla where the page knows them; otherwise the server's English.
  const title = (v) => (bn() && I18N.has("v." + v.code) ? T("v." + v.code) : v.title || "");
  const cls = (c) => (c && bn() && I18N.has("c." + c) ? T("c." + c) : c || "");
  const kmh = (k) => `${N(Math.round(k))} ${T("kmh")}`;

  // What is on screen, so a change of language can draw it again.
  let view = { kind: "list" };

  $("#out").onclick = async () => {
    const b = $("#out");
    if (b.disabled) return;
    b.disabled = true; b.textContent = T("s.signingout"); $("#out-err").textContent = "";
    try { await AuthGate.signOut(); }
    catch (e) { b.disabled = false; b.textContent = T("s.signout"); $("#out-err").textContent = T("p.outfail") + " " + e.message; }
  };

  // Signed out: the portal as it looks, with the visitor's switch (control room / driver portal) and a Sign in button
  // in the header, and a sign-in prompt where the citations would be. Nothing about anyone's citations is asked for.
  const sessionBox = $(".p-head .session");
  const sessionHTML = sessionBox.innerHTML;
  function visitor() {
    AuthGate.visitorBox(sessionBox, "portal");
    AuthGate.prompt($("#body"), T("g.portalprompt"));
  }

  async function load() {
    view = { kind: "list" };
    await AuthGate.ready;
    if (!AuthGate.signedIn()) { visitor(); return; }
    if (!sessionBox.querySelector("#out")) sessionBox.innerHTML = sessionHTML;
    const me = await api("/api/me");
    $("#who").textContent = me.name || me.licence_no || "";
    const r = await api("/api/portal/violations");
    const vehicles = r.vehicles || [];
    const plates = vehicles.map((v) => `<span class="plate${v.verified ? "" : " pending"}"><span translate="no">${esc(v.plate_en || v.plate_key)}</span>${
      v.verified ? "" : " · " + esc(T("p.awaiting"))}</span>`).join("");
    const note = r.note ? (bn() && I18N.has("p.note") ? T("p.note") : r.note) : "";

    $("#body").innerHTML = `
      <section class="card" aria-labelledby="cit-h">
        <div class="card-head"><h2 id="cit-h">${esc(T("p.citations"))}</h2><span class="spacer" style="flex:1"></span>
          <span class="small muted">${esc(T(r.total === 1 ? "p.count1" : "p.countN", { n: N(r.total) }))}</span></div>
        ${note ? `<div class="p-note">${esc(note)}</div>` : ""}
        <div id="cases">${r.items.length ? r.items.map(card).join("")
          : `<div class="empty">${esc(T("p.none"))}<br><span class="small">${esc(T("p.nonehelp"))}</span></div>`}</div>
      </section>
      <section class="card" aria-labelledby="veh-h">
        <div class="card-head"><h2 id="veh-h">${esc(T("p.vehicles"))}</h2></div>
        <div class="plates">${plates || `<span class="muted small">${esc(T("p.novehicles"))}</span>`}</div>
        <form class="p-add" id="add-form" novalidate>
          <label class="field" for="plate">${esc(T("p.addlabel"))}</label>
          <div class="row">
            <input id="plate" name="plate" placeholder="${esc(T("p.addph"))}" autocomplete="off" spellcheck="false"
                   autocapitalize="characters" enterkeyhint="done" style="flex:1 1 220px">
            <button class="btn" id="add" type="submit">${esc(T("p.add"))}</button>
          </div>
          <div id="add-msg" class="p-msg" role="status"></div>
        </form>
        <div class="small muted" style="margin-top:7px">${esc(T("p.addnote"))}</div>
      </section>`;

    $("#add-form").onsubmit = async (e) => {
      e.preventDefault();
      const plate = $("#plate").value.trim(), btn = $("#add"), msg = $("#add-msg");
      if (!plate) { say(msg, T("p.addneed"), "bad"); $("#plate").focus(); return; }
      btn.disabled = true; btn.textContent = T("p.adding"); say(msg, "");
      try {
        const res = await api("/api/portal/vehicles", { method: "POST", body: JSON.stringify({ plate }) });
        await load();
        say($("#add-msg"), bn() || !res.message ? T("p.added") : res.message, "ok");
      } catch (err) { say(msg, err.message, "bad"); btn.disabled = false; btn.textContent = T("p.add"); }
    };
    document.querySelectorAll(".case").forEach((el) => {
      el.onclick = () => detail(+el.dataset.id);
      el.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); detail(+el.dataset.id); } };
    });
    returnBanner();
    annotateStates();
  }

  // ---- paying a fine (WP18). Nothing here handles card details: the SSLCommerz button sends the driver to the
  // gateway's own page, and the test gateway has two buttons and no fields.
  const STATE = { unpaid: ["p.st.unpaid", ""], paid: ["p.st.paid", "ok"], paused: ["p.st.paused", "review"], cancelled: ["p.st.cancelled", "void"] };
  const stateBadge = (st) => { const s = STATE[st.state]; return `<span class="badge ${s ? s[1] : ""}">${esc(s ? T(s[0]) : st.state)}</span>`; };
  const money = (st) => (st.amount_bdt == null ? T("p.notset") : T("p.money", { n: N(st.amount_bdt) }));

  // The gateway sends the browser back to /portal?payment=...; say what happened, then clean the address.
  let banner = null;
  function returnBanner() {
    const q = new URLSearchParams(location.search), r = q.get("payment");
    if (r) { banner = { paid: "ok", checking: "", cancelled: "bad", failed: "bad" }[r] !== undefined ? r : null; history.replaceState(null, "", "/portal"); }
    if (!banner) return;
    const kind = { paid: "ok", checking: "", cancelled: "bad", failed: "bad" }[banner];
    $("#body").insertAdjacentHTML("afterbegin", `<div class="pay-banner ${kind}" role="status">${esc(T("p.r." + banner))}</div>`);
  }

  async function annotateStates() {
    try {
      const r = await api("/api/portal/citations/states");
      document.querySelectorAll(".case[data-no]").forEach((el) => {
        const st = r.items[el.dataset.no];
        if (st) el.querySelector(".meta").insertAdjacentHTML("beforeend", `<br>${esc(money(st))} ${stateBadge(st)}`);
      });
    } catch (e) { /* the list still works without amounts */ }
  }

  async function payBox(no, back) {
    const box = $("#paybox");
    if (!box) return;
    const st = await api(`/api/portal/citations/${encodeURIComponent(no)}/payment`);
    if (!box.isConnected) return;
    box.innerHTML = `<div class="small"><b>${esc(T("p.payment"))}</b> ${stateBadge(st)}</div>
      <div class="pay-amount" style="margin:6px 0">${esc(money(st))}</div>
      <div class="small muted">${esc(T("p.dueby", { d: st.due_at || "" }))}${st.note ? " " + esc(st.note) + enNote() : ""}</div>
      ${st.reason ? `<div class="small" style="margin-top:6px">${esc(st.reason)}${enNote()}</div>` : ""}
      ${st.state === "paid" ? `<div class="small" style="margin-top:6px">${esc(T("p.paidat", { d: stamp(st.paid_at) }))}${st.provider === "test" ? ` <span class="pay-test">${esc(T("p.testpaid"))}</span>` : ""}
        <br><a class="btn small" style="margin-top:8px" href="/api/portal/citations/${encodeURIComponent(no)}/invoice.pdf">${esc(T("p.invoice"))}</a></div>` : ""}
      ${st.can_pay ? `<button class="btn primary" id="paybtn" type="button" style="margin-top:10px">${esc(T("p.paybtn"))}</button>` : ""}`;
    const b = $("#paybtn");
    if (b) b.onclick = () => payDialog(no, st, back);
  }

  function payDialog(no, st, back) {
    const pr = st.providers;
    const ov = document.createElement("div");
    ov.className = "modal-back";
    ov.innerHTML = `<div class="modal" role="dialog" aria-modal="true" aria-label="${esc(T("p.paybtn"))}" tabindex="-1">
      <div class="modal-head"><h2 style="margin:0">${esc(T("p.paybtn"))}</h2><span class="spacer" style="flex:1"></span><button class="btn small" id="pclose" type="button">${esc(T("p.close"))}</button></div>
      <div class="pay-amount">${esc(money(st))}</div><div class="small muted">${esc(T("p.citno", { no }))}</div>
      <div class="pay-actions">
        ${pr.sslcommerz ? `<button class="btn primary" id="p-ssl" type="button">${esc(T("p.ssl"))}</button>
          <div class="small muted">${esc(T("p.sslleave"))}${pr.sslcommerz_live ? "" : " " + esc(T("p.sandbox"))} ${esc(T("p.nocard"))}</div>` : ""}
        ${pr.test ? `<div><span class="pay-test">${esc(T("p.testnote"))}</span></div>
          <button class="btn primary" id="p-ok" type="button">${esc(T("p.simok"))}</button>
          <button class="btn" id="p-no" type="button">${esc(T("p.simno"))}</button>` : ""}
        ${!pr.sslcommerz && !pr.test ? `<div class="small">${esc(T("p.nopay"))}</div>` : ""}
        <div class="small errors" id="perr" role="alert"></div></div></div>`;
    const opener = document.activeElement;
    document.body.appendChild(ov);
    $(".modal", ov).focus();
    const onKey = (e) => { if (e.key === "Escape") close(); };
    document.addEventListener("keydown", onKey);
    const close = () => { ov.remove(); document.removeEventListener("keydown", onKey); if (opener && opener.isConnected) opener.focus(); };
    $("#pclose", ov).onclick = close;
    const start = async (provider) => api(`/api/portal/citations/${encodeURIComponent(no)}/pay`, { method: "POST", body: JSON.stringify({ provider }) });
    const err = (e) => { $("#perr", ov).textContent = e.message; ov.querySelectorAll("button").forEach((x) => x.disabled = false); };
    const lock = () => ov.querySelectorAll(".pay-actions button").forEach((x) => x.disabled = true);
    if ($("#p-ssl", ov)) $("#p-ssl", ov).onclick = async () => { lock(); try { const r = await start("sslcommerz"); location.href = r.redirect; } catch (e) { err(e); } };
    const sim = (outcome) => async () => {
      lock();
      try {
        const r = await start("test");
        await api(`/api/portal/citations/${encodeURIComponent(no)}/pay/simulate`, { method: "POST", body: JSON.stringify({ tran_id: r.tran_id, outcome }) });
        close(); back();
      } catch (e) { err(e); }
    };
    if ($("#p-ok", ov)) { $("#p-ok", ov).onclick = sim("success"); $("#p-no", ov).onclick = sim("declined"); }
  }

  // One line for a list row: the citation, and where a dispute stands. Withdrawn citations stay listed as void.
  const badge = (c) => c.status === "withdrawn" ? `<span class="badge void">${esc(T("p.b.withdrawn"))}</span>`
    : c.dispute && c.dispute.status === "open" ? `<span class="badge review">${esc(T("p.b.review"))}</span>`
    : c.dispute && c.dispute.status === "upheld" ? `<span class="badge ok">${esc(T("p.b.decided"))}</span>` : "";
  const citeNo = (no) => esc(T("p.citno", { no: "\u0000" })).replace("\u0000", `<span translate="no">${esc(no)}</span>`);
  const citedLine = (v) => !v.citation ? "" : `<br><b>${citeNo(v.citation.number)}</b>${badge(v.citation)}`;
  // The fine as the driver reads it: the amount in their language, or the honest "set by the authority" until the
  // authority's schedule has one. The system never guesses an amount.
  const fineText = (c) => (bn() ? (c.fine_bdt == null ? T("p.finetbd") : T("p.money", { n: N(c.fine_bdt) })) : c.fine_text);

  const citationBox = (v) => {
    const c = v.citation;
    if (!c) return "";
    return `<div class="card" style="background:var(--surface-2)">
        <div class="small"><b>${citeNo(c.number)}</b>${badge(c)}</div>
        <div class="small secondary" style="margin-top:5px">${esc(T("p.issued", { d: stamp(c.issued_at) }))}
          ${esc(T("p.fine", { f: fineText(c) }))}${c.status === "withdrawn" ? " " + esc(T("p.voidnote")) : ""}</div>
        <div class="small muted" style="margin-top:7px">${esc(T("p.quote"))}</div></div>
      <div class="card pay-box" id="paybox"><div class="small muted">${esc(T("p.payloading"))}</div></div>
      ${disputeBox(c)}`;
  };

  // What happened, in plain English: written for the driver when the citation was issued (and, for a case the
  // automatic reviewer handled, checked against the record). It stays in English; the Bangla page says so.
  const explainBox = (v) => {
    const t = v.citation && v.citation.explanation;
    if (!t) return "";
    return `<div class="explain"><div class="explain-head">${esc(T("p.what"))}${enNote()}</div>
      <p lang="en">${esc(t)}</p>
      <div class="small muted">${esc(T("p.whatnote"))}</div></div>`;
  };

  // Dispute: status and the final reason are all a driver is shown of the review. What the authority's tools
  // made of the pictures is working material for the reviewer and is not displayed here.
  const disputeLabel = (d) => (bn() && I18N.has("p.d.s." + d.status) ? T("p.d.s." + d.status) : d.label);
  const disputeBox = (c) => {
    const d = c.dispute;
    if (d) {
      const done = d.status !== "open";
      return `<div class="card dispute"><div class="small"><b>${esc(T("p.d.yours"))}</b><span class="badge ${
        d.status === "accepted" ? "ok" : d.status === "open" ? "review" : ""}">${esc(disputeLabel(d))}</span></div>
        <div class="small muted" style="margin-top:4px">${esc(T("p.d.filed", { d: stamp(d.filed_at) }))}</div>
        <div class="small quote">${esc(d.statement)}</div>
        ${done && d.reason ? `<div class="small" style="margin-top:8px"><b>${esc(T("p.d.decision"))}${d.decided_at ? " (" + esc(stamp(d.decided_at)) + ")" : ""}</b>${enNote()}</div>
          <div class="small secondary quote" lang="en">${esc(d.reason)}</div>` : ""}
        ${!done ? `<div class="small muted" style="margin-top:6px">${esc(T("p.d.waiting"))}</div>` : ""}
        ${d.status === "upheld" ? `<div class="small muted" style="margin-top:6px">${esc(T("p.d.stands"))}</div>` : ""}
      </div>`;
    }
    if (!c.can_dispute) return c.cannot_reason ? `<div class="small muted" style="margin:10px 0">${esc(c.cannot_reason)}${enNote()}</div>` : "";
    return `<div class="card dispute"><div class="small"><b>${esc(T("p.d.title"))}</b></div>
      <div class="small muted" style="margin:4px 0 8px">${H("p.d.help", { until: c.until, days: N(c.window_days) })}</div>
      <label class="sr-only" for="stmt">${esc(T("p.d.label"))}</label>
      <textarea id="stmt" maxlength="2000" placeholder="${esc(T("p.d.ph"))}" aria-describedby="cnt"></textarea>
      <div class="row" style="margin-top:6px"><span class="small muted" id="cnt"></span><span class="spacer" style="flex:1"></span>
        <button class="btn" id="send" type="button">${esc(T("p.d.submit"))}</button></div>
      <div class="p-confirm" id="dconfirm" hidden>
        <div class="small"><b>${esc(T("p.d.sure"))}</b> ${esc(T("p.d.once"))}</div>
        <div class="row" style="margin-top:8px"><button class="btn primary" id="dyes" type="button">${esc(T("p.d.yes"))}</button>
          <button class="btn" id="dno" type="button">${esc(T("p.d.no"))}</button></div></div>
      <div class="small errors" id="derr" role="alert"></div></div>`;
  };

  const brief = (t) => (t.length > 170 ? t.slice(0, 167).replace(/\s+\S*$/, "") + "…" : t);
  const card = (v) => `<div class="case" role="button" tabindex="0" data-id="${v.id}"${v.citation ? ` data-no="${esc(v.citation.number)}"` : ""}>
      <img src="${esc(v.crop || v.snapshot || "")}" alt="" loading="lazy" width="148" height="100">
      <div><h3>${esc(title(v))}</h3>
        <div class="meta">${esc(when(v))}${v.camera ? " · " + esc(v.camera) : ""}<br>
          ${esc(cls(v.cls))}${v.plate_text_en ? ` · <span translate="no">${esc(v.plate_text_en)}</span>` : ""}
          ${v.kph != null ? " · " + esc(kmh(v.kph)) : ""}${citedLine(v)}</div>
        ${v.citation && v.citation.explanation ? `<div class="why" lang="en">${esc(brief(v.citation.explanation))}</div>` : ""}
        <div class="open-hint" aria-hidden="true">${esc(T("p.see"))}</div></div></div>`;

  async function detail(id) {
    let v;
    view = { kind: "detail", id };
    banner = null;              // the payment message was for the list the gateway sent the driver back to
    window.scrollTo(0, 0);
    $("#body").innerHTML = `<div class="card empty" role="status">${esc(T("p.opening"))}</div>`;
    try { v = await api(`/api/portal/violation/${id}`); }
    catch (e) {
      $("#body").innerHTML = `<div class="card"><div class="errors">${esc(T("p.openfail"))} ${esc(e.message)}</div>
        <div class="row" style="margin-top:10px"><button class="btn" id="back" type="button">${esc(T("p.back"))}</button>
        <button class="btn" id="again" type="button">${esc(T("p.retry"))}</button></div></div>`;
      $("#back").onclick = () => load().catch(showLoadError); $("#again").onclick = () => detail(id);
      return;
    }
    if (view.kind !== "detail" || view.id !== id) return;      // another case (or the list) was opened meanwhile
    const items = [];
    if (v.snapshot) items.push([v.snapshot, T("p.ev.scene"), "img"]);
    if (v.crop) items.push([v.crop, T("p.ev.close"), "img"]);
    (v.evidence || []).forEach((e) => items.push([e.url, bn() && I18N.has("p.ev." + e.label) ? T("p.ev." + e.label) : e.label, "img"]));
    if (v.plate_img) items.push([v.plate_img, T("p.ev.plate"), "img"]);
    if (v.clip) items.push([v.clip, T("p.ev.clip"), "video"]);
    const x = v.vlm || {};
    const caseNo = `TV-${v.id}`;
    $("#body").innerHTML = `<div class="card">
      <div class="card-head"><button class="btn small" id="back" type="button">${esc(T("p.back"))}</button>
        <span class="spacer" style="flex:1"></span><span class="small muted">${esc(T("p.case", { id: caseNo }))}</span></div>
      <h2 id="case-h" tabindex="-1" style="margin:10px 0 2px">${esc(title(v))}</h2>
      <div class="meta small muted">${esc(when(v))}${v.camera ? " · " + esc(v.camera) : ""}
        ${v.plate_text_en ? ` · <span translate="no">${esc(v.plate_text_en)}</span>` : ""}</div>
      ${explainBox(v)}
      <div class="ev">${items.map(([src, cap, kind]) => `<figure style="margin:0">${
        kind === "video" ? `<video src="${esc(src)}" controls muted playsinline preload="metadata"></video>`
                         : `<img src="${esc(src)}" alt="${esc(cap)}" loading="lazy">`}
        <figcaption>${esc(cap)}</figcaption></figure>`).join("")}</div>
      <div class="small muted">${esc(T("p.ev.expire"))}</div>
      ${citationBox(v)}
      ${x.summary ? `<div class="card" style="background:var(--surface-2)">
        <div class="small"><b>${esc(T("p.rec"))}</b>${enNote()}</div>
        <div class="small secondary" style="margin-top:5px" lang="en">${esc(x.summary)}</div>
        <div class="small muted" style="margin-top:7px">${esc(T("p.recnote"))}</div></div>` : ""}
      <div class="small muted" style="margin-top:14px">${esc(T("p.foot", { id: caseNo }))}</div>
    </div>`;
    $("#back").onclick = () => { load().then(() => window.scrollTo(0, 0)).catch(showLoadError); };
    $("#case-h").focus({ preventScroll: true });
    if (v.citation) payBox(v.citation.number, () => detail(id)).catch((e) => {
      const box = $("#paybox");
      if (box) box.textContent = T("p.payfail") + " " + e.message;
    });
    const send = $("#send");
    if (send) {
      const box = $("#stmt");
      const count = () => {
        const n = box.value.trim().length;
        $("#cnt").textContent = T("p.d.count", { n: N(n) }) + (n < 20 ? T("p.d.min") : "");
      };
      count();
      box.oninput = () => { count(); $("#dconfirm").hidden = true; send.hidden = false; };
      // Ask once more before sending, in the page itself: a dispute cannot be taken back.
      send.onclick = () => {
        const statement = box.value.trim();
        $("#derr").textContent = "";
        if (statement.length < 20) { $("#derr").textContent = T("p.d.short", { n: N(statement.length) }); box.focus(); return; }
        send.hidden = true; $("#dconfirm").hidden = false; $("#dyes").focus();
      };
      $("#dno").onclick = () => { $("#dconfirm").hidden = true; send.hidden = false; box.focus(); };
      $("#dyes").onclick = async () => {
        const statement = box.value.trim(), yes = $("#dyes");
        yes.disabled = true; $("#dno").disabled = true; yes.textContent = T("p.d.sending");
        try { await api(`/api/portal/citations/${encodeURIComponent(v.citation.number)}/dispute`,
                        { method: "POST", body: JSON.stringify({ statement }) });
              detail(id); }
        catch (e) {
          $("#derr").textContent = e.message;
          yes.disabled = false; $("#dno").disabled = false; yes.textContent = T("p.d.yes");
        }
      };
    }
  }

  function showLoadError(e) {
    $("#body").innerHTML = `<div class="card"><div class="errors">${esc(T("p.loadfail"))} ${esc(e.message)}</div>
      <button class="btn" id="retry" type="button" style="margin-top:10px">${esc(T("p.retry"))}</button></div>`;
    $("#retry").onclick = () => { $("#body").innerHTML = `<div class="card empty">${esc(T("p.loading"))}</div>`; load().catch(showLoadError); };
  }

  // A new language: draw the same view again, keeping anything the driver had typed.
  I18N.onChange(async () => {
    const typed = { stmt: $("#stmt") && $("#stmt").value, plate: $("#plate") && $("#plate").value };
    const b = $("#out");
    if (b && !b.disabled) b.textContent = T("s.signout");
    try {
      if (view.kind === "detail") await detail(view.id); else await load();
    } catch (e) { showLoadError(e); return; }
    if (typed.stmt && $("#stmt")) { $("#stmt").value = typed.stmt; $("#stmt").dispatchEvent(new Event("input")); }
    if (typed.plate && $("#plate")) $("#plate").value = typed.plate;
  });
  load().catch(showLoadError);
})();
