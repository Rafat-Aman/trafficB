/* GPU analysis: send one video (a file, or a Google Drive link) to the GPU service and follow its jobs.
   Used on the control-room page when the server runs with ANALYSIS_BACKEND=runpod (see /api/meta). Everything from the
   server goes through esc() or textContent. Hiding the form from the police is a courtesy: the server refuses anyway. */
(function () {
  "use strict";

  const ACTIVE = ["uploaded", "queued", "running", "importing", "reviewing"];
  const CANCELLABLE = ["uploaded", "queued", "running"];
  // status -> [label, chip class]. The chip classes are the ones the camera status chips already use.
  const STATUS = {
    uploaded: ["Waiting its turn", ""], queued: ["Waiting for the GPU", "starting"], running: ["Being analysed on the GPU", "running"],
    importing: ["Bringing in the results", "learning"], reviewing: ["AI check running on the cases", "learning"],
    done: ["Done", "ok"], failed: ["Failed", "error"], cancelled: ["Cancelled", ""],
  };
  const REFRESH_MS = 10000;
  const counts = new Map();          // job id -> { key, text }: the auto / police split of its cases, fetched once per state

  const bytes = (n) => (!n ? "" : n >= 1 << 30 ? (n / (1 << 30)).toFixed(1) + " GB" : n >= 1 << 20 ? Math.round(n / (1 << 20)) + " MB" : Math.round(n / 1024) + " KB");
  const stamp = (t) => String(t || "").replace("T", " ").slice(0, 16);

  function render(root, App) {
    const { api, esc, toast, fail, confirmBox, state } = App;
    // Asked each time: a visitor who signs in through the popup becomes an administrator without a redraw.
    const isAdmin = () => !!(state.me && state.me.role === "admin");
    const admin = isAdmin();
    // A visitor (signed out) sees the form an administrator sees; sending it opens the sign-in popup first
    // (App.postForm goes through authgate.js), and the list of jobs stays a sign-in prompt until then.
    const visitor = !App.signedIn();
    let configured = state.meta ? state.meta.gpu_configured !== false : true;
    let ttl = 3, jobs = [], timer = null, alive = true, busy = false;

    root.innerHTML = `<div class="stack">
      <div id="gpu-note"></div>
      ${admin || visitor ? `<div class="card" id="gpu-form-card">
        <div class="card-head"><h2>Analyse a video (GPU)</h2></div>
        <form class="stack" id="gpu-form" autocomplete="off" novalidate>
          <label class="field">Video file<input type="file" id="g-file" accept="video/*,.mp4,.mov,.mkv,.avi,.ts,.webm,.ogv,.mpg,.wmv,.3gp"></label>
          <div class="muted small" style="text-align:center">or</div>
          <label class="field">Google Drive link<input id="g-drive" type="url" placeholder="https://drive.google.com/file/d/…/view" inputmode="url" autocomplete="off" spellcheck="false">
            <span class="hint">In Drive choose Share, then General access: <b>Anyone with the link</b>. The GPU downloads it straight from Drive, so nothing is uploaded from here.</span></label>
          <div class="grid2">
            <label class="field">Name<input id="g-name" maxlength="80" placeholder="e.g. Banani Kakoli footbridge, north view"></label>
            <label class="field">Location<input id="g-loc" maxlength="120" placeholder="e.g. Kakoli, Banani, Dhaka"></label>
          </div>
          <div class="grid2">
            <label class="field">Start at (seconds into the video), optional<input id="g-start" inputmode="decimal" placeholder="0" autocomplete="off"></label>
            <label class="field">Length (seconds), optional<input id="g-len" inputmode="decimal" placeholder="whole video" autocomplete="off">
              <span class="hint">5 to 3600. Both empty = the whole video.</span></label>
          </div>
          <label class="field"><span><input type="checkbox" id="g-helmet"> Also check helmets (test)</span>
            <span class="hint">The helmet check is not retrained yet. Its cases always go to police review, never straight to a citation.</span></label>
          <label class="field">Recording start time, optional<input type="datetime-local" step="1" id="g-when">
            <span class="hint">Leave empty to read it from the name or file. Needed for real times on notices.</span></label>
          <div id="g-prog" class="progress hidden"><div style="width:0"></div></div>
          <div class="row"><button class="btn primary" type="submit" id="g-go">Analyse on GPU</button>
            <span class="small muted" id="g-status"></span><span class="errors" id="g-err"></span></div>
        </form></div>` : ""}
      <div class="card flush" id="gpu-jobs-card">
        <div class="card-head" style="padding:14px 16px 0"><h2>Videos sent for analysis</h2><span class="spacer"></span><span class="small muted" id="gpu-meta"></span></div>
        <div id="gpu-jobs"><div class="empty">Loading…</div></div>
      </div></div>`;
    const $ = (s) => root.querySelector(s);

    const note = () => {
      $("#gpu-note").innerHTML = configured ? "" : `<div class="card"><b>The GPU service is not set up on this server.</b>
        <div class="small secondary" style="margin-top:4px">Videos cannot be analysed until an administrator adds its settings
        (the Runpod key and endpoint, the link secret and the public address) to the server's private settings file.${admin ? "" : " Ask an administrator."}</div></div>`;
      const go = $("#g-go");
      if (go) go.disabled = busy || !configured;
    };

    // ---- the jobs table
    const trimText = (j) => (j.trim ? `from ${esc(j.trim.start_s)} s, ${esc(j.trim.duration_s)} s long` : "whole video")
      + ((j.extra_rules || []).includes("V6") ? ' <span class="chip">+ helmet test</span>' : "");
    const countsCell = (j) => {
      if (j.cases === undefined || j.cases === null) return '<span class="muted">–</span>';
      const c = counts.get(j.id);
      const link = j.camera_id ? `<a href="#/review?camera=${j.camera_id}">${j.cases} case${j.cases === 1 ? "" : "s"}</a>` : `${j.cases} case${j.cases === 1 ? "" : "s"}`;
      return `${link}<div class="small muted" data-gpu-counts="${esc(j.id)}">${c ? esc(c.text) : ""}</div>`;
    };
    function row(j) {
      const [label, cls] = STATUS[j.status] || [j.status, ""];
      const src = j.video_source === "drive" ? "Google Drive" : "Upload";
      const reportUrl = j.report_url ? j.report_url.replace(/\/?$/, "/") + "index.html" : "";
      const buttons = [];
      if (reportUrl) buttons.push(`<a class="btn small" href="${esc(reportUrl)}" target="_blank" rel="noopener" title="The detailed report of this analysis (opens in a new tab)">Report</a>`);
      if (isAdmin() && CANCELLABLE.includes(j.status)) buttons.push(`<button class="btn small danger" type="button" data-gpu="cancel" data-id="${esc(j.id)}">Cancel</button>`);
      if (isAdmin() && !ACTIVE.includes(j.status)) {
        const gone = j.deleted_at && j.video_source !== "drive";
        buttons.push(`<button class="btn small" type="button" data-gpu="rerun" data-id="${esc(j.id)}"${gone ? ' disabled title="The video was removed from the site: upload it again"' : ""}>Analyse again</button>`);
      }
      const files = j.deleted_at ? "files removed" : j.expires_at ? `files kept until ${esc(stamp(j.expires_at))}` : "";
      return `<tr data-job="${esc(j.id)}">
        <td><b>${esc(j.video_name)}</b><div class="small muted"><span class="chip">${src}</span> ${esc(bytes(j.video_bytes))}</div></td>
        <td class="small">${trimText(j)}</td>
        <td><span class="chip ${cls}"><span class="dot"></span>${esc(label)}</span>
          ${j.progress ? `<div class="small muted">${esc(j.progress)}</div>` : ""}
          ${j.error ? `<div class="small errors">${esc(j.error)}</div>` : ""}</td>
        <td class="small">${esc(stamp(j.created_at))}<div class="muted">${files}</div></td>
        <td class="small">${countsCell(j)}</td>
        <td><div class="row" style="justify-content:flex-end;gap:6px">${buttons.join("")}</div></td></tr>`;
    }
    function draw() {
      $("#gpu-meta").textContent = `Videos and working files are removed ${ttl} days after last use; the evidence of every case is kept.`;
      $("#gpu-jobs").innerHTML = jobs.length
        ? `<table class="list"><tr><th>Video</th><th>Part analysed</th><th>Status</th><th>Sent</th><th>Cases found</th><th><span class="sr-only">Actions</span></th></tr>${jobs.map(row).join("")}</table>
           <div class="small muted" style="padding:8px 14px">Under each count: cases the AI check issued by itself · cases waiting for the police · cases the AI check thinks are not violations. Open a case to read the AI check's note.</div>`
        : `<div class="empty">No videos have been sent for analysis yet.${isAdmin() ? " Choose a video file or paste a Google Drive link above, then press <b>Analyse on GPU</b>." : " An administrator sends them; the cases found appear under Review."}</div>`;
    }

    // The auto / police split comes from the cases themselves (their Qwen review), asked once for each state of a job.
    async function loadCounts() {
      for (const j of jobs) {
        if (!alive) return;
        if (!j.camera_id || !j.cases || ["uploaded", "queued", "running"].includes(j.status)) continue;
        const key = `${j.status}|${j.updated_at}`;
        const have = counts.get(j.id);
        if (have && have.key === key) continue;
        try {
          const r = await api(`/api/violations?camera_id=${j.camera_id}&limit=500`);
          let auto = 0, police = 0, notv = 0;
          r.items.forEach((v) => {
            const x = v.vlm && v.vlm.source === "qwen_review" ? v.vlm : null;
            if (!x) return;
            if (x.route === "auto_issued") auto += 1;
            else if (x.route === "police_not_violation") notv += 1;
            else police += 1;
          });
          const text = `${auto} issued by the AI check · ${police} for the police · ${notv} not a violation`;
          counts.set(j.id, { key, text });
          const el = root.querySelector(`[data-gpu-counts="${j.id}"]`);
          if (el) el.textContent = text;
        } catch (e) { /* the table still shows the total */ }
      }
    }

    async function load() {
      clearTimeout(timer);
      try {
        const r = await api("/api/gpu/jobs?limit=50");
        if (!alive) return;
        jobs = r.items || [];
        configured = r.configured !== false;
        ttl = r.ttl_days || ttl;
        note();
        draw();
        loadCounts();
      } catch (e) {
        if (alive) $("#gpu-jobs").innerHTML = `<div class="empty errors">Could not load the list of videos: ${esc(e.message)}. It tries again when you reload the page.</div>`;
      }
      // Quiet while nothing is running; busy jobs are checked every 10 s.
      if (alive && jobs.some((j) => ACTIVE.includes(j.status))) timer = setTimeout(load, REFRESH_MS);
    }

    root.addEventListener("click", async (e) => {
      const b = e.target.closest("[data-gpu]");
      if (!b || !isAdmin()) return;
      const id = b.dataset.id, job = jobs.find((j) => j.id === id);
      try {
        if (b.dataset.gpu === "cancel") {
          if (!(await confirmBox(`Cancel the analysis of <b>${esc(job ? job.video_name : "this video")}</b>? The GPU stops and no cases are made.`, "Yes, cancel it"))) return;
          await api(`/api/gpu/jobs/${id}/cancel`, { method: "POST" });
          toast("Analysis cancelled", "ok", null, 2500);
        } else {
          b.disabled = true;
          await api(`/api/gpu/jobs/${id}/rerun`, { method: "POST" });
          toast("Sent for analysis again", "ok", null, 3000);
        }
      } catch (err) { fail(err); }
      load();
    });

    // ---- the form: one XHR, so the file's upload has a progress bar
    const form = $("#gpu-form");
    if (form) {
      const err = $("#g-err"), status = $("#g-status"), prog = $("#g-prog");
      form.onsubmit = (e) => {
        e.preventDefault();
        err.textContent = "";
        const file = $("#g-file").files[0], link = $("#g-drive").value.trim();
        if (!file && !link) { err.textContent = "Choose a video file or paste a Google Drive link first."; return; }
        if (file && link) { err.textContent = "Use either the file or the link, not both: clear one of them."; return; }
        const fd = new FormData();
        fd.append("name", $("#g-name").value.trim());
        fd.append("location", $("#g-loc").value.trim());
        fd.append("start_time", $("#g-when").value || "");
        fd.append("start_s", $("#g-start").value.trim());
        fd.append("duration_s", $("#g-len").value.trim());
        if ($("#g-helmet").checked) fd.append("helmet", "1");
        if (file) fd.append("file", file); else fd.append("drive_url", link);
        busy = true;
        note();
        prog.classList.toggle("hidden", !file);
        prog.firstElementChild.style.width = "0";
        status.textContent = file ? "Uploading…" : "Sending the link…";
        App.postForm("/api/gpu/jobs", fd, (pct) => {
          prog.firstElementChild.style.width = pct + "%";
          status.textContent = pct >= 100 ? "Upload sent, saving it on the server…" : `Uploading ${pct}%`;
        }).then((job) => {
          toast(`Sent <b>${esc(job.video_name || "video")}</b> to the GPU service. It starts when the one before it is finished.`, "ok", null, 5000);
          form.reset();
          status.textContent = "";
          if (visitor) App.route();             // signed in on the way: draw the control room with its data now
        }).catch((x) => { err.textContent = x.message; status.textContent = ""; }).finally(() => {
          busy = false;
          prog.classList.add("hidden");
          note();
          if (App.signedIn()) load();
        });
      };
    }

    note();
    App.onLeave(() => { alive = false; clearTimeout(timer); });
    if (visitor) {
      window.AuthGate.prompt($("#gpu-jobs"), "Sign in to see the videos sent for analysis and what was found in them.");
      return;
    }
    return load();
  }

  window.Gpu = { render };
})();
