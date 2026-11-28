"use strict";
{ const t = localStorage.getItem("theme"); if (t === "dark" || t === "light") document.documentElement.dataset.theme = t; }
document.getElementById("login").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = document.getElementById("msg");
  const btn = e.target.querySelector("button");
  msg.textContent = "";
  btn.disabled = true;
  try {
    const r = await fetch("/api/login", {
      method: "POST",
      credentials: "same-origin",
      headers: {"Content-Type": "application/json", "X-Label": "1"},
      body: JSON.stringify({password: document.getElementById("pw").value}),
    });
    if (r.ok) { location.replace("/"); return; }
    const j = await r.json().catch(() => ({}));
    msg.textContent = j.error || "Sign-in failed.";
  } catch (err) {
    msg.textContent = "Can't reach the laptop. Is the labelling server running?";
  }
  btn.disabled = false;
});
