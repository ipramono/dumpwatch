// Change history (for troubleshooting): who changed what, and when.
"use strict";

async function load() {
  let s;
  try { s = await getJSON("/api/status"); } catch (e) { toast(e.message, true); return; }
  const h = (await getJSON("/api/history?n=100").catch(() => ({ history: [] }))).history;
  document.getElementById("history").innerHTML = h.length
    ? h.map(x => `<li><b>${esc(x.what)}</b><br><span class="small muted">${esc(x.who)} · ${esc(niceTime(x.at))}</span></li>`).join("")
    : '<li class="muted">None yet.</li>';
  const p = document.getElementById("progress");
  p.hidden = !s.busy;
  p.innerHTML = (s.progress || []).map(l => `<p>${esc(l)}</p>`).join("") + (s.busy ? "<p class='muted'>Working…</p>" : "");
  if (s.busy) setTimeout(load, 2000);
}

load();
