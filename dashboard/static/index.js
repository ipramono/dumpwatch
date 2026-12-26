// Main page: status banner, live photo with the zone, siren/pause, events, phone alerts sign-up.
"use strict";

let liveImg = new Image();
let status = null, offset = 0;


async function loadStatus() {
  try {
    status = await getJSON("/api/status");
  } catch (e) {
    setBanner("bad", "Can't reach DumpWatch", e.message);
    return;
  }
  const s = status;
  if (s.service === "active" && s.camera) setBanner("ok", "Watching ✓", `${s.dumping_today} to check today`);
  else if (s.service === "active") setBanner("bad", "Camera offline ✗", "DumpWatch is running but can't reach the camera.");
  else if (s.service === "inactive" || s.service === "failed") {
    const who = s.paused_by ? ` by ${s.paused_by.who} at ${niceTime(s.paused_by.at)}` : "";
    setBanner("warn", "PAUSED: not watching", `Paused${who}. No alerts until someone taps Resume.`);
  } else if (s.service === "activating") setBanner("checking", "Starting…", "DumpWatch is starting up.");
  else setBanner("bad", "DumpWatch status unknown", s.service);
  const paused = s.service !== "active" && s.service !== "activating";
  document.getElementById("pause").hidden = paused;
  document.getElementById("resume").hidden = !paused;
  document.getElementById("dumpster-key").hidden = !s.dumpster;

  showProgress(s.busy, s.progress);
  drawLive();
}

function setBanner(kind, title, sub) {
  const b = document.getElementById("banner");
  b.className = "banner " + kind;
  b.innerHTML = `${esc(title)}<span class="sub">${esc(sub || "")}</span>`;
}

function showProgress(busy, lines) {
  const p = document.getElementById("progress");
  p.hidden = !busy && !(lines && lines.length && lines[lines.length - 1] !== "Done.");
  p.innerHTML = (lines || []).map(l => `<p>${esc(l)}</p>`).join("") + (busy ? "<p class='muted'>Working…</p>" : "");
  if (busy) setTimeout(loadStatus, 2000);
}

// Live photo: a fresh camera photo every few seconds while the page is open and visible.
// Stops after LIVE_MAX_MS (saves the building's upload and the PC's time); a tap restarts it.
const LIVE_EVERY_MS = 3000, LIVE_MAX_MS = 5 * 60 * 1000;
let liveOn = false, liveSince = 0, liveTimer = null, liveLoading = false, liveAt = 0, liveFails = 0, liveAsked = 0;

function startLive() {
  liveOn = true;
  liveSince = Date.now();
  liveFails = 0;
  nextLive(0);
}

function nextLive(delay) {
  clearTimeout(liveTimer);
  liveTimer = setTimeout(loadLive, delay);
}

function loadLive() {
  if (!liveOn || liveLoading) return;
  if (document.hidden) return;                                   // resumes on visibilitychange
  if (Date.now() - liveSince > LIVE_MAX_MS) { liveOn = false; showLiveState(); return; }
  liveLoading = true;
  liveAsked = Date.now();
  const next = new Image();
  next.onload = () => {
    liveLoading = false; liveFails = 0;
    liveImg = next;                                              // already loaded: no flicker, no second download
    liveAt = Date.now();
    drawLive();
    document.getElementById("live-msg").hidden = true;
    nextLive(Math.max(0, LIVE_EVERY_MS - (Date.now() - liveAsked)));   // every 3 s from asking, if the camera keeps up
  };
  next.onerror = () => {
    liveLoading = false; liveFails++;
    if (!liveImg.naturalWidth) {
      const msg = document.getElementById("live-msg");
      msg.hidden = false; msg.textContent = "No photo from the camera right now.";
    }
    nextLive(Math.min(30000, LIVE_EVERY_MS * 2 ** liveFails));   // camera away: try less often
  };
  next.src = "/live.jpg?w=1600&t=" + Date.now();
}

function showLiveState() {
  const el = document.getElementById("live-state");
  if (!liveOn) { el.innerHTML = 'Auto-refresh paused · <button id="live-again" class="link">Resume</button>'; return; }
  const age = liveAt ? Math.round((Date.now() - liveAt) / 1000) : null;
  el.textContent = age === null ? "" : age > 15 ? `Last photo ${age} s ago (camera not answering)`
                                                 : "Auto-refresh every few seconds";
}

function drawLive() {
  if (!liveImg.naturalWidth) return;
  const shapes = [];
  if (status && status.zone) shapes.push({ pts: status.zone, color: "#f2c200", fill: "rgba(242,194,0,.12)" });
  if (status && status.dumpster) shapes.push({ pts: status.dumpster, color: "#2fb36b" });
  drawPhoto(document.getElementById("live"), liveImg, { x: 0, y: 0, w: 1, h: 1 }, shapes);
}

async function loadEvents(more) {
  if (!more) offset = 0;
  const d = await getJSON(`/api/events?offset=${offset}`);
  const box = document.getElementById("events");
  if (!more) box.innerHTML = "";
  if (d.ai_score) {                     // how often the AI check matched what people marked
    const s = d.ai_score, el = document.getElementById("ai-score");
    el.hidden = !s.marked;
    el.textContent = `The AI commentary matched what you found on ${s.agree} of ${s.marked} alerts.`;
  }
  if (!d.events.length && !more) box.innerHTML = '<p class="muted">No events yet.</p>';
  for (const e of d.events) box.appendChild(eventCard(e));
  offset += d.events.length;
  document.getElementById("more").hidden = !d.more;
}

// AI commentary (ai_check.py, watch-only): one text, what the person did first, then the outcome.
// Built here from the AI's fields so every card reads the same way. Returns [what they did, outcome,
// highlight]: "bad" (bold red) when it needs a look, "warn" (bold amber) for softer ones, "" otherwise.
function aiCommentary(ai) {
  const cap = t => t ? t.charAt(0).toUpperCase() + t.slice(1).replace(/\.$/, "") + ". " : "";
  const item = ai.item ? ` (${ai.item})` : "";
  const someone = ai.person && ai.person !== "none";
  let note = (ai.person_note || "").trim();
  if (note && !/^(a|an|the|one|two|three|some|someone|people|person|they|he|she|[0-9])\b/i.test(note))
    note = "Someone " + note.charAt(0).toLowerCase() + note.slice(1);   // older notes start with the verb
  const did = someone ? cap(note) || "Someone was there. " : ai.verdict === "dumping" ? "" : "Nobody there. ";
  let outcome, level = "";
  if (ai.verdict === "dumping" && ai.dumpster_full)
    [outcome, level] = [`Dumpster full, bags left beside it${item}: an extra pickup may be needed.`, "warn"];
  else if (ai.verdict === "dumping") [outcome, level] = [`Looks like illegal dumping: something was left behind${item}.`, "bad"];
  else if (ai.person === "service") outcome = "Garbage pickup or building staff.";
  else if (ai.person === "going_through_trash")
    [outcome, level] = ["Suspicious: looks like someone going through the trash.", "bad"];
  else if (ai.person === "vandalism") [outcome, level] = ["Vandalism: looks like someone damaging property.", "bad"];
  else if (ai.person === "dumping") [outcome, level] = ["May be illegal dumping: please check the photo.", "bad"];
  else if (ai.verdict === "unsure" || ai.person === "unsure")
    [outcome, level] = ["Not sure what happened: please check the photo.", "warn"];
  else if (someone) outcome = /nothing left/i.test(note) ? "Normal use." : "Normal use, nothing left behind.";
  else outcome = "Likely a false alarm" + ({broken_video: ": broken video from weak Wi-Fi.",
    lighting_or_shadow: ": a change of light or shadow.", person_animal_or_vehicle: ": something passing by.",
    dumpster_or_bins_moved: ": the dumpster or bins moved."}[ai.cause] || `. ${cap(ai.reason).trim()}`);
  return [did, outcome, level];
}

function aiCommentaryHtml(ai) {
  const [did, outcome, level] = aiCommentary(ai);
  return esc(did) + (level ? `<strong class="flag ${level}">${esc(outcome)}</strong>` : esc(outcome));
}

function eventCard(e) {
  const el = document.createElement("article");
  el.className = "event";
  // The still that caused the alert (normal look | at the alert, zoomed, red box = what changed);
  // the video only when asked for (2026-12-09: the owner found the clip hard to check).
  const still = e.why || e.name;
  const media = `<div class="media"><a href="/media/${esc(still)}" target="_blank"><img loading="lazy" src="/thumb/${esc(still)}"
      alt="${e.why ? "Normal look and the moment of the alert" : "Snapshot"}"></a></div>
    ${e.why ? `<div class="caption">Left: normal look. Right: at the alert. Red box: what changed.</div>` : ""}`;
  const dumping = e.kind === "dumping";
  el.innerHTML = `${media}
    <div class="body">
      <div class="title">${esc(e.title)}${e.items ? ": " + esc(e.items) : ""}</div>
      <div class="when">${esc(e.when)}</div>
      ${e.ai ? `<div class="ai">AI commentary: ${aiCommentaryHtml(e.ai)}</div>` : ""}
      <div class="links">${e.clip ? `<a href="#" class="play">▶ Play video</a>` : ""}
        <a href="/media/${esc(e.name)}" target="_blank">Full photo</a></div>
      ${dumping ? `<div class="verdict">
        <button class="btn real" data-l="real">Problem</button>
        <button class="btn false" data-l="false">No problem</button></div>
        <div class="labelled"></div>` : ""}
    </div>`;
  const play = el.querySelector(".play");
  if (play) play.addEventListener("click", async ev => {
    ev.preventDefault();
    // The page may have been opened (e.g. from the phone alert) before the full clip was finished,
    // ~45 s after the alert: look for it now, else play the quick clip of the seconds before.
    let clip = e.clip;
    if (clip.endsWith("_phone.mp4")) {
      const full = clip.replace("_phone.mp4", ".mp4");
      try { if ((await fetch(`/media/${full}`, { method: "HEAD" })).ok) clip = full; } catch (_) {}
    }
    el.querySelector(".media").innerHTML =
      `<video controls playsinline autoplay src="/media/${esc(clip)}"></video>`;
    const cap = el.querySelector(".caption");
    if (cap) cap.remove();
    play.remove();
  });
  if (dumping) {
    const show = lab => {
      el.querySelectorAll(".verdict .btn").forEach(b => b.classList.toggle("on", !!lab && b.dataset.l === lab.label));
      el.querySelector(".labelled").textContent = lab ? `Marked by ${lab.by}` : "";
    };
    show(e.label);
    el.querySelectorAll(".verdict .btn").forEach(b => b.addEventListener("click", async () => {
      const cur = el.querySelector(".verdict .btn.on");
      const label = cur && cur.dataset.l === b.dataset.l ? null : b.dataset.l;   // tap again = clear
      try { show((await postJSON("/api/label", { name: e.name, label })).label); }
      catch (err) { toast(err.message, true); }
    }));
  }
  return el;
}

twoTap(document.getElementById("siren"), async () => {
  await postJSON("/api/siren");
  toast("Siren sounding at the dumpster.");
  loadStatus();
});
twoTap(document.getElementById("pause"), async () => {
  await postJSON("/api/pause");
  toast("Paused. Everyone's phone was told.");
  loadStatus();
});
document.getElementById("resume").addEventListener("click", async () => {
  try { await postJSON("/api/resume"); toast("Watching again."); }
  catch (e) { toast(e.message, true); }
  setTimeout(loadStatus, 1500);
});
document.getElementById("live-state").addEventListener("click", e => { if (e.target.id === "live-again") startLive(); });
document.getElementById("live").addEventListener("click", () => { if (!liveOn) startLive(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden && liveOn) nextLive(0); });
setInterval(showLiveState, 1000);
document.getElementById("more").addEventListener("click", () => loadEvents(true).catch(e => toast(e.message, true)));
window.addEventListener("resize", drawLive);

loadStatus();
startLive();
setupAlerts();
loadEvents(false).catch(e => toast(e.message, true));
setInterval(() => { if (!document.hidden) loadStatus(); }, 30000);

// ---- phone alerts sign-up (ntfy app)
async function setupAlerts() {
  const box = document.getElementById("alerts");
  if (location.hash === "#alerts") { box.open = true; setTimeout(() => box.scrollIntoView(), 300); }
  const body = document.getElementById("alerts-body");
  let a;
  try { a = await getJSON("/api/alerts"); } catch (e) { body.innerHTML = `<p class="small">${esc(e.message)}</p>`; return; }
  if (!a.enabled) { body.innerHTML = '<p class="small muted">Phone alerts are turned off in DumpWatch\'s settings.</p>'; return; }
  const ua = navigator.userAgent;
  const android = /Android/i.test(ua), iphone = /iPhone|iPad|iPod/i.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
  const store = iphone ? '<a class="btn" href="https://apps.apple.com/app/ntfy/id1625396347" target="_blank" rel="noopener">App Store</a>'
              : android ? '<a class="btn" href="https://play.google.com/store/apps/details?id=io.heckel.ntfy" target="_blank" rel="noopener">Google Play</a>'
              : "";
  const copyRow = `<div class="copy-row"><code id="topic">${esc(a.topic)}</code><button id="copy-topic" class="btn">Copy</button></div>`;
  body.innerHTML = android ? `<ol>
      <li>Install the free <b>ntfy</b> app.<div class="buttons one">${store}</div></li>
      <li>Subscribe:<div class="buttons one"><a class="btn good" href="${esc(a.app_link)}">🔔 Subscribe</a></div></li>
    </ol>`
    : iphone ? `<ol>
      <li>Install the free <b>ntfy</b> app.<div class="buttons one">${store}</div></li>
      <li>Copy this name, then in ntfy tap <b>＋</b> and paste it.${copyRow}</li>
    </ol>`
    : `<p class="small">Scan with your phone's camera:</p>
      <img class="qr" src="/alerts-qr.svg" alt="QR code to open this page on your phone" width="180" height="180">`;
  const copy = document.getElementById("copy-topic");
  if (copy) copy.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(a.topic); toast("Copied."); }
    catch { const r = document.createRange(); r.selectNodeContents(document.getElementById("topic"));
            getSelection().removeAllRanges(); getSelection().addRange(r); toast("Selected: copy it now."); }
  });
}
