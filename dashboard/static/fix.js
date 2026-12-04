// Fix the dumpster & zone, on one fresh photo.
// Dumpster: tap it once; the AI (SAM, on the PC) outlines it, and the zone around it is proposed.
// Extra taps add or remove parts; Smaller/Bigger resize the zone. Either can be drawn by hand
// instead, or kept as it is. One Save covers both.
// The AI needs ~15-20 s to study the photo first: that starts when the page opens, with a
// progress bar while it works; a tap during that time is remembered.
"use strict";

const $ = id => document.getElementById(id);
const canvas = $("pic"), msg = $("pic-msg"), img = new Image();
let photo = null, zoomed = true, view = { x: 0, y: 0, w: 1, h: 1 };
let target = "dumpster";                                   // what taps change
const D = { mode: "ai", outline: null, taps: [], add: true, hand: [] };      // mode: ai | hand | keep
const Z = { mode: "keep", poly: null, grow: 0.75, hand: [] };               // mode: ai | hand | keep
let busyNow = false;
const study = { state: "idle", seconds: 0, pending: null };

// ------------------------------------------------------------ drawing

function newDumpster() {
  return D.mode === "ai" ? D.outline : D.mode === "hand" && D.hand.length >= 3 ? D.hand : null;
}
function newZone() {
  return Z.mode === "ai" ? Z.poly : Z.mode === "hand" && Z.hand.length >= 3 ? Z.hand : null;
}

function redraw() {
  if (!img.naturalWidth) return;
  const shapes = [];
  if (!newZone() && !(Z.mode === "hand" && Z.hand.length)) shapes.push({ pts: photo.zone, color: "#d8c46a", dash: true });
  if (!newDumpster() && !(D.mode === "hand" && D.hand.length)) shapes.push({ pts: photo.dumpster, color: "#dddddd", dash: true });
  if (Z.mode === "ai" && Z.poly) shapes.push({ pts: Z.poly, color: "#f2c200", fill: "rgba(242,194,0,.15)" });
  if (Z.mode === "hand" && Z.hand.length) shapes.push({ pts: Z.hand, color: "#f2c200", dots: target === "zone", closed: Z.hand.length > 2, fill: Z.hand.length > 2 ? "rgba(242,194,0,.15)" : null });
  if (D.mode === "ai" && D.outline) shapes.push({ pts: D.outline, color: "#ff3fa4", fill: "rgba(255,63,164,.18)" });
  if (D.mode === "hand" && D.hand.length) shapes.push({ pts: D.hand, color: "#ff3fa4", dots: target === "dumpster", closed: D.hand.length > 2, fill: D.hand.length > 2 ? "rgba(255,63,164,.15)" : null });
  drawPhoto(canvas, img, view, shapes);
  if (D.mode === "ai") drawTaps();
  updateControls();
}

const toPx = p => [((p[0] - view.x) / view.w) * canvas.width, ((p[1] - view.y) / view.h) * canvas.height];

function drawTaps() {
  const ctx = canvas.getContext("2d"), dpr = window.devicePixelRatio || 1;
  const taps = D.taps.slice();
  if (study.pending) taps.push([study.pending[0], study.pending[1], 1]);
  for (const [x, y, lab] of taps) {
    const [cx, cy] = toPx([x, y]);
    ctx.beginPath(); ctx.arc(cx, cy, 8 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = lab ? "#2f7bff" : "#e5484d"; ctx.fill();
    ctx.lineWidth = 2 * dpr; ctx.strokeStyle = "#fff"; ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.font = `bold ${12 * dpr}px sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(lab ? "+" : "−", cx, cy + 0.5);
  }
}

// ------------------------------------------------------------ waiting for the AI

function studying() { return D.mode === "ai" && (study.state === "loading" || study.state === "reading"); }

function studyText() {
  $("study-bar").style.width = Math.min(96, (study.seconds / 20) * 100) + "%";
  $("study-text").textContent = study.pending
    ? "Got your tap. Outlining it as soon as the AI is ready."
    : "The AI is studying the photo (about 15 s). You can tap the dumpster now.";
}

async function pollStudy() {
  if (!photo || D.mode !== "ai") return;
  let s;
  try { s = await getJSON(`/api/fix/ai/status?id=${photo.id}`); } catch { s = { state: "error" }; }
  const was = study.state;
  study.state = s.state === "idle" && !D.outline ? "loading" : s.state;   // not started yet: about to
  study.seconds = s.seconds || 0;
  if (studying()) {
    $("study").hidden = false;
    studyText();
    redraw();
    setTimeout(pollStudy, 1000);
    return;
  }
  $("study").hidden = true;
  if (s.state === "error") {
    toast("The AI isn't available right now. Draw the dumpster by hand instead.", true);
    setDumpsterMode("hand");
  } else if (s.state === "ready" && was !== "ready" && !D.outline && !study.pending) {
    toast("Ready! Tap the dumpster.");
  }
  redraw();
}

// ------------------------------------------------------------ controls

function updateControls() {
  const editingHand = target === "dumpster" ? D.mode === "hand" : Z.mode === "hand";
  const handPts = target === "dumpster" ? D.hand : Z.hand;
  const n = target === "dumpster" ? (D.mode === "ai" ? D.taps.length : D.mode === "hand" ? D.hand.length : 0)
                                  : (Z.mode === "hand" ? Z.hand.length : 0);
  $("undo-pt").disabled = !n || busyNow;
  $("clear").disabled = !n || busyNow;
  $("undo-pt").textContent = editingHand ? "↶ Undo last corner" : "↶ Undo last tap";
  $("save").disabled = busyNow || (!newDumpster() && !newZone());
  $("count").textContent = busyNow ? "AI working…" : editingHand
    ? (handPts.length < 3 ? `${handPts.length} corner${handPts.length === 1 ? "" : "s"} · at least 3`
                          : `${handPts.length} corners · add more for a closer fit`) : "";

  const label = (m, ok) => m === "keep" ? "· keep" : ok ? "✓" : "";
  $("d-state").textContent = label(D.mode, newDumpster());
  $("z-state").textContent = label(Z.mode, newZone());
  $("tab-dumpster").classList.toggle("on", target === "dumpster");
  $("tab-zone").classList.toggle("on", target === "zone");
  $("panel-dumpster").hidden = target !== "dumpster";
  $("panel-zone").hidden = target !== "zone";

  $("d-ai").hidden = D.mode !== "ai" || !D.outline;
  $("d-add").classList.toggle("on", D.add);
  $("d-remove").classList.toggle("on", !D.add);
  $("d-hand").hidden = D.mode === "hand";
  $("d-ai-again").hidden = D.mode === "ai";
  $("d-keep").hidden = D.mode === "keep" || !photo || !photo.dumpster;

  $("z-ai").hidden = Z.mode !== "ai";
  $("z-hand").hidden = Z.mode === "hand";
  $("z-hand-help").hidden = Z.mode !== "hand";
  $("z-ai-again").hidden = Z.mode === "ai" || !(D.mode === "ai" && D.outline);
  $("z-keep").hidden = Z.mode === "keep" || !photo || !photo.zone;
  for (const id of ["d-add", "d-remove", "z-smaller", "z-bigger"]) $(id).disabled = busyNow;

  $("help").innerHTML =
    target === "zone" && Z.mode === "hand" ? "<b>Tap the corners of the zone</b>, one after another." :
    D.mode === "ai" && !D.outline ? "<b>Tap once on the dumpster.</b> The AI outlines it and marks the zone around it." :
    D.mode === "hand" && target === "dumpster" ? "<b>Tap the corners of the dumpster</b>, one after another, following its outline." :
    "<b>Check the pink dumpster and the yellow zone.</b> If both look right, tap <b>Save</b>. To fix one, pick its tab below.";
}

function setView() {
  const around = viewAround([photo.zone, photo.dumpster], 1.8);
  zoomed = zoomed && around.w < 1;
  view = zoomed ? around : { x: 0, y: 0, w: 1, h: 1 };
  $("zoom").hidden = around.w >= 1;
  $("zoom").textContent = zoomed ? "Show whole picture" : "Zoom in";
  redraw();
}

function busy(on, text) {
  busyNow = on;
  msg.hidden = !on;
  if (on) msg.textContent = text;
  canvas.classList.toggle("waiting", on);
  updateControls();
}

async function aiCall(url, body, text) {
  if (text) busy(true, text);
  try { return await postJSON(url, Object.assign({ id: photo.id }, body)); }
  finally { if (text) busy(false); }
}

async function setOutline(r) {
  D.outline = r.outline;
  D.taps = r.taps;
  if (!r.outline && r.taps.length) toast("The AI found nothing there. Tap right on the dumpster.", true);
  if (D.outline && (Z.mode === "ai" || (Z.mode === "keep" && !Z.touched))) await proposeZone(true);
  redraw();
}

async function proposeZone(quiet) {
  if (!(D.mode === "ai" && D.outline)) return;
  try {
    Z.poly = (await aiCall("/api/fix/ai/zone", { grow: Z.grow }, quiet ? null : "Marking the ground around the dumpster…")).zone;
    Z.mode = "ai";
    if (view.w < 1) {
      const v = viewAround([Z.poly, D.outline], 1.5);
      if (v.w > view.w + 0.01 || v.h > view.h + 0.01) view = v;
    }
  } catch (e) { toast(e.message, true); }
  redraw();
}

function setDumpsterMode(m) {
  D.mode = m;
  if (m !== "ai" && Z.mode === "ai") { Z.mode = "keep"; Z.poly = null; }
  if (m === "ai" && study.state !== "ready") pollStudy();
  redraw();
}

// ------------------------------------------------------------ taps

canvas.addEventListener("click", async ev => {
  if (!photo || busyNow) return;
  const r = canvas.getBoundingClientRect();
  const fx = Math.min(1, Math.max(0, view.x + ((ev.clientX - r.left) / r.width) * view.w));
  const fy = Math.min(1, Math.max(0, view.y + ((ev.clientY - r.top) / r.height) * view.h));

  if (target === "zone") {
    if (Z.mode !== "hand") {
      toast("To change the zone, use Smaller/Bigger, or “Draw the zone by hand”.");
      return;
    }
    Z.hand.push([fx, fy]); Z.touched = true; redraw(); return;
  }
  if (D.mode === "keep") { toast("You chose to keep the current dumpster. Pick “Let the AI outline it” to change it."); return; }
  if (D.mode === "hand") { D.hand.push([fx, fy]); redraw(); return; }

  const first = !D.taps.length;
  if (first && study.state !== "ready") {                    // remember the tap; it runs as soon as the AI is ready
    if (study.pending) { study.pending = [fx, fy]; return; }
    study.pending = [fx, fy];
    studyText();
    try {
      const p = study.pending;
      const res = await aiCall("/api/fix/ai/tap", { x: p[0], y: p[1], add: true }, null);
      study.pending = null;
      study.state = "ready";
      $("study").hidden = true;
      await setOutline(res);
    } catch (e) { study.pending = null; toast(e.message, true); redraw(); }
    return;
  }
  const text = first ? "Finding the dumpster…" : D.add ? "Adding that part…" : "Removing that part…";
  try { await setOutline(await aiCall("/api/fix/ai/tap", { x: fx, y: fy, add: first || D.add }, text)); }
  catch (e) { toast(e.message, true); }
});

$("undo-pt").addEventListener("click", async () => {
  if (target === "zone") { Z.hand.pop(); redraw(); return; }
  if (D.mode === "hand") { D.hand.pop(); redraw(); return; }
  try { await setOutline(await aiCall("/api/fix/ai/undo", {}, "Undoing…")); } catch (e) { toast(e.message, true); }
});
$("clear").addEventListener("click", async () => {
  if (target === "zone") { Z.hand = []; redraw(); return; }
  if (D.mode === "hand") { D.hand = []; redraw(); return; }
  try {
    await setOutline(await aiCall("/api/fix/ai/reset", {}, "Starting over…"));
    D.add = true;
    if (Z.mode === "ai") { Z.mode = "keep"; Z.poly = null; Z.touched = false; }
    redraw();
  } catch (e) { toast(e.message, true); }
});

$("tab-dumpster").addEventListener("click", () => { target = "dumpster"; redraw(); });
$("tab-zone").addEventListener("click", () => { target = "zone"; redraw(); });
$("d-add").addEventListener("click", () => { D.add = true; updateControls(); });
$("d-remove").addEventListener("click", () => { D.add = false; updateControls(); });
$("d-hand").addEventListener("click", () => setDumpsterMode("hand"));
$("d-ai-again").addEventListener("click", () => setDumpsterMode("ai"));
$("d-keep").addEventListener("click", () => setDumpsterMode("keep"));
$("z-smaller").addEventListener("click", () => { Z.grow = Math.max(0.25, Z.grow - 0.25); proposeZone(); });
$("z-bigger").addEventListener("click", () => { Z.grow = Math.min(3, Z.grow + 0.25); proposeZone(); });
$("z-hand").addEventListener("click", () => { Z.mode = "hand"; Z.touched = true; redraw(); });
$("z-ai-again").addEventListener("click", () => { Z.touched = true; proposeZone(); });
$("z-keep").addEventListener("click", () => { Z.mode = "keep"; Z.poly = null; Z.touched = true; redraw(); });
$("zoom").addEventListener("click", () => { zoomed = !zoomed; setView(); });
window.addEventListener("resize", redraw);

$("save").addEventListener("click", async () => {
  const btn = $("save");
  btn.disabled = true;
  try {
    await postJSON("/api/fix/save", { id: photo.id, dumpster: newDumpster(), zone: newZone(),
                                      ai: D.mode === "ai" || Z.mode === "ai" });
    toast("Saved.");
    follow();
  } catch (e) {
    toast(e.message, true);
    btn.disabled = false;
  }
});

async function follow() {
  const p = $("progress");
  p.hidden = false;
  const s = await getJSON("/api/status").catch(() => null);
  if (!s) return setTimeout(follow, 2000);
  p.innerHTML = s.progress.map(l => `<p>${esc(l)}</p>`).join("") +
    (s.busy ? "<p class='muted'>Working…</p>" : '<p><a href="/">Back to the dashboard</a></p>');
  if (s.busy) setTimeout(follow, 2000);
}

(async () => {
  try {
    photo = await postJSON("/api/fix/photo");
  } catch (e) {
    msg.textContent = e.message;
    return;
  }
  img.onload = () => { msg.hidden = true; setView(); pollStudy(); };
  img.onerror = () => { msg.textContent = "Could not load the photo. Go back and try again."; };
  img.src = `/fix/photo/${photo.id}.jpg`;
  // Start the AI's slow part now, around where the dumpster was, while the person looks.
  const d = photo.dumpster || photo.zone;
  const c = d ? [d.reduce((a, p) => a + p[0], 0) / d.length, d.reduce((a, p) => a + p[1], 0) / d.length] : [0.5, 0.5];
  postJSON("/api/fix/ai/prepare", { id: photo.id, x: c[0], y: c[1] }).catch(() => {});
})();
