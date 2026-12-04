// Shared helpers: talking to the server, messages, two-tap buttons, drawing shapes on a photo.
"use strict";

async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  const d = await r.json().catch(() => ({ error: `Server error ${r.status}` }));
  if (!r.ok) throw new Error(d.error || `Server error ${r.status}`);
  return d;
}

async function postJSON(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-DumpWatch": "1" },
    body: JSON.stringify(body || {}),
  });
  const d = await r.json().catch(() => ({ error: `Server error ${r.status}` }));
  if (!r.ok) throw new Error(d.error || `Server error ${r.status}`);
  return d;
}

let toastTimer;
function toast(msg, isError) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.className = "show" + (isError ? " error" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.className = ""), isError ? 6000 : 3500);
}

// Buttons with data-confirm need a second tap within 4 s (no pop-up dialogs).
function twoTap(btn, action) {
  let armed = false, timer, label = btn.innerHTML;
  btn.addEventListener("click", async () => {
    if (!armed) {
      armed = true;
      label = btn.innerHTML;
      btn.textContent = btn.dataset.confirm;
      btn.classList.add("armed");
      timer = setTimeout(reset, 4000);
      return;
    }
    reset();
    btn.disabled = true;
    try { await action(); } catch (e) { toast(e.message, true); }
    btn.disabled = false;
  });
  function reset() { armed = false; clearTimeout(timer); btn.innerHTML = label; btn.classList.remove("armed"); }
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function niceTime(iso) {
  const d = new Date(iso);
  return d.toLocaleString(undefined, { weekday: "short", day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });
}

// Draw a photo region (view = {x, y, w, h} as fractions) on a canvas, plus polygons.
// shapes: [{pts: [[x, y], ...], color, dash, closed, dots}]
function drawPhoto(canvas, img, view, shapes) {
  const W = img.naturalWidth, H = img.naturalHeight;
  const cssW = canvas.clientWidth || canvas.parentElement.clientWidth;
  const ratio = (view.h * H) / (view.w * W);
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssW * ratio * dpr);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, view.x * W, view.y * H, view.w * W, view.h * H, 0, 0, canvas.width, canvas.height);
  const px = p => [((p[0] - view.x) / view.w) * canvas.width, ((p[1] - view.y) / view.h) * canvas.height];
  for (const s of shapes) {
    if (!s.pts || !s.pts.length) continue;
    ctx.save();
    ctx.lineWidth = 3 * dpr;
    ctx.strokeStyle = s.color;
    ctx.setLineDash(s.dash ? [8 * dpr, 6 * dpr] : []);
    ctx.beginPath();
    s.pts.forEach((p, i) => { const [x, y] = px(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    if (s.closed !== false && s.pts.length > 2) ctx.closePath();
    ctx.stroke();
    if (s.fill) { ctx.fillStyle = s.fill; ctx.fill(); }
    if (s.dots) {
      ctx.setLineDash([]);
      s.pts.forEach((p, i) => {
        const [x, y] = px(p);
        ctx.beginPath(); ctx.arc(x, y, 7 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = i === s.pts.length - 1 ? "#fff" : s.color; ctx.fill();
        ctx.lineWidth = 2 * dpr; ctx.strokeStyle = "#000"; ctx.stroke();
      });
    }
    ctx.restore();
  }
}

// The part of the picture around the given polygons (so a far-away dumpster is big enough to tap).
function viewAround(polys, pad) {
  const pts = polys.filter(Boolean).flat();
  if (!pts.length) return { x: 0, y: 0, w: 1, h: 1 };
  let x0 = Math.min(...pts.map(p => p[0])), x1 = Math.max(...pts.map(p => p[0]));
  let y0 = Math.min(...pts.map(p => p[1])), y1 = Math.max(...pts.map(p => p[1]));
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  let w = Math.min(1, Math.max((x1 - x0) * pad, 0.3)), h = Math.min(1, Math.max((y1 - y0) * pad, 0.45));
  const x = Math.min(Math.max(cx - w / 2, 0), 1 - w), y = Math.min(Math.max(cy - h / 2, 0), 1 - h);
  return { x, y, w, h };
}
