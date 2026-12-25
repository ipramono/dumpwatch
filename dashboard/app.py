"""DumpWatch dashboard: one simple page for everyone who looks after the dumpster.

Status and a live photo, the latest events (photo, clip, "Problem" / "No problem"),
Sound siren, Pause / Resume, and "Fix the zone" / "Fix the dumpster" by tapping corners on a
fresh photo. Every change is logged (who, when) and backed up.

Runs on the PC next to DumpWatch (service dumpwatch-dashboard), on 127.0.0.1 only. Cloudflare
Tunnel (cloudflared) publishes it, and Cloudflare Access lets in only the listed emails (one-time
code by email). Every request carries Access's signed token; it is checked here too, so the page
stays closed even if the tunnel were ever set up without Access.

    python -m dashboard.app                    # serve (the service runs this)
    python -m dashboard.app --dev-user me      # laptop testing: no sign-in check
    python -m dashboard.app --dev-user me --data /tmp/dw-copy    # ...on a copy of the PC's files
"""
import argparse
import csv
import datetime as dt
import functools
import io
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
import warnings
from pathlib import Path

import cv2
import numpy as np
import requests
from flask import Flask, abort, g, jsonify, render_template, request, send_file, url_for

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))
import dumpwatch                       # noqa: E402
from alarms import ReolinkSiren        # noqa: E402
from dashboard import setup_web        # noqa: E402

log = logging.getLogger("dumpwatch.dashboard")
warnings.filterwarnings("ignore", message="Unverified HTTPS request")   # camera: self-signed cert

DATA = CODE                            # config.yaml, zone/dumpster files, events (--data to change)
MEDIA_NAME = re.compile(r"^[0-9]{8}-[0-9]{6}_[a-z_]+\.(jpg|mp4)$")
PHONE_CLIP = re.compile(r"^[0-9]{8}-[0-9]{6}_[a-z_]+_phone\.mp4$")
SERVICE = "dumpwatch"
DEV_USER = None

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=64 * 1024)


@app.context_processor
def _assets():
    """asset('fix.js') -> /static/fix.js?v=<file time>: after an update every browser fetches the
    new file instead of reusing an old copy (an old script with a new page breaks the page)."""
    def asset(name):
        try:
            v = int((CODE / "dashboard" / "static" / name).stat().st_mtime)
        except OSError:
            v = 0
        return url_for("static", filename=name, v=v)
    return {"asset": asset}


# ---------------------------------------------------------------- config

@functools.lru_cache(maxsize=4)
def _cfg_cached(key):
    return dumpwatch.load_config(DATA / "config.yaml")


def cfg():
    p, z = DATA / "config.yaml", DATA / "zone.json"
    return _cfg_cached((p.stat().st_mtime, z.stat().st_mtime if z.exists() else 0))


def dash_cfg():
    return cfg().get("dashboard", {}) or {}


# ---------------------------------------------------------------- who is asking (Cloudflare Access)

_jwks = {}


def access_email():
    """The signed-in email from Cloudflare Access's token, or None."""
    d = dash_cfg()
    token = request.headers.get("Cf-Access-Jwt-Assertion")
    team, aud = d.get("access_team_domain"), d.get("access_aud")
    if not token or not team or not aud:
        return None
    import jwt                                     # PyJWT
    if team not in _jwks:
        _jwks[team] = jwt.PyJWKClient(f"https://{team}/cdn-cgi/access/certs", cache_keys=True)
    try:
        key = _jwks[team].get_signing_key_from_jwt(token)
        claims = jwt.decode(token, key.key, algorithms=["RS256"], audience=aud,
                            issuer=f"https://{team}")
    except Exception as e:
        log.warning("Rejected an Access token: %s", e)
        return None
    email = str(claims.get("email", "")).lower()
    allowed = [e.lower() for e in d.get("emails", [])]
    if allowed and email not in allowed:          # second list, in case Access is set too wide
        log.warning("Signed in but not on dashboard.emails: %s", email)
        return None
    return email or None


@app.before_request
def _who():
    if request.endpoint == "static":
        return None
    g.user = DEV_USER or access_email()
    if not g.user:
        if request.path.startswith("/api/"):
            return jsonify(error="Not signed in. Reload the page."), 401
        return render_template("denied.html"), 403
    # Changes come only from our own page, which sends this header; other websites can't.
    if request.method == "POST" and request.headers.get("X-DumpWatch") != "1":
        abort(403)
    return None


@app.after_request
def _headers(resp):
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "same-origin"
    resp.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data: blob:; "
                                               "media-src 'self'; frame-ancestors 'none'")
    return resp


def api(fn):
    """JSON errors with a readable message instead of an error page."""
    @functools.wraps(fn)
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except (ValueError, RuntimeError) as e:
            return jsonify(error=str(e)), 400
        except Exception as e:
            log.exception("%s failed", request.path)
            return jsonify(error=f"Something went wrong: {e}"), 500
    return wrap


# ---------------------------------------------------------------- phone notices

def notify(title, message):
    """Same ntfy topic as the alarms, so everyone who gets alerts sees what was changed."""
    p = cfg().get("alarms", {}).get("push", {})
    if not p.get("enabled") or not p.get("topic"):
        return

    def send():
        headers = {"Title": title, "Priority": "default", "Tags": "gear"}
        if p.get("token"):
            headers["Authorization"] = f"Bearer {p['token']}"
        try:
            requests.post(p.get("server", "https://ntfy.sh").rstrip("/") + "/" + p["topic"],
                          data=message.encode(), headers=headers, timeout=20).raise_for_status()
        except Exception as e:
            log.error("Notice to phones failed: %s", e)
    threading.Thread(target=send, daemon=True).start()


def short(who):
    return who.split("@")[0] if who else "someone"


# ---------------------------------------------------------------- the camera (still pictures)

class Camera:
    """Still pictures and day/night switching through the camera's HTTPS API (no video stream).
    The login token is reused: the camera allows only a few sessions at once."""

    def __init__(self):
        self.lock = threading.Lock()
        self.token, self.token_t = None, 0.0
        self.last = (0.0, None)            # (time, jpeg)

    def _api(self):
        c = cfg().get("alarms", {}).get("camera_siren", {})
        if not c.get("host") or not c.get("password"):
            raise RuntimeError("The camera's address/password are missing in config.yaml.")
        return ReolinkSiren(c)

    def _tok(self, a):
        if self.token is None or time.time() - self.token_t > 3000:
            v = a._call("Login", {"User": {"Version": "0", "userName": a.user, "password": a.password}})
            self.token, self.token_t = v["Token"]["name"], time.time()
        return self.token

    def jpeg(self, max_age=3.0) -> bytes:
        with self.lock:
            if self.last[1] is not None and time.time() - self.last[0] < max_age:
                return self.last[1]
            a = self._api()
            for _ in range(2):
                try:
                    r = requests.get(a.url, params={"cmd": "Snap", "channel": 0, "rs": uuid.uuid4().hex[:10],
                                                    "token": self._tok(a)}, verify=False, timeout=15)
                except requests.RequestException as e:
                    raise RuntimeError(f"The camera does not answer ({e.__class__.__name__}).") from None
                if r.ok and r.headers.get("Content-Type", "").startswith("image/"):
                    self.last = (time.time(), r.content)
                    return r.content
                self.token = None          # expired token: log in once more
            raise RuntimeError("The camera sent no picture.")

    def frame(self):
        return cv2.imdecode(np.frombuffer(self.jpeg(max_age=0), np.uint8), cv2.IMREAD_COLOR)

    def set_day_night(self, mode):
        self._api().set_day_night(mode)

    def siren(self):
        self._api().sound()


camera = Camera()


# ---------------------------------------------------------------- DumpWatch service

def _run(cmd, timeout=10):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, "", str(e)


def service_state():
    code, out, _ = _run(["systemctl", "show", SERVICE, "-p", "ActiveState"])
    return out.split("=", 1)[1] if code == 0 and "=" in out else "unknown"


def service_do(action):
    code, out, err = _run(["sudo", "-n", "systemctl", action, SERVICE], timeout=60)
    if code != 0:
        raise RuntimeError(f"Could not {action} DumpWatch: {err or out}")


def restart_if_running(say):
    if DATA.resolve() != CODE.resolve():
        say("Test copy (--data): DumpWatch itself was not restarted.")
        return
    if service_state() == "active":
        service_do("restart")
        say("DumpWatch restarted with the change.")
    else:
        say("DumpWatch is paused; the change is used when it is resumed.")


def camera_host():
    h = cfg().get("alarms", {}).get("camera_siren", {}).get("host")
    if h:
        return str(h).split(":")[0]
    m = re.search(r"@([\w.-]+)", str(cfg()["camera"]["source"]))
    return m.group(1) if m else None


def camera_online():
    host = camera_host()
    if not host:
        return False
    try:
        with socket.create_connection((host, 554), timeout=2):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------- events

_labels_lock = threading.Lock()


def events_dir():
    return DATA / cfg().get("recording", {}).get("folder", "events")


def load_labels():
    try:
        return json.loads((events_dir() / "labels.json").read_text())
    except (OSError, ValueError):
        return {}


def csv_rows():
    p, rows = events_dir() / "events.csv", {}
    if p.exists():
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("snapshot"):
                    rows[r["snapshot"]] = r
    return rows


KIND_TEXT = {"dumping": "To check: new object by the dumpster", "dumpster_misplaced": "Dumpster out of place",
             "dumpster_back": "Dumpster back in place"}


def list_events(limit=20, offset=0):
    d = events_dir()
    if not d.is_dir():
        return []
    names = sorted((p.name for p in d.glob("*.jpg") if MEDIA_NAME.match(p.name)
                    and not p.name.endswith(("_why.jpg", "_visit.jpg"))), reverse=True)   # pictures for the AI
    rows, labels = csv_rows(), load_labels()
    out = []
    for n in names[offset:offset + limit]:
        stem = n[:-4]
        kind = stem.split("_", 1)[1]
        t = dt.datetime.strptime(stem[:15], "%Y%m%d-%H%M%S")
        # The full clip (15 s before + 45 s after the alert: how it turned out) once it is finished
        # (~45 s after the alert); until then the quick phone clip of the seconds before it.
        clip = f"{stem}.mp4" if (d / f"{stem}.mp4").exists() else (
            f"{stem}_phone.mp4" if (d / f"{stem}_phone.mp4").exists() else None)
        items = (rows.get(n, {}).get("items") or "").replace("unknown object", "").strip(", ")
        ai = None                                       # AI second opinion (ai_check.py), watch-only
        if (d / f"{stem}_ai.json").exists():
            try:
                a = json.loads((d / f"{stem}_ai.json").read_text())
                ai = {k: a.get(k, "") for k in ("verdict", "item", "reason", "person", "person_note",
                                                     "dumpster_full")}
            except ValueError:
                pass
        out.append({"name": n, "kind": kind, "title": KIND_TEXT.get(kind, kind.replace("_", " ")),
                    "items": items, "when": t.strftime("%a %-d %b, %-I:%M %p"), "iso": t.isoformat(),
                    "clip": clip, "label": labels.get(n), "ai": ai,
                    "why": f"{stem}_why.jpg" if (d / f"{stem}_why.jpg").exists() else None})
    return out


# ---------------------------------------------------------------- pages and API

@app.route("/")
def index():
    return render_template("index.html", user=g.user)


@app.route("/changes")
def changes_page():
    return render_template("changes.html", user=g.user)


@app.route("/fix")
@app.route("/fix/<what>")                 # old links (separate zone / dumpster pages)
def fix_page(what=None):
    return render_template("fix.html", user=g.user)


@app.route("/api/status")
@api
def api_status():
    state = service_state()
    hist = setup_web.history(DATA, 30)
    paused_by = None
    if state in ("inactive", "failed"):
        paused_by = next((h for h in hist if h["what"] in ("Paused watching", "Resumed watching")), None)
        if paused_by and paused_by["what"] != "Paused watching":
            paused_by = None
    today = dt.date.today().strftime("%Y%m%d")
    n_today = sum(1 for e in list_events(limit=200) if e["name"].startswith(today) and e["kind"] == "dumping")
    return jsonify(service=state, paused_by=paused_by, camera=camera_online(), dumping_today=n_today,
                   history=hist[:5],
                   zone=setup_web.read_polygon(DATA / "zone.json") or cfg()["zone"]["polygon"],
                   dumpster=setup_web.read_polygon(DATA / "dumpster.json"),
                   busy=_progress["busy"], progress=_progress["lines"][-6:])


_small = {}                             # width -> (camera jpeg it came from, shrunk jpeg)
_small_lock = threading.Lock()


@app.route("/live.jpg")
def live_jpg():
    try:
        buf = camera.jpeg(max_age=2)
    except Exception as e:
        return jsonify(error=str(e)), 502
    w = request.args.get("w", type=int)
    if w:
        w = min(max(w, 320), 2400)
        with _small_lock:
            hit = _small.get(w)
            if hit and hit[0] is buf:
                buf = hit[1]
            else:
                img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
                s = min(1.0, w / img.shape[1])
                small = cv2.imencode(".jpg", cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                                     [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                _small.clear()
                _small[w] = (buf, small)
                buf = small
    resp = send_file(io.BytesIO(buf), mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/events")
@api
def api_events():
    off = max(0, request.args.get("offset", 0, type=int))
    evs = list_events(limit=21, offset=off)
    out = dict(events=evs[:20], more=len(evs) > 20)
    if off == 0:                      # AI check vs people's Real/False answers, over every alert on the page's list
        both = [e for e in list_events(limit=10000) if e["kind"] == "dumping" and e["ai"] and e["label"]]
        out["ai_score"] = {"marked": len(both), "agree": sum(1 for e in both if ai_agrees(e["ai"], e["label"]["label"]))}
    return jsonify(out)


@app.route("/media/<name>")
def media(name):
    if not (MEDIA_NAME.match(name) or PHONE_CLIP.match(name)):
        abort(404)
    p = events_dir() / name
    if not p.exists():
        abort(404)
    return send_file(p, conditional=True, download_name=name,
                     as_attachment=request.args.get("download") == "1")


@app.route("/thumb/<name>")
def thumb(name):
    if not MEDIA_NAME.match(name) or not name.endswith(".jpg"):
        abort(404)
    src = events_dir() / name
    if not src.exists():
        abort(404)
    cache = DATA / ".cache" / "thumbs"
    cache.mkdir(parents=True, exist_ok=True)
    t = cache / name
    if not t.exists() or t.stat().st_mtime < src.stat().st_mtime:
        img = cv2.imread(str(src))
        if img is None:
            abort(404)
        s = (1400 if name.endswith("_why.jpg") else 800) / img.shape[1]   # why: two pictures side by side
        cv2.imwrite(str(t), cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 75])
    return send_file(t, max_age=3600)


def ai_flags(ai: dict) -> bool:
    """The AI commentary calls it a problem: something left behind, or a person going through the trash,
    dumping or damaging property."""
    return ai.get("verdict") == "dumping" or ai.get("person") in ("going_through_trash", "dumping", "vandalism")


def ai_agrees(ai: dict, label: str) -> bool:
    """The AI commentary says the same as the person's answer: "real" = Problem (anything worth acting on:
    item left behind, going through the trash, vandalism, ...), "false" = No problem. Unsure never agrees."""
    if label == "real":
        return ai_flags(ai)
    return label == "false" and ai.get("verdict") == "not_dumping" and not ai_flags(ai) and ai.get("person") != "unsure"


@app.route("/api/label", methods=["POST"])
@api
def api_label():
    d = request.get_json(force=True)
    name, label = d.get("name", ""), d.get("label")
    if not MEDIA_NAME.match(name) or label not in ("real", "false", None):     # Problem / No problem
        raise ValueError("bad request")
    with _labels_lock:
        labels = load_labels()
        if label is None:
            labels.pop(name, None)
        else:
            labels[name] = {"label": label, "by": g.user, "at": dt.datetime.now().isoformat(timespec="seconds")}
        p = events_dir() / "labels.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(labels, indent=1))
        os.replace(tmp, p)
    return jsonify(ok=True, label=labels.get(name))


_last_siren = [0.0]


@app.route("/api/siren", methods=["POST"])
@api
def api_siren():
    if time.time() - _last_siren[0] < 15:
        raise RuntimeError("The siren was just sounded. Wait a few seconds.")
    _last_siren[0] = time.time()
    camera.siren()
    log.info("Siren sounded by %s", g.user)
    setup_web.log_change(DATA, g.user, "Sounded the siren", None)
    notify("Siren sounded", f"{short(g.user)} sounded the camera siren from the dashboard.")
    return jsonify(ok=True)


@app.route("/api/<action>", methods=["POST"])
@api
def api_pause(action):
    if action not in ("pause", "resume"):
        abort(404)
    service_do("stop" if action == "pause" else "start")
    what = "Paused watching" if action == "pause" else "Resumed watching"
    setup_web.log_change(DATA, g.user, what, None)
    log.info("%s by %s", what, g.user)
    notify(f"DumpWatch {'paused' if action == 'pause' else 'watching again'}",
           f"{short(g.user)} {'paused' if action == 'pause' else 'resumed'} DumpWatch from the dashboard."
           + (" No alerts until someone resumes it." if action == "pause" else ""))
    return jsonify(ok=True, service=service_state())


@app.route("/api/history")
@api
def api_history():
    n = min(max(request.args.get("n", 50, type=int), 1), 500)
    return jsonify(history=setup_web.history(DATA, n))


# ---- phone alerts sign-up (ntfy)
# The topic name is the only key to the alerts (public ntfy.sh, no password), so it is shown
# only to signed-in people. Someone who leaves keeps it: change alarms.push.topic then.

def push_cfg():
    return cfg().get("alarms", {}).get("push", {})


@app.route("/api/alerts")
@api
def api_alerts():
    p = push_cfg()
    if not p.get("enabled") or not p.get("topic"):
        return jsonify(enabled=False)
    server = p.get("server", "https://ntfy.sh").rstrip("/")
    host = server.split("://", 1)[-1]
    return jsonify(enabled=True, topic=p["topic"], app_link=f"ntfy://{host}/{p['topic']}")


@app.route("/alerts-qr.svg")
def alerts_qr():
    """QR code of this dashboard's own address (not the topic): scan it with the phone, sign in
    there, and subscribe from the phone."""
    import segno
    buf = io.BytesIO()
    segno.make(request.host_url.rstrip("/") + "/#alerts", error="m").save(
        buf, kind="svg", scale=5, border=2, dark="#000", light="#fff")
    buf.seek(0)
    return send_file(buf, mimetype="image/svg+xml", max_age=3600)


# ---- fixing the zone / dumpster

_photos = {}                            # id -> (time, frame)
_photos_lock = threading.Lock()
_progress = {"lines": [], "busy": False}
_change_lock = threading.Lock()


def say(msg):
    log.info("setup: %s", msg)
    _progress["lines"].append(msg)


def after_change(fn):
    """Slow follow-up (night picture, restart) in the background; the page shows progress."""
    _progress.update(busy=True, lines=[])

    def run():
        try:
            fn()
        except Exception as e:
            say(f"Problem: {e}")
            log.exception("follow-up after a change")
        finally:
            _progress["busy"] = False
    threading.Thread(target=run, daemon=True).start()


@app.route("/api/fix/photo", methods=["POST"])
@api
def api_fix_photo():
    frame = camera.frame()
    if frame is None:
        raise RuntimeError("The camera sent no picture.")
    pid = uuid.uuid4().hex[:12]
    with _photos_lock:
        for k in sorted(_photos, key=lambda k: _photos[k][0])[:-3]:
            _photos.pop(k)                 # keep the last few (each ~24 MB in memory)
        _photos[pid] = (time.time(), frame)
    return jsonify(id=pid, width=frame.shape[1], height=frame.shape[0],
                   zone=setup_web.read_polygon(DATA / "zone.json") or cfg()["zone"]["polygon"],
                   dumpster=setup_web.read_polygon(DATA / "dumpster.json"))


@app.route("/fix/photo/<pid>.jpg")
def fix_photo(pid):
    with _photos_lock:
        p = _photos.get(pid)
    if p is None:
        abort(404)
    return send_file(io.BytesIO(cv2.imencode(".jpg", p[1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()),
                     mimetype="image/jpeg", max_age=3600)


@app.route("/api/fix/save", methods=["POST"])
@api
def api_fix_save():
    """Save a new dumpster outline and/or zone (null = keep the current one). One backup for
    both."""
    d = request.get_json(force=True)
    with _photos_lock:
        p = _photos.get(d.get("id"))
    if p is None:
        raise ValueError("That photo is too old. Take a new one.")
    frame = p[1]
    dumpster = setup_web.check_polygon(d["dumpster"]) if d.get("dumpster") else None
    zone = setup_web.check_polygon(d["zone"]) if d.get("zone") else None
    if not dumpster and not zone:
        raise ValueError("Nothing changed.")
    if _progress["busy"]:
        raise RuntimeError("The last change is still being applied. Wait a moment.")
    with _change_lock:
        if dumpster:
            saved, _mode = setup_web.save_dumpster(DATA, dumpster, frame, zone)
        else:
            saved = setup_web.save_zone(DATA, zone, frame)
    text = ("Changed the dumpster outline and the zone" if dumpster and zone else
            "Changed the dumpster outline" if dumpster else "Changed the zone")
    if d.get("ai"):
        text += " (AI)"
    setup_web.log_change(DATA, g.user, text, saved)
    log.info("%s by %s; backup %s", text, g.user, saved)
    notify("DumpWatch setup changed", f"{short(g.user)}: {text.lower()}.")

    def follow_up():
        say("Saved.")
        if dumpster:
            try:
                setup_web.other_light_reference(DATA, camera, frame, say)
            except Exception as e:
                say(f"The other-light picture will be learned automatically ({e}).")
        restart_if_running(say)
        say("Done.")
    after_change(follow_up)
    return jsonify(ok=True)


# ---- AI outline of the dumpster (SAM, see setup_web.AiOutliner)

_ai = None
_ai_lock = threading.Lock()


def ai():
    global _ai
    with _ai_lock:
        if _ai is None:
            _ai = setup_web.AiOutliner(str(CODE / "sam2.1_b.pt"))
        return _ai


def _ai_photo(d):
    with _photos_lock:
        p = _photos.get(d.get("id"))
    if p is None:
        raise ValueError("That photo is too old. Take a new one.")
    return d["id"], p[1]


def _frac(d, k):
    v = float(d.get(k))
    if not 0 <= v <= 1:
        raise ValueError("That spot is outside the picture.")
    return v


@app.route("/api/fix/ai/prepare", methods=["POST"])
@api
def api_ai_prepare():
    """Start reading the photo in the background (the slow part) while the person looks at it."""
    d = request.get_json(force=True)
    pid, frame = _ai_photo(d)
    ai().prepare_in_background(pid, frame, _frac(d, "x"), _frac(d, "y"))
    return jsonify(ok=True)


@app.route("/api/fix/ai/status")
@api
def api_ai_status():
    return jsonify(ai().status(request.args.get("id")))


@app.route("/api/fix/ai/tap", methods=["POST"])
@api
def api_ai_tap():
    d = request.get_json(force=True)
    pid, frame = _ai_photo(d)
    return jsonify(ai().tap(pid, frame, _frac(d, "x"), _frac(d, "y"), bool(d.get("add", True))))


@app.route("/api/fix/ai/<action>", methods=["POST"])
@api
def api_ai_action(action):
    d = request.get_json(force=True)
    _ai_photo(d)
    a = ai()
    if a.photo_id != d["id"]:
        raise ValueError("Tap the dumpster first.")
    if action == "undo":
        return jsonify(a.undo())
    if action == "reset":
        return jsonify(a.reset())
    if action == "zone":
        return jsonify(zone=a.zone(float(d.get("grow", 0.75))))
    raise ValueError("Unknown action.")


# ---------------------------------------------------------------- start

def main():
    global DEV_USER, DATA
    ap = argparse.ArgumentParser(description="DumpWatch dashboard")
    ap.add_argument("--port", type=int)
    ap.add_argument("--dev-user", help="laptop testing only: skip the sign-in check, act as this name")
    ap.add_argument("--data", help="folder with config.yaml, zone/dumpster files and events (default: here)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    DEV_USER = a.dev_user
    if a.data:
        DATA = Path(a.data).resolve()
    port = a.port or int(dash_cfg().get("port", 8090))
    d = dash_cfg()
    if not DEV_USER and not (d.get("access_team_domain") and d.get("access_aud")):
        log.warning("dashboard.access_team_domain / access_aud are not set in config.yaml: "
                    "nobody can sign in until they are.")
    if DEV_USER:
        log.warning("DEV MODE: no sign-in check, everyone is '%s'. Never use this on the PC.", DEV_USER)
    from waitress import serve
    log.info("Dashboard on http://127.0.0.1:%d (data: %s)", port, DATA)
    serve(app, host="127.0.0.1", port=port, threads=8, channel_timeout=120)


if __name__ == "__main__":
    main()
