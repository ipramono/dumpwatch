"""Setup changes made from the dashboard: zone, dumpster outline, backups, undo, history.

Same files as  python dumpwatch.py --setup-zone / --setup-dumpster  and deploy/remote-setup.sh.
Every change first copies the current setup files to setup-backups/<time>-<what>/, and is logged
in dashboard_changes.jsonl (who, what, when, which backup), so it can be undone.
Polygons are [[x, y], ...] as fractions of the full camera picture, like zone.json.
"""
import datetime as dt
import gc
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import setup_sam
from dumpwatch import DumpsterCheck

SETUP_FILES = ["zone.json", "zone_snapshot.jpg", "dumpster.json",
               "dumpster_ref_day.png", "dumpster_ref_night.png"]
BACKUP_NAME = re.compile(r"^[0-9]{8}-[0-9]{6}[A-Za-z0-9_-]*$")
HISTORY = "dashboard_changes.jsonl"
KEEP_BACKUPS = 20


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def read_polygon(path: Path):
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if "polygon" in d:
        return d["polygon"]
    if "box" in d:                                   # older rectangle format
        x0, y0, x1, y1 = d["box"]
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return None


def check_polygon(p):
    if not isinstance(p, list) or not 3 <= len(p) <= 400:
        raise ValueError("Tap at least 3 corners.")
    out = []
    for q in p:
        x, y = float(q[0]), float(q[1])
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("A corner is outside the picture.")
        out.append([round(x, 4), round(y, 4)])
    return out


def backup(base: Path, what: str) -> str:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{what}"
    d = base / "setup-backups" / name
    n = 1
    while d.exists():                                # two changes in the same second
        n += 1
        name = f"{stamp}-{what}{n}"
        d = base / "setup-backups" / name
    d.mkdir(parents=True)
    for f in SETUP_FILES:
        if (base / f).exists():
            shutil.copy2(base / f, d / f)
    prune_backups(base)
    return name


def prune_backups(base: Path, keep: int = KEEP_BACKUPS):
    """Keep the newest `keep` setup backups (~1.6 MB each); Undo only needs the newest."""
    root = base / "setup-backups"
    old = sorted(p for p in root.iterdir() if p.is_dir() and BACKUP_NAME.match(p.name))[:-keep]
    for p in old:
        shutil.rmtree(p, ignore_errors=True)


def restore(base: Path, name: str) -> str:
    """Put the setup back to how it was in that backup (files it lacks are removed).
    Returns the backup of the setup it replaced."""
    if not BACKUP_NAME.match(name) or not (base / "setup-backups" / name).is_dir():
        raise ValueError("That backup does not exist any more.")
    src = base / "setup-backups" / name
    saved = backup(base, "undo")
    for f in SETUP_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, base / f)
        elif (base / f).exists():
            (base / f).unlink()
    return saved


def log_change(base: Path, who: str, what: str, backup_name: str | None):
    entry = {"at": dt.datetime.now().isoformat(timespec="seconds"), "who": who, "what": what,
             "backup": backup_name}
    with open(base / HISTORY, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def history(base: Path, n: int = 10):
    p = base / HISTORY
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines()[-n:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out[::-1]


def save_zone(base: Path, polygon, frame) -> str:
    saved = backup(base, "zone")
    write_json(base / "zone.json", {"polygon": polygon})
    cv2.imwrite(str(base / "zone_snapshot.jpg"), frame)
    return saved


def save_dumpster(base: Path, polygon, frame, zone=None) -> tuple[str, str]:
    """Outline + the reference picture for the current light, and optionally a new zone
    (one backup for both, so one Undo puts both back). Returns (backup, light mode)."""
    saved = backup(base, "dumpster")
    write_json(base / "dumpster.json", {"polygon": polygon})
    if zone:
        write_json(base / "zone.json", {"polygon": zone})
        cv2.imwrite(str(base / "zone_snapshot.jpg"), frame)
    for old in base.glob("dumpster_ref_*.png"):
        old.unlink()                     # new outline: old reference pictures no longer fit
    mode = DumpsterCheck({}, base).save_reference(frame)
    return saved, mode


def other_light_reference(base: Path, camera, frame, say) -> None:
    """Like dumpwatch.capture_other_light, but with the camera's still pictures instead of a
    video stream: switch colour <-> infrared, take the reference, switch back to Auto."""
    have = DumpsterCheck.light_mode(frame)
    want = "night" if have == "day" else "day"
    say(f"Taking the {want}-light picture of the dumpster (the camera switches to "
        f"{'infrared' if want == 'night' else 'colour'} for a few seconds)...")
    try:
        camera.set_day_night("Black&White" if want == "night" else "Color")
        got = None
        end = time.time() + 25
        while time.time() < end:
            time.sleep(1.5)
            f = camera.frame()
            if f is not None and DumpsterCheck.light_mode(f) == want:
                time.sleep(2)                      # let exposure settle
                got = camera.frame()
                break
        if got is None:
            say(f"The camera did not switch; the {want}-light picture will be learned automatically.")
        else:
            DumpsterCheck({}, base).save_reference(got, want)
            say(f"Saved the {want}-light picture too.")
    except Exception as e:
        say(f"Could not switch the camera ({e}); the {want}-light picture will be learned automatically.")
    finally:
        try:
            camera.set_day_night("Auto")
        except Exception as e:
            say(f"WARNING: could not set the camera back to automatic day/night ({e}). "
                "Set Day/Night to Auto in the Reolink app.")


# ---------------------------------------------------------------- AI outline (SAM 2.1)

class AiOutliner:
    """Click-once dumpster outline with SAM, like --setup-dumpster but for the browser.

    SAM's slow part is reading the picture (~15 s on the PC's CPU); after that every tap is
    under a second. So the picture is read once per photo and kept (prepare), ideally in the
    background as soon as the photo is taken. The model (~1.2 GB in memory) is dropped after
    idle_s without use. One outline session at a time (it is a setup tool, not a service)."""

    def __init__(self, model_path: str, idle_s: float = 600):
        self.model_path, self.idle_s = model_path, idle_s
        self.predictor = None
        self.lock = threading.RLock()
        self.used = 0.0
        self.photo_id = self.frame = self.box = self.crop = None
        self.pts, self.labels, self.mask, self.ground = [], [], None, None
        self.state = "idle"                    # idle | loading | reading | ready | error
        self.error = None
        self.since = time.time()               # when the current state began
        threading.Thread(target=self._janitor, daemon=True).start()

    # -- model and picture
    def _load(self):
        if self.predictor is None:
            self.state, self.since = "loading", time.time()
            from ultralytics.models.sam import SAM2Predictor
            p = SAM2Predictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=1024,
                                             model=self.model_path, save=False, verbose=False))
            p.setup_model()
            self.predictor = p
        self.used = time.time()

    def _janitor(self):
        while True:
            time.sleep(60)
            with self.lock:
                if self.predictor is not None and time.time() - self.used > self.idle_s:
                    self.predictor = None
                    self.photo_id = self.crop = None
                    self.state = "idle"
                    gc.collect()

    def prepare(self, photo_id, frame, fx: float, fy: float):
        """Read the part of the photo around (fx, fy) (fractions). Slow: ~15 s on the PC."""
        with self.lock:
            try:
                self._load()
                H, W = frame.shape[:2]
                box = setup_sam._crop_box(frame, int(fx * W), int(fy * H))
                if self.photo_id == photo_id and self.box == box and self.crop is not None:
                    self.state = "ready"
                    return
                if self.state != "loading":
                    self.since = time.time()
                self.state = "reading"
                crop = frame[box[1]:box[3], box[0]:box[2]]
                self.predictor.set_image(crop)
                self.photo_id, self.frame, self.box, self.crop = photo_id, frame, box, crop
                self.pts, self.labels, self.mask, self.ground = [], [], None, None
                self.state, self.error = "ready", None
            except Exception as e:
                self.state, self.error = "error", str(e)
                raise

    def prepare_in_background(self, photo_id, frame, fx, fy):
        def run():
            try:
                self.prepare(photo_id, frame, fx, fy)
            except Exception:
                pass
        threading.Thread(target=run, daemon=True).start()

    def _covers(self, photo_id, fx, fy):
        if self.photo_id != photo_id or self.box is None:
            return False
        H, W = self.frame.shape[:2]
        x0, y0, x1, y1 = self.box
        return x0 <= fx * W < x1 and y0 <= fy * H < y1

    def _segment(self, pts, labels):
        """SAM on the prepared picture; pts in crop pixels. Returns a 0/1 mask or None."""
        self.used = time.time()
        res = self.predictor(points=[[list(map(float, p)) for p in pts]], labels=[labels])[0]
        if res.masks is None or len(res.masks.data) == 0:
            return None
        m = res.masks.data[0].cpu().numpy().astype(np.uint8)
        if m.shape != self.crop.shape[:2]:
            m = cv2.resize(m, (self.crop.shape[1], self.crop.shape[0]), interpolation=cv2.INTER_NEAREST)
        return m

    # -- taps
    def tap(self, photo_id, frame, fx, fy, positive=True):
        """A tap on the photo: the first one finds the dumpster, later ones add (positive)
        or remove a part. Returns the outline state."""
        with self.lock:
            first = not self.pts or self.photo_id != photo_id
            if first and not self._covers(photo_id, fx, fy):
                self.prepare(photo_id, frame, fx, fy)
            elif not first and not self._covers(photo_id, fx, fy):
                raise ValueError("That spot is too far from the dumpster. Tap closer to it.")
            if first:
                self.pts, self.labels = [], []
                positive = True
            x0, y0 = self.box[:2]
            H, W = self.frame.shape[:2]
            self.pts.append((fx * W - x0, fy * H - y0))
            self.labels.append(1 if positive else 0)
            self.mask, self.ground = self._segment(self.pts, self.labels), None
            return self.result()

    def undo(self):
        with self.lock:
            if self.pts:
                self.pts.pop()
                self.labels.pop()
            self.mask = self._segment(self.pts, self.labels) if self.pts else None
            self.ground = None
            return self.result()

    def reset(self):
        with self.lock:
            self.pts, self.labels, self.mask, self.ground = [], [], None, None
            return self.result()

    def outline(self):
        if self.mask is None or not self.mask.any():
            return None
        return setup_sam._to_fractions(self.mask, self.box, self.frame.shape)

    def zone(self, grow: float):
        """Proposed dump zone: the ground around the dumpster (like --setup-dumpster)."""
        with self.lock:
            if self.mask is None or not self.mask.any():
                raise ValueError("Find the dumpster first.")
            if self.ground is None:
                g = setup_sam._ground_mask(lambda _crop, pts, labels: self._segment(pts, labels),
                                           self.crop, self.mask)
                self.ground = g if g is not None else np.zeros_like(self.mask)
            z = setup_sam._zone_from(self.mask, self.ground if self.ground.any() else None,
                                     float(np.clip(grow, 0.25, 3.0)))
            return setup_sam._to_fractions(z, self.box, self.frame.shape)

    def result(self):
        H, W = self.frame.shape[:2]
        x0, y0 = self.box[:2]
        return {"outline": self.outline(),
                "taps": [[(p[0] + x0) / W, (p[1] + y0) / H, lab] for p, lab in zip(self.pts, self.labels)]}

    def status(self, photo_id=None):
        return {"state": self.state if (photo_id is None or self.photo_id == photo_id
                                        or self.state in ("loading", "reading", "error")) else "idle",
                "error": self.error, "seconds": round(time.time() - self.since, 1)}
