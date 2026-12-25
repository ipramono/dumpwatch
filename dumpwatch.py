#!/usr/bin/env python3
"""DumpWatch: watches a camera for illegal dumping and raises alarms.

How it decides something was dumped:
  1. It keeps a picture of what the dump zone normally looks like.
  2. People and vehicles are found by an AI model (YOLO) and ignored while present.
  3. If a new object appears in the zone and stays still for `persist_seconds`
     after they move away, that's dumping -> alarm, snapshot, video clip.

Usage:
  python dumpwatch.py --setup-zone            # click the corners of the dump zone
  python dumpwatch.py --show                  # run with a live preview window
  python dumpwatch.py                         # run normally (headless)
  python dumpwatch.py --source clip.mp4 --debug-video out.mp4   # test on a recording
  python dumpwatch.py --test-alarms           # fire every alarm once
"""
import os
import queue
import re

# rtsp_transport tcp: steadier RTSP. timeout: give up on a dead camera after 10 s (microseconds).
# tls_verify 0: Wyze's rtsps certificate is self-signed for the name "RTSP Server", which FFmpeg
# cannot verify, so certificate checking is off. The video is still encrypted; a device on the same
# network could impersonate the camera. Accepted for a home/building LAN; revisit if that changes.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                      "rtsp_transport;tcp|timeout;10000000|tls_verify;0")

import argparse
try:
    import av            # decodes the camera stream and tells when video data was lost
    import av.logging
    av.logging.set_level(av.logging.WARNING)
    av.logging.set_skip_repeated(False)
except ImportError:      # without it, OpenCV reads the camera and only the picture check is used
    av = None
import collections
import csv
import datetime as dt
import json
import logging
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from alarms import Alarms, is_armed

BASE = Path(__file__).resolve().parent
log = logging.getLogger("dumpwatch")

# COCO class ids used by YOLO
VISITOR_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
                   15: "cat", 16: "dog"}
LIVING_CLASSES = {0, 15, 16}      # never scenery, even when they stand still (2026-12-05: a dog on a
                                  # leash by the dumpster was part of a false dumping alarm)
VEHICLE_CLASSES = {2, 3, 5, 7}
DUMP_CLASSES = {56: "chair", 57: "couch",
                59: "bed/mattress", 60: "table", 62: "tv", 68: "microwave", 69: "oven",
                72: "refrigerator"}


@dataclass
class Det:
    cls: int
    box: tuple  # x1, y1, x2, y2 in analysis pixels
    conf: float
    tid: int = -1

    @property
    def name(self):
        return VISITOR_CLASSES.get(self.cls) or DUMP_CLASSES.get(self.cls, str(self.cls))


@dataclass
class Event:
    kind: str                      # "dumping" or "warning"
    boxes: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    visitor_seen: bool = True
    why: object = None             # picture: what DumpWatch took as normal vs what it saw (saved as *_why.jpg)
    confirmed: object = None       # picture: photo-confirmed background vs now, when that check let it through


# ---------------------------------------------------------------- video input
class PhotoCheck:
    """Before a dumping alert: is the object really there? The camera's still photo (one complete
    JPEG, never half broken like the video) is compared with the video at the spot. Same picture
    there -> real, alert. Different -> the video was broken (lost Wi-Fi data), no alert.
    A person or animal at the spot in the photo -> alert (someone may stand in front of the item).
    Vehicles don't count: in daylight the AI reads the dumpster/bins as a "truck" (the live video treats that
    as scenery), which let 13 broken-video alarms through on 2026-12-09; a car hiding an item would have
    been masked in the video too.
    No photo from the camera -> alert anyway, so real dumping is never dropped."""
    MATCH = 0.5        # shapes match above this correlation
    FLAT = 4.0         # a region with less detail (std, 0-255 gray) is compared by brightness
    MAX_DIFF = 25      # ...and matches when the brightness differs less than this

    def __init__(self, fetch, detector=None):
        self.fetch, self.detector = fetch, detector
        self.photo = None              # the last camera photo, full size

    @classmethod
    def same(cls, a, b) -> bool:
        a = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        b = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        if a.std() < cls.FLAT or b.std() < cls.FLAT:
            return a.std() < cls.FLAT and b.std() < cls.FLAT and abs(a.mean() - b.mean()) < cls.MAX_DIFF
        return float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std())) >= cls.MATCH

    def grab(self, shape):
        """The camera photo at the video's size. Raises on failure."""
        photo = cv2.imdecode(np.frombuffer(self.fetch(), np.uint8), cv2.IMREAD_COLOR)
        if photo is None:
            raise ValueError("camera photo unreadable")
        if photo.shape[:2] != shape[:2]:
            photo = cv2.resize(photo, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
        return photo

    def confirms(self, view, frame, boxes):
        """boxes in analysis pixels (view). Returns (alert?, reason for the log)."""
        try:
            photo = self.grab(frame.shape)
        except Exception as e:
            return True, f"no photo from the camera ({e.__class__.__name__}), alerting anyway"
        self.photo = photo
        vid, pic = view.crop(frame), view.crop(photo)
        if self.detector is not None:
            for d in self.detector(pic):
                if d.cls in LIVING_CLASSES and any(
                        d.box[0] < x + w and x < d.box[2] and d.box[1] < y + h and y < d.box[3]
                        for x, y, w, h in boxes):
                    return True, f"{d.name} at the spot in the camera photo"
        for x, y, w, h in boxes:
            x, y, w, h = max(0, x), max(0, y), max(2, w), max(2, h)
            if self.same(vid[y:y + h, x:x + w], pic[y:y + h, x:x + w]):
                return True, "the object is also in the camera photo"
        return False, "the camera photo shows nothing there: the video was broken"


def hide_password(url: str) -> str:
    """rtsp://user:password@host/... -> rtsp://user:***@host/... (for log messages)."""
    return re.sub(r"(://[^:/@]*:)[^@]*@", r"\1***@", url)


class BrokenFrames:
    """Spots a picture the decoder could only partly rebuild after lost Wi-Fi packets. The broken
    part turns flat white/gray or fills with a repeating gray pattern, and can stay so for minutes;
    DumpWatch twice took that for a large object in the zone (2026-12-04). The picture is cut into
    8x8 blocks and compared with the last good one: a block is broken when it had detail and now
    has none, or its shapes no longer match (correlation < 0.2). Blocks that got much darker are
    never counted (lights off, dusk); brightness changes keep the shapes, so sun, clouds, night
    mode and the floodlight pass. Garbage is always light, never darker."""
    FLAT, DETAIL = 2.0, 5.0    # block std (0-255 gray): below FLAT no detail, from DETAIL clear detail
    MATCH = 0.2                # shapes still match above this correlation
    MAX_BAD = 0.2              # broken when more than this share of blocks is broken (seen: 0.27-0.32)
    GREY, COLOUR = 4.0, 15.0   # infrared picture: median block colour below GREY; a block above COLOUR = garbage

    def __init__(self):
        self.ref = None

    @staticmethod
    def _blocks(frame):
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (192, 72), interpolation=cv2.INTER_AREA)
        return g.astype(np.float32).reshape(9, 8, 24, 8).transpose(0, 2, 1, 3).reshape(9, 24, 64)

    @classmethod
    def bad_share(cls, a, b):
        sa, sb, ma, mb = a.std(-1), b.std(-1), a.mean(-1), b.mean(-1)
        corr = ((a - ma[..., None]) * (b - mb[..., None])).mean(-1) / (sa * sb + 1e-6)
        lost = (sa < cls.FLAT) | ((sa >= cls.DETAIL) & (corr < cls.MATCH))
        return float(((sb >= cls.DETAIL) & lost & (ma > 0.6 * mb)).mean())

    @classmethod
    def colour_in_grey(cls, frame):
        """Infrared video is grey; lost data can leave bright purple/green blocks in it (2026-12-05 00:38,
        too small a share of the picture for the block check). Clean infrared: every block <= 2.3."""
        s = cv2.resize(frame, (192, 72), interpolation=cv2.INTER_AREA)
        ycc = cv2.cvtColor(s, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        c = (np.abs(ycc[..., 1] - 128) + np.abs(ycc[..., 2] - 128)).reshape(9, 8, 24, 8).mean(axis=(1, 3))
        return bool(np.median(c) < cls.GREY and c.max() > cls.COLOUR)

    def broken(self, frame):
        if self.colour_in_grey(frame):
            return True
        cur = self._blocks(frame)
        if self.ref is not None and self.bad_share(cur, self.ref) > self.MAX_BAD:
            return True
        self.ref = cur
        return False

    def accept_next(self):
        self.ref = None


class Source:
    """Reads a camera (RTSP/USB) in a background thread, or a video file frame by frame.
    Live, broken frames are never passed on. Two checks:
    1. The decoder (PyAV): when it reports lost video data, every frame is skipped until a keyframe
       (complete picture, every ~2 s) decodes without any complaint. Lost data shows as white areas,
       gray patterns or smears, whatever it looks like. Even keyframes can arrive broken.
    2. BrokenFrames, a picture check, as a backup for what the decoder does not report.
    The first seconds after each (re)connect are skipped. While the picture stays broken it
    reconnects. Only if the picture check finds no clean picture for GIVE_UP_S is the changed
    picture taken as the new normal (e.g. the camera was knocked), so a wrong reference can't stick."""
    SKIP_AFTER_CONNECT_S = 3.0
    BROKEN_RECONNECT_S = 5.0
    GIVE_UP_S = 90.0
    LOST_S = 60.0           # camera unreachable this long -> on_lost() (look for it at a new address)
    LOST_AGAIN_S = 120.0     # search again this often while it stays unreachable
    on_connected = None      # set by run(): called (in its own thread) after each connect
    on_lost = None           # set by run(): called when the camera stays unreachable

    def __init__(self, src, fps: float):
        self.src = int(src) if str(src).isdigit() else str(src)
        self.is_file = isinstance(self.src, str) and Path(self.src).is_file()
        self.fps = fps
        self.cap = None
        if self.is_file:
            self.cap = cv2.VideoCapture(self.src)
            self.file_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
            self.step = max(1, round(self.file_fps / fps))
            self.idx = 0
        else:
            self._frame = None
            self._stamp = 0.0
            self._lock = threading.Lock()
            self._check = BrokenFrames()
            self._bad_since = None
            threading.Thread(target=self._reader, daemon=True).start()

    def _connect(self):
        """Opens the camera. Returns an iterator of (frame, clean) for this connection; clean=False
        (frame None) means the decoder lost data and the picture may be broken."""
        if av is not None and isinstance(self.src, str) and "://" in self.src:
            c = av.open(self.src, timeout=10,
                        options={"rtsp_transport": "tcp", "timeout": "10000000", "tls_verify": "0"})
            return self._av_frames(c)
        cap = cv2.VideoCapture(self.src)
        if not cap.isOpened():
            raise OSError("camera did not open")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        def frames():
            try:
                while True:
                    ok, f = cap.read()
                    if not ok:
                        return
                    yield f, True
            finally:
                cap.release()
        return frames()

    @staticmethod
    def _av_frames(c):
        stream, waiting = c.streams.video[0], True      # trust nothing before the first clean keyframe
        try:
            with av.logging.Capture(local=False) as logs:
                for pkt in c.demux(stream):
                    try:
                        frames = pkt.decode()
                    except av.error.InvalidDataError:
                        frames, logs[:] = [], [(0, "decoder", "undecodable packet")]
                    trouble = any(not (name or "").startswith(("rtsp", "tcp", "tls")) for _, name, _ in logs)
                    logs.clear()
                    waiting = waiting or trouble
                    for f in frames:
                        if f.key_frame and not trouble:
                            waiting = False
                        yield (None, False) if waiting else (f.to_ndarray(format="bgr24"), True)
        finally:
            c.close()

    def _reader(self):
        backoff, failing_since, last_lost = 2, None, 0.0
        while True:
            try:
                frames = self._connect()
            except Exception as e:
                log.warning("Cannot open camera %s (%s), retrying in %ss", hide_password(str(self.src)),
                            e.__class__.__name__, backoff)
                now = time.time()
                failing_since = failing_since or now
                if self.on_lost and now - failing_since >= self.LOST_S and now - last_lost >= self.LOST_AGAIN_S:
                    last_lost = now
                    try:
                        self.on_lost()
                    except Exception as e2:
                        log.warning("Looking for the camera failed: %s", e2)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            log.info("Camera connected")
            backoff, failing_since = 2, None
            if self.on_connected:
                threading.Thread(target=self.on_connected, daemon=True).start()
            connected, last_note, skipped, why = time.time(), 0.0, collections.Counter(), "Camera stream dropped"
            try:
                for frame, clean in frames:
                    now = time.time()
                    if now - connected < self.SKIP_AFTER_CONNECT_S:
                        continue
                    bad = "data lost" if not clean else "looks broken" if self._check.broken(frame) else None
                    if bad:
                        skipped[bad] += 1
                        self._bad_since = self._bad_since or now
                        if now - last_note > 60:
                            log.warning("Skipped broken video frames (weak Wi-Fi?): %s",
                                        ", ".join(f"{n} {k}" for k, n in skipped.items()))
                            skipped, last_note = collections.Counter(), now
                        if not clean or now - self._bad_since < self.GIVE_UP_S:
                            if now - max(self._bad_since, connected + self.SKIP_AFTER_CONNECT_S) >= self.BROKEN_RECONNECT_S:
                                why = "Picture broken"
                                break
                            continue
                        log.warning("No clean picture for %ds: taking the changed picture as normal", self.GIVE_UP_S)
                        self._check.accept_next()
                        self._check.broken(frame)
                    self._bad_since = None
                    with self._lock:
                        self._frame, self._stamp = frame, now
            except Exception as e:
                why = f"Camera stream error ({e.__class__.__name__})"
            finally:
                frames.close()
            log.warning("%s, reconnecting", why)
            time.sleep(1)

    def read(self):
        """Returns (frame, t). frame is None at end of file or if no new frame yet."""
        if self.is_file:
            frame = None
            for _ in range(self.step):
                ok, f = self.cap.read()
                if not ok:
                    return None, None
                frame = f
                self.idx += 1
            return frame, self.idx / self.file_fps
        with self._lock:
            return (None if self._frame is None else self._frame.copy()), self._stamp

    def age(self):
        return 0 if self.is_file else time.time() - self._stamp


# ---------------------------------------------------------------- AI detector
class Detector:
    def __init__(self, d: dict):
        self.model = self._load(d)
        self.conf = d.get("confidence", 0.4)
        self.device = d.get("device")
        self.imgsz = d.get("image_size", 960)
        self.classes = sorted(set(VISITOR_CLASSES) | set(DUMP_CLASSES))

    @staticmethod
    def _load(d: dict):
        """The YOLO model, run by OpenVINO when detection.openvino is on: ~2.5x faster on a CPU
        (tested on the Ryzen PC, same detections). It is converted once, next to the .pt file,
        and PyTorch is used if OpenVINO is missing or the conversion fails."""
        from ultralytics import YOLO
        name = d.get("model", "yolo11n.pt")
        pt = BASE / name if (BASE / name).exists() else Path(name)
        if d.get("openvino") and pt.suffix == ".pt":
            ov_dir = pt.with_name(pt.stem + "_openvino_model")
            try:
                import openvino  # noqa: F401  (only to fail early if it is not installed)
                if not (ov_dir / "metadata.yaml").exists():
                    log.info("Converting %s for OpenVINO (one time, about a minute)...", pt.name)
                    YOLO(str(pt)).export(format="openvino", imgsz=d.get("image_size", 960),
                                         dynamic=True)
                model = YOLO(str(ov_dir), task="detect")
                log.info("AI model: %s (OpenVINO)", ov_dir.name)
                return model
            except Exception as e:
                log.warning("OpenVINO not used (%s); running %s with PyTorch (slower)", e, pt.name)
        log.info("AI model: %s (PyTorch)", pt.name)
        return YOLO(str(pt))

    def __call__(self, img):
        r = self.model.predict(img, conf=self.conf, classes=self.classes,
                               device=self.device, imgsz=self.imgsz, verbose=False)[0]
        return [Det(int(b.cls), tuple(b.xyxy[0].tolist()), float(b.conf)) for b in r.boxes]


class NoDetector:
    def __call__(self, img):
        return []


# ---------------------------------------------------------------- dumping logic
class Watcher:
    LIGHT_SHIFT = 10   # median change of the whole view vs the background (0-255) that means new lighting
    SETTLE_S = 4       # after new lighting, follow the picture until it has been steady this long
    SETTLE_MAX_S = 30  # ... but never longer (long broken video is handled by Source's reconnect)
    PHOTO_WAIT_S = 12  # after settling, dumping alerts wait this long for the camera photo that checks the
                       # new background (kept below 3 x persist_seconds, when leftovers are absorbed)
    PHOTO_MAX = 0.3    # photo differs from the background in more of the view than this: the light changed
                       # again meanwhile, don't repair from it
    PHOTO_TRIES = 3    # ... then try a fresh photo, this many in all (2026-12-09: 47 photos not used in a day)
    CONFIRM_EVERY_S = 900   # also check the background against a photo this often (and right at start), so a
                            # fresh confirmed copy exists for the light of the moment, not only after a settle
    AFTER_VISIT_S = 15      # a visitor gone this long and nothing new waiting to alert: photo for a fresh empty
                            # look (2026-12-17: the looks were 16-32 h old at night, as the floodlight comes on
                            # mostly when someone is there; half the light-change safety nets had none to use)
    CONFIRMED_MATCH = 0.85  # the spot looks like the photo-confirmed background in this share of it: nothing new
                            # is there, the background was broken (2026-12-09 evening: 7 of 7 alerts)

    def __init__(self, d: dict, shape, zone_pts):
        """zone_pts: polygon in pixels of the working image."""
        self.h, self.w = shape
        self.thr = d.get("diff_threshold", 30)
        self.persist_s = d.get("persist_seconds", 10)
        self.light_frac = d.get("lighting_change", 0.5)
        self.require_visitor = d.get("require_visitor", False)
        self.warn_after = d.get("warn_after_seconds", 0)
        # (being tested offline, off by default) while a moving vehicle is in view, spots that only got brighter
        # (its headlights/tail lights on wet ground) don't count up to an alert; they are judged once it has gone
        self.light_hold = d.get("vehicle_light_hold", False)
        self.last_moving_vehicle_t = -1e9
        pts = np.asarray(zone_pts, np.int32)
        self.zone = np.zeros((self.h, self.w), np.uint8)
        cv2.fillPoly(self.zone, [pts], 255)
        self.zone_pts = pts
        self.zone_px = max(1, cv2.countNonZero(self.zone))
        self.min_area = d.get("min_object_size", 0.01) * self.zone_px
        self.ref = None
        self.settle_until = -1e9
        self.settle_start = None
        self.use_photo = False     # run() turns this on when the camera photo is available
        self.needs_photo = False   # the background was just copied from video: check it against a photo
        self.hold_until = -1e9     # ... and hold dumping alerts until then
        self.photo_tries = 0
        self.confirmed = {}        # "colour"/"infrared" -> background right after a camera photo confirmed it
        self.confirmed_t = {}      # ... and when
        self.last_match = None     # last confirmed-background comparison, for the log
        self.next_confirm = None   # time of the next routine photo check
        self.routine = False       # the photo being fetched is a routine check
        self.visit_pending = False # a visitor came since the last after-visit photo
        self.last_seen_t = -1e9    # last time any person/vehicle was seen
        # Background pixels copied during a lighting settle while a visitor covered them: not known yet.
        # 2026-12-11 21:38: the floodlight came on as a tenant walked up, the settle copied the tenant into the
        # background, and the bare dumpster panel alerted once they stepped aside. Worse, an item carried in
        # during the switch would have been learned as normal. Filled in once the visitor steps off them.
        self.unknown = np.zeros((self.h, self.w), bool)
        self.prev_small = None
        self.persist = np.zeros((self.h, self.w), np.float32)
        self.changed = np.zeros((self.h, self.w), np.uint8)
        self.last_t = None
        self.last_visitor_t = -1e9
        self.presence_start = None
        self.presence_last = -1e9
        self.warned_now = False
        self.recent_boxes = []    # (box, t): people/vehicles stay "hidden" briefly after the AI loses them
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def box_in_zone(self, box) -> bool:
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, self.w), min(y2, self.h)
        if x2 <= x1 or y2 <= y1:
            return False
        foot = y2 - max(1, (y2 - y1) // 4)       # bottom quarter = where they stand
        return cv2.countNonZero(self.zone[foot:y2, x1:x2]) > 0

    def _occlusion(self):
        """Where people/vehicles are (or just were): their boxes plus a margin."""
        occ = np.zeros_like(self.zone)
        for box, _ in self.recent_boxes:
            x1, y1, x2, y2 = box
            pw, ph = (x2 - x1) * 0.2, (y2 - y1) * 0.1
            cv2.rectangle(occ, (int(x1 - pw), int(y1 - ph)), (int(x2 + pw), int(y2 + ph)), 255, -1)
        return occ

    def repair_with_photo(self, pic) -> float:
        """pic: the camera photo, cropped and blurred like the video. Where the background differs from
        it, the background came from broken video: take the photo's look there (never behind a visitor).
        Returns the share of the view repaired, or -1 if the photo was not used."""
        if self.ref is None or pic.shape != self.ref.shape:
            return -1.0
        diff = cv2.absdiff(pic, cv2.convertScaleAbs(self.ref))
        if diff.ndim == 3:
            diff = diff.max(axis=2)
        bad = np.where(diff > self.thr, 255, 0).astype(np.uint8)
        bad = cv2.morphologyEx(bad, cv2.MORPH_OPEN, self.kernel)
        bad = (cv2.dilate(bad, self.kernel, iterations=2) > 0) & (self._occlusion() == 0)
        share = float(bad.mean())
        if share > self.PHOTO_MAX:
            self.photo_failed()
            return -1.0
        bad &= ~self.unknown                       # where a visitor stood: filled in when they step off
        self.ref[bad] = pic[bad]
        self.persist[bad] = 0
        if not self.unknown.any():                 # a copy with a visitor in it would hide what they leave
            mode = self.light_mode(pic)
            old = self.confirmed_t.get(mode)
            if old is None or (self.last_t or 0) - old > 600:
                log.info("Empty look for %s light refreshed from the camera photo (%s)", mode,
                         "none before" if old is None else f"previous one {((self.last_t or 0) - old) / 3600:.1f} h old")
            self.confirmed[mode] = self.ref.copy()
            self.confirmed_t[mode] = self.last_t
        self.routine = False
        if not self.needs_photo:                   # (a newer settle still waits for its own photo)
            self.hold_until = -1e9
        return share

    def photo_failed(self):
        """The photo could not be used (none came, or the light changed again): ask for a fresh one,
        a few times, still holding alerts. After that, alerts go on as before."""
        if self.routine:                           # a routine check just skips this round
            self.routine = False
            return
        self.photo_tries += 1
        if self.photo_tries < self.PHOTO_TRIES and self.last_t is not None:
            self.needs_photo = True
            self.hold_until = max(self.hold_until, self.last_t + self.PHOTO_WAIT_S)
        elif not self.needs_photo:
            self.hold_until = -1e9

    @staticmethod
    def light_mode(img) -> str:
        """'infrared' (grey picture) or 'colour'. The two look too different to compare."""
        if img.ndim == 2:
            return "infrared"
        small = cv2.resize(img, (64, 32), interpolation=cv2.INTER_AREA)
        return "infrared" if np.median(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1]) < 12 else "colour"

    def matches_confirmed(self, img, mask) -> bool:
        """True if the picture at `mask` looks like the last background a camera photo confirmed (same
        light mode): then nothing new is there and the current background is what's wrong (garbage from
        broken video learned in since). A real item never looks like the empty ground it covers. No
        confirmed background, or the light has changed since: False, so the alert goes out as before.
        self.last_match: (share that matched, seconds since confirmed, mode) for the log; None if no copy."""
        mode = self.light_mode(img)
        conf = self.confirmed.get(mode)
        self.last_match = None
        if conf is None or conf.shape[:2] != mask.shape or not mask.any():
            return False
        diff = cv2.absdiff(img, cv2.convertScaleAbs(conf))
        if diff.ndim == 3:
            diff = diff.max(axis=2)
        share = float(np.mean(diff[mask] <= self.thr))
        age = (self.last_t or 0) - (self.confirmed_t.get(mode) or 0)
        self.last_match = (share, age, mode)
        return share >= self.CONFIRMED_MATCH

    def fill_unknown(self, img, occ):
        """Spots copied into the background during a lighting settle while a visitor stood there (self.unknown):
        once the visitor has stepped off one, give it the empty look from the last photo-confirmed background
        if that was taken in the same light as now, so anything left there differs from it and alerts as
        usual. Without such a copy, take the picture as it is then (an item put down right there during the
        light change is then missed, as before)."""
        free = self.unknown & (occ == 0)
        if not free.any():
            return
        self.unknown &= ~free
        self.persist[free] = 0
        conf = self.confirmed.get(self.light_mode(img))
        if conf is not None and conf.shape == self.ref.shape:
            seen = (self.zone > 0) & ~self.unknown & (occ == 0) & ~free   # the rest of the zone: same light?
            if seen.sum() > 0.2 * self.zone_px:
                diff = cv2.absdiff(img, cv2.convertScaleAbs(conf))
                if diff.ndim == 3:
                    diff = diff.max(axis=2)
                if np.median(diff[seen]) <= self.LIGHT_SHIFT:
                    self.ref[free] = conf[free]
                    return
        if (free & (self.zone > 0)).any():
            log.info("Where a visitor stood during the light change: no photo-confirmed look for this light, "
                     "taking the picture as it is")
        self.ref[free] = img[free]

    def confirmed_picture(self, img, blobs):
        """Side by side: the photo-confirmed background (left) and now (right), for checking a decision."""
        conf = self.confirmed.get(self.light_mode(img))
        if conf is None:
            return None
        sides = [cv2.convertScaleAbs(conf), img.copy()]
        for side in sides:
            for x, y, w, h in blobs:
                cv2.rectangle(side, (x, y), (x + w, y + h), (0, 0, 255), 2)
        for side, text in zip(sides, ("photo-confirmed", "now")):
            cv2.putText(side, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return np.hstack(sides)

    def reset_region(self, box, img):
        """A long-parked vehicle drove away: its empty spot is the new normal."""
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, self.w), min(y2, self.h)
        if self.ref is not None and x2 > x1 and y2 > y1:
            self.ref[y1:y2, x1:x2] = img[y1:y2, x1:x2]
            self.persist[y1:y2, x1:x2] = 0

    SAME_GROUND = 0.5  # texture match (-1..1) above which a change is a shadow, not an object (2026-12-05:
                       # pickup's shadow leaving 0.73, pasted items <= 0.07)

    def same_ground(self, img, mask) -> float:
        """How much the ground's texture (asphalt grain, stains, lines) at `mask` is still the same as
        in the background. A shadow or light change keeps it (high); an object covers it (near 0)."""
        def grad(x):
            g = x if x.ndim == 2 else cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
            g = cv2.GaussianBlur(g.astype(np.float32), (7, 7), 0)
            return np.concatenate([cv2.Sobel(g, cv2.CV_32F, 1, 0)[mask], cv2.Sobel(g, cv2.CV_32F, 0, 1)[mask]])
        a, b = grad(img), grad(cv2.convertScaleAbs(self.ref))
        a, b = a - a.mean(), b - b.mean()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))

    def why_picture(self, img, blobs, scores):
        """Side by side: the background DumpWatch compared against (left) and the picture now (right),
        new objects boxed with their texture score. Shows at a glance why it alerted (2026-12-05: a dog
        and headlight glare had been learned into the background; finding that took hours of replays)."""
        sides = [cv2.convertScaleAbs(self.ref), img.copy()]
        for side in sides:
            if side.ndim == 2:
                continue
            cv2.polylines(side, [self.zone_pts], True, (0, 255, 255), 1)
            for (x, y, w, h), sc in zip(blobs, scores):
                cv2.rectangle(side, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(side, f"{sc:.2f}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        for side, text in zip(sides, ("normal (background)", "now")):
            cv2.putText(side, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return np.hstack(sides)

    def update(self, gray, dets, t) -> list:
        dt_ = 0.0 if self.last_t is None else float(np.clip(t - self.last_t, 0, 1.0))
        self.last_t = t
        events = []
        if self.ref is None:
            self.ref = gray.astype(np.float32)
            return events

        # People/vehicles hide what's behind them: don't judge those pixels
        # (kept for 2 s after the AI last saw them, because it misses frames)
        visitors = [d for d in dets if d.cls in VISITOR_CLASSES]
        self.recent_boxes = [(b, s) for b, s in self.recent_boxes if t - s <= 2.0]
        self.recent_boxes += [(d.box, t) for d in visitors]
        occ = self._occlusion()

        # The whole picture differs from the background: the camera switched colour <-> infrared, its
        # floodlight went on/off, or dusk. Lighting, not dumping: follow the picture while it settles.
        small = [cv2.resize(x, (48, 32), interpolation=cv2.INTER_AREA).astype(np.float32) for x in (gray, self.ref)]
        prev, self.prev_small = self.prev_small, small[0]
        if np.median(np.abs(small[0] - small[1])) > self.LIGHT_SHIFT:
            if t >= self.settle_until:
                log.info("Whole picture changed (lighting), refreshing background")
            self.settle_until = t + self.SETTLE_S
        if t < self.settle_until:
            # Still jumping from frame to frame (broken-video bursts, 2026-12-06 14:59: two bursts 4 s apart,
            # the second one became the background): keep following until the picture holds still.
            if self.settle_start is None:
                self.settle_start = t
            calm = np.ones((32, 48), bool)          # people/vehicles moving don't count as jumpy
            for d in dets:
                if d.cls in VISITOR_CLASSES:
                    x1, y1, x2, y2 = d.box
                    calm[int(y1 * 32 / self.h):int(np.ceil(y2 * 32 / self.h)),
                         int(x1 * 48 / self.w):int(np.ceil(x2 * 48 / self.w))] = False
            jumpy = prev is not None and np.mean((np.abs(small[0] - prev).max(axis=-1) if small[0].ndim == 3
                                                  else np.abs(small[0] - prev))[calm] > 30) > 0.05
            if jumpy and t - self.settle_start < self.SETTLE_MAX_S:
                self.settle_until = t + self.SETTLE_S
            self.ref = gray.astype(np.float32)
            self.persist[:] = 0
            self.unknown |= occ > 0                 # copied with a visitor in front: not the empty look
            return events
        if self.settle_start is not None and self.use_photo:
            # The picture just settled and the background is a video frame, which on weak Wi-Fi can be
            # partly broken without anything noticing (2026-12-09: 11 false alarms in one night, colourful
            # garbage in the background). A camera photo is always whole: check the background against it.
            self.needs_photo, self.hold_until, self.photo_tries, self.routine = True, t + self.PHOTO_WAIT_S, 0, False
        self.settle_start = None

        self.fill_unknown(gray, occ)
        in_zone = [d for d in visitors if self.box_in_zone(d.box)]
        if in_zone:
            self.last_visitor_t = t
        if visitors:
            self.last_seen_t = t
            self.visit_pending = True
        if any(d.cls in VEHICLE_CLASSES for d in visitors):
            self.last_moving_vehicle_t = t
        if (self.use_photo and not self.needs_photo and t - self.last_seen_t > 60
                and (self.next_confirm is None or t >= self.next_confirm)):
            # Routine check (nobody around for a minute, so nothing just dropped can be taken into the
            # background): no alerts held, no retries if it fails.
            self.needs_photo, self.routine = True, True
            self.next_confirm = t + self.CONFIRM_EVERY_S
        elif (self.use_photo and self.visit_pending and not self.needs_photo and t >= self.hold_until
              and t - self.last_seen_t >= self.AFTER_VISIT_S and not self.unknown.any()
              and np.count_nonzero((self.persist > 0) & (self.zone > 0)) < self.min_area):
            # The visitor has gone and nothing new is waiting to alert (an item left would be changing
            # pixels until it alerts and is learned): photo for a fresh empty look in the light of now.
            self.needs_photo, self.routine, self.visit_pending = True, True, False

        # Colour difference (largest of B, G, R) so a red chair on grey asphalt still stands out
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self.ref))
        if diff.ndim == 3:
            diff = diff.max(axis=2)
        changed = np.where(diff > self.thr, 255, 0).astype(np.uint8)
        changed = cv2.bitwise_and(changed, self.zone)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, self.kernel)
        changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        visible = cv2.bitwise_and(changed, cv2.bitwise_not(occ))
        self.changed = visible

        # Sudden big change with nobody around = lights/sun/rain, not dumping
        if cv2.countNonZero(visible) / self.zone_px > self.light_frac and not in_zone:
            log.info("Large lighting change, refreshing background")
            self.ref = gray.astype(np.float32)
            self.persist[:] = 0
            self.unknown |= occ > 0
            self.settle_until = t + self.SETTLE_S
            return events

        ch, oc = visible > 0, occ > 0
        if self.light_hold and t - self.last_moving_vehicle_t < 5:
            up = cv2.subtract(gray, cv2.convertScaleAbs(self.ref))       # only where it got brighter
            brighter = (up.max(axis=2) if up.ndim == 3 else up) > self.thr
            self.persist[ch & ~brighter] += dt_                           # brighter spots wait, keep their count
        else:
            self.persist[ch] += dt_
        self.persist[~ch & ~oc] = 0                # flicker resets; hidden pixels keep their count

        if t < self.hold_until:                    # waiting for the photo that checks the background
            return events
        stable = np.where(self.persist >= self.persist_s, 255, 0).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(stable)
        blobs, scores = [], []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < self.min_area:
                continue
            box = tuple(int(v) for v in stats[i, :4])
            score = self.same_ground(gray, lab == i)
            if score < self.SAME_GROUND and self.matches_confirmed(gray, lab == i):
                # The spot looks like the photo-confirmed background: the background was broken, not the
                # picture now. Repair it there, no alert.
                log.info(f"Background was broken video at {box}: the picture matches the photo-confirmed "
                         "background, no alert")
                fix = cv2.dilate((lab == i).astype(np.uint8) * 255, self.kernel, iterations=2) > 0
                self.ref[fix] = gray[fix]
                self.persist[fix] = 0
                continue
            if score < self.SAME_GROUND:
                m = self.last_match
                log.info("Photo-confirmed background check at %s: %s", box,
                         "no copy for this light" if m is None else
                         f"{m[0]:.0%} of the spot matches (needs {self.CONFIRMED_MATCH:.0%}), "
                         f"{m[2]} copy from {m[1]:.0f} s ago")
            scores.append(score)
            if score >= self.SAME_GROUND:
                # The ground's own texture is still there, only brighter/darker: a shadow came or went.
                # Learn the whole changed patch around it (not just this box: a straight cut would
                # leave a fake edge that alarms next).
                log.info(f"Shadow or light, not an object (same ground {score:.2f}) at {box}")
                m = np.zeros_like(visible)
                m[lab == i] = 255
                patch = cv2.dilate(m, self.kernel, iterations=4)
                _, clab = cv2.connectedComponents(visible)
                touched = np.unique(clab[(patch > 0) & (visible > 0)])
                patch[np.isin(clab, touched[touched > 0])] = 255
                patch = (cv2.dilate(patch, self.kernel, iterations=2) > 0) & ~oc   # never behind a visitor
                self.ref[patch] = gray[patch]
                self.persist[patch] = 0
            else:
                blobs.append(box)
        if blobs:
            recent = t - self.last_visitor_t < 300
            if recent or not self.require_visitor:
                labels = sorted({d.name for d in dets if d.cls in DUMP_CLASSES
                                 and any(_overlap(d.box, b) > 0.4 for b in blobs)})
                events.append(Event("dumping", blobs, labels, recent,
                                    self.why_picture(gray, blobs, [s for s in scores if s < self.SAME_GROUND]),
                                    self.confirmed_picture(gray, blobs)))
            for x, y, w, h in blobs:              # learn it as the new normal: no repeat alarms
                self.ref[y:y + h, x:x + w] = gray[y:y + h, x:x + w]
                self.persist[y:y + h, x:x + w] = 0

        stale = self.persist >= 3 * self.persist_s  # small leftovers: absorb quietly
        if stale.any():
            self.ref[stale] = gray[stale]
            self.persist[stale] = 0

        # Slowly follow daylight changes, only while nobody is around
        if not in_zone and t - self.last_visitor_t > 3:
            cv2.accumulateWeighted(gray.astype(np.float32), self.ref, 0.02,
                                   mask=cv2.bitwise_not(cv2.bitwise_or(changed, occ)))

        # Optional early warning: someone has been in the zone continuously (gaps < 5 s allowed)
        if self.warn_after > 0:
            if in_zone:
                if self.presence_start is None or t - self.presence_last > 5:
                    self.presence_start, self.warned_now = t, False
                self.presence_last = t
                if t - self.presence_start >= self.warn_after and not self.warned_now:
                    self.warned_now = True
                    events.append(Event("warning", [_xywh(d.box) for d in in_zone],
                                        sorted({d.name for d in in_zone})))
        return events


class Fixtures:
    """Things the AI keeps seeing in the same place (the dumpster, bins, parked cars)
    are scenery, not visitors. People and animals are never treated as scenery.

    A parked vehicle's door, trunk or tailgate opening makes its box grow. The part it grew by is
    returned as a vehicle detection, so it is hidden like any vehicle and the open door is not taken
    for a dumped object (2026-12-05 false alarm: the tenant's pickup beside the dumpster). Not for
    things on the dumpster (dumpster or bins misread as "truck"): something dumped against them can
    widen their box too, and must still alert."""

    GROW = 0.1          # box wider/taller than its parked shape by this share = door/trunk open
    FORGET_S = 60       # a detection not seen for this long is forgotten. Was 5 s for non-scenery: then something
                        # the AI sees only now and then (2026-12-17: the blue bins read as "truck" for a second every
                        # few seconds) came back as new every time and counted as a visitor for hours, so the
                        # "dumpster out of place" alert (needs 2 min with nobody around) never went out and the
                        # routine photo check never ran. Kept longer, it becomes scenery after fixture_seconds.

    def __init__(self, d: dict, protect=None):
        """protect: uint8 mask (working image) of the dumpster; fixtures touching it never 'grow'."""
        self.after = d.get("fixture_seconds", 30)
        self.startup = d.get("startup_seconds", 5)
        self.parked = d.get("parked_vehicle_seconds", 600)
        self.protect = protect
        self.tracks = []   # dict(box, cls, first, last, fixture_since, home, may_grow)
        self.t0 = None

    def _may_grow(self, tr) -> bool:
        if tr["cls"] not in VEHICLE_CLASSES:
            return False
        if self.protect is None:
            return True
        h, w = self.protect.shape
        x1, y1, x2, y2 = [int(v) for v in tr["home"]]
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
        return x2 <= x1 or y2 <= y1 or cv2.countNonZero(self.protect[y1:y2, x1:x2]) == 0

    def _growth(self, d, home):
        """Parts of box d outside the parked shape `home`, as vehicle detections (one per side)."""
        x1, y1, x2, y2 = d.box
        hx1, hy1, hx2, hy2 = home
        gw, gh = self.GROW * (hx2 - hx1), self.GROW * (hy2 - hy1)
        parts = []
        if x2 > hx2 + gw:
            parts.append((hx2, y1, x2, y2))
        if x1 < hx1 - gw:
            parts.append((x1, y1, hx1, y2))
        if y2 > hy2 + gh:
            parts.append((x1, hy2, x2, y2))
        if y1 < hy1 - gh:
            parts.append((x1, y1, x2, hy1))
        return [Det(7, p, d.conf) for p in parts]

    def filter(self, dets, t):
        """Returns (active detections, boxes of long-parked things that just left)."""
        if self.t0 is None:
            self.t0 = t
        active, matched = [], set()
        for d in dets:
            if d.cls in LIVING_CLASSES:
                active.append(d)
                continue
            # A box that contains a parked vehicle's parked shape is that vehicle (perhaps with its door
            # open). Checked first: the AI sometimes also has a short-lived duplicate (e.g. "bus") of it.
            best, score = None, 0.8
            for i, tr in enumerate(self.tracks):
                if i not in matched and tr["may_grow"]:
                    s = _contains(d.box, tr["home"])
                    if s > score:
                        best, score = i, s
            if best is None:
                score = 0.5
                for i, tr in enumerate(self.tracks):
                    s = _iou(d.box, tr["box"])
                    if s > score and i not in matched:
                        best, score = i, s
            if best is None:
                self.tracks.append(dict(box=d.box, cls=d.cls, first=t, last=t, fixture_since=None,
                                        home=None, may_grow=False))
                best = len(self.tracks) - 1
            tr = self.tracks[best]
            matched.add(best)
            tr["last"] = t
            if tr["fixture_since"] is not None and tr["may_grow"]:
                grown = self._growth(d, tr["home"])
                active += grown
                if grown:
                    continue     # keep its parked shape and box while the door is open
            tr["box"] = tuple(0.8 * a + 0.2 * b for a, b in zip(tr["box"], d.box))
            if tr["fixture_since"] is None and (
                    t - tr["first"] >= self.after or
                    (tr["first"] - self.t0 <= 1.0 and t - self.t0 >= self.startup)):
                tr["fixture_since"] = t
                tr["home"] = tr["box"]
                tr["may_grow"] = self._may_grow(tr)
            if tr["fixture_since"] is None:
                active.append(d)
        left, keep = [], []
        for tr in self.tracks:
            gone = t - tr["last"] > 5
            if gone and tr["fixture_since"] is not None and t - tr["first"] >= self.parked:
                left.append(tr["box"])
            if not gone or t - tr["last"] < self.FORGET_S:
                keep.append(tr)      # survive AI misses, so a thing seen on and off is the same thing
        self.tracks = keep
        return active, left


def _contains(big, small) -> float:
    """Share of box `small` that lies inside box `big`."""
    ix = max(0.0, min(big[2], small[2]) - max(big[0], small[0]))
    iy = max(0.0, min(big[3], small[3]) - max(big[1], small[1]))
    area = max(1e-6, (small[2] - small[0]) * (small[3] - small[1]))
    return ix * iy / area


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _share_in_polygons(box, polys):
    """Share of box (x1, y1, x2, y2) covered by any of the polygons (full-frame px)."""
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [(np.asarray(p) - [x1, y1]).astype(np.int32)], 1)
    return cv2.countNonZero(m) / (w * h)


def _xywh(box):
    x1, y1, x2, y2 = [int(v) for v in box]
    return (x1, y1, x2 - x1, y2 - y1)


def _overlap(box, blob):
    """Share of the AI box that lies inside the changed blob (0-1)."""
    x1, y1, x2, y2 = box
    bx, by, bw, bh = blob
    iw = max(0.0, min(x2, bx + bw) - max(x1, bx))
    ih = max(0.0, min(y2, by + bh) - max(y1, by))
    return iw * ih / max(1.0, (x2 - x1) * (y2 - y1))


# ---------------------------------------------------------------- recording
def load_dumpster_polygon(path: Path):
    d = json.loads(path.read_text())
    if "polygon" in d:
        return d["polygon"]
    x0, y0, x1, y1 = d["box"]                       # older rectangle format
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class DumpsterCheck:
    """Is the dumpster where it belongs? (garbage trucks move it and leave it out of place)

    --setup-dumpster stores its outline (a polygon, since the camera sees it at an angle)
    and what it looks like; only pixels inside the outline are compared. Every few seconds the area
    around that box is searched for the same shape (edge pattern, so it copes with
    sun and shade). Results: "in_place", "moved" (found, but shifted) or "missing"
    (not found: taken away or blocked). Day colour and night infrared look different, so
    one reference picture is kept for each; a missing one is learned the first time the
    scene is quiet in that light."""

    WORK_W = 1536                      # the full frame is shrunk to this width for the check

    def __init__(self, d: dict, folder: Path):
        self.enabled = bool(d.get("enabled", True))
        self.folder = folder
        self.every = float(d.get("check_seconds", 2))
        self.threshold = float(d.get("match_threshold", 0.45))
        self.tolerance = float(d.get("move_tolerance", 0.15))
        self.margin = float(d.get("search_margin", 1.0))
        self.poly = None
        self.refs = {}
        f = folder / "dumpster.json"
        if self.enabled and f.exists():
            self.poly = load_dumpster_polygon(f)                 # [[x, y], ...] as fractions
            for ref_file in sorted(folder.glob("dumpster_ref_*.png")):     # day, night, and any extra looks
                r = cv2.imread(str(ref_file), cv2.IMREAD_GRAYSCALE)
                if r is not None:
                    self.refs[ref_file.stem[len("dumpster_ref_"):]] = r
        self.active = self.enabled and self.poly is not None
        self.last_check = -1e9
        self.status, self.score, self.found = "in_place", 1.0, None
        self.offset, self.shift = (0.0, 0.0), 0.0       # where it was found vs its home, full-frame px
        self.spots = {}                                  # recent positions (offset px) -> last seen t
        self.quiet_since = None

    @staticmethod
    def _edges(gray):
        g = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        return cv2.magnitude(gx, gy)

    @staticmethod
    def light_mode(frame) -> str:
        small = cv2.resize(frame, (160, 60))
        sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].mean()
        return "night" if sat < 12 else "day"          # infrared night video is grey

    def _work(self, frame):
        s = self.WORK_W / frame.shape[1]
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        pts = (np.array(self.poly) * [W, H]).astype(np.int32)
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0) + 1
        return gray, s, (int(x0), int(y0), int(x1), int(y1))

    def save_reference(self, frame, mode=None):
        gray, _, (x0, y0, x1, y1) = self._work(frame)
        mode = mode or self.light_mode(frame)
        self.refs[mode] = gray[y0:y1, x0:x1].copy()
        cv2.imwrite(str(self.folder / f"dumpster_ref_{mode}.png"), self.refs[mode])
        return mode

    def update(self, frame, t, quiet: bool):
        """quiet: no person or vehicle seen lately. Returns the status (checked every few s)."""
        if not self.active or t - self.last_check < self.every:
            return self.status
        self.last_check = t
        mode = self.light_mode(frame)
        if mode not in self.refs:
            # first time in this light: learn the look once the scene has been quiet a while
            self.quiet_since = (self.quiet_since or t) if quiet else None
            if self.quiet_since is not None and t - self.quiet_since > 120:
                self.save_reference(frame, mode)
                log.info("Learned what the dumpster looks like in %s light", mode)
            return self.status
        res = self.assess(frame)
        if res is None:
            return self.status
        self._apply(res, t)
        return self.status

    def assess(self, frame):
        """Looks for the dumpster in one picture without changing anything. Returns None (no stored
        look to compare with) or dict(status, score, offset, shift)."""
        if self.light_mode(frame) not in self.refs:     # no stored look for this light: can't judge
            return None
        gray, s, (x0, y0, x1, y1) = self._work(frame)
        H, W = gray.shape
        bw, bh = x1 - x0, y1 - y0
        sx0, sy0 = max(0, int(x0 - bw * self.margin)), max(0, int(y0 - bh * self.margin))
        sx1, sy1 = min(W, int(x1 + bw * self.margin)), min(H, int(y1 + bh * self.margin))
        area = gray[sy0:sy1, sx0:sx1]
        pts = (np.array(self.poly) * [W, H]).astype(np.int32) - [x0, y0]
        edges = self._edges(area)
        # Compare with every stored look (day, infrared, colour at night, lid open...): the best one counts
        best, bx, by = -1.0, 0, 0
        for ref in self.refs.values():
            if area.shape[0] < ref.shape[0] or area.shape[1] < ref.shape[1]:
                continue
            mask = np.zeros(ref.shape, np.uint8)
            cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
            res = cv2.matchTemplate(edges, self._edges(ref), cv2.TM_CCOEFF_NORMED, mask=mask.astype(np.float32))
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, b, _, loc = cv2.minMaxLoc(res)
            if b > best:
                best, (bx, by) = b, loc
        if best < -0.5:
            return None
        fx, fy = bx + sx0, by + sy0
        shift = float(np.hypot(fx - x0, fy - y0) / max(bw, 1))
        if best < self.threshold:
            return {"status": "missing", "score": float(best), "offset": None, "shift": shift}
        return {"status": "in_place" if shift <= self.tolerance else "moved", "score": float(best),
                "offset": ((fx - x0) / s, (fy - y0) / s), "shift": shift}

    def _apply(self, res, t):
        self.score, self.shift, self.status = res["score"], res["shift"], res["status"]
        if res["offset"] is None:
            self.found = None
        else:
            self.offset, self.found = res["offset"], True
            key = (round(self.offset[0] / 20) * 20, round(self.offset[1] / 20) * 20)
            self.spots[key] = t                   # every spot it stood in, and when

    def width_px(self, shape) -> float:
        p = self.home_poly(shape)
        return float(p[:, 0].max() - p[:, 0].min())

    def reset(self):
        """After the home position changed: start fresh as "in place"."""
        self.status, self.score, self.found = "in_place", 1.0, None
        self.offset, self.shift = (0.0, 0.0), 0.0
        self.spots = {}
        self.last_check = -1e9

    def home_poly(self, shape):
        H, W = shape[:2]
        return (np.array(self.poly) * [W, H]).astype(np.int32)

    def found_poly(self, shape):
        if not self.found:
            return None
        return (self.home_poly(shape) + np.array(self.offset)).astype(np.int32)

    def outlines(self, shape, t=None, window=None):
        """Home outline, where it is now, and (with t, window) every spot it stood in
        during the last `window` seconds: a spot it just left also changes. Full-frame px."""
        home = self.home_poly(shape)
        out = [home]
        f = self.found_poly(shape)
        if f is not None:
            out.append(f)
        if t is not None and window:
            self.spots = {k: v for k, v in self.spots.items() if t - v <= window}
            out += [(home + np.array(k)).astype(np.int32) for k in self.spots]
        return out

    def describe(self) -> str:
        if self.status == "missing":
            return "The dumpster is not at its spot (moved away, or something is blocking the view)."
        return f"The dumpster is out of place (shifted about {self.shift:.0%} of its width)."

    def draw(self, out):
        if not self.active:
            return out
        home = self.home_poly(out.shape)
        ok = self.status == "in_place"
        color = (0, 200, 0) if ok else (0, 140, 255)
        cv2.polylines(out, [home], True, color, 3)
        x0, y0 = home.min(0)
        cv2.putText(out, f"dumpster home: {self.status} ({self.score:.2f})", (int(x0), max(25, int(y0) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        f = self.found_poly(out.shape)
        if f is not None and not ok:
            cv2.polylines(out, [f], True, (255, 0, 255), 3)
            fx0, fy0 = f.min(0)
            cv2.putText(out, "dumpster now", (int(fx0), max(25, int(fy0) - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 0, 255), 2)
        return out


class DumpsterAlerts:
    """Turns DumpsterCheck results into mild alerts, and says when a dumping blob is really
    just the dumpster having moved."""

    def __init__(self, d: dict):
        self.after = 60 * float(d.get("misplaced_minutes", 10))
        self.quiet_s = float(d.get("quiet_seconds", 120))
        self.back_s = 60.0
        self.ignore_after_s = 60 * float(d.get("ignore_dumping_minutes", 15))
        self.bad_since = None
        self.good_since = None
        self.alerted = False
        self.last_moved = -1e9

    def update(self, status, t, last_visitor_t):
        """Returns "misplaced", "back" or None."""
        if status == "moved":                  # found elsewhere: we know it was moved
            self.last_moved = t
        if status != "in_place":
            self.good_since = None
            self.bad_since = self.bad_since or t
            quiet = t - last_visitor_t > self.quiet_s
            if not self.alerted and t - self.bad_since >= self.after and quiet:
                self.alerted = True
                return "misplaced"
        else:
            self.bad_since = None
            self.good_since = self.good_since or t
            if self.alerted and t - self.good_since >= self.back_s:
                self.alerted = False
                return "back"
        return None

    def reset(self):
        self.bad_since = self.good_since = None
        self.alerted = False

    def recently_moved(self, t) -> bool:
        """Only when it was positively found somewhere else. "missing" could also be an
        item dumped right in front of it, and that must still raise the alarm."""
        return t - self.last_moved < self.ignore_after_s


class Recorder:
    """Keeps the last few seconds in memory; on an event writes before+after to an MP4.

    Clips are shrunk to max_width and encoded as H.264 by a bundled ffmpeg
    (imageio-ffmpeg): about 10 MB a minute at 2560 wide. OpenCV's own writer is only a
    fallback: on the Mac it cannot do H.264 above 4096 wide and fell back to MPEG-4,
    which made 200+ MB clips and damaged frames. Every saved clip is read back and checked.
    The clip is written to a hidden .<name>.mp4 and only appears under its own name when complete
    (the dashboard plays it), with its timing set to the real time it covers: the PC slows down
    while handling an alert, so frames written at the 'before' rate played ~13% fast (2026-12-24)."""

    def __init__(self, rec: dict, fps: float, folder: Path, on_problem=None):
        self.fps = fps                  # the rate asked for; the PC may manage less
        self.clip_fps = fps             # the rate frames really arrived at (set per clip)
        self.pre_s = float(rec.get("pre_seconds", 15))
        self.pre = collections.deque(maxlen=max(1, int(self.pre_s * fps) + 1))   # (t, jpeg)
        self.post_s = rec.get("post_seconds", 45)
        self.max_width = int(rec.get("max_width", 2560))
        self.crf = int(rec.get("quality_crf", 26))
        self.warn_mb = float(rec.get("warn_mb", 50))
        self.keep_days = rec.get("keep_days")
        self.folder = folder
        self.on_problem = on_problem or (lambda msg: None)
        self.size = None            # (w, h) of saved clips, set from the first frame
        self.writer = None          # ("ffmpeg", Popen) or ("cv2", VideoWriter)
        self.stop_t = 0.0
        self.path = None            # the finished clip's name
        self.tmp = None             # where it is written until complete
        self.n_written = 0
        self.t_first = self.t_last = None   # camera times of the first and last written frame
        self.cleanup()
        # Shrinking + JPEG (or clip writing) takes ~0.1 s a frame on the PC: done on a thread
        # of its own so the watch loop does not wait for it. Small queue: if the thread falls
        # behind, add() waits instead of piling up full-size frames in memory.
        self._q = queue.Queue(maxsize=2)
        threading.Thread(target=self._work, name="recorder", daemon=True).start()

    def _work(self):
        while True:
            frame, t = self._q.get()
            try:
                self._add_now(frame, t)
            except Exception:
                log.exception("Recorder could not take a frame")
            finally:
                self._q.task_done()

    def _drain(self):
        """Wait until every queued frame is handled (before reading or changing the buffer)."""
        self._q.join()

    @property
    def recording(self) -> bool:
        """A clip is being written."""
        self._drain()
        return self.writer is not None

    def _shrink(self, frame):
        if self.size is None:
            h, w = frame.shape[:2]
            if w > self.max_width:
                w, h = self.max_width, round(h * self.max_width / w / 2) * 2
            self.size = (w - w % 2, h - h % 2)
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return frame

    def add(self, frame, t):
        """Hand a frame to the recorder thread. The caller must not change the frame afterwards."""
        self._q.put((frame, t))

    def _add_now(self, frame, t):
        small = self._shrink(frame)
        if self.writer is not None:
            self._write(small)
            self.t_last = t
            if t >= self.stop_t:
                self._finish()
        else:
            self.pre.append((t, cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]))
            while t - self.pre[0][0] > self.pre_s:
                self.pre.popleft()

    def recent(self):
        """The "before" frames as [(t, jpeg), ...], e.g. for a quick phone clip of the drop.
        Empty while a clip is being written (its frames go straight to the file)."""
        self._drain()
        return list(self.pre)

    @staticmethod
    def measured_fps(frames, wanted: float) -> float:
        """Frames per second they really arrived at (the PC can be slower than process_fps),
        so a clip plays at real speed instead of fast-forwarded."""
        if len(frames) >= 2 and frames[-1][0] > frames[0][0]:
            return float(np.clip((len(frames) - 1) / (frames[-1][0] - frames[0][0]), 0.5, wanted))
        return wanted

    def _open(self, path: Path):
        w, h = self.size
        try:
            import subprocess
            import imageio_ffmpeg
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{self.clip_fps:.3f}",
                   "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(self.crf),
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
            return "ffmpeg", subprocess.Popen(cmd, stdin=subprocess.PIPE)
        except Exception as e:
            log.warning("ffmpeg not available (%s); using OpenCV's video writer", e)
        for codec in ("avc1", "mp4v"):
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), self.clip_fps, (w, h))
            if vw.isOpened():
                if codec != "avc1":
                    log.warning("Clips use MPEG-4 (large files). pip install imageio-ffmpeg")
                return "cv2", vw
        raise RuntimeError("no video writer could be opened")

    def _write(self, frame):
        kind, w = self.writer
        try:
            if kind == "ffmpeg":
                w.stdin.write(frame.tobytes())
            else:
                w.write(frame)
            self.n_written += 1
        except Exception as e:
            log.error("Writing clip %s failed: %s", self.path, e)
            self.writer = None
            self.on_problem(f"Video clip {self.path.name} could not be written: {e}")

    def start(self, name: str, t: float, shape) -> Path:
        self._drain()                   # the recorder thread is idle from here until the next add()
        self.stop_t = max(self.stop_t, t + self.post_s)
        if self.writer is not None:
            return self.path
        self.path = self.folder / f"{name}.mp4"
        self.tmp = self.folder / f".{name}.mp4"
        if self.size is None:
            self._shrink(np.zeros(shape, np.uint8))
        self.clip_fps = self.measured_fps(list(self.pre), self.fps)
        try:
            self.writer = self._open(self.tmp)
        except Exception as e:
            log.error("Cannot record clip: %s", e)
            self.on_problem(f"Video clip could not be started: {e}")
            return self.path
        self.n_written = 0
        self.t_first = self.pre[0][0] if self.pre else t
        self.t_last = self.pre[-1][0] if self.pre else t
        for _, buf in self.pre:
            self._write(cv2.imdecode(buf, cv2.IMREAD_COLOR))
        self.pre.clear()
        return self.path

    def _finish(self):
        kind, w = self.writer
        self.writer = None
        if kind == "ffmpeg":
            try:
                w.stdin.close()
                w.wait(timeout=60)
            except Exception as e:
                log.error("ffmpeg did not finish: %s", e)
        else:
            w.release()
        n, span = self.n_written, (self.t_last or 0) - (self.t_first or 0)
        real_fps = (n - 1) / span if n >= 2 and span > 0 else self.clip_fps
        threading.Thread(target=self._verify, args=(self.tmp, self.path, n, self.clip_fps, real_fps),
                         daemon=True).start()

    @staticmethod
    def _publish(tmp: Path, path: Path, fps: float, real_fps: float) -> float:
        """Move the finished clip to its own name; if frames really came slower or faster than
        the rate it was written at, rewrite its timing (no re-encoding) so it plays at real speed.
        Returns the clip's frame rate."""
        if tmp.exists() and abs(real_fps / fps - 1) > 0.03:
            try:
                import subprocess
                import imageio_ffmpeg
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                                "-itsscale", f"{fps / real_fps:.5f}", "-i", str(tmp), "-c", "copy",
                                "-movflags", "+faststart", str(path)], check=True, timeout=120)
                tmp.unlink()
                return real_fps
            except Exception as e:
                log.warning("Could not set the real speed of clip %s: %s", path.name, e)
        if tmp.exists():
            tmp.replace(path)
        return fps

    def _verify(self, tmp: Path, path: Path, expected: int, fps: float, real_fps: float):
        """Publish the clip, then read it back: is it there, playable, complete, and not huge?"""
        fps = self._publish(tmp, path, fps, real_fps)
        mb = path.stat().st_size / 1e6 if path.exists() else 0
        cap = cv2.VideoCapture(str(path))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        readable = cap.isOpened() and cap.read()[0]
        cap.release()
        if not readable or frames < 0.9 * expected:
            msg = f"Video clip {path.name} is damaged or incomplete ({frames}/{expected} frames)."
            log.error(msg)
            self.on_problem(msg)
            return
        log.info("Saved clip %s (%.1f MB, %d frames, %.0f s at %.1f fps)", path.name, mb, frames,
                 frames / fps, fps)
        if mb > self.warn_mb:
            log.warning("Clip %s is %.0f MB, larger than warn_mb=%.0f", path.name, mb, self.warn_mb)

    def cleanup(self):
        """Delete snapshots and clips older than keep_days (events.csv is kept)."""
        if not self.keep_days:
            return
        cutoff = time.time() - float(self.keep_days) * 86400
        old = [f for f in self.folder.glob("*") if f.suffix in (".jpg", ".mp4") and f.stat().st_mtime < cutoff]
        for f in old:
            f.unlink()
        if old:
            log.info("Deleted %d event files older than %s days", len(old), self.keep_days)

    def close(self):
        self._drain()
        if self.writer is not None:
            self._finish()


class CameraFootage:
    """Keeps the camera's own SD-card recordings around an important event (dumping, dumpster out of
    place), because the card overwrites itself after about 4 days. Each request is a small .pending
    file in events/camera/, so a restart does not lose it; a background thread downloads the
    recordings once the 'after' part exists. Overlapping requests share one download."""

    def __init__(self, camera, folder: Path, minutes: float, keep_days=None):
        self.camera, self.minutes, self.keep_days = camera, float(minutes), keep_days
        self.folder = folder / "camera"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def request(self, kind: str, when: dt.datetime | None = None, event: str | None = None):
        """event: the alert's name, so the copy can be skipped if the AI check finds broken video."""
        when = when or dt.datetime.now()
        span = dt.timedelta(minutes=self.minutes)
        start, end = when - span, when + span
        with self.lock:
            for p in self.folder.glob("*.pending"):
                job = json.loads(p.read_text())
                if dt.datetime.fromisoformat(job["start"]) <= end and start <= dt.datetime.fromisoformat(job["end"]):
                    job["end"] = max(dt.datetime.fromisoformat(job["end"]), end).isoformat(timespec="seconds")
                    job["kinds"] = sorted(set(job["kinds"]) | {kind})
                    job["events"] = job.get("events", []) + ([event] if event else [])
                    p.write_text(json.dumps(job))
                    log.info("Camera footage: %s joins %s (until %s)", kind, p.stem, job["end"])
                    return
            name = f"{when:%Y%m%d-%H%M%S}_{kind}"
            (self.folder / f"{name}.pending").write_text(json.dumps(
                {"start": start.isoformat(timespec="seconds"), "end": end.isoformat(timespec="seconds"),
                 "kinds": [kind], "events": [event] if event else [], "first_try": None}))
        log.info("Camera footage %s to %s will be copied from the camera's SD card at about %s",
                 f"{start:%H:%M}", f"{end:%H:%M}", f"{end + dt.timedelta(minutes=2):%H:%M}")

    def _loop(self):
        while True:
            time.sleep(60)
            for p in sorted(self.folder.glob("*.pending")):
                try:
                    self._fetch(p)
                except Exception as e:
                    log.warning("Camera footage %s: %s (will retry)", p.stem, e)
            self._cleanup()

    def _fetch(self, p: Path):
        with self.lock:
            job = json.loads(p.read_text())
        start, end = dt.datetime.fromisoformat(job["start"]), dt.datetime.fromisoformat(job["end"])
        if dt.datetime.now() < end + dt.timedelta(minutes=2):      # the camera finishes its file first
            return
        if self._all_broken_video(job):
            with self.lock:
                p.unlink()
            log.info("Camera footage %s not copied: the AI check found broken video, not dumping "
                     "(still on the camera's card for ~4 days)", p.stem)
            return
        if not job.get("first_try"):
            job["first_try"] = dt.datetime.now().isoformat(timespec="seconds")
            with self.lock:
                p.write_text(json.dumps(job))
        elif dt.datetime.now() - dt.datetime.fromisoformat(job["first_try"]) > dt.timedelta(days=2):
            log.error("Camera footage %s: gave up after 2 days of failures", p.stem)
            p.rename(p.with_suffix(".failed"))
            return
        out = self.folder / p.stem
        out.mkdir(exist_ok=True)
        files = [f for f in self.camera.recordings(start, end) if f["end"] >= start and f["start"] <= end]
        t0, mb = time.time(), 0
        for f in files:
            dest = out / Path(f["name"]).name
            if not dest.exists():
                self.camera.download(f["name"], dest)
                mb += dest.stat().st_size / 1048576
        with self.lock:
            p.unlink()
        log.info("Camera footage %s saved: %d recordings, %.0f MB new, %.0f s", p.stem, len(files), mb,
                 time.time() - t0)

    def _all_broken_video(self, job) -> bool:
        """Only dumping alerts, and the AI check called every one broken video (2026-12-09: 12 copies,
        1.6 GB in one night over the weak Wi-Fi, all for broken-video false alarms)."""
        if job.get("kinds") != ["dumping"] or not job.get("events"):
            return False
        for name in job["events"]:
            try:
                v = json.loads((self.folder.parent / f"{name}_ai.json").read_text())
            except (OSError, ValueError):
                return False
            if v.get("verdict") != "not_dumping" or v.get("cause") != "broken_video":
                return False
        return True

    def _cleanup(self):
        if not self.keep_days:
            return
        cutoff = time.time() - float(self.keep_days) * 86400
        for d in self.folder.iterdir():
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
                log.info("Deleted camera footage %s (older than %s days)", d.name, self.keep_days)


class VisitPictures:
    """While a person is in view, keeps a zoomed zone picture every few seconds (last few minutes). With a
    dumping alert, 4 of them spread over the visit go to the AI check, so it can say what the person did:
    from one picture it can't tell a tenant from someone going through the trash; from 4 over the visit it
    could (2026-12-12 offline study: the 12/11 07:54 scavenger vs a tenant with a box)."""
    EVERY_S = 3.0     # one picture per this many seconds while a person is seen
    KEEP_S = 180.0    # how far back
    GAP_S = 30.0      # nobody for this long: a new visit
    N = 4

    def __init__(self):
        self.pics = collections.deque()     # (t, clock time, jpeg)

    def add(self, img, dets, t):
        if not any(d.cls == 0 for d in dets) or (self.pics and t - self.pics[-1][0] < self.EVERY_S):
            return
        self.pics.append((t, dt.datetime.now(), cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]))
        while self.pics and t - self.pics[0][0] > self.KEEP_S:
            self.pics.popleft()

    def strip(self, t):
        """The latest visit (ending at most KEEP_S before t) as N pictures side by side, oldest left, each with
        its time; None if nobody was seen."""
        visit = []
        for p in reversed(self.pics):
            if t - p[0] > self.KEEP_S or (visit and visit[-1][0] - p[0] > self.GAP_S):
                break
            visit.append(p)
        if not visit:
            return None
        visit.reverse()
        pick = [visit[i] for i in sorted({round(k * (len(visit) - 1) / max(1, self.N - 1)) for k in range(self.N)})]
        tiles = []
        for _, clock, jpg in pick:
            img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
            label = clock.strftime("%H:%M:%S")
            cv2.putText(img, label, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(img, label, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            tiles.append(img)
        return np.hstack(tiles)


def phone_clip(frames, path: Path, fps: float, max_width: int = 1280, crf: int = 30) -> Path | None:
    """Small MP4 for the phone from [(t, jpeg), ...] (the seconds before an alarm, which show
    the drop). About 1-2 MB, so ntfy.sh accepts it. Returns None if it could not be made."""
    if len(frames) < 2:
        return None
    first = cv2.imdecode(frames[0][1], cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    if w > max_width:
        w, h = max_width, round(h * max_width / w / 2) * 2
    w -= w % 2
    try:
        import subprocess
        import imageio_ffmpeg
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
               "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for _, buf in frames:
            f = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            p.stdin.write(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA).tobytes())
        p.stdin.close()
        p.wait(timeout=60)
        return path if p.returncode == 0 and path.exists() else None
    except Exception as e:
        log.error("Phone clip %s could not be made: %s", path.name, e)
        return None


# ---------------------------------------------------------------- helpers
def send_quick_clip(alarms, frames, fps, path: Path):
    """Right after a dumping alarm: the seconds before it (the drop) as a short phone video."""
    t0 = time.time()
    when = dt.datetime.now().strftime("%I:%M %p")          # started right at the alarm
    if phone_clip(frames, path, fps) is None:
        return
    log.info("Quick clip %s made in %.1f s (%.0f s of video)", path.name, time.time() - t0,
             frames[-1][0] - frames[0][0])
    alarms.video("What just happened", f"The {len(frames) / fps:.0f} seconds before the "
                 f"{when} alert.", path)


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    zone_file = path.parent / "zone.json"
    if zone_file.exists():
        cfg["zone"]["polygon"] = json.loads(zone_file.read_text())["polygon"]
    return cfg


class View:
    """The working area: the dump zone plus a margin, cropped from the full frame.

    Working on a crop means far-away dumpsters still give the AI enough pixels."""

    def __init__(self, frame_shape, polygon, d: dict):
        H, W = frame_shape[:2]
        P = np.array(polygon, np.float32) * [W, H]
        (x0, y0), (x1, y1) = P.min(0), P.max(0)
        m = d.get("zone_margin", 0.6)
        mx, my = (x1 - x0) * m, (y1 - y0) * m
        self.x0, self.y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
        self.x1, self.y1 = int(min(W, x1 + mx)), int(min(H, y1 + my))
        rw, rh = self.x1 - self.x0, self.y1 - self.y0
        self.scale = min(1.0, d.get("analysis_width", 960) / max(rw, rh))
        self.size = (max(1, int(rw * self.scale)), max(1, int(rh * self.scale)))
        self.zone_pts = ((P - [self.x0, self.y0]) * self.scale).astype(np.int32)

    def crop(self, frame):
        return cv2.resize(frame[self.y0:self.y1, self.x0:self.x1], self.size, interpolation=cv2.INTER_AREA)

    def to_full(self, x, y):
        return int(x / self.scale + self.x0), int(y / self.scale + self.y0)


def draw(frame, view, watcher, dets, events=()):
    """Draw zone, detections, and changed pixels on a full-size frame."""
    out = frame.copy()
    full_zone = np.array([view.to_full(x, y) for x, y in watcher.zone_pts], np.int32)
    cv2.polylines(out, [full_zone], True, (0, 255, 255), 2)
    roi = out[view.y0:view.y1, view.x0:view.x1]
    mask = cv2.resize(watcher.changed, (roi.shape[1], roi.shape[0])) > 0
    roi[mask] = (0.5 * roi[mask] + [0, 0, 127]).astype(np.uint8)
    for d in dets:
        (x1, y1), (x2, y2) = view.to_full(*d.box[:2]), view.to_full(*d.box[2:])
        color = (255, 160, 0) if d.cls in VISITOR_CLASSES else (0, 200, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, d.name, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    for ev in events:
        for x, y, w, h in ev.boxes:
            (x, y), (x2, y2) = view.to_full(x, y), view.to_full(x + w, y + h)
            w, h = x2 - x, y2 - y
            pad = 10
            cv2.rectangle(out, (x - pad, y - pad), (x + w + pad, y + h + pad), (0, 0, 255), 3)
            cv2.putText(out, ev.kind.upper(), (x - pad, y - pad - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return out


def click_polygon(frame, title):
    """Show a frame; the user clicks corners. Returns [[x, y], ...] as fractions, or None."""
    scale = min(1.0, 1280 / frame.shape[1])
    disp = cv2.resize(frame, None, fx=scale, fy=scale)
    h, w = disp.shape[:2]
    pts = []

    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append([round(x / w, 4), round(y / h, 4)])

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    result = None
    while True:
        view = disp.copy()
        p = (np.array(pts) * [w, h]).astype(np.int32) if pts else None
        if p is not None:
            cv2.polylines(view, [p], len(pts) > 2, (0, 255, 255), 2)
            for q in p:
                cv2.circle(view, tuple(int(v) for v in q), 5, (0, 0, 255), -1)
        cv2.imshow(title, view)
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10) and len(pts) >= 3:
            result = pts
            break
        if k in (ord("u"), ord("U")) and pts:
            pts.pop()
        if k == 27:
            break
    cv2.destroyAllWindows()
    return result


def setup_zone(cfg: dict, cfg_path: Path):
    src = Source(cfg["camera"]["source"], 5)
    print("Waiting for a frame from the camera...")
    frame = None
    for _ in range(300):
        frame, _ = src.read()
        if frame is not None:
            break
        time.sleep(0.1)
    if frame is None:
        raise SystemExit("No picture from the camera. Check camera.source in config.yaml.")
    cv2.imwrite(str(cfg_path.parent / "zone_snapshot.jpg"), frame)
    pts = click_polygon(frame, "Click the corners of the dump zone. Enter = save, U = undo, Esc = cancel")
    if pts:
        (cfg_path.parent / "zone.json").write_text(json.dumps({"polygon": pts}))
        print("Saved zone.json:", pts)
    else:
        print("Cancelled")


def setup_dumpster(cfg: dict, cfg_path: Path):
    src = Source(cfg["camera"]["source"], 5)
    print("Waiting for a frame from the camera...")
    frame = None
    for _ in range(300):
        frame, _ = src.read()
        if frame is not None:
            break
        time.sleep(0.1)
    if frame is None:
        raise SystemExit("No picture from the camera. Check camera.source in config.yaml.")
    sam_model = cfg.get("dumpster", {}).get("sam_model", "sam2.1_b.pt")
    result = None
    if sam_model:
        from setup_sam import setup_dumpster_sam
        result = setup_dumpster_sam(frame, cfg_path.parent, sam_model, DumpsterCheck, click_polygon)
    if result is None:
        pts = click_polygon(frame, "Click the corners of the DUMPSTER. Enter = save, U = undo, Esc = cancel")
        if not pts:
            print("Cancelled")
            return
        (cfg_path.parent / "dumpster.json").write_text(json.dumps({"polygon": pts}))
        for old in cfg_path.parent.glob("dumpster_ref_*.png"):
            old.unlink()                     # new outline: old reference pictures no longer fit
        mode = DumpsterCheck({}, cfg_path.parent).save_reference(frame)
        print(f"Saved dumpster.json and the {mode}-light reference picture.")
        result = "saved"
    if result == "saved":
        capture_other_light(cfg, cfg_path.parent, src, frame)


def capture_other_light(cfg: dict, folder: Path, src, frame):
    """Save the dumpster's reference picture for the other light too, by briefly switching
    the camera between colour and infrared through its API (then back to Auto)."""
    from alarms import ReolinkSiren
    chk = DumpsterCheck({}, folder)
    have = DumpsterCheck.light_mode(frame)
    want = "night" if have == "day" else "day"
    cam = cfg.get("alarms", {}).get("camera_siren", {})
    if not cam.get("host") or not cam.get("password"):
        print(f"The {want}-light picture will be learned automatically the first quiet time it is seen.")
        return
    print(f"Taking the {want}-light picture: switching the camera to "
          f"{'infrared' if want == 'night' else 'colour'} for a few seconds. Keep out of view...")
    api = ReolinkSiren(cam)
    try:
        api.set_day_night("Black&White" if want == "night" else "Color")
        got = None
        end = time.time() + 20
        while time.time() < end:
            time.sleep(1)
            f, _ = src.read()
            if f is not None and DumpsterCheck.light_mode(f) == want:
                time.sleep(2)                      # let exposure settle
                f2, _ = src.read()
                got = f2 if f2 is not None else f
                break
        if got is None:
            print(f"The camera did not switch; the {want}-light picture will be learned automatically.")
        else:
            chk.save_reference(got, want)
            print(f"Saved the {want}-light reference picture.")
    except Exception as e:
        print(f"Could not switch the camera ({e}); the {want}-light picture will be learned automatically.")
    finally:
        try:
            api.set_day_night("Auto")
            print("Camera back to automatic day/night.")
        except Exception as e:
            print(f"WARNING: could not set the camera back to automatic day/night: {e}. "
                  "Set Day/Night to Auto in the Reolink app.")


def heartbeat(health: dict, src):
    """Dead-man's switch: check in with a monitoring service (e.g. healthchecks.io) every few
    minutes. If the PC, its power or its internet dies, the check-ins stop and the service
    alerts you. A camera without video for 2+ minutes is reported as a failure."""
    import requests
    url = health["ping_url"].rstrip("/")
    every = 60 * float(health.get("every_minutes", 5))
    while True:
        ok = src.age() < 120
        try:
            requests.get(url if ok else url + "/fail", timeout=10)
        except Exception as e:
            log.warning("Heartbeat ping failed: %s", e)
        time.sleep(every)


# ---------------------------------------------------------------- main loop
def watch_camera_address(src, source, cfg_path: Path):
    """When the camera stays unreachable, look for it at a new address (camera_find.py); if found,
    put the new address in config.yaml and restart DumpWatch with it."""
    from camera_find import CameraFinder, host_of, move_in_config
    host = host_of(source)
    if src.is_file or not host:
        return
    finder = CameraFinder(BASE / "camera_cert.sha256")
    src.on_connected = lambda: finder.remember(host)

    def lost():
        if not finder.known():
            log.warning("Camera unreachable; cannot look for it elsewhere (its certificate was never seen)")
            return
        log.info("Camera unreachable at %s: looking for it on the network", host)
        new = finder.find(host)
        if not new:
            log.info("Camera not found on the network; still retrying %s", host)
            return
        if new == host:
            log.info("Camera still at %s (its web side answers); still retrying", host)
            return
        n = move_in_config(cfg_path, host, new)
        log.warning("Camera found at a new address %s (was %s): %d place(s) changed in %s "
                    "(old copy kept); restarting DumpWatch", new, host, n, cfg_path.name)
        logging.shutdown()
        os.execv(sys.executable, [sys.executable] + sys.argv)
    src.on_lost = lost


def run(args, cfg):
    cam, d = cfg["camera"], cfg["detection"]
    fps = float(cam.get("process_fps", 5))
    src = Source(args.source or cam["source"], fps)
    if not args.source:
        watch_camera_address(src, cam["source"], Path(args.config))
    events_dir = BASE / cfg.get("recording", {}).get("folder", "events")
    events_dir.mkdir(parents=True, exist_ok=True)
    alarms_on = (not src.is_file) or args.alarms
    alarms = Alarms(cfg.get("alarms", {}), BASE) if alarms_on else None
    detector = NoDetector() if args.no_ai else Detector(d)
    cooldown = cfg.get("alarms", {}).get("cooldown_seconds", 300)
    photo_check = None
    cam_api = cfg.get("alarms", {}).get("camera_siren", {})
    if not src.is_file and cam_api.get("host") and cam_api.get("password"):
        from alarms import ReolinkSiren
        photo_check = PhotoCheck(ReolinkSiren(cam_api).snap, detector)
    footage = None
    rec_cfg = cfg.get("recording", {})
    if not src.is_file and cam_api.get("host") and cam_api.get("password") and rec_cfg.get("camera_footage_minutes"):
        from alarms import ReolinkSiren
        footage = CameraFootage(ReolinkSiren(cam_api), events_dir, rec_cfg["camera_footage_minutes"],
                                rec_cfg.get("keep_days"))
    armed_spec = cfg.get("schedule", {}).get("armed_hours")
    ai = None                       # AI second opinion on dumping alerts: watch-only, never changes an alert
    if not src.is_file and cfg.get("ai_check", {}).get("enabled"):
        try:
            from ai_check import AICheck
            ai = AICheck(cfg["ai_check"], events_dir)
            log.info("AI check on (%s, watch-only)", ai.model)
        except Exception as e:
            log.warning("AI check off: %s", e)

    visits = VisitPictures()
    frame, t = None, None
    while frame is None:
        frame, t = src.read()
        if frame is None:
            if src.is_file:
                raise SystemExit("Could not read the video file.")
            time.sleep(0.2)
    base_zone = [list(p) for p in cfg["zone"]["polygon"]]

    def build(offset=(0.0, 0.0)):
        """Zone (shifted by offset, fractions of the frame) -> fresh view, watcher, fixtures.
        A fresh watcher re-learns the background from the next frame."""
        poly = [[float(np.clip(x + offset[0], 0, 1)), float(np.clip(y + offset[1], 0, 1))]
                for x, y in base_zone]
        v = View(frame.shape, poly, d)
        w_, h_ = v.size
        protect = None             # the dumpster (where it now is), so it never counts as a "grown" vehicle
        if dumpster.poly is not None:
            pts = ((np.array(dumpster.poly) + offset) * [frame.shape[1], frame.shape[0]] - [v.x0, v.y0]) * v.scale
            protect = np.zeros((h_, w_), np.uint8)
            cv2.fillPoly(protect, [pts.astype(np.int32)], 255)
        w = Watcher(d, (h_, w_), v.zone_pts)
        w.use_photo = photo_check is not None
        return v, w, Fixtures(d, protect), poly

    dump_cfg = cfg.get("dumpster", {})
    dumpster = DumpsterCheck(dump_cfg, BASE)
    view, watcher, fixtures, _ = build()
    aw, ah = view.size
    zone_offset = (0.0, 0.0)          # how far the zone currently follows the moved dumpster
    recorder = Recorder(cfg.get("recording", {}), fps, events_dir,
                        on_problem=(lambda msg: alarms.notice("DumpWatch recording problem", msg))
                        if alarms else None)
    last_cleanup = time.time()
    debug = None
    if args.debug_video:
        debug = cv2.VideoWriter(args.debug_video, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                (frame.shape[1], frame.shape[0]))
    log_path = events_dir / "events.csv"
    new_log = not log_path.exists()
    logf = open(log_path, "a", newline="")
    logw = csv.writer(logf)
    if new_log:
        logw.writerow(["time", "video_seconds", "event", "items", "person_or_vehicle_seen", "snapshot", "clip"])

    dumpster_alerts = DumpsterAlerts(dump_cfg)
    follow_zone = bool(dump_cfg.get("zone_follows", True))
    status = "in_place"
    if dumpster.active:
        log.info("Dumpster check on (%s light references: %s)", "/".join(dumpster.refs) or "no",
                 "ok" if dumpster.refs else "will learn")
    elif dumpster.enabled:
        log.info("Dumpster check off: run  python dumpwatch.py --setup-dumpster  to mark the dumpster")
    last_any_visitor = -1e9
    last_alarm = -1e9
    repair = None                     # camera photo being fetched to check a freshly learned background
    offline_alerted = False
    n_frames, t0 = 0, time.time()
    health = cfg.get("health", {})
    if not src.is_file:
        as_service = bool(os.environ.get("INVOCATION_ID"))      # set by systemd
        if health.get("ping_url") and (as_service or not health.get("only_as_service", True)):
            threading.Thread(target=heartbeat, args=(health, src), daemon=True).start()
        if alarms and health.get("startup_notice", True):
            alarms.notice("DumpWatch started", "Watching the camera. (You get this after every start "
                          "or restart; several in a row means it keeps crashing.)")
    log.info("Watching. Zone=%s  analysis=%dx%d  alarms=%s", cfg["zone"]["polygon"], aw, ah,
             "on" if alarms_on else "off (test file)")
    try:
        while True:
            loop_start = time.time()
            if frame is None:
                frame, t = src.read()
            if frame is None:
                if src.is_file:
                    break
                if src.age() > 120 and not offline_alerted and alarms:
                    alarms.notice("DumpWatch camera offline", "No video for 2 minutes.")
                    offline_alerted = True
                time.sleep(0.1)
                continue
            offline_alerted = False

            small = view.crop(frame)
            blurred = cv2.GaussianBlur(small, (5, 5), 0)
            dets, departed = fixtures.filter(detector(small), t)
            visits.add(small, dets, t)
            for box in departed:
                watcher.reset_region(box, blurred)
            events = watcher.update(blurred, dets, t)
            if watcher.needs_photo and repair is None:
                watcher.needs_photo = False
                repair = {"watcher": watcher}

                def fetch(r=repair, shape=frame.shape, wait=3.0 if watcher.photo_tries else 0.0):
                    try:
                        time.sleep(wait)                # a retry: let the light settle a moment
                        r["photo"] = photo_check.grab(shape)
                    except Exception as e:
                        r["photo"], r["error"] = None, e.__class__.__name__
                threading.Thread(target=fetch, daemon=True).start()
            if repair is not None and "photo" in repair:
                if repair["photo"] is None:
                    log.info("Background check: no camera photo (%s)", repair.get("error"))
                    if repair["watcher"] is watcher:
                        watcher.photo_failed()
                elif repair["watcher"] is watcher:
                    share = watcher.repair_with_photo(cv2.GaussianBlur(view.crop(repair["photo"]), (5, 5), 0))
                    if share < 0 and watcher.photo_tries:
                        log.info("Background check: the light changed again, photo not used (try %d of %d)",
                                 watcher.photo_tries, watcher.PHOTO_TRIES)
                    elif share < 0:
                        log.info("Background check: photo too different from the background, not used")
                    elif share > 0.001:
                        log.info("Background check: %.1f%% of the background was broken video, "
                                 "replaced from the camera photo", share * 100)
                repair = None

            if any(d.cls in VISITOR_CLASSES for d in dets):
                last_any_visitor = t
            if dumpster.active:
                quiet = t - last_any_visitor > dumpster_alerts.quiet_s
                status = dumpster.update(frame, t, quiet)
                change = dumpster_alerts.update(status, t, last_any_visitor)
                shown = frame
                if change == "misplaced" and photo_check:
                    # Check the camera photo (always whole) first: broken video accepted as the normal picture
                    # hides the dumpster too (2026-12-09 23:39: mostly white frame -> "out of place").
                    try:
                        photo = photo_check.grab(frame.shape)
                        res = dumpster.assess(photo)
                    except Exception as e:
                        photo, res = None, None
                        log.info("Dumpster photo check: no camera photo (%s), alerting anyway", e.__class__.__name__)
                    if res is not None and res["status"] == "in_place":
                        log.warning("No alert: the dumpster is in place in the camera photo (score %.2f); "
                                    "the video was wrong", res["score"])
                        dumpster_alerts.reset()
                        dumpster.reset()
                        change = None
                    elif res is not None:
                        dumpster._apply(res, t)       # the photo's finding (and picture) for the alert
                        status, shown = res["status"], photo
                        log.info("Dumpster photo check: %s in the camera photo too (score %.2f)",
                                 res["status"], res["score"])
                if change and alarms:
                    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                    dsnap = events_dir / f"{stamp}_dumpster_{change}.jpg"
                    cv2.imwrite(str(dsnap), dumpster.draw(shown.copy()), [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if change == "misplaced":
                        log.warning("DUMPSTER OUT OF PLACE: %s", dumpster.describe())
                        moved = status == "moved"
                        note = (" The dump zone now follows it. Tap 'Use as new spot' if it "
                                "belongs there from now on.") if moved and follow_zone else ""
                        alarms.dumpster(dsnap, dumpster.describe() + " Please check it." + note,
                                        offer_new_spot=moved)
                        if footage:
                            footage.request("dumpster")
                    else:
                        log.info("Dumpster back in place")
                        alarms.dumpster_back()
                    logw.writerow([dt.datetime.now().isoformat(timespec="seconds"), f"{t:.1f}",
                                   f"dumpster_{change}", "", "", dsnap.name, ""])
                    logf.flush()
                # Let the dump zone follow a dumpster that was left somewhere else
                if follow_zone:
                    want = zone_offset
                    if change == "back":
                        want = (0.0, 0.0)
                    elif dumpster_alerts.alerted and status == "moved":
                        want = (dumpster.offset[0] / frame.shape[1], dumpster.offset[1] / frame.shape[0])
                    moved_far = np.hypot((want[0] - zone_offset[0]) * frame.shape[1],
                                         (want[1] - zone_offset[1]) * frame.shape[0])
                    if moved_far > dumpster.tolerance * dumpster.width_px(frame.shape):
                        view, watcher, fixtures, _ = build(want)
                        zone_offset = want
                        log.info("Dump zone %s", "back at its normal place" if want == (0.0, 0.0)
                                 else f"follows the dumpster (shift {want[0]:+.3f}, {want[1]:+.3f})")
                # Phone button "Use as new spot": make the current position permanent
                while alarms and not alarms.commands.empty():
                    if alarms.commands.get() != "dumpster_accept":
                        continue
                    if status != "moved":
                        alarms.notice("Dumpster spot NOT changed",
                                      "It is not seen at a new position right now (back home, or not visible).")
                        continue
                    off = (dumpster.offset[0] / frame.shape[1], dumpster.offset[1] / frame.shape[0])
                    dumpster.poly = [[round(x + off[0], 4), round(y + off[1], 4)] for x, y in dumpster.poly]
                    (BASE / "dumpster.json").write_text(json.dumps({"polygon": dumpster.poly}))
                    base_zone = [[round(float(np.clip(x + off[0], 0, 1)), 4),
                                  round(float(np.clip(y + off[1], 0, 1)), 4)] for x, y in base_zone]
                    (BASE / "zone.json").write_text(json.dumps({"polygon": base_zone}))
                    cfg["zone"]["polygon"] = base_zone
                    view, watcher, fixtures, _ = build()
                    zone_offset = (0.0, 0.0)
                    dumpster.reset()
                    dumpster_alerts.reset()
                    log.info("New dumpster spot saved (dumpster.json, zone.json)")
                    alarms.notice("New dumpster spot saved",
                                  "This is now the dumpster's normal place, and the dump zone moved with it.")

                # The dumpster moving (or just having moved) is not dumping
                if events and dumpster_alerts.recently_moved(t):
                    outlines = dumpster.outlines(frame.shape, t, dumpster_alerts.ignore_after_s)
                    kept = []
                    for ev in events:
                        full = [(*view.to_full(x, y), *view.to_full(x + w, y + h)) for x, y, w, h in ev.boxes]
                        if ev.kind == "dumping" and all(_share_in_polygons(b, outlines) > 0.3 for b in full):
                            log.info("Change where the dumpster is/was: dumpster moved, not dumping")
                            continue
                        kept.append(ev)
                    events = kept

            fired = []
            for ev in events:
                if not src.is_file and not is_armed(armed_spec):
                    log.info("%s seen outside armed hours, ignored", ev.kind)
                    continue
                if ev.kind == "dumping":
                    if t - last_alarm < cooldown:
                        log.info("Dumping seen again during cooldown, no new alarm")
                        continue
                    if photo_check:
                        ok, why = photo_check.confirms(view, frame, ev.boxes)
                        log.info("Photo check: %s", why)
                        if not ok:
                            log.warning("No alert: %s", why)
                            # the clean photo becomes the background, so the broken picture is forgotten
                            clean = cv2.GaussianBlur(view.crop(photo_check.photo), (5, 5), 0)
                            watcher.reset_region((0, 0, *view.size), clean)
                            continue
                    last_alarm = t
                fired.append(ev)
                stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                name = f"{stamp}_{ev.kind}"
                snap = events_dir / f"{name}.jpg"
                if not cv2.imwrite(str(snap), draw(frame, view, watcher, dets, [ev]),
                                   [cv2.IMWRITE_JPEG_QUALITY, 90]):
                    log.error("Could not save snapshot %s", snap)
                    snap = None
                if ev.why is not None:
                    cv2.imwrite(str(events_dir / f"{name}_why.jpg"), ev.why, [cv2.IMWRITE_JPEG_QUALITY, 85])
                visit = visits.strip(t) if ev.kind == "dumping" else None
                if visit is not None:               # what the person did, for the AI check
                    cv2.imwrite(str(events_dir / f"{name}_visit.jpg"), visit, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ev.confirmed is not None:        # for checking the photo-confirmed background decision
                    (events_dir / "debug").mkdir(exist_ok=True)
                    cv2.imwrite(str(events_dir / "debug" / f"{name}_confirmed.jpg"), ev.confirmed,
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
                before = recorder.recent() if ev.kind == "dumping" else []
                clip = recorder.start(name, t, frame.shape)
                items = ", ".join(ev.labels) or "unknown object"
                if ev.kind == "dumping":       # soft wording: an alert asks for a look, it doesn't accuse
                    seen = f" (looks like {', '.join(ev.labels)})" if ev.labels else ""
                    detail = (f"New object spotted{seen} by the dumpster at {dt.datetime.now():%I:%M %p}. "
                              "Please take a look at the photo.")
                else:
                    detail = f"{ev.kind.capitalize()} at {dt.datetime.now():%I:%M %p}. Item: {items}."
                log.warning("%s  items=%s  video_t=%.1fs  snapshot=%s", ev.kind.upper(), items, t,
                            snap.name if snap else "-")
                logw.writerow([dt.datetime.now().isoformat(timespec="seconds"), f"{t:.1f}", ev.kind, items,
                               ev.visitor_seen, snap.name if snap else "", clip.name])
                logf.flush()
                if alarms:
                    if ev.kind == "dumping":
                        alarms.dumping(snap, detail, ev.visitor_seen)
                        if ai and ev.why is not None:
                            ai.request(name)
                        if footage:
                            footage.request("dumping", event=name)
                        if before and alarms.wants_video():
                            threading.Thread(target=send_quick_clip, daemon=True,
                                             args=(alarms, before, recorder.measured_fps(before, fps),
                                                   events_dir / f"{name}_phone.mp4")).start()
                    else:
                        alarms.warning(snap, detail)

            recorder.add(frame, t)
            if time.time() - last_cleanup > 3600:
                recorder.cleanup()
                last_cleanup = time.time()
            if debug is not None or args.show:
                annotated = dumpster.draw(draw(frame, view, watcher, dets, fired))
                if debug is not None:
                    debug.write(annotated)
                if args.show:
                    cv2.imshow("DumpWatch (q to quit)", cv2.resize(annotated, None, fx=0.6, fy=0.6))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            n_frames += 1
            if n_frames % 500 == 0:
                log.info("Running at %.1f frames/sec", n_frames / (time.time() - t0))
            frame = None
            if not src.is_file:                     # pace live streams to process_fps
                time.sleep(max(0.0, 1 / fps - (time.time() - loop_start)))
    except KeyboardInterrupt:
        pass
    finally:
        recorder.close()
        if debug is not None:
            debug.release()
        logf.close()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="DumpWatch - illegal dumping detector")
    ap.add_argument("--config", default=str(BASE / "config.yaml"))
    ap.add_argument("--source", help="override camera.source (RTSP URL, webcam number, or video file)")
    ap.add_argument("--setup-zone", action="store_true", help="click the dump zone on a camera snapshot")
    ap.add_argument("--setup-dumpster", action="store_true", help="click the corners of the dumpster")
    ap.add_argument("--show", action="store_true", help="show a live preview window")
    ap.add_argument("--debug-video", help="write an annotated video to this path")
    ap.add_argument("--no-ai", action="store_true", help="skip the AI model (change detection only)")
    ap.add_argument("--alarms", action="store_true", help="fire real alarms even when testing on a file")
    ap.add_argument("--test-alarms", action="store_true", help="fire each alarm once and exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(BASE / "dumpwatch.log")])
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    if args.setup_zone:
        if args.source:
            cfg["camera"]["source"] = args.source
        return setup_zone(cfg, cfg_path)
    if args.setup_dumpster:
        if args.source:
            cfg["camera"]["source"] = args.source
        setup_dumpster(cfg, cfg_path)
        # Skip Python's normal shutdown: with the SAM model (PyTorch) and OpenCV windows both
        # loaded it can crash on exit ("segmentation fault") after everything is saved.
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        logging.shutdown()
        sys.stdout.flush()
        os._exit(0)
    if args.test_alarms:
        a = Alarms(cfg.get("alarms", {}), BASE)
        a.dumping(None, "This is a DumpWatch test alarm.")
        time.sleep(30)
        return
    run(args, cfg)


if __name__ == "__main__":
    main()
