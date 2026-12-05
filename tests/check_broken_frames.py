"""Broken-picture safeguard in the live camera reader (Source + BrokenFrames), on made-up pictures.

After lost Wi-Fi packets the decoder can leave part of the picture flat white or patterned for minutes;
DumpWatch twice took that for a large object in the zone. Checks the decoder rule (skip after lost data
until a clean keyframe), and the picture check behind it. Checks that such frames never reach the watcher, that
the reader reconnects for a clean picture, that a real lasting change is accepted only after 90 s without a clean picture,
and that sky, night and lighting changes pass.  Run:  python tests/check_broken_frames.py
"""
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dumpwatch as dw  # noqa: E402

H, W = 432, 1152
rng = np.random.default_rng(1)
SCENE = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), dtype=np.uint8), (5, 5), 0)
SCENE[: H // 8] = 235                      # flat overcast sky, in every frame
BROKEN = SCENE.copy()
BROKEN[:, W // 2:] = 250                   # right half flat white, like the 2026-12-04 event
DARK = (SCENE * 0.04).astype(np.uint8)     # night: very dark, little detail
PATTERN = SCENE.copy()                     # right half: repeating gray tiles, like the 13:56 event
tile = np.tile(np.array([[200, 240, 250, 240], [230, 250, 250, 200]], np.uint8).repeat(6, 0).repeat(6, 1),
               (H // 12 + 1, W // 48 + 1))[:H, : W - W // 2]
PATTERN[:, W // 2:] = tile[..., None]
LIGHT = SCENE.copy()
LIGHT[H // 3:, : W // 2] = 255             # a real change: part of the picture blown out by a light


class Clock:
    """Fake time: each camera frame is 0.1 s; sleeping costs nothing."""
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


LOST = object()   # marks a frame the decoder reported lost data for: Source gets (None, False)


def run(connections):
    """connections: one list of frames per camera connection (a frame, or LOST).
    Returns (published frames, log)."""
    clock, conns, published, logs, done = Clock(), list(connections), [], [], threading.Event()

    def connect():
        if not conns:
            done.set()
            threading.Event().wait()           # no more connections: park the reader thread
        items = conns.pop(0)

        def frames():
            for f in items:
                clock.t += 0.1
                yield (None, False) if f is LOST else (f, True)
        return frames()

    class Log:
        def info(self, msg, *a):
            logs.append(msg % a)
        warning = info

    dw.time, dw.log = clock, Log()
    src = dw.Source.__new__(dw.Source)
    src.src, src.is_file, src.fps = "rtsp://fake", False, 8
    src._frame, src._stamp, src._lock = None, 0.0, threading.Lock()
    src._check, src._bad_since, src._connect = dw.BrokenFrames(), None, connect
    orig_lock = src._lock

    class Spy:
        def __enter__(self):
            orig_lock.acquire()

        def __exit__(self, *a):
            published.append(src._frame)
            orig_lock.release()
    src._lock = Spy()
    threading.Thread(target=src._reader, daemon=True).start()
    done.wait(10)
    return [f for f in published if f is not None], logs


def same(a, b):
    return a is not None and np.array_equal(a, b)


fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("ok  " if ok else "FAIL") + f"  {name}" + (f"  ({detail})" if detail and not ok else ""))


# 1. Good picture, then the right half breaks for minutes; reconnecting brings a clean picture
pub, logs = run([[SCENE] * 60 + [BROKEN] * 600, [SCENE] * 60])
check("no broken frame reaches the watcher", not any(same(f, BROKEN) for f in pub))
check("reconnects for a clean picture", any("Picture broken, reconnecting" in m for m in logs), logs)
check("clean frames keep coming after reconnecting", sum(same(f, SCENE) for f in pub) > 50)

# 2. First seconds after connecting are skipped (a half-received first picture)
pub, logs = run([[BROKEN] * 20 + [SCENE] * 40])
check("frames from the first 3 s after connecting are skipped", 29 <= len(pub) <= 31 and same(pub[0], SCENE),
      f"{len(pub)} published")

# 3. A real lasting change (no clean picture for 90 s, through reconnects) becomes the new normal
pub, logs = run([[SCENE] * 60 + [LIGHT] * 80] + [[LIGHT] * 80] * 12)
check("real lasting change accepted after 90 s", any(same(f, LIGHT) for f in pub), "; ".join(logs[-3:]))
check("...only after several reconnects (about 90 s)", any("as normal" in m for m in logs) and
      sum("Camera connected" in m for m in logs) >= 8)

# 3b. Patterned garbage (not flat) is caught too, and after a reconnect the clean picture is used
pub, logs = run([[SCENE] * 60 + [PATTERN] * 300, [SCENE] * 60])
check("patterned broken frame never reaches the watcher", not any(same(f, PATTERN) for f in pub))
check("clean picture used after reconnecting", same(pub[-1], SCENE))

# 3c. Decoder reports lost data: those frames are skipped whatever they look like; a long loss reconnects
pub, logs = run([[SCENE] * 60 + [LOST] * 20 + [SCENE] * 40])
check("frames with lost data are skipped, clean ones pass", 69 <= len(pub) <= 71, f"{len(pub)} published")
pub, logs = run([[SCENE] * 60 + [LOST] * 300, [SCENE] * 60])
check("lasting data loss reconnects (never taken as normal)", any("Picture broken, reconnecting" in m for m in logs)
      and not any("as normal" in m for m in logs) and same(pub[-1], SCENE))

# 3d. The decoder rule itself (PyAV): after a complaint, wait for a keyframe without complaints
if dw.av is not None:
    class F:
        def __init__(self, key):
            self.key_frame = key

        def to_ndarray(self, format):
            return SCENE

    class P:
        def __init__(self, key, complain):
            self.key, self.complain = key, complain

        def decode(self):
            if self.complain:
                dw.av.logging.log(dw.av.logging.ERROR, "hevc", "Could not find ref with POC 3")
            return [F(self.key)]

    class C:
        class streams:
            video = [None]

        def __init__(self, pkts):
            self.pkts = pkts

        def demux(self, _):
            return iter(self.pkts)

        def close(self):
            pass
    # key, ok, ok, complaint, ok, broken key (complaint), ok, clean key, ok
    seq = [(1, 0), (0, 0), (0, 0), (0, 1), (0, 0), (1, 1), (0, 0), (1, 0), (0, 0)]
    got = [clean for _, clean in dw.Source._av_frames(C([P(k, c) for k, c in seq]))]
    want = [True, True, True, False, False, False, False, True, True]
    check("decoder rule: skip from a complaint until a keyframe without one", got == want, f"{got}")
    seq = [(0, 0), (0, 0), (1, 0), (0, 0)]
    got = [clean for _, clean in dw.Source._av_frames(C([P(k, c) for k, c in seq]))]
    check("decoder rule: nothing trusted before the first clean keyframe", got == [False, False, True, True], f"{got}")
else:
    print("skip  decoder rule (PyAV not installed)")

# 4. Night (dark, flat) and the flat sky never count as broken
b = dw.BrokenFrames()
check("flat sky in every frame passes", not b.broken(SCENE) and not b.broken(SCENE))
b = dw.BrokenFrames()
b.broken(DARK)
check("night after night passes", not b.broken(DARK))
b = dw.BrokenFrames()
b.broken(SCENE)
check("broken frame after a good one is caught", b.broken(BROKEN))
b = dw.BrokenFrames()
b.broken(SCENE)
check("patterned frame after a good one is caught", b.broken(PATTERN))
blk = dw.BrokenFrames._blocks
for name, img in {"brighter (sun)": np.clip(SCENE * 1.5, 0, 255), "darker (cloud)": SCENE * 0.5,
                  "lights off": np.clip(SCENE * 0.08 + rng.normal(0, 4, SCENE.shape), 0, 255),
                  "night mode (gray)": cv2.cvtColor(cv2.cvtColor(SCENE, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR),
                  "floodlight (gamma)": 255 * (SCENE / 255.0) ** 0.5}.items():
    share = dw.BrokenFrames.bad_share(blk(img.astype(np.uint8)), blk(SCENE))
    check(f"{name} is not broken ({share:.2f})", share <= dw.BrokenFrames.MAX_BAD)

# 4b. Purple/green garbage in an infrared (grey) picture, like 2026-12-05 00:38: caught at once
IR = cv2.cvtColor(cv2.cvtColor(SCENE, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
IR_GARBAGE = IR.copy()
IR_GARBAGE[H // 2:, W // 3: W // 2] = (230, 60, 220)        # magenta blocks over a small part of the picture
b = dw.BrokenFrames()
b.broken(IR)
check("colour garbage in an infrared picture is caught", b.broken(IR_GARBAGE))
check("clean infrared picture passes", not dw.BrokenFrames().broken(IR))
check("clean colour picture passes", not dw.BrokenFrames().broken(SCENE))

# 5. Cost on a full camera frame (the reader runs at the camera's 10 fps)
import time as _t  # noqa: E402
big = cv2.resize(SCENE, (4608, 1728))
t0 = _t.perf_counter()
for _ in range(10):
    dw.BrokenFrames._blocks(big)
ms = (_t.perf_counter() - t0) / 10 * 1000
check(f"check is cheap ({ms:.0f} ms per 4608x1728 frame)", ms < 40)

print("ALL OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
