"""Checks that short bursts of broken video are never learned as the background (2026-12-06 14:59 false
alarm: two bursts of colourful garbage 4 s apart looked like a lighting change; the 4 s "follow the
picture" window ended on the second burst, so garbage became the normal look and the clean picture
alerted). Also: a real lighting change still settles, and dumping afterwards still alerts.
Uses made-up pictures at the PC's real rate of 2 frames/s.

Run:  python tests/check_glitch_burst.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dumpwatch import Watcher  # noqa: E402

failures = []


def check(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


H, W = 300, 400
rng = np.random.default_rng(3)
g = cv2.GaussianBlur(rng.normal(110, 40, (H, W)).astype(np.float32), (0, 0), 3)
ground = np.dstack([np.clip(g, 0, 255)] * 3).astype(np.uint8)

garbage = ground.copy()                                   # colourful blocks: most of the zone, < half the view
blocks = rng.integers(0, 255, (H // 16, W // 16, 3)).astype(np.uint8)
garbage[160:, :] = cv2.resize(blocks, (W, H), interpolation=cv2.INTER_NEAREST)[160:, :]

garbage2 = ground.copy()                                  # the second, smaller burst (bottom third)
garbage2[235:, :] = garbage[235:, :]

darker = (ground * 0.55).astype(np.uint8)                 # cloud / dusk: whole view darker, stays
item = darker.copy()
item[180:250, 150:260] = (40, 40, 200)


ZONE = [(10, 150), (W - 10, 150), (W - 10, H - 10), (10, H - 10)]   # bottom half, like the real zone


def run(frames):
    """frames: list of (picture, seconds). Returns (times of dumping alerts, watcher)."""
    w = Watcher({"persist_seconds": 5, "min_object_size": 0.02, "diff_threshold": 30},
                (H, W), ZONE)
    seq = [p for p, secs in frames for _ in range(int(secs * 2))]
    hits = []
    for i, pic in enumerate(seq):
        noisy = np.clip(pic + rng.normal(0, 2, pic.shape), 0, 255).astype(np.uint8)
        if any(e.kind == "dumping" for e in w.update(noisy, [], i / 2)):
            hits.append(i / 2)
    return hits, w


# The 14:59 pattern from the clip: 2.5 s big burst, 1.5 s clean, 1.5 s smaller burst, then clean
burst = [(ground, 20), (garbage, 2.5), (ground, 1), (garbage2, 1.5), (ground, 40)]
hits, w = run(burst)
check(hits == [], f"two broken bursts 4 s apart, then clean video: no alert (alerts at {hits})")
diff = np.abs(cv2.convertScaleAbs(w.ref).astype(int) - ground.astype(int)).max(axis=2)
check(np.mean(diff[150:] > 30) < 0.01, "the background ends up clean, not garbage")

hits, _ = run([(ground, 20), (darker, 40)])
check(hits == [], "real lighting change that stays: no alert")

hits, _ = run([(ground, 20), (darker, 15), (item, 30)])
check(bool(hits), "item dropped after the lighting change: alert")

dump = ground.copy()
dump[180:250, 150:260] = (40, 40, 200)
hits, _ = run(burst[:4] + [(ground, 15), (dump, 30)])
check(bool(hits), "item dropped after a broken burst: alert")

# 2026-12-09 night (11 false alarms): the lighting changed and the picture settled on a frame with a frozen
# garbage patch, so garbage became the background; the clean picture afterwards alerted. Now the
# background is checked against a camera photo (always whole) right after it settles.
patch = darker.copy()
patch[170:240, 60:220] = garbage[170:240, 60:220]
night = [(ground, 20), (patch, 6), (darker, 40)]


def run_photo(frames, photo, delay=2.0):
    """Like run(), with the camera photo arriving `delay` s after the watcher asks for it (None: never)."""
    w = Watcher({"persist_seconds": 5, "min_object_size": 0.02, "diff_threshold": 30}, (H, W), ZONE)
    w.use_photo = True
    seq = [p for p, secs in frames for _ in range(int(secs * 2))]
    hits, asked, repaired = [], None, None
    for i, pic in enumerate(seq):
        t = i / 2
        noisy = np.clip(pic + rng.normal(0, 2, pic.shape), 0, 255).astype(np.uint8)
        if any(e.kind == "dumping" for e in w.update(noisy, [], t)):
            hits.append(t)
        if w.needs_photo:
            w.needs_photo, asked = False, t
        if asked is not None and photo is not None and t - asked >= delay:
            pic = photo.pop(0) if isinstance(photo, list) else photo
            repaired, asked = w.repair_with_photo(pic), None
            if isinstance(photo, list) and not photo:
                photo = None
        elif asked is not None and photo is None and t - asked >= delay:
            w.photo_failed()
            asked = None
    return hits, repaired


hits, _ = run(night)
check(bool(hits), f"(without the photo check this pattern alerts: {hits})")
hits, share = run_photo(night, darker)
check(hits == [], f"background settled on broken video, photo repairs it: no alert ({hits}, repaired {share:.2f})")
hits, _ = run_photo(night[:2] + [(darker, 4), (item, 30)], darker, delay=8)   # photo taken before the drop, slow to arrive
check(bool(hits), f"item dropped while waiting for the photo: still alerts ({hits})")
hits, _ = run_photo(night[:2] + [(darker, 10), (item, 30)], darker)
check(bool(hits), f"item dropped after the repair: alerts ({hits})")
hits, share = run_photo(night, [ground, darker])          # first photo: light had changed again; retry works
check(hits == [], f"first photo unusable, fresh photo repairs it: no alert ({hits}, repaired {share:.2f})")
hits, _ = run_photo(night, [ground, ground, ground])
check(bool(hits), f"no usable photo after 3 tries: alerts as before ({hits})")
hits, _ = run_photo(night, None)
check(bool(hits), f"no photo from the camera: alerts as before, only later ({hits})")

print()
print("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED")
sys.exit(1 if failures else 0)
