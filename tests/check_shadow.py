"""Checks that a shadow coming or going is not taken for a dumped object, while real items still are
(2026-12-05 false alarm: the tenant's pickup drove off and the ground where its shadow was turned
bright). A shadow keeps the ground's own texture (grain, stains); an object covers it.
Uses made-up pictures.

Run:  python tests/check_shadow.py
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


H, W = 400, 500
rng = np.random.default_rng(1)


def texture(seed, mean, spread):
    r = np.random.default_rng(seed)
    t = cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3)
    t += 0.5 * cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 12) * 3
    t = (t - t.mean()) / t.std()
    return mean + spread * t


ground = np.dstack([texture(2, 110, 18)] * 3)                 # asphalt: grain + light/dark patches
SPOT = (slice(150, 260), slice(180, 330))                      # where things happen


def frame(base):
    noisy = base + rng.normal(0, 2, base.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def alerts(before, after, seconds=30):
    """Show `before` for 10 s, then `after`; True if DumpWatch alerts."""
    w = Watcher({"persist_seconds": 5, "min_object_size": 0.02, "diff_threshold": 30},
                (H, W), [(20, 20), (W - 20, 20), (W - 20, H - 20), (20, H - 20)])
    hit = False
    for i in range(int((10 + seconds) * 2)):
        t = i / 2
        hit |= any(e.kind == "dumping" for e in w.update(frame(before if t < 10 else after), [], t))
    return hit


shadowed = ground.copy()
shadowed[SPOT] *= 0.45                                          # pickup's shadow over the spot
check(not alerts(shadowed, ground), "shadow leaves (ground turns bright): no alert")
check(not alerts(ground, shadowed), "shadow arrives (ground turns dark): no alert")

soft = ground.copy()
yy, xx = np.mgrid[0:H, 0:W]
soft *= (0.5 + 0.5 * np.clip((xx - 180) / 150, 0, 1) + (yy < 150) + (yy > 260))[..., None].clip(0, 1)
check(not alerts(soft, ground), "soft-edged shadow leaves: no alert")

plain = ground.copy()
plain[SPOT] = (200, 200, 205)                                   # plain white box / mattress
check(alerts(ground, plain), "plain light item (box, mattress): alert")

textured = ground.copy()
textured[SPOT] = np.dstack([texture(7, 60, 30)] * 3)[SPOT] * (1.0, 0.8, 1.6)   # patterned sofa
check(alerts(ground, textured), "textured item (patterned sofa): alert")

dark = ground.copy()
dark[SPOT] = 55                                                 # dark item on asphalt, daytime
check(alerts(ground, dark), "dark plain item: alert")

dark_in_shadow = shadowed.copy()
dark_in_shadow[SPOT] = 160                                      # item left where the shadow was
check(alerts(shadowed, dark_in_shadow), "item left in a shadowed spot: alert")

print()
print("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED")
sys.exit(1 if failures else 0)
