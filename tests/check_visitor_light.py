"""Checks that a visitor standing in the picture while the lighting changes is never learned into the background.

2026-12-11 21:38: the floodlight came on just as a tenant walked up to the recycling bins. The background
followed the picture while the light settled and so took the tenant in; when they stepped aside, the bare
dumpster panel behind them looked new and alerted. The same flaw would hide an item put down during the
switch (it would become the normal look). Now the spots a visitor covers during a settle stay "unknown" and get
the last photo-confirmed empty look (same light) once the visitor steps off them.
Made-up pictures at the PC's real rate of 2 frames/s.

Run:  python tests/check_visitor_light.py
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
rng = np.random.default_rng(5)
g = cv2.GaussianBlur(rng.normal(90, 35, (H, W)).astype(np.float32), (0, 0), 3)
dark = np.dstack([np.clip(g, 0, 255)] * 3).astype(np.uint8)                 # infrared: grey
lit = np.clip(dark.astype(np.float32) * [1.2, 1.4, 1.7] + 25, 0, 255).astype(np.uint8)   # floodlight: colour
ZONE = [(10, 150), (W - 10, 150), (W - 10, H - 10), (10, H - 10)]
A, B = (90, 160, 140, 250), (260, 160, 310, 250)                            # where the person stands


class Person:
    cls, name = 0, "person"

    def __init__(self, box):
        self.box = box


def scene(base, person=None, item=False):
    pic = base.copy()
    if item:
        pic[215:255, 85:145] = (30, 60, 200)                                 # a bag at their feet
    if person:
        x1, y1, x2, y2 = person
        pic[y1:y2, x1:x2] = (50, 70, 60)
        if item and person == A:
            pic[215:255, 85:145] = (30, 60, 200)                             # held in front of them
    return pic


boxes = []                                          # where the last run's alerts were


def run(steps, fixed=True):
    """steps: list of (base, person box or None, item, seconds). The camera photo arrives 2 s after the
    watcher asks and shows the scene as it is then. Returns times of dumping alerts."""
    w = Watcher({"persist_seconds": 5, "min_object_size": 0.02, "diff_threshold": 30}, (H, W), ZONE)
    w.use_photo = True
    if not fixed:                                   # the old behaviour, to show the test catches it
        w.fill_unknown = lambda img, occ: None
    seq = [(b, p, it) for b, p, it, secs in steps for _ in range(int(secs * 2))]
    hits, asked = [], None
    boxes.clear()
    for i, (base, person, item) in enumerate(seq):
        t = i / 2
        pic = scene(base, person, item)
        noisy = np.clip(pic + rng.normal(0, 2, pic.shape), 0, 255).astype(np.uint8)
        for e in w.update(noisy, [Person(person)] if person else [], t):
            if e.kind == "dumping":
                hits.append(t)
                boxes.extend(e.boxes)
        if not fixed:
            w.unknown[:] = False
        if w.needs_photo:
            w.needs_photo, asked = False, t
        if asked is not None and t - asked >= 2:
            w.repair_with_photo(pic)
            asked = None
    return hits


flood_before = [(dark, None, False, 20), (lit, None, False, 30), (dark, None, False, 30)]   # car passes: photo-
                                                                                            # confirmed lit look
tenant = [(lit, A, False, 8), (lit, B, False, 10), (lit, None, False, 30)]                  # 21:38: walks up as the
                                                                                            # light comes on
hits = run(flood_before + tenant, fixed=False)
check(bool(hits), f"(old behaviour: the spot the tenant stepped off alerts: {hits})")
hits = run(flood_before + tenant)
check(hits == [], f"tenant there while the floodlight came on, then left: no alert ({hits})")
hits = run([(dark, None, False, 30)] + tenant)
check(hits == [], f"same, with no photo-confirmed look for this light yet: no alert ({hits})")

dumper = [(lit, A, True, 8), (lit, B, True, 10), (lit, None, True, 30)]                     # puts a bag down during
hits = run(flood_before + dumper)                                                           # the switch
on_bag = any(x < 145 and x + w > 85 and y < 255 and y + h > 215 for x, y, w, h in boxes)
check(bool(hits) and on_bag, f"bag put down where they stood during the light change: alert at the bag "
      f"({hits}, {boxes})")

after = [(lit, A, False, 8), (lit, B, False, 10), (lit, None, False, 10), (lit, B, False, 4),
         (lit, None, True, 30)]
hits = run([(dark, None, False, 30)] + after)
check(bool(hits), f"bag left after the light settled: alert as before ({hits})")

# 2026-12-17: at night there was rarely a photo-confirmed floodlight look (16-32 h old copies): the floodlight comes
# on mostly when someone is there. Now a photo is taken once a visitor has gone and nothing new waits to alert,
# so the next visitor's light change has a fresh look to compare with.
first_visit = [(dark, None, False, 30), (lit, A, False, 8), (lit, None, False, 30), (dark, None, False, 30)]
saved = Watcher.AFTER_VISIT_S
Watcher.AFTER_VISIT_S = 1e9                       # (as before: no photo after a visit)
hits = run(first_visit + dumper)
check(hits == [] or not any(x < 145 and x + w > 85 and y < 255 and y + h > 215 for x, y, w, h in boxes),
      f"(before: no floodlight look yet, the bag put down during the 2nd visitor's switch is missed: {hits})")
Watcher.AFTER_VISIT_S = saved
hits = run(first_visit + dumper)
on_bag = any(x < 145 and x + w > 85 and y < 255 and y + h > 215 for x, y, w, h in boxes)
check(bool(hits) and on_bag, f"photo after the 1st visit gives a floodlight look: 2nd visitor's bag alerts ({hits})")
hits = run(first_visit + tenant)
check(hits == [], f"... and a 2nd visitor who leaves nothing: no alert ({hits})")
left = [(lit, A, False, 8), (lit, B, False, 6), (lit, None, True, 40)]   # bag appears as they leave
hits = run(flood_before + left)
check(bool(hits), f"bag left as the visitor goes: alerts before any after-visit photo could learn it ({hits})")

print()
print("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED")
sys.exit(1 if failures else 0)
