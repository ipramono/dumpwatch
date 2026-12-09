"""Checks that an opened car door and a dog are not taken for dumped objects, while things on the
dumpster still count (2026-12-05 false alarm: the tenant's pickup parked beside the dumpster opened
its door into the zone, and their dog on a leash sat there). Uses made-up AI detections.

Run:  python tests/check_car_door.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dumpwatch  # noqa: E402
from dumpwatch import Det, Fixtures  # noqa: E402

failures = []


def check(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


TRUCK, BUS, DOG = 7, 5, 16
PICKUP = (0, 325, 165, 870)            # parked beside the dumpster (working-image pixels)
DOOR_OPEN = (0, 327, 260, 869)         # same pickup, driver's door open
DUMPSTER = (391, 470, 556, 653)        # the dumpster, which the AI also calls "truck"
protect = np.zeros((872, 630), np.uint8)
protect[470:653, 391:556] = 255        # where the dumpster is


def run(frames, protect=protect):
    """frames: list of detection lists, one per second. Returns active detections per second."""
    f = Fixtures({"fixture_seconds": 30, "startup_seconds": 5}, protect)
    return [f.filter(dets, float(t))[0] for t, dets in enumerate(frames)]


def strip(dets):
    return [tuple(int(v) for v in d.box) for d in dets if d.cls in dumpwatch.VEHICLE_CLASSES]


parked = [[Det(TRUCK, PICKUP, 0.6), Det(TRUCK, DUMPSTER, 0.4)]] * 40

out = run(parked + [[Det(TRUCK, DOOR_OPEN, 0.6), Det(TRUCK, DUMPSTER, 0.4)]] * 60)
check(strip(out[39]) == [], "parked pickup and dumpster are scenery (not hidden)")
door = strip(out[60])
check(door == [(165, 327, 260, 869)], f"door open: only the part it added is hidden ({door})")
check(all(strip(o) == door for o in out[40:]), "stays hidden while the door is open for a minute")

out = run(parked + [[Det(TRUCK, PICKUP, 0.6), Det(TRUCK, DUMPSTER, 0.4)]] * 10)
check(all(strip(o) == [] for o in out[40:]), "door closed again: nothing hidden")

# The AI sometimes also reports the opened pickup as a "bus": that duplicate must not take over
out = run(parked + [[Det(BUS, DOOR_OPEN, 0.5), Det(TRUCK, DOOR_OPEN, 0.6), Det(TRUCK, DUMPSTER, 0.4)]] * 60)
check(all((165, 327, 260, 869) in strip(o) for o in out[40:]),
      "door open with a duplicate 'bus' report: still only the door part is hidden")

# Something dumped against the dumpster widens the dumpster's "truck" box: must NOT be hidden
grown_dumpster = (330, 470, 556, 700)
out = run(parked + [[Det(TRUCK, PICKUP, 0.6), Det(TRUCK, grown_dumpster, 0.4)]] * 20)
check(all(strip(o) == [] for o in out[40:]), "item against the dumpster widens its box: not hidden")

dog = [Det(DOG, (244, 485, 309, 574), 0.9)]
out = run(parked + [parked[0] + dog] * 60)
check(all(any(d.cls == DOG for d in o) for o in out[40:]), "a dog sitting still is never scenery")

print()
print("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED")
sys.exit(1 if failures else 0)
