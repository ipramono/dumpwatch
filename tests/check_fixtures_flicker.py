"""Checks that something the AI sees only now and then in the same place becomes scenery, so it does not count
as a visitor for hours.

2026-12-17 09:34: the garbage truck left the dumpster out of place. The blue recycling bins next to its spot were
read as a "truck" for a second every few seconds. Detections were forgotten 5 s after they vanished, so each
flicker came back as a new visitor; the "dumpster out of place" alert needs 2 min with nobody around and never
went out (3 h, until the owner fixed the zone by hand). Same cause: the routine photo check (needs 60 s with
nobody around) rarely ran, so the photo-confirmed empty looks were 16-32 h old.
Made-up detections at the PC's real rate of about 2 frames/s.

Run:  python tests/check_fixtures_flicker.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dumpwatch import Det, Fixtures  # noqa: E402

failures = []


def check(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


D = {"fixture_seconds": 30, "startup_seconds": 5, "parked_vehicle_seconds": 600}
BINS = (274, 239, 374, 348)


def visitor_times(frames):
    """frames: list of (t, [Det, ...]). Returns the times at which any vehicle still counted as a visitor."""
    fx = Fixtures(D)
    fx.filter([], 0.0)                         # start with an empty view, so nothing counts as there from the start
    out = []
    for t, dets in frames:
        active, _ = fx.filter(dets, t)
        if active:
            out.append(t)
    return out, fx


# The bins read as "truck" for 1 s (2 frames) every 8 s, for 5 minutes
flicker = [(i / 2, [Det(7, BINS, 0.4)] if (i / 2) % 8 < 1 else []) for i in range(20, 600)]
seen, _ = visitor_times(flicker)
check(seen and max(seen) < 60, f"bins flickering as a truck: scenery after ~30 s, not a visitor for 5 min "
                               f"(last counted as visitor at {max(seen) if seen else '-'} s)")
quiet = 300 - max(seen) if seen else 300
check(quiet >= 120, f"... so the 2 min with nobody around (dumpster out of place alert) is reached ({quiet:.0f} s)")

# A car driving through the lot: a visitor the whole time it is there
drive = [(10 + i / 2, [Det(2, (20 + 12 * i, 50, 120 + 12 * i, 110), 0.8)]) for i in range(30)]
seen, _ = visitor_times(drive)
check(len(seen) == 30, f"car driving through: a visitor in every frame ({len(seen)} of 30)")

# A car seen only now and then while it drives through (the AI misses frames): still a visitor
gappy = [(10 + i / 2, [Det(2, (20 + 12 * i, 50, 120 + 12 * i, 110), 0.8)] if i % 3 == 0 else []) for i in range(30)]
seen, _ = visitor_times(gappy)
check(len(seen) == 10, f"car driving through, seen in 1 of 3 frames: a visitor each time ({len(seen)} of 10)")

# A parked car (scenery) that drives away is still reported as gone, so its spot is relearned
CAR = (20, 150, 120, 300)
fx = Fixtures(D)
fx.filter([], 0.0)
left_at = None
for i in range(2, 2600):
    t = i / 2
    _, left = fx.filter([Det(2, CAR, 0.9)] if t < 1200 else [], t)
    if left and left_at is None:
        left_at = t
check(left_at is not None and 1200 < left_at < 1210, f"long-parked car leaves: its spot is reported (at {left_at} s)")

print()
print("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED")
sys.exit(1 if failures else 0)
