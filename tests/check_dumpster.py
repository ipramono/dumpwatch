"""Checks the "dumpster not in its place" logic on made-up pictures.

Run:  python tests/check_dumpster.py
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dumpwatch  # noqa: E402

W, H = 4608, 1728
failures = []


def check(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


rng = np.random.default_rng(2)
ground = cv2.resize(rng.integers(90, 150, (H // 24, W // 24, 3), dtype=np.uint8), (W, H),
                    interpolation=cv2.INTER_CUBIC)


def scene(dx=0, present=True, gain=1.0, grey=False):
    f = ground.copy()
    if present:                                   # a green dumpster with lid lines and wheels
        x, y = 2000 + dx, 800
        cv2.rectangle(f, (x, y), (x + 700, y + 450), (40, 110, 40), -1)
        for i in range(1, 4):
            cv2.line(f, (x, y + i * 110), (x + 700, y + i * 110), (20, 60, 20), 8)
        cv2.rectangle(f, (x - 10, y - 30), (x + 710, y), (30, 80, 30), -1)
        cv2.circle(f, (x + 80, y + 470), 30, (20, 20, 20), -1)
        cv2.circle(f, (x + 620, y + 470), 30, (20, 20, 20), -1)
    f = np.clip(f.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    if grey:
        f = cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return f


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    chk = dumpwatch.DumpsterCheck({"check_seconds": 0}, folder)
    # outline clicked a little loosely around the dumpster, as a slanted 5-corner polygon
    chk.poly = [[x / W, y / H] for x, y in
                [(1985, 765), (2715, 765), (2720, 1200), (2600, 1310), (1990, 1290)]]
    chk.active = True
    check(chk.save_reference(scene()) == "day", "reference saved as day light")

    t = [0.0]

    def status(frame):
        t[0] += 1
        return chk.update(frame, t[0], quiet=True), chk.score

    for name, frame, want in [
        ("unchanged", scene(), "in_place"),
        ("darker (cloud / evening)", scene(gain=0.6), "in_place"),
        ("brighter (sun)", scene(gain=1.3), "in_place"),
        ("nudged 40 px (within tolerance)", scene(dx=40), "in_place"),
        ("moved 400 px to the right", scene(dx=400), "moved"),
        ("moved 500 px to the left", scene(dx=-500), "moved"),
        ("taken away", scene(present=False), "missing"),
    ]:
        got, score = status(frame)
        check(got == want, f"{name}: {got} (score {score:.2f}), expected {want}")

    # night (grey infrared picture): no night reference yet -> learned after 2 quiet minutes
    chk.update(scene(grey=True), 1000, quiet=True)
    chk.update(scene(grey=True), 1200, quiet=True)
    check("night" in chk.refs, "night reference learned after a quiet spell")
    got = chk.update(scene(grey=True, dx=450), 1300, quiet=True)
    check(got == "moved", f"night, moved: {got}")

    # 2026-12-09 23:39: broken video (mostly white) accepted as normal -> "missing"; the camera photo,
    # always whole, shows it in place -> no alert. assess() looks at a picture without changing anything.
    broken = scene()
    broken[700:, :] = 250
    before = (chk.status, chk.score, chk.found, dict(chk.spots))
    r_broken, r_photo = chk.assess(broken), chk.assess(scene())
    check(r_broken["status"] == "missing", f"broken white frame: {r_broken['status']} (score {r_broken['score']:.2f})")
    check(r_photo["status"] == "in_place", f"camera photo of the same moment: {r_photo['status']} (score {r_photo['score']:.2f})")
    check((chk.status, chk.score, chk.found, dict(chk.spots)) == before, "assess() changes nothing")
    check(chk.assess(scene(dx=450))["status"] == "moved", "photo of a really moved dumpster: still 'moved'")
    check(chk.assess(scene(present=False))["status"] == "missing", "photo without the dumpster: still 'missing'")
    gone = dumpwatch.DumpsterCheck({"check_seconds": 0}, folder)
    gone.poly, gone.active, gone.refs = chk.poly, True, {"day": chk.refs["day"]}
    check(gone.assess(scene(grey=True)) is None, "photo in a light with no stored look: no judgement (alert as before)")

    # alert timing: 10 min out of place, nobody around for 2 min -> one alert, then "back"
    a = dumpwatch.DumpsterAlerts({"misplaced_minutes": 10, "quiet_seconds": 120})
    out = [a.update("moved", s, last_visitor_t=0) for s in range(0, 700, 2)]
    check(out.count("misplaced") == 1, "one 'misplaced' alert after 10 minutes")
    check(out.index("misplaced") * 2 >= 600, "not before 10 minutes")
    check(a.recently_moved(700), "dumping changes ignored right after a move")
    out = [a.update("in_place", s, last_visitor_t=0) for s in range(700, 800, 2)]
    check(out.count("back") == 1, "one 'back in place' note")
    b = dumpwatch.DumpsterAlerts({"misplaced_minutes": 10})
    out = [b.update("missing", s, last_visitor_t=s) for s in range(0, 1200, 2)]
    check("misplaced" not in out, "no alert while the truck / people are still there")
    check(not b.recently_moved(1200), "'missing' (maybe blocked by dumped items) does not hide dumping")

# a dumping blob inside the dumpster outline vs. next to it
poly = [np.array([(1985, 765), (2715, 765), (2720, 1200), (2600, 1310), (1990, 1290)])]
check(dumpwatch._share_in_polygons((2100, 900, 2400, 1100), poly) > 0.9, "blob on the dumpster counts as dumpster")
check(dumpwatch._share_in_polygons((2800, 1100, 3100, 1300), poly) == 0, "blob beside the dumpster does not")

print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")
sys.exit(1 if failures else 0)
