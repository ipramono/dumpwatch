"""Runs the real watch loop on a made-up video: the dumpster is moved, left there, then
put back. Checks the "not in place" alert timing, that the dump zone follows it and comes
back, and that the move itself is not reported as dumping.

Run:  python tests/check_zone_follow.py      (about a minute; no AI model, nothing sent)
"""
import argparse
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dumpwatch  # noqa: E402

W, H, FPS = 1536, 576, 8
HOME_X, MOVE = 640, 260
failures = []


def check(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


rng = np.random.default_rng(3)
ground = cv2.resize(rng.integers(90, 150, (H // 8, W // 8, 3), dtype=np.uint8), (W, H),
                    interpolation=cv2.INTER_CUBIC)


def scene(dx, item=False):
    f = ground.copy()
    if item:                                     # a bag dumped beside the moved dumpster
        cv2.rectangle(f, (1150, 428), (1230, 466), (30, 30, 160), -1)
    x, y = HOME_X + dx, 250
    cv2.rectangle(f, (x, y), (x + 230, y + 150), (40, 110, 40), -1)
    for i in range(1, 4):
        cv2.line(f, (x, y + i * 37), (x + 230, y + i * 37), (20, 60, 20), 3)
    cv2.rectangle(f, (x - 4, y - 10), (x + 234, y), (30, 80, 30), -1)
    cv2.circle(f, (x + 25, y + 157), 10, (20, 20, 20), -1)
    cv2.circle(f, (x + 205, y + 157), 10, (20, 20, 20), -1)
    noise = rng.integers(-3, 4, f.shape, dtype=np.int16)
    return np.clip(f.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    video = tmp / "scene.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    # 0-20 s home, 20-130 s moved, item dumped beside it at 100 s, 130 s+ back home
    timeline = [(0, False)] * (20 * FPS) + [(MOVE, False)] * (80 * FPS) + \
               [(MOVE, True)] * (30 * FPS) + [(0, True)] * (90 * FPS)
    for dx, item in timeline:
        vw.write(scene(dx, item))
    vw.release()

    # dumpster outline and a zone around it (fractions of the frame)
    dpoly = [[(HOME_X - 6) / W, 236 / H], [(HOME_X + 236) / W, 236 / H],
             [(HOME_X + 236) / W, 420 / H], [(HOME_X - 6) / W, 420 / H]]
    zone = [[(HOME_X - 120) / W, 200 / H], [(HOME_X + 350) / W, 200 / H],
            [(HOME_X + 350) / W, 470 / H], [(HOME_X - 120) / W, 470 / H]]
    (tmp / "dumpster.json").write_text(json.dumps({"polygon": dpoly}))
    (tmp / "zone.json").write_text(json.dumps({"polygon": zone}))
    chk = dumpwatch.DumpsterCheck({}, tmp)
    chk.save_reference(scene(0), "day")

    cfg = dumpwatch.load_config(Path(__file__).resolve().parent.parent / "config.yaml")
    cfg["zone"]["polygon"] = zone
    cfg["camera"]["process_fps"] = FPS
    cfg["recording"]["folder"] = str(tmp / "events")
    cfg["dumpster"].update({"misplaced_minutes": 1, "quiet_seconds": 20, "zone_follows": True})
    dumpwatch.BASE = tmp

    cap = Capture()
    logging.getLogger("dumpwatch").addHandler(cap)
    logging.getLogger("dumpwatch").setLevel(logging.INFO)
    args = argparse.Namespace(source=str(video), show=False, debug_video=None, alarms=False, no_ai=True)
    dumpwatch.run(args, cfg)

    text = "\n".join(cap.lines)
    follow = [l for l in cap.lines if "follows the dumpster" in l]
    back = [l for l in cap.lines if "back at its normal place" in l]
    dumping = [l for l in cap.lines if l.startswith("DUMPING")]
    check(len(follow) == 1, f"zone followed the dumpster once ({len(follow)})")
    if follow:
        shift = float(follow[0].split("shift ")[1].split(",")[0])
        check(abs(shift * W - MOVE) < 0.2 * 230, f"zone shifted {shift * W:.0f} px (dumpster moved {MOVE})")
    check(len(back) == 1, f"zone went back when the dumpster returned ({len(back)})")
    times = [float(l.split("video_t=")[1].split("s")[0]) for l in dumping]
    check(any(100 <= x <= 115 for x in times), f"bag dumped beside the moved dumpster caught at {times}")
    check(all(100 <= x <= 115 for x in times), "moving the dumpster (away or back) was not reported as dumping")
    shutil.rmtree(tmp / "events", ignore_errors=True)

print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")
sys.exit(1 if failures else 0)
