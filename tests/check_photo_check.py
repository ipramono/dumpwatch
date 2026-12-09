"""Photo check before a dumping alert (PhotoCheck), on made-up pictures.

The camera's still photo (one complete JPEG) is compared with the video at the spot where the
"object" was seen: real objects are in both; broken video (lost Wi-Fi data) is not in the photo.
Run:  python tests/check_photo_check.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dumpwatch as dw  # noqa: E402

H, W = 600, 1600
rng = np.random.default_rng(3)
GROUND = cv2.GaussianBlur(rng.integers(60, 140, (H, W, 3), dtype=np.uint8), (7, 7), 0)   # gravel/asphalt
BOX = (700, 300, 160, 120)                                                              # x, y, w, h


def with_(img, fill):
    out = img.copy()
    x, y, w, h = BOX
    out[y:y + h, x:x + w] = fill(out[y:y + h, x:x + w])
    return out


CHAIR = with_(GROUND, lambda r: cv2.GaussianBlur(rng.integers(0, 255, r.shape, dtype=np.uint8), (3, 3), 0))
MATTRESS = with_(GROUND, lambda r: np.full_like(r, 225))                      # flat white object
BLACK_BLOCK = with_(GROUND, lambda r: np.full_like(r, 15))                    # broken video, like 14:26
PATTERN = with_(GROUND, lambda r: np.tile(np.array([[200, 240], [240, 200]], np.uint8).repeat(8, 0).repeat(8, 1),
                                          (r.shape[0] // 16 + 1, r.shape[1] // 16 + 1))[:r.shape[0], :r.shape[1], None]
                .repeat(3, 2))                                                # broken video, like 13:56


class FullView:
    """The whole frame is the analysis view (the real View crops and zooms; not needed here)."""
    size = (W, H)

    @staticmethod
    def crop(frame):
        return frame


def jpeg(img, brighter=1.0):
    img = np.clip(img.astype(np.float32) * brighter, 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def person_at_spot(_pic):
    x, y, w, h = BOX
    return [dw.Det(0, (x + 20, y - 100, x + 90, y + h), 0.8)]


def fail():
    raise TimeoutError("camera did not answer")


fails = 0


def check(name, video, photo_bytes=None, want=True, detector=None, fetch=None):
    global fails
    pc = dw.PhotoCheck(fetch or (lambda: photo_bytes), detector)
    ok, why = pc.confirms(FullView, video, [BOX])
    good = ok == want
    fails += not good
    print(("ok  " if good else "FAIL") + f"  {name}: {'alert' if ok else 'no alert'} ({why})")


check("real object, in video and photo", CHAIR, jpeg(CHAIR), True)
check("real object, photo a bit brighter (seconds later)", CHAIR, jpeg(CHAIR, 1.12), True)
check("flat white mattress, in video and photo", MATTRESS, jpeg(MATTRESS), True)
check("black block in video only (broken)", BLACK_BLOCK, jpeg(GROUND), False)
check("gray pattern in video only (broken)", PATTERN, jpeg(GROUND), False)
check("white area in video only (broken)", MATTRESS, jpeg(GROUND), False)
check("person standing at the spot in the photo", CHAIR, jpeg(GROUND), True, detector=person_at_spot)


def truck_at_spot(_pic):
    """The dumpster/bins misread as a "truck" in daylight (2026-12-09)."""
    x, y, w, h = BOX
    return [dw.Det(7, (x - 30, y - 30, x + w + 30, y + h + 30), 0.6)]


check("dumpster read as a truck in the photo, video broken: no alert", CHAIR, jpeg(GROUND), False,
      detector=truck_at_spot)
check("camera does not answer: alert anyway", BLACK_BLOCK, want=True, fetch=fail)
check("camera sends garbage bytes: alert anyway", BLACK_BLOCK, b"not a jpeg", True)
small = cv2.resize(CHAIR, (W // 2, H // 2))
check("photo smaller than the video (other resolution)", CHAIR, jpeg(small), True)

print("ALL OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
