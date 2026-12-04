"""One-click dumpster setup with SAM ("Segment Anything").

python dumpwatch.py --setup-dumpster

1. Full camera view: click once on the dumpster.
2. Zoomed view: the AI outlines the dumpster. Click to add a missed part,
   right-click (or Shift+click) to remove a wrong part, U = undo, Enter = accept.
3. The dump zone is proposed: the ground around the dumpster plus the dumpster itself.
   + / - = bigger / smaller, Enter = save it, M = draw the zone by hand, S = keep the old zone.

Saves dumpster.json (outline), dumpster_ref_<day|night>.png and zone.json.
SAM only runs here, never while watching.
"""
import json
import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("dumpwatch.setup")
VIEW_H = 900            # zoomed window height on screen


def _contour_polygon(mask, eps=0.004):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    return cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True).reshape(-1, 2)


class Segmenter:
    def __init__(self, model_name: str):
        from ultralytics import SAM
        print(f"Loading {model_name} (first time: ~160 MB download)...")
        self.model = SAM(model_name)

    def __call__(self, img, points, labels):
        r = self.model(img, points=[[list(map(int, p)) for p in points]], labels=[labels], verbose=False)[0]
        if r.masks is None or len(r.masks.data) == 0:
            return None
        m = r.masks.data[0].cpu().numpy().astype(np.uint8)
        if m.shape != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        return m


def _pick_point(frame, title):
    """Full view: one click. Returns (x, y) in full-frame pixels, or None."""
    scale = min(1.0, 1280 / frame.shape[1])
    disp = cv2.resize(frame, None, fx=scale, fy=scale)
    got = []

    def click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            got.append((int(x / scale), int(y / scale)))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    while not got:
        cv2.imshow(title, disp)
        if (cv2.waitKey(30) & 0xFF) == 27:
            break
    cv2.destroyWindow(title)
    return got[0] if got else None


def _crop_box(frame, x, y):
    H, W = frame.shape[:2]
    cw = min(W, max(1536, W // 3))
    x0 = int(np.clip(x - cw // 2, 0, W - cw))
    return x0, 0, x0 + cw, H


def _overlay(img, mask, color, alpha=0.45):
    out = img.copy()
    if mask is not None and mask.any():
        m = mask > 0
        out[m] = (out[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
        poly = _contour_polygon(mask)
        if poly is not None:
            cv2.polylines(out, [poly.astype(np.int32)], True, color, 3)
    return out


def _outline_dumpster(seg, crop, first_pt, title):
    """Zoomed view with SAM. Returns the dumpster mask (crop size) or None."""
    s = VIEW_H / crop.shape[0]
    disp = cv2.resize(crop, None, fx=s, fy=s)
    pts, labels = [first_pt], [1]
    state = {"mask": seg(crop, pts, labels), "dirty": False}

    def click(ev, x, y, flags, *_):
        p = (x / s, y / s)
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append(p)
            labels.append(0 if flags & cv2.EVENT_FLAG_SHIFTKEY else 1)
            state["dirty"] = True
        elif ev == cv2.EVENT_RBUTTONDOWN:
            pts.append(p)
            labels.append(0)
            state["dirty"] = True

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    while True:
        if state["dirty"]:
            state["mask"], state["dirty"] = seg(crop, pts, labels), False
        m = state["mask"]
        view = _overlay(disp, cv2.resize(m, (disp.shape[1], disp.shape[0]), interpolation=cv2.INTER_NEAREST)
                        if m is not None else None, (0, 200, 0))
        for p, lab in zip(pts, labels):
            cv2.circle(view, (int(p[0] * s), int(p[1] * s)), 7, (255, 80, 0) if lab else (0, 0, 255), -1)
        cv2.imshow(title, view)
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10) and m is not None and m.any():
            break
        if k in (ord("u"), ord("U")) and len(pts) > 1:
            pts.pop(); labels.pop(); state["dirty"] = True
        if k == 27:
            m = None
            break
    cv2.destroyWindow(title)
    return m


def _ground_mask(seg, crop, dmask):
    """Ask SAM for the ground just below/around the dumpster's base."""
    ys, xs = np.nonzero(dmask)
    x0, x1, y1 = xs.min(), xs.max(), ys.max()
    w, h = x1 - x0, ys.max() - ys.min()
    H, W = crop.shape[:2]
    cand = [((x0 + x1) / 2, y1 + 0.25 * h), (x0 - 0.3 * w, y1 + 0.05 * h), (x1 + 0.3 * w, y1 + 0.05 * h)]
    pts = [(x, y) for x, y in cand if 0 <= x < W and 0 <= y < H and not dmask[int(y), int(x)]]
    if not pts:
        return None
    return seg(crop, pts, [1] * len(pts))


def _zone_from(dmask, ground, grow, scale=4):
    """Dumpster mask grown by grow x its width, cut to the ground. Worked out on a 1/scale copy
    (a big round dilation at full size takes ~20 s on the PC's CPU), returned at full size."""
    full = dmask.shape[1], dmask.shape[0]
    small = (max(1, full[0] // scale), max(1, full[1] // scale))
    shrink = lambda m: cv2.resize(m.astype(np.uint8), small, interpolation=cv2.INTER_NEAREST)
    d = shrink(dmask)
    if not d.any():
        d = cv2.resize(dmask.astype(np.uint8), small, interpolation=cv2.INTER_AREA)
        d = (d > 0).astype(np.uint8)
    ys, xs = np.nonzero(d)
    w = xs.max() - xs.min()
    r = max(2, int(w * grow))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    around = cv2.dilate(d, k)
    if ground is not None:
        g = shrink(ground)
        if g.sum() > 0.2 * (around.sum() - d.sum()):
            around = cv2.bitwise_and(around, cv2.bitwise_or(g, d))      # only ground + dumpster
    # keep the piece that touches the dumpster, smoothed
    c = max(3, 31 // scale) | 1
    around = cv2.morphologyEx(around, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c, c)))
    n, lab = cv2.connectedComponents(around)
    keep = set(np.unique(lab[d > 0])) - {0}
    z = np.isin(lab, list(keep)).astype(np.uint8)
    return cv2.resize(z, full, interpolation=cv2.INTER_NEAREST)


def _propose_zone(seg, crop, dmask, title, grow=0.75):
    """Returns ("save", mask) | ("manual", None) | ("skip", None)."""
    ground = _ground_mask(seg, crop, dmask)
    s = VIEW_H / crop.shape[0]
    disp = cv2.resize(crop, None, fx=s, fy=s)
    small_d = cv2.resize(dmask, (disp.shape[1], disp.shape[0]), interpolation=cv2.INTER_NEAREST)
    cv2.namedWindow(title)
    zone = None
    while True:
        if zone is None:
            zone = _zone_from(dmask, ground, grow)
        view = _overlay(disp, cv2.resize(zone, (disp.shape[1], disp.shape[0]), interpolation=cv2.INTER_NEAREST),
                        (0, 255, 255), 0.3)
        view = _overlay(view, small_d, (0, 200, 0), 0.0)
        cv2.putText(view, f"zone size {grow:.2f} x dumpster width   + / -   Enter=save  M=draw by hand  S=keep old",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(title, view)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("+"), ord("=")):
            grow, zone = min(3.0, grow + 0.25), None
        elif k in (ord("-"), ord("_")):
            grow, zone = max(0.25, grow - 0.25), None
        elif k in (13, 10):
            cv2.destroyWindow(title)
            return "save", zone
        elif k in (ord("m"), ord("M")):
            cv2.destroyWindow(title)
            return "manual", None
        elif k in (ord("s"), ord("S"), 27):
            cv2.destroyWindow(title)
            return "skip", None


def _to_fractions(mask, box, frame_shape):
    """Crop mask -> polygon as fractions of the full frame."""
    poly = _contour_polygon(mask)
    x0, y0 = box[:2]
    H, W = frame_shape[:2]
    return [[round((x + x0) / W, 4), round((y + y0) / H, 4)] for x, y in poly]


def setup_dumpster_sam(frame, folder: Path, model_name: str, check_cls, click_polygon):
    """Returns "saved", "cancelled", or None if SAM is unavailable (caller falls back).
    check_cls = DumpsterCheck (to store reference pictures)."""
    try:
        seg = Segmenter(model_name)
    except Exception as e:
        print(f"SAM could not be loaded ({e}); falling back to clicking corners.")
        return None
    pt = _pick_point(frame, "Click ONCE on the dumpster (Esc = cancel)")
    if pt is None:
        print("Cancelled")
        return "cancelled"
    box = _crop_box(frame, *pt)
    crop = frame[box[1]:box[3], box[0]:box[2]]
    dmask = _outline_dumpster(seg, crop, (pt[0] - box[0], pt[1] - box[1]),
                              "Dumpster outline: click=add, right/Shift-click=remove, U=undo, Enter=OK, Esc=cancel")
    if dmask is None:
        print("Cancelled")
        return "cancelled"
    poly = _to_fractions(dmask, box, frame.shape)
    (folder / "dumpster.json").write_text(json.dumps({"polygon": poly}))
    for old in folder.glob("dumpster_ref_*.png"):
        old.unlink()
    mode = check_cls({}, folder).save_reference(frame)
    print(f"Saved dumpster outline ({len(poly)} corners) and the {mode}-light reference picture.")

    action, zmask = _propose_zone(seg, crop, dmask, "Dump zone (yellow) around the dumpster (green)")
    if action == "save":
        zpoly = _to_fractions(zmask, box, frame.shape)
        (folder / "zone.json").write_text(json.dumps({"polygon": zpoly}))
        cv2.imwrite(str(folder / "zone_snapshot.jpg"), frame)
        print(f"Saved zone.json ({len(zpoly)} corners).")
    elif action == "manual":
        pts = click_polygon(frame, "Click the corners of the dump zone. Enter = save, U = undo, Esc = cancel")
        if pts:
            (folder / "zone.json").write_text(json.dumps({"polygon": pts}))
            print("Saved zone.json (drawn by hand).")
    else:
        print("Kept the old zone.json.")
    return "saved"
