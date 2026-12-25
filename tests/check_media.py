"""Checks that DumpWatch's evidence files come out right at the Reolink's full size.

Run:  python tests/check_media.py
It makes fake 4608x1728 camera frames, records a clip through the real Recorder,
reads it back, and checks the phone photo and old-file cleanup. Nothing is sent.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import alarms  # noqa: E402
import dumpwatch  # noqa: E402

W, H, FPS = 4608, 1728, 8
PRE, POST = 3, 5
failures = []


def check(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


def fake_frame(i, base):
    f = base.copy()
    x = 1000 + i * 20
    cv2.rectangle(f, (x, 900), (x + 300, 1300), (40, 80, 200), -1)       # something moving
    noise = np.random.randint(-6, 7, f.shape, dtype=np.int16)            # sensor noise
    return np.clip(f.astype(np.int16) + noise, 0, 255).astype(np.uint8)


rng = np.random.default_rng(1)
base = cv2.resize(rng.integers(60, 200, (H // 16, W // 16, 3), dtype=np.uint8), (W, H),
                  interpolation=cv2.INTER_CUBIC)

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    problems = []
    rec = dumpwatch.Recorder({"pre_seconds": PRE, "post_seconds": POST}, FPS, folder,
                             on_problem=problems.append)
    t = 0.0
    n = 0
    for i in range(PRE * FPS):                     # fill the "before" buffer
        rec.add(fake_frame(n, base), t); n += 1; t += 1 / FPS
    clip = rec.start("test_dumping", t, (H, W, 3))
    while rec.recording:                  # record until post_seconds is over
        rec.add(fake_frame(n, base), t); n += 1; t += 1 / FPS
    for _ in range(100):                           # wait for the read-back check
        time.sleep(0.1)
        if not any(th.name not in ("MainThread", "recorder") and th.is_alive() for th in __import__("threading").enumerate()):
            break

    cap = cv2.VideoCapture(str(clip))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    codec = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
    cap.release()
    mb = clip.stat().st_size / 1e6 if clip.exists() else 0
    seconds = n / FPS
    check(clip.exists(), f"clip saved ({clip.name})")
    check(ok and first.shape[1] <= 2560, f"clip readable, {first.shape[1] if ok else '?'} px wide")
    check(codec.lower() in ("avc1", "h264"), f"clip is H.264 (got {codec})")
    check(frames >= 0.95 * n, f"clip complete: {frames} of {n} frames")
    check(mb / seconds * 60 < 50, f"clip size {mb:.1f} MB for {seconds:.0f} s "
                                  f"(~{mb / seconds * 60:.0f} MB a minute, limit 50)")
    check(not problems, f"no recording problems reported {problems or ''}")

    snap = folder / "test.jpg"
    check(cv2.imwrite(str(snap), fake_frame(0, base), [cv2.IMWRITE_JPEG_QUALITY, 90]), "full-size snapshot saved")
    photo = alarms._push_photo(snap)
    kb = len(photo) / 1024 if photo else 0
    img = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR) if photo else None
    check(img is not None and img.shape[1] <= 1920, "phone photo decodes and is at most 1920 wide")
    check(0 < kb < 1500, f"phone photo {kb:.0f} KB (ntfy.sh refuses large attachments)")

    # A slow PC: frames arrive 3 a second though process_fps asks for 8. The clip must still
    # play at real speed, and the "before" buffer must hold pre_seconds of time, not of frames.
    SLOW, PRE2 = 3.0, 6
    rec2 = dumpwatch.Recorder({"pre_seconds": PRE2, "post_seconds": 4}, FPS, folder)
    t = 1_796_000_000.0                             # live streams use wall-clock time
    for i in range(int(10 * SLOW)):                 # 10 s of frames, more than pre_seconds
        rec2.add(fake_frame(i, base), t); t += 1 / SLOW
    before = rec2.recent()
    span = before[-1][0] - before[0][0]
    check(PRE2 - 1 <= span <= PRE2, f"'before' buffer holds {span:.1f} s (pre_seconds={PRE2}) on a slow PC")
    real_s = span + 1 / SLOW
    clip2 = rec2.start("slow_dumping", t, (H, W, 3))
    while rec2.recording:
        rec2.add(fake_frame(0, base), t); real_s += 1 / SLOW; t += 1 / SLOW
    time.sleep(1)
    cap = cv2.VideoCapture(str(clip2))
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    check(abs(dur - real_s) / real_s < 0.15, f"slow-PC clip plays at real speed ({dur:.1f} s for {real_s:.1f} s)")

    # The PC slows down while it handles an alert (photo check, AI check): 'before' frames came
    # 2.3 a second, the ones after only 2.0. The whole clip must still play at real speed
    # (2026-12-24: it played ~13% fast), and it only appears under its name once complete.
    rec3 = dumpwatch.Recorder({"pre_seconds": 6, "post_seconds": 10}, FPS, folder)
    t = 1_797_000_000.0
    for i in range(int(8 * 2.3)):
        rec3.add(fake_frame(i, base), t); t += 1 / 2.3
    t_first = rec3.recent()[0][0]
    clip3 = rec3.start("slowdown_dumping", t, (H, W, 3))
    rec3.add(fake_frame(0, base), t); t += 1 / 2.0
    rec3._drain()
    check(not clip3.exists(), "clip not under its own name while still being written")
    while rec3.recording:
        rec3.add(fake_frame(0, base), t); t_last = t; t += 1 / 2.0
    time.sleep(1.5)
    cap = cv2.VideoCapture(str(clip3))
    n3 = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    dur3 = n3 / cap.get(cv2.CAP_PROP_FPS) if n3 else 0
    cap.release()
    real3 = (t_last - t_first) * n3 / max(1, n3 - 1)
    check(clip3.exists() and not (folder / ".slowdown_dumping.mp4").exists(), "finished clip published, temp file gone")
    check(abs(dur3 - real3) / real3 < 0.05, f"clip with a slowdown plays at real speed ({dur3:.1f} s for {real3:.1f} s)")

    # Quick phone clip from the "before" frames
    fps2 = dumpwatch.Recorder.measured_fps(before, FPS)
    t0 = time.time()
    pc = dumpwatch.phone_clip(before, folder / "quick_phone.mp4", fps2)
    took = time.time() - t0
    check(pc is not None and pc.exists(), f"quick phone clip made in {took:.1f} s")
    if pc:
        cap = cv2.VideoCapture(str(pc))
        ok, f = cap.read()
        pdur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        pmb = pc.stat().st_size / 1e6
        check(ok and f.shape[1] <= 1280, f"phone clip readable, {f.shape[1] if ok else '?'} px wide")
        check(abs(pdur - (span + 1 / SLOW)) < 1.0, f"phone clip covers {pdur:.1f} s (real {span:.1f} s)")
        check(pmb < 10, f"phone clip {pmb:.1f} MB for {pdur:.0f} s (ntfy.sh limit 15 MB)")

    old = folder / "old_dumping.mp4"
    old.write_bytes(b"x")
    os.utime(old, (time.time() - 100 * 86400,) * 2)
    dumpwatch.Recorder({"keep_days": 90}, FPS, folder)
    check(not old.exists() and clip.exists(), "files older than keep_days deleted, new ones kept")

print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")
sys.exit(1 if failures else 0)
