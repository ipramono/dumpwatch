"""Is the building's Wi-Fi good enough for DumpWatch? Run on the PC (over SSH), in ~/dumpwatch:

    .venv/bin/python deploy/wifi-check.py               # 30 minutes
    .venv/bin/python deploy/wifi-check.py --minutes 5   # quick look
    options: --keep-dumpwatch (don't pause the service), --no-notify (no phone summary)

While it runs, DumpWatch is paused (sudo rule from deploy/sudo-rule.sh) so the network carries
the camera video once, exactly as DumpWatch would; it is started again at the end, also on Ctrl-C.
It measures:
  - the camera video (main stream, decoded like DumpWatch): frame rate, freezes, reconnects,
    decoding errors (smeared/grey frames come from lost Wi-Fi packets)
  - ping to the camera, the router and the internet: loss and delay
  - the PC's Wi-Fi signal and link speed, and the camera's own Wi-Fi signal (its API)
  - the internet upload: the summary is sent to the phone with a full-size camera photo
It keeps the healthchecks.io check-in going while DumpWatch is paused.
The report is printed and saved as wifi-check-<time>.txt.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;10000000|tls_verify;0")


# ---------------------------------------------------------------- video reader (child process)
def reader(url: str, seconds: float):
    """Prints one line a second: 'tick <frames>' ; 'lost' / 'open' on reconnects.
    FFmpeg's own decoding errors go to stderr, which the parent counts."""
    import cv2
    end = time.time() + seconds
    while time.time() < end:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            print("fail", flush=True)
            time.sleep(3)
            continue
        print("open", flush=True)
        n, sec = 0, time.time()
        while time.time() < end:
            ok, _ = cap.read()
            if not ok:
                print("lost", flush=True)
                break
            n += 1
            if time.time() - sec >= 1:
                print(f"tick {n} {time.time() - sec:.3f}", flush=True)
                n, sec = 0, time.time()
        cap.release()


class Video:
    ERR = re.compile(r"error|corrupt|missing|could not find ref|concealing|missed|invalid", re.I)

    def __init__(self, url, seconds):
        self.ticks = []            # frames received in each ~1 s
        self.opens = self.lost = self.fails = 0
        self.errors = 0
        self.error_samples = []
        self.p = subprocess.Popen([sys.executable, __file__, "--reader", url, str(seconds)],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        threading.Thread(target=self._out, daemon=True).start()
        threading.Thread(target=self._err, daemon=True).start()

    def _out(self):
        for line in self.p.stdout:
            w = line.split()
            if not w:
                continue
            if w[0] == "tick":
                self.ticks.append(int(w[1]) / float(w[2]))
            elif w[0] == "open":
                self.opens += 1
            elif w[0] == "lost":
                self.lost += 1
            elif w[0] == "fail":
                self.fails += 1

    def _err(self):
        for line in self.p.stderr:
            if self.ERR.search(line) and "RDRAND" not in line and "random generator" not in line:
                self.errors += 1
                if len(self.error_samples) < 5:
                    self.error_samples.append(line.strip()[:160])


# ---------------------------------------------------------------- ping
class Ping:
    def __init__(self, host, seconds):
        self.host, self.rtts, self.sent = host, [], 0
        self.p = subprocess.Popen(["ping", "-n", "-i", "1", "-w", str(int(seconds)), host],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for line in self.p.stdout:
            m = re.search(r"time=([\d.]+)", line)
            if m:
                self.rtts.append(float(m.group(1)))
            m = re.search(r"(\d+) packets transmitted", line)
            if m:
                self.sent = int(m.group(1))

    def result(self):
        sent = self.sent or max(1, len(self.rtts))
        loss = 100 * (1 - len(self.rtts) / sent) if sent else 100
        r = sorted(self.rtts)
        p95 = r[int(0.95 * (len(r) - 1))] if r else None
        return loss, (statistics.mean(r) if r else None), p95, (r[-1] if r else None)


# ---------------------------------------------------------------- helpers
def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""


def pc_wifi():
    """(ssid, signal %, rate Mbit/s, channel) of the Wi-Fi the PC uses, or None."""
    for line in sh(["nmcli", "-t", "-f", "ACTIVE,SSID,SIGNAL,RATE,CHAN", "dev", "wifi", "list",
                    "--rescan", "no"]).splitlines():
        f = line.split(":")
        if f[0] == "yes" and len(f) >= 5:
            rate = re.match(r"(\d+)", f[3])
            return f[1], int(f[2] or 0), int(rate.group(1)) if rate else 0, f[4]
    return None


def links():
    """Connected network devices, e.g. {'wlp1s0': 'wifi', 'eno1': 'ethernet'}."""
    out = {}
    for line in sh(["nmcli", "-t", "-f", "DEVICE,TYPE,STATE", "dev"]).splitlines():
        d, t, s = (line.split(":") + ["", "", ""])[:3]
        if s == "connected" and t in ("wifi", "ethernet"):
            out[d] = t
    return out


def grade(value, good, ok, higher_is_better=True):
    if value is None:
        return "FAIL"
    if higher_is_better:
        return "PASS" if value >= good else "WARN" if value >= ok else "FAIL"
    return "PASS" if value <= good else "WARN" if value <= ok else "FAIL"


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--reader":
        return reader(sys.argv[2], float(sys.argv[3]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--keep-dumpwatch", action="store_true")
    ap.add_argument("--no-notify", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(BASE))
    import yaml
    import requests
    import urllib3
    urllib3.disable_warnings()
    cfg = yaml.safe_load((BASE / "config.yaml").read_text())
    url = cfg["camera"]["source"]
    cam_ip = re.search(r"@([\d.]+)", url).group(1)
    cam_api = cfg.get("alarms", {}).get("camera_siren", {})
    secs = args.minutes * 60
    t_start = time.strftime("%Y-%m-%d %H:%M")

    lk = links()
    gw = (re.search(r"default via ([\d.]+)", sh(["ip", "route", "show", "default"])) or [None, None])[1]
    print(f"Wi-Fi check, {args.minutes:g} min. Camera {cam_ip}, router {gw}, PC links: {lk}", flush=True)
    if "ethernet" in lk.values():
        print("NOTE: the PC is also on Ethernet, so this is not a Wi-Fi-only test.", flush=True)

    was_active = sh(["systemctl", "is-active", "dumpwatch"]).strip() == "active"
    paused = False
    if was_active and not args.keep_dumpwatch:
        paused = subprocess.run(["sudo", "-n", "systemctl", "stop", "dumpwatch"]).returncode == 0
        print("DumpWatch paused for the test." if paused else
              "Could not pause DumpWatch (no sudo rule?); testing alongside it.", flush=True)
    try:
        # camera's own view of its Wi-Fi + what it sends
        from alarms import ReolinkSiren
        api = ReolinkSiren(cam_api) if cam_api.get("host") and cam_api.get("password") else None
        enc, cam_signal = {}, []
        def cam_info(first=False):
            def go(tok):
                if first:
                    try:
                        enc.update(api._call("GetEnc", {"channel": 0}, tok).get("Enc", {}).get("mainStream", {}))
                    except Exception:
                        pass
                cam_signal.append(api._call("GetWifiSignal", {}, tok).get("wifiSignal"))
            try:
                api._session(go)
            except Exception as e:
                cam_signal.append(None)
                print(f"  camera API: {e}", flush=True)
        if api:
            cam_info(first=True)

        video = Video(url, secs)
        pings = {"camera": Ping(cam_ip, secs), "internet": Ping("1.1.1.1", secs)}
        if gw:
            pings["router"] = Ping(gw, secs)
        wifi_samples = []
        hc = cfg.get("health", {}).get("ping_url")
        t0, last_hc, last_cam = time.time(), 0.0, time.time()
        while time.time() - t0 < secs:
            w = pc_wifi()
            if w:
                wifi_samples.append(w)
            if api and time.time() - last_cam > 60:
                cam_info(); last_cam = time.time()
            if hc and paused and time.time() - last_hc > 240:       # keep healthchecks.io happy
                try:
                    requests.get(hc, timeout=10)
                except Exception:
                    pass
                last_hc = time.time()
            done = (time.time() - t0) / secs
            fps = statistics.mean(video.ticks[-10:]) if video.ticks else 0
            print(f"  {done:4.0%}  video {fps:4.1f} fps, errors {video.errors}, reconnects {video.lost}"
                  + (f", PC Wi-Fi {w[1]}% {w[2]} Mbit/s" if w else ""), flush=True)
            time.sleep(15)
        video.p.wait(timeout=30)
        for p in pings.values():
            p.p.wait(timeout=30)
        time.sleep(1)

        # ---- report
        lines, verdicts = [], []
        def row(name, verdict, text):
            verdicts.append(verdict)
            lines.append(f"{verdict:4s}  {name:22s} {text}")
        cam_fps = float(enc.get("frameRate") or 20)
        ticks = video.ticks
        avg = statistics.mean(ticks) if ticks else 0
        freezes = sum(1 for f in ticks if f < 0.25 * cam_fps)
        row("video frame rate", grade(avg / cam_fps if cam_fps else 0, 0.9, 0.75),
            f"{avg:.1f} fps of the camera's {cam_fps:g} (lowest second {min(ticks) if ticks else 0:.0f})")
        row("video freezes", grade(freezes, 0, 3, False) if ticks else "FAIL",
            f"{freezes} seconds with almost no frames" if ticks else "no video at all")
        row("video reconnects", grade(video.lost + video.fails, 0, 1, False),
            f"{video.lost} lost, {video.fails} failed opens")
        per_min = video.errors / max(args.minutes, 0.1)
        row("video decoding errors", grade(per_min, 1, 5, False),
            f"{video.errors} ({per_min:.1f}/min; smeared or grey frames)")
        for name, p in pings.items():
            loss, avg_ms, p95, mx = p.result()
            # Loss matters most. Delay limits are loose: Wi-Fi power saving adds ~100 ms spikes
            g = max(grade(loss, 1, 3, False), grade(p95, 100 if name != "internet" else 150,
                                                    250 if name != "internet" else 400, False),
                    key=["PASS", "WARN", "FAIL"].index)
            row(f"ping {name}", g, f"loss {loss:.1f}%, avg {avg_ms or 0:.0f} ms, 95% under "
                                   f"{p95 or 0:.0f} ms, worst {mx or 0:.0f} ms" if p.rtts else "no reply at all")
        if wifi_samples:
            sig = [s[1] for s in wifi_samples]
            rate = [s[2] for s in wifi_samples]
            need = float(enc.get("bitRate") or 8192) / 1024        # camera video, Mbit/s
            row("PC Wi-Fi signal", grade(min(sig), 60, 40),
                f"{wifi_samples[-1][0]} ch {wifi_samples[-1][3]}: {statistics.mean(sig):.0f}% (lowest {min(sig)}%)")
            row("PC Wi-Fi link speed", grade(min(rate) / need, 10, 4),
                f"{statistics.mean(rate):.0f} Mbit/s (lowest {min(rate)}); camera sends ~{need:.0f} Mbit/s")
        elif "wifi" not in lk.values():
            lines.append("----  PC Wi-Fi                not used (Ethernet)")
        good = [s for s in cam_signal if s is not None]
        if good:
            row("camera Wi-Fi signal", grade(min(good), 3, 2) if max(good) <= 4 else grade(min(good), 60, 40),
                f"{statistics.mean(good):.1f} (lowest {min(good)}; Reolink bars, 4 = best)")
        elif api:
            row("camera Wi-Fi signal", "WARN", "could not read it from the camera")
        ts = sh(["tailscale", "netcheck"])
        udp = re.search(r"UDP:\s*(\w+)", ts)
        hard = re.search(r"MappingVariesByDestIP:\s*(\w+)", ts)
        lines.append(f"info  Tailscale              UDP {udp.group(1) if udp else '?'}, "
                     f"hard NAT {hard.group(1) if hard else '?'} (true = relayed, slower remote access)")

        # upload test = the phone summary with a full-size photo
        overall = max(verdicts, key=["PASS", "WARN", "FAIL"].index) if verdicts else "FAIL"
        push = cfg.get("alarms", {}).get("push", {})
        if push.get("enabled") and not args.no_notify:
            import cv2
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            ok, frame = cap.read()
            cap.release()
            photo = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() if ok else b""
            body = "\n".join(l for l in lines if not l.startswith("PASS"))[:3500] or "Everything passed."
            t = time.time()
            try:
                r = requests.put(push.get("server", "https://ntfy.sh").rstrip("/") + "/" + push["topic"],
                                 data=photo or body.encode(), timeout=120, headers={
                                     "Title": f"Wi-Fi check: {overall}", "Priority": "default",
                                     "Tags": "signal_strength", "Message": body,
                                     **({"Filename": "wifi-check.jpg"} if photo else {})})
                up = time.time() - t
                mb = len(photo) / 1e6
                row("internet upload", grade(up, 5, 15, False) if r.ok else "FAIL",
                    f"{mb:.1f} MB photo in {up:.1f} s ({mb * 8 / up:.1f} Mbit/s)" if r.ok else f"HTTP {r.status_code}")
            except Exception as e:
                row("internet upload", "FAIL", str(e)[:120])
            overall = max(verdicts, key=["PASS", "WARN", "FAIL"].index)

        report = [f"DumpWatch Wi-Fi check {t_start}, {args.minutes:g} min, PC links {lk}", ""] + lines
        if video.error_samples:
            report += ["", "Sample decoding errors:"] + ["  " + s for s in video.error_samples]
        report += ["", f"OVERALL: {overall}"]
        text = "\n".join(report)
        print("\n" + text, flush=True)
        out = BASE / f"wifi-check-{time.strftime('%Y%m%d-%H%M')}.txt"
        out.write_text(text + "\n")
        print(f"\nSaved {out}", flush=True)
    finally:
        if paused:
            ok = subprocess.run(["sudo", "-n", "systemctl", "start", "dumpwatch"]).returncode == 0
            print("DumpWatch started again." if ok else "WARNING: could not start DumpWatch again!", flush=True)


if __name__ == "__main__":
    main()
