"""Alarm outputs for DumpWatch: phone push, siren/voice, floodlight."""
import asyncio
import json
import os
import queue
import time
import datetime as dt
import logging
import platform
import shutil
import subprocess
import threading
import wave
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

log = logging.getLogger("dumpwatch.alarms")
SYSTEM = platform.system()


def make_siren(path: Path, seconds: float = 4.0, rate: int = 22050) -> None:
    """Write a rising/falling siren tone to a WAV file."""
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    freq = 700 + 500 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.8 * t))  # sweeps 700-1200 Hz
    phase = 2 * np.pi * np.cumsum(freq) / rate
    audio = (0.8 * np.sin(phase) * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(audio.tobytes())


def play_wav(path: Path) -> None:
    if SYSTEM == "Darwin":
        subprocess.run(["afplay", str(path)], check=False)
    elif SYSTEM == "Windows":
        import winsound
        winsound.PlaySound(str(path), winsound.SND_FILENAME)
    else:
        player = shutil.which("aplay") or shutil.which("paplay")
        if player:
            subprocess.run([player, str(path)], check=False)
        elif shutil.which("ffplay"):
            subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)], check=False)
        else:
            log.warning("No audio player found (install alsa-utils or ffmpeg)")


def speak(text: str) -> None:
    if not text:
        return
    if SYSTEM == "Darwin":
        subprocess.run(["say", text], check=False)
    elif SYSTEM == "Windows":
        safe = text.replace("'", "''")
        ps = ("Add-Type -AssemblyName System.Speech; "
              f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')")
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=False)
    elif shutil.which("espeak") or shutil.which("espeak-ng"):
        subprocess.run([shutil.which("espeak") or shutil.which("espeak-ng"), text], check=False)
    else:
        log.warning("No text-to-speech found (install espeak)")


def is_armed(spec) -> bool:
    """spec like "20:00-06:00" (may cross midnight); empty/None = always."""
    if not spec:
        return True
    start, end = [dt.datetime.strptime(x.strip(), "%H:%M").time() for x in spec.split("-")]
    now = dt.datetime.now().time()
    return start <= now < end if start < end else (now >= start or now < end)


class ReolinkSiren:
    """The Reolink camera's local HTTPS API: its siren, and its day/night (infrared) mode."""

    def __init__(self, c: dict):
        self.url = f"https://{c['host']}/cgi-bin/api.cgi"
        self.user, self.password = c.get("username", "admin"), c["password"]
        self.times = int(c.get("times", 1))

    def _call(self, cmd, param, token=None):
        q = f"?cmd={cmd}" + (f"&token={token}" if token else "")
        r = requests.post(self.url + q, json=[{"cmd": cmd, "action": 0, "param": param}],
                          verify=False, timeout=10)   # the camera's certificate is self-signed
        r.raise_for_status()
        out = r.json()[0]
        if out.get("code") != 0:
            raise RuntimeError(f"{cmd} failed: {out.get('error')}")
        return out.get("value", {})

    def _session(self, fn):
        tok = self._call("Login", {"User": {"Version": "0", "userName": self.user,
                                            "password": self.password}})["Token"]["name"]
        try:
            return fn(tok)
        finally:
            try:
                self._call("Logout", {}, tok)
            except Exception:
                pass

    def sound(self):
        self._session(lambda tok: self._call(
            "AudioAlarmPlay", {"alarm_mode": "times", "manual_switch": 0,
                               "times": self.times, "channel": 0}, tok))

    def snap(self) -> bytes:
        """A still photo (JPEG) from the camera. It comes as one complete file, so unlike the video
        stream it cannot arrive half broken."""
        def go(tok):
            r = requests.get(self.url, params={"cmd": "Snap", "channel": 0, "rs": os.urandom(5).hex(),
                                               "token": tok}, verify=False, timeout=10)
            r.raise_for_status()
            if not r.headers.get("Content-Type", "").startswith("image/"):
                raise RuntimeError("the camera sent no picture")
            return r.content
        return self._session(go)

    def recordings(self, start, end) -> list[dict]:
        """The camera's SD-card recordings (full-quality stream) between two datetimes,
        as {"name", "start", "end", "size"}. The camera searches one day at a time."""
        def stamp(d):
            return {"year": d.year, "mon": d.month, "day": d.day, "hour": d.hour, "min": d.minute,
                    "sec": d.second}

        def go(tok):
            found, day = [], start
            while day <= end:
                day_end = min(end, day.replace(hour=23, minute=59, second=59))
                v = self._call("Search", {"Search": {"channel": 0, "onlyStatus": 0, "streamType": "main",
                                                     "StartTime": stamp(day), "EndTime": stamp(day_end)}}, tok)
                for f in v.get("SearchResult", {}).get("File", []) or []:
                    s, e = f["StartTime"], f["EndTime"]
                    found.append({"name": f["name"], "size": int(f.get("size", 0)),
                                  "start": dt.datetime(s["year"], s["mon"], s["day"], s["hour"], s["min"], s["sec"]),
                                  "end": dt.datetime(e["year"], e["mon"], e["day"], e["hour"], e["min"], e["sec"])})
                day = (day + dt.timedelta(days=1)).replace(hour=0, minute=0, second=0)
            return found
        return self._session(go)

    def download(self, name: str, dest: Path, max_mb_per_s: float = 0.5):
        """Copy one SD-card recording to dest. Speed-limited, so the live video over the same
        Wi-Fi keeps flowing. Written to a .part file first: dest only exists when complete."""
        def go(tok):
            part = dest.with_suffix(dest.suffix + ".part")
            # the camera answers 404 when the slashes in the path are %2F-encoded, so build the query by hand
            q = (f"?cmd=Download&source={quote(name, safe='/')}&output={quote(Path(name).name)}"
                 f"&token={tok}")
            with requests.get(self.url + q, verify=False, timeout=60, stream=True) as r:
                r.raise_for_status()
                t0, got = time.time(), 0
                with open(part, "wb") as out:
                    for chunk in r.iter_content(1 << 16):
                        out.write(chunk)
                        got += len(chunk)
                        ahead = got / (max_mb_per_s * 1048576) - (time.time() - t0)
                        if ahead > 0:
                            time.sleep(ahead)
            if got == 0:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"the camera sent nothing for {name}")
            part.rename(dest)
        self._session(go)

    def set_day_night(self, mode: str):
        """mode: "Auto", "Color" or "Black&White" (infrared)."""
        def go(tok):
            isp = self._call("GetIsp", {"channel": 0}, tok)["Isp"]
            isp["dayNight"] = mode
            self._call("SetIsp", {"Isp": isp}, tok)
        self._session(go)


def _push_photo(path, max_width: int = 1920, quality: int = 80) -> bytes | None:
    """Snapshot shrunk for the phone: ntfy.sh refuses large attachments (413).
    The full-size snapshot stays on disk as evidence."""
    img = cv2.imread(str(path)) if Path(path).exists() else None
    if img is None:
        return None
    if img.shape[1] > max_width:
        img = cv2.resize(img, None, fx=max_width / img.shape[1], fy=max_width / img.shape[1],
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


class Alarms:
    def __init__(self, cfg: dict, base_dir: Path):
        self.cfg = cfg
        self.base = base_dir
        self._sound_lock = threading.Lock()
        self._light_timer = None
        siren = cfg.get("siren", {})
        self.siren_file = self.base / siren.get("sound_file", "sounds/siren.wav")
        if siren.get("enabled") and not self.siren_file.exists():
            make_siren(self.siren_file)
        self._lock = threading.Lock()
        self._last_siren = 0.0      # taps during a running siren are ignored
        self.commands = queue.Queue()   # other phone buttons, handled by the main loop
        if self._commands_on():
            threading.Thread(target=self._listen_for_commands, daemon=True).start()

    # ---- public API (non-blocking) ----
    def dumping(self, snapshot: Path | None, detail: str, person_seen: bool = True) -> None:
        sound, note = self._camera_siren_decision(person_seen)
        actions = None
        if sound:
            self._bg(self._camera_siren)
        elif self._ask_mode():
            actions = self._siren_button()
            note = "If someone is leaving items, tap Sound siren."
        if note:
            detail = f"{detail} {note}"
        live = self.cfg.get("push", {}).get("live_view_url")
        if live:                                   # ntfy allows up to 3 buttons
            actions = "; ".join(a for a in (actions, f"view, Live view, {live}, clear=false") if a)
        self._bg(self._push, "Please check the dumpster", detail, snapshot, "urgent", actions)
        self._bg(self._light_on)
        self._bg(self._siren, self.cfg.get("siren", {}).get("dumping_message", ""), True)

    def dumpster(self, snapshot: Path | None, detail: str, offer_new_spot: bool = False) -> None:
        """Mild alert: the dumpster is not where it belongs (no siren, normal priority).
        offer_new_spot: add a "Use as new spot" button (it was found at a new position)."""
        actions = self._button("Use as new spot", "dumpster_accept") \
            if offer_new_spot and self._commands_on() else None
        self._bg(self._push, "Dumpster not in its place", detail, snapshot, "default", actions,
                 "wastebasket")

    def dumpster_back(self) -> None:
        self._bg(self._push, "Dumpster back in place", "The dumpster is back at its spot.",
                 None, "low", None, "white_check_mark")

    def wants_video(self) -> bool:
        p = self.cfg.get("push", {})
        return bool(p.get("enabled") and p.get("quick_clip", True))

    def video(self, title: str, detail: str, path: Path) -> None:
        """A short video for the phone (sent from the caller's thread)."""
        self._push(title, detail, None, "high", None, "movie_camera", video=path)

    def notice(self, title: str, detail: str) -> None:
        self._bg(self._push, title, detail, None, "default")

    def warning(self, snapshot: Path | None, detail: str) -> None:
        self._bg(self._push, "Someone is loitering in the dump zone", detail, snapshot, "high")
        self._bg(self._light_on)
        self._bg(self._siren, self.cfg.get("siren", {}).get("warning_message", ""), False)

    # ---- internals ----
    def _commands_on(self) -> bool:
        p = self.cfg.get("push", {})
        return bool(p.get("enabled") and p.get("command_topic"))

    def _button(self, label: str, body: str) -> str:
        url = self._ntfy_url(self.cfg["push"]["command_topic"])
        return f"http, {label}, {url}, method=POST, body={body}, clear=false"

    def _ask_mode(self) -> bool:
        return self.cfg.get("camera_siren", {}).get("mode") == "ask" and \
            self.cfg.get("push", {}).get("enabled") and bool(self.cfg["push"].get("command_topic"))

    def _camera_siren_decision(self, person_seen: bool):
        """mode auto: should the siren sound by itself? Returns (sound, note for the phone)."""
        c = self.cfg.get("camera_siren", {})
        if c.get("mode") != "auto":
            return False, ""
        if c.get("require_person", True) and not person_seen:
            return False, "Siren not sounded: no person or vehicle was seen."
        if not is_armed(c.get("hours")):
            return False, "Siren not sounded: outside siren hours."
        return True, "Camera siren sounded."

    # ---- "Sound siren" button on the phone alert (mode: ask) ----
    # The button makes the ntfy app POST "siren" to the private command topic.
    # A listener thread here receives it and sounds the camera siren. Nothing on the
    # building network has to be reachable from outside.
    def _ntfy_url(self, topic):
        return self.cfg["push"].get("server", "https://ntfy.sh").rstrip("/") + "/" + topic

    def _ntfy_headers(self):
        t = self.cfg["push"].get("token")
        return {"Authorization": f"Bearer {t}"} if t else {}

    def _siren_button(self) -> str:
        # The button works every time it is tapped, with no time limit. The secret part
        # is the command topic name, so keep that private.
        url = self._ntfy_url(self.cfg["push"]["command_topic"])
        return f"http, Sound siren, {url}, method=POST, body=siren, clear=false"

    def _listen_for_commands(self):
        url = self._ntfy_url(self.cfg["push"]["command_topic"]) + "/json"
        since = str(int(time.time()))   # ignore button presses from before this start
        while True:
            try:
                with requests.get(url, params={"since": since}, headers=self._ntfy_headers(),
                                  stream=True, timeout=(10, 120)) as r:
                    r.raise_for_status()
                    # chunk_size=1: hand over each message as soon as it arrives (the default
                    # 512-byte buffer held a button press back until more data came in)
                    for line in r.iter_lines(chunk_size=1):
                        if not line:
                            continue
                        m = json.loads(line)
                        if m.get("event") != "message":
                            continue
                        since = m.get("id", since)
                        text = (m.get("message") or "").strip()
                        if text == "dumpster_accept":
                            log.info("Phone: use the dumpster's current position as its new spot")
                            self.commands.put(text)
                            continue
                        if not text.startswith("siren"):
                            continue
                        if time.time() - self._last_siren < 15:
                            log.info("Extra tap while the siren was sounding, ignored")
                            continue
                        self._last_siren = time.time()
                        log.info("Siren requested from the phone")
                        ok = self._camera_siren()
                        self._push("Siren sounded" if ok else "Siren FAILED",
                                   "Camera siren sounded." if ok else "Could not reach the camera. See dumpwatch.log.",
                                   None, "default")
            except Exception as e:
                log.warning("ntfy command listener: %s (reconnecting)", e)
                time.sleep(10)

    def _camera_siren(self) -> bool:
        try:
            ReolinkSiren(self.cfg["camera_siren"]).sound()
            log.info("Camera siren sounded")
            return True
        except Exception as e:
            log.error("Camera siren failed: %s", e)
            return False

    @staticmethod
    def _bg(fn, *args):
        threading.Thread(target=fn, args=args, daemon=True).start()

    def _push(self, title, message, image, priority, actions=None, tags="rotating_light", video=None):
        p = self.cfg.get("push", {})
        if not p.get("enabled"):
            return
        url = p.get("server", "https://ntfy.sh").rstrip("/") + "/" + p["topic"]
        headers = {"Title": title, "Priority": priority, "Tags": tags}
        if p.get("dashboard_url"):                 # tapping the notification opens the dashboard
            headers["Click"] = p["dashboard_url"]
        if actions:
            headers["Actions"] = actions
        if p.get("token"):
            headers["Authorization"] = f"Bearer {p['token']}"
        photo = _push_photo(image) if image else None
        try:
            if video is not None:
                h = dict(headers, Filename=Path(video).name, Message=message)
                r = requests.put(url, data=Path(video).read_bytes(), headers=h, timeout=60)
                if r.ok:
                    log.info("Push video sent (%.1f MB)", Path(video).stat().st_size / 1e6)
                else:
                    log.error("Push video failed (%s %s)", r.status_code, r.text[:200])
                return
            if photo:
                h = dict(headers, Filename=Path(image).name, Message=message)
                r = requests.put(url, data=photo, headers=h, timeout=20)
                if r.ok:
                    log.info("Push alert sent")
                    return
                log.error("Push alert with photo failed (%s), sending text only", r.status_code)
            r = requests.post(url, data=message.encode(), headers=headers, timeout=20)
            r.raise_for_status()
            log.info("Push alert sent (text only)" if photo else "Push alert sent")
        except Exception as e:
            log.error("Push alert failed: %s", e)

    def _siren(self, message, with_siren):
        s = self.cfg.get("siren", {})
        if not s.get("enabled"):
            return
        if not self._sound_lock.acquire(blocking=False):
            return  # already sounding
        try:
            if with_siren:
                for _ in range(int(s.get("repeat", 2))):
                    play_wav(self.siren_file)
            speak(message)
            if with_siren:
                play_wav(self.siren_file)
        finally:
            self._sound_lock.release()

    def _light_on(self):
        f = self.cfg.get("floodlight", {})
        if not f.get("enabled"):
            return
        self._light(True)
        if self._light_timer:
            self._light_timer.cancel()
        self._light_timer = threading.Timer(float(f.get("on_seconds", 120)), self._light, args=(False,))
        self._light_timer.daemon = True
        self._light_timer.start()

    def _light(self, on: bool):
        f = self.cfg.get("floodlight", {})
        try:
            if f.get("type") == "webhook":
                url = f.get("on_url") if on else f.get("off_url")
                if url:
                    requests.post(url, timeout=10).raise_for_status()
            else:
                asyncio.run(self._kasa(on))
            log.info("Floodlight %s", "on" if on else "off")
        except Exception as e:
            log.error("Floodlight control failed: %s", e)

    async def _kasa(self, on: bool):
        from kasa import Discover  # pip install python-kasa
        f = self.cfg["floodlight"]
        dev = await Discover.discover_single(f["host"], username=f.get("username"), password=f.get("password"))
        await dev.update()
        await (dev.turn_on() if on else dev.turn_off())
        try:
            await dev.disconnect()
        except Exception:
            pass
