"""Finds the camera again when its IP address changes.

The router does not reserve the camera's address, and the Wi-Fi extender in between hands out new
ones after a restart (2026-12-09: .106 -> .107, about 27 minutes without alerts until the config was
changed by hand). The camera is recognised by its HTTPS certificate (its own, made by the camera),
so the camera password is never sent to other devices while searching.

- remember(host): saves the certificate's fingerprint; called after each successful connect.
- find(old_host): looks at every address in old_host's /24 for that certificate (~5-10 s).
- move_in_config(path, old, new): replaces the old address in config.yaml, keeping a backup.
"""
import concurrent.futures
import hashlib
import logging
import os
import re
import socket
import ssl
from pathlib import Path

log = logging.getLogger("dumpwatch")


def fingerprint(host: str, port: int = 443, timeout: float = 2.0):
    """SHA-256 of the TLS certificate at host:port, or None if nothing answers there."""
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        with socket.create_connection((host, port), timeout=timeout) as s:
            with ctx.wrap_socket(s, server_hostname=host) as t:
                der = t.getpeercert(binary_form=True)
    except (OSError, ValueError):
        return None
    return hashlib.sha256(der).hexdigest() if der else None


class CameraFinder:
    def __init__(self, store: Path, port: int = 443):
        self.store, self.port = Path(store), port

    def known(self):
        try:
            return self.store.read_text().strip() or None
        except OSError:
            return None

    def remember(self, host: str):
        fp = None
        for _ in range(5):                          # weak Wi-Fi: replies can take seconds
            fp = fingerprint(host, self.port, timeout=6.0)
            if fp:
                break
        if not fp:
            log.info("Camera certificate not read this time (slow Wi-Fi); will try at the next connect")
        if fp and fp != self.known():
            self.store.write_text(fp + "\n")
            log.info("Camera certificate remembered (used to find the camera if its address changes)")
        return fp

    def _open(self, host: str, timeout: float = 1.5) -> bool:
        try:
            with socket.create_connection((host, self.port), timeout=timeout):
                return True
        except OSError:
            return False

    def scan(self, hosts, want: str):
        """First host whose certificate fingerprint is `want`, or None. Two steps, because the camera's
        weak Wi-Fi can take seconds per reply: which addresses answer at all (quick, all at once, twice),
        then the certificate of each answering address, slowly and up to 3 times."""
        hosts, answering = list(hosts), []
        with concurrent.futures.ThreadPoolExecutor(128) as pool:
            for _ in range(2):
                left = [h for h in hosts if h not in answering]
                answering += [h for h, ok in zip(left, pool.map(self._open, left)) if ok]
        for _ in range(3):
            for h in answering:
                if fingerprint(h, self.port, timeout=6.0) == want:
                    return h
        return None

    def find(self, old_host: str):
        """The camera's current address, or None (not found, or nothing remembered yet)."""
        want = self.known()
        m = re.fullmatch(r"(\d+\.\d+\.\d+)\.(\d+)", old_host or "")
        if not want or not m:
            return None
        if fingerprint(old_host, self.port, timeout=6.0) == want:
            return old_host
        hosts = [f"{m.group(1)}.{i}" for i in range(1, 255) if str(i) != m.group(2)]
        return self.scan(hosts, want)


def host_of(source: str):
    """rtsp://user:pass@192.168.1.5:554/x -> 192.168.1.5"""
    m = re.search(r"@([\d.]+)(?::\d+)?/", str(source)) or re.search(r"://([\d.]+)(?::\d+)?/", str(source))
    return m.group(1) if m else None


def move_in_config(path: Path, old: str, new: str) -> int:
    """Replaces every occurrence of the address old with new (whole addresses only).
    Keeps the previous file as config.yaml.bak-ip<old>. Returns the number of replacements."""
    path = Path(path)
    text = path.read_text()
    pattern = re.compile(r"(?<![\d.])" + re.escape(old) + r"(?![\d])")
    new_text, n = pattern.subn(new, text)
    if n:
        mode = path.stat().st_mode & 0o777          # config.yaml holds passwords: keep its permissions
        for target, content in ((path.with_name(f"{path.name}.bak-ip{old.rsplit('.', 1)[-1]}"), text),
                                (path.with_name(path.name + ".tmp"), new_text)):
            target.write_text(content)
            os.chmod(target, mode)
        path.with_name(path.name + ".tmp").replace(path)
    return n
