"""Camera found again after its IP address changes (camera_find.py + Source.on_lost).

A local HTTPS server stands in for the camera's web side. Checks:
- the certificate fingerprint is read without a password, and only the right certificate matches;
- a search of the /24 finds the camera at its new address; a stranger's certificate is ignored;
- config.yaml: every whole old address replaced (not look-alikes), backup kept, permissions kept;
- the live loop: camera unreachable -> search -> config changed -> restart (os.execv, faked here).
Run: python tests/check_camera_find.py   (needs the openssl command)
"""
import logging
import os
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import http.server
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import camera_find  # noqa: E402
import dumpwatch  # noqa: E402

logging.basicConfig(level=logging.INFO, format="  log: %(message)s")
TMP = Path(tempfile.mkdtemp())
failures = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)


def https_server(tag):
    """Self-signed HTTPS server on 127.0.0.1 (random port). Returns its port."""
    key, crt = TMP / f"{tag}.key", TMP / f"{tag}.crt"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
                    "-subj", f"/CN={tag}", "-keyout", str(key), "-out", str(crt)],
                   check=True, capture_output=True)
    srv = http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(crt, key)
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


cam_port, other_port = https_server("camera"), https_server("stranger")

# 1. fingerprints
fp_cam = camera_find.fingerprint("127.0.0.1", cam_port)
fp_other = camera_find.fingerprint("127.0.0.1", other_port)
check("fingerprint read from an HTTPS server", bool(fp_cam) and len(fp_cam) == 64)
check("a different certificate has a different fingerprint", fp_other and fp_other != fp_cam)
check("nothing listening -> no fingerprint", camera_find.fingerprint("127.0.0.1", 1) is None)

# 2. remember + find
finder = camera_find.CameraFinder(TMP / "camera_cert.sha256", port=cam_port)
check("nothing remembered yet -> find gives None", finder.find("127.0.0.9") is None)
finder.remember("127.0.0.1")
check("remember stores the fingerprint", finder.known() == fp_cam)
t = time.time()
found = finder.find("127.0.0.9")                       # camera "moved" from .9 to .1
check(f"found at the new address ({found}, {time.time() - t:.1f} s)", found == "127.0.0.1")
check("still at the old address -> old address", finder.find("127.0.0.1") == "127.0.0.1")
stranger = camera_find.CameraFinder(TMP / "camera_cert.sha256", port=other_port)
check("another device's certificate is not taken for the camera", stranger.find("127.0.0.9") is None)
check("host_of rtsp URL with password", camera_find.host_of("rtsp://admin:p%40ss@192.168.12.106:554/h265") == "192.168.12.106")

# 3. config rewrite
cfg = TMP / "config.yaml"
orig = ("camera:\n  # IP 192.168.12.106 (MAC x)\n  source: \"rtsp://a:b@192.168.12.106:554/x\"\n"
               "other: 192.168.12.1060\nrouter: 192.168.12.10\nalarms:\n  camera_siren:\n    host: 192.168.12.106\n")
cfg.write_text(orig)
os.chmod(cfg, 0o600)
n = camera_find.move_in_config(cfg, "192.168.12.106", "192.168.12.107")
text = cfg.read_text()
check("3 places changed", n == 3 and text.count("192.168.12.107") == 3)
check("look-alike addresses left alone", "192.168.12.1060" in text and "192.168.12.10\n" in text)
check("old copy kept", (TMP / "config.yaml.bak-ip106").read_text() == orig)
check("permissions kept (600)", (cfg.stat().st_mode & 0o777) == 0o600
      and ((TMP / "config.yaml.bak-ip106").stat().st_mode & 0o777) == 0o600)

# 4. live loop: Source can't reach the camera -> search -> config -> restart
cfg.write_text('camera:\n  source: "rtsp://a:b@127.0.0.9:1/x"\nalarms:\n  camera_siren:\n    host: 127.0.0.9\n')
restarted = threading.Event()


class TestFinder(camera_find.CameraFinder):
    def __init__(self, store, port=443):
        super().__init__(store, port=cam_port)


camera_find.CameraFinder = TestFinder
dumpwatch.BASE = TMP                                # camera_cert.sha256 already holds the camera's fingerprint
dumpwatch.os.execv = lambda *a: restarted.set()
dumpwatch.Source.LOST_S = 1.0
src = dumpwatch.Source("rtsp://a:b@127.0.0.9:1/x", 5)
dumpwatch.watch_camera_address(src, "rtsp://a:b@127.0.0.9:1/x", cfg)
check("restart after the camera was found elsewhere", restarted.wait(60))
check("config now points at the new address", "127.0.0.1:1/x" in cfg.read_text()
      and "host: 127.0.0.1" in cfg.read_text())

print("\nALL PASS" if not failures else f"\n{len(failures)} FAILED: {failures}")
sys.stdout.flush()
os._exit(1 if failures else 0)
