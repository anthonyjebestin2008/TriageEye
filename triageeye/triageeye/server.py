"""Dependency-free dashboard server (Python stdlib only).

  GET  /                           dashboard
  GET  /api/status | /api/incidents
  GET  /stream.mjpg[?pin=PIN]      live annotated feed (pixelated unless PIN given)
  GET  /evidence/<id>/<file>       evidence; files starting 'clean' need ?pin=
  POST /api/incidents/<id>/dispatch   header X-Pin required (dispatcher action)
"""
import hmac
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import viz

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
ID_RE = re.compile(r"^INC-[0-9A-Za-z\-]+$")
FILE_RE = re.compile(r"^(snapshot|clip)_(clean|public)(_latest)?\.(jpg|mp4)$")


def _strip(inc: dict) -> dict:
    out = dict(inc)
    out["evidence"] = {k: v for k, v in inc["evidence"].items() if k != "dir"}
    return out


def make_handler(state):
    cfg, store = state.cfg, state.store

    def pin_ok(pin) -> bool:
        return bool(pin) and hmac.compare_digest(str(pin), str(cfg.pin))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype="application/json", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            pin = (q.get("pin") or [""])[0]
            if u.path in ("/", "/index.html"):
                with open(os.path.join(STATIC, "index.html"), "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/api/status":
                return self._json({**state.status, "pin_required_for_clean": True,
                                   "server_time": time.time()})
            if u.path == "/api/incidents":
                return self._json([_strip(i) for i in store.list()])
            if u.path == "/stream.mjpg":
                return self._stream(pin_ok(pin))
            m = re.match(r"^/evidence/([^/]+)/([^/]+)$", u.path)
            if m:
                inc_id, fname = m.groups()
                inc = store.get(inc_id) if ID_RE.match(inc_id) else None
                if inc is None or not FILE_RE.match(fname):
                    return self._json({"error": "not found"}, 404)
                if "clean" in fname and not pin_ok(pin):
                    return self._json({"error": "dispatcher PIN required"}, 403)
                path = os.path.join(inc["evidence"]["dir"], fname)
                if not os.path.isfile(path):
                    return self._json({"error": "not found"}, 404)
                with open(path, "rb") as f:
                    data = f.read()
                ctype = "image/jpeg" if fname.endswith(".jpg") else "video/mp4"
                return self._send(200, data, ctype)
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            m = re.match(r"^/api/incidents/([^/]+)/dispatch$", urlparse(self.path).path)
            if not m:
                return self._json({"error": "not found"}, 404)
            if not pin_ok(self.headers.get("X-Pin", "")):
                return self._json({"error": "dispatcher PIN required"}, 403)
            inc = store.dispatch(m.group(1)) if ID_RE.match(m.group(1)) else None
            if inc is None:
                return self._json({"error": "not found"}, 404)
            self._json(_strip(inc))

        def _stream(self, clean: bool):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            try:
                while True:
                    seq, snap = state.latest()
                    if snap is not None and seq != last:
                        last = seq
                        frame, tl, ids, banner, fire_box = snap
                        jpg = viz.to_jpeg(viz.render(frame, tl, banner, fire_box, blur=not clean, ids=ids), 75)
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(0.04)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

    return Handler


def serve(state, host="127.0.0.1", port=8000):
    srv = ThreadingHTTPServer((host, port), make_handler(state))
    srv.daemon_threads = True
    return srv
