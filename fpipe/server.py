"""`fpipe serve`: keep models loaded and analyse images over HTTP (with a small upload page at /).

Set FPIPE_TOKEN to require `Authorization: Bearer <token>` on every endpoint except / and /health.
A token is mandatory when binding to anything other than localhost.

POST /analyze   body = raw image bytes (X-Filename optional)  ->  JSON verdict
GET  /health | /layers | /packs
"""
from __future__ import annotations

import hmac
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from .core import REGISTRY, ImageInput
from .packs import PackStore, check_license
from .pipeline import Pipeline
from .ui import PAGE

MAX_BYTES = 64 * 1024 * 1024


def make_handler(pipe: Pipeline, built):
    lock = threading.Lock()  # layers/models are not guaranteed thread-safe; CPU-bound anyway

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *a):  # quiet
            pass

        def _authorized(self):
            token = os.environ.get("FPIPE_TOKEN")
            if not token:
                return True
            got = self.headers.get("Authorization", "")
            return hmac.compare_digest(got.encode("utf-8", "replace"), f"Bearer {token}".encode())

        def do_GET(self):
            if self.path == "/":
                b = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                return self.wfile.write(b)
            if self.path != "/health" and not self._authorized():
                return self._send(401, {"error": "missing or wrong token"})
            if self.path == "/health":
                self._send(200, {"ok": True, "pipeline": pipe.name, "layers": [l.name for l in built[0]]})
            elif self.path == "/layers":
                self._send(200, {n: {"cost": c.cost, "pack": c.pack, "description": c.description} for n, c in REGISTRY.items()})
            elif self.path == "/packs":
                self._send(200, [{"name": p.name, "version": p.version, "license": p.license.__dict__,
                                  "policy": check_license(p, pipe.license_policy)} for p in PackStore().list()])
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/analyze":
                return self._send(404, {"error": "not found"})
            if not self._authorized():
                return self._send(401, {"error": "missing or wrong token"})
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > MAX_BYTES:
                return self._send(413 if n > MAX_BYTES else 400, {"error": "body must be 1..64MiB of image bytes"})
            data = self.rfile.read(n)
            try:
                with lock:
                    res = pipe.run(ImageInput(data, unquote(self.headers.get("X-Filename", "<upload>"))), _built=built)
                self._send(200, res)
            except Exception as e:  # never leak a traceback to the client
                self._send(500, {"error": type(e).__name__})

    return H


def serve(pipeline_path: str, host: str = "127.0.0.1", port: int = 8080, policy: str | None = None):
    if host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("FPIPE_TOKEN"):
        raise SystemExit("refusing to listen on a non-local address without FPIPE_TOKEN set")
    pipe = Pipeline.from_yaml(pipeline_path)
    if policy:
        pipe.license_policy = policy
    built = pipe.build()
    srv = ThreadingHTTPServer((host, port), make_handler(pipe, built))
    print(f"fpipe serving pipeline '{pipe.name}' on http://{host}:{port}  (POST /analyze)", flush=True)
    srv.serve_forever()
