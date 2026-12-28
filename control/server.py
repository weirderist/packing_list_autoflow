"""The page of the owner, on this PC only. Every request must carry the token of this start, as in packflow/server.py. No window, no program."""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from packflow.relay_client import qr_png

from .box import ROOT, Box, folder

UI = Path(__file__).parent / "ui"
FILES = {"/": (UI / "index.html", "text/html; charset=utf-8"), "/page.js": (UI / "page.js", "text/javascript; charset=utf-8"), "/page.css": (UI / "page.css", "text/css; charset=utf-8"),
         "/app.css": (ROOT / "packflow/ui/app.css", "text/css; charset=utf-8"), "/icon.svg": (ROOT / "packflow/ui/icon.svg", "image/svg+xml")}
POLICY = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
OPENING, CLOSED = 60, 4                  # seconds without a window: at the start, and after one was there (a reload takes a moment)


class Server(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True

    def __init__(self, box: Box | None = None):
        super().__init__(("127.0.0.1", 0), Handler)
        self.box, self.token, self.key = box or Box(), secrets.token_urlsafe(32), secrets.token_urlsafe(24)
        self.windows, self.left, self.count = 0, time.monotonic() + OPENING - CLOSED, threading.Lock()
        self.ended = threading.Event()

    @property
    def link(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/?key={self.key}"

    def handle_error(self, request, client_address) -> None:
        pass                              # a window that was closed in the middle of an answer

    def wait(self) -> None:
        """Until the last window was closed. A sync that is running is finished first."""
        while self.windows or time.monotonic() - self.left < CLOSED or self.box._syncing.locked():
            if self.ended.wait(0.5):
                return
        self.ended.set()


class Handler(BaseHTTPRequestHandler):
    server: Server
    timeout = 60

    def log_message(self, *args) -> None:
        pass

    def _allowed(self, writing: bool = False) -> bool:
        here, origin = f"127.0.0.1:{self.server.server_port}", self.headers.get("Origin")
        if self.headers.get("Host") != here or (origin or writing) and origin != f"http://{here}":
            return False
        cookies = [c.strip().partition("=") for c in self.headers.get("Cookie", "").split(";")]
        return secrets.compare_digest(next((v for n, _, v in cookies if n == self._cookie()), "").encode(), self.server.token.encode())

    def _cookie(self) -> str:
        return f"control_{self.server.server_port}"

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        ask, box = {k: v[0] for k, v in parse_qs(url.query).items()}, self.server.box
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self._send(403)
        if url.path == "/" and "key" in ask:
            if not secrets.compare_digest(ask["key"].encode(), self.server.key.encode()):
                return self._send(403)
            self.server.key = secrets.token_urlsafe(24)                    # the link is good once
            return self._send(303, extra={"Location": "/", "Set-Cookie": f"{self._cookie()}={self.server.token}; HttpOnly; SameSite=Strict; Path=/"})
        if not self._allowed():
            return self._send(403, b"Start the control page from its icon.")
        if url.path in FILES:
            file, kind = FILES[url.path]
            return self._send(200, file.read_bytes(), kind)
        if url.path == "/api/alive":
            return self._stay()
        try:
            if url.path == "/api/state": self._json(box.state())
            elif url.path == "/api/report": self._json(box.one(ask.get("file", "")))
            elif url.path == "/api/picture": self._send(200, box.part(ask.get("file", ""), {"erp": "erp.jpg", "window": "window.jpg"}.get(ask.get("of"), "photo.jpg")), "image/jpeg")
            elif url.path == "/api/qr" and box.link: self._send(200, qr_png(SimpleNamespace(link=box.link)), "image/png")
            elif url.path == "/api/page":          # a page from another PC: it may show itself and do nothing else
                self._send(200, box.page(ask.get("file", "")), "text/html; charset=utf-8", {"X-Frame-Options": "SAMEORIGIN",
                           "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'self'"})
            else: self._send(404)
        except (KeyError, ValueError, OSError):
            self._json({"error": "This report is not there or is damaged."}, 409)

    def do_POST(self) -> None:
        length = self.headers.get("Content-Length", "0")
        data = self.rfile.read(min(int(length), 1_000_000)) if length.isascii() and length.isdigit() else b""        # read also when it is refused, or Windows cuts the answer off
        if not self._allowed(writing=True):
            return self._send(403)
        try:
            body = json.loads(data or b"{}")
            if self.path == "/api/sync":
                self.server.box.sync()
                self._json(self.server.box.state())
            elif self.path in ("/api/phone", "/api/phone-done", "/api/phone-off"):
                fault = self.server.box.phone(self.path[5:])
                self._json({"error": fault} if fault else self.server.box.state(), 409 if fault else 200)
            elif self.path == "/api/look":
                self.server.box.look(None if body.get("all") else [str(n) for n in body.get("files") or []])
                self._json({})
            else:
                self._send(404)
        except (ValueError, AttributeError, OSError) as error:
            self._json({"error": f"This did not work: {error}"}, 409)

    def _stay(self) -> None:
        """An open window keeps this answer open. When it is gone the program ends."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with self.server.count:
            self.server.windows += 1
        try:
            while not self.server.ended.wait(1):
                self.wfile.write(b": here\n\n")
                self.wfile.flush()
        except OSError:
            pass
        finally:
            with self.server.count:
                self.server.windows -= 1
                self.server.left = time.monotonic()

    def _json(self, value, status: int = 200) -> None:
        self._send(status, json.dumps(value).encode(), "application/json")

    def _send(self, status: int, body: bytes = b"", kind: str = "text/plain", extra: dict | None = None) -> None:
        self.send_response(status)
        for name, value in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                            "Content-Security-Policy": POLICY, **(extra or {})}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)


def run(open_window=None) -> int:
    server = Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (open_window or _open)(server.link)
    server.wait()
    server.shutdown()
    server.server_close()
    return 0


def _open(link: str) -> None:
    """In a window of its own, with a browser folder of its own."""
    import webbrowser

    from packflow.older import no_login_try
    from packflow.server import find_browser
    no_login_try(folder() / "control_window")
    for name in ("chrome.exe", "msedge.exe"):
        if program := find_browser(name):
            subprocess.Popen([program, f"--app={link}", f"--user-data-dir={folder() / 'control_window'}", "--no-first-run", "--no-default-browser-check", "--window-size=1400,900"],
                             close_fds=True, cwd=os.environ.get("SystemRoot", "C:/"))
            return
    webbrowser.open(link)
