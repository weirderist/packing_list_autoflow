"""The local web page of the program. It listens on this PC only, and every request must carry the token of this start."""
from __future__ import annotations

import csv
import io
import json
import logging
import logging.handlers
import msvcrt
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import winreg
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import __version__, checks, correct, inbox, learning, paths, reports, settings, update
from .engine import Engine, load_parts
from .inbox import Refused
from .known import is_there, sure_pieces
from .older import no_login_try, no_old_windows_bar, own_browser, without_end
from .phones import Phones, Stuck
from .picture import window_picture
from .store import OPEN, Store, to_sheet

log = logging.getLogger("packflow")
UI = Path(__file__).parent / "ui"
FILES = {"/": "index.html", "/app.css": "app.css", "/app.js": "app.js", "/icon.svg": "icon.svg"}
ENTERED = 30                                   # packing lists on the screen History; the older ones are in their batches
PRINT_ONLY = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'self'; base-uri 'none'; form-action 'none'"
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
         ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".jfif": "image/jpeg", ".png": "image/png"}
LARGEST_PHOTO = 40 * 1024 * 1024
LISTED = 200                  # sheets that need attention, on the first page
SHORT = 10                    # sheets there that need nothing
KEY_LIFE = 120                 # seconds a one-time link can be used
QUIET = 60                     # seconds without a window before the program ends
STATE_NAMES = {"waiting": "Waiting", "reading": "Reading", "ready": "Ready", "entering": "Being typed", "saving": "Being saved", "entered": "Entered",
               "looking": "Looked up in the ERP", "practised": "Practised, not saved", "already": "Already entered", "no_order": "Order not found",
               "skipped": "To correct", "retake": "New photo needed", "unsure": "Look in the ERP"}


class App:
    """Everything one running program has. The handler below only translates requests into calls here."""

    def __init__(self, parts=load_parts, box: inbox.Inbox | None = None, updater=update.Updater):
        self.store = Store(paths.database())
        self.inbox = box or inbox.Inbox()
        self.engine = Engine(self.store, self.inbox, parts)
        self.token, self.secret = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.active = threading.Event()      # a window asked for something since the last look
        self._seen = 0.0                     # when a window was last there
        self.ended = threading.Event()
        self.next_key = ""                   # set when the program must start again
        self._keys: dict[str, float] = {}
        self._key_lock = threading.Lock()
        self.phones = Phones(self.in_use)
        self.updater = updater(busy=self.engine.holds_update)
        self.reports = reports.Reports(self.store, self._doing, lambda: bool(self.store.in_state("saving")))
        for record in self.store.in_state("unsure"):          # a power cut during a save shows only now
            reports.sheet_ended(record)

    def _doing(self) -> dict:
        """What the program is doing, for a problem report. Nothing of the ERP login."""
        chosen, engine = settings.load(), self.engine
        return {"mode": engine.mode, "batch": engine.batch, "batch_state": self.store.batch_state(engine.batch), "typing": engine.typing, "stopped_by": engine.stopped_by, "tally": self.store.tally(),
                "practice": chosen.practice, "login": chosen.login, "browser": chosen.browser, "look_first": chosen.look_first, "orders_known": len(engine.known.orders)}

    def report(self, form: dict) -> dict:
        """A fault that the page noticed in itself, or a question that comes again and again."""
        sheet = form.get("sheet")
        if form.get("kind") == "pressed":
            on = bool(settings.load().phone_address)
            if on:
                reports.add("pressed", str(form.get("text", "")), sheet=sheet if type(sheet) is int else None, page=str(form.get("page") or ""), window=window_picture() if form.get("picture") else b"")
            return {"sent": on}
        reports.add("question" if form.get("kind") == "question" else "page", str(form.get("text", "")), sheet=sheet if type(sheet) is int else None,
                    page=str(form.get("page") or ""), detail=str(form.get("detail") or ""))
        return {}

    def window_is_here(self) -> None:
        self._seen = time.monotonic()
        self.active.set()

    def in_use(self) -> bool:
        """An open window is heard at least every 5 seconds."""
        return self.engine.mode not in ("idle", "paused", "closed") or bool(self.engine.again_at) or bool(self._seen) and time.monotonic() - self._seen < 15

    # --- one-time links

    def add_key(self, key: str = "") -> str:
        key = key or secrets.token_urlsafe(24)
        with self._key_lock:
            self._keys[key] = time.monotonic() + KEY_LIFE
        return key

    def key_is_good(self, key: str, use: bool) -> bool:
        with self._key_lock:
            good = self._keys.get(key, 0) > time.monotonic()
            if use:
                self._keys.pop(key, None)
        return good

    # --- what the page shows

    def state(self) -> dict:
        ready, copying, other = self.inbox.look()
        engine = self.engine
        with engine.changed:
            batches = self.store.batches()
            shown = engine.batch if any(b["id"] == engine.batch for b in batches) else batches[0]["id"] if batches else None
            chosen = settings.load()
            return {"version": __version__, "practice": chosen.practice, "mode": engine.mode, "stopped_by": engine.stopped_by, "tries_again": bool(engine.again_at),
                    "missing": chosen.missing(), "phone": self.phones.status(),
                    "update": {**self.updater.state(), "installed": update.installed() is not None, "busy": engine.holds_update()},
                    "inbox": {"photos": len(ready) + copying, "other": other[:20]},
                    "queue": [b for b in reversed(batches) if b["state"] in ("arriving", "queued", "running", "held")],
                    "batch": self.batch(shown) if shown else None,
                    "wanted": None if engine.wanted is None else sorted(engine.wanted), "tally": self.store.tally(), "cleared": self.store.cleared_today(),
                    "attention": sorted((_short(s) for k in ("unsure", "retake", "skipped") for s in self.store.listed(k, LISTED)), key=lambda s: (-s["batch"], s["pos"])),
                    "no_order": [_short(s) for s in self.store.listed("no_order", LISTED)], "already": [_short(s) for s in self.store.listed("already", SHORT)]}

    def batch(self, number: int) -> dict:
        found = self.store.batch(number)
        if not found:
            raise Refused("This batch is not in the list")
        return {**found, "sheets": [_short(s) for s in self.store.sheets(number)]}

    def sheet(self, number: int) -> dict:
        record = self._record(number)
        later, waits = correct.sizes_for_erp(record), correct.order_for_erp(record)               # what the order in the ERP may answer is not shown yet
        out = {**_short(record), "problems": [p for p in record["problems"] if (p["row"] not in later or p["code"] != "unclear") and not (waits and p["text"] == checks.ORDER_OPEN)], "boxes": record["boxes"], "straight": bool(record["page"]), "values": None,
                                "form": correct.as_form(record) if record["state"] in OPEN else None, "changed": record["updated"],
                                "by_hand": bool(record["by_hand"]), "anyway": [t[len(checks.FORCED):].split(checks.BOXED)[0] for t in record["confirmed"] if t.startswith(checks.FORCED)]}
        if record["sheet"]:
            sheet = to_sheet(record)
            rows = [{"cartons": str(r.first) if r.first == r.last else f"{r.first} to {r.last}", "size": r.size, "count": f"{r.cartons} x {r.pieces}",
                     "total": r.total, "gross": checks.kg(r.gross), "net": checks.kg(r.net)} for r in sheet.rows]
            out["values"] = {"order": sheet.order, "style": sheet.style, "article": sheet.article, "colour": sheet.colour, "ship": checks.ship_of(sheet), "box": sheet.box,
                             "total": sheet.total, "rows": rows}
        return out

    def judge(self, number: int, form: dict) -> dict:
        """What is still wrong with a table that the person is correcting. Nothing is kept."""
        return correct.judge(self._record(number), form, self.engine.known.orders)[1]

    def picture(self, number: int, page: bool) -> Path:
        record = self._record(number)
        path = Path(record["page"] if page and record["page"] else record["path"])
        if path.suffix.lower() not in inbox.PHOTOS or not path.is_file():
            raise Refused("The photo file is missing")
        return path

    def _record(self, number: int) -> dict:
        record = self.store.sheet(number)
        if not record or record["state"] == "removed":
            raise Refused("This sheet is not in the list")
        return record

    def printout(self, number: int) -> dict:
        """The page that the ERP prints: is it here, how old is it, and if it is not here, why."""
        file = paths.printout(number)
        got = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(file.stat().st_mtime)) if file.is_file() else ""
        return {**_short(self._record(number)), "got": got, "stamp": file.stat().st_mtime_ns if got else 0, **self.engine.printing(number)}

    def print_page(self, number: int) -> Path:
        self._record(number)
        file = paths.printout(number)
        if not file.is_file():
            raise Refused("This page is not here yet")
        return file

    def table(self, number: int) -> bytes:
        """A batch as a CSV file that Excel opens."""
        self.batch(number)
        out = io.StringIO()
        write = csv.writer(out)
        write.writerow(["Batch", "Sheet", "Photo", "Result", "Order", "Style", "Article", "Colour", "Ship", "Cartons", "Pieces", "Gross kg", "Net kg",
                        "ERP number", "Supplier in the ERP", "Reason", "Time"])
        for s in self.store.sheets(number):
            v = s["sheet"] or {}
            rows = v.get("rows", [])
            cells = [number, s["pos"], s["name"], STATE_NAMES[s["state"]], s["order_no"], *(v.get(k, "") for k in ("style", "article", "colour", "ship"))]
            cells += [sum(r["cartons"] for r in rows), sum(r["total"] for r in rows), *(checks.kg(sum(r["cartons"] * r[k] for r in rows)) for k in ("gross", "net"))] if rows else [""] * 4
            cells += [s["erp_no"], s["supplier"], "; ".join(p["text"] for p in s["problems"]), s["updated"]]
            write.writerow([_plain(c) for c in cells])
        return out.getvalue().encode("utf-8-sig")

    # --- what the page asks for

    def save_settings(self, form: dict) -> dict:
        with self.engine.changed:
            if self.engine.mode not in ("idle", "paused"):
                raise Refused("Settings can be changed when no batch is running. Press Pause or Stop first.")
            with settings.LOCK:
                settings.save(settings.changed(settings.load(), form))
        return settings.load().public()

    def for_real(self, batch: int, practice_off: bool) -> None:
        def turn_off():
            with settings.LOCK:
                settings.save(replace(settings.load(), practice=False))
        self.engine.enter_for_real(batch, turn_off if practice_off else None)

    def for_training(self) -> dict:
        file, count = learning.pack(self.store)
        os.startfile(file.parent)
        return {"file": file.name, "sheets": count}

    def new_photo(self, number: int, name: str, data: bytes) -> None:
        record = self._record(number)
        if record["state"] not in OPEN:
            raise Refused("Only a skipped sheet can get a new photo")
        self.engine.retry(number, inbox.keep(paths.batch(record["batch"]), name, data))

    def quit(self) -> dict:
        """The Close button. The whole program ends, so nothing of it stays in memory, the readers included. Refused while a sheet is being saved."""
        self.engine.close()
        threading.Timer(0.3, self.ended.set).start()      # after the answer has reached the page
        return {}

    def restart(self) -> dict:
        self.quit()
        self.next_key = secrets.token_urlsafe(24)
        return {"next": self.next_key}

    def switch_version(self) -> dict:
        """Start again as the new version. The engine is ended under its lock, so no batch can start after the last look."""
        with self.engine.changed:
            self.updater.switch()
            self.engine.end()
        return self.restart()

    def close(self) -> None:
        self.updater.close()
        self.phones.close()
        self.engine.close()
        self.reports.close()
        self.store.close()


def _short(record: dict) -> dict:
    values, pieces = record["sheet"] or {}, None
    if values and (total := sum(r["total"] for r in values["rows"])) in sure_pieces(to_sheet(record)):       # a number that is not clear must not look like one
        pieces = total
    return {**({k: record[k] for k in ("id", "batch", "pos", "name", "state", "erp_no", "supplier")}), "order": record["order_no"], "style": values.get("style", ""), "pieces": pieces or None,
        "reason": record["problems"][0]["text"] if record["problems"] else "", "more": max(len(record["problems"]) - 1, 0), "cleared": bool(record["cleared"]),
        "is_there": bool(record["problems"]) and is_there(record["state"], record["problems"][0]["text"]),
        "only_ship": [p["code"] for p in record["problems"]] == ["ship"] and record["state"] == "skipped"}


def _plain(value) -> str:
    """Excel must show a value, never run it as a formula."""
    text = str(value)
    return "'" + text if text[:1] in "=+-@\t\r" and text else text


class Handler(BaseHTTPRequestHandler):
    server: Server
    timeout = 60

    def log_message(self, *args) -> None:      # addresses contain one-time keys
        pass

    # --- who may ask

    def _allowed(self, app: App, writing: bool) -> bool:
        here = f"127.0.0.1:{self.server.server_port}"
        origin = self.headers.get("Origin")
        if self.headers.get("Host") != here or (origin or writing) and origin != f"http://{here}":
            return False
        cookies = [c.strip().partition("=") for c in self.headers.get("Cookie", "").split(";")]
        token = next((value for name, _, value in cookies if name == self._cookie()), "")
        return secrets.compare_digest(token.encode(), app.token.encode())

    def _cookie(self) -> str:
        return f"packflow_{self.server.server_port}"

    # --- requests

    def do_GET(self) -> None:
        app, url = self.server.app, urlsplit(self.path)
        ask = {k: v[0] for k, v in parse_qs(url.query).items()}
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self._send(403)
        if url.path == "/" and "key" in ask:
            if not app.key_is_good(ask["key"], use=True):
                return self._send(403, b"This link was already used. Start the program again from its icon.", "text/plain")
            app.window_is_here()
            return self._send(303, extra={"Location": "/", "Set-Cookie": f"{self._cookie()}={app.token}; HttpOnly; SameSite=Strict; Path=/"})
        if url.path == "/up":                  # after a restart the page waits for the new program
            return self._send(204 if app.key_is_good(ask.get("key", ""), use=False) else 403)
        if not self._allowed(app, writing=False):
            return self._send(403, b"Start the program from its icon.", "text/plain")
        app.window_is_here()
        if url.path in FILES:
            file = UI / FILES[url.path]
            return self._send(200, file.read_bytes(), TYPES[file.suffix])
        if url.path == "/api/alive":
            return self._stay_connected(app)
        self._answer(lambda: self._get(app, url.path, ask))

    def do_POST(self) -> None:
        app, url = self.server.app, urlsplit(self.path)
        ask = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return self._send(400)
        if url.path == "/open":                # a second start of the program asks for a link to this one
            good = secrets.compare_digest(self.headers.get("X-Packflow", "").encode(), app.secret.encode()) and not self.headers.get("Origin")
            return self._json({"key": app.add_key()}) if good else self._send(403)
        if not self._allowed(app, writing=True):
            return self._send(403)
        app.window_is_here()
        if not 0 <= length <= LARGEST_PHOTO:
            return self._json({"error": "This photo is larger than 40 MB"}, 413)
        body = self.rfile.read(length)
        self._answer(lambda: self._post(app, url.path, ask, body))

    def _get(self, app: App, path: str, ask: dict):
        number = int(ask.get("id", 0))
        if path == "/api/state": return app.state()
        elif path == "/api/batches": return {"batches": app.store.batches(), "entered": [{**_short(s), "when": s["updated"]} for s in app.store.entered(ENTERED)]}
        elif path == "/api/batch": return app.batch(number)
        elif path == "/api/sheet": return app.sheet(number)
        elif path == "/api/list": return {"sheets": [_short(s) for s in app.store.listed(ask.get("state", ""), 500)]}
        elif path == "/api/settings": return settings.load().public()
        elif path in ("/api/photo", "/api/page"):
            file = app.picture(number, page=path == "/api/page")
            return self._send(200, file.read_bytes(), TYPES[file.suffix.lower()])
        elif path == "/api/print": return app.printout(number)
        elif path == "/api/print_page":            # as the ERP made it: no script of it runs, and it asks nobody for anything
            return self._send(200, app.print_page(number).read_bytes(), TYPES[".html"], {"Content-Security-Policy": PRINT_ONLY})
        elif path == "/api/phone_code": return self._send(200, app.phones.picture(), "image/png")
        elif path == "/api/csv":
            return self._send(200, app.table(number), "text/csv; charset=utf-8", {"Content-Disposition": f'attachment; filename="batch {number}.csv"'})
        return self._send(404)

    def _post(self, app: App, path: str, ask: dict, body: bytes):
        engine, number = app.engine, int(ask.get("id", 0))
        if path == "/api/start": engine.start_batch(number) if "id" in ask else engine.start()
        elif path == "/api/pause": engine.pause()
        elif path == "/api/resume": engine.resume()
        elif path == "/api/stop": engine.stop()
        elif path == "/api/skip": engine.skip(number)
        elif path == "/api/retry": engine.retry(number)
        elif path == "/api/as_new": engine.enter_as_new(number)
        elif path == "/api/look_again": engine.look_again()
        elif path == "/api/clear_done": app.store.clear_done()
        elif path == "/api/check": return app.judge(number, json.loads(body))
        elif path == "/api/correct": return engine.correct(number, json.loads(body))
        elif path == "/api/pause_batch": engine.hold(number)
        elif path == "/api/resume_batch": engine.put_back(number)
        elif path == "/api/cancel_batch": engine.cancel(number)
        elif path == "/api/remove": engine.remove(number)
        elif path == "/api/in_erp": engine.found_in_erp(number, True)
        elif path == "/api/not_in_erp": engine.found_in_erp(number, False)
        elif path == "/api/print_get": engine.print_again(number)
        elif path == "/api/for_real": app.for_real(number, "practice_off" in ask)
        elif path == "/api/add": engine.add(ask.get("group", "")[:64], ask.get("name", ""), body)
        elif path == "/api/added": return {"batch": engine.all_added(ask.get("group", "")[:64])}
        elif path == "/api/new_photo": app.new_photo(number, ask.get("name", ""), body)
        elif path == "/api/settings": return app.save_settings(json.loads(body))
        elif path == "/api/phone_first": app.phones.first_code()
        elif path == "/api/phone_new": app.phones.new_code(give_up="give_up" in ask)
        elif path == "/api/phone_ok": app.phones.forget_problems()
        elif path == "/api/for_training": return app.for_training()
        elif path == "/api/report": return app.report(json.loads(body))
        elif path == "/api/shortcut": inbox.make_shortcut()
        elif path == "/api/open_inbox": os.startfile(paths.inbox())
        elif path == "/api/update_look": app.updater.check()
        elif path == "/api/update_get": app.updater.start()
        elif path == "/api/update_switch": return app.switch_version()
        elif path == "/api/restart": return app.restart()
        elif path == "/api/close": return app.quit()
        else: return self._send(404)
        return {}

    def _answer(self, work) -> None:
        try:
            result = work()
            if result is not None:
                self._json(result)
        except Stuck as no:
            self._json({"stuck": str(no)})
        except (Refused, settings.Invalid, update.Failed) as no:
            self._json({"error": str(no)}, 409)
        except ConnectionError:
            pass
        except (ValueError, AttributeError, KeyError, TypeError):
            self._json({"error": "The request was not understood"}, 400)
        except Exception:
            log.exception("request")
            self._json({"error": "The program had an internal error"}, 500)

    def _stay_connected(self, app: App) -> None:
        """An open window keeps this answer open. Its timers may sleep when it is minimised, this does not."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while not app.ended.wait(5):
                self.wfile.write(b": here\n\n")
                self.wfile.flush()
                app.window_is_here()
        except OSError:
            pass

    def _json(self, value: dict, status: int = 200) -> None:
        self._send(status, json.dumps(value).encode(), "application/json")

    def _send(self, status: int, body: bytes = b"", kind: str = "text/plain", extra: dict | None = None) -> None:
        try:
            self.send_response(status)
            headers = {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                       "Referrer-Policy": "no-referrer",
                       "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"}
            for name, value in {**headers, **(extra or {})}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
        except OSError:                        # the window was closed in the meantime
            pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = False                # on Windows "reuse" would let another program share the port
    daemon_threads = True

    def __init__(self, app: App, port: int = 0):
        self.app = app
        super().__init__(("127.0.0.1", port), Handler)

    def server_bind(self) -> None:
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exc_info()[1], OSError):
            log.exception("connection")


# --- starting and ending ------------------------------------------------------------------------------------------------

def run(parts=load_parts, window: bool = True, key: str = "") -> int:
    """Start the program, or show the window of the one that already runs. `key`: this start is a restart."""
    _start_log()
    lock = _only_one(wait=20 if key else 0)
    if lock is None:
        link = _running_link()
        if link and window:
            open_window(link)
        return 0 if link else 1
    note = paths.home() / "running.json"
    try:
        app = App(parts)
        server, same_port = _listen(app)
        if not _reported():
            server.server_close()
            app.close()
            return 1
        note.write_text(json.dumps({"port": server.server_port, "secret": app.secret, "pid": os.getpid()}), "utf-8")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        app.add_key(key)
        if window and not (key and same_port):
            open_window(f"http://127.0.0.1:{server.server_port}/?key={app.add_key()}")
        log.info("started, version %s", __version__)
        _wait_for_the_end(app)
        server.shutdown()
        server.server_close()
        app.close()
        log.info("ended")
    finally:
        note.unlink(missing_ok=True)
        lock.close()
    if app.next_key:
        through_launcher = update.restart_command()        # it starts the version that is chosen now; its own folder must stay free
        subprocess.Popen(through_launcher or [sys.executable, *_program(), "--restarted"], close_fds=True, creationflags=subprocess.CREATE_NO_WINDOW,
                         cwd=os.environ.get("SystemRoot", "C:/") if through_launcher else Path(__file__).parent.parent,
                         env={**os.environ, "PACKFLOW_KEY": app.next_key})
    return 0


def _reported() -> bool:
    """Tell the launcher that this version works, before a batch can start. False: the launcher gave up on it, or would do so during a batch."""
    try:
        update.started_well()
        return True
    except update.Failed as no:
        log.error("%s", no)
    except OSError:                            # a full disk; a version that has worked before may still run
        log.exception("telling the launcher")
        return update.verdict(update.installed(), __version__) == "good"
    return False


def _program() -> list[str]:
    """How this program was started: `-m packflow`, or another script."""
    main = sys.modules["__main__"]
    return ["-m", without_end(main.__spec__.name, ".__main__")] if main.__spec__ else [str(Path(main.__file__).absolute())]


def _wait_for_the_end(app: App, tick: float = 5) -> None:
    """Ends after Restart or Close, or when no window was there for a minute and no batch runs.
    Ticks are counted instead of time, so that a PC waking from sleep does not end the program."""
    quiet = 0.0
    while not app.ended.wait(tick):
        quiet = 0 if app.active.is_set() else quiet + tick
        app.active.clear()
        app.updater.remind()
        if quiet >= QUIET and app.engine.mode in ("idle", "paused"):
            app.ended.set()


def _start_log() -> None:
    if any(isinstance(h, logging.handlers.RotatingFileHandler) for h in log.handlers):
        return
    handler = logging.handlers.RotatingFileHandler(paths.logs() / "packflow.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8", delay=True)
    handler.setFormatter(ScrubbedLines("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


class ScrubbedLines(logging.Formatter):
    """Errors from the browser can quote what was typed, so the password is taken out of every line."""
    def format(self, record: logging.LogRecord) -> str:
        return settings.load().scrub(super().format(record))


def _only_one(wait: float):
    """The lock file, held while the program runs. Windows frees it even after a crash. None when another program has it."""
    file = open(paths.home() / "running.lock", "a+b")
    end = time.monotonic() + wait
    while True:
        try:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            return file
        except OSError:
            if time.monotonic() >= end:
                file.close()
                return None
            time.sleep(0.2)


def _running_link() -> str:
    """A one-time link to the program that already runs. It may still be starting."""
    for _ in range(30):
        try:
            there = json.loads((paths.home() / "running.json").read_text("utf-8"))
            address = f"http://127.0.0.1:{int(there['port'])}"
            request = urllib.request.Request(address + "/open", method="POST", data=b"", headers={"X-Packflow": there["secret"]})
            direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # an office proxy must not see this
            with direct.open(request, timeout=3) as answer:
                return f"{address}/?key={json.load(answer)['key']}"
        except (OSError, ValueError, KeyError):
            time.sleep(0.3)
    return ""


def _listen(app: App) -> tuple[Server, bool]:
    """The same port as last time if it is free."""
    file = paths.home() / "port.txt"
    try:
        return Server(app, int(file.read_text())), True
    except (OSError, ValueError, OverflowError):
        server = Server(app)
        file.write_text(str(server.server_port))
        return server, False


def open_window(link: str) -> None:
    names = ["chrome.exe", "msedge.exe"]
    if settings.load().browser == "edge":
        names.reverse()
    no_login_try(paths.home() / "Window")
    no_old_windows_bar(paths.home() / "Window")
    for program in [own_browser(), *map(find_browser, names)]:
        if program:
            try:
                subprocess.Popen([program, f"--app={link}", f"--user-data-dir={paths.home() / 'Window'}", "--no-first-run",
                                  "--no-default-browser-check", "--window-size=1280,740"], close_fds=True)
                return
            except OSError:
                log.exception("opening the window")
    webbrowser.open(link)


def find_browser(name: str) -> str:
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            path = winreg.QueryValue(root, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{name}").strip('"')
            if Path(path).is_file():
                return path
        except OSError:
            pass
    folder = r"Google\Chrome\Application" if name == "chrome.exe" else r"Microsoft\Edge\Application"
    for base in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        path = Path(os.environ.get(base, "C:/")) / folder / name
        if path.is_file():
            return str(path)
    return ""
