"""Problem reports for the maker of the program. When something goes wrong, what is needed to understand it (the sheet, its photo, the page, the log) is packed into
one small file and sent through the relay for phone photos, sealed so that only the maker can open it (relay/training.mjs). Only where the address of that relay is
in Settings and the relay belongs to the maker: any other relay has no key for it, and then nothing is kept and nothing is sent.

The person is never held up: add() only puts something into a queue, one thread with a low priority does the rest. A fault in here never reaches anybody.
Once a day a small count goes the same way: how many sheets were entered, how many needed a person.
With the Report button a person sends one at any time, with a picture of the program's own window.
Never in a report: the password, the phone code, a picture of another program."""
from __future__ import annotations

import base64
import ctypes
import hashlib
import html
import io
import json
import logging
import os
import platform
import queue
import re
import secrets
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from . import __version__, paths, settings

log = logging.getLogger("packflow")
A_DAY = 25                                           # problem reports of this PC in a day
SAME = 3                                             # reports with the same text in a day
FILES, DISK = 60, 40 * 1024 * 1024                   # what waits on this PC at most; the oldest go first
LARGEST = 3_500_000                                  # bytes of one report; the relay takes 4 MB
QUEUED = 100
FIRST, AGAIN = 15, 600                               # seconds: after the start, and after a try without internet
TIMEOUT = 20
LOOK = 120                                           # seconds between two looks whether the count is due
DAILY, SOONEST, REST = 20 * 3600, 1200, 120          # seconds: the count is sent this often; when the numbers are new; and only so long after the last sheet
COUNTED = ("entered", "practised", "skipped", "retake", "no_order", "already", "unsure")
LINES = 200                                          # of the log
SHEET = ("skipped", "retake", "unsure", "no_order")  # how a sheet ends that a person must look at
NO_PROBLEM = ("Skipped by you", "Everything was read clearly. Compare the sheet with the photo once, then send it")
FILE = re.compile(r"\d{14}_([0-9a-f]{32})\.zip")

current: Reports | None = None


def add(kind: str, text: str, **more) -> None:
    """Something went wrong. Returns at once and never fails. `more`: sheet (its number), state, page (HTML), erp (a JPEG), detail."""
    try:
        if current is not None:
            current.add(kind, text, **more)
    except Exception:
        pass


def sheet_ended(record: dict | None, erp: bytes = b"") -> None:
    """Called when the program is done with a sheet. Reported: what a person must look at, and what a person had to put right before it was entered."""
    try:
        if not record or current is None:
            return
        texts = [p["text"] for p in record["problems"] if p["text"] not in NO_PROBLEM]
        current.count(record["id"], len(texts) if record["state"] in SHEET else 0)
        if texts and (record["state"] in SHEET or record["state"] == "already" and not texts[0].startswith("The same photo")):       # it may be another delivery of the order
            add("sheet", "\n".join(texts), sheet=record["id"], state=record["state"], erp=erp)
        elif record["state"] in ("entered", "practised") and record["by_hand"]:
            add("corrected", "", sheet=record["id"], state=record["state"])
    except Exception:
        pass


class _Errors(logging.Handler):
    """Every ERROR of the program's log, with its traceback."""
    def __init__(self, reports: Reports):
        super().__init__(logging.ERROR)
        self._reports = reports

    def emit(self, record: logging.LogRecord) -> None:
        try:
            what = record.exc_info[1] if record.exc_info else None
            text = record.getMessage() + (f": {type(what).__name__}: {what}" if what else "")
            self._reports.add("error", text, detail="".join(traceback.format_exception(*record.exc_info)) if what else "")
        except Exception:
            pass


class Reports:
    def __init__(self, store, about: Callable[[], dict] = dict, saving: Callable[[], bool] = lambda: False):
        """`about`: what the program is doing now. `saving`: a sheet is being saved in the ERP: then nothing is sent."""
        global current
        self._store, self._about, self._saving = store, about, saving
        self._queue: queue.Queue = queue.Queue(QUEUED)
        self._due = time.monotonic() + FIRST         # nothing is sent before
        self._ended, self._counting = threading.Event(), threading.Lock()
        self._key: tuple = ("", 0.0, None)           # address, when it was asked, (n, e) of the maker's key
        self._asked: dict[int, int] = {}             # sheet -> questions, not in the notes yet
        self._last = 0.0                             # when the program was last done with a sheet
        self._look = time.monotonic() + FIRST        # when to look next whether the count is due
        self._left: list[str] = []                   # sent, but still to be taken away from the relay
        self._errors = _Errors(self)
        log.addHandler(self._errors)
        self._thread = threading.Thread(target=self._work, name="reports", daemon=True)
        self._thread.start()
        current = self

    def add(self, kind: str, text: str, sheet: int | None = None, state: str = "", page: str = "", erp: bytes = b"", detail: str = "", window: bytes = b"") -> None:
        try:
            if not self._ended.is_set():
                self._queue.put_nowait({"window": window, "kind": kind, "text": str(text)[:4000], "sheet": sheet, "state": state, "page": page, "erp": erp, "detail": str(detail)[:20000], "at": time.time()})
        except queue.Full:
            pass

    def count(self, sheet: int, questions: int) -> None:
        self._last = time.monotonic()
        if questions:
            with self._counting:
                self._asked[sheet] = self._asked.get(sheet, 0) + questions

    def close(self) -> None:
        """Waits for at most a second. What is not sent is sent after the next start."""
        global current
        log.removeHandler(self._errors)
        if current is self:
            current = None
        self._ended.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(1)

    # --- the thread

    def _work(self) -> None:
        self._run()
        try:                                         # the program ends: the questions of the last minutes are not forgotten
            folder = paths.home() / "Reports"
            if folder.is_dir() and self._note_asked(notes := _notes(folder)):
                _write_notes(folder, notes)
        except Exception:
            pass

    def _run(self) -> None:
        _low_priority()
        while not self._ended.is_set():
            try:
                item = self._queue.get(timeout=self._pause())
            except queue.Empty:
                item = {}
            except Exception:                        # never a loop without a rest
                item = {}
                self._ended.wait(5)
            if item is None or self._ended.is_set():
                return
            try:
                if item:
                    self._keep(item)
                    continue
                if time.monotonic() >= self._look:
                    self._look = time.monotonic() + LOOK
                    self._usage()
                if time.monotonic() >= self._due and not self._saving():
                    self._send()
            except Exception as error:               # a warning: an error would report itself. Only the kind of it: its text may quote anything
                log.warning("a problem report was not made or sent: %s", type(error).__name__)
                self._due = time.monotonic() + AGAIN

    def _pause(self) -> float:
        """Seconds until there may be something to send."""
        until = min(self._look, self._due) if self._waiting() else self._look
        return max(0.5, until - time.monotonic())

    def _waiting(self) -> list[Path]:
        folder = paths.home() / "Reports"
        return sorted(f for f in folder.iterdir() if FILE.fullmatch(f.name)) if folder.is_dir() else []

    # --- making one

    def _keep(self, item: dict) -> None:
        chosen = settings.load()
        if not chosen.phone_address or self._no_key(chosen.phone_address):
            return
        folder = paths.home() / "Reports"
        folder.mkdir(exist_ok=True)
        notes = _notes(folder)
        today = f"{datetime.now():%Y-%m-%d}"
        if notes["day"] != today:
            notes.update(day=today, sent=0, texts={})
        if item["kind"] == "pressed" and not item["sheet"]:             # on another screen: it is nearly always about the last one
            item["sheet"] = next(iter(self._latest(1)), None)
        record = self._store.sheet(item["sheet"]) if item["sheet"] else None
        if item["kind"] == "corrected":
            item["text"] = "\n".join(changes(json.loads(record["by_hand"]), record["sheet"] or {})) if record and record["by_hand"] else ""
            if not item["text"]:
                return                               # a person only confirmed it
        # Once for a sheet and its state, and once more after a person has corrected it.
        once = f"{item['sheet']} {item['state']}{' by hand' if record and record['by_hand'] else ''}" if item["kind"] in ("sheet", "corrected") else ""
        clean = Cleaner(chosen, notes["secret"])
        if not clean.sure:                           # what may stand in a text cannot be known then
            item.update(text="The saved password cannot be opened on this PC", detail="", page="", erp=b"", window=b"")
        alike = re.sub(r"\d+", "#", item["text"]) if item["kind"] in ("error", "page", "halt") else item["text"]
        text = hashlib.sha256(f"{item['kind']} {alike}".encode("utf-8", "replace")).hexdigest()[:16]
        pressed = item["kind"] == "pressed"
        if notes["texts"].get(text, 0) >= A_DAY if pressed else notes["sent"] >= A_DAY or notes["texts"].get(text, 0) >= SAME or once and once in notes["once"]:
            return
        photo = f"{record['id']} {Path(record['path']).name}" if record else ""
        data = self._pack(item, record, clean, notes["pc"], with_photo=bool(photo) and (pressed or photo not in notes["photos"]))
        self._put(folder, data)
        if pressed:
            self._due = 0.0                          # a person waits for help: now, not in ten minutes
        else:
            notes["sent"] += 1
        notes["kinds"][item["kind"]] = notes["kinds"].get(item["kind"], 0) + 1
        notes["texts"][text] = notes["texts"].get(text, 0) + 1
        notes["once"] = [*notes["once"], *([once] if once else [])][-2000:]
        notes["photos"] = [*notes["photos"], *([photo] if photo and photo not in notes["photos"] else [])][-2000:]
        _write_notes(folder, notes)
        self._make_room()

    def _put(self, folder: Path, data: bytes) -> None:
        file = folder / f"{datetime.now():%Y%m%d%H%M%S}_{secrets.token_hex(16)}.zip"
        part = file.with_suffix(".part")
        part.write_bytes(data)
        os.replace(str(part), str(file))

    def _usage(self) -> None:
        """How much was done. Once a day, and some time after a batch when the numbers are new."""
        chosen = settings.load()
        if not chosen.phone_address or self._no_key(chosen.phone_address):
            return
        folder = paths.home() / "Reports"
        folder.mkdir(exist_ok=True)
        notes, now = _notes(folder), time.time()
        new = self._note_asked(notes)
        age = now - notes["usage_at"] if notes["usage_at"] <= now else DAILY           # the clock of the PC was put back
        rested = self._last and time.monotonic() - self._last > REST and self._about().get("mode") in ("idle", "paused")
        if age >= DAILY or rested and age >= SOONEST:
            counts = usage(self._store, notes["asked"])
            print_ = hashlib.sha256(json.dumps(counts, sort_keys=True).encode()).hexdigest()[:16]
            if age >= DAILY or print_ != notes["usage"]:
                clean = Cleaner(chosen, notes["secret"])
                report = {"kind": "usage", "pc": notes["pc"], "version": __version__, "windows": platform.version(), "python": platform.python_version(),
                          "at": datetime.now().isoformat(" ", "seconds"), "practice": chosen.practice, "problems": notes["kinds"], **counts}
                self._put(folder, _zip({"report.json": json.dumps(clean.all(report), ensure_ascii=False).encode("utf-8", "replace")}))
                notes.update(usage_at=now, usage=print_)
                new = True
        if new:
            _write_notes(folder, notes)

    def _note_asked(self, notes: dict) -> bool:
        with self._counting:
            asked, self._asked = self._asked, {}
        for sheet, n in asked.items():
            notes["asked"][str(sheet)] = notes["asked"].get(str(sheet), 0) + n
        notes["asked"] = dict(list(notes["asked"].items())[-5000:])
        return bool(asked)

    def _make_room(self) -> None:
        files = self._waiting()
        sizes = [f.stat().st_size for f in files]
        while files and (len(files) > FILES or sum(sizes) > DISK):
            files.pop(0).unlink()
            sizes.pop(0)

    def _pack(self, item: dict, record: dict | None, clean: Cleaner, pc: str, with_photo: bool) -> bytes:
        about = {}
        try:
            about = self._about()
        except Exception as error:
            about = {"not known": type(error).__name__}
        report = {"kind": item["kind"], "text": item["text"], "detail": item["detail"], "at": datetime.fromtimestamp(item["at"]).isoformat(" ", "seconds"), "version": __version__,
                  "windows": platform.version(), "python": platform.python_version(), "pc": pc, "state": item["state"], "about": about}
        if record:
            report["sheet"] = {k: record[k] for k in ("id", "batch", "pos", "name", "state", "order_no", "sheet", "problems", "confirmed", "erp_no", "supplier", "updated", "boxes")}
            report["read_as"] = json.loads(record["by_hand"]) if record["by_hand"] else None       # what the reader had before a person corrected it
            report["events"] = self._events(record["id"])
        if item["kind"] == "pressed":
            report["recent"] = self._recent()
        files = {"report.json": json.dumps(clean.all(report), ensure_ascii=False, indent=1).encode("utf-8", "replace")}
        # With a password that cannot be opened nothing can be cleaned of it.
        if clean.sure:
            files["log.txt"] = clean(_log_tail()).encode("utf-8", "replace")
            if page := _page(item["page"]):
                files["page.html"] = clean(page).encode("utf-8", "replace")
            for name in ("erp", "window"):
                if item[name][:3] == b"\xff\xd8\xff":
                    files[name + ".jpg"] = item[name]
        for side, quality in ((1700, 70), (1200, 50)):
            if with_photo and record and (photo := _smaller(Path(record["path"]), side, quality)):
                files["photo.jpg"] = photo
            if len(data := _zip(files)) <= LARGEST:
                return data
        for name in ("erp.jpg", "photo.jpg", "window.jpg", "page.html", "log.txt"):
            files.pop(name, None)
            if len(data := _zip(files)) <= LARGEST:
                return data
        raise ValueError("too large")

    def _latest(self, limit: int) -> list[int]:
        return [r["id"] for r in self._store._all("select id from sheets where state != 'removed' order by updated desc, id desc limit ?", [limit])]

    def _recent(self) -> list[dict]:
        """The last sheets and what became of them: people press Report for something that happened a while ago."""
        try:
            last = self._latest(10)
            return [{**{k: r[k] for k in ("id", "batch", "pos", "name", "state", "order_no", "erp_no", "updated")}, "problems": [p["text"] for p in r["problems"]], "confirmed": r["confirmed"], "events": self._events(r["id"])}
                    for r in map(self._store.sheet, last) if r]
        except Exception:
            return []

    def _events(self, sheet: int) -> list[str]:
        try:
            return [f"{e['at']} {e['text']}" for e in self._store._all("select at, text from events where sheet = ? order by id desc limit 40", [sheet])][::-1]
        except Exception:
            return []

    # --- sending

    def _send(self) -> None:
        """The oldest report. Without internet it is tried again later."""
        files = self._waiting()
        chosen = settings.load()
        if not files or not chosen.phone_address:
            for file in files:                       # the address was taken out: nothing is kept
                file.unlink()
            return
        try:
            key = self._public_key(chosen.phone_address)
        except Exception:                            # no internet, or something else answers
            self._due = time.monotonic() + AGAIN
            return
        if key is None:
            for file in files:
                file.unlink()
            return
        file, secret = files[0], _secret(chosen, files[0].parent)
        id = FILE.fullmatch(file.name)[1]
        status = _request(f"{chosen.phone_address}/v1/{channel_of(secret)}/{id}", "PUT", *seal(key, channel_of(secret), id, file.read_bytes()))
        if status in (200, 201):
            file.unlink()
            self._left.append(id)
            self._left = [i for i in self._left[-20:] if _request(f"{chosen.phone_address}/v1/photos/{i}", "DELETE", None, {"X-Pickup-Secret": secret}) != 204]
        elif status in (400, 410, 411, 413):         # this one will never be taken
            file.unlink()
            log.warning("a problem report was refused: %d", status)
        else:
            self._due = time.monotonic() + AGAIN

    def _no_key(self, address: str) -> bool:
        """This relay was asked a short time ago and makes no copies."""
        known, at, key = self._key
        return known == address and key is None and time.monotonic() - at < 3600

    def _public_key(self, address: str) -> tuple[int, int] | None:
        """The maker's key. None: this relay does not belong to the maker. Raises when it cannot be asked."""
        known, at, key = self._key
        if known != address or time.monotonic() - at > 3600:
            try:
                with _opener().open(urllib.request.Request(address + "/v1/training", headers=AGENT), timeout=TIMEOUT) as answer:
                    key = public_key(base64.b64decode(json.loads(answer.read(10000).decode("utf-8"))["key"]))
            except urllib.error.HTTPError as error:
                error.close()
                if error.code != 404:
                    raise
                key = None
            self._key = address, time.monotonic(), key
        return key


# --- what goes into a report ---------------------------------------------------------------------------------------------

class Cleaner:
    """Takes the password and the phone code out of every text, however it is written there."""
    def __init__(self, chosen: settings.Settings, own: str):
        """`own`: the secret of the reports themselves."""
        self.sure, words = True, [chosen.sealed, chosen.phone_pairing, own]
        try:
            words.append(chosen.password)
            if pairing := _pairing(chosen):
                words += [pairing.secret, pairing.key, pairing.link, pairing.channel, pairing.link.rpartition(".")[2]]
        except Exception:                            # Windows does not open it
            self.sure = False
        ways = (str, lambda w: html.escape(w), lambda w: json.dumps(w)[1:-1], lambda w: json.dumps(w, ensure_ascii=False)[1:-1], lambda w: repr(w)[1:-1], urllib.parse.quote, urllib.parse.quote_plus)
        self._words = sorted({way(w) for w in words if w for way in ways}, key=len, reverse=True)

    def __call__(self, text: str) -> str:
        for word in self._words:
            text = text.replace(word, "***")
        return text

    def all(self, value):
        """The same for every text inside lists and dictionaries."""
        if isinstance(value, str):
            return self(value)
        if isinstance(value, dict):
            return {self(str(k)): self.all(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self.all(v) for v in value]
        return value if value is None or isinstance(value, (bool, int, float)) else self(str(value))


def usage(store, asked: dict[str, int]) -> dict:
    """Counted from the database: all sheets by what became of them, in total and for each of the last 30 days. `without`: went in and nobody was asked anything.
    `asked`: went in after questions, or a person corrected it. `questions`: how many questions there were. `seconds`: reading and typing of one sheet, the middle one."""
    since = f"{datetime.now() - timedelta(days=30):%Y-%m-%d}"
    total: dict[str, int] = {}
    days: dict[str, dict[str, int]] = {}

    def more(day: str, name: str, n: int = 1) -> None:
        total[name] = total.get(name, 0) + n
        if day > since:
            days.setdefault(day, {})[name] = days.setdefault(day, {}).get(name, 0) + n
    stopped = {r["sheet"] for r in store._all(f"select distinct sheet from events where text in ({', '.join('?' * len(SHEET))})", SHEET)}
    for r in store._all("select id, state, substr(updated, 1, 10) as day from sheets where state != 'removed'"):
        n = asked.get(str(r["id"]), 0)
        if n:
            more(r["day"], "questions", n)
        if r["state"] in COUNTED:
            more(r["day"], r["state"])
        if r["state"] in ("entered", "practised"):
            more(r["day"], "asked" if n or r["id"] in stopped else "without")
    work: dict[int, float] = {}
    begun: dict[int, tuple[str, str]] = {}
    for r in store._all("select sheet, text, at from events where at > ? order by id", [since]):
        before = begun.get(r["sheet"])
        if before and before[0] in ("reading", "entering", "saving"):
            work[r["sheet"]] = work.get(r["sheet"], 0) + max(0.0, (datetime.fromisoformat(r["at"]) - datetime.fromisoformat(before[1])).total_seconds())
        begun[r["sheet"]] = r["text"], r["at"]
    done = sorted(work[s] for s, (state, _) in begun.items() if state in ("entered", "practised") and s in work)
    first = store._all("select min(at) as at from events")[0]["at"]
    supplier = store._all("select supplier from sheets where supplier != '' order by id desc limit 1")
    return {"since": first or "", "supplier": supplier[0]["supplier"] if supplier else "", "total": total, "days": days, "seconds": done[len(done) // 2] if done else None}


def changes(before: dict, after: dict) -> list[str]:
    """What a person made of what the reader had found, in short lines."""
    out = [f"{k}: {before.get(k)!r} -> {after.get(k)!r}" for k in ("order", "style", "article", "colour", "ship", "box", "total") if (before.get(k) or "") != (after.get(k) or "")]
    old, new = ({(r["first"], r["last"]): r for r in s.get("rows") or ()} for s in (before, after))
    for k in sorted(old.keys() | new.keys()):
        name = f"carton {k[0]}" if k[0] == k[1] else f"cartons {k[0]} to {k[1]}"
        if k not in old or k not in new:
            out.append(f"{name}: {'added' if k in new else 'taken out'}")
        else:
            out += [f"{name} {w}: {old[k][w]!r} -> {new[k][w]!r}" for w in ("size", "pieces", "net", "gross") if old[k][w] != new[k][w]]
    return out


def _page(text: str) -> str:
    """The page as the browser had it, without scripts. Never one with a password box or the phone code."""
    text = re.sub(r"(?is)<script\b.*?</script\s*>", "", text or "")[:600_000]
    return "" if re.search(r"""(?i)type\s*=\s*["']?password|/api/phone_code""", text) else text


def _log_tail() -> str:
    try:
        with open(paths.logs() / "packflow.log", "rb") as file:
            file.seek(max(0, file.seek(0, 2) - 100_000))
            return "\n".join(file.read().decode("utf-8", "replace").splitlines()[-LINES:])
    except OSError:
        return ""


def _smaller(path: Path, side: int, quality: int) -> bytes:
    """The photo as a small JPEG, upright. Nothing when it cannot be read."""
    try:
        import cv2
        import numpy as np
        data = np.fromfile(str(path), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR if len(data) < 5_000_000 else cv2.IMREAD_REDUCED_COLOR_2)
        scale = side / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
    except Exception:
        return b""


def _zip(files: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, data in files.items():
            z.writestr(name, data, zipfile.ZIP_STORED if name.endswith(".jpg") else zipfile.ZIP_DEFLATED)
    return out.getvalue()


def _notes(folder: Path) -> dict:
    """What was reported already. `pc`: a random name, so that reports of one PC can be put together."""
    fresh = {"pc": secrets.token_hex(3), "secret": secrets.token_hex(32), "day": "", "sent": 0, "texts": {}, "once": [], "photos": [], "asked": {}, "kinds": {}, "usage": "", "usage_at": 0.0}
    try:
        kept = json.loads((folder / "notes.json").read_text("utf-8"))
        return {k: kept[k] if type(kept.get(k)) is type(v) else v for k, v in fresh.items()} if isinstance(kept, dict) else fresh
    except (OSError, ValueError):
        return fresh


def _write_notes(folder: Path, notes: dict) -> None:
    part = folder / "notes.part"
    part.write_text(json.dumps(notes), "utf-8")
    os.replace(str(part), str(folder / "notes.json"))


def _secret(chosen: settings.Settings, folder: Path) -> str:
    """The reports have a channel of their own on the relay, so the phones and their code are never touched. It comes from the phone code, or is made up when there is none."""
    try:
        if pairing := _pairing(chosen):
            return hashlib.sha256(b"reports" + pairing.secret.encode("ascii")).hexdigest()
    except Exception:                                # Windows does not open the code any more
        pass
    notes = _notes(folder)
    _write_notes(folder, notes)
    return notes["secret"]


def _pairing(chosen: settings.Settings):
    if not chosen.phone_pairing:
        return None
    from .relay_client import Pairing
    return Pairing.from_text(settings.unseal(chosen.phone_pairing))


# --- sealing, as relay/src/phone.html does it ----------------------------------------------------------------------------

def channel_of(secret: str) -> str:
    return _url64(hashlib.sha256(bytes.fromhex(secret)).digest())


def seal(key: tuple[int, int], channel: str, id: str, data: bytes) -> tuple[bytes, dict[str, str]]:
    """The body and the header of the request: the report under a key of its own, and that key for the maker only."""
    from .relay_client import aes_gcm_encrypt
    own, nonce = secrets.token_bytes(32), secrets.token_bytes(12)
    body = nonce + aes_gcm_encrypt(own, nonce, data, f"2/{channel}/{id}".encode("ascii"))
    return body, {"X-Copy-Key": _url64(rsa_oaep(key, own + channel.encode("ascii"))), "Content-Type": "application/octet-stream"}


def public_key(der: bytes) -> tuple[int, int]:
    """Modulus and exponent of an RSA key in the form SubjectPublicKeyInfo. The relay keeps 256 bytes for what is sealed with it, so it has 2048 bits."""
    def part(at: int, kind: int) -> tuple[int, int]:
        """Where the content of the element at `at` starts and ends."""
        if der[at] != kind:
            raise ValueError("not an RSA key")
        size, start = der[at + 1], at + 2
        if size & 0x80:
            many = size & 0x7F
            size, start = int.from_bytes(der[start:start + many], "big"), start + many
        if start + size > len(der):
            raise ValueError("not an RSA key")
        return start, start + size
    whole, _ = part(0, 0x30)
    _, after = part(whole, 0x30)                     # the name of the kind of key
    if b"\x2a\x86\x48\x86\xf7\x0d\x01\x01\x01" not in der[whole:after]:
        raise ValueError("not an RSA key")
    bits, _ = part(after, 0x03)
    numbers, _ = part(bits + 1, 0x30)
    a, b = part(numbers, 0x02)
    c, d = part(b, 0x02)
    n, e = int.from_bytes(der[a:b], "big"), int.from_bytes(der[c:d], "big")
    if n.bit_length() != 2048 or e < 3:
        raise ValueError("not an RSA key of 2048 bits")
    return n, e


def rsa_oaep(key: tuple[int, int], text: bytes) -> bytes:
    """RSA-OAEP with SHA-256 and no label (RFC 8017, 7.1.1)."""
    n, e = key
    size, sha = (n.bit_length() + 7) // 8, lambda data: hashlib.sha256(data).digest()
    if len(text) > size - 66:
        raise ValueError("too long")
    mask = lambda seed, length: b"".join(sha(seed + i.to_bytes(4, "big")) for i in range(length // 32 + 1))[:length]
    xor = lambda a, b: bytes(x ^ y for x, y in zip(a, b))
    block = sha(b"") + bytes(size - len(text) - 66) + b"\x01" + text
    seed = secrets.token_bytes(32)
    block = xor(block, mask(seed, len(block)))
    return pow(int.from_bytes(b"\x00" + xor(seed, mask(block, 32)) + block, "big"), e, n).to_bytes(size, "big")


def _url64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


AGENT = {"User-Agent": "photo-relay-client/1"}


def _opener():
    from .relay_client import _NoRedirect
    return urllib.request.build_opener(_NoRedirect)


def _request(address: str, method: str, body: bytes | None, headers: dict[str, str]) -> int:
    """The answer of the relay as a number, 0 without internet."""
    try:
        with _opener().open(urllib.request.Request(address, data=body, method=method, headers={**AGENT, **headers}), timeout=TIMEOUT) as answer:
            return answer.status
    except urllib.error.HTTPError as error:
        error.close()
        return error.code
    except Exception:
        return 0


def _low_priority() -> None:
    try:
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentThread.restype = ctypes.c_void_p
        kernel32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        kernel32.SetThreadPriority(kernel32.GetCurrentThread(), -2)
    except Exception:
        pass
