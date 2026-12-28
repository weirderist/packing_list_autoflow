"""New versions of the program, from the GitHub releases of the public repository.

A release holds `update.json` (version, size, SHA-256 and a signature) and one zip. The zip is loaded beside the running version, checked, unpacked and
self-tested; only then `switch()` names it in current.txt. packaging/launcher.py starts it and goes back to the old one if it does not start.

What protects what:
- SHA-256 finds a download that was cut off or damaged. It does not protect against a thief of the GitHub account, who would publish a hash that fits.
- The Ed25519 signature does: its private key is only on the developer's PC (packaging/sign.py), and a release without it is refused.
- Only a higher version is ever taken, so an old signed release cannot be offered again.
- Neither helps on a PC that already has a virus, and the very first install relies on GitHub and https alone.
"""
from __future__ import annotations

import errno
import hashlib
import http.client
import json
import logging
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .older import edition, end_left_open, no_login_try, own_browser, sha256

log = logging.getLogger("packflow")
REPOSITORY = "https://github.com/weirderist/packing_list_autoflow"
PUBLIC_KEY = "66ce40ee5539c91f8817deadaf062d0415196a1c2cdb65a3d27348d09f8f2f33"
AGENT = {"User-Agent": "updater/1.0"}
VERSION = re.compile(r"\d{1,4}\.\d{1,4}\.\d{1,4}")
CHUNK = 256 * 1024
SPARE = 100 * 1024 * 1024      # free space that must be left after an update
REMIND, REMIND_AGAIN = 1800, 600      # seconds between two looks for the bar on top of every screen, and after one without internet
TEST_TIME = 300                # seconds; the first start on a slow PC waits for the virus scanner


class Failed(Exception):
    """The update stops. The text is shown to the person."""


@dataclass(frozen=True)
class Offer:
    version: str
    file: str
    size: int
    sha256: str
    unpacked: int


class Updater:
    """One update at a time, in the background. `busy()` is true while a batch is open; then nothing is loaded, tested or switched."""

    def __init__(self, busy: Callable[[], bool], address: str = REPOSITORY, folder: Path | None = None, version: str = __version__,
                 public_key: str = PUBLIC_KEY, wait: float = 3):
        self._busy, self._address, self._key, self._wait = busy, address, public_key, wait
        self._folder, self._version = folder or installed(), version
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._thread: threading.Thread | None = None
        self._offer: Offer | None = None
        self._remind_at = 0.0
        self._state = {"step": "idle", "version": "", "percent": 0, "text": ""}

    # --- for the page

    def state(self) -> dict:
        """step: idle, checking, newest, available, loading, testing, ready or failed. text: one sentence for the person."""
        return dict(self._state)

    def check(self) -> None:
        """Ask whether there is a newer version."""
        self._begin("checking", "Looking for a new version", self._look)

    def remind(self) -> None:
        """The same by itself, now and then, for the bar on top of every screen. Nobody sees it, and nobody is told when it did not work."""
        if self._folder is None or self._state["step"] not in ("idle", "newest") or self._thread and self._thread.is_alive() or time.monotonic() < self._remind_at:
            return
        self._remind_at = time.monotonic() + REMIND

        def look() -> None:
            before = self._state
            try:
                self._look()
            except Exception as error:
                log.info("no look for a new version: %s", error)
                self._state = before
                self._remind_at = time.monotonic() + REMIND_AGAIN
        self._thread = threading.Thread(target=look, daemon=True)
        self._thread.start()

    def start(self) -> None:
        """Get the version that check() found, until step is "ready"."""
        if self._state["step"] == "ready":
            return
        if not self._offer:
            raise Failed("Look for a new version first")
        self._refuse_in_batch()
        self._begin("loading", f"Loading version {self._offer.version}", self._get)

    def switch(self) -> None:
        """The next start is the new version. Hold the engine's lock while calling, so that no batch can start in between."""
        self._refuse_in_batch()
        with self._lock:
            if self._state["step"] != "ready":
                raise Failed("The new version is not ready yet")
            new = self._offer.version
            _verdict_file(self._folder, new).unlink(missing_ok=True)
            _write(self._folder / "previous.txt", self._version)
            _write(self._folder / "current.txt", new)
        log.info("update: %s to %s", self._version, new)

    def close(self) -> None:
        """The program ends. A half loaded file is kept and carried on with next time."""
        self._closed.set()
        if self._thread:
            self._thread.join(2)

    # --- the work

    def _refuse_in_batch(self) -> None:
        if self._busy():
            raise Failed("A batch is open. Update when it is finished.")

    def _begin(self, step: str, text: str, work: Callable[[], None]) -> None:
        with self._lock:
            if self._folder is None:
                raise Failed("Only an installed program can update itself")
            if self._thread and self._thread.is_alive():
                return
            self._set(step, text)
            self._thread = threading.Thread(target=self._run, args=(work,), daemon=True)
            self._thread.start()

    def _run(self, work: Callable[[], None]) -> None:
        try:
            work()
        except _Closing:
            pass
        except Failed as no:
            self._set("failed", str(no))
        except OSError as error:
            log.warning("update: %s", error)
            self._set("failed", _explain(error))
        except Exception:
            log.exception("update")
            self._set("failed", "The update had an internal error. The program stays as it is.")

    def _set(self, step: str, text: str, percent: int = 0) -> None:
        self._state = {"step": step, "version": self._offer.version if self._offer else "", "percent": percent, "text": text}

    def _look(self) -> None:
        self._offer = None
        try:
            with self._open(f"{self._address}/releases/latest/download/update{edition().lower()}.json") as answer:
                offer = read_offer(answer.read(64 * 1024), self._key)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            return self._set("newest", f"You have the newest version, {self._version}.")
        if _numbers(offer.version) <= _numbers(self._version):
            return self._set("newest", f"You have the newest version, {self._version}.")
        if verdict(self._folder, offer.version) == "bad":
            return self._set("newest", f"Version {offer.version} did not start on this PC, so it is not offered again. You have version {self._version}.")
        self._offer = offer
        self._set("available", f"Version {offer.version} is available. You have version {self._version}.")

    def _get(self) -> None:
        offer, target = self._offer, self._folder / "versions" / self._offer.version
        if not target.is_dir():        # it only gets this name after its self-test, so what is there is complete
            zip_file = self._load(offer)
            self._after_batch()
            self._set("testing", f"Checking version {offer.version}")
            fresh = target.with_name(target.name + ".new")
            try:
                _remove(fresh)
                self._unpack(zip_file, fresh)
                self._after_batch()
                test(fresh)
                _patiently(lambda: os.rename(fresh, target))
            finally:
                _remove(fresh)
            zip_file.unlink(missing_ok=True)
        self._set("ready", f"Version {offer.version} is ready. The program must start again.", 100)

    def _load(self, offer: Offer) -> Path:
        """The checked zip. Carries on where an earlier try stopped."""
        folder = self._folder / "downloads"
        folder.mkdir(exist_ok=True)
        part = folder / f"{offer.sha256[:16]}.part"
        for old in folder.iterdir():
            if old != part:
                old.unlink(missing_ok=True)
        have = part.stat().st_size if part.exists() else 0
        short = offer.size - have + offer.unpacked + SPARE - shutil.disk_usage(self._folder).free
        if short > 0:
            raise Failed(f"There is not enough free space on this PC. {short // 1_000_000 + 1} MB more are needed.")
        tries = 0
        while (have := part.stat().st_size if part.exists() else 0) < offer.size:
            self._after_batch()
            try:
                self._load_more(offer, part, have)
                problem = None
            except (OSError, http.client.HTTPException) as error:
                if _is_full(error) or isinstance(error, urllib.error.HTTPError) and error.code < 500:
                    raise
                problem = error
            if part.exists() and part.stat().st_size > have:
                tries = 0
            elif (tries := tries + 1) >= 5:
                raise Failed("The internet connection does not work. Try again later; the update carries on where it stopped.") from problem
            if part.exists() and part.stat().st_size < offer.size:
                self._pause(self._wait)
        with open(part, "rb") as file:
            good = part.stat().st_size == offer.size and sha256(file) == offer.sha256
        if not good:
            part.unlink()
            raise Failed("The downloaded file is damaged and was deleted. Press Update again.")
        return part

    def _load_more(self, offer: Offer, part: Path, have: int) -> None:
        with self._open(f"{self._address}/releases/download/v{offer.version}/{offer.file}", {"Range": f"bytes={have}-"} if have else {}) as answer:
            goes_on = answer.status == 206 and answer.headers.get("Content-Range", "").startswith(f"bytes {have}-")
            have = have if goes_on else 0
            with open(part, "ab" if goes_on else "wb") as file:
                while have <= offer.size and not self._closed.is_set() and not self._busy() and (data := answer.read(CHUNK)):
                    file.write(data)
                    have += len(data)
                    self._set("loading", f"Loading version {offer.version}", min(99, have * 100 // offer.size))

    def _unpack(self, zip_file: Path, folder: Path) -> None:
        with zipfile.ZipFile(zip_file) as package:
            for item in package.infolist():
                if self._closed.is_set():
                    raise _Closing
                package.extract(item, folder)

    def _after_batch(self) -> None:
        """Weak PCs do one thing at a time: a batch that was started meanwhile goes first."""
        while self._busy():
            self._pause(2)
        self._pause(0)

    def _pause(self, seconds: float) -> None:
        if self._closed.wait(seconds):
            raise _Closing

    def _open(self, address: str, extra: dict | None = None):
        return urllib.request.urlopen(urllib.request.Request(address, headers={**AGENT, **(extra or {})}), timeout=30)


class _Closing(Exception):
    pass


def read_offer(data: bytes, public_key: str) -> Offer:
    """update.json is {"release": text, "signature": hex}; the signed text is the JSON of an Offer."""
    try:
        outer = json.loads(data)
        text = outer["release"]
        if not signature_fits(bytes.fromhex(public_key), text.encode("utf-8"), bytes.fromhex(outer["signature"])):
            raise Failed("The new version does not come from the maker of this program. It was not installed.")
        offer = Offer(**json.loads(text))
        if not (VERSION.fullmatch(offer.version) and offer.file == f"PackingListAutoflow{edition()}-{offer.version}.zip" and re.fullmatch("[0-9a-f]{64}", offer.sha256)
                and 0 < offer.size < 2**31 and 0 < offer.unpacked < 2**32):
            raise ValueError("update.json")
        return offer
    except (ValueError, KeyError, TypeError, AttributeError):
        raise Failed("The answer about new versions was not understood. Try again later.") from None


def test(folder: Path) -> None:
    """Run the self-test of an unpacked version with its own Python."""
    quiet = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    try:
        done = subprocess.run([str(folder / "python/python.exe"), "-m", "packflow.update", "--self-test"], cwd=folder, timeout=TEST_TIME,
                              capture_output=True, stdin=subprocess.DEVNULL, creationflags=quiet)
        said = done.stdout.decode("utf-8", "replace").strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        log.warning("self-test: %s", error)
        raise Failed("The new version does not run on this PC, so the old one stays.") from None
    if done.returncode:
        log.warning("self-test: %s %s", said, done.stderr.decode("utf-8", "replace")[-2000:])
        raise Failed(f"The new version does not work on this PC, so the old one stays. {said[-300:]}".strip())


# --- the installed folder: versions\1.2.3, current.txt, previous.txt, verdicts\1.2.3.txt ("good" or "bad") ------------------

def installed() -> Path | None:
    """The folder of the installed program; None when it runs from the source code."""
    places = Path(__file__).absolute().parents
    return places[4] if len(places) > 4 and places[3].name == "versions" and (places[4] / "installed.json").is_file() else None


def restart_command() -> list[str] | None:
    """Start again through the launcher, which picks the version. None when the program is not installed."""
    folder = installed()
    return [str(folder / "launcher/pythonw.exe"), str(folder / "launcher/launcher.py"), "--restarted"] if folder else None


def started_well(folder: Path | None = None, version: str = __version__) -> None:
    """Tell the launcher that this version works. Call when the page can be served and before a batch can start: if the launcher
    has already given up on this version this raises Failed, and the program must end at once, because the old version is starting."""
    folder = folder or installed()
    if folder is None:
        return
    file = _verdict_file(folder, version)
    file.parent.mkdir(exist_ok=True)
    fresh = file.with_suffix(f".{os.getpid()}")
    _write(fresh, "good")
    try:
        os.rename(fresh, file)         # on Windows this fails if the file exists, so only the first verdict counts
    except FileExistsError:
        fresh.unlink()
        if verdict(folder, version) != "good":
            raise Failed("This version was given up by the launcher") from None
    threading.Thread(target=tidy, args=(folder, version), daemon=True).start()


def tidy(folder: Path, running: str) -> None:
    """Keep this version, the one before, and one that waits to be switched to. Delete the others."""
    keep = {running, _read(folder / "current.txt"), _read(folder / "previous.txt")}
    for place in (folder / "versions").iterdir():
        newer = VERSION.fullmatch(place.name) and _numbers(place.name) > _numbers(running) and verdict(folder, place.name) != "bad"
        if place.name in keep or newer:
            continue
        try:
            gone = place if place.suffix == ".old" else place.with_name(place.name + ".old")
            os.rename(place, gone)     # refused while anything in it is in use; and half a version must not look like a whole one
            shutil.rmtree(gone)
        except OSError as error:
            log.info("old version not deleted yet: %s", error)


def verdict(folder: Path, version: str) -> str:
    return _read(_verdict_file(folder, version))


def _verdict_file(folder: Path, version: str) -> Path:
    return folder / "verdicts" / f"{version}.txt"


def _read(file: Path) -> str:
    try:
        return file.read_text("ascii").strip()
    except (OSError, ValueError):
        return ""


def _write(file: Path, text: str) -> None:
    """The whole text or nothing, also when the power goes."""
    fresh = file.with_name(file.name + ".tmp")
    with open(fresh, "w", encoding="ascii") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    _patiently(lambda: os.replace(fresh, file))


def _patiently(action: Callable[[], None]) -> None:
    """A virus scanner can hold new files for some seconds."""
    for left in range(20, -1, -1):
        try:
            return action()
        except PermissionError:
            if not left:
                raise
            time.sleep(0.5)


def _remove(folder: Path) -> None:
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
        if folder.exists():
            time.sleep(1)
            shutil.rmtree(folder)


def _numbers(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in version.split("."))


def _is_full(error: BaseException) -> bool:
    return isinstance(error, OSError) and (error.errno == errno.ENOSPC or getattr(error, "winerror", None) in (39, 112))


def _explain(error: OSError) -> str:
    if _is_full(error):
        return "The disk of this PC is full. Free some space and press Update again."
    if isinstance(error, urllib.error.HTTPError):
        return f"The update server answered with error {error.code}. Try again later."
    if isinstance(error, urllib.error.URLError) and isinstance(error.reason, ssl.SSLCertVerificationError):
        return "The secure connection was refused. Check the date and time of this PC."
    if isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return "There is no internet connection. Try again later."
    return "The new version could not be written to this PC. Restart the PC and press Update again."


# --- Ed25519 (RFC 8032), checking only. Slow (some milliseconds) but short, and no package is needed ------------------------

P = 2**255 - 19
ORDER = 2**252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, -1, P) % P


def add(a: tuple, b: tuple) -> tuple:
    m, n = (a[1] - a[0]) * (b[1] - b[0]), (a[1] + a[0]) * (b[1] + b[0])
    c, d = 2 * a[3] * b[3] * D, 2 * a[2] * b[2]
    e, f, g, h = n - m, d - c, d + c, n + m
    return e * f % P, g * h % P, f * g % P, e * h % P


def times(number: int, point: tuple) -> tuple:
    out = (0, 1, 1, 0)
    while number:
        if number & 1:
            out = add(out, point)
        point, number = add(point, point), number >> 1
    return out


def to_bytes(point: tuple) -> bytes:
    inverse = pow(point[2], -1, P)
    x, y = point[0] * inverse % P, point[1] * inverse % P
    return (y | (x & 1) << 255).to_bytes(32, "little")


def to_point(data: bytes) -> tuple:
    value = int.from_bytes(data, "little")
    y, odd = value & (1 << 255) - 1, value >> 255
    if len(data) != 32 or y >= P:
        raise ValueError("not a point")
    square = (y * y - 1) * pow(D * y * y + 1, -1, P) % P
    x = pow(square, (P + 3) // 8, P)
    if (x * x - square) % P:
        x = x * pow(2, (P - 1) // 4, P) % P
    if (x * x - square) % P or not x and odd:
        raise ValueError("not a point")
    x = P - x if x & 1 != odd else x
    return x, y, 1, x * y % P


BASE = to_point((4 * pow(5, -1, P) % P).to_bytes(32, "little"))


def challenge(*parts: bytes) -> int:
    return int.from_bytes(hashlib.sha512(b"".join(parts)).digest(), "little") % ORDER


def signature_fits(public_key: bytes, message: bytes, signature: bytes) -> bool:
    try:
        r, s = signature[:32], int.from_bytes(signature[32:], "little")
        if len(signature) != 64 or s >= ORDER:
            return False
        right = add(to_point(r), times(challenge(r, public_key, message), to_point(public_key)))
        return to_bytes(times(s, BASE)) == to_bytes(right)
    except ValueError:
        return False


# --- self-test: python -m packflow.update --self-test ------------------------------------------------------------------------

def self_test(complete: bool = True) -> str:
    """Everything the program needs on this PC, without touching the user's data. Returns what is wrong, or nothing.
    `complete`: both readers must be there; only the source code may lack them."""
    import importlib
    import pkgutil

    import packflow
    folder = tempfile.mkdtemp()
    before = os.environ.get("PACKFLOW_HOME")
    os.environ["PACKFLOW_HOME"] = folder
    part = ""
    try:
        for part in ("numpy", "cv2", "onnxruntime", "PIL.Image", "playwright.sync_api"):
            importlib.import_module(part)
        for found in pkgutil.walk_packages(packflow.__path__, "packflow."):
            part = found.name
            importlib.import_module(part)
        part = "the database"
        from .store import Store
        store = Store(Path(folder) / "test.db")
        store.new_batch()
        store.close()
        part = "the protection of the password"
        from . import settings
        if settings.unseal(settings.seal("test")) != "test":
            raise ValueError("DPAPI")
        part = "the reading of handwriting"
        from .reader.recognise import load_recognisers
        if complete and len(load_recognisers()) < 2:
            raise ValueError("one of the two readers is missing")
        part = "the browser control"
        from playwright.sync_api import sync_playwright
        started = time.time()
        try:
            with sync_playwright() as play:
                if own_browser():                  # the PC has no other one that would do, so it must really start
                    play.chromium.launch_persistent_context(str(no_login_try(Path(folder) / "browser")), executable_path=own_browser()).close()
        finally:
            if own_browser():
                end_left_open(own_browser(), started)
        from .server import find_browser
        if not (own_browser() or find_browser("chrome.exe") or find_browser("msedge.exe")):
            return "Google Chrome is missing. Install it from google.com/chrome and try again."
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return f"A part of the program does not work on this PC: {part}."
    finally:
        os.environ.pop("PACKFLOW_HOME")
        if before is not None:
            os.environ["PACKFLOW_HOME"] = before
        shutil.rmtree(folder, ignore_errors=True)
    return ""


if __name__ == "__main__":
    wrong = self_test() if "--self-test" in sys.argv else "Use --self-test"
    if wrong:
        print(wrong)
    sys.exit(1 if wrong else 0)
