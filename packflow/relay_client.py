"""Collects photos that a phone sent through the relay (see relay/) and puts them into a folder, each with its id in front of its name.

The PC makes a Pairing once. The phone gets it as a QR code. The relay never sees the key, so it cannot open a photo.
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import hmac
import http.client
import json
import os
import re
import secrets
import ssl
import threading
import urllib.error
import urllib.request
from ctypes import wintypes
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

from . import paths
from .older import without_start

MAX_PHOTO = 4 * 1024 * 1024
TIMEOUT = 20                     # seconds without any answer
UNREADABLE_TRIES = 3
ID = re.compile(r"[0-9a-f]{32}")
LEDGER_LINE = re.compile(r"([0-9a-f]{32}) (.+\.(?:jpg|png))")


@dataclass(frozen=True)
class Pairing:
    """Whoever has this can collect and open the photos. Store text() sealed, never as it is."""
    relay: str
    secret: str = field(repr=False)     # 64 hex digits, only for the relay
    key: str = field(repr=False)        # 64 hex digits, never sent to the relay

    @property
    def channel(self) -> str:
        return _url64(hashlib.sha256(bytes.fromhex(self.secret)).digest())

    @property
    def link(self) -> str:
        """What the QR code holds. Browsers do not send the part after # to the server."""
        return f"{self.relay}/#{self.channel}.{_url64(bytes.fromhex(self.key))}"

    def text(self) -> str:
        return json.dumps([self.relay, self.secret, self.key])

    @classmethod
    def from_text(cls, text: str) -> Pairing:
        return cls(*json.loads(text))


def make_pairing(address: str) -> Pairing:
    """A new pairing. Raises ValueError, with a text for the person, when the address cannot be right."""
    parts = urlsplit(address.strip())
    local = parts.hostname in ("127.0.0.1", "localhost")
    if not parts.hostname or parts.username or parts.scheme != "https" and not (local and parts.scheme == "http"):
        raise ValueError("The address for phone photos must start with https://")
    return Pairing(f"{parts.scheme}://{parts.netloc}", secrets.token_hex(32), secrets.token_hex(32))


def qr_png(pairing: Pairing, module: int = 8) -> bytes:
    """The QR code for the phone as a PNG, black on white with a wide white edge."""
    options = cv2.QRCodeEncoder_Params()
    options.correction_level = cv2.QRCodeEncoder_CORRECT_LEVEL_M
    code = cv2.QRCodeEncoder.create(options).encode(pairing.link)
    code = cv2.copyMakeBorder(code, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
    code = cv2.resize(code, None, fx=module, fy=module, interpolation=cv2.INTER_NEAREST)
    return cv2.imencode(".png", code)[1].tobytes()


@dataclass
class Collected:
    saved: list[Path] = field(default_factory=list)
    waiting: int = 0                                    # photos that are still on the relay
    problems: list[str] = field(default_factory=list)   # photos that cannot be used; each is told once
    error: str = ""                                     # why nothing (more) could be collected; the next poll tries again


class RelayError(Exception):
    """The relay could not be used. The text is shown to the person."""


class Collector:
    """Call poll() every 20 seconds from one background thread. `ledger` is a small file that remembers what was already saved."""

    def __init__(self, pairing: Pairing, inbox: Path, ledger: Path):
        self._pairing, self._inbox, self._ledger = pairing, Path(inbox), Path(ledger)
        self._unreadable: dict[str, int] = {}
        self._lock = threading.Lock()

    def poll(self, limit: int = 20) -> Collected:
        """Collect at most `limit` photos, oldest first. Never raises for a bad photo, a full disk or a lost connection."""
        result = Collected()
        with self._lock:
            try:
                saved = self._read_ledger()
                result.saved += self._finish(saved)
                waiting = self._waiting()
                result.waiting = len(waiting)
                todo = [w for w in waiting if self._unreadable.get(w[0], 0) < UNREADABLE_TRIES]
                for id, at in todo[:limit]:
                    if id not in saved:
                        path = self._collect(id, at, result)
                        if not path:
                            continue
                        result.saved.append(path)
                    _request(self._pairing, "DELETE", "/" + id)
                    result.waiting -= 1
            except RelayError as error:
                result.error = str(error)
            except OSError:
                result.error = "Photos from phones could not be saved. Check that the disk is not full."
        return result

    def _waiting(self) -> list[tuple[str, int]]:
        try:
            photos = [(p["id"], p["at"]) for p in json.loads(_request(self._pairing, "GET"))["photos"]]
            if all(ID.fullmatch(id) and type(at) is int and 0 < at < 32503680000000 for id, at in photos):
                return photos
        except (ValueError, KeyError, TypeError):
            pass
        raise RelayError(STRANGE)

    def _collect(self, id: str, at: int, result: Collected) -> Path | None:
        data = _request(self._pairing, "GET", "/" + id)
        try:
            photo = open_photo(self._pairing, id, data)
            suffix = _suffix(photo)
        except ValueError as error:
            self._unreadable[id] = self._unreadable.get(id, 0) + 1       # it stays on the relay, which drops it after 7 days
            if self._unreadable[id] == UNREADABLE_TRIES:
                result.problems.append(str(error))
            return None
        # Written down before the rename: after a power cut the .part file shows whether the rename is still to be done.
        part = self._part(id)
        with open(part, "wb") as file:
            file.write(photo)
            file.flush()
            os.fsync(file.fileno())
        name = f"{id} Phone {datetime.fromtimestamp(at / 1000):%Y-%m-%d %H-%M-%S} {id[-6:]}{suffix}"
        with open(self._ledger, "a", encoding="utf-8", newline="\n") as file:
            file.write(f"\n{id} {name}\n")
            file.flush()
            os.fsync(file.fileno())
        return self._rename(part, name)

    def _part(self, id: str) -> Path:
        return self._inbox / f"phone-{id}.part"

    def _rename(self, part: Path, name: str) -> Path:
        path = paths.free_name(self._inbox, name)
        part.rename(path)
        return path

    def _finish(self, saved: dict[str, str]) -> list[Path]:
        """Finish what a power cut or a locked file interrupted."""
        done = []
        for part in self._inbox.glob("phone-*.part"):
            id = without_start(part.stem, "phone-")
            if id in saved:
                done.append(self._rename(part, saved[id]))
            elif ID.fullmatch(id):
                part.unlink()                                            # half written; it is still on the relay
        return done

    def _read_ledger(self) -> dict[str, str]:
        try:
            lines = self._ledger.read_text("utf-8", "replace").splitlines()
        except FileNotFoundError:
            return {}
        return dict(m.groups() for m in map(LEDGER_LINE.fullmatch, lines) if m)


def is_closed(pairing: Pairing) -> bool:
    """True when this pairing was closed for good: then nothing waits under it. Raises RelayError when the relay cannot be asked."""
    try:
        _request(pairing, "GET")
        return False
    except Replaced:
        return True


def close(pairing: Pairing) -> None:
    """Stop using a pairing for good, before a new one replaces it. A phone that still has the old code is then told to scan again.
    Photos still waiting are deleted, so poll first. Raises RelayError."""
    try:
        _request(pairing, "DELETE")
    except Replaced:
        pass


# --- The photo itself --------------------------------------------------------------------------------------------------

def seal_photo(pairing: Pairing, id: str, photo: bytes) -> bytes:
    """What the phone page does. Here for tests."""
    nonce = secrets.token_bytes(12)
    return nonce + aes_gcm_encrypt(photo_key(pairing, id), nonce, photo, _bound_to(pairing, id))


def open_photo(pairing: Pairing, id: str, data: bytes) -> bytes:
    try:
        return aes_gcm_decrypt(photo_key(pairing, id), data[:12], data[12:], _bound_to(pairing, id))
    except ValueError:
        raise ValueError("A photo from a phone could not be opened. Scan the phone code again and send the photo again.") from None


def photo_key(pairing: Pairing, id: str) -> bytes:
    """Each photo has a key of its own, so that a training copy (relay/training.mjs) gives away no other photo."""
    return hmac.digest(bytes.fromhex(pairing.key), _bound_to(pairing, id), "sha256")


def _bound_to(pairing: Pairing, id: str) -> bytes:
    return f"2/{pairing.channel}/{id}".encode("ascii")


def _suffix(photo: bytes) -> str:
    suffix = ".jpg" if photo[:3] == b"\xff\xd8\xff" else ".png" if photo[:8] == b"\x89PNG\r\n\x1a\n" else ""
    if suffix:
        try:
            if cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8) is not None:
                return suffix
        except cv2.error:
            pass
    raise ValueError("A phone sent a file that is not a photo. Send the photo again.")


def _url64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


# --- HTTP --------------------------------------------------------------------------------------------------------------

STRANGE = "The address for phone photos does not answer as expected. Check the address and the internet connection."


class Replaced(RelayError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None                                                      # the pickup secret goes to the relay only


def _request(pairing: Pairing, method: str, path: str = "") -> bytes:
    request = urllib.request.Request(f"{pairing.relay}/v1/photos{path}", method=method,
                                     headers={"X-Pickup-Secret": pairing.secret, "User-Agent": "photo-relay-client/1"})
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=TIMEOUT) as answer:
            data = answer.read(MAX_PHOTO + 1)
            if answer.length and len(data) <= MAX_PHOTO:                 # bytes that were promised but did not come
                raise RelayError(OFFLINE)
            if len(data) > MAX_PHOTO:
                raise RelayError(STRANGE)
            return data
    except urllib.error.HTTPError as error:
        error.close()
        if error.code == 410:
            raise Replaced("This phone code is no longer in use. Make a new one on the Phones page.") from None
        if error.code == 429:
            raise RelayError("The daily limit for phone photos is reached. Photos sent now are collected tomorrow.") from None
        if error.code >= 500:
            raise RelayError("The service for phone photos has a fault. It is tried again.") from None
        raise RelayError(STRANGE) from None
    except urllib.error.URLError as error:
        if isinstance(error.reason, ssl.SSLError):
            raise RelayError("No secure connection for phone photos. Check the date and time of this PC.") from None
        raise RelayError(OFFLINE) from None
    except (OSError, http.client.HTTPException):
        raise RelayError(OFFLINE) from None


OFFLINE = "No internet connection. Photos from phones are collected when it is back."


# --- AES-GCM from Windows (bcrypt.dll) ---------------------------------------------------------------------------------

class _AuthInfo(ctypes.Structure):
    _fields_ = [("size", wintypes.ULONG), ("version", wintypes.ULONG),
                ("nonce", ctypes.c_char_p), ("nonce_size", wintypes.ULONG),
                ("bound", ctypes.c_char_p), ("bound_size", wintypes.ULONG),
                ("tag", ctypes.c_void_p), ("tag_size", wintypes.ULONG),
                ("mac", ctypes.c_void_p), ("mac_size", wintypes.ULONG),
                ("aad_done", wintypes.ULONG), ("data_done", ctypes.c_ulonglong), ("flags", wintypes.ULONG)]


TAG = 16


def aes_gcm_encrypt(key: bytes, nonce: bytes, data: bytes, bound: bytes = b"") -> bytes:
    """The encrypted data followed by the 16 byte tag, like WebCrypto."""
    tag = ctypes.create_string_buffer(TAG)
    return _crypt("BCryptEncrypt", key, nonce, data, bound, tag) + tag.raw


def aes_gcm_decrypt(key: bytes, nonce: bytes, data: bytes, bound: bytes = b"") -> bytes:
    """Raises ValueError when the key is wrong or anything was changed."""
    if len(nonce) != 12 or len(data) < TAG:
        raise ValueError("too short")
    return _crypt("BCryptDecrypt", key, nonce, data[:-TAG], bound, ctypes.create_string_buffer(data[-TAG:], TAG))


def _crypt(function: str, key: bytes, nonce: bytes, data: bytes, bound: bytes, tag) -> bytes:
    bcrypt = ctypes.WinDLL("bcrypt")
    pointer, ulong = ctypes.c_void_p, wintypes.ULONG
    bcrypt.BCryptGenerateSymmetricKey.argtypes = [pointer, ctypes.POINTER(pointer), pointer, ulong, ctypes.c_char_p, ulong, ulong]
    bcrypt.BCryptDestroyKey.argtypes = [pointer]
    call = getattr(bcrypt, function)
    call.argtypes = [pointer, ctypes.c_char_p, ulong, pointer, pointer, ulong, pointer, ulong, ctypes.POINTER(ulong), ulong]
    info = _AuthInfo(size=ctypes.sizeof(_AuthInfo), version=1, nonce=nonce, nonce_size=len(nonce), bound=bound, bound_size=len(bound),
                     tag=ctypes.addressof(tag), tag_size=TAG)
    bcrypt.BCryptOpenAlgorithmProvider.argtypes = [ctypes.POINTER(pointer), ctypes.c_wchar_p, ctypes.c_wchar_p, ulong]
    bcrypt.BCryptSetProperty.argtypes = [pointer, ctypes.c_wchar_p, ctypes.c_wchar_p, ulong, ulong]
    bcrypt.BCryptCloseAlgorithmProvider.argtypes = [pointer, ulong]
    aes, handle, size, out = pointer(), pointer(), ulong(), ctypes.create_string_buffer(max(1, len(data)))
    mode = "ChainingModeGCM"
    # Opened by name: Windows 7 has no ready-made handle for it.
    if bcrypt.BCryptOpenAlgorithmProvider(ctypes.byref(aes), "AES", None, 0):
        raise OSError("Windows could not prepare the key")
    try:
        if (bcrypt.BCryptSetProperty(aes, "ChainingMode", mode, 2 * (len(mode) + 1), 0)
                or bcrypt.BCryptGenerateSymmetricKey(aes, ctypes.byref(handle), None, 0, key, len(key), 0)):
            raise OSError("Windows could not prepare the key")
        if call(handle, data, len(data), ctypes.byref(info), None, 0, out, len(data), ctypes.byref(size), 0):
            raise ValueError("wrong key or damaged data")
    finally:
        if handle:
            bcrypt.BCryptDestroyKey(handle)
        bcrypt.BCryptCloseAlgorithmProvider(aes, 0)
    return out.raw[:size.value]
