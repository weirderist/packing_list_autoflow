"""Settings of this PC. The password is sealed with Windows (DPAPI): only this Windows user on this PC can open it."""
from __future__ import annotations

import base64
import ctypes
import json
import logging
import os
import threading
import time
from ctypes import wintypes
from dataclasses import asdict, dataclass, field, replace
from urllib.parse import urlsplit

from . import paths
from .older import own_browser

CHOICES = {"login": ("supplier", "master"), "browser": ("chrome", "edge")}
LOCK = threading.RLock()          # held from load() to save() by whoever changes something


class Invalid(Exception):
    """A value the person must correct. The text is shown to them."""


# May sheets be entered that no person has compared with the photo? The owner decided it for 0.9.7 (25 December 2026): sheets that were read without a doubt go in
# by themselves. False takes that back for everybody, whatever was chosen in Settings.
WITHOUT_A_LOOK = True


@dataclass(frozen=True)
class Settings:
    erp_url: str = ""
    login: str = "supplier"          # "supplier" or "master"
    user: str = ""
    sealed: str = field(default="", repr=False)   # the password, sealed; read it with .password
    browser: str = "chrome"          # "chrome" or "edge"
    practice: bool = True
    over_percent: int = 10           # allowed difference from the ordered quantity
    look_first: bool = False         # a person compares also a sheet that was read without a doubt before it is entered
    look_chosen: bool = False        # somebody chose that in 0.9.7 or later. Older versions wrote "yes" for everybody, so that counts for nothing
    phone_address: str = ""          # the relay for phone photos, https://...
    phone_pairing: str = field(default="", repr=False)   # Pairing.text() of relay_client, sealed

    @property
    def password(self) -> str:
        return unseal(self.sealed) if self.sealed else ""

    def missing(self) -> list[str]:
        names = {"erp_url": "ERP address", "user": "user name", "sealed": "password"}
        return [text for key, text in names.items() if not getattr(self, key)]

    def public(self) -> dict:
        """What the page may see: everything except the password and the phone code."""
        out = asdict(self)
        out["password_saved"] = bool(out.pop("sealed"))
        del out["phone_pairing"]
        out["look_first_may_change"] = WITHOUT_A_LOOK
        out["own_browser"] = bool(own_browser())
        return out

    def scrub(self, text: str) -> str:
        """The text without the password, for logs and messages."""
        try:
            secret = self.password
        except OSError:
            return text
        return text.replace(secret, "***") if secret else text


def load() -> Settings:
    try:
        saved = json.loads(_patiently(lambda: paths.settings().read_text("utf-8")))
        known = {k: v for k, v in saved.items() if k in Settings.__dataclass_fields__}
        return Settings(**{**known, "look_first": not WITHOUT_A_LOOK or known.get("look_chosen", False) and known.get("look_first", False)})
    except FileNotFoundError:
        return Settings()
    except (ValueError, AttributeError, TypeError):
        logging.getLogger("packflow").error("The settings file is damaged; the standard settings are used")
        return Settings()


def save(settings: Settings) -> None:
    path = paths.settings()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(settings), indent=1), "utf-8")
    _patiently(lambda: os.replace(str(temporary), str(path)))


def _patiently(action):
    """Windows refuses to replace a file in the moment somebody reads it, and to read it in the moment it is replaced. Both are over at once."""
    for left in range(100, -1, -1):
        try:
            return action()
        except PermissionError:
            if not left:
                raise
            time.sleep(0.02)


def changed(old: Settings, form: dict) -> Settings:
    """The settings after the person saved the form. An empty password keeps the saved one."""
    url = str(form.get("erp_url", "")).strip()
    if url:
        try:
            parts = urlsplit(url)
            good = parts.scheme in ("http", "https") and parts.hostname and not parts.username
        except ValueError:
            good = False
        if not good:
            raise Invalid("The ERP address must start with http:// or https://")
    for key, allowed in CHOICES.items():
        if form.get(key) not in allowed:
            raise Invalid(f"Choose a value for {key}")
    if not isinstance(form.get("practice"), bool):
        raise Invalid("Choose practice mode on or off")
    look = form.get("look_first", old.look_first)
    if not isinstance(look, bool):
        raise Invalid("Choose what happens with clear sheets")
    chosen = old.look_chosen or look != old.look_first
    look = look or not WITHOUT_A_LOOK
    percent = str(form.get("over_percent", "")).strip()
    if not (percent.isascii() and percent.isdigit() and int(percent) <= 100):
        raise Invalid("The allowed difference must be a whole number from 0 to 100")
    phone = str(form.get("phone_address", old.phone_address)).strip()
    if phone and phone != old.phone_address:
        from .relay_client import make_pairing        # only here: it needs the picture library
        try:
            phone = make_pairing(phone).relay
        except ValueError as error:
            raise Invalid(str(error)) from None
    password = str(form.get("password") or "")
    return replace(old, erp_url=url, user=str(form.get("user", "")).strip(), phone_address=phone, practice=form["practice"], look_first=look, look_chosen=chosen, over_percent=int(percent),
                   sealed=seal(password) if password else old.sealed, **{key: form[key] for key in CHOICES})


# --- Windows data protection -------------------------------------------------------------------------------------------

class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_char))]


def seal(text: str) -> str:
    return base64.b64encode(_protect("CryptProtectData", text.encode("utf-8"))).decode("ascii")


def unseal(sealed: str) -> str:
    return _protect("CryptUnprotectData", base64.b64decode(sealed)).decode("utf-8")


def _protect(function: str, data: bytes) -> bytes:
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    buffer = ctypes.create_string_buffer(data, len(data))
    source, result = _Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), _Blob()
    no_window = 1
    if not getattr(crypt32, function)(ctypes.byref(source), None, None, None, None, no_window, ctypes.byref(result)):
        raise OSError("Windows could not open the saved password. Type it again in Settings.")
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        kernel32.LocalFree(ctypes.cast(result.data, ctypes.c_void_p))
