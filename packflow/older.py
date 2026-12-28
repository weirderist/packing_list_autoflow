"""Windows 7. The same program runs there with Python 3.8 and a browser of its own (packaging/build.py --windows-7), and with a new Python everywhere else.
Here is what newer Pythons have and 3.8 has not, and what an old Windows needs before the program starts."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import BinaryIO, Iterator, Sequence


def together(a: Sequence, b: Sequence) -> Iterator[tuple]:
    """zip(a, b, strict=True): a value too many or too few is an error, never left out in silence."""
    if len(a) != len(b):
        raise ValueError(f"{len(a)} and {len(b)} values do not belong together")
    return zip(a, b)


def without_start(text: str, start: str) -> str:
    return text[len(start):] if start and text.startswith(start) else text


def without_end(text: str, end: str) -> str:
    return text[:-len(end)] if end and text.endswith(end) else text


def sha256(file: BinaryIO) -> str:
    """Of a file that is open for reading, without taking all of it into memory."""
    sum_ = hashlib.sha256()
    while part := file.read(1 << 20):
        sum_.update(part)
    return sum_.hexdigest()


def edition() -> str:
    """"-Windows-7" in the package for Windows 7, otherwise nothing. An update must be of the same kind."""
    return "-Windows-7" if own_browser() else ""


def own_browser() -> str:
    """The browser inside the package for Windows 7: new versions of Chrome and Edge do not run there. Otherwise nothing: the PC's own is used."""
    app = Path(__file__).absolute().parent.parent            # versions/1.2.3/app
    browser = app.parent / "browser/chrome.exe"
    return str(browser) if app.name == "app" and browser.is_file() else ""


def no_old_windows_bar(profile: Path) -> None:
    """The browser inside the package says in every window that Windows 7 gets no updates any more. That is switched off in the program's own browser
    folder, before the browser starts. What else is in the file stays: the key that the browser keeps its cookies with is there too."""
    if not own_browser():
        return
    file, new = profile / "Local State", profile / "Local State.packflow"
    try:
        chosen = json.loads(file.read_text("utf-8"))
    except (FileNotFoundError, ValueError):
        chosen = {}
    except OSError:
        return                                               # in use just now: the bar is only in the way, so nothing is risked for it
    if not isinstance(chosen, dict):
        chosen = {}
    if not isinstance(chosen.get("browser"), dict):
        chosen["browser"] = {}
    if chosen["browser"].get("suppress_unsupported_os_warning") is True:
        return
    chosen["browser"]["suppress_unsupported_os_warning"] = True
    try:
        profile.mkdir(parents=True, exist_ok=True)
        new.write_text(json.dumps(chosen), "utf-8")
        os.replace(str(new), str(file))                      # whole or not at all
    except OSError:
        pass


def no_login_try(profile: Path) -> Path:
    """In a new browser folder Chrome and Edge find out whether the Windows account has an empty password: they try to sign in to Windows with one. Each time that is a wrong
    password, and after ten of them Windows locks the account for ten minutes: 99 times on the owner's laptop, by our tests (27 December 2026). They do not try when the folder says
    that they know already. A folder that has been used knows, and is not touched."""
    file = profile / "Local State"
    if not file.exists():
        try:
            profile.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps({"password_manager": {"os_password_blank": False, "os_password_last_changed": "9000000000000000000"}}), "utf-8")
        except OSError:
            pass
    return profile


def end_left_open(program: str, since: float) -> int:
    """Ends what is still open of this program file and was started after `since` (time.time()). How many there were.
    The self-test of an update starts the browser once, and on a busy PC parts of it stayed open: Windows then refused to rename the new version, and the update failed (28 December 2026)."""
    import ctypes
    from ctypes import wintypes as w
    kernel, psapi = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi")
    kernel.OpenProcess.restype, kernel.OpenProcess.argtypes = w.HANDLE, (w.DWORD, w.BOOL, w.DWORD)
    kernel.QueryFullProcessImageNameW.argtypes = (w.HANDLE, w.DWORD, w.LPWSTR, ctypes.POINTER(w.DWORD))
    kernel.GetProcessTimes.argtypes = (w.HANDLE,) + (ctypes.POINTER(w.FILETIME),) * 4
    kernel.TerminateProcess.argtypes, kernel.WaitForSingleObject.argtypes, kernel.CloseHandle.argtypes = (w.HANDLE, w.UINT), (w.HANDLE, w.DWORD), (w.HANDLE,)
    ids, used = (w.DWORD * 8192)(), w.DWORD()
    psapi.EnumProcesses(ids, ctypes.sizeof(ids), ctypes.byref(used))
    ended = 0
    for one in ids[:used.value // ctypes.sizeof(w.DWORD)]:
        handle = kernel.OpenProcess(0x1000 | 0x0001 | 0x00100000, False, one)          # ask about it, end it, wait for it
        if not handle:
            continue
        try:
            name, size = ctypes.create_unicode_buffer(32768), w.DWORD(32768)
            born, *rest = times = [w.FILETIME() for _ in range(4)]
            if (kernel.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(size)) and os.path.normcase(name.value) == os.path.normcase(os.path.abspath(program))
                    and kernel.GetProcessTimes(handle, *map(ctypes.byref, times)) and ((born.dwHighDateTime << 32) + born.dwLowDateTime) / 1e7 - 11644473600 >= since - 1
                    and kernel.TerminateProcess(handle, 1)):
                kernel.WaitForSingleObject(handle, 5000)
                ended += 1
        finally:
            kernel.CloseHandle(handle)
    return ended


def sound_handles() -> None:
    """The program has no black window, so it has no standard handles either. Windows 7 may leave rubbish in their place, above all after a restart by the update. Every program
    that is started from here inherits them, and Windows refuses that: "The handle is invalid", and the ERP could not be opened. Seen on an office PC on 26 December 2026."""
    if sys.platform != "win32":
        return
    import ctypes
    put = ctypes.windll.kernel32.SetStdHandle
    put.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    for number, stream in ((-10, sys.stdin), (-11, sys.stdout), (-12, sys.stderr)):
        if stream is None:                                   # then Python did not find a sound one
            put(number & 0xFFFFFFFF, None)


def prepare() -> None:
    """Before anything else runs."""
    sound_handles()
    if not own_browser():
        return
    if sys.getwindowsversion()[:2] < (6, 3):
        os.environ["NODE_SKIP_PLATFORM_CHECK"] = "1"         # the browser control runs on Windows 7, but asks for a newer one
    for name in ("GOOGLE_API_KEY", "GOOGLE_DEFAULT_CLIENT_ID", "GOOGLE_DEFAULT_CLIENT_SECRET"):
        os.environ.setdefault(name, "no")                    # else a bar "Google API keys are missing" lies over the menu of every window
    certificates = Path(own_browser()).with_name("certificates.pem")
    if certificates.is_file():                               # an old Windows does not know who signs the web sites of today
        os.environ.setdefault("SSL_CERT_FILE", str(certificates))
