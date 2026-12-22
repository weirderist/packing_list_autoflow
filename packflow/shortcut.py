"""Windows shortcuts, through Windows itself. Not through WScript.Shell: it loses letters that are not in the PC's code page, such as a Hindi user name."""
from __future__ import annotations

import contextlib
import ctypes
import uuid
from collections.abc import Iterator
from ctypes import wintypes
from pathlib import Path

LINK_CLASS, LINK = "00021401-0000-0000-C000-000000000046", "000214F9-0000-0000-C000-000000000046"      # IShellLinkW
DISK = "0000010B-0000-0000-C000-000000000046"                                                          # IPersistFile
DESKTOP = "B4BFCC3A-DB2C-424C-B029-7FE99A87C641"
TEXT, NUMBER, POINTER = ctypes.c_wchar_p, ctypes.c_int, ctypes.c_void_p


def make(file: Path, target: Path, about: str) -> None:
    with _link() as (link, disk):
        _call(link, 20, (TEXT,), str(target))                    # SetPath
        _call(link, 7, (TEXT,), about)                           # SetDescription
        _call(disk, 6, (TEXT, NUMBER), str(file), 1)             # Save


def target_of(file: Path) -> str:
    """Where an existing shortcut leads; empty when it does not lead to a file or folder."""
    room = ctypes.create_unicode_buffer(1024)
    with _link() as (link, disk):
        _call(disk, 5, (TEXT, wintypes.DWORD), str(file), 0)     # Load
        _call(link, 3, (POINTER, NUMBER, POINTER, wintypes.DWORD), room, len(room), None, 0)      # GetPath
    return room.value


def desktop() -> Path:
    """Windows is asked, because OneDrive may have moved the desktop."""
    out = POINTER()
    ctypes.OleDLL("shell32").SHGetKnownFolderPath(_id(DESKTOP), 0, None, ctypes.byref(out))
    try:
        return Path(ctypes.wstring_at(out))
    finally:
        ctypes.windll.ole32.CoTaskMemFree(out)


@contextlib.contextmanager
def _link() -> Iterator[tuple[POINTER, POINTER]]:
    """An empty shortcut, and the part of it that loads and saves."""
    ole = ctypes.OleDLL("ole32")
    ole.CoInitialize(None)
    link, disk, in_process = POINTER(), POINTER(), 1
    try:
        ole.CoCreateInstance(_id(LINK_CLASS), None, in_process, _id(LINK), ctypes.byref(link))
        _call(link, 0, (POINTER, POINTER), _id(DISK), ctypes.byref(disk))
        yield link, disk
    finally:
        for thing in (disk, link):
            if thing:
                _call(thing, 2, ())                              # Release
        ctypes.windll.ole32.CoUninitialize()


def _call(thing: POINTER, number: int, types: tuple, *values) -> None:
    table = ctypes.cast(thing, ctypes.POINTER(ctypes.POINTER(POINTER)))[0]
    result = ctypes.c_ulong if number == 2 else ctypes.HRESULT
    ctypes.WINFUNCTYPE(result, POINTER, *types)(table[number])(thing, *values)


def _id(text: str):
    return ctypes.create_string_buffer(uuid.UUID(text).bytes_le, 16)
