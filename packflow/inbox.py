"""The Inbox folder: photos that are put here together (WhatsApp, drag and drop) become one batch."""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

from . import paths, shortcut

log = logging.getLogger("packflow")

PHOTOS = (".jpg", ".jpeg", ".png")
HIDDEN = (".part", ".tmp", ".crdownload", ".ini", ".db")     # half copied files and files Windows makes itself
SETTLE = 1.0                                                 # seconds a file must stay the same before it is used
GATHER = 4.0                                                 # seconds without a new photo, then what is there is one batch
TOO_LONG = 30.0                                              # one file that never gets ready must not hold up the others
RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"{d}{n}" for d in ("COM", "LPT") for n in range(1, 10))}


class Refused(Exception):
    """The program does not do what was asked. The text says why and is shown to the person."""


class Inbox:
    def __init__(self, settle: float = SETTLE, gather: float = GATHER):
        self._settle, self._gather = settle, gather
        self._seen: dict[Path, tuple[tuple[int, int], float]] = {}
        self._lock = threading.Lock()

    def look(self) -> tuple[list[Path], int, list[str]]:
        """Photos that are ready, how many are still being copied, and names of files that are not photos."""
        ready, copying, other, seen = [], 0, [], {}
        with self._lock:
            for path in sorted(paths.inbox().iterdir(), key=lambda p: p.name.lower()):
                if not path.is_file() or path.name.startswith((".", "~")) or path.suffix.lower() in HIDDEN:
                    continue
                if path.suffix.lower() not in PHOTOS:
                    other.append(path.name)
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                shape = (stat.st_size, stat.st_mtime_ns)
                before = self._seen.get(path)
                seen[path] = before if before and before[0] == shape else (shape, time.monotonic())
                if stat.st_size and time.monotonic() - seen[path][1] >= self._settle and _is_free(path):
                    ready.append(path)
                else:
                    copying += 1
            self._seen = seen
        return ready, copying, other

    def batch(self, now: bool = False) -> list[Path]:
        """The photos that were put here together, or nothing while more may be coming. `now`: do not wait for more."""
        ready, copying, _ = self.look()
        with self._lock:
            ages = [time.monotonic() - since for _, since in self._seen.values()]
        complete = not copying and ages and min(ages) >= self._gather
        return ready if ready and (now or complete or max(ages) >= TOO_LONG) else []


def _is_free(path: Path) -> bool:
    """False while another program is still writing the file."""
    try:
        with open(path, "r+b" if os.access(path, os.W_OK) else "rb"):
            return True
    except OSError:
        return False


def keep(folder: Path, name: str, data: bytes) -> Path:
    """Save a photo that came through the window."""
    if data[:3] == b"\xff\xd8\xff":
        suffix = ".jpg"
    elif data[:8] == b"\x89PNG\r\n\x1a\n":
        suffix = ".png"
    else:
        raise Refused(f"{name[:80]} is not a JPG or PNG photo")
    stem = "".join(c if c.isalnum() or c in " ._-()" else "_" for c in Path(name.replace("\\", "/")).stem).strip(" .")[:80]
    if not stem or stem.split(".")[0].strip().upper() in RESERVED:
        stem = f"photo {stem}".strip()
    path = paths.free_name(folder, stem + suffix)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.rename(path)
    return path


def make_shortcut(folder: Path | None = None) -> None:
    """Put a shortcut called Inbox on the desktop. Tests give another folder."""
    try:
        file = (folder or shortcut.desktop()) / "Inbox.lnk"
        if file.exists() and os.path.normcase(shortcut.target_of(file)) != os.path.normcase(paths.inbox()):
            raise Refused("The desktop already has another shortcut called Inbox. Rename it and try again.")
        shortcut.make(file, paths.inbox(), "Photos of packing lists")
    except OSError:
        log.exception("shortcut")
        raise Refused("The shortcut could not be made") from None
