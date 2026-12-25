"""The Inbox folder: a photo that is put here is taken out at once, so the person sees that the program has it. Photos put here together are one batch."""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

from . import paths, shortcut

log = logging.getLogger("packflow")

PHOTOS = (".jpg", ".jpeg", ".jfif", ".png")              # Windows saves JPG photos from a web page as .jfif
HIDDEN = (".part", ".tmp", ".crdownload", ".ini", ".db")     # half copied files and files Windows makes itself
SETTLE = 1.0                                                 # seconds a file must stay the same before it is used
GATHER = 4.0                                                 # seconds without a new photo, then the batch is complete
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

    def is_over(self, quiet: float, copying: int) -> bool:
        """Is the batch complete? `quiet`: seconds since its last photo was taken; `copying`: photos that are not ready yet."""
        return quiet >= (TOO_LONG if copying else self._gather)


def _is_free(path: Path) -> bool:
    """False while another program is still writing the file, or holds it so that it cannot be moved."""
    try:
        with open(path, "r+b" if os.access(path, os.W_OK) else "rb"):
            pass
        os.rename(path, path)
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
