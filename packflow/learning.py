"""Finished sheets with their photos, packed into one file, so that the readers can learn from them. The file stays in the user's folder:
a person carries it to the PC where the readers are trained, the program sends nothing. No address, user name or password goes into it."""
from __future__ import annotations

import json
import logging
import threading
import zipfile
from datetime import datetime
from pathlib import Path

from . import __version__, paths
from .inbox import Refused
from .store import Store

log = logging.getLogger("packflow")
_one = threading.Lock()


def pack(store: Store) -> tuple[Path, int]:
    """Every sheet goes into one file only, once its values are proven: entered, or typed in practice mode. Returns the file and how many sheets it has."""
    if not _one.acquire(blocking=False):
        raise Refused("The file is being made already")
    try:
        sheets = [s for s in store.not_packed() if Path(s["path"]).is_file()]
        if not sheets:
            raise Refused("There are no new finished sheets")
        file = paths.free_name(paths.learning(), f"Sheets {datetime.now():%Y-%m-%d %H%M}.zip")
        part = file.with_suffix(".part")
        try:
            with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as out:       # photos do not get smaller
                values = []
                for s in sheets:
                    photo = f"{s['id']:06d}{Path(s['path']).suffix.lower()}"
                    out.write(s["path"], photo)
                    values.append({"photo": photo, "hash": s["hash"], "state": s["state"], "time": s["updated"], "sheet": s["sheet"], "confirmed": s["confirmed"],
                                   "read_as": json.loads(s["by_hand"]) if s["by_hand"] else None})         # what the reader had found before a person corrected it
                out.writestr("sheets.json", json.dumps({"version": __version__, "sheets": values}))
            part.replace(file)
        except OSError as e:
            log.warning("the file for training could not be made: %s", e)
            part.unlink(missing_ok=True)
            raise Refused("The file could not be written. Is the disk full?") from None
        store.packed([s["id"] for s in sheets], file.name)
        return file, len(sheets)
    finally:
        _one.release()
