"""Photo of a handwritten sheet -> checked data. `read_photo` is all the program needs."""
from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field
from pathlib import Path

from .. import paths
from ..sheet import Sheet


class ReaderError(Exception):
    """The reader itself cannot work on this PC. The text is shown to the user."""


@dataclass
class Reading:
    sheet: Sheet | None = None          # run checks.check() on it: unclear values are in its doubts
    retake: str | None = None           # why a new photo is needed
    page: Path | None = None            # the straightened picture
    row_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)    # x, y, width, height on it, one per row


MISSING = "The files for reading handwriting are missing. Install the program again."
_lock = threading.Lock()
_models: list | None = None


def load_models() -> list:
    """The recognisers, loaded once and shared. Raises ReaderError when they are missing or broken."""
    global _models
    with _lock:
        if _models is None:
            try:
                from .recognise import load_recognisers
                models = list(load_recognisers())
            except Exception as e:
                raise ReaderError(MISSING) from e
            if not models:
                raise ReaderError(MISSING)
            _models = models
        return _models


def read_photo(path: str | Path, development: bool = False, orders: dict[str, list[str]] | None = None) -> Reading:
    """Reads one photo. `development` lets a single recogniser through; the program itself never sets it. `orders`: the ERP's orders and their styles."""
    models = load_models()
    from .decode import decode_page
    from .join import join                                      # OpenCV is loaded with the first photo, not with the program
    from .lines import find_all
    from .parse import Written
    from .prepare import PhotoError, judge, load, straighten

    try:
        photo = load(path)
    except PhotoError as e:
        return Reading(retake=str(e))
    try:
        page = straighten(photo)
    except PhotoError as e:
        return Reading(retake=judge(photo) or str(e))
    del photo
    if reason := judge(page):
        return Reading(retake=reason, page=_keep(page.image, path))
    lines = find_all(page)
    kept = _keep(page.image, path)
    del page
    if not any(line.kind == "carton" for line in lines):
        return Reading(retake="No carton lines were found. Take the photo again with the whole page in it.", page=kept)

    readings = []
    with _lock:
        for model in models[:2]:
            seen = [model.look(line.crop, line.kind) for line in lines]
            readings.append(decode_page([Written(line.kind, t.text, tuple(t.confidence)) for line, (_, t) in zip(lines, seen)], [table for table, _ in seen]))
    boxes = [tuple(int(n) for n in lines[i].box) for i in readings[0].sources]
    return Reading(join(readings, development=development, orders=orders), None, kept, boxes)


def _keep(image, photo: str | Path) -> Path | None:
    """Saves the straightened page for the screen, named by the content of the photo."""
    import cv2
    folder = paths.home() / "Read"
    folder.mkdir(exist_ok=True)
    file = folder / f"{hashlib.sha256(Path(photo).read_bytes()).hexdigest()[:20]}.jpg"
    good, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not good:
        return None
    file.write_bytes(data)                                      # cv2.imwrite cannot write to folders with special letters
    return file
