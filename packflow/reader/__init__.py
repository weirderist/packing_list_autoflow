"""Photo of a handwritten sheet -> checked data. `read_photo` is all the program needs."""
from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field
from pathlib import Path

from .. import paths
from ..sheet import BLANK, Sheet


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
    from .blank import straighten_blank
    from .forms import is_form, read_form, straight, upside_down
    from .prepare import PhotoError, judge, load, straighten    # OpenCV is loaded with the first photo, not with the program

    try:
        photo = load(path)
    except PhotoError as e:
        return Reading(retake=str(e))
    try:
        page = straighten(photo)
    except PhotoError as no_lines:
        if (reason := judge(photo)) != str(no_lines):
            return Reading(retake=reason)
        try:
            page = straighten_blank(photo)
        except PhotoError as e:
            return Reading(retake=str(e))
    if page.lined:
        page = straight(photo, page)
    del photo
    if page.lined and is_form(page):
        for side in (page, upside_down(page)):
            if read := read_form(side, models, development, orders):
                return Reading(read[0], None, _keep(side.image, path), read[1])
    if reason := judge(page):
        return Reading(retake=reason, page=_keep(page.image, path))
    kept = _keep(page.image if page.shown is None else page.shown, path)
    read = read_page(page, models, development, orders)
    if read is None:
        return Reading(retake="No carton lines were found. Take the photo again with the whole page in it.", page=kept)
    return Reading(read[0], None, kept, read[1])


def read_page(page, models: list, development: bool = False, orders: dict[str, list[str]] | None = None) -> tuple[Sheet, list[tuple[int, int, int, int]]] | None:
    """The sheet on a straightened page and the box of each row, or None when no carton line is found. `models`: a pair of readers that do not know
    of each other, or two such pairs, the smaller ones first."""
    from .lines import LOOKS, find_all, same_lines, shown
    from .over import doubt, spots
    from .prepare import PITCH
    from .stages import in_stages

    shared: dict = {}
    lines = find_all(page, LOOKS[0], shared)
    cuts = {LOOKS[0]: lines}
    if not any(line.kind == "carton" for line in lines):
        return None

    def see(look: int, pair: int, which: dict[int, str]) -> dict:
        how = LOOKS[look]
        if how.cut not in cuts:
            cuts[how.cut] = same_lines(lines, find_all(page, how.cut, shared))
        two = models[2 * pair:2 * pair + 2]
        crops = {i: shown(line.crop, how) for i in which if (line := cuts[how.cut][i])}
        with _lock:
            read = {i: (two[0].look(crop, which[i]), two[-1].look(crop, which[i])) for i, crop in crops.items()}
        if (look, pair) == (0, 0):
            first.update(read)
        return read

    first: dict = {}
    sheet, sources = in_stages([line.kind for line in lines], see, max(1, len(models) // 2), development, orders)
    table = [i for i, line in enumerate(lines) if line.kind == "carton"]
    doubt(sheet, sources, first, dict(zip(table, spots([lines[i].crop for i in table]))))
    if not page.lined:
        sheet.doubts.append(BLANK)
    if page.places:                                                     # each row was put on a line of its own: show where it really is
        return sheet, [page.places[min(max(0, int((lines[i].box[1] + lines[i].box[3] / 2) / PITCH) - 1), len(page.places) - 1)] for i in sources]
    return sheet, [tuple(int(n) for n in lines[i].box) for i in sources]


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
