"""Photo of a handwritten sheet -> checked data. `read_photo` is all the program needs."""
from __future__ import annotations

import hashlib
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .. import paths
from ..sheet import BLANK, MISSED, Sheet


class ReaderError(Exception):
    """The reader itself cannot work on this PC. The text is shown to the user."""


@dataclass
class Reading:
    sheet: Sheet | None = None          # run checks.check() on it: unclear values are in its doubts
    retake: str | None = None           # why a new photo is needed
    page: Path | None = None            # the straightened picture
    row_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)    # x, y, width, height on it, one per row


SAMPLE = 8              # carton lines that are read to see which side of a page is up
SEARCH = 8.0            # seconds for trying the other sides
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
            page = _right_way_up(photo, straighten_blank, models)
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


def _right_way_up(photo, straighten: Callable, models: list):
    """The straightened page. No ruled line shows which side of blank paper is up, but only then most lines say something like "2 x 38 = 76  8.200". The same
    shows whether the edge of a shadow was taken for the edge of the paper."""
    import cv2

    from .lines import find_all
    from .prepare import PhotoError
    best, most, first, end = None, -1, None, time.monotonic() + SEARCH
    turns = (None, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE)
    for turn, cut in ((None, True), (None, False), *((turn, cut) for cut in (True, False) for turn in turns[1:])):
        if best is not None and time.monotonic() > end:
            break
        try:
            page = straighten(photo if turn is None else cv2.rotate(photo, turn), cut)
        except PhotoError as e:
            first = first or e
            continue
        lines = [line for line in find_all(page) if line.kind == "carton"][:SAMPLE]
        with _lock:
            proved = sum(any(_a_product(m.look(line.crop, line.kind)[1].text) for m in models[:2]) for line in lines)
        if proved > most:
            best, most = page, proved
        if proved >= max(2, 0.4 * len(lines)):
            break
    if best is None:
        raise first
    return best


def _a_product(text: str) -> bool:
    """"2 x 38 = 76", and the weights behind it."""
    return any(int(m[1]) * int(m[2]) == int(m[3]) for m in re.finditer(r"(?<!\d)(\d{1,3}) ?[X×*] ?(\d{1,3})(?!\d)\D{1,6}(\d{1,4})(?=\D{1,6}\d[\d., ]{2})", text.upper()))


def read_page(page, models: list, development: bool = False, orders: dict[str, list[str]] | None = None) -> tuple[Sheet, list[tuple[int, int, int, int]]] | None:
    """The sheet on a straightened page and the box of each row, or None when no carton line is found. `models`: a pair of readers that do not know
    of each other, or two such pairs, the smaller ones first."""
    from .lines import LOOKS, find_all, same_lines, shown
    from .over import doubt, spots
    from .parse import LINE, TOTAL, _doubt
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
    place = lambda i: min(max(0, int((lines[i].box[1] + lines[i].box[3] / 2) / PITCH) - 1), len(page.places) - 1)      # each row was put on a line of its own
    if not page.lined:                                                  # nothing printed proves the rows: where two come close, a person compares them
        near = [k for k, i in enumerate(sources) if place(i) in page.unsure]
        for k in near:
            _doubt(sheet.rows[k].doubts, LINE)
        if 3 * len(near) > len(sheet.rows):
            sheet.doubts.append(BLANK)
    if sheet.rows and _missed_line(shared["missed"], lines, first):
        _doubt(sheet.doubts, TOTAL)                                     # a person compares it: with the true total check() shows that pieces are missing
        _doubt(sheet.doubts, f"{MISSED}{sheet.rows[-1].last}")
    if page.places:                                                     # show where the rows really are
        return sheet, [page.places[place(i)] for i in sources]
    return sheet, [tuple(int(n) for n in lines[i].box) for i in sources]


def _missed_line(places: list[tuple[float, float]], lines: list, first: dict) -> bool:
    """Is one of these rows below the table a carton line that was not found? Not when it was read as one thing that belongs there, like "TOTAL CARTONS 15" or
    "SHIP MODE SEA": carton lines have more numbers than one."""
    from .parse import Written, beside_the_total, settle

    def known(top: float, bottom: float) -> bool:
        here = [i for i, line in enumerate(lines) if line.kind in ("total", "note") and top <= line.box[1] + line.box[3] / 2 < bottom and i in first]
        digits = lambda text: re.sub(r"\D", "", text.upper().replace("O", "0"))
        if any(re.search("4030[24]0", d) and len(d) <= 10 for i in here for d in (digits(text.text) for _, text in first[i])):
            return True                                                 # "40x30x40 - 44 box": carton lines have more numbers behind that
        if len(here) == 2:                                              # "TOTAL = 476" in two pieces: the word, and the number beside it
            number = [i for i in here if not all(beside_the_total(text.text) and len(text.text.strip()) > 1 for _, text in first[i])]
            return len(number) == 1 and all(re.fullmatch(r"\W*\d{2,4}(?: +\w{2,6})?\W*", text.text) for _, text in first[number[0]])
        return len(here) == 1 and all(settle([Written("note", text.text)])[0].kind in ("total", "count", "ship", "word", "header") for _, text in first[here[0]])
    return any(not known(*place) for place in places)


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
