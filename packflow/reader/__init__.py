"""Photo of a handwritten sheet -> checked data. `read_photo` is all the program needs."""
from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .. import paths
from ..checks import FROM_LIST, ONE_ORDER
from ..sheet import BLANK, MISSED, PRINTED, Sheet


class ReaderError(Exception):
    """The reader itself cannot work on this PC. The text is shown to the user."""


@dataclass
class Reading:
    sheet: Sheet | None = None          # run checks.check() on it: unclear values are in its doubts
    retake: str | None = None           # why a new photo is needed
    page: Path | None = None            # the straightened picture
    row_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)    # x, y, width, height on it, one per row


HEAD = {"order": "order number"}        # as parse.HEAD, which is loaded with the first photo
SAMPLE = 8              # carton lines that are read to see which side of a page is up
SEARCH = 8.0            # seconds for trying the other sides
MISSING = "The files for reading handwriting are missing. Install the program again."
_lock = threading.Lock()
_models: list | None = None
_crew: ThreadPoolExecutor | None = None
_pictures = ThreadPoolExecutor(1, "pictures")       # one thread for all work with OpenCV that goes on beside the reading: see Recogniser.prepare()


def crew() -> ThreadPoolExecutor:
    """The threads that the recognisers work in, at most one for each processor. All photos share them, so two at once take no more of the PC than one."""
    global _crew
    if _crew is None:
        _crew = ThreadPoolExecutor(min(4, max(2, os.cpu_count() or 2)), "reader")
    return _crew


def _prepared(model, crop):
    """What the network of this reader gets to see, or None when the reader does everything itself (in tests)."""
    prepare = getattr(getattr(model, "lines", None), "prepare", None)
    return prepare(crop) if prepare else None


def look_at_all(jobs: Iterable[tuple]) -> list[tuple]:
    """[(reader, crop, kind)] -> what each reader makes of it: table and text. The networks work on several at the same time."""
    waits = []
    for model, crop, kind in jobs:
        ready = _prepared(model, crop)
        waits.append((model.look(crop, kind), None) if ready is None else (None, crew().submit(model.look, crop, kind, ready)))
    return [wait.result() if wait else done for done, wait in waits]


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
    from .forms import cut_off, from_above, is_form, level, read_form, straight, upside_down
    from .prepare import PhotoError, judge, load, straighten    # OpenCV is loaded with the first photo, not with the program

    try:
        photo = load(path)
    except PhotoError as e:
        return Reading(retake=str(e))
    lost = ""
    try:
        page = straight(photo, straighten(photo))
    except PhotoError as e:
        page, lost = None, str(e)
    if page is None or not is_form(page):
        page = level(photo) or from_above(photo) or page        # a form on a photo that was held askew, or taken at an angle
    if page is None:
        if (reason := judge(photo)) != lost:
            return Reading(retake=reason)
        try:
            page = _right_way_up(photo, straighten_blank, models)
        except PhotoError as e:
            return Reading(retake=str(e))
    del photo
    if page.lined and is_form(page):
        for turn in (False, True):
            side = upside_down(page) if turn else page
            if read := read_form(side, models, development, orders):
                if _heading_failed(read[0]) and (again := vars(side).get("photo")) is not None and (flat := from_above(again)) is not None:
                    for way in (flat, upside_down(flat)):
                        if other := read_form(way, models, development, orders):
                            if _better(read[0], other[0]):
                                return Reading(other[0], None, _keep(way.image, path), other[1])
                            _order_from(read[0], other[0])
                            break
                return Reading(read[0], None, _keep(side.image, path), read[1])
        if side := cut_off(page):
            return Reading(retake=f"The page is cut off at the {side}. Take the photo again with the whole page in it.", page=_keep(page.image, path))
    vars(page).pop("photo", None)                                # it is large
    if reason := judge(page):
        return Reading(retake=reason, page=_keep(page.image, path))
    kept = _keep(page.image if page.shown is None else page.shown, path)
    read = read_page(page, models, development, orders)
    if read is None:
        return Reading(retake="No carton lines were found. Take the photo again with the whole page in it.", page=kept)
    return Reading(read[0], None, kept, read[1])


def _heading_failed(sheet: Sheet) -> bool:
    """Was our blank not known by its printed names, or is its order number open? On a photo that was taken at an angle the small rows of the heading suffer first, and turned flat they can often be
    read (three of 50 office photos, 2 January 2027). To read every form like that was no better: 179 instead of 169 of 710 lines asked."""
    return PRINTED in sheet.doubts or HEAD["order"] in sheet.doubts


def _better(one: Sheet, other: Sheet) -> bool:
    """The second reading counts as a whole only when it knows the printed form, and the first did not. Never because it asks less: who chooses like that chooses mistakes."""
    return PRINTED in one.doubts and PRINTED not in other.doubts


def _order_from(sheet: Sheet, other: Sheet) -> None:
    """The order number of the second reading, when it is clear there, the same form, and the first reading has seen the same number without being sure."""
    if {PRINTED, HEAD["order"]} & {*sheet.doubts} == {HEAD["order"]} and PRINTED not in other.doubts and len(sheet.order) < 6 <= len(other.order):
        # "141" of 141000102 was all that the first reading had, and a person had to type a number that stood there plainly (2 January 2027). With the doubt of the second reading, if it has one.
        sheet.order, sheet.doubts = other.order, [d for d in sheet.doubts if d not in (HEAD["order"], ONE_ORDER)] + [d for d in (HEAD["order"], ONE_ORDER) if d in other.doubts]
        return
    if PRINTED not in sheet.doubts and HEAD["order"] in sheet.doubts and HEAD["order"] not in other.doubts and sheet.order and sheet.order == other.order:
        sheet.doubts = [d for d in sheet.doubts if d not in (HEAD["order"], ONE_ORDER)]
        if "style" in other.doubts or not other.style:
            return
        sheet.style, sheet.doubts = other.style, [d for d in sheet.doubts if d not in ("style", FROM_LIST)]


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
        seen = look_at_all([(m, line.crop, line.kind) for line in lines for m in models[:2]])
        proved = sum(any(_a_product(text.text) for _, text in seen[k:k + len(models[:2])]) for k in range(0, len(seen), len(models[:2])))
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
    from .stages import HEADING, STAGES, in_stages

    shared: dict = {}
    lines = find_all(page, LOOKS[0], shared)
    if not any(line.kind == "carton" for line in lines):
        return None
    pairs = max(1, len(models) // 2)
    order = [(look, pair) for look, pair in STAGES if pair < pairs]
    cuts: dict = {}                                                     # look -> its lines
    ready: dict[tuple[int, int, type], Future] = {}                     # look, line, kind of network -> the line as this network gets to see it
    asked: dict[tuple[int, int], dict[tuple[int, str], list[Future]]] = {}

    def cut(look: int) -> Future:
        how = LOOKS[look].cut
        if how not in cuts:
            cuts[how] = _pictures.submit(lambda: same_lines(lines, find_all(page, how, shared)))
        return cuts[how]

    def picture(look: int, i: int):
        line = lines[i] if LOOKS[look].cut == LOOKS[0] else cut(look).result()[i]
        return shown(line.crop, LOOKS[look]) if line else None

    def prepare(model, look: int, i: int, kind: str) -> tuple:
        """The crop, and what the network gets to see or, without one, what the reader says. None: the line is not found in this look."""
        if (crop := picture(look, i)) is None:
            return None, None, None
        given = _prepared(model, crop)
        return crop, given, model.look(crop, kind) if given is None else None

    def one(model, kind: str, wait: Future):
        crop, given, done = wait.result()
        if crop is None:
            return None
        table, text = model.look(crop, kind, given) if done is None else done
        if kind != "carton":
            text.confidence[:0]                                         # how sure each sign is will be asked for these lines (recognise.Later)
        return table, text

    def begin(model, look: int, i: int, kind: str) -> Future:
        own = getattr(model, "lines", None)
        key = look, i, type(own)
        if not hasattr(own, "prepare"):
            return crew().submit(one, model, kind, _pictures.submit(prepare, model, look, i, kind))
        if key not in ready:                                            # the big network of a kind sees the same as the small one
            ready[key] = _pictures.submit(prepare, model, look, i, kind)
        return crew().submit(one, model, kind, ready[key])

    def ask(look: int, pair: int, which: dict[int, str]) -> dict[tuple[int, str], list[Future]]:
        """Has these lines read, each only once in one look."""
        if LOOKS[look].cut != LOOKS[0]:
            cut(look)                                                   # before the lines that wait for it
        two, known = models[2 * pair:2 * pair + 2], asked.setdefault((look, pair), {})
        for line in which.items():
            if line not in known or any(wait.cancelled() for wait in known[line]):
                known[line] = [begin(model, look, *line) for model in (two[0], two[-1])]
        return known

    def see(look: int, pair: int, which: dict[int, str]) -> dict:
        """What is read here is mostly still unclear in the next look, and the recognisers work beside everything else: so they go on with the same lines
        while this look is put together. What nobody asks for in the end is thrown away."""
        for key in [key for key in ready if order.index((key[0], 0)) < order.index((look, 0))]:
            del ready[key]                                              # they are large, and that look is over
        known = ask(look, pair, which)
        for line in known.keys() - which.items():
            for wait in known[line]:
                wait.cancel()
        if (look, pair) == (0, 0):
            for later in dict.fromkeys(LOOKS[k].cut for k, _ in order):
                if later != LOOKS[0]:
                    cut(LOOKS.index(later))
        if (at := order.index((look, pair)) + 1) < len(order):
            # The second pair sees all lines once, and only then it is known which of them are unclear.
            likely = {} if (look, pair) == (0, 1) else {i: kind for i, kind in which.items() if kind != "header"}
            if order[at][1] == 0 and at // pairs < HEADING:
                likely.update((i, "header") for i, line in enumerate(lines) if line.kind == "header")
            ask(*order[at], likely)
        found = {i: tuple(wait.result() for wait in known[i, kind]) for i, kind in which.items()}
        read = {i: two for i, two in found.items() if two[0]}
        if (look, pair) == (0, 0):
            first.update(read)
        return read

    first: dict = {}
    try:
        sheet, sources = in_stages([line.kind for line in lines], see, pairs, development, orders)
    finally:
        waits = [*cuts.values(), *ready.values(), *(wait for known in asked.values() for two in known.values() for wait in two)]
        for wait in waits:
            wait.cancel()
        _pictures.submit(int).result()                                  # what is still being cut out is done before the next picture is worked on
    table = [i for i, line in enumerate(lines) if line.kind == "carton"]
    doubt(sheet, sources, first, dict(zip(table, spots([lines[i].crop for i in table]))))
    place = lambda i: min(max(0, int((lines[i].box[1] + lines[i].box[3] / 2) / PITCH) - 1), len(page.places) - 1)      # each row was put on a line of its own
    if not page.lined:                                                  # nothing printed proves the rows: where two come close, a person compares them
        near = [k for k, i in enumerate(sources) if place(i) in page.unsure]
        for k in near:
            if not _in_its_place(sheet, k):
                _doubt(sheet.rows[k].doubts, LINE)
        if 3 * len(near) > len(sheet.rows):
            sheet.doubts.append(BLANK)
    if sheet.rows and _missed_line(shared["missed"], lines, first, sum(r.total for r in sheet.rows)):
        _doubt(sheet.doubts, TOTAL)                                     # a person compares it: with the true total check() shows that pieces are missing
        _doubt(sheet.doubts, f"{MISSED}{sheet.rows[-1].last}")
    if page.places:                                                     # show where the rows really are
        return sheet, [page.places[place(i)] for i in sources]
    return sheet, [tuple(int(n) for n in lines[i].box) for i in sources]


def _in_its_place(sheet: Sheet, k: int) -> bool:
    """A row that another one comes close to: does its second half belong to that one? No, when every row of the page is complete: the halves go down the page in the same order,
    so there is only one way to join them. Complete means that both readers are sure of this row, all carton numbers go on from 1, every product and the page total fit, and the
    weight of this row goes with its pieces."""
    from .decode import ODD, against_the_others
    from .parse import LINE, TOTAL
    rows = sheet.rows
    if len(rows) < 4 or rows[k].doubts or TOTAL in sheet.doubts or not sheet.total or sheet.total != sum(r.total for r in rows):
        return False
    if any(LINE in r.doubts or r.total != r.cartons * r.pieces or r.first != (rows[i - 1].last + 1 if i else 1) or r.last != r.first + r.cartons - 1 for i, r in enumerate(rows)):
        return False
    return against_the_others(rows, [i for i, r in enumerate(rows) if not r.doubts])[k] <= ODD


def _missed_line(places: list[tuple[float, float]], lines: list, first: dict, total: int = 0) -> bool:
    """Is one of these rows below the table a carton line that was not found? Not when it was read as one thing that belongs there, like "TOTAL CARTONS 15" or
    "SHIP MODE SEA": carton lines have more numbers than one. `total`: what the lines make that were
    found. Where both readers see that number at the beginning of such a row, one of them with nothing at its end, it is the page total, whatever the scribble behind it ("306 Pcs"), and no line is missing."""
    from .parse import Written, beside_the_total, settle

    def known(top: float, bottom: float) -> bool:
        here = [i for i, line in enumerate(lines) if line.kind in ("total", "note") and top <= line.box[1] + line.box[3] / 2 < bottom and i in first]
        digits = lambda text: re.sub(r"\D", "", text.upper().replace("O", "0"))
        if any(re.search("4030[24]0", d) and len(d) <= 10 for i in here for d in (digits(text.text) for _, text in first[i])):
            return True                                                 # "40x30x40 - 44 box": carton lines have more numbers behind that
        if total and any(any(re.match(rf"\W*{total}(?!\d)", text.text) for _, text in first[i]) and all(re.match(rf"\W*{total}", text.text) for _, text in first[i]) for i in here):
            return True                                                 # "738 CA" and "738209": 738 PCS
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
