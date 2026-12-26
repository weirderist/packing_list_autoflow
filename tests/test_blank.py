"""Sheets on paper without ruled lines, and what their writers do differently: 13-13 for one carton, names above the columns, cartons counted by box.
All values are made up."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from packflow import correct, reader
from packflow.checks import check
from packflow.reader import decode, stages
from packflow.reader.blank import straighten_blank
from packflow.reader.join import join
from packflow.reader.lines import find_all
from packflow.reader.parse import Written, parse, parse_line
from packflow.reader.prepare import PITCH, PhotoError, straighten
from packflow.sheet import BLANK, Row, Sheet
from tests.test_reader_decode import table

ROWS = ["1-1   36    1x33 = 33    6.500  7.500", "2-2   38    1x43 = 43    8.500  9.500", "3-4   40    2x38 = 76    8.200  9.200",
        "5-6   42    2x40 = 80    8.200  9.200", "7-7   44    1x11 = 11    2.500  3.200", "8-8   46    1x12 = 12    2.700  3.400"]
HEAD = ["STYLE NO : T10S54-ABC-ROSE-551", "ORDER NO : 990000001", "COLOR : BLUE", "SHIP : SEA"]


def page(lean: float = 0.0, edge: bool = False) -> np.ndarray:
    img = np.full((1500, 1130, 3), 238, np.uint8)
    for i, text in enumerate([*HEAD, *ROWS]):
        cv2.putText(img, text, (100, 120 + 78 * i + (40 if i >= len(HEAD) else 0)), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (140, 70, 50), 3, cv2.LINE_AA)
    if lean:
        img = cv2.warpAffine(img, cv2.getRotationMatrix2D((565, 750), lean, 1), (1130, 1500), borderValue=(238, 238, 238))
    if edge:
        img[:, 1122:] = 40
    return img


@pytest.mark.parametrize("turn", [-9, 8])
def test_a_page_turned_by_many_degrees_is_made_level_first(turn):
    """A slanted hand on a page that was photographed at an angle: the rows were too steep to be followed, and words went to the wrong row."""
    img = cv2.warpAffine(climbing(), cv2.getRotationMatrix2D((565, 750), turn, 0.9), (1130, 1500), borderValue=(238, 238, 238))
    level = straighten_blank(img)
    assert [line.kind for line in find_all(level)].count("carton") == len(SLANTED) and len(level.places) == len(HEAD) + len(SLANTED)


@pytest.mark.parametrize("lean, edge", [(0, False), (2, False), (-2, True)])
def test_rows_of_writing_are_levelled(lean, edge):
    with pytest.raises(PhotoError):
        straighten(page(lean, edge))
    level = straighten_blank(page(lean, edge))
    lines = [line for line in find_all(level) if line.kind == "carton"]
    assert not level.lined and len(lines) == len(ROWS)
    for line in lines:                                                  # one row each: nothing of the row above or below
        assert line.box[3] < 0.95 * PITCH, line.box
        assert line.box[0] + line.box[2] < level.image.shape[1] - 8     # the edge of the scan is not part of a line


def climbing(sums: bool = False) -> np.ndarray:
    """Rows that climb more and more down the page, as in a hand that writes at a slant: at the bottom the weights stand beside the row above. With `sums`
    the pieces of one size are added up behind a bracket, and small cartons have a ring around their number."""
    img = np.full((1500, 1130, 3), 238, np.uint8)
    for i, text in enumerate(HEAD):
        cv2.putText(img, text, (90, 80 + 62 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (140, 70, 50), 3, cv2.LINE_AA)
    for i, row in enumerate(SLANTED):
        climb = -0.02 - 0.011 * i
        for x, text in zip((80, 230, 370, 560, 790, 950), row):
            y = int(400 + 74 * i + climb * (x - 80))
            cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (140, 70, 50), 3, cv2.LINE_AA)
            if sums and x == 560 and i % 2:
                cv2.ellipse(img, (x + 62, y - 50), (14, 52), 0, -90, 90, (140, 70, 50), 3, cv2.LINE_AA)
                cv2.putText(img, "99", (x + 90, y - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (140, 70, 50), 3, cv2.LINE_AA)
            if sums and x == 80 and i % 2:
                cv2.ellipse(img, (x + 18, y - 10), (52, 33), 0, 0, 360, (140, 70, 50), 3, cv2.LINE_AA)
    return img


SLANTED = [(f"{i + 1}", f"{36 + 2 * (i // 2)}", f"1x{n}", f"{n}", f"{n * 0.2:.1f}00", f"{n * 0.2 + 1:.1f}00") for i, n in enumerate((45, 47, 49, 43, 41, 44, 46, 42, 48, 40))]


@pytest.mark.parametrize("sums", [False, True])
def test_rows_that_climb_are_followed_from_word_to_word(sums):
    level = straighten_blank(climbing(sums))
    lines = [line for line in find_all(level) if line.kind == "carton"]
    assert len(lines) == len(SLANTED) and len(level.places) == len(HEAD) + len(SLANTED)
    plain = [line.crop for line in find_all(straighten_blank(climbing())) if line.kind == "carton"]
    for line, other in zip(lines, plain):                               # the ring, the bracket and the sum behind it are gone, and nothing else
        assert abs(int((line.crop < 128).sum()) - int((other < 128).sum())) < 0.08 * (other < 128).sum()


def test_the_person_sees_the_page_as_it_is():
    level = straighten_blank(climbing())
    x, y, w, h = level.places[-1]                                       # the last row climbs from 1066 at the left to 960 at the right
    assert level.shown.shape[:2] != level.image.shape[:2] and x < 90 and x + w > 1030 and y < 960 and y + h > 1060


def test_small_signs_at_both_ends_belong_to_the_marked_row():
    """The bar beside the row went through "10-11" and through the last zeros of a weight, because only signs of full size were counted. A shadow at the
    edge of the paper is no sign."""
    img = climbing()
    y = 400 + 74 * 4                                                    # the fifth row: a small 10 before it, two small zeros behind it
    cv2.putText(img, "10", (52, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 70, 50), 2, cv2.LINE_AA)
    cv2.putText(img, "00", (1056, int(y - 0.064 * 976)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 70, 50), 2, cv2.LINE_AA)
    img[y - 12:y - 2, :5] = 60
    x, _, w, _ = straighten_blank(img).places[len(HEAD) + 4]
    assert 40 < x <= 53 and x + w >= 1074


def test_ticks_between_two_rows_are_no_row():
    """The writer had ticked the numbers off. Loose ticks became rows of their own, and the first two carton lines were taken for the heading."""
    img = climbing()
    for i in (0, 1, 4):
        y = int(400 + 74 * i + 27 - (0.02 + 0.011 * i) * 300)
        cv2.line(img, (380, y + 11), (392, y - 11), (140, 70, 50), 3, cv2.LINE_AA)
    level = straighten_blank(img)
    assert len(level.places) == len(HEAD) + len(SLANTED) and [line.kind for line in find_all(level)].count("carton") == len(SLANTED)


def test_a_number_struck_out_into_the_row_above_joins_no_rows():
    """The strokes through a carton number touched the row above: both rows became one, and one carton line was missing from the table."""
    img = page()
    row = lambda i: 120 + 78 * i + 40                                   # the foot of the signs, as page() writes them
    for x in (108, 128):
        cv2.line(img, (x, row(8) - 24), (x + 16, row(9) - 4), (140, 70, 50), 4, cv2.LINE_AA)       # from the 5 of "5-6" down through the 7 of "7-7"
    level = straighten_blank(img)
    lines = [line for line in find_all(level) if line.kind == "carton"]
    assert len(lines) == len(ROWS) and len(level.places) == len(HEAD) + len(ROWS)
    for line in lines:
        assert line.box[3] < 0.95 * PITCH, line.box                     # each part of the stroke stays with its own row


def test_the_lines_drawn_around_a_page_total_do_not_tear_it_apart():
    """The line above 2145 touched its 5 and the line below touched its 4: 25 and 14 became two rows, and the total was wrong."""
    img, y = page(), 120 + 78 * (len(HEAD) + len(ROWS)) + 40
    for x, sign in zip((560, 592, 624, 656), "2145"):
        cv2.putText(img, sign, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (140, 70, 50), 3, cv2.LINE_AA)
    cv2.line(img, (586, y - 33), (690, y - 28), (140, 70, 50), 3)
    cv2.line(img, (674, y - 32), (674, y - 22), (140, 70, 50), 3)       # the line above hangs together with the 5
    cv2.line(img, (636, y + 8), (690, y + 8), (140, 70, 50), 3)
    cv2.line(img, (643, y - 4), (643, y + 8), (140, 70, 50), 3)         # and the line below with the 4
    level = straighten_blank(img)
    assert len(level.places) == len(HEAD) + len(ROWS) + 1
    assert [line.kind for line in find_all(level)].count("total") == 1


def test_tall_signs_are_no_brackets():
    """A 9 with a long tail was taken for a bracket, and the weight behind it was gone."""
    img = page()
    for y in (430, 590, 670):
        cv2.line(img, (905, y - 26), (905, y + 14), (140, 70, 50), 3)
    count = lambda p: [int((line.crop < 128).sum()) for line in find_all(straighten_blank(p)) if line.kind == "carton"]
    assert len(count(img)) == len(ROWS) and all(a > 0.97 * b for a, b in zip(count(img), count(page())))


def test_an_empty_page_is_refused():
    with pytest.raises(PhotoError):
        straighten_blank(np.full((1500, 1130, 3), 238, np.uint8))


@pytest.mark.parametrize("jump, asked", [(0, False), (10, False), (33, True)])
def test_only_rows_that_come_close_to_each_other_are_compared_on_paper_without_lines(jump, asked):
    """A person had to compare every line of such a sheet. Rows that never come close can be joined in one way only; a second half that stands nearly as close to the
    row above may belong there."""
    img = np.full((1500, 1130, 3), 238, np.uint8)
    for i, text in enumerate([*HEAD, *ROWS]):
        y = 120 + 78 * i + (40 if i >= len(HEAD) else 0)
        for x, part, up in ((100, text[:26], 0), (640, text[26:].strip(), jump if i == len(HEAD) + 3 else 0)) if i >= len(HEAD) else ((100, text, 0),):
            cv2.putText(img, part, (x, y - up), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (140, 70, 50), 3, cv2.LINE_AA)
    level = straighten_blank(img)
    assert (len(HEAD) + 3 in level.unsure) == asked and len(level.unsure) <= 2 * asked


def test_a_sheet_without_ruled_lines_is_compared_as_a_whole_only_when_its_rows_come_close(monkeypatch):
    clear = Sheet("T10S54-ABC-ROSE-551", "990000001", "", "BLUE", "SEA", 33, [Row(1, 1, "36", 1, 33, 33, 7500, 6500)])
    monkeypatch.setattr(stages, "in_stages", lambda *a, **k: (Sheet(**{**clear.__dict__, "doubts": []}), [0]))
    level = straighten_blank(page())
    sheet, _ = reader.read_page(level, [None, None])
    assert not check(clear) and not level.lined and level.unsure == set() and check(sheet) == []
    level.unsure = set(range(len(level.places)))
    sheet, _ = reader.read_page(level, [None, None])
    assert sheet.doubts == [BLANK] and sheet.rows[0].doubts == ["line"]


@pytest.mark.parametrize("change, asked", [(None, False), ("pieces", True), ("number", True), ("total", True), ("weight", True), ("doubt", True), ("other", True)])
def test_a_row_that_another_one_comes_close_to_is_no_question_when_every_row_is_complete(change, asked):
    """26 Dec: every look of both readers saw every digit of the line, all 12 lines and the total fitted, and it was asked."""
    rows = [Row(n, n, "36", 1, 20 + n, 20 + n, 5000 + 200 * n, 4000 + 200 * n) for n in range(1, 7)]
    sheet = Sheet("T10S54-ABC-ROSE-551", "990000001", "", "BLUE", "SEA", sum(r.total for r in rows), rows)
    if change == "pieces": rows[5].pieces += 1
    if change == "number": rows[5].first = rows[5].last = 8
    if change == "total": sheet.total += 1
    if change == "weight": rows[2].gross, rows[2].net = 8600, 7600
    if change == "doubt": rows[2].doubts = ["net weight"]
    if change == "other": rows[5].doubts = ["line"]
    assert reader._in_its_place(sheet, 2) != asked


def test_the_table_of_such_a_sheet_asks_about_every_line():
    rows = [{"first": 1, "last": 1, "size": "36", "cartons": 1, "pieces": 33, "total": 33, "gross": 7500, "net": 6500, "doubts": []}]
    form = correct.as_form({"sheet": {"rows": rows, "doubts": [BLANK], "total": 33}, "confirmed": []})
    assert form["rows"][0]["unclear"] and not form["rows"][0]["seen"] and form["unclear"] == []


@pytest.mark.parametrize("text, numbers", [("13-13", {(13, 13)}), ("1-1", {(1, 1)}), ("9.9", {(9, 9)}), ("1313", {(13, 13), (1, 313)}), ("11", {(11, 11)}),
                                           ("118", {(118, 118), (1, 18)}), ("3-4", {(3, 4)}), ("4-3", set())])
def test_a_single_carton_may_be_written_twice(text, numbers):
    assert set(decode._numbers(text)) == numbers


def test_such_a_line_is_read():
    row, _, *_ = parse_line("13-13 52 1x11=11 2.500 3.200", "")
    assert (row.first, row.last, row.size, row.pieces, row.gross, row.net) == (13, 13, "52", 11, 3200, 2500)


def test_names_above_carton_1_are_no_carton_line():
    texts = ["CRLO0O SI20 SBTOOO0SKG", "1-1 36 1x33=33 6.500 7.500", "2-2 38 1x43=43 8.500 9.500"]
    lines = [Written("carton", t, (0.9,) * len(t)) for t in texts]
    assert decode.above_the_table(lines, [table(t) for t in texts]) == [0]
    assert decode.above_the_table(lines[1:], [table(t) for t in texts[1:]]) == []
    other = [texts[0], texts[2]]                                        # carton 1 is missing: the first line may be it
    assert decode.above_the_table([lines[0], lines[2]], [table(t) for t in other]) == []


@pytest.mark.parametrize("text, box", [("BOX : 40x30x40=12 40x30x20=2", "40x30x40, 40x30x20"), ("BOX : 4030x40=12 40x30x20=2", "40x30x40, 40x30x20"),
                                       ("BOX : 40x30x40 , 40x30x20", "40x30x40, 40x30x20"), ("BOX : 40x30x40=12", "40x30x40")])
def test_boxes_with_their_number_of_cartons(text, box):
    sheet = parse([Written("header", t, (0.95,) * len(t)) for t in (*HEAD, text)]).sheet
    assert sheet.box == box and "box size" not in sheet.doubts


def test_an_unclear_entry_is_filled_in_as_most_looks_have_it():
    read = lambda order: parse([Written("header", t, (0.95,) * len(t)) for t in (HEAD[0], order, *HEAD[2:])] + [Written("carton", ROWS[0], (0.95,) * len(ROWS[0]))])
    bad, good = read("ORDER NO : 99000001"), read("ORDER NO : 990000001")
    sheet = join([bad, good, bad, good, read("ORDER NO : 990000007"), good])
    assert sheet.order == "990000001" and "order number" in sheet.doubts


def test_a_box_beside_the_ship_mode():
    sheet = parse([Written("header", t, (0.95,) * len(t)) for t in (*HEAD[:3], "SHIP - SEA     40x30x20 = 5", "BOX - 40x30x40 = 15")]).sheet
    assert sheet.ship == "SEA" and "ship mode" not in sheet.doubts and sorted(sheet.box.split(", ")) == ["40x30x20", "40x30x40"]


class Sees:
    """A reader that only understands a line when the page is the right way up: then the mark is at the left of the photo's top."""

    def look(self, crop, kind="carton"):
        from packflow.reader.recognise import Text
        return None, Text("3-4-40-2X38=76-8.200 9.200" if crop.shape[1] == 1 else "9L-8E X2-0b-7-E", [])


@pytest.mark.parametrize("turned", [None, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE])
def test_blank_paper_is_turned_the_right_way_up(monkeypatch, turned):
    """No printed line shows which side is up: a page photographed sideways gave a table of nonsense."""
    from types import SimpleNamespace

    from packflow.reader import lines
    photo = np.zeros((40, 30, 3), np.uint8)
    photo[0, 0] = 255                                                   # the top left corner of the page
    tried = []

    def level(img, cut):
        tried.append(img.shape)
        if img.shape[0] < img.shape[1] and turned is None:
            raise PhotoError("no rows")
        return SimpleNamespace(right=img.shape[0] > img.shape[1] and img[0, 0, 0] == 255)
    monkeypatch.setattr(lines, "find_all", lambda page: [SimpleNamespace(kind="carton", crop=np.zeros((1, 1 if page.right else 2)))] * 5)
    seen = photo if turned is None else cv2.rotate(photo, turned)
    assert reader._right_way_up(seen, level, [Sees(), Sees()]).right
    assert len(tried) == {None: 1, cv2.ROTATE_180: 3}.get(turned, len(tried)) and len(tried) <= 5


def test_a_page_that_nobody_understands_stays_as_it_was_photographed(monkeypatch):
    from types import SimpleNamespace

    from packflow.reader import lines
    monkeypatch.setattr(lines, "find_all", lambda page: [SimpleNamespace(kind="carton", crop=np.zeros((1, 2)))] * 5)
    assert reader._right_way_up(np.zeros((40, 30, 3), np.uint8), lambda img, cut: (*img.shape, cut), [Sees()]) == (40, 30, 3, True)
    monkeypatch.setattr(reader, "SEARCH", -1.0)                         # no time left: the first side that has rows
    tried = []
    reader._right_way_up(np.zeros((40, 30, 3), np.uint8), lambda img, cut: tried.append(1) or img, [Sees()])
    assert len(tried) == 1
    with pytest.raises(PhotoError, match="first"):
        reader._right_way_up(np.zeros((40, 30, 3), np.uint8), lambda img, cut: (_ for _ in ()).throw(PhotoError("first")), [Sees()])


@pytest.mark.parametrize("text, fits", [("1-34-1x15-15-3.400", True), ("3-4 40 2X38 = 76  8.200 9.200", True), ("3-4 40 2X38 = 76", False), ("2 x 38 => 77", False), ("9L-8E X2", False), ("4X30X40", False), ("", False)])
def test_a_line_that_says_a_product(text, fits):
    assert reader._a_product(text) == fits


@pytest.mark.parametrize("lean", [0.0, 0.45])
def test_the_edge_of_a_shadow_is_no_edge_of_the_paper(lean):
    """A hard shadow over the page: the bright part was cut out as if it were the page."""
    from packflow.reader import _right_way_up
    from packflow.reader.recognise import Text
    img = page()
    h, w = img.shape[:2]
    far = np.arange(w)[None, :] + lean * np.arange(h)[:, None] - 0.62 * w
    img = (img * (1 - 0.45 / (1 + np.exp(-far / 12)))[:, :, None]).astype(np.uint8)

    class Reads:                                                        # knows a whole line by its width
        def look(self, crop, kind="carton"):
            return None, Text("3-4-40-2X38=76-8.200 9.200" if crop.shape[1] > 740 else "3-4-40-2X38=76", [])
    level = _right_way_up(img, straighten_blank, [Reads(), Reads()])
    lines = [line for line in find_all(level) if line.kind == "carton"]
    assert len(lines) == len(ROWS) and min(line.crop.shape[1] for line in lines) > 740
