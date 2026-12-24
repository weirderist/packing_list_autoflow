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


def test_an_empty_page_is_refused():
    with pytest.raises(PhotoError):
        straighten_blank(np.full((1500, 1130, 3), 238, np.uint8))


def test_every_line_of_a_sheet_without_ruled_lines_is_compared_by_a_person(monkeypatch):
    clear = Sheet("T10S54-ABC-ROSE-551", "990000001", "", "BLUE", "SEA", 33, [Row(1, 1, "36", 1, 33, 33, 7500, 6500)])
    monkeypatch.setattr(stages, "in_stages", lambda *a, **k: (Sheet(**{**clear.__dict__, "doubts": []}), [0]))
    level = straighten_blank(page())
    sheet, _ = reader.read_page(level, [None, None])
    assert not check(clear) and sheet.doubts == [BLANK] and [p.code for p in check(sheet)] == ["unclear"]
    level.lined = True
    assert not reader.read_page(level, [None, None])[0].doubts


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
