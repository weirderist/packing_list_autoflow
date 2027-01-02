"""Printed forms that are filled in by hand. The forms are drawn here, all values are made up."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict

import cv2
import numpy as np
import pytest

from packflow import correct
from packflow.checks import check, ship_of
from packflow.reader import forms, lines
from packflow.reader.prepare import PITCH, Page, straighten
from packflow.sheet import PRINTED, Row, Sheet

PEN = (140, 60, 40)
WIDE = [60, 230, 380, 560, 780, 960, 1140]
A = [("36/1,2", "37", "02", "74", "8.200", "9.200"), ("38/3-6", "35", "04", "140", "8.000", "9.000"), ("7", "23", "01", "23", "5.300", "6.300"),
     ("40/8-15", "35", "08", "280", "8.200", "9.200"), ("16", "11", "01", "11", "2.600", "3.300"), ("42/17-18", "30", "02", "60", "7.600", "8.600")]
# one column for each size: carton, 36, 38, 40, 42, cartons, total, net, gross
B = [("1-3", "28", "", "", "", "3", "84", "9.300", "10.300"), ("4-7", "", "27", "", "", "4", "108", "9.300", "10.300"), ("8", "", "17", "", "", "1", "17", "5.900", "6.900"),
     ("9-15", "", "", "26", "", "7", "182", "9.100", "10.100"), ("16", "", "", "", "19", "1", "19", "6.700", "7.700")]


def drawn(rows=A, edges=WIDE, sideways=0) -> np.ndarray:
    """A printed table on white paper, 1200 x 1600, rows 60 apart, written in with a pen."""
    img = np.full((1600, 1200, 3), 236, np.uint8)
    for k in range(20):
        cv2.line(img, (edges[0], 240 + 60 * k), (edges[-1], 240 + 60 * k), (70, 70, 70), 2)
    for x in edges:
        cv2.line(img, (x, 240), (x, 240 + 60 * 19), (70, 70, 70), 2)
    for r, row in enumerate(rows):
        for x, text in zip(edges, row):
            cv2.putText(img, text, (x + 22, 240 + 60 * (r + 2) - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.95, PEN, 3, cv2.LINE_AA)
    return np.ascontiguousarray(np.rot90(img, sideways))


def test_a_notebook_page_is_no_form():
    from tests.test_reader_prepare import page
    assert not forms.is_form(straighten(page())) and forms.is_form(straighten(drawn()))


def test_what_is_written_is_found_in_its_box():
    page = straighten(drawn())
    edges = forms.uprights(page)
    assert len(edges) == len(WIDE)
    found = forms.boxes(page, edges, lines.clean_ink(page))
    first = min(r for r, _ in found)
    assert {(r - first, c) for r, c in found} == {(r, c) for r in range(len(A)) for c in range(6)}
    for place, crop in found.values():
        assert crop.shape[0] < 0.95 * PITCH                              # nothing of the printed lines, nothing of the row above or below


def seen(rows) -> dict:
    return {(r + 5, c): [text] * 4 for r, row in enumerate(rows) for c, text in enumerate(row) if text}


def test_the_numbers_show_which_column_is_which():
    t = forms.understand(seen(A), 6)
    assert (t.cartons, t.pieces, t.count, t.total, t.net, t.gross, t.sizes) == (0, 1, 2, 3, 4, 5, {}) and list(t.last.values()) == [2, 6, 7, 15, 16, 18]
    turned = [tuple(row[k] for k in (5, 4, 2, 1, 3, 0)) for row in A]                                 # another form: gross first, the carton numbers last
    t = forms.understand(seen(turned), 6)
    assert (t.gross, t.net, t.count, t.pieces, t.total, t.cartons) == (0, 1, 2, 3, 4, 5)


def test_one_column_for_each_size():
    texts = seen(B)
    texts.update({(3, c + 1): [size] * 4 for c, size in enumerate(("36", "38", "40", "42"))})
    t = forms.understand(texts, 9)
    assert t.pieces == -1 and t.sizes == {1: "36", 2: "38", 3: "40", 4: "42"} and (t.cartons, t.count, t.total, t.net, t.gross) == (0, 5, 6, 7, 8)


def test_the_first_rows_may_be_hard_to_read():
    """All cartons are single here. The total of the first two was read wrongly, they are the only ones of their size, and the count began at the third."""
    rows = [("1", "28", "", "", "", "1", "8", "5.300", "6.300"), ("2", "47", "", "", "", "1", "7", "0.900", "9.900"), ("3", "", "51", "", "", "1", "51", "10.000", "11.000"),
            ("4", "", "29", "", "", "1", "29", "5.800", "6.800"), ("5", "", "", "49", "", "1", "49", "9.900", "10.900"), ("6", "", "", "", "34", "1", "34", "6.900", "7.900")]
    texts = seen(rows)
    texts.update({(3, c + 1): [size] * 4 for c, size in enumerate(("36", "38", "40", "42"))})
    t = forms.understand(texts, 9)
    assert list(t.last.values()) == [1, 2, 3, 4, 5, 6] and t.sizes[1] == "36" and len(t.guessed) == 2


@pytest.mark.parametrize("turn", [-6, 5])
def test_a_form_photographed_at_an_angle(turn):
    """Its rows were made level, but the columns still leaned, and it was read like a notebook page."""
    img = cv2.copyMakeBorder(drawn(), 150, 150, 150, 150, cv2.BORDER_CONSTANT, value=(90, 120, 110))
    h, w = img.shape[:2]
    photo = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), turn, 1), (w, h), borderValue=(90, 120, 110))
    page = straighten(photo)
    right = forms.straight(photo, page)
    assert abs(forms.lean(page)) > 0.07 and right is not page and abs(forms.lean(right)) < 0.02 and len(forms.uprights(right)) == len(WIDE)


def askew(img, turn, around=(90, 120, 110)):
    img = cv2.copyMakeBorder(img, 300, 300, 300, 300, cv2.BORDER_CONSTANT, value=around)
    h, w = img.shape[:2]
    return cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), turn, 1), (w, h), borderValue=around)


@pytest.mark.parametrize("turn, sideways", [(-24, 0), (-15, 0), (-12, 1), (12, 0), (16, 3), (25, 0)])
def test_a_form_on_a_photo_that_was_held_askew(turn, sideways):
    """From 10 degrees on its lines were not found, or a few of them were read as a notebook page."""
    page = forms.level(askew(drawn(sideways=sideways), turn))
    assert page is not None and len(forms.uprights(page)) == len(WIDE) and abs(forms.lean(page)) < forms.LEANS


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_outer_line_of_a_table_may_be_outside_the_photo(side):
    """The photo ended just before the last printed line. One column was missing then, and the table was read like a notebook page."""
    img = drawn()
    page = straighten(img[:, WIDE[0] + 12:] if side == "left" else img[:, :WIDE[-1] - 12])
    edges = forms.uprights(page)
    assert len(edges) == len(WIDE) and not forms.cut_off(page)
    found = forms.boxes(page, edges, lines.clean_ink(page))
    first = min(r for r, _ in found)
    assert {(r - first, c) for r, c in found} == {(r, c) for r in range(len(A)) for c in range(6)}


@pytest.mark.parametrize("x", [12, 1185])
def test_the_edge_of_the_paper_is_no_line_of_the_table(x):
    """It stood as an eighth line beside the seven of the table, and so our own table was a form like all others."""
    img = drawn()
    cv2.line(img, (x, 0), (x, 1600), (60, 60, 60), 3)
    page = straighten(cv2.copyMakeBorder(img, 0, 0, 60, 60, cv2.BORDER_CONSTANT, value=(90, 120, 110)))
    assert len(forms.uprights(page)) == len(WIDE)


def test_a_column_that_is_cut_off_in_the_writing_is_no_column():
    page = straighten(drawn()[:, :WIDE[-2] + 75])                       # through the second digit of each net weight
    assert len(forms.uprights(page)) == len(WIDE) - 1 and forms.cut_off(page) == "right"
    assert len(forms.uprights(straighten(drawn()))) == len(WIDE) and not forms.cut_off(straighten(drawn()))


@pytest.mark.parametrize("sideways", range(4))
def test_the_heading_is_there_whichever_side_of_a_form_is_up(sideways):
    """A page has room for a heading only above its first row. A form that was taken for upside down lost its order number when it was turned back."""
    img = cv2.copyMakeBorder(drawn(), 260, 0, 0, 0, cv2.BORDER_REPLICATE)
    cv2.rectangle(img, (400, 300), (700, 340), PEN, -1)                  # the heading, 160 above the table
    photo = np.ascontiguousarray(np.rot90(img, sideways))
    page = forms.straight(photo, straighten(photo))
    other = forms.upside_down(page)
    heads = [bool((p.image[:p.rules[0] - 20].min(2) < 150).any(0).sum() > 100) for p in (page, other)]
    assert sorted(heads) == [False, True] and len(forms.uprights(page)) == len(forms.uprights(other)) == len(WIDE)


def test_only_a_form_held_askew_is_turned():
    from tests.test_reader_prepare import page as notebook
    assert forms.level(drawn()) is None and forms.level(askew(notebook(), 14)) is None and forms.level(np.full((900, 700, 3), 200, np.uint8)) is None


def test_a_notebook_page_photographed_at_an_angle_stays_as_it_is():
    from tests.test_reader_prepare import page as notebook
    photo = cv2.warpAffine(notebook(), cv2.getRotationMatrix2D((600, 750), 5, 1), (1200, 1500), borderValue=(225, 225, 225))
    page = straighten(photo)
    assert forms.lean(page) == 0 and forms.straight(photo, page) is page


def test_numbers_that_prove_nothing_are_no_form():
    wrong = [(*row[:3], str(int(row[3]) + 1), *row[4:]) for row in A]
    assert forms.understand(seen(wrong), 6) is None and forms.understand(seen(A[:2]), 6) is None


def test_a_missing_number_moves_no_other_line():
    """One empty box shifted the carton numbers of all lines below it, or left its line out."""
    texts = seen(A)
    del texts[7, 2]                                                      # the number of cartons of carton 7
    del texts[5, 4]                                                      # the net weight of the first line
    t = forms.understand(texts, 6)
    assert t.rows == [5, 6, 7, 8, 9, 10] and list(t.last.values()) == [2, 6, 7, 15, 16, 18] and t.guessed == {7}


@pytest.mark.parametrize("total, net, gross, gap", [("C", "5.600", "6.200", 0), ("", "71.200", "8.200", 0), ("C", "5.600", "6.200", 1), ("", "81100", "9", 0)])
def test_a_carton_number_and_two_weights_are_always_a_line(total, net, gross, gap):
    """The last line of a page had a broken total, and its weights were read so that they fit no box. It was left out, and the sheet would have gone in without it."""
    texts = seen([*A, *[("",) * 6] * gap, ("44/19", "9", "01", total, net, gross)])
    texts[5 + len(A) + gap + 2, 3] = ["597"] * 4
    t = forms.understand(texts, 6)
    assert t.rows == [5, 6, 7, 8, 9, 10, 11 + gap] and t.last[11 + gap] == 19


def test_the_first_line_is_not_lost_either_and_a_name_or_a_sum_is_no_line():
    texts = seen([("1", "9", "01", "C", "5.600", "6.200"), ("2-3", "37", "02", "74", "8.200", "9.200"), ("4-7", "35", "04", "140", "8.000", "9.000"), ("8", "23", "01", "23", "5.300", "6.300"),
                  ("9-16", "35", "08", "280", "8.200", "9.200"), ("17", "11", "01", "11", "2.600", "3.300")])
    texts.update({(4, 0): ["CART00N N0"] * 4, (4, 4): ["NET W7"] * 4, (4, 5): ["GR055 W7"] * 4, (12, 3): ["537"] * 4, (13, 4): ["120.4"] * 4, (13, 5): ["139.1"] * 4})
    t = forms.understand(texts, 6)
    assert t.rows == [5, 6, 7, 8, 9, 10] and list(t.last.values()) == [1, 3, 7, 8, 16, 17]


def test_a_last_line_that_is_hard_to_read_is_asked(read):
    sheet, places = read([*C, ("19", "44", "1x9", "?", "6.200", "5.600")], change=lambda r, c, text, reader: "C" if text == "?" else text, total="597", head=HEAD)
    assert len(sheet.rows) == len(places) == 7 and sheet.rows[6].first == 19 and sheet.rows[6].doubts and not any(r.doubts for r in sheet.rows[:6])


def test_printed_names_with_an_o_are_no_carton_line():
    texts = seen(A)
    texts.update({(4, 0): ["0.0", "00O 7O"], (4, 1): ["1000", "MOO TN0"], (4, 2): ["0", "TOTOL"], (4, 3): ["T00", "7400"]})
    assert forms.understand(texts, 6).rows[0] == 5


def test_a_carton_number_equal_to_its_pieces():
    rows = [*B, ("17", "", "", "", "17", "1", "17", "5.900", "6.900")]
    texts = seen(rows)
    texts.update({(3, c + 1): [size] * 4 for c, size in enumerate(("36", "38", "40", "42"))})
    t = forms.understand(texts, 9)
    assert t.sizes == {1: "36", 2: "38", 3: "40", 4: "42"} and list(t.last.values()) == [3, 7, 8, 15, 16, 17]


def test_sizes_that_nobody_can_read_are_left_to_the_person(read):
    sheet, _ = read([("", "?", "?", "?", "?", "", "", "", ""), *B], change=lambda r, c, text, reader: "" if text == "?" else text, total="410", head=HEAD[:4])
    assert [r.size for r in sheet.rows] == [""] * 5 and all("size" in r.doubts for r in sheet.rows)


def test_a_one_beside_a_printed_line_is_kept():
    img = drawn()
    y = 240 + 60 * 2 - 14
    cv2.rectangle(img, (WIDE[2] + 4, y - 40), (WIDE[3] - 4, y + 10), (236, 236, 236), -1)
    cv2.line(img, (WIDE[2] + 9, y), (WIDE[2] + 13, y - 24), PEN, 4, cv2.LINE_AA)
    page = straighten(img)
    found = forms.boxes(page, forms.uprights(page), lines.clean_ink(page))
    assert (min(r for r, _ in found), 2) in found


def test_a_printed_size_that_was_misread_is_put_right_by_the_others():
    """54 was read as 50, and two lines got the wrong size."""
    right = {c: Counter({str(36 + 2 * c): 4}) for c in range(11)}
    right[9] = Counter({"50": 3, "54": 1})
    assert forms._in_steps(right) == {c: str(36 + 2 * c) for c in range(11)}
    assert set(forms._in_steps({0: Counter({"36": 4}), 1: Counter({"91": 4}), 2: Counter({"17": 4})}).values()) == {""}      # nothing is sure: a person says it


@pytest.mark.parametrize("name, entry", [("ORDER NO-", "order"), ("K ORDER NO", "order"), ("CALL ORDER NO:", ""), ("ORDER QTY", ""), ("ARTELE NO", "article"), ("CARTOON", ""),
                                         ("STYLE NO-", "style"), ("COLOUR", "colour"), ("MODE-", "ship"), ("TOTAL QTY", "")])
def test_printed_names(name, entry):
    assert forms._name_in(name) == entry


def cell(text: str, bracket: bool = False, behind: str = "") -> np.ndarray:
    img = np.full((90, 330), 255, np.uint8)
    cv2.putText(img, text, (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3, cv2.LINE_AA)
    if bracket:
        x = 24 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0][0]
        cv2.line(img, (x + 5, 6), (x, 78), 0, 3, cv2.LINE_AA)
        cv2.putText(img, behind, (x + 24, 74), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3, cv2.LINE_AA)
    return img


def test_the_sum_behind_a_bracket_is_left_out():
    alone = forms.before_bracket(cell("23", True, "163"))
    assert alone is not None and alone.shape[1] < 90
    leaning = cell("14")
    cv2.polylines(leaning, [np.int32([(88, 5), (112, 5), (92, 78), (76, 78)])], False, 0, 3, cv2.LINE_AA)         # its foot stands beside the 4 like a 1
    cv2.putText(leaning, "70", (150, 74), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3, cv2.LINE_AA)
    assert forms.before_bracket(leaning).shape[1] < cell("14").shape[1] and abs(forms.before_bracket(leaning).shape[1] - (np.flatnonzero((cell("14") < 170).any(0))[[0, -1]] @ [-1, 1] + 17)) < 8
    for text in ("23", "297", "11", "1471"):
        assert forms.before_bracket(cell(text)) is None


def test_two_strokes_one_above_the_other_are_no_bracket():
    """Widened, they touch and look like one stroke that is higher than a digit. Between them stands nothing, and that once stopped the whole sheet."""
    crop = np.full((90, 140), 255, np.uint8)
    crop[8:46, 60:64] = 0
    crop[40:82, 71:75] = 0
    assert forms.before_bracket(crop) is None


@pytest.fixture
def read(monkeypatch):
    """read_form() with readers that see what a table of texts says: the crop of a box holds its number."""
    def go(rows, change=lambda r, c, text, reader: text, total="588", head=(), own=None):
        texts = [(r + 5, c, text) for r, row in enumerate(rows) for c, text in enumerate(row) if text] + [(5 + len(rows) + 2, 3 if len(rows[0]) == 6 else 6, total)]

        class Reader:
            def __init__(self, number):
                self.number = number

            def look(self, crop, kind="carton"):
                k = int(crop.min())
                if k >= len(texts) + len(head):                         # a printed name on the drawn page
                    return forms._printed("")
                r, c, text = texts[k] if k < len(texts) else (-1, k, head[k - len(texts)][1])
                return forms._printed(change(r, c, text, self.number).upper().replace("X", "x"))

        crop = lambda k: np.full((40, 40), k, np.uint8)
        monkeypatch.setattr(forms, "boxes", lambda *a, **k: {(r, c): ((0, 0, 40, 40), crop(k)) for k, (r, c, _) in enumerate(texts)})
        monkeypatch.setattr(forms, "_heading", lambda *a: [(name, crop(len(texts) + k)) for k, (name, _) in enumerate(head)])
        page = straighten(drawn())
        monkeypatch.setattr(forms, "uprights", lambda p: [np.full(p.image.shape[0], 40 * k, np.float32) for k in range(len(rows[0]) + 1)])
        if own:
            own.reader = Reader(0)
        return forms.read_form(page, [Reader(k) for k in range(4)])
    return go


HEAD = [("STYLE NO", "T10S54-ABC-ROSE-551"), ("ORDER NO", "990000001"), ("COLOUR", "BLUE"), ("SHIP", "SEA"), ("BOX", "CRT-40x30x40-"), ("BOX", "CRT-40x30x20-")]


def test_a_form_becomes_a_sheet_and_a_person_compares_it_once(read):
    sheet, places = read(A, head=HEAD)
    assert [(r.first, r.last, r.size, r.cartons, r.pieces, r.total, r.gross, r.net) for r in sheet.rows] == [
        (1, 2, "36", 2, 37, 74, 9200, 8200), (3, 6, "38", 4, 35, 140, 9000, 8000), (7, 7, "38", 1, 23, 23, 6300, 5300), (8, 15, "40", 8, 35, 280, 9200, 8200),
        (16, 16, "40", 1, 11, 11, 3300, 2600), (17, 18, "42", 2, 30, 60, 8600, 7600)]
    assert (sheet.order, sheet.ship, sheet.box, sheet.total) == ("990000001", "SEA", "40x30x40, 40x30x20", 588) and len(places) == 6
    assert sheet.doubts == [PRINTED] and [p.text for p in check(sheet)] == ["This is a printed form. Compare the whole sheet with the photo once"]
    record = {"sheet": asdict(sheet), "confirmed": [], "problems": [], "by_hand": ""}
    assert not any(row["unclear"] for row in correct.as_form(record)["rows"]) and correct.whole(record)


def test_a_form_with_a_column_for_each_size(read):
    rows = [("", "36", "38", "40", "42", "", "", "", ""), *B]
    sheet, _ = read(rows, total="410", head=HEAD[:4])
    assert [(r.first, r.last, r.size, r.pieces) for r in sheet.rows] == [(1, 3, "36", 28), (4, 7, "38", 27), (8, 8, "38", 17), (9, 15, "40", 26), (16, 16, "42", 19)]
    assert sheet.total == 410 and sheet.doubts == [PRINTED]


# carton numbers, size, cartons x pieces, total, gross, net: the columns of the agreed format, as an office printed them
C = [("1-2", "36", "2x37", "74", "9.200", "8.200"), ("3-6", "38", "4x35", "140", "9.000", "8.000"), ("7", "38", "1x23", "23", "6.300", "5.300"),
     ("8-15", "40", "8x35", "280", "9.200", "8.200"), ("16", "40", "1x11", "11", "3.300", "2.600"), ("17-18", "42", "2x30", "60", "8.600", "7.600")]


def test_the_heading_of_our_blank_is_known_by_its_place():
    """29 December 2026: the left border was too pale, so STYLE, ORDER NO and COLOR were no boxes, and the order number behind them was thrown away. A long 4 looked like a wall, and there was no number of cartons."""
    texts = {1: "ABC-123", 2: "123456700", 3: "BLUE", 4: "737526", 5: "AIR", 6: "4", 7: "0x30x40", 8: "40x30x20", 9: "40x30x40", 10: "3"}
    top = lambda row: 30 + 42 * row
    rooms = np.array([[0] * 5] + [[440, top(k), 690, 39, 1] for k in range(5)] + [[440, top(5), 50, 39, 1], [492, top(5), 638, 39, 1], [440, top(6), 690, 39, 1], [440, top(6), 690, 39, 1], [1133, top(6), 200, 39, 1]])
    inside = {k: [k] for k in (1, 2, 3, 4, 5, 6, 7, 8, 10)}
    written = lambda ids, above, below: tuple(ids) if any(above < rooms[i, 1] + 20 < below for i in ids) else None
    look = lambda ids: [{(6, 7): "40x30x40", (7, 6): "40x30x40"}.get(ids, texts[ids[0]])] * 4
    columns = [np.full(400, x, np.float32) for x in (60, 270, 437, 1132, 1340)]
    names = [(57, top(5), 380, 39), (56, top(6), 381, 39)]
    head = forms._by_its_place(rooms, inside, written, look, names, columns, [("AR NO", (4,)), ("SHIP", (5,))])
    assert head == [("STYLE NO", (1,)), ("ORDER NO", (2,)), ("COLOUR", (3,)), ("AR NO", (4,)), ("SHIP", (5,)), ("BOX", (6, 7)), ("BOX", (8,)), ("CARTONS", (10,))]
    full = [("ORDER NO", "x"), ("BOX", "a"), ("BOX", "b"), ("SHIP", "s"), ("AR NO", "n"), ("STYLE NO", "t"), ("COLOUR", "c")]
    assert forms._by_its_place(rooms, inside, written, look, names, columns, full) == full            # what was found by its name stays


def test_the_page_total_below_the_table_is_read():
    """29 December 2026: every line of the blank was used, and the total stood under the table."""
    strip = np.full((200, 1200, 3), 245, np.uint8)
    cv2.putText(strip, "1534", (560, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (120, 40, 30), 5, cv2.LINE_AA)
    cv2.putText(strip, "27", (600, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (120, 40, 30), 4, cv2.LINE_AA)         # a note further down
    page = Page(np.full((800, 1200, 3), 245, np.uint8), [300, 372, 444], 200, 0, np.full((800, 1200), 255, np.uint8), 0, 40.0, 200.0, (False, False))
    table = forms.Table([1, 2], 0, 2, 3, 5, 4, 6, last={1: 1, 2: 2}, guessed=set())
    edges = [np.full(800, x, np.float32) for x in (40, 180, 330, 520, 760, 950, 1150)]
    assert forms._total_below(page, table, edges) is None                 # the photo ends with the table
    vars(page)["below"] = strip
    crop = forms._total_below(page, table, edges)
    assert crop is not None and 40 < crop.shape[0] < 75 and 100 < crop.shape[1] < 200


def test_the_edge_of_the_paper_below_the_table_is_no_line():
    texts = seen(C)
    end = max(r for r, _ in texts)
    lines = forms.understand(forms.in_two(texts, 2, 6), 7, 6).rows
    edge = {0: ['O"5', "0"], 3: ['""', "A N"], 4: ['"5', "AN 54"], 5: ['"-5.', " MO0 7"]}
    far = {**texts, **{(end + 12, c): t for c, t in edge.items()}}
    assert forms.understand(forms.in_two(far, 2, 6), 7, 6).rows == lines
    near = {**texts, **{(end + 1, c): t for c, t in edge.items()}}
    assert forms.understand(forms.in_two(near, 2, 6), 7, 6).rows == [*lines, end + 1]              # so close it may be a line that is hard to read: a person sees it
    written = {**far, (end + 12, 4): ["6.200", "6.200"], (end + 12, 5): ["5.200", "5200"]}
    assert end + 12 in forms.understand(forms.in_two(written, 2, 6), 7, 6).rows


def test_a_wrong_product_beside_the_multiplication_is_seen():
    looks = lambda *products: [("8", "10", p) if p is not None else None for p in products]
    assert forms._wrong_product(looks("70", "701", None, "701"), 80) and forms._wrong_product(looks("70", "70", "70", "70"), 80)
    assert not any(forms._wrong_product(looks(*p), 80) for p in (("80", "801", "80", "80"), ("", "", "", ""), ("70", "80", "78", None), ("8", "8", "8", "8")))
    assert not forms._wrong_product([("1", "7", "1")] * 4, 7)            # a 7 beside the bracket
    one = lambda *products: [("1", "5", p) for p in products]
    assert forms._wrong_product(one("15", "15", "151", "15"), 5) and not any(forms._wrong_product(one(*p), 5) for p in (("5", "51", "5", "57"), ("15", "5", "51", "15"), ("8", "8", "8", "8")))
    assert forms._wrong_product(one("112", "1121", "112", "112"), 12) and not forms._wrong_product(one("125", "125", "12", "125"), 12)      # 1x12=112 is a slip, 125 is 12 and a bracket


def test_ditto_marks_are_known_by_how_small_they_are():
    def cell(high):
        crop = np.full((60, 120), 255, np.uint8)
        crop[5:5 + high, 40:46] = crop[5:5 + high, 60:66] = 0
        return crop
    cells = {1: cell(40), 2: cell(12), 3: cell(42), 4: cell(12), 5: cell(38), 6: cell(0)}
    texts = {1: ["34"] * 4, 2: ["11", "14", "", "0"], 3: ["36"] * 4, 4: ["", "38", "", "4"], 5: ["11"] * 4, 6: [""] * 4}
    assert forms._ditto_marks(cells, texts) == {2}                       # 4: somebody sees a size there; 5: as high as the sizes; 6: empty
    assert forms._ditto_marks({2: cells[2]}, texts) == set()             # no size to compare with


def test_a_high_sign_is_no_ditto_mark():
    """29 December 2026: a 42 that had lost its 2 was read as 4, and that is how readers see two small strokes: the line got the size above, 40."""
    crop = lambda high: np.vstack([np.zeros((high, 20), np.uint8), np.full((60 - high, 20), 255, np.uint8)])
    tall, usual = forms._heights({1: crop(40), 2: crop(12), 3: crop(40)}, {1: ["40"] * 4, 2: ["11"] * 4, 3: ["4"] * 4})
    assert tall == {1: 40, 2: 12, 3: 40} and usual == 40
    assert forms._heights({2: crop(12)}, {2: ["11"] * 4})[1] == 0
    assert forms._is_digit(["4"] * 4) and not any(forms._is_digit(t) for t in (["11", "11", "", "11"], ["4", "4", "", "4"], ["1", "41", "", "1"], ["4"], []))      # real ditto marks may be high too


def test_a_size_that_is_no_pair_like_the_others_is_asked():
    assert forms._of_another_step(["58/60", "58/60", "62/64", "66/67"]) == [3] and forms._of_another_step(["98/104", "104/110", "110/116"]) == []
    assert forms._of_another_step(["36", "38"]) == [] and forms._of_another_step(["18/19", "36/38"]) == [] and forms._of_another_step(["36/38", "", "40", "44/46"]) == []


@pytest.mark.parametrize("box, bare, asked", [("40x30x40", [700, 700], True), ("40x30x20", [1000, 1000], True), ("40x30x40", [1000, 1000], False), ("40x30x40", [1000, 700], False),
                                              ("40x30x40, 40x30x20", [700, 700], False), ("60x30x40", [700, 700], False), ("", [700, 700], False), ("40x30x40", [1200, 1200], False)])
def test_a_box_that_does_not_go_with_the_weights_is_asked_at_once(box, bare, asked):
    """29 December 2026: every carton weighs 700 g, and the heading was read as 40x30x40."""
    rows = [Row(k + 1, k + 1, "36", 1, 10, 10, 4000 + weight, 4000) for k, weight in enumerate(bare)]
    assert forms._box_of_another_weight(Sheet(rows=rows, box=box)) == asked


def test_a_range_that_only_one_look_can_read_is_no_silence():
    says = forms._another_range
    assert says(["2-10", "210", "2.0", ""], 2, 9)
    assert not says(["2-9", "2-10", "29", ""], 2, 9) and not says(["29", "219", "29", ""], 2, 9) and not says([], 2, 9)
    assert says(["5117", "5117", "5117", "5117"], 5, 16) and says(["01106"] * 3 + ["O1106"], 1, 5) and says(["15"] * 4, 14, 14)             # 5/17, 01/06, and 15 for carton 14
    assert not says(["5116"] * 4, 5, 16) and not says(["516"] * 4, 5, 16) and not says(["5117", "517", "5711", "5117"], 5, 16) and not says(["141"] * 4, 14, 14)
    hardly = forms._hardly_seen
    assert hardly(["21", "28", "", "21"], 28, 28) and not hardly(["28", "28", "", "21"], 28, 28) and not hardly(["21", "28", "", ""], 28, 28) and not hardly(["4711", "4 TO 11", "47012", "47012"], 4, 11)
    both = forms._both_say_another
    assert both(["47012", "47012"], 4, 11) and both(["15", "15"], 14, 14) and not any(both(t, 4, 11) for t in (["4711", "4711"], ["4 TO 11", "47011"], ["47012", "4711"], ["", ""], ["411", "411"], ["47012"]))
    assert not says(["76191", "76191", "76 191", "76191"], 76, 91) and not says(["06-26", "06-6", "06-:6", "0606"], 6, 6)      # an office, 29 December 2026: a dash read as a 1, and a stroke


def test_our_blank_is_known_by_its_names_when_the_numbers_prove_too_little():
    """29 December 2026: two brackets and a slip on five lines left two products, and the page was read like a notebook page: lines got lost."""
    name = [["CARTOONNO"], ["SIZE", "512E"], ["CARTOONXPCS"], ["TOTAL"], ["NETWT", "NETINT"], ["GROSSWT", "6ROSSWT"]]
    lines = [("1-4", "36", "4X13", "52", "6.600", "7.600"), ("5-6", "38", "2X12", "", "6.000", "7.000"), ("7", '"', "1X7", "31", "3.600", "4.600"), ("8-16", "42", "9X22", "108", "6.400", "7.400")]
    texts = {(9, c): some for c, some in enumerate(name)}
    texts.update({(10 + r, c): [t, t] for r, line in enumerate(lines) for c, t in enumerate(line) if t})
    texts.update({(3, 1): ["ORDERNO:"], (16, 3): ["191", "191"]})
    apart = forms.in_two(texts, 2, 6)
    assert forms.understand(apart, 7, 6) is None and forms._row_of_names(texts, 7) == 9
    t = forms._by_its_names(apart, 9, 4, 6)
    assert t.rows == [10, 11, 12, 13] and list(t.last.values()) == [4, 6, 7, 16] and (t.cartons, t.size, t.count, t.total, t.net, t.gross, t.pieces) == (0, 1, 2, 3, 4, 5, 6)
    assert t.guessed == {11, 12, 13}
    assert forms._row_of_names(texts, 8) == -1 and forms._row_of_names({at: some for at, some in texts.items() if at[0] > 9}, 7) == -1
    assert forms._by_its_names({at: some for at, some in apart.items() if at[0] <= 9}, 9, 4, 6) is None
    hard = {at: some for at, some in apart.items() if at not in ((12, 6), (12, 2), (12, 3), (12, 0))}      # only the two weights of a line can be read
    assert forms._by_its_names(hard, 9, 4, 6).rows == [10, 11, 12, 13]
    assert forms._by_its_names({**apart, (40, 0): ["1"], (40, 3): ["7"]}, 9, 4, 6).rows == [10, 11, 12, 13]      # the edge of the paper far below


def test_the_cartons_follow_from_the_total_where_only_the_pieces_are_written():
    """30 December 2026: "40" under CARTON X PCS and 80 beside it, for the cartons 3 and 4."""
    lines = [("36", "36"), ("50", "50"), ("40", "80"), ("13", "13"), ("4O", "120")]
    texts = {(9, 2): ["CARTOONXPCS"] * 2, (9, 3): ["TOTAL"] * 2, **{(10 + r, 2 + c): [t, t] for r, line in enumerate(lines) for c, t in enumerate(line)}}
    assert forms._only_pieces(texts, 9, 2)
    texts[12, 2] = ["40", "46"]                                          # the second reader sees 46, and that does not go into 80
    counted = forms._with_counts(texts, 9, 2)
    assert [counted[10 + r, 2] for r in range(5)] == [["1x36"] * 2, ["1x50"] * 2, ["2x40", "46"], ["1x13"] * 2, ["3x40"] * 2] and counted[9, 2] == texts[9, 2]
    assert not forms._only_pieces({**texts, (11, 2): ["1x50", "50"]}, 9, 2)                                 # the usual way, with one bad look
    assert not forms._only_pieces({**texts, **{(10 + r, 3): ["77", "77"] for r in range(3)}}, 9, 2)


def test_the_edge_of_a_piece_of_paper_is_no_digit_of_a_size():
    """30 December 2026: a 40 was stuck over another size, and the office was shown the size 401."""
    assert forms._with_an_edge(["38", "38", "40", "401", "42"]) == {3: "40"} and forms._with_an_edge(["401", "42"]) == {0: "40"}
    assert forms._with_an_edge(["38", "40", "601", "42"]) == {} and forms._with_an_edge(["98/104", "101", "110"]) == {} and forms._with_an_edge(["401"]) == {}


def test_a_count_of_boxes_with_letters_in_it_proves_nothing():
    """30 December 2026: "33 BOX" and "1 BOX" on a sheet with 34 cartons were read as 330 and 130, and every line that had been read correctly was asked."""
    both = {"40x30x40": 330, "40x30x20": 130}
    assert forms._of_this_sheet(both, 34) == ({}, {"40x30x40": 33, "40x30x20": 1})
    assert forms._of_this_sheet(both, 50) == ({}, {}) and forms._of_this_sheet({"40x30x40": 330}, 34) == ({}, {})
    assert forms._of_this_sheet({"40x30x40": 12, "40x30x20": 30}, 14) == ({"40x30x40": 12}, {"40x30x40": 12})         # 3 would make 15
    assert forms._of_this_sheet({"40x30x40": 12, "40x30x20": 3}, 14)[0] == {"40x30x40": 12, "40x30x20": 3}            # one too many is a question for a person


def test_a_word_behind_the_page_total_is_no_part_of_it():
    """30 December 2026: "1073 pack" was read as 10734, and "The lines add up to 1073, the page total says 10734" was asked."""
    def written(text, gap=0, word=""):
        img = np.full((70, 460), 255, np.uint8)
        cv2.putText(img, text, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 20, 3, cv2.LINE_AA)
        end = 10 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)[0][0]
        cv2.putText(img, word, (end + gap, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 20, 3, cv2.LINE_AA)
        return img
    ends = lambda crop: int(np.flatnonzero((crop < 170).any(0))[-1])
    alone = ends(written("1482"))
    assert abs(ends(forms._number_alone(written("1482", 18, "pack"))) - alone) < 4
    assert ends(forms._number_alone(written("1482"))) == alone and forms._number_alone(written("7", 30, "pc")).shape == (70, 460)


def test_a_word_close_behind_the_page_total_is_seen():
    """31 December 2026: "1043 Pcs." was read as 104390. The lines gave the sum in front of it, and the gap is narrower than the one that is always cut."""
    def written(*parts):
        img, x = np.full((70, 460), 255, np.uint8), 10
        for text, gap in parts:
            x += gap
            cv2.putText(img, text, (x, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 20, 3, cv2.LINE_AA)
            x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)[0][0]
        return img
    assert forms._word_behind(written(("2652", 0), ("Pcs", 9)), 4)
    assert not forms._word_behind(written(("2652", 0), ("Pcs", 9)), 3)               # 265 from the lines and 2652 on the paper: lines may be missing, a person looks
    assert not forms._word_behind(written(("265283", 0)), 4) and not forms._word_behind(written(("26", 0), ("52", 9), ("83", 9)), 4)


def test_sums_below_an_empty_row_are_no_cartons():
    """30 December 2026: "40x30x40 = 13" stood below the lines, and beside it the total. They were taken for carton 15, and the total was called missing."""
    lines = [("01", "36", "40", "40", "6.600", "5.600"), ("02", "38", "41", "41", "7.000", "6.000"), ("03,04", "40", "40", "80", "6.600", "5.600"), ("05", "42", "13", "13", "2.500", "1.800")]
    texts = {(10 + r, c): [t, t] for r, line in enumerate(lines) for c, t in enumerate(line)}
    notes = {(16, 0): ["40x30x40"] * 2, (16, 1): ["= 13"] * 2, (16, 3): ["174"] * 2, (17, 0): ["40x30x20"] * 2, (17, 1): ["01"] * 2, (17, 3): ["7", ""]}
    rows = lambda more: forms._by_its_names(forms.in_two({**texts, **more}, 2, 6), 9, 5, 6).rows
    assert rows(notes) == [10, 11, 12, 13]
    assert rows({**notes, (16, 4): ["6.600"] * 2}) == [10, 11, 12, 13, 16, 17]                                 # with a weight it may be a line: a person sees it
    assert rows({(14, 0): ["06"] * 2, (14, 3): ["40"] * 2}) == [10, 11, 12, 13, 14]                            # right below the others: a line whose weights are missing


def test_pieces_are_never_taken_for_the_total_when_they_stand_in_one_box_with_the_cartons():
    """29 December 2026: with single cartons 1 x 9 = 9, and one misread number was enough to change the two columns."""
    rows = [("1-10", "34", "10x11", "110", "5.200", "4.200"), *((f"{11 + k}", "36", f"1x{p}", f"{p}", "4.700", "4.000") for k, p in enumerate((9, 11, 10, 3, 8, 7)))]
    texts = seen(rows)
    at = next(at for at, some in texts.items() if "10x11" in some)
    texts[at] = ["10x1", "10x1"]
    t = forms.understand(forms.in_two(texts, 2, 6), 7, 6)
    assert (t.count, t.pieces, t.total) == (2, 6, 3) and list(t.last.values()) == [10, 11, 12, 13, 14, 15, 16]


def test_cartons_and_pieces_in_one_box(read):
    """Such a form was read like a notebook page, and upside down on one PC: every line empty."""
    assert forms.product_column(seen(C)) == 2 and forms.product_column(seen(A)) == -1
    t = forms.understand(forms.in_two(seen(C), 2, 6), 7)
    assert (t.cartons, t.size, t.count, t.pieces, t.total, t.gross, t.net) == (0, 1, 2, 6, 3, 4, 5) and list(t.last.values()) == [2, 6, 7, 15, 16, 18]
    sheet, places = read(C, head=HEAD)
    assert [(r.first, r.last, r.size, r.cartons, r.pieces, r.total, r.gross, r.net) for r in sheet.rows] == [
        (1, 2, "36", 2, 37, 74, 9200, 8200), (3, 6, "38", 4, 35, 140, 9000, 8000), (7, 7, "38", 1, 23, 23, 6300, 5300), (8, 15, "40", 8, 35, 280, 9200, 8200),
        (16, 16, "40", 1, 11, 11, 3300, 2600), (17, 18, "42", 2, 30, 60, 8600, 7600)]
    assert sheet.total == 588 and sheet.doubts == [PRINTED] and len(places) == 6 and not any(r.doubts for r in sheet.rows)


@pytest.mark.parametrize("line", range(6))
def test_a_line_whose_product_was_crossed_out_is_asked_and_never_lost(read, line):
    """"5x16" struck out and "4x16" beside it is 5x164x16. That looks like the size of a carton, and no carton line has one: the line was left out."""
    values = lambda sheet: [(r.first, r.last, r.cartons, r.pieces, r.total, r.gross, r.net) for r in sheet.rows]
    plain, _ = read(C, head=HEAD)
    sheet, _ = read([(*q[:2], "7x1" + q[2], *q[3:]) if k == line else q for k, q in enumerate(C)], head=HEAD)
    assert values(sheet) == values(plain) and [bool(r.doubts) for r in sheet.rows] == [k == line for k in range(6)]


def test_a_product_that_only_one_reader_can_take_apart(read):
    sheet, _ = read(C, change=lambda r, c, text, reader: text.replace("x", "7") if c == 2 and reader % 2 else text, head=HEAD)
    assert [(r.cartons, r.pieces) for r in sheet.rows] == [(2, 37), (4, 35), (1, 23), (8, 35), (1, 11), (2, 30)]


def test_a_carton_number_that_no_reader_saw_so_is_a_doubt(read):
    """The numbers of cartons say which cartons they are. When the paper says something else there, a person has to look."""
    sheet, _ = read(A, change=lambda r, c, text, reader: "40/8-19" if text == "40/8-15" else text, head=HEAD)
    assert [r.doubts for r in sheet.rows] == [[], [], [], ["carton numbers"], [], []]


def test_readers_that_disagree_leave_a_doubt(read):
    sheet, _ = read(A, change=lambda r, c, text, reader: "8.500" if text == "8.000" and reader % 2 else "9.500" if text == "9.000" and reader % 2 else text, head=HEAD)
    assert {"net weight", "gross weight"} <= {*sheet.rows[1].doubts} and not sheet.rows[0].doubts


def test_the_number_of_cartons_beside_a_box_size():
    assert forms._so_many(["53", "53", "S3", "53", "58", "53", "53", ""], True) == 53 and forms._so_many(["02", "02", "O2", "2"], True) == 2
    assert forms._so_many(["53", "58", "S3", ""], True) == 0            # fewer than half of the looks
    assert forms._so_many(["", "1", "", "1", "", "1", "", "1"], True) == 0          # only one reader saw a stroke: nothing is written there
    assert forms._so_many(["1", "1", "1", "1", "", "1", "", "1"], True) == 1 and forms._so_many(["1", "01", "1", "1"], True) == 1
    assert forms._so_many(["40x30x40-3700X", "40x30x40 = 3730x", "40x30x40-3700X", "40x30x40 = 37.80x"], False) == 37         # = 37 BOX
    assert forms._so_many(["40x30 x20 =03BOX", "0x30 x20=3330x", "40x30x20= 3330", "40x30x20=3330x", "0X30x20=3330x", "40X30x20=03B0x"], False) == 0        # = 03 BOX
    assert all(forms.BEHIND_A_SIZE.search(t) for t in ("40X30X20:32OR.", "40X30X20380")) and not forms.BEHIND_A_SIZE.search("40X30X20") and not forms.BEHIND_A_SIZE.search("40X30X20.")
    assert forms._so_many(["40X30X40 = 68", "40x30x40=68", "40X30X40 - 6B", "40X30X40"], False) == 68 and forms._so_many(["40X30X40", "40X30X40"], False) == 0
    assert forms._so_many(["40 8.30 X40 =3", "4O X30 X20 = 3", "40X30X20 - 3", "40X30X20-"], False) == 3 and forms._so_many(["40X30-40", "40X30-40"], False) == 0


def test_a_box_line_whose_strokes_reach_from_line_to_line():
    """In a low row the upright strokes of 4, 1 and x were taken for printed lines, and the entry fell to pieces."""
    img = np.full((420, 1600, 3), 240, np.uint8)
    for y in (60, 112, 164, 216):
        cv2.line(img, (40, y), (1560, y), (60, 60, 60), 2)
    for x in (40, 320, 1560):
        cv2.line(img, (x, 60), (x, 216), (60, 60, 60), 2)
    cv2.putText(img, "CARTOON", (60, 150), cv2.FONT_HERSHEY_DUPLEX, 0.9, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(img, "40 x 30 x 40 = 68", (360, 161), cv2.FONT_HERSHEY_SIMPLEX, 1.5, PEN, 3, cv2.LINE_AA)
    for x in (396, 602):                                                # the long strokes of both 4
        cv2.line(img, (x, 114), (x, 162), PEN, 4)
    crops = []

    def look(crop):
        crops.append(crop.shape[1])
        return ["40 X 30 X 40 = 68"] * 4 if crop.shape[1] > 340 else ["CARTOON"] * 4 if len(crops) == 1 else ["40"] * 4
    page = Page(img, [60, 112, 164, 216], 0, 0, np.full(img.shape[:2], 255, np.uint8), 0, 52.0, 240.0, (False, False))
    ink = lines.clean_ink(page)
    found = forms._heading(page, 216, ink, look)
    assert [name for name, _ in found] == ["BOX"] and found[0][1].shape[1] > 340 and max(crops[:-2]) < 300


SIX = [40, 230, 380, 620, 790, 980, 1160]


def named(names=forms.OURS, pale=0, **other) -> bool:
    """_is_ours() for a drawn table with 1, 2, 3 ... strokes in the boxes above its first line. Whoever looks there sees names[0], names[1], names[2] ..."""
    img = drawn([("1", "11", "111", "1111", "11111", "111111")] + [("1", "36", "2x9", "18", "9.2", "8.2")] * 4, SIX)
    if pale:                                                            # the line above the last name is gone in the copy
        cv2.line(img, (SIX[-1] - pale, 300), (SIX[-1] - 4, 300), (236, 236, 236), 4)
    page = straighten(img)
    edges, ink = forms.uprights(page), lines.clean_ink(page, lines.LOOKS[0], {})
    first = min(r for r, _ in forms.boxes(page, edges, ink)) + 1

    def look(crop):
        strokes = cv2.connectedComponents((crop < 170).astype(np.uint8))[0] - 1
        return [names[strokes - 1], "", names[strokes - 1]]
    table = forms.Table(**{**dict(rows=[*range(first, first + 4)], cartons=0, size=1, count=2, total=3, gross=4, net=5), **other})
    return forms._is_ours(page, table, 2, edges, ink, look)


def test_a_name_is_looked_for_at_its_place_when_the_line_above_it_is_too_pale():
    """30 December 2026: only GROSS WT was missing, its box had run together with the row above, and a sheet of our own blank was read without the readers of the table."""
    assert named(pale=70)
    assert not named((*forms.OURS[:5], "COLOUR"), pale=70) and not named((*forms.OURS[:5], ""), pale=70)


def test_our_own_table_is_known_by_its_six_names():
    assert named() and named(("CARTOON NO", "SL2E", "CARTOONX P0S", "TOTAL", "GR0SS INT", "NET INT"))
    assert named(("CTN NO", "SIZE", "CTN X PCS", "TOTAL", "GROSS WT", "NET WT"))               # as another office prints it (31 December 2026)
    for k, name in ((0, "BOX NO"), (1, "COLOUR"), (2, "QTY"), (3, "TOTAL QTY"), (4, "NET WT"), (5, "NET WEIGHT"), (5, "")):
        assert not named((*forms.OURS[:k], name, *forms.OURS[k + 1:])), name


@pytest.mark.parametrize("cartons, shown, readers, asked", [
    ("7", "17", 4, True), ("3-6", "13-16", 4, True), ("7", "17", 2, True), ("7", "27", 4, True),
    ("7", "17", 1, False),                                                                                              # a stroke beside it, for one of four
    ("7", "7.", 4, False), ("3-6", "3 6", 4, False), ("3-6", "36", 4, False), ("8-15", "8 TO 15", 4, False), ("16", "6", 1, False), ("8-15", "3-15", 4, True), ("8-15", "3-15", 2, False),
    ("17-18", "7718", 1, False), ("3-6", "1316", 4, True)])                                                             # 17-18 without its dash, and 13-16 without it
def test_a_carton_number_that_somebody_wrote_wrongly_is_asked(read, cartons, shown, readers, asked):
    """The paper said carton 15 where 5 comes. 15 ends with a 5, and so it went in as 5 without a word."""
    sheet, _ = read(C, change=lambda r, c, text, reader: shown if c == 0 and text == cartons and reader < readers else text, head=HEAD)
    assert [(r.first, r.last) for r in sheet.rows] == [(1, 2), (3, 6), (7, 7), (8, 15), (16, 16), (17, 18)]
    assert ["carton numbers" in r.doubts for r in sheet.rows] == [asked and cartons == q[0] for q in C]


def test_two_names_of_our_table_may_be_hard_to_read_on_a_small_photo():
    small = ("CAR7OONNO", "SIZE", "CARTOONXPS", "TOTAL", "ORDSSIT", "METIT")
    assert named(small) and not named((*small[:3], "TOTL OTY", *small[4:]))                     # TOTAL QTY is another column
    assert not named(("ARIOONDNO", *small[1:]))                                                 # three are too many
    for k, name in ((4, "NET WT"), (4, "GROSS WEIGHT"), (5, "GROSS WT"), (5, "NET NET WT"), (3, "TOTAL PCS"), (1, "STYLE"), (0, "BOX NO"), (2, "NO OF CARTONS")):
        assert not named((*forms.OURS[:k], name, *forms.OURS[k + 1:])), name


def test_a_table_whose_numbers_say_something_else_is_not_ours():
    assert not named(gross=5, net=4)                                    # the heavier numbers stand under NET WT
    assert not named(rows=[4, 5, 6])                                    # the names do not stand right above the first line


@pytest.mark.parametrize("ours, there, asked", ((True, True, []), (True, False, [PRINTED]), (False, True, [PRINTED])))
def test_only_our_own_table_with_its_own_readers_needs_no_look_at_the_whole_sheet(read, monkeypatch, ours, there, asked):
    used = []

    class Own:
        def look(self, crop, kind="carton"):
            used.append(kind)
            return self.reader.look(crop, kind)

    monkeypatch.setattr(forms, "_is_ours", lambda *a: ours)
    monkeypatch.setattr(forms, "_not_the_tested_one", lambda *a: False)
    monkeypatch.setattr(forms, "own_readers", lambda: [Own(), Own()] if there else [])
    sheet, _ = read(A, head=HEAD, own=Own)
    assert sheet.doubts == asked and not any(r.doubts for r in sheet.rows) and bool(used) == (ours and there)


def test_the_blank_page_with_box_sizes_by_hand_is_not_compared_as_a_whole(read, monkeypatch):
    """The owner, 31 December 2026: "it should be allowed in without see and compare". It passed its own safety test on 1 January 2027. Only what is not clear is asked."""
    class Own:
        def look(self, crop, kind="carton"):
            return self.reader.look(crop, kind)

    monkeypatch.setattr(forms, "_is_ours", lambda *a: True)
    monkeypatch.setattr(forms, "own_readers", lambda: [Own(), Own()])
    monkeypatch.setattr(forms, "_box_by_hand", lambda *a: True)
    sheet, _ = read(A, head=HEAD, own=Own)
    assert sheet.doubts == [] and not any(r.doubts for r in sheet.rows)


@pytest.mark.parametrize("name, by_hand", (("BOX SIZE, CARTONS:", True), ("B0X SI2E CARTOMS", True), ("BOX: 40X30X40", False), ("SHIP:", False), ("CARTOON NO", False)))
def test_the_printed_words_box_size_cartons_tell_the_new_blank_page(name, by_hand):
    page = straighten(drawn([("11", "11", "", "", "", "")] * 2 + [("1", "11", "111", "1111", "11111", "111111")] + [("1", "36", "2x9", "18", "9.2", "8.2")] * 4, SIX))
    edges, ink = forms.uprights(page), lines.clean_ink(page, lines.LOOKS[0], {})
    first = min(r for r, _ in forms.boxes(page, edges, ink)) + 3
    table = forms.Table(rows=[*range(first, first + 4)], cartons=0, size=1, count=2, total=3, gross=4, net=5)
    assert forms._box_by_hand(page, table, ink, lambda crop: ["", name, ""]) == by_hand


@pytest.mark.parametrize("seen_by_the_small_readers, asked", (("990000001", []), ("990000007", ["order number"]), ("", ["order number"])))
def test_the_order_number_of_our_own_table_needs_a_reader_that_does_not_know_the_table(read, monkeypatch, seen_by_the_small_readers, asked):
    """Both readers of the table took an 8 for a 2, and the wrong number was a real order of the same style. The two small readers saw the 8, but nobody asked them."""
    class Own:
        def look(self, crop, kind="carton"):
            table, text = self.reader.look(crop, kind)
            return forms._printed("990000001") if text.text == seen_by_the_small_readers or not text.text and kind == "header" else (table, text)

    monkeypatch.setattr(forms, "_not_the_tested_one", lambda *a: False)
    monkeypatch.setattr(forms, "_is_ours", lambda *a: True)
    monkeypatch.setattr(forms, "own_readers", lambda: [Own(), Own()])
    sheet, _ = read(A, head=[(name, seen_by_the_small_readers if name == "ORDER NO" else value) for name, value in HEAD], own=Own)
    assert sheet.order == "990000001" and sheet.doubts == asked


def test_a_line_that_weighs_like_another_box_than_the_one_in_the_heading_is_asked(read, monkeypatch):
    """6.300 / 5.300 in a list of small cartons only: a slip of the pen. The program asked about the size of the box, but nobody was told which line to look at."""
    class Own:
        def look(self, crop, kind="carton"):
            return self.reader.look(crop, kind)

    monkeypatch.setattr(forms, "_is_ours", lambda *a: True)
    monkeypatch.setattr(forms, "own_readers", lambda: [Own(), Own()])
    small = [(*q[:4], f"{float(q[4]) + (0 if q[0] == '7' or float(q[5]) - float(q[4]) < 0.8 else 0.3):.3f}", q[5]) for q in A]       # only carton 7 weighs like a full one
    doubts = lambda head, rows: [r.doubts for r in read(rows, head=head, own=Own)[0].rows]
    assert doubts(HEAD[:4] + HEAD[5:], small) == [[], [], ["gross weight"], [], [], []]
    assert doubts(HEAD, small) == [[]] * 6                              # both boxes stand in the heading
    assert not any("gross weight" in d for d in doubts(HEAD[:4] + HEAD[5:], A))                     # most lines are full cartons: the heading is wrong or not complete, and that is asked


def test_a_corner_of_the_printed_lines_is_no_number_beside_a_box_size():
    room = (1477, 659, 333, 68, 20000)
    assert forms._of_a_line((1775, 654, 38, 59, 178), room) and forms._of_a_line((1475, 650, 30, 69, 171), room)
    assert not forms._of_a_line((1600, 670, 24, 40, 260), room)         # a 7 in the middle of the box
    assert not forms._of_a_line((1790, 670, 24, 40, 230), room)         # a 7 that is written across the wall
    assert not forms._of_a_line((1600, 670, 24, 40, 100), room)         # thin, but it touches nothing


def box_row(first="40x30x90", second="0TO020", counts=("111", "11111"), others=(), old=False):
    """_boxes_in_print() for a drawn page. In the row above the names stand 1 stroke (the first printed size), 3 (its number), 4 (the second size) and 5 (its number)."""
    page = straighten(drawn([("1", "", counts[0], *([""] * old), "1111", counts[1], *([""] * (not old)))] + [("1", "11", "111", "1111", "11111", "111111")] + [("1", "36", "2x9", "18", "9.2", "8.2")] * 4, SIX))
    edges, ink = forms.uprights(page), lines.clean_ink(page, lines.LOOKS[0], {})
    top = min(r for r, _ in forms.boxes(page, edges, ink)) + 2
    table = forms.Table(rows=[*range(top, top + 4)], cartons=0, size=1, count=2, total=3, gross=4, net=5)

    def look(crop):
        strokes = cv2.connectedComponents((crop < 170).astype(np.uint8))[0] - 1
        name = first if strokes == 1 else second
        return [name, *(others or ["", "1"]), "", "", ""]
    return [size for size, _ in forms._boxes_in_print(page, table, edges, ink, look)]


def test_the_box_sizes_printed_on_our_own_table_are_known_by_their_place():
    """28 Dec 2026: on a small photo 40X30X40 was read as 40x30x90 and 40X30X20 not at all. Every line of a small carton was asked, and Enter anyway was refused."""
    both = [(40, 30, 40), (40, 30, 20)]
    assert box_row() == both and box_row("BOX:40x308401") == both
    assert box_row(counts=("111", "")) == both[:1] and box_row(counts=("", "11111")) == both[1:]             # only the sizes that have a number of cartons
    assert box_row(old=True) == both and box_row(counts=("111", ""), old=True) == both[:1]                    # the first print has the second size one column further right
    assert forms._box_size(["40x30x00", "40x30x00"]) == (None, False) and forms._box_size(["40x30x40"] * 2) == ((40, 30, 40), True)
    assert box_row("THE SAME") == []                                                                          # nothing like the print of our table
    assert box_row("60x30x40", others=("60x30x40", "")) == []                                                 # two readers see another size: another print


def test_a_long_stroke_in_a_heading_does_not_cut_the_value_in_two():
    """"67-ABC": the 7 reached from line to line, and only the 6 was left of the style."""
    edges = [np.full(300, x, np.float32) for x in (40, 230, 600)]
    rooms = np.array([(0, 0, 0, 0, 0), (232, 100, 30, 40, 1), (264, 100, 334, 40, 1), (264, 145, 334, 40, 1), (602, 100, 200, 40, 1)])
    inside = {1: [1], 2: [2, 3], 3: [4], 4: [5]}
    assert forms._behind_a_stroke(rooms, inside, 1, edges) == [1, 2, 3]
    assert forms._behind_a_stroke(rooms, inside, 2, edges) == [] == forms._behind_a_stroke(rooms, inside, 4, edges)       # it ends at a printed line, or nothing follows
    assert forms._behind_a_stroke(rooms, {1: [1]}, 1, edges) == []


def heading_of(draw, *, wall=None) -> dict:
    """Two rows STYLE and ORDER with a wide box beside each, and what draw(img) writes there: name -> width of what _heading() cuts out. `wall`: a printed upright line through both rows."""
    img = np.full((420, 1600, 3), 240, np.uint8)
    for y in (60, 112, 164, 216):
        cv2.line(img, (40, y), (1560, y), (60, 60, 60), 2)
    for x in (40, 320, 1560, *([wall] if wall else [])):
        cv2.line(img, (x, 60), (x, 216), (60, 60, 60), 2)
    for y, text in ((100, "STYLE"), (152, "ORDER NO")):
        cv2.putText(img, text, (60, y), cv2.FONT_HERSHEY_DUPLEX, 0.9, (40, 40, 40), 2, cv2.LINE_AA)
    draw(img)
    page = Page(img, [60, 112, 164, 216], 0, 0, np.full(img.shape[:2], 255, np.uint8), 0, 52.0, 240.0, (False, False))
    look = lambda crop: ["STYLE" if 85 < crop.shape[1] < 125 else "ORDER NO" if 125 <= crop.shape[1] < 180 else "7"] * 4
    return {name: crop.shape[1] for name, crop in forms._heading(page, 164, lines.clean_ink(page), look)}


def test_pen_strokes_that_reach_from_line_to_line_are_no_walls_of_the_heading():
    """30 December 2026: of an order number 457114000 only the 4 was read, on three of five sheets of an office."""
    dark = np.zeros((160, 400), np.uint8)
    dark[:, 100:103] = 255                                              # printed: through all rows
    dark[52:104, 200:204] = 255                                         # a pen stroke: in one row
    dark[10:52, 300:303], dark[52:104, 309:312] = 255, 255              # two pen strokes, one above the other but not in one line
    assert forms._printed_upright(dark, 98, 105, 52, 104)
    assert not forms._printed_upright(dark, 198, 206, 52, 104) and not forms._printed_upright(dark, 307, 314, 52, 104)

    def number(img):
        cv2.putText(img, "4 04 7 11", (360, 156), cv2.FONT_HERSHEY_SIMPLEX, 1.2, PEN, 3, cv2.LINE_AA)
        for x in (383, 455, 560):
            cv2.line(img, (x, 113), (x, 163), PEN, 4)
    whole = heading_of(number)["ORDER NO"]
    assert whole > 180
    assert heading_of(lambda img: (number(img), cv2.putText(img, "99", (800, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, PEN, 3, cv2.LINE_AA)), wall=700)["ORDER NO"] == whole      # a printed line ends the box


def mode_box(*, word=None, box=True, dust=0):
    """A heading with the printed name MODE, and beside it a box with this word. What _heading() finds there."""
    img = np.full((420, 1600, 3), 240, np.uint8)
    for y in (60, 112, 164, 216):
        cv2.line(img, (40, y), (1560 if box else 320, y), (60, 60, 60), 2)
    for x in (40, 320, 700, 1560) if box else (40, 320):
        cv2.line(img, (x, 60), (x, 216), (60, 60, 60), 2)
    cv2.putText(img, "MODE", (60, 150), cv2.FONT_HERSHEY_DUPLEX, 0.9, (40, 40, 40), 2, cv2.LINE_AA)
    if word:
        cv2.putText(img, word[0], (360, word[1]), cv2.FONT_HERSHEY_SIMPLEX, 1.1, PEN, 3, cv2.LINE_AA)
    for k in range(dust):
        cv2.circle(img, (400 + 40 * k, 138), 1, PEN, -1)
    page = Page(img, [60, 112, 164, 216], 0, 0, np.full(img.shape[:2], 255, np.uint8), 0, 52.0, 240.0, (False, False))
    return [name for name, _ in forms._heading(page, 216, lines.clean_ink(page), lambda crop: ["MODE" if crop.shape[1] > 90 else "AIR"] * 4)]


def test_an_empty_box_for_the_ship_mode_is_known_from_one_that_nobody_can_read():
    assert mode_box() == mode_box(dust=1) == [forms.NO_MODE]
    assert forms.NO_MODE not in mode_box(word=("AIR", 152)) and forms.NO_MODE not in mode_box(word=("A", 150))
    assert forms.NO_MODE not in mode_box(word=("AIR", 172))                                 # written over the printed line
    assert mode_box(box=False) == []                                                        # there is no box, so nobody knows


def test_a_form_goes_by_sea_only_when_its_box_for_the_ship_mode_is_empty(read):
    """60 of 43,900 made-up tables had AIR in that box, and no reader saw a word (29 December 2026)."""
    others = [entry for entry in HEAD if entry[0] != "SHIP"]
    empty, _ = read(A, head=[*others, (forms.NO_MODE, "MODE")])
    assert (empty.ship, empty.doubts) == ("", [PRINTED]) and ship_of(empty) == "SEA"
    unknown, _ = read(A, head=others)
    assert unknown.ship == ship_of(unknown) == "" and "ship mode" in unknown.doubts


# --- another blank of the offices: net weight first, "3 to 5", brackets (29 December 2026)

def test_the_blank_with_the_net_weight_first_is_ours_and_a_person_compares_it():
    swapped = (*forms.OURS[:4], forms.OURS[5], forms.OURS[4])
    assert named(swapped, gross=5, net=4) and not named(swapped) and not named(gross=5, net=4)
    table = forms.Table(rows=[5, 6, 7], cartons=0, size=1, count=2, total=3, gross=5, net=4)
    assert forms._not_the_tested_one(None, table, None, None)


def test_one_total_for_two_lines_is_shared_out():
    table = forms.Table(rows=[5, 6, 7], cartons=0, size=1, count=2, total=3, gross=5, net=4)
    seen = {(5, 2): {1}, (5, 6): {25}, (6, 2): {1}, (6, 6): {11, 114}, (6, 3): {36}, (7, 2): {3}, (7, 6): {25}, (7, 3): {75}}
    assert forms._one_total_for_two(table, seen, 6) == {5: 25, 6: 11}
    assert forms._one_total_for_two(table, {**seen, (5, 3): {25}}, 6) == {}                         # the first line has a total of its own
    assert forms._one_total_for_two(table, {**seen, (6, 3): {11, 36}}, 6) == {}                     # it is the total of the second line
    assert forms._one_total_for_two(table, {**seen, (6, 3): {40}}, 6) == {}                         # it does not go together
    assert forms._one_total_for_two(table, {**seen, (5, 6): {25, 22}, (6, 6): {11, 14}}, 6) == {}   # two ways


@pytest.mark.parametrize("texts, first, last, same", [(["3.005", "3605", "3 TO 5", "3605"], 3, 5, True), (["7.1010", "71010", "7 TO 10", "71010"], 7, 10, True), (["121013", "126013", "1260 13", "126013"], 12, 13, True),
                                                      (["3605", "3606", "3606", "3606"], 3, 5, False), (["3405"] * 4, 3, 5, False), (["505"] * 4, 5, 5, False)])
def test_from_to_as_readers_of_numbers_see_it(texts, first, last, same):
    assert forms._from_to(texts, first, last) == same


def test_wide_gaps_and_a_curly_bracket_are_taken_out_of_a_box():
    box = np.full((60, 400), 255, np.uint8)
    for x, top, end in ((20, 15, 45), (120, 40, 45), (220, 15, 45), (260, 15, 45), (350, 2, 58)):
        box[top:end, x:x + 8] = 0
    closer, bare = forms._closer(box), forms._closer(box, brace=True)
    strokes = lambda crop: cv2.connectedComponents((crop < 170).astype(np.uint8))[0] - 1
    assert strokes(box) == strokes(closer) == 5 and strokes(bare) == 4 and bare.shape[1] < closer.shape[1] < 0.5 * box.shape[1]
    box[:, 340:] = 255
    assert strokes(forms._closer(box, brace=True)) == 4                                             # no bracket: every digit stays
    assert forms._closer(np.full((60, 90), 255, np.uint8)).shape == (60, 90)


def test_cartons_pieces_and_their_product_in_one_box_are_taken_apart():
    seen = {(5, 2): ["8X20-240", "x20=2407"], (6, 2): ["1x5-5"], (7, 2): ["30x27-810", "30X27=8.10"], (7, 3): ["827"], (5, 3): ["245"]}
    assert forms._with_totals(seen) == 2
    assert forms._with_totals({at: some for at, some in seen.items() if at != (6, 2)}) == -1           # two lines prove nothing
    assert forms._with_totals({(r, 2): ["30x27"] for r in range(9)}) == -1                             # the agreed way, without the product

    crop = np.full((50, 300), 255, np.uint8)                                                            # five signs: 4 x 5 = 20, a stroke of the line above stands in the =
    for x, end in ((8, 30), (50, 70), (90, 110), (150, 180), (220, 292)):
        crop[10:40, x:end] = 0
    look = lambda some: [{150: "4 X 5", 90: "4X", 50: "4", 220: "4X5-"}.get(some.shape[1], {120: "20", 190: "5-20"}.get(some.shape[1], ""))]
    cells = {(5, 2): ((400, 70, 284, 40), crop), (5, 3): ((800, 70, 60, 40), crop), (6, 2): ((400, 130, 284, 40), crop[:, :60])}
    cut_at = forms._between(cells, 2, look)
    assert cut_at == {5: (542, 572)}
    apart = forms._apart(cells, 2, cut_at)
    assert apart[5, 2][1].shape[1] == 150 and apart[5, 3][1].shape[1] == 120 and apart[5, 3][0][0] == 572
    assert apart[6, 2] is cells[6, 2]                                                                   # no product behind it: the box stays whole
    assert forms._between(cells, 2, lambda some: ["4 X 5"] if some.shape[1] == 150 else ["240"]) == {}  # a slip of the writer: 4 x 5 is not 240
    whole = lambda text: lambda r: forms._taken_apart([text] * 4)
    assert forms._between(cells, 2, look, whole("4X5=201")) == cut_at                                   # 20 and the bracket
    assert forms._between(cells, 2, look, whole("4X5=120")) == {}                                       # 120 lost its 1, which was taken for the =: the slip was hidden (29 December 2026)


def test_an_equals_sign_is_known_by_its_two_strokes():
    """29 December 2026: in 1x5=15 the 1 behind the = was taken for the =, so that 5 was left and the slip was hidden."""
    dark = np.zeros((60, 200), bool)
    dark[25:29, 100:120] = dark[36:40, 100:120] = True                  # =
    assert forms._equals_in(dark, 100, 120) == (100, 120, True)
    dark[10:50, 118:123] = True                                         # a 1 that touches it
    assert forms._equals_in(dark, 100, 123) is None or forms._equals_in(dark, 100, 123)[1] <= 120
    dark[:] = False
    dark[10:50, 122:127] = dark[25:29, 100:120] = dark[36:40, 100:120] = True
    assert forms._equals_in(dark, 100, 127) == (100, 120, True)         # close to it: only the = is taken out
    dark[36:40, 100:120] = False
    assert forms._equals_in(dark, 100, 127) == (100, 120, False)        # a dash
    assert forms._equals_in(dark, 122, 127) is None                     # a 1
    dark[25:55, 100:120] = np.eye(30, 20, dtype=bool)[:, :] | dark[25:55, 100:120]
    dark[20:56, 104:110] = True
    assert forms._equals_in(dark, 100, 120) is None                     # the bar of a 5 or a 7

    crop = np.full((60, 260), 255, np.uint8)                            # 1 x 5 = 15
    for x, end, y, low in ((8, 14, 10, 50), (30, 52, 20, 45), (70, 90, 10, 50), (110, 130, 25, 29), (110, 130, 36, 40), (150, 156, 10, 50), (170, 190, 10, 50)):
        crop[y:low, x:end] = 0
    cells = {(5, 2): ((400, 70, 244, 40), crop)}
    look = lambda some: {110: ["1x5", "1x5"], 130: ["15", "151"], 150: ["1x5", "1x5"], 104: ["5", "5"]}.get(some.shape[1], [""])
    assert forms._between(cells, 2, look) == {5: (502, 522)}


def test_a_range_that_contradicts_its_count_is_always_asked():
    """29 December 2026: "8-28" beside 20 cartons, then "29" for carton 28 and "30-52" beside 24. The small carton went in as 28."""
    says = forms._contradicts
    assert says(["8-28", "8-28", "8 - 28", "828"], 8, 27) and says(["30-52"] * 3 + ["3052"], 29, 52)
    assert not says(["8-27"] * 4, 8, 27) and not says(["8-28", "8-27", "827", "8-27"], 8, 27)
    assert not says(["28", "28", "28"], 28, 28) and not says(["01-01"] * 4, 1, 1) and not says([], 1, 1)


def test_a_stroke_beside_a_box_size_is_no_digit():
    """31 December 2026: "401x30x40" in most looks, and the sheet went on with the small box only."""
    from packflow.reader.forms import _box_size, _without_a_stroke
    seen = ["401x30x40", "49x30x40", "401x30 x40", "401730 240"]
    assert _box_size(seen) == (None, False) and _without_a_stroke(seen) == (40, 30, 40)
    assert _without_a_stroke(["401x30x40", "40x30x20"]) is None                                  # once each: nobody knows
    assert _without_a_stroke(["403x30x40"] * 3) is None and _without_a_stroke(["501x30x40"] * 3) is None


def test_the_head_of_an_arrow_and_the_hook_of_a_bracket_are_no_digits():
    """31 December 2026, an office: "2 x 17 => 34 }" was read as 534, 341 and 5341, and every line under a bracket was asked."""
    from packflow.reader.forms import own_product
    assert [own_product(t, {34}) for t in ("34", "534", "341", "5341")] == ["34"] * 4
    assert [own_product(t, {34}) for t in ("43", "35", "3", "", "53417")] == ["43", "35", "3", "", "53417"]       # another number is a slip of the writer, or was misread
    assert own_product("112", {12}) == "12" and own_product("104", {4}) == "104"


def test_an_x_that_looks_like_a_digit():
    """"129" for 1x9, with a 9 behind the =."""
    from packflow.reader.forms import with_its_x
    assert with_its_x("129", 1, {9}) == "1x9" and with_its_x("12.18-", 1, {18}) == "1x18" and with_its_x("11218", 11, {88, 198}) == "11x18"
    assert with_its_x("129", 1, {19}) == "129" and with_its_x("129", 2, {9}) == "129" and with_its_x("1x9", 1, {8}) == "1x9" and with_its_x("19", 1, {9}) == "19"


def test_a_bracket_behind_two_lines_is_taken_off_before_they_are_read():
    from packflow.reader.forms import _without_bracket
    digits = [(0, 0, 0, 0, 0)] + [(700 + 60 * k, 1000, 30, 40, 900) for k in range(5)]
    strokes = np.array([*digits, (1040, 950, 28, 95, 500)])
    assert _without_bracket([1, 2, 3, 4, 5, 6], strokes) == [1, 2, 3, 4, 5]
    broken = np.array([*digits, (1040, 950, 28, 50, 500), (1044, 1006, 20, 40, 300)])
    assert _without_bracket([1, 2, 3, 4, 5, 6, 7], broken) == [1, 2, 3, 4, 5]
    for last in ((1040, 998, 28, 48, 500), (1040, 950, 90, 95, 500), (960, 950, 28, 95, 500)):                    # a digit; something wide; a high stroke among the digits
        assert _without_bracket([1, 2, 3, 4, 5, 6], np.array([*digits, last]))[-1] == 6
    assert _without_bracket([1, 2, 6], strokes) == [1, 2, 6]


def test_a_box_without_its_bracket_has_to_add_up():
    """The long stroke of a 4 was taken for a bracket, and 1x14 was 1x1: only a box that proves itself is read without it."""
    from packflow.reader.forms import _adds_up
    assert _adds_up("1x14=14", 1) and _adds_up("3x26-78", 3) and _adds_up("129-9", 1)
    assert not _adds_up("1x1", 1) and not _adds_up("1x1=14", 1) and not _adds_up("1x14=14", 2) and not _adds_up("129-8", 1) and not _adds_up("", 1)


def test_a_seven_that_touches_the_six_below_stays_in_its_line():
    """An office, 31 December 2026: the tail of the 7 of 7.000 ran into the 6 of 6.700 in the next line. Both were one stroke, and two weights were read wrong."""
    img = drawn()
    x = WIDE[4] + 34
    cv2.line(img, (x, 240 + 60 * 3 - 20), (x - 2, 240 + 60 * 4 - 34), PEN, 3, cv2.LINE_AA)        # from the first digit of the second line into the first digit of the third
    page = straighten(img)
    edges, ink = forms.uprights(page), lines.clean_ink(page)
    plain, cut = forms.boxes(page, edges, ink), forms.boxes(page, edges, ink, weights=(4, 5))
    first = min(r for r, _ in plain)
    high = lambda found, r: found[first + r, 4][1].shape[0]
    assert max(high(plain, 1), high(plain, 2)) > 1.1 * PITCH and max(high(cut, 1), high(cut, 2)) < PITCH
    assert all(np.array_equal(plain[at][1], cut[at][1]) for at in plain if at[1] < 4)             # the other columns are as they were: a bracket does belong to two lines


@pytest.mark.parametrize("texts, first, last, same", [
    (["05", "05", "05", "05"], 5, 5, True), (["67", "07", "07", "07"], 7, 7, True), (["15", "15", "15", "5"], 5, 5, False), (["65", "65", "05", "65"], 5, 5, False),
    (["415", "45", " 15", "415"], 4, 5, True), (["718", "768", "718", "718"], 7, 8, True), (["0.3104", "03104", "031 O", "03104"], 3, 4, True), (["112", "112", "1,2", "112"], 1, 2, True),
    (["2-15", "2-15", "2-15", "215"], 4, 5, False), (["517", "517", "517", "517"], 5, 7, False), (["100", "100", "100"], 10, 10, False), (["O", "00"], 10, 10, False)])
def test_carton_numbers_with_a_zero_before_them_or_a_comma_between_them(texts, first, last, same):
    """31 December 2026: "05" and "4,5" were asked on every line of four office sheets, and every one had been read right. A 15 that somebody wrote for carton 5 is still asked."""
    assert forms._same_cartons(texts, first, last) == same
    assert forms._pair_in("112", 1, 2) == (1, 2) and forms._pair_in("112", 112, 112) == (112, 112) and forms._pair_in("112", 1, 12) == (112, 112) and forms._pair_in("3-9", 3, 4) == (3, 9)


def test_a_slip_with_one_digit_more_is_no_arrow_head():
    """Safety test of 1 January 2027: "1x3=13" is a slip of the writer. Every look saw 13, and it was taken for 3 with the head of an arrow before it, without a word."""
    assert forms.own_products(["1.3", "13", "13", "193"], {3}) == ["1.3", "13", "13", "193"] and forms.own_products(["108", "181", "111", "181"], {8}) == ["108", "181", "111", "181"]
    assert forms.own_products(["534", "34", "341", "5341"], {34}) == ["34"] * 4                          # one look saw 34 by itself: the others have the head or the hook in it
    assert forms.own_products([], {3}) == [] and forms.own_products(["", "7"], {3}) == ["", "7"]


def from_below(img: np.ndarray, top: float) -> np.ndarray:
    """A photo with the phone held low: the far side of the page is narrower."""
    img = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=(90, 120, 110))
    h, w = img.shape[:2]
    to = np.float32([[w * top, 0], [w * (1 - top), 0], [w, h], [0, h]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), to), (w, h), borderValue=(90, 120, 110))


@pytest.mark.parametrize("top", [0.10, 0.17])
def test_a_form_photographed_from_below_gets_all_its_columns_back(top):
    """2 January 2027: three of seven upright lines were lost, the page was read like a notebook page, and every line of a clearly written sheet was asked."""
    page = forms.from_above(from_below(drawn(), top))
    assert page is not None and len(forms.uprights(page)) == len(WIDE) and abs(forms.lean(page)) < 0.01
    steps = np.diff(page.rules)
    assert steps.max() - steps.min() <= 6                                # the rows are evenly far apart again


def test_a_notebook_page_is_not_turned_into_a_form():
    from tests.test_reader_prepare import page
    assert forms.from_above(page()) is None


def test_a_page_total_across_a_printed_line_is_one_number():
    """2 January 2027: the 33 of 313 was in one row and the 1 in the next. The sheet had no total, and nothing contradicted carton 12 when it was read as 12 to 22."""
    img = drawn()
    cv2.putText(img, "3 3", (WIDE[3] + 30, 240 + 60 * 11 + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.1, PEN, 3, cv2.LINE_AA)
    cv2.putText(img, "1", (WIDE[3] + 52, 240 + 60 * 11 + 26), cv2.FONT_HERSHEY_SIMPLEX, 1.0, PEN, 3, cv2.LINE_AA)
    page = straighten(img)
    edges, ink = forms.uprights(page), lines.clean_ink(page)
    apart = forms.boxes(page, edges, ink)
    last = max(r for r, c in apart if c == 4)                            # the last line of the table: only lines have weights
    below = lambda found: sorted(r for r, c in found if c == 3 and r > last)
    assert len(below(apart)) == 2
    whole = forms.boxes(page, edges, ink, below=(3, last))
    assert len(below(whole)) == 1 and {at for at in whole if at[0] <= last} == {at for at in apart if at[0] <= last}


def test_two_sums_below_each_other_stay_two():
    img = drawn()
    for k, text in enumerate(("313", "297")):
        cv2.putText(img, text, (WIDE[3] + 30, 240 + 60 * (11 + k) - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.95, PEN, 3, cv2.LINE_AA)
    page = straighten(img)
    edges, ink = forms.uprights(page), lines.clean_ink(page)
    last = max(r for r, c in forms.boxes(page, edges, ink) if c == 4)
    assert len([1 for r, c in forms.boxes(page, edges, ink, below=(3, last)) if c == 3 and r > last]) == 2


def test_a_carton_number_comes_before_a_count_that_nothing_proves():
    """2 January 2027: "1x11" was read as 1x1, 11 stood beside it, and carton 12 became 12 to 22: 11 cartons. It went into the ERP with Enter anyway."""
    assert forms._how_many(["12", "12"], {1}, [{1}], {11}, 11) == (1, False)
    assert forms._how_many(["12-22", "1222"], {1}, [{1}], {11}, 11) == (11, False)
    assert forms._how_many(["?"], {1}, [{1}], {11}, 11) == (11, False)   # nothing says which: as before, and it is asked


NAMES = [["CARTOONNO"], ["SIZE"], ["CARTOONXPCS"], ["TOTAL"], ["NETWT"], ["GROSSWT"]]


def test_weights_written_one_row_too_high_belong_to_the_line_beside_them():
    """2 January 2027: the total had been written over, so the right one and both weights stood in the empty row above. It counted as a carton, and every number behind it was wrong."""
    texts = {(9, c): some for c, some in enumerate(NAMES)}
    lines_ = {10: ("1-7", "36", "7X50", "350", "8.000", "9.000"), 12: ("", "", "", "432", "8.600", "9.600"), 13: ("8-16", "38", "9X48", "878", "", ""), 14: ("17", '"', "1X6", "6", "1.000", "1.700")}
    texts.update({(r, c): [t, t] for r, line in lines_.items() for c, t in enumerate(line) if t})
    assert forms._raised(texts, 9) == {12: 13}
    moved = forms._with_raised(texts, {12: 13})
    assert moved[13, 3] == ["432"] * 2 and moved[13, 5] == ["9.600"] * 2 and moved[13, 0] == ["8-16"] * 2 and not any(r == 12 for r, _ in moved)
    assert forms._raised({at: some for at, some in texts.items() if at[0] != 13}, 9) == {}                       # nobody waits for them
    assert forms._raised({**texts, (13, 4): ["8.600"] * 2}, 9) == {}                                             # the line has a weight of its own


def test_the_page_total_with_a_word_beside_it_is_no_carton():
    """2 January 2027: "1572 | packs", and the word was read as 10CR and 005."""
    rows = [("1", "36", "1X28", "28", "8.400", "9.400"), ("2", "36", "1X21", "21", "6.300", "7.300"), ("3", "38", "1X26", "26", "8.600", "9.600")]
    texts = {(10 + r, c): [t, t] for r, line in enumerate(rows) for c, t in enumerate(line)}
    at = lambda total: forms._by_its_names(forms.in_two({**texts, (15, 3): [total] * 2, (15, 4): ["10CR", "005"]}, 2, 6), 9, 4, 6).rows
    assert at("75") == [10, 11, 12]
    assert at("74") == [10, 11, 12, 15]                                  # another number: a person sees it


def test_children_sizes_get_a_stand_in_of_two_digits():
    """2 January 2027: 128/134 stands on 14 of 279 real lists, and no line with it could be read."""
    some = forms._for_children(["128/134", '"', "140/146", "176/182"])
    assert list(some) == sorted(some) or len(some) == 3
    assert some == {"128/134": "32/34", "140/146": "36/38", "176/182": "48/50"}
    for other in (["36/38", "40/42"], ["128/134", "36/38"], ['"'], [], ["128/132"], ["129/135"]):
        assert forms._for_children(other) == {}


def test_a_number_written_in_one_stroke_is_no_ring():
    """2 January 2027: the 28 of 128/134 and a wide 8 were wiped out, because they are closed and round like a ring around a carton number."""
    from packflow.reader.blank import _without_rings
    on = np.zeros((400, 2000), np.uint8)
    for k in range(6):
        cv2.putText(on, "1", (60 + 40 * k, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1, 3)
    plain = on.copy()
    cv2.ellipse(on, (200, 150), (34, 15), 0, 0, 360, 1, 5)
    cv2.ellipse(on, (200, 180), (34, 15), 0, 0, 360, 1, 5)               # a wide 8
    assert (_without_rings(on, PITCH, 1.35) == on).all()
    ring = plain.copy()
    cv2.ellipse(ring, (200, 200), (44, 34), 0, 0, 360, 1, 4)
    cv2.putText(ring, "7", (190, 216), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 1, 3)
    left = _without_rings(ring, PITCH, 1.35)
    assert not left[160:172, 190:210].any() and left[184:218, 186:214].any()


def test_a_check_mark_beside_the_table_is_no_part_of_the_weight():
    stats = np.array([[0, 0, 0, 0, 0], [800, 20, 30, 46, 300], [840, 22, 28, 44, 300], [875, 22, 28, 44, 300], [1010, 24, 14, 20, 60]])
    assert forms._without_the_tip([1, 2, 3, 4], stats, 1030.0) == [1, 2, 3]
    stats[4, 0] = 910                                                    # right behind the number: its last digit
    assert forms._without_the_tip([1, 2, 3, 4], stats, 930.0) == [1, 2, 3, 4]


@pytest.mark.parametrize("text, pair", [("0307", (3, 7)), ("0101", (1, 1)), ("03-07", (3, 7)), ("0911", (9, 11)), ("307", (307, 307)), ("0703", None)])
def test_carton_numbers_with_a_zero_in_front_and_without_their_dash(text, pair):
    assert forms._pair_in(text, 50, 50) == (pair or forms.numbers_in(text))


def test_a_total_written_wide_is_not_cut_short():
    """2 January 2027, made-up pages: 1056 with wide gaps was read as 10, as if 56 were a word behind it."""
    def written(*at):
        crop = np.full((60, 420), 255, np.uint8)
        for x, sign in at:
            cv2.putText(crop, sign, (x, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 0, 3)
        return crop
    wide = written((8, "4"), (48, "0"), (90, "5"), (133, "6"))
    assert forms._number_alone(wide) is wide
    word = written((8, "4"), (34, "0"), (60, "5"), (86, "6"), (180, "P"), (210, "S"))
    assert forms._number_alone(word).shape[1] < 150


def test_the_weights_settle_a_box_size_that_was_not_clear():
    def box(written, bare, looks=(), doubts=()):
        rows = [Row(i + 1, i + 1, "40", 1, 20, 20, 5000 + b, 5000, [*doubts] if i == 0 else []) for i, b in enumerate(bare)]
        return forms._box_by_its_weights(Sheet("T10-ABC-DEMO-100", "100000777", "100200", "BLUE", "SEA", None, rows, ["box size"], box=written), looks)
    both, pair = [1000, 1000, 700, 1000], "40x30x40, 40x30x20"
    assert box("40x30x70, 40x30x40", both) == pair and box("40x30x52, 40x30x40", both) == pair and box(pair, both) == pair
    assert box("60x30x40, 60x30x20", [1200, 900, 1200, 1200]) == "60x30x40, 60x30x20"
    assert box("60x30x40, 60x30x20", [1200, 900, 1200, 1200, 1000]) == "60x30x40, 60x30x20"          # one line with another weight is asked by itself
    assert box("40x40x40, 40x30x20", both) == "" and box("40x40x20, 40x30x40", both) == ""            # there are such boxes
    assert box("40x30x30, 40x30x40", both) == "" and box("60x30x44, 60x30x20", [1200, 900, 1200, 1200]) == ""
    assert box("40x30x70, 40x30x40", [1000, 1000, 1000]) == ""                                        # no small carton: which one is it?
    assert box("40x30x70, 40x30x40", [1000, 1000, 700, 1200]) == ""                                   # a weight of another pair
    assert box("40x30x70, 40x30x40", both, doubts=["gross weight"]) == pair and box("40x30x70, 40x30x40", [1000, 700]) == ""
    assert box("40x30x40", both, [["40x30x40"] * 4, ["0x30x20", "OX30X20", "0x30x20", ""]]) == pair and box("40x30x40", both, [["40x30x40"] * 4]) == ""
    assert box("10x30x11", [1000, 1000, 1000], [["/10x30x111", "40x30x40", "10x30x11"]]) == "40x30x40" and box("10x30x11", [1000, 1000, 1000], [["10x30x11"]]) == ""


def test_a_written_one_is_no_rest_of_a_printed_line():
    """"16" cartons were read as 6: the 1 was thrown away like what is left of the lines around a box (2 January 2027)."""
    dark = np.zeros((400, 600), np.uint8)
    dark[150:205, 300:305] = 255                                        # the 1
    dark[40:380, 500:505] = 255                                         # a printed line through several rows
    stats = np.array([[0, 0, 600, 400, 1], [300, 150, 5, 55, 250], [320, 152, 30, 50, 500], [500, 150, 5, 55, 250], [460, 152, 30, 50, 500], [100, 150, 5, 55, 250]])
    good, middle = np.array([False, True, True, True, True, True]), np.array([0, 177, 177, 177, 177, 177])
    assert forms._a_one(stats, good, middle, 1, dark) and not forms._a_one(stats, good, middle, 3, dark)
    assert not forms._a_one(stats, good, middle, 5, dark)               # nothing stands beside it
