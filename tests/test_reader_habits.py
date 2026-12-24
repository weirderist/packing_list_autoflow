"""The makers mix the format they were given with their own habits. Each habit is understood or asked about, and never read wrongly.
All pages are made up; tools/measure_formats.py runs the same habits on thousands of pages."""
import random
import re

import pytest

from packflow.checks import check
from packflow.reader import decode as D
from packflow.reader.join import join
from packflow.reader.parse import Written, _counted, is_columns, parts, settle
from packflow.sheet import Row
from tools import measure_formats as F

HEADER = ["STYLE NO : T10S54-ABC-ROSE-551", "ORDER NO : 123456700", "COLOUR : BLUE", "AR NO : 100200", "SHIP : SEA", "BOX : 40x30x40 , 40x30x20"]
ROWS = ["1-4 - 36/38 - 4x30 = 120 = 9.400 - 8.400", "5 - 36/38 - 1x12 = 12 = 4.100 - 3.400", "6-10 - 40/42 - 5x30 = 150 = 9.700 - 8.700",
        "11 - 40/42 - 1x9 = 9 = 3.300 - 2.600", "12-14 - 44/46 - 3x28 = 84 = 9.400 - 8.400", "15 - 44/46 - 1x16 = 16 = 5.500 - 4.800"]
TOTAL = [("total", "TOTAL = 391")]


def read(header=HEADER, rows=ROWS, below=TOTAL):
    lines = [("header", t) for t in header] + [("carton", t) for t in rows] + list(below)
    page = D.decode_page([Written(k, t, (1.0,) * len(t)) for k, t in lines], [F.table(t) for _, t in lines])
    return join([page, page])


def with_header(**new):
    """HEADER with some of its lines written in another way; None leaves one out."""
    names = ("style", "order", "colour", "article", "ship", "box")
    return [t for name, old in zip(names, HEADER) if (t := new.get(name, old)) is not None]


def test_the_format_itself():
    sheet = read()
    assert check(sheet) == [] and sheet.doubts == [] and sheet.box == "40x30x40, 40x30x20" and sheet.ship == "SEA" and sheet.total == 391


@pytest.mark.parametrize("name", [h for h in F.HABITS if h not in F.MAY_ASK])
def test_every_habit_is_understood(name):
    rng = random.Random(sum(map(ord, name)))
    found = [F.run((name,), rng)[:2] for _ in range(3)]
    assert [got for got, _ in found] == ["right"] * 3, found


@pytest.mark.parametrize("name", sorted(F.MAY_ASK))
def test_what_cannot_be_known_is_asked(name):
    rng = random.Random(5)
    assert not [got for got in (F.run((name,), rng)[0] for _ in range(4)) if got.startswith("WRONG")]


# --- the top

def test_two_entries_in_one_line():
    sheet = read(with_header(colour="COLOUR : BLUE  AR NO : 100200", article=None))
    assert (sheet.colour, sheet.article) == ("BLUE", "100200") and check(sheet) == []
    sheet = read(with_header(style="STYLE NO : T10S54-ABC-ROSE-551 ORDER NO 123456700", order=None))
    assert (sheet.style, sheet.order) == ("T10S54-ABC-ROSE-551", "123456700")


def test_a_colour_with_something_else_behind_it_is_in_doubt():
    """The label in the middle could not be read, so the line cannot be cut."""
    assert "colour" in read(with_header(colour="COLOUR : BLUE  XQ WZ : 100200", article=None)).doubts


def test_a_colour_may_have_words_that_look_like_labels():
    for colour in ("SEA GREEN", "ART WHITE", "BOX BLUE", "ORDER RED"):
        assert parts(f"COLOUR : {colour}") == ((0, len(f"COLOUR : {colour}")),)
        assert read(with_header(colour=f"COLOUR : {colour}")).colour == colour


def test_the_article_number_read_as_ono_is_not_a_second_order_number():
    """The reader takes A NO for ONO now and then."""
    sheet = read(with_header(article="ONO:100200"))
    assert sheet.order == "123456700" and "order number" not in sheet.doubts


def test_a_style_whose_label_cannot_be_read():
    """It is taken with a doubt: the ERP step compares it with the style of the order."""
    for line in ("9STLN:T10S54-A9C-ROSE-551", "SFILE NQ T1OS54-ABC-RO5E-551", "T10554.ABC.ROSE.551"):
        sheet = read(with_header(style=line))
        assert "style" in sheet.doubts and "heading" not in sheet.doubts and sheet.style.endswith("551") and check(sheet) == []


@pytest.mark.parametrize("line", ["PAGE 2 OF 3 ORDER 12345", "CARTON 12 AND CARTON 13 ARE EMPTY 100", "RQX : 60.40.40 AND 40.30.20", "SEND 100 PCS BY AIR 200 BY SEA", "NOT TO SHIP BEFORE 25"])
def test_a_remark_is_never_taken_for_the_style(line):
    assert check(read(with_header(style=line)))


def test_two_boxes_on_two_lines_and_three_boxes():
    assert read(HEADER[:5] + ["BOX : 40x30x40", "40x30x20"]).box == "40x30x40, 40x30x20"
    assert "box size" in read(HEADER[:5] + ["BOX : 40x30x40", "40x30x20", "60x40x40"]).doubts


def test_a_box_size_whose_label_cannot_be_read():
    sheet = read(HEADER[:5] + ["RQX : 40X30X40 , 40X30X20"])
    assert sheet.box == "40x30x40, 40x30x20" and sheet.article == "100200" and check(sheet) == []


def test_sea_and_air_on_one_page():
    assert "ship mode" in read(below=[*TOTAL, ("note", "AIR")]).doubts


# --- below the table

@pytest.mark.parametrize("text, kind, n", [("TOTAL = 391", "pieces", 391), ("T0TAL PCS-391", "pieces", 391), ("391 PCS", "pieces", 391), ("391", "pieces", 391), ("GRAND TOTAL : 1,391", "pieces", 1391),
                                           ("TOTAL CARTONS = 15", "cartons", 15), ("15 CTNS", "cartons", 15), ("NO OF CTN 15", "cartons", 15), ("TOTL 391", "pieces", 391),
                                           ("TOTAL S91", "", None), ("NO 391", "", None), ("PAGE 2", "", None), ("TOTAL", "", None), ("391 CTN 15 PCS", "", None)])
def test_the_words_around_the_page_total(text, kind, n):
    assert _counted(text) == (kind, n)


def test_a_digit_of_the_total_read_as_a_letter_is_not_dropped():
    """TOTAL S91 is 591 or 391, and never 91."""
    assert read(below=[("total", "TOTAL S91")]).total is None


def test_a_total_of_ones_and_zeros_is_not_a_line_of_column_names():
    rows = ["1 - 36/38 - 1x101 = 101 = 9.400 - 8.400", "2 - 36/38 - 1x10 = 10 = 1.500 - 0.800"]
    assert read(rows=rows, below=[("total", "TOTAL PCS = 111")]).total == 111


def test_the_number_of_cartons_is_compared():
    assert check(read(below=[*TOTAL, ("total", "TOTAL CARTONS = 15")])) == []
    assert "number of cartons" in read(below=[*TOTAL, ("total", "TOTAL CARTONS = 16")]).doubts


def test_a_correction_as_the_format_asks():
    wrong = [*ROWS[:1], "5 - 36/38 - 1x12 = 12 = 4.400 - 3.700", *ROWS[2:]]
    for below in ([("note", "CORRECTIONS"), ("carton", ROWS[1])], [("carton", f"CORRECTION : {ROWS[1]}")]):
        sheet = read(rows=wrong, below=[*TOTAL, *below])
        assert check(sheet) == [] and sheet.rows[1] == Row(5, 5, "36/38", 1, 12, 12, 4100, 3400)


def test_a_correction_of_a_line_that_is_crossed_out():
    for line in ("## - ## - ##", "5 - 36/3 - 1x1"):
        text = line.replace("#", "/")
        sheet = read(rows=[ROWS[0], text, *ROWS[2:]], below=[*TOTAL, ("note", "CORRECTIONS"), ("carton", ROWS[1])])
        assert check(sheet) == [] and sheet.rows[1].net == 3400


@pytest.mark.parametrize("line, why", [("7 - 40/42 - 1x12 = 12 = 4.100 - 3.400", "no line has carton 7"), ("5 - 36/38 - 1x13 = 13 = 4.100 - 3.400", "the page total was not corrected"),
                                       ("5 - 36/38 - 1x12 = 13 = 4.100 - 3.400", "it does not add up"), ('5 - " - 1x12 = 12 = 4.100 - 3.400', "a ditto mark has nothing above it"),
                                       ("11 - 36/38 - 1x12 = 12 = 4.100 - 3.400", "the sizes would fall")])
def test_a_correction_that_does_not_fit_is_asked(line, why):
    assert check(read(below=[*TOTAL, ("note", "CORRECTIONS"), ("carton", line)])), why


def test_the_word_corrections_without_a_line_is_asked():
    assert "corrections" in " ".join(read(below=[*TOTAL, ("note", "CORRECTIONS")]).doubts)


def test_a_correction_that_makes_a_line_the_same_as_its_neighbour():
    """Two equal lines would have been written as one, so this was meant for the other line."""
    rows = [*ROWS[:1], "5 - 36/38 - 1x30 = 30 = 9.700 - 8.700", "6 - 40/42 - 1x30 = 30 = 9.800 - 8.800"]
    sheet = read(rows=rows, below=[("total", "TOTAL = 180"), ("note", "CORRECTIONS"), ("carton", "5 - 40/42 - 1x30 = 30 = 9.800 - 8.800")])
    assert check(sheet)


def test_ditto_marks_below_a_line_whose_size_was_corrected():
    rows = [ROWS[0].replace("36/38", "32/34"), '5 - " - 1x12 = 12 = 4.100 - 3.400', *ROWS[2:]]
    sheet = read(rows=rows, below=[*TOTAL, ("note", "CORRECTIONS"), ("carton", ROWS[0])])
    assert "size" in sheet.rows[1].doubts


def test_a_line_written_again_without_a_word():
    """It counts when the page is only right with it. When both ways are right nobody can know."""
    again = [*TOTAL, ("carton", ROWS[1])]
    sheet = read(rows=[ROWS[0], ROWS[1].replace("1x12 = 12", "1x15 = 15"), *ROWS[2:]], below=again)
    assert check(sheet) == [] and sheet.rows[1].pieces == 12
    assert check(read(below=again)) == []                                                               # the same line twice
    assert check(read(rows=[ROWS[0], ROWS[1].replace("4.100 - 3.400", "4.400 - 3.700"), *ROWS[2:]], below=again))


# --- the table

def test_single_cartons_without_a_line_total():
    rows = [re.sub(r"(- 1x\d+) = \d+", r"\1", t) for t in ROWS]
    sheet = read(rows=rows)
    assert check(sheet) == [] and [r.total for r in sheet.rows] == [120, 12, 150, 9, 84, 16]


def test_one_missing_line_total_is_a_lost_number():
    rows = [ROWS[0], "5 - 36/38 - 1x12 = 4.100 - 3.400", *ROWS[2:]]
    assert check(read(rows=rows))


def test_the_size_before_the_carton_numbers():
    """One of the 81 real sheets is written like this from the first line to the last."""
    rows = ["36/38 - 1 - 3 - 3x15 = 45 = 7.700 8.700", '" 4 - 1x13 = 13 = 6.700 7.700', "40/42 5-12 8x15 = 120 = 8.200 9.200", '" - 13 1x12 = 12 = 6.600 - 7.600', "44/46 14 TO 22-9x14=126=8.000-9.000"]
    sheet = read(rows=rows, below=[("total", "TOTAL = 316")])
    assert check(sheet) == [] and [(r.first, r.last, r.size) for r in sheet.rows] == [(1, 3, "36/38"), (4, 4, "36/38"), (5, 12, "40/42"), (13, 13, "40/42"), (14, 22, "44/46")]


def test_one_line_with_the_size_first_among_others_is_not_trusted():
    """Carton 36 of size 38, or size 36 in carton 38? One hand writes one order."""
    assert check(read(rows=[ROWS[0], "36/38 - 5 - 1x12 = 12 = 4.100 - 3.400", *ROWS[2:]]))


def test_a_mark_in_the_margin_before_the_carton_number():
    for mark in ("3 ", "x", "7"):
        sheet = read(rows=[*ROWS[:2], mark + ROWS[2], *ROWS[3:]])
        assert [(r.first, r.last) for r in sheet.rows] == [(1, 4), (5, 5), (6, 10), (11, 11), (12, 14), (15, 15)] and check(sheet) == [], mark


def test_units_beside_the_numbers():
    rows = [re.sub(r"(\d\.\d00)", r"\1 KG", t) for t in ROWS]
    assert check(read(rows=rows)) == [] and check(read(rows=[t.replace(" = ", " PCS = ", 1) for t in ROWS])) == []


def test_a_slip_of_300_g_turns_the_small_box_into_the_full_one():
    """Every sum fits, but no full carton is lighter than a small one."""
    rows = [*ROWS[:3], "11 - 40/42 - 1x15 = 15 = 5.300 - 4.300", *ROWS[4:5], "15 - 44/46 - 1x16 = 16 = 5.500 - 4.800"]
    problems = check(read(rows=rows, below=[("total", "TOTAL = 397")]))
    assert [(p.code, p.row) for p in problems] == [("piece_weight", 3)] and "a small carton on this page is heavier" in problems[0].text


def test_settling_twice_changes_nothing():
    lines = [Written(k, t, (1.0,) * len(t)) for k, t in [("carton", "BOX : 40x30x40"), ("carton", "CARTON NO SIZE PCS TOTAL GROSS NET"), ("carton", ROWS[0]), ("note", "TOTAL = 391"),
                                                         ("total", "TOTAL CTN 15"), ("note", "BY SEA"), ("note", "CORRECTIONS"), ("carton", "CORRECTION : " + ROWS[1]), ("carton", ROWS[1])]]
    once = settle(lines)
    assert [w.kind for w in once] == ["header", "note", "carton", "total", "count", "ship", "word", "correction", "correction"] and settle(once) == once


@pytest.mark.parametrize("text, names", [
    ("Carton no. Size Cartons x pieces Total Gross kg Net kg", True), ("CTN NO SIZE QTY TOTAL G.W N.W", True), ("SIZE: QTY : PCS . BOX G.W/N.W", True),
    ("CARTON NO:SEECORTONSXPLECESTOTALGNO55KG NETKG", True), ("CARTOU NO- SIZE CAUTOUS x PIECESTOTAL GROSSKS NETKS", True), ("CARTONS GROSS NET", True),
    ("BOX : 40x30x40 , 40x30x20", False), ("CARTON SIZE : 604040", False), ("BOX SIZE NO : SMALL", False), ("NO OF CARTONS : 15", False), ("TOTAL CARTONS 15 PCS 391", False),
    ("COLOUR : NAVY BLUE", False), ("STYLE NO : T10S54-ABC-ROSE-551", False), ("ORDER NO : 123456700", False), ("1-4 - 36/38 - 4X30 = 120 = 9.400 - 8.400", False),
    ("GROSS 9.400 NET 8.400 SIZE 44 TOTAL 12", False), ("", False)])
def test_names_of_columns_are_told_from_everything_with_a_value(text, names):
    assert is_columns(text) == names
