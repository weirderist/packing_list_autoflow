"""What the first offices sent on 26 Dec 2026: headings in two columns, braces, missing carton numbers, the word TOTAL far away. All values are made up."""
from dataclasses import replace

import cv2
import pytest

from packflow.checks import FROM_LIST, check
from packflow.reader import parse as P
from packflow.reader.join import _colour_words, join
from packflow.reader.lines import find_all
from packflow.reader.parse import Written, parse
from packflow.reader.prepare import straighten
from tests.test_reader_decode import ROWS, TOTAL, fields, read
from tests.test_reader_join import TEXTS
from tests.test_reader_prepare import PEN, page

STYLE = "T10S10-ABC-DEMO-100"


def head(*lines, sure=0.95):
    return parse([Written("header", t, (sure,) * len(t)) for t in lines] + [Written(kind, t, (0.95,) * len(t)) for kind, t in TEXTS[5:]])


# --- the table

def test_a_last_number_that_goes_back_is_counted_on_and_asked():
    """74 and then 70 for 75: the line was read as nothing at all."""
    seen = read([*ROWS[:-1], "7-48/50-1x27-27-10.000 9.000"])
    sheet = join([seen, seen])
    assert fields(sheet.rows[-1]) == (10, 10, "48/50", 1, 27, 27, 10000, 9000) and sheet.rows[-1].doubts == ["carton numbers"]
    assert not any(r.doubts for r in sheet.rows[:-1])


def test_a_line_whose_number_cannot_be_read_is_counted_on_and_asked():
    seen = read([*ROWS[:3], '-"-1x15-15-5.100 4.400', *ROWS[4:]])
    row = join([seen, seen]).rows[3]
    assert fields(row) == (8, 8, "40/42", 1, 15, 15, 5100, 4400) and "carton numbers" in row.doubts


def turned(row):
    front, _, weights = row.rpartition("-")
    return f"{front}-{' '.join(reversed(weights.split()))}"


@pytest.mark.parametrize("k", [1, 3, 5])
def test_net_and_gross_are_never_turned_round(k):
    """26 Dec: "7.200 8.200" was shown as gross 8.200 and net 7.200, a person clicked "This is right", and it stood in the ERP. The paper meant net 6.200."""
    was = read(ROWS).sheet.rows[k]
    seen = read([*ROWS[:k], turned(ROWS[k]), *ROWS[k + 1:]])
    sheet = join([seen, seen])
    row = sheet.rows[k]
    assert (row.gross, row.net) == (was.net, 0) and {"gross weight", "net weight"} <= {*row.doubts} and [p.row for p in check(sheet)] == [k]
    assert all((r.gross, r.net) == (w.gross, w.net) and not r.doubts for i, (r, w) in enumerate(zip(sheet.rows, read(ROWS).sheet.rows)) if i != k)


def test_a_page_that_writes_net_first_is_read_as_it_is():
    seen = read([turned(r) for r in ROWS])
    sheet = join([seen, seen])
    assert [(r.gross, r.net) for r in sheet.rows] == [(r.gross, r.net) for r in read(ROWS).sheet.rows] and check(sheet) == []


def test_a_clear_table_is_not_touched():
    seen = read()
    assert all(not ink.assumed for ink in seen.ink) and check(join([seen, seen])) == []


@pytest.mark.parametrize("text, number", [("130 PACK", 130), ("130 P900", 130), ("130", 130)])
def test_a_word_behind_the_total(text, number):
    got = parse([Written(kind, t, (0.95,) * len(t)) for kind, t in [*TEXTS[:-1], ("total", text)]])
    assert got.sheet.total == number


@pytest.mark.parametrize("text, beside", [("TOTAL =", True), ("10 1x1-", True), ("LOLRL", True), ("10T0O", True), (".", True), ("5", True), ("476", False), ("2060", False), ("130 SEA", False), ("48", False)])
def test_the_word_total_and_scribbles_beside_the_number(text, beside):
    assert P.beside_the_total(text) is beside


# --- the heading

def test_an_order_whose_label_looks_like_the_article():
    got = head(f"STYLE: {STYLE}", "AR.NO: 990000001", "ART: 100200", "COL: BLUE", "SHIP: SEA").sheet
    assert (got.order, got.article) == ("990000001", "100200") and "order number" in got.doubts


def test_nine_digits_are_the_order_however_its_label_is_read():
    text = "LO NO: 990000001"
    page_ = [Written("header", t, (0.95,) * len(t)) for t in (f"STYLE: {STYLE}", "ART: 100200", "COL: BLUE", "SHIP: SEA")]
    got = parse([*page_, Written("header", text, (0.2,) * 6 + (0.95,) * 10), *(Written(kind, t, (0.95,) * len(t)) for kind, t in TEXTS[5:])])
    assert got.sheet.order == "990000001" and got.head["order"] > 0.9


def test_the_no_behind_a_badly_read_label_is_no_part_of_the_number():
    assert head(f"STYLE: {STYLE}", "ORDO NO-100010", "ART: 100200").sheet.order == "100010"


def test_the_same_boxes_in_four_looks_of_each_reader():
    lines = (f"STYLE: {STYLE}", "ORDER: 990000001", "ART: 100200", "COL: BLUE", "SHIP: SEA")
    weak = head(*lines, "BOX: 40x30x40 140x30x20", sure=0.6)
    assert "box size" not in join([weak] * 8).doubts and "box size" in join([weak] * 6).doubts
    assert "box size" in join([weak] * 8 + [head(*lines, "BOX: 60x30x40, 60x30x20", sure=0.6)] * 2).doubts


@pytest.mark.parametrize("text", ["BOX: 40x30x40 140x30x20", "3000:4Ox30:40,40x30x 20", "300 O40x3040 40x30x20"])
def test_both_usual_boxes_are_known_by_their_digits(text):
    sheet = join([head(f"STYLE: {STYLE}", "ORDER: 990000001", "ART: 100200", "COL: BLUE", "SHIP: SEA", t) for t in (text, "BOX: 40x30x40, 40x30x20")])
    assert sheet.box == "40x30x40, 40x30x20" and "box size" not in sheet.doubts


def test_boxes_that_each_reader_saw_with_a_wrong_digit_are_asked():
    sheet = join([head(f"STYLE: {STYLE}", "ORDER: 990000001", "ART: 100200", "COL: BLUE", "SHIP: SEA", "BOD0:- 40x30 x 40 , 402x30x20")] * 2)
    assert {"heading", "box size"} & {*sheet.doubts}


def test_an_unusual_box_is_never_taken_for_a_usual_one():
    for text in ("BOX: 60x30x40, 60x30x20", "BOX: 60:30x40 60x3020", "BOX: 40x30x40, 60x30x40"):
        assert P.usual_boxes([Written("header", text, ())]) == []


def test_sea_with_a_dot_that_was_read_as_a_letter():
    assert head("SHIP : SEAA").sheet.ship == "SEA" and head("SHIP: IAIR").sheet.ship == "AIR"
    for text in ("SHIP: SEAR", "SHIP: AIRS", "SHIP: XSEA", "SHIP: SEASON"):
        assert head(text).sheet.ship == ""


@pytest.mark.parametrize("seen, known", [("LOLUE", "BLUE"), ("LBLUE", "BLUE"), ("BLOCI", "BLACK"), ("OFF WHITF", "OFF WHITE"), ("NAVY", "NAVY"), ("XQZTRW", "XQZTRW")])
def test_unclear_letters_of_a_colour(seen, known):
    assert _colour_words(seen)[0] == known


def test_a_colour_that_nobody_saw_clearly_is_shown_as_the_word_it_is_nearest_to():
    """The doubt stays: with several colours in the ERP a person says yes."""
    lines = (f"STYLE: {STYLE}", "ORDER: 990000001", "ART: 100200", "SHIP: SEA")
    sheet = join([head(*lines, "COL: LOLUE", sure=0.5), head(*lines, "COL: BLVEX", sure=0.5)])
    assert sheet.colour == "BLUE" and "colour" in sheet.doubts


# --- with the ERP's list of orders

def looks(order, style=STYLE, style_seen=STYLE, sure=0.95):
    one = head(f"STYLE: {style_seen}", f"ORDER: {order}", "ART: 100200", "COL: BLUE", "SHIP: SEA", "BOX: 40x30x40, 40x30x20", sure=sure)
    return join([one] * 4, orders={order: [style], "100030": ["OTHER-STYLE-1"]})


def test_a_short_number_with_exactly_its_style_in_the_list_is_clear():
    assert "order number" not in looks("100010").doubts
    assert "order number" in looks("100010", style="T10S10-ABC-DEMO-101").doubts             # the style of a neighbour: another real order
    assert "order number" in looks("100010", sure=0.4).doubts


def test_a_style_with_slips_is_shown_as_the_erp_spells_it():
    sheet = join([head("STYLE: T1OS1O-A8C-DEM0-1OO", "ORDER: 990000001")] * 2, orders={"990000001": ["BUYER-" + STYLE]})
    assert sheet.style == STYLE and FROM_LIST not in sheet.doubts


def test_a_style_that_cannot_be_read_comes_from_the_list_and_the_erp_part_must_prove_it():
    lines = ("ORDER: 990000001", "ART: 100200", "COL: BLUE", "SHIP: SEA", "BOX: 40x30x40, 40x30x20")
    seen = [head(f"STYLE: {s}", *lines) for s in ("XX-GGG-777-Q", "8-HHHH-12-WW")]
    sheet = join(seen, orders={"990000001": ["BUYER-" + STYLE]})
    assert sheet.style == STYLE and FROM_LIST in sheet.doubts
    clear = join(seen[:1] * 2, orders={"990000001": [STYLE]})             # both saw the same other style: the order number may be wrong, so it stays and the ERP part stops
    assert clear.style == "XX-GGG-777-Q" and FROM_LIST not in clear.doubts


# --- the sizes of children

SMALL = ['01-01 5 01x40 40 8.9 9.9', '02-02 " 01x17 17 3.8 4.5', "03-06 6 04x38 152 8.9 9.9", "07-11 7 05x35 175 8.8 9.8", '12-12 " 01x32 32 8.0 9.0', "13-14 8 02x30 60 8.0 9.0", "15-16 10 02x27 54 8.0 9.0",
         '17-17 " 01x07 07 2.0 2.7', "18-18 12 01x28 28 8.8 9.8"]


def test_small_sizes_behind_carton_numbers_of_two_digits():
    seen = read(SMALL, total="565")
    sheet = join([seen, seen])
    assert [(r.first, r.last, r.size, r.cartons, r.pieces) for r in sheet.rows] == [(1, 1, "5", 1, 40), (2, 2, "5", 1, 17), (3, 6, "6", 4, 38), (7, 11, "7", 5, 35), (12, 12, "7", 1, 32), (13, 14, "8", 2, 30),
                                                                                  (15, 16, "10", 2, 27), (17, 17, "10", 1, 7), (18, 18, "12", 1, 28)]
    assert check(sheet) == [] and sheet.total == 565


@pytest.mark.parametrize("line, text, size", [(3, "07-117 05x35 175 8.8 9.8", "7"), (5, "13-148 02x30 60 8.0 9.0", "8"), (6, "15-16 60 02x27 54 8.0 9.0", "10")])
def test_a_small_size_that_runs_into_the_carton_numbers(line, text, size):
    seen = read([*SMALL[:line], text, *SMALL[line + 1:]], total="565")
    assert [r.size for r in join([seen, seen]).rows][line] == size and [r.last for r in seen.sheet.rows] == [1, 2, 6, 11, 12, 14, 16, 17, 18]


def test_one_reader_may_lose_a_sign_of_the_carton_number_before_a_small_size():
    """"13-14 8" read as "13-48" by one of them: the 8 at the end is there all the same. When both lose one, or the size itself may be lost, a person is asked."""
    seen = lambda text: read([*SMALL[:5], text, *SMALL[6:]], total="565")
    whole, lost, bare = seen(SMALL[5]), seen("13-48 02x30 60 8.0 9.0"), seen("13-14 02x30 60 8.0 9.0")
    size = lambda *pages: (lambda r: (r.size, "size" in r.doubts))(join(list(pages)).rows[5])
    assert size(whole, lost) == size(lost, whole) == ("8", False)
    assert size(lost, lost)[1] and size(whole, bare)[1]


def test_cartons_that_do_not_fit_their_number_are_asked():
    """The paper says 03-06 and 06x38: nobody but a person can know what is right."""
    seen = read([*SMALL[:2], "03-06 6 06x38 228 8.9 9.9", *SMALL[3:]], total="641")
    sheet = join([seen, seen])
    assert [r.first for r in sheet.rows] == [1, 2, 3, 7, 12, 13, 15, 17, 18] and any(p.row == 2 for p in check(sheet))


def test_no_other_page_is_read_so():
    from packflow.reader.decode import small_sizes
    lines = lambda rows: [Written("carton", t, ()) for t in rows]
    assert small_sizes(lines(ROWS)) == {} and small_sizes(lines([r.replace("36/38", "36").replace("40/42", "40") for r in ROWS])) == {}
    assert len(small_sizes(lines(SMALL))) == len(SMALL) and small_sizes(lines([f"{i:02}-{i:02} 3{i} 01x2{i} 2{i} 8.0 9.0" for i in range(1, 9)])) == {}


# --- below the table

def test_the_number_of_cartons_beside_the_number_of_pieces():
    """18 and 422 below the table: two page totals that did not agree, so it was asked."""
    from packflow.reader.stages import cartons_below
    kinds = ["carton", "total", "total"]
    page_ = [parse([Written(kind, t, (0.95,) * len(t)) for kind, t in TEXTS])] * 2                  # its last carton is 5
    lines = lambda a, b, c="130": [[None, Written("total", a), Written("total", x)] for x in (b, c)]
    assert cartons_below(kinds, lines("5", "130"), page_) == [1] and cartons_below(kinds, lines("6", "130"), page_) == []
    assert cartons_below(kinds, lines("5", "5", "5"), page_) == [] and cartons_below(kinds[:2], [[None, Written("total", "5")]] * 2, page_) == []


# --- where the lines are

def heading(right=()):
    img = page()
    img[:275, 90:860] = 225
    for x, texts in ((130, ("Style:   AB12-TEST", "Order:   990000001", "Colour:   Green")), (800, right)):
        for i, text in enumerate(texts):
            cv2.putText(img, text, (x, 80 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, PEN, 4, cv2.LINE_AA)
    return sorted(l.box[:3:2] for l in find_all(straighten(img)) if l.kind == "header")


def test_a_heading_in_two_columns_becomes_lines_of_their_own():
    plain, both, one = heading(), heading(("Mode: SEA", "Season: 1", "Art: 100200")), heading(("Mode: SEA",))
    assert len(plain) == 3 and len(both) == 6 and max(w for _, w in both) <= max(w for _, w in plain) + 20
    assert len(one) == 3                                                 # one thing far to the right is no column


def test_a_brace_behind_the_totals_and_the_sum_beside_it_are_left_out():
    img = page()
    clean = [l.crop.shape for l in find_all(straighten(img)) if l.kind == "carton"]
    for top in (380, 520, 660):                                          # behind the weights, over two lines each
        cv2.ellipse(img, (1020, top + 55), (22, 58), 0, -80, 80, PEN, 4, cv2.LINE_AA)
        cv2.putText(img, "132", (1062, top + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.9, PEN, 3, cv2.LINE_AA)
    got = [l for l in find_all(straighten(img)) if l.kind == "carton"]
    assert len(got) == len(clean) and all(abs(l.crop.shape[1] - shape[1]) < 40 for l, shape in zip(got, clean))
