"""From the text of the lines to a Sheet. All values are made up."""
from __future__ import annotations

import random

import re

import pytest

from packflow.checks import check
from packflow.reader.parse import Written, parse, parse_line
from packflow.sheet import Row, Sheet

HEADER = ["STYLE NO: T10S10-ABC-DEMO-100", "ORDER NO: 990000001", "COLOUR: BLUE-WHITE", "AR.NO: 100200", "SHIP: SEA"]


def page(cartons, total="", header=HEADER, after=()):
    lines = [Written("header", t) for t in header] + [Written("carton", t) for t in cartons]
    return parse(lines + ([Written("total", total)] if total else []) + [Written("total", t) for t in after]).sheet


def fields(row):
    return row.first, row.last, row.size, row.cartons, row.pieces, row.total, row.gross, row.net


@pytest.mark.parametrize("text", [
    "1-4-36/38-4X30-120-9.400-8.400", "1 TO 4-36/38-4X30-120-9.400 8.400", "1T04-36/38-4X30-120-9.400 8.400", "1T4 36/38 4X30=120=9.400-8.400",
    "1+4-36/38-4X30=120=9.400-8.400", "1,4-36/38-4X30=120=8.400-9.400", "1 4-36/38-4X30-120=8.400-9.40", "1-4 36/38-4X30-120=8.400-9.4",
    "14-36/38-4X30-120=8.400-9.400", "1-4-3638-4X30=120=8.400-9.400", "1-4-36138-4X30=120=8.400-9.400", "1-4-36 38-4X030=0120=8.400-9.400",
    "1-4-36/38-4X30=120=8400-9400", "1-4-36/38-4X30=120=8.400-9400", "1-4-36/38-4X30=120=8-400-9-400", "1-4-36/38-4X30=120=8 400 9 400",
    "1-4-36/38-4X30=120=84-94", "1-4-36/38-4X30=120 8.400 9.400", "1-4-36/384X30=120=8.4009.400", "1-4-36/38-4X30-12O=8.4OO-9.4OO",
    "X 1-4-36/38-4X30-120-9.400-8.400", "1-4 (X)-36/38-4X30-120-9.400-8.400", "1-4-36/38-4X30-120-9.400-8.400 X", "1-4-36/38-4X30-120-9.400-8.400 2",
    "1-4-36/38-4x30-120-9,400-8:400", "1-4-36/38-4X30-1 20-9.400-8.400",
    "1-4-36/38-4X30=120=8.400-940", "1-4-36/38-4X30=120=840 94O0"])
def test_every_spelling_gives_the_same_line(text):
    row, _ = parse_line(text)
    assert fields(row) == (1, 4, "36/38", 4, 30, 120, 9400, 8400) and not row.doubts


@pytest.mark.parametrize("text", ['5-"-1X08-08=3.200-2.500', "5 11-1X8=8=2.500 3.200", '5 " 1X8 8 25 32', "5-U-N8-8=2.500-3.200", '5-"-NX8-8-3.200-2.500'])
def test_ditto_marks_and_joined_1x(text):
    row, _ = parse_line(text, above="36/38", expected=5)
    assert fields(row) == (5, 5, "36/38", 1, 8, 8, 3200, 2500) and not row.doubts


def test_a_missing_dash_before_eleven_is_not_a_ditto_mark():
    assert fields(parse_line("8 11-42-4X60=240=9.500-10.500", "40")[0]) == (8, 11, "42", 4, 60, 240, 10500, 9500)
    assert fields(parse_line("8 11-1X60=60=9.500-10.500", "40")[0]) == (8, 8, "40", 1, 60, 60, 10500, 9500)


@pytest.mark.parametrize("text, doubt", [
    ("", "line"), ("SOMETHING", "line"), ("1-4-36/38-430-120-9.400-8.400", "line"),
    ("1-4-36/38-4X3S-120-9.400-8.400", "line"),                   # a letter that may be a digit
    ('1-4-"-4X30-120-9.400-8.400', "size"),                       # nothing above
    ("1-4-36/38-4X30-120-9.400-10", "gross weight"),              # the decimals are cut off
    ("1-4-36/38-4X30-120-9.400", "net weight"),
    ("1-4-36/38-4X30-120-9.4S0-8.400", "gross weight"),
    ("1-4-36/38-4X30-120-9 400-8 100", "gross weight"),           # no dots, and no box confirms where they belong
    ("1-4-36/38-4X30-120-9.000-8.00", "net weight"),              # 8.000 with a zero cut off, or 8.300 with the 3 lost
    ("1-4-36/38-4X30-120-9.400-84", "net weight"),
    ("1-4-36/38-4X30-120-10-4-111.4", "gross weight"),            # .4 is not a mark behind 11.1
    ("1-4-36/38-4X30-120=.700-7.700", "net weight"),              # the 6 is lost
    ("1-4-36/38-4X30-120=700-7700", "net weight"),
    ("36 38 1X10 10 3.200 2.500 7 7", "gross weight")])
def test_what_does_not_fit_is_a_doubt(text, doubt):
    assert doubt in parse_line(text)[0].doubts


def test_cut_off_zeros_count_only_when_no_lost_digit_fits_too():
    row, _ = parse_line("1-36-1X30-30-9.00-10.00")
    assert row.doubts == ["gross weight", "net weight"]                 # 10.000 with 9.000 or with 9.300
    row, _ = parse_line("1-36-1X30-30-9.000-10.00")
    assert fields(row)[6:] == (10000, 9000) and not row.doubts          # no other gross fits 9.000


def test_a_clear_slip_of_the_writer_is_kept_as_written_and_refused():
    row, _ = parse_line("1-4-36/38-4X30-130-9.400-8.400")
    assert row.total == 130 and not row.doubts
    row, _ = parse_line("1-5-36/38-4X30-120-9.400-9.000")
    assert (row.last, row.cartons, row.net) == (5, 4, 9000) and not row.doubts
    assert {"carton_count", "weights"} <= {p.code for p in check(page(["1-5-36/38-4X30-120-9.400-9.000"], "120"))}


def test_a_whole_page():
    sheet = page(["1-4-36/38-4X30-120=8.400-9.400", '5-"-1X10=10=2.800-3.500'], "TOTAL 130")
    assert sheet == Sheet("T10S10-ABC-DEMO-100", "990000001", "100200", "BLUE-WHITE", "SEA", 130,
                          [Row(1, 4, "36/38", 4, 30, 120, 9400, 8400), Row(5, 5, "36/38", 1, 10, 10, 3500, 2800)])
    assert check(sheet) == []


@pytest.mark.parametrize("header, field, value", [
    ("ORD NO 990 000 001", "order", "990000001"), ("ORDERNO.990000001 /", "order", "990000001"), ("ORBER: 99OOOOOO1", "order", "990000001"),
    ("A NO: 100200", "article", "100200"), ("ART: 1OO200", "article", "100200"), ("ART NO.-100.200", "article", "100200"), ("NO:100200", "article", "100200"),
    ("AR.NO:100200 (SUMMER PRINT", "article", "100200"), ("COL: RED", "colour", "RED"),
    ("COLOR: RED - NAVY", "colour", "RED-NAVY"), ("RED NAVY", "colour", "RED NAVY"), ("STYXLE: T10S10 ABC DEMO.100", "style", "T10S10-ABC-DEMO-100"),
    ("SHIP: 5EA", "ship", "SEA"), ("SHIP: BY AIR", "ship", "AIR")])
def test_header_spellings(header, field, value):
    sheet = page([], header=[header])
    assert getattr(sheet, field) == value
    assert {"order": "order number", "article": "article number", "ship": "ship mode"}.get(field, field) not in sheet.doubts


@pytest.mark.parametrize("change, doubt", [
    ({1: "ORDER NO: 99000001"}, "order number"), ({1: "ORDER NO: 9900000011"}, "order number"), ({1: ""}, "order number"), ({0: ""}, "style"),
    ({3: "AR.NO: 1002"}, "article number"), ({3: "A NO: 100200 100300"}, "article number"), ({4: "SHIP: S"}, "ship mode"), ({4: "SXXX: AIR"}, "heading"), ({2: "ORDER NO: 990000002"}, "order number")])
def test_unclear_headers(change, doubt):
    assert doubt in page([], header=[change.get(i, t) for i, t in enumerate(HEADER)]).doubts


def test_page_total():
    assert page([], "1 234").total == 1234
    assert "page total" in page([], "12S").doubts
    assert "page total" in page([], "120", after=["130"]).doubts      # one of them is struck through, but which
    assert page([], "").total is None


ROWS = ["1-2-36-2X30-60=8.400-9.400", "3-38-1X30-30=8.600-9.600", '4-"-1X10=10=2.800-3.500']


def test_a_correction_replaces_its_line():
    sheet = page(ROWS, "105", after=["CORRECTIONS:", "3-38-1X35-35=8.800-9.800"])
    assert not sheet.doubts and [r.total for r in sheet.rows] == [60, 35, 10] and check(sheet) == []
    sheet = page(ROWS[:1] + ["3-38-1X3S-30=8.600"] + ROWS[2:], "105", after=["CORRECTON", "3-38-1X35-35=8.800-9.800"])
    assert "corrections" in sheet.doubts                              # the line it replaces could not be read


@pytest.mark.parametrize("lines", [["5-40-1X35-35=8.800-9.800"], ["3-4-38-2X35-70=8.800-9.800"], ["3-38-1X3S-35=8.800-9.800"], [],
                                   ["3-38-1X35-35=8.800-9.800", "3-38-1X36-36=8.800-9.800"]])
def test_unclear_corrections(lines):
    assert "corrections" in page(ROWS, "105", after=["CORRECTIONS", *lines]).doubts


def test_a_corrected_size_makes_the_ditto_marks_below_unclear():
    sheet = page(ROWS, "100", after=["CORRECTIONS", "3-40-1X30-30=8.600-9.600"])
    assert sheet.rows[1].size == "40" and sheet.rows[2].doubts == ["size"]
    assert page(ROWS, "100", after=["CORRECTIONS", '3-"-1X30-30=8.600-9.600']).rows[1].doubts == ["size"]


def test_weights_the_other_way_round_than_the_rest_of_the_page():
    sheet = page(ROWS + ["5-40-1X20=20=6.500-5.500"], "120")
    assert sheet.rows[3].doubts == ["gross weight", "net weight"] and not any(r.doubts for r in sheet.rows[:3])


# --- made-up sheets in many spellings

def made_up(rng: random.Random) -> Sheet:
    rows, carton, start = [], 1, rng.choice([18, 36, 38, 44])
    pair, piece = rng.random() < 0.5, rng.randrange(120, 260)
    for k in range(rng.randint(2, 6)):
        size = start + (4 if pair else 2) * k
        size = f"{size}/{size + 2}" if pair else str(size)
        for full in (True, False)[:rng.randint(1, 2)]:
            count, pieces = (rng.choice([1, 1, 2, 3, 5, 11]), rng.randint(30, 60)) if full else (1, rng.randint(4, 29))
            net = round(pieces * piece / 100) * 100
            rows.append(Row(carton, carton + count - 1, size, count, pieces, count * pieces, net + (1000 if net > 5000 else 700), net))
            carton += count
    return Sheet("T10S10-ABC-DEMO-100", str(rng.randrange(10 ** 8, 10 ** 9)), "100200", "BLUE", "SEA", sum(r.total for r in rows), rows)


def weight(rng, grams, decimals, messy):
    text = f"{grams / 1000:.{decimals}f}"
    if messy and rng.random() < 0.3:
        text = rng.choice([text.replace(".", ""), text.replace(".", "-"), text.replace(".", " "), text.replace(".", ","), text[:-1] if decimals > 1 else text])
    return text


def written(rng, sheet: Sheet, messy: bool) -> list[Written]:
    net_first, decimals, above = rng.random() < 0.5, rng.choice([3, 3, 1]), ""
    out = [Written("header", t) for t in (f"STYLE NO: {sheet.style}", f"ORD NO: {sheet.order}", "ART: 100200", "COL: BLUE", "SHIP: SEA")]
    for r in sheet.rows:
        gap = lambda *more: rng.choice(["-", "=", " - ", *more, *([" "] if messy else [])])
        cartons = str(r.first) if r.first == r.last else rng.choice(["{}-{}", "{} TO {}", "{},{}", *(["{} {}", "{}T{}", "{}T0{}"] if messy else [])]).format(r.first, r.last)
        size = '"' if r.size == above and rng.random() < 0.8 else r.size
        if messy and rng.random() < 0.2:
            size = "11" if size == '"' else rng.choice([size.replace("/", ""), size.replace("/", "1"), size.replace("/", " ")])
        weights = [weight(rng, g, decimals, messy) for g in ((r.net, r.gross) if net_first else (r.gross, r.net))]
        x = rng.choice(["X", " X ", " X"])
        text = f"{cartons}{gap()}{size}{gap()}{r.cartons}{x}{r.pieces:0{rng.choice([1, 2])}}{gap()}{r.total}{gap()}{weights[0]}{gap(' ')}{weights[1]}"
        if messy and rng.random() < 0.1:
            text = rng.choice(["X " + text, text + " X", text + " 2"])
        out.append(Written("carton", text))
        above = r.size
    return out + [Written("total", rng.choice(["{}", "TOTAL {}", "={}"]).format(sheet.total))]


def test_clean_spellings_always_come_back():
    rng = random.Random(1)
    for _ in range(150):
        sheet = made_up(rng)
        lines = written(rng, sheet, messy=False)
        assert parse(lines).sheet == sheet, lines


def test_messy_spellings_come_back_or_are_doubted():
    rng, exact, runs = random.Random(2), 0, 500
    for _ in range(runs):
        sheet = made_up(rng)
        lines = written(rng, sheet, messy=True)
        got = parse(lines).sheet
        doubted = got.doubts or any(r.doubts for r in got.rows)
        assert doubted or got == sheet, lines
        exact += got == sheet
    assert exact > 0.8 * runs


def test_lost_and_extra_signs_never_pass_as_another_sheet():
    """One sign of a carton line is lost, doubled or read twice as something else: the sheet is right or it is refused."""
    rng = random.Random(3)
    for _ in range(1500):
        sheet = made_up(rng)
        lines = written(rng, sheet, messy=False)
        k = rng.randrange(5, 5 + len(sheet.rows))
        text = lines[k].text
        at = rng.randrange(len(text))
        lines[k] = Written("carton", text[:at] + rng.choice(["", text[at] * 2, " ", "-" + text[at], text[at] + "1"]) + text[at + 1:])
        got = parse(lines).sheet
        assert got == sheet or check(got), (text, lines[k].text)


CARTONS, NO_SHIP = ["1-4-36/38-4X30-120=8.400-9.400", '5-"-1X10=10=2.800-3.500'], HEADER[:4]


@pytest.mark.parametrize("text, ship", [("SEA", "SEA"), ("AIR", "AIR"), ("5EA.", "SEA"), ("A1R", "AIR"), ("BY SEA", "SEA"), ("SHIP: AIR", "AIR"), ("Ship by sea", "SEA")])
@pytest.mark.parametrize("kind", ["total", "note", "carton"])
def test_sea_or_air_below_the_table(text, ship, kind):
    lines = [Written("header", t) for t in NO_SHIP] + [Written("carton", t) for t in CARTONS] + [Written("total", "130")]
    sheet = parse(lines + [Written(kind, text, (0.9,) * len(text))]).sheet
    assert sheet.ship == ship and not sheet.doubts and check(sheet) == []
    assert parse(lines[:-1] + [Written(kind, text), lines[-1]]).sheet == sheet           # above the total


@pytest.mark.parametrize("text", ["130 SEA", "TOTAL 130 - BY SEA", "130 = 5EA"])
def test_the_total_and_the_ship_mode_in_one_line(text):
    lines = [Written("header", t) for t in NO_SHIP] + [Written("carton", t) for t in CARTONS] + [Written("total", text, (0.9,) * len(text))]
    out = parse(lines)
    assert (out.sheet.total, out.sheet.ship, out.sheet.doubts) == (130, "SEA", []) and out.head["total"] == out.head["ship"] == 0.9
    assert "page total" in page(CARTONS, "130 SEAL").doubts


def test_sea_and_air_on_one_page_is_a_doubt():
    assert "ship mode" in page(CARTONS, "130", after=["AIR"]).doubts                      # the heading says SEA
    assert page(CARTONS, "130", after=["SEA"]).doubts == []
    assert "ship mode" in page(CARTONS, "130", header=NO_SHIP, after=["SEA", "AIR"]).doubts


def test_other_notes_below_the_table_do_not_count():
    lines = [Written("header", t) for t in NO_SHIP] + [Written("carton", t) for t in CARTONS] + [Written("total", "130")]
    sheet = parse(lines + [Written("note", "1/N"), Written("note", "SEAL")]).sheet
    assert sheet.ship == "" and sheet.doubts == [] and len(sheet.rows) == 2


@pytest.mark.parametrize("text", ["BOX : 40x30x40 , 40x30x20", "B0X: 4OX30X40, 40X30X2O", "BOX SIZE 40X30X40/40X30X20 CM"])
@pytest.mark.parametrize("kind", ["header", "carton"])
def test_the_box_sizes_in_the_heading(text, kind):
    lines = [Written("header", t) for t in HEADER] + [Written(kind, text, (0.9,) * len(text))] + [Written("carton", t) for t in CARTONS] + [Written("total", "130")]
    out = parse(lines)
    assert out.sheet.box == "40x30x40, 40x30x20" and out.sheet.doubts == [] and check(out.sheet) == [] and out.head["box"] == 0.9 and out.sources == [6, 7]


def test_an_unclear_box_line_is_a_doubt():
    for text in ("BOX: 40x30x4", "BOX: 40x30x40 40x3", "BOX:"):
        assert "box size" in page(CARTONS, "130", header=[*HEADER, text]).doubts


def test_the_page_from_the_format_sheet():
    """docs/packing-list-format.html: the makers write it like this."""
    header = ["STYLE NO : T10S54-ABC-ROSE-551", "ORDER NO : 123456700", "COLOUR : BLUE", "AR NO : 100200", "SHIP : SEA", "BOX : 40x30x40 , 40x30x20"]
    rows = ["1-4 - 36/38 - 4x30 = 120 = 9.400 - 8.400", "5 - 36/38 - 1x12 = 12 = 4.100 - 3.400", "6-10 - 40/42 - 5x30 = 150 = 9.700 - 8.700", "11 - 40/42 - 1x9 = 9 = 3.300 - 2.600",
            "12-14 - 44/46 - 3x28 = 84 = 9.400 - 8.400", "15 - 44/46 - 1x16 = 16 = 5.500 - 4.800"]
    sheet = page(rows, "TOTAL = 391", header=header)
    assert check(sheet) == [] and (sheet.order, sheet.article, sheet.colour, sheet.ship, sheet.box, len(sheet.rows)) == ("123456700", "100200", "BLUE", "SEA", "40x30x40, 40x30x20", 6)
    fixed = page(rows, "TOTAL = 391", header=header, after=["CORRECTIONS", "5 - 36/38 - 1x12 = 12 = 4.200 - 3.500"])
    assert check(fixed) == [] and fixed.rows[1].net == 3500


FREE = {"style": "STYLE NO : T10S54-ABC-ROSE-551", "order": "ORDER NO : 123456700", "article": "AR NO : 100200", "ship": "SHIP : SEA"}


@pytest.mark.parametrize("colour", ["COLOUR : BLUE", "COLOR : BLUE", "COLOURS : BLUE", "COL : BLUE", "CLR : BLUE", "COLUR : BLUE", "GOLOUR : BLUE", "C0L0UR : BLUE", "COLOUR BLUE", "COLOUR - BLUE", "COLOWR BLUE", "BLUE"])
@pytest.mark.parametrize("place", [0, 1, 4])
def test_the_colour_may_stand_anywhere_and_be_spelled_freely(colour, place):
    header = list(FREE.values())
    header.insert(place, colour)
    sheet = page(["1-4 - 36/38 - 4x30 = 120 = 9.400 - 8.400"], "120", header=header)
    assert (sheet.colour, sheet.style, sheet.order, sheet.article, sheet.ship, sheet.doubts) == ("BLUE", "T10S54-ABC-ROSE-551", "123456700", "100200", "SEA", [])


def test_slips_in_the_labels_and_a_date_do_not_stop_a_sheet():
    header = ["PACKING LIST", "DATE : 22-12-2026", "STYEL NO : T10S54-ABC-ROSE-551", "ODER NO : 123456700", "COLOUR : BLUE", "AR NO : 100200", "SHIPMENT : BY AIR", "5/1/27"]
    sheet = page(["1-4 - 36/38 - 4x30 = 120 = 9.400 - 8.400"], "120", header=header)
    assert (sheet.style, sheet.order, sheet.ship, sheet.colour, sheet.doubts) == ("T10S54-ABC-ROSE-551", "123456700", "AIR", "BLUE", [])


@pytest.mark.parametrize("line", ["PAGE 2", "BY TRAIN", "12345678", "40-30-40"])
def test_a_line_at_the_top_that_could_matter_still_asks(line):
    assert page(["1-4 - 36/38 - 4x30 = 120 = 9.400 - 8.400"], "120", header=[*FREE.values(), "COLOUR : BLUE", line]).doubts == ["heading"]


def test_single_cartons_without_their_total_are_the_habit_of_one_writer():
    lines = ["1-44/46-1x22-7.500 6.500", "2-48/50-1x11-4.000 3.300", "3 TO 4-52/54-2x41-82-10.600 9.600", "5-\"-1x9-2900 2.200", "6-56/58-1x43-10.900 9.900"]
    sheet = page(lines, "167")
    assert check(sheet) == [] and [(r.pieces, r.total) for r in sheet.rows] == [(22, 22), (11, 11), (41, 82), (9, 9), (43, 43)] and not any(r.doubts for r in sheet.rows)
    assert [p.code for p in check(page(lines, "147"))] == ["total"]          # the page total proves the pieces


def test_a_missing_total_between_lines_that_have_one_is_a_doubt():
    sheet = page(["1-44/46-1x22-22-7.500 6.500", "2-48/50-1x11-11-4.000 3.300", "3-52/54-1x33-7.500 6.500"], "66")
    assert [r.doubts for r in sheet.rows] == [[], [], ["pieces", "line total"]]


def test_one_number_cut_in_two_is_never_sure():
    sheet = page(["1-44/46-1x2222-7.500 6.500", "2-48/50-1x11-11-4.000 3.300"], "33")
    assert {"pieces", "line total"} <= {*sheet.rows[0].doubts}


def test_a_carton_written_again_below_the_total_without_the_word_asks():
    texts = [("header", t) for t in HEADER] + [("carton", t) for t in CARTONS] + [("total", "130"), ("carton", CARTONS[1])]
    sheet = parse([Written(kind, t, (0.9,) * len(t)) for kind, t in texts]).sheet
    assert "corrections" in sheet.doubts and len(sheet.rows) == len(CARTONS)


def test_the_word_corrections_counts_on_the_left_below_the_table_too():
    texts = [("header", t) for t in HEADER] + [("carton", t) for t in CARTONS] + [("total", "130"), ("note", "CORRECTIONS"), ("carton", CARTONS[0])]
    out = parse([Written(kind, t, (0.9,) * len(t)) for kind, t in texts])
    assert out.sheet.doubts == [] and check(out.sheet) == [] and out.sources[0] == len(texts) - 1


@pytest.mark.parametrize("line", ["RQX : 604040", "604040", "60 40 40", "RQX : 60.40.40", "NINV0-100204", "XHTP : AIR"])
def test_a_box_line_with_an_unreadable_label_is_never_taken_for_the_article_number(line):
    header = [FREE["style"], FREE["order"], FREE["ship"], "COLOUR : BLUE", line]
    sheet = page(["1-4 - 36/38 - 4x30 = 120 = 9.400 - 8.400"], "120", header=header)
    assert "heading" in sheet.doubts and sheet.article == "" and [p.code for p in check(sheet)] == ["unclear"]


def test_an_unreadable_label_does_not_matter_for_the_article_number_and_the_colour_when_the_box_is_known():
    rows = ["1-4 - 36/38 - 4x30 = 120 = 9.400 - 8.400"]
    no_article = page(rows, "120", header=[FREE["style"], FREE["order"], FREE["ship"], "BOX : 40x30x40", "COLOUR : BLUE", "NINV0-7.01204"])
    assert (no_article.doubts, no_article.article) == (["article number"], "") and check(no_article) == []
    no_colour = page(rows, "120", header=[*FREE.values(), "BOX : 40x30x40", "COHONO:BLUE STRIPED"])
    assert (no_colour.doubts, no_colour.colour) == (["colour"], "BLUE STRIPED") and check(no_colour) == []
    for line in ("RQX : 60.40.20", "XHTP : AIR", "PAGE 2"):
        assert [p.code for p in check(page(rows, "120", header=[*FREE.values(), "BOX : 40x30x40", line]))] == ["unclear"]


@pytest.mark.parametrize("top, asks", [(":5EB:O:TY", False), ("2-36429", False), ("DEMO GARMENTS", False), ("4Ox3O 40", True), ("40 30 40", True)])
def test_a_scrap_above_the_heading_is_no_question(top, asks):
    """What was left of the page before stood above "STYLE NO", and a person was asked about it. Something like a box size is still asked about."""
    head = [top, "STYLE NO: T10S54-ABC-ROSE-551", "ORDER NO: 990000001", "COLOUR: BLUE", "SHIP: SEA"]
    sheet = parse([Written("header", t, (0.95,) * len(t)) for t in head]).sheet
    assert ("heading" in sheet.doubts or bool(sheet.box)) == asks and (sheet.style, sheet.order, sheet.colour) == ("T10S54-ABC-ROSE-551", "990000001", "BLUE")
    below = parse([Written("header", t, (0.95,) * len(t)) for t in (*head[1:], ":5EB:O:TY")]).sheet
    assert "heading" in below.doubts                                     # below them it may be an entry that nobody could read


@pytest.mark.parametrize("line, box, counts", [
    ("BOX: 40x30x40 = 15, 40x30x20 = 5", "40x30x40, 40x30x20", {"40x30x40": 15, "40x30x20": 5}), ("BOX - 4030x40=12 40x30T20=2", "40x30x40, 40x30x20", {"40x30x40": 12, "40x30x20": 2}),
    ("BOX: 40x30x40, 40x30x20", "40x30x40, 40x30x20", {}), ("BOX: 40x30x40 = 7", "40x30x40", {"40x30x40": 7})])
def test_cartons_counted_by_box(line, box, counts):
    sheet = parse([Written("header", t, (0.95,) * len(t)) for t in ("STYLE NO: T10S54-ABC-ROSE-551", "ORDER NO: 990000001", "SHIP: SEA", line)]).sheet
    assert sheet.box == box and sheet.by_box == counts and "box size" not in sheet.doubts


@pytest.mark.parametrize("line, box, counts", [
    ("BOX - 40x30x40=18BOX 40x30x20=4", "40x30x40, 40x30x20", {"40x30x40": 18, "40x30x20": 4}), ("BOX - 40x30x40 = 18 BOX 40x30x20 = 4 BOX", "40x30x40, 40x30x20", {"40x30x40": 18, "40x30x20": 4}),
    ("B0X- 40x30x40=1880 40x30x20=4", "40x30x40, 40x30x20", {"40x30x20": 4}), ("BOX-4Ox30x40=186040x30x20=4", "40x30x40, 40x30x20", {"40x30x20": 4}), ("BOX 40x30x40=18B", "40x30x40", {"40x30x40": 18}),
    ("BOX 40x30x40=180 40x30x20=80", "40x30x40, 40x30x20", {"40x30x40": 180, "40x30x20": 80})])
def test_the_word_box_behind_the_count_says_nothing_about_the_size(line, box, counts):
    """25 Dec: both readers saw both sizes clearly, and the box size was asked, because "18 Box" had been read as 1880 and 1860."""
    head = [Written("header", t, (0.95,) * len(t)) for t in ("STYLE NO: T10S54-ABC-ROSE-551", "ORDER NO: 990000001", "SHIP: SEA")]
    found = parse([*head, Written("header", line, (0.95,) * len(line))])
    assert found.sheet.box == box and found.sheet.by_box == counts and "box size" not in found.sheet.doubts
    at = re.search("[04O]{2}x30x40", line).start()                       # the size is sure, the label and the count are not
    one = line[:line.index("=") + 3]
    assert parse([*head, Written("header", one, (0.4,) * at + (0.95,) * 8 + (0.4,) * (len(one) - at - 8))]).head["box"] == 0.95


@pytest.mark.parametrize("line", ["BOX 40x30x40=1240x30x20=3", "BOX 40x30x40=12 40x30x201", "BOX 40x30x40 1880", "BOX 40x30x4018", "BOX 40x30x40=1240 30x20=3", "BOX 40x30x40=1860x30x20=4"])
def test_a_box_size_that_can_be_two_things_is_asked(line):
    sheet = parse([Written("header", t, (0.95,) * len(t)) for t in ("STYLE NO: T10S54-ABC-ROSE-551", "ORDER NO: 990000001", "SHIP: SEA", line)]).sheet
    assert "box size" in sheet.doubts


@pytest.mark.parametrize("text, heading", [("A NO :: 100200", True), ("AR NO 100200", True), ("COLOUR : BLUE", True), ("SMOKY ROSEWOOD", True), ("1-34-1x15-15-3.400 2.100", False),
                                           ("1 TO 5-36/38-5X22-110-9.300 10.300", False), ("5 TO 7 = 40 = 3 X 51 = 153", False), ("29 30-\"-1x4-4", False), ("1", False)])
def test_what_belongs_to_the_heading(text, heading):
    from packflow.reader.parse import is_heading
    assert is_heading(text) == heading


def test_a_buyer_with_short_order_numbers_and_styles_of_digits():
    head = ("STYLE", "NO: 13500100", "O.NO: 100010", "COLOUR: BLUE", "AR.NO: 100200", "SHIP: SEA", "BOX: 40x30x40")
    sheet = parse([Written("header", t, (0.95,) * len(t)) for t in head]).sheet
    assert (sheet.style, sheet.order, sheet.article, sheet.colour) == ("13500100", "100010", "100200", "BLUE")
    assert {"style", "order number"} <= {*sheet.doubts}                   # a person compares both


@pytest.mark.parametrize("order, line", [("ORDER NO: 123456700", "60130140"), ("ORDER NO: 100010", "60130140"), ("ORDER NO: 123456700", "25122026"), ("ORDER NO: 123456700", "13500100")])
def test_digits_that_may_be_a_box_or_a_date_are_no_style(order, line):
    """60x30x40 with its crosses read as 1 became the style, and nobody was asked about the box. Only buyers with short order numbers have styles of digits."""
    head = (order, "COLOUR: BLUE", "AR.NO: 100200", "SHIP: SEA", line)
    sheet = parse([Written("header", t, (0.95,) * len(t)) for t in head]).sheet
    assert sheet.style != line and "heading" in sheet.doubts


def test_the_label_o_no_is_always_compared_by_a_person():
    """The reader also takes "A.NO" for it."""
    head = ("STYLE NO: T10S54-ABC-ROSE-551", "O.NO 123 456 780", "COLOUR: BLUE", "AR.NO: 100200", "SHIP: SEA", "BOX: 40x30x40")
    sheet = parse([Written("header", t, (0.95,) * len(t)) for t in head]).sheet
    assert sheet.order == "123456780" and "order number" in sheet.doubts


@pytest.mark.parametrize("text, word", [("TOTAL ->", True), ("7079L", True), ("707A0", True), ("70790", True), ("TOTAL", True), ("7070", False), ("1058", False), ("TOTAL 258", False), ("258", False)])
def test_the_word_total_far_from_its_number_is_no_number(text, word):
    from packflow.reader.parse import is_total_word
    assert is_total_word(text) == word


@pytest.mark.parametrize("weak, doubt", [((0, 5), False), ((8, 9), True)])
def test_the_letters_of_the_word_total_may_be_unclear_but_no_digit(weak, doubt):
    text, a, b = "TOTAL - 120", *weak
    sure = tuple(0.4 if a <= i < b else 0.95 for i in range(len(text)))
    lines = [Written("header", t, (0.95,) * len(t)) for t in (*FREE.values(), "COLOUR : BLUE")] + [Written("carton", t := "1-4 - 36/38 - 4x30 = 120 = 9.400 - 8.400", (0.95,) * len(t))]
    got = parse([*lines, Written("total", text, sure)])
    assert got.sheet.total == 120 and (got.head["total"] < 0.8) == doubt


def test_the_short_labels_of_a_notebook():
    """31 December 2026: "O/N", "A/N", "S/N", "Col", "Qty", "Season", and the slash is read as another letter."""
    for order, article, style in (("OLN-990000001", "AN-100 200", "SIN-T10S10-ABC-DEMO-100"), ("O10-990000001", "ATN - 100200", "S/N - T10S10-ABC-DEMO-100")):
        got = page(["1-4-36/38-4X30-120-9.400-8.400"], "120", [order, article, style, "COL-BLUE-WHITE", "ATY-1001", "SE0SON-155", "SHIP: SEA"])
        assert (got.order, got.article, got.style, got.colour, got.ship) == ("990000001", "100200", "T10S10-ABC-DEMO-100", "BLUE-WHITE", "SEA") and "heading" not in got.doubts
    assert "heading" in page(["1-4-36/38-4X30-120-9.400-8.400"], "120", [*HEADER, "PAGE - 12"]).doubts        # a list on two pages must still stop


@pytest.mark.parametrize("text, kind", [
    ("1-4-36x4x30-120-9.400 8.400", "carton"), ("1-4-36x4x30-120-9.400 8400", "carton"),
    ("BOX : 60x30x40 60x30x20", "header"), ("40x30x40 = 12", "header"), ("BOX 40x30x40 1.000", "header"), ("40x30x40=2540x30x20=4", "header")])
def test_a_line_with_two_weights_is_no_box_size(text, kind):
    """An arrow that was written over looked like an x, and the first line of the table was lost (31 December 2026)."""
    from packflow.reader.parse import settle
    assert [line.kind for line in settle([Written("carton", text)])] == [kind]


def test_the_first_line_stays_in_the_table_when_its_arrow_looks_like_an_x():
    """The same line below "BOX : 60x30x40": the last lines of the heading are moved out of the table by the same rule."""
    from packflow.reader.parse import is_box_size
    assert not is_box_size("1-4-36x4x30-120-9.300 8.400F") and is_box_size("BOX: 60x30x40 60x30 x20") and is_box_size("40X30X20") and not is_box_size("1-4-36-4x30-120-9.400 8.400")
