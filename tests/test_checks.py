"""The rules a sheet must pass. All values here are made up."""
from __future__ import annotations


import pytest
from dataclasses import replace

from packflow.checks import adds_up, answer_to, box_for, box_sizes, boxes_as_text, boxes_of, check, impossible, unanswered
from packflow.sheet import MISSED, Problem, Row, Sheet


def good() -> Sheet:
    rows = [Row(1, 3, "44/46", 3, 20, 60, 6000, 5000), Row(4, 4, "44/46", 1, 8, 8, 2700, 2000), Row(5, 5, "48/50", 1, 30, 30, 9000, 8000)]
    return Sheet("T10-ABC-DEMO-100", "123456789", "100200", "BLUE", "SEA", 98, rows)


def codes(sheet):
    return {p.code for p in check(sheet)}


def test_a_correct_sheet_has_no_problem():
    assert check(good()) == []


def test_a_carton_number_that_nothing_proves_is_marked_with_the_line_after_it():
    """A 29 was read as 39 below an unclear line: only the line after it was marked, and the message asked for 40."""
    sheet = good()
    sheet.rows[0].doubts = ["carton numbers"]
    sheet.rows[1].first = sheet.rows[1].last = 14
    found = {p.row: p.text for p in check(sheet) if p.code == "carton_order"}
    assert found == {1: "Carton 14: this number and the next line (Carton 5) do not follow each other",
                     2: "Carton 5: this number and the line before (Carton 14) do not follow each other"}
    sheet.rows[0].doubts = []                                   # now the line above proves which one is wrong
    assert [(p.row, p.text) for p in check(sheet) if p.code == "carton_order"][0] == (1, "Carton 14: the next carton number should be 4")


def test_box_comes_from_the_weights():
    assert boxes_of(good()) == {1000: (40, 30, 40), 700: (40, 30, 20)}
    odd = good(); odd.rows[2].gross = 8500
    assert "weights" in codes(odd)


@pytest.mark.parametrize("text, sizes", [("40x30x40, 40x30x20", [(40, 30, 40), (40, 30, 20)]), ("40 X 30 X 40 / 40×30*20 CM", [(40, 30, 40), (40, 30, 20)]), ("60x40x35", [(60, 40, 35)]),
                                         ("40x30", None), ("40x30x4", None), ("40x30x40 40x30", None), ("40X30X4040X30X20", None), ("BIG", None), ("40x30x400", None)])
def test_box_sizes_as_written(text, sizes):
    assert box_sizes(text) == sizes


def trousers(box: str = "") -> Sheet:
    rows = [Row(1, 3, "44/46", 3, 20, 60, 6200, 5000), Row(4, 4, "44/46", 1, 8, 8, 2900, 2000), Row(5, 5, "48/50", 1, 30, 30, 9200, 8000)]
    return Sheet("T10-ABC-DEMO-100", "123456789", "100200", "BLUE", "SEA", 98, rows, box=box)


def test_boxes_of_the_other_garment_need_their_size_and_a_person():
    missing = check(trousers())
    assert [p.code for p in missing] == ["box"] and "1.200 and 0.900 kg" in missing[0].text and unanswered(missing, [missing[0].text]) == missing
    asked = check(trousers("50x40x40, 50x40x20"))
    assert [p.code for p in asked] == ["new_box"] * 2 and asked[0].text.startswith("The full carton is 50x40x40.") and unanswered(asked, [p.text for p in asked]) == []
    assert boxes_of(trousers("50x40x20, 50x40x40")) == {1200: (50, 40, 40), 900: (50, 40, 20)}       # the larger one is the full carton
    assert [p.code for p in check(trousers("50x40x40"))] == ["box"]                                    # two kinds are used
    assert [p.code for p in check(trousers("50x40x40, 40x50x40"))] == ["box"]                          # which one is the full carton?


def test_the_usual_boxes_may_be_written_and_another_size_is_a_question():
    sheet = good(); sheet.box = "40x30x40, 40x30x20"
    assert check(sheet) == []
    sheet.box = "40x30x40, 40x30x30"
    assert [p.text for p in check(sheet)] == ["The small carton is 40x30x30. Usually it is 40x30x20"]


def test_a_sheet_never_mixes_the_boxes_of_two_garments():
    sheet = good(); sheet.rows[1].gross = 2900                  # 0.900 beside 1.000: a misread weight
    assert [p.row for p in check(sheet) if p.code == "weights"] == [1]


@pytest.mark.parametrize("row, field, value, code", [
    (0, "last", 4, "carton_count"), (1, "first", 5, "carton_order"), (0, "pieces", 21, "product"), (2, "total", 80, "product"),
    (0, "gross", 6100, "weights"), (0, "net", 7000, "weights"), (2, "size", "40/42", "size_order"), (1, "size", "", "size"),
])
def test_one_wrong_value_is_found(row, field, value, code):
    sheet = good()
    setattr(sheet.rows[row], field, value)
    assert code in codes(sheet)


def test_net_heavier_than_gross_is_refused():
    sheet = good()
    sheet.rows[2].gross, sheet.rows[2].net = 8000, 9000
    assert "weights" in codes(sheet)


def test_weight_that_does_not_suit_the_pieces():
    sheet = good()
    sheet.rows[1].gross, sheet.rows[1].net = 5700, 5000     # fits a box, but 8 pieces cannot weigh as much as 20
    assert "piece_weight" in codes(sheet)


def test_totals_and_header():
    for change, code in [(dict(total=99), "total"), (dict(total=None), "total"), (dict(order="12345678X"), "order"), (dict(rows=[]), "empty")]:
        sheet = replace(good(), **change)
        assert code in codes(sheet)


def test_a_doubt_is_always_a_problem():
    sheet = good()
    sheet.rows[0].doubts.append("net weight")
    sheet.doubts.append("order number")
    assert [p.code for p in check(sheet)] == ["unclear", "unclear"]


@pytest.mark.parametrize("name", ["line", "carton numbers", "size", "number of cartons", "pieces", "line total", "gross weight", "net weight"])
def test_a_line_that_was_not_read_gives_one_message_and_never_passes(name):
    """An unreadable line used to give five messages, and the line below it a wrong one."""
    for i in range(len(good().rows)):
        sheet = good()
        first, last = sheet.rows[i].first, sheet.rows[i].last
        sheet.rows[i] = Row(first, first if name == "line" else last, "", 0, 0, 0, 0, 0, [name])
        problems = check(sheet)
        assert [(p.code, p.row) for p in problems] == [("unclear", i)] and name in problems[0].text


def test_a_mistake_beside_a_line_that_was_not_read_is_still_told():
    sheet = good()
    sheet.rows[0].doubts.append("size")
    sheet.rows[-1].pieces += 1
    assert {p.code for p in check(sheet)} == {"unclear", "product"}


@pytest.mark.parametrize("order, fits", [("123456789", True), ("100010", True), ("10001", True), ("4100000001", True), ("10O010", False), ("100 010", False), ("", False)])
def test_an_order_number_may_have_any_length(order, fits):
    assert ("order" not in codes(replace(good(), order=order))) == fits


def test_only_what_the_erp_settles_itself_may_be_unclear():
    unclear = good(); unclear.doubts = ["style", "colour", "article number"]
    assert check(unclear) == []
    unclear.style = ""
    assert "unclear" in codes(unclear)
    for doubt in ("order number", "ship mode", "box size", "page total", "heading", "carton lines", "second reading", "corrections"):
        sheet = good(); sheet.doubts = [doubt]
        assert codes(sheet) == {"unclear"}, doubt


def test_writing_below_the_table_is_told_as_a_line_that_may_be_missing():
    sheet = good(); sheet.doubts = ["page total", f"{MISSED}9"]
    assert [p.text for p in check(sheet)] == ["The page total could not be read clearly",
                                              "There may be another line below carton 9. Compare the end of the page with the photo"]


def test_the_cartons_of_each_box_on_the_paper_prove_the_weights():
    """A gross weight of 6.400 was read as 6.100: gross minus net still fits a box, but the small one."""
    rows = [Row(1, 3, "44/46", 3, 26, 78, 9300, 8300), Row(4, 4, "44/46", 1, 8, 8, 3600, 2900), Row(5, 5, "44/46", 1, 16, 16, 6100, 5400)]
    sheet = Sheet("T10-ABC-DEMO-100", "123456789", "100200", "BLUE", "SEA", 102, rows, box="40x30x40, 40x30x20", by_box={"40x30x40": 4, "40x30x20": 1})
    found = [p for p in check(sheet) if p.code == "box_count"]
    assert [p.text for p in found] == ["The paper says 4 cartons of 40x30x40 and 1 carton of 40x30x20, but by the weights there are 3 and 2. Compare gross and net of every line"]
    assert unanswered(found, [found[0].text]) == []                     # the writer may have counted wrongly: a person can say so
    rows[2].gross = 6400
    assert "box_count" not in codes(sheet)
    sheet.by_box = {}
    assert "box_count" not in codes(sheet)


def third(box: str = "60x30x40, 60x30x20") -> Sheet:
    """A maker whose boxes weigh 1.100 and 0.900 kg."""
    rows = [Row(1, 3, "44/46", 3, 20, 60, 6100, 5000), Row(4, 4, "44/46", 1, 8, 8, 2900, 2000), Row(5, 5, "48/50", 1, 30, 30, 9100, 8000)]
    return Sheet("T10-ABC-DEMO-100", "123456789", "100200", "BLUE", "SEA", 98, rows, box=box)


def test_the_third_pair_of_boxes():
    assert check(third()) == [] and boxes_as_text(third()) == "60x30x40 for cartons 1 to 3, 5; 60x30x20 for carton 4"
    assert [p.code for p in check(third(""))] == ["box"]                                # the page must say the size
    assert [p.code for p in check(third("50x40x40, 50x40x20"))] == ["new_box"] * 2      # another size than the owner has seen is a question
    mixed = third(); mixed.rows[2].gross = 9200                                         # 1.200 beside 1.100
    assert [p.row for p in check(mixed) if p.code == "weights"] in ([0], [2])           # one page uses one pair


def test_what_a_person_may_overrule_and_for_how_long():
    sheet = third(); sheet.rows[2].gross = 9400                                         # 1.400: no box weighs that
    found = check(sheet); weight = next(p for p in found if p.code == "weights")
    answer = answer_to(weight, sheet)
    assert unanswered(found, [answer], sheet) == [p for p in found if p is not weight] and unanswered([weight], [answer]) == [weight]
    assert box_for(sheet, sheet.rows[2]) == (60, 30, 40) and "60x30x40 for cartons 1 to 3, 5" in answer
    sheet.box = "60x40x40, 60x40x20"                                                    # another box: asked again, though the weights are the same
    assert unanswered([weight], [answer], sheet) == [weight]
    sheet = third(); sheet.rows[2].gross = 9500
    assert unanswered(check(sheet), [answer], sheet) != []                              # another number too
    for code in ("order", "empty", "unclear", "box", "heavy", "typed", "twice", "product", "carton_count", "size", "look", "compare"):
        assert answer_to(Problem(code, "x"), sheet) == "", code


def test_boxes_of_a_kind_that_the_program_does_not_know():
    odd = good(); odd.box = "70x40x40, 70x40x20"
    odd.rows = [Row(1, 1, "36", 1, 20, 20, 6500, 5000), Row(2, 2, "38", 1, 20, 20, 6500, 5000), Row(3, 3, "40", 1, 8, 8, 2300, 2000), Row(4, 4, "42", 1, 20, 20, 6500, 5000)]
    assert boxes_as_text(odd) == "70x40x40 for cartons 1 to 2, 4; 70x40x20 for carton 3" and impossible(odd) == []      # 1.500 and 0.300: the page's own two weights
    odd.box = ""
    assert [p.code for p in impossible(odd)] == ["box"] * 4                             # nobody can enter a carton without its size
    odd.box = "70x40x40"
    assert boxes_as_text(odd) == "70x40x40 for cartons 1 to 4"
    odd.box = "70x40x40, 70x40x20"
    for r in odd.rows:
        r.gross = r.net + 1500
    assert [p.code for p in impossible(odd)] == ["box"] * 4                             # one weight and two sizes: which one?


def test_what_nobody_can_enter():
    sheet = good(); sheet.rows[1].gross = 1900
    assert [(p.code, p.row) for p in impossible(sheet)] == [("box", 1)] and "gross must be more than net" in impossible(sheet)[0].text
    sheet = good(); sheet.rows[1].first = sheet.rows[1].last = 3
    assert [(p.code, p.row) for p in impossible(sheet)] == [("twice", 1)] and impossible(good()) == []


def test_a_table_adds_up_when_every_line_and_the_page_total_do():
    assert adds_up(good())
    for change in ({"total": None}, {"total": 1}, {"rows": []}):
        assert not adds_up(replace(good(), **change))
    broken = good()
    broken.rows[0].pieces += 1
    assert not adds_up(broken)


def test_a_plainly_written_weight_is_asked_only_when_it_is_far_from_all_other_lines():
    """A carton with few pieces weighs more than its share (29 December 2026: genuine packing lists of the ERP)."""
    full = [Row(2 * k - 1, 2 * k, size, 2, 24, 48, 9300 + 200 * k, 8300 + 200 * k) for k, size in enumerate(("38", "40", "42", "44"), 1)]
    rest = Row(9, 9, "44", 1, 8, 8, 4600, 3900)                                                         # by its share 3.0
    sheet = replace(good(), rows=[*full, rest], total=200, by_box={})
    asked = lambda: [p.row for p in check(sheet) if p.code == "piece_weight"]
    assert asked() == [4]
    rest.firm = True
    assert asked() == []
    rest.gross, rest.net = 7700, 7000                                                                    # misread by 3 kg: no carton of 8 weighs that
    assert asked() == [4]


def test_the_large_carton_of_60x30x40_is_known():
    rows = [Row(1, 1, "38", 1, 24, 24, 10200, 9000), Row(2, 2, "38", 1, 5, 5, 2800, 1900)]
    assert "new_box" not in codes(replace(good(), rows=rows, total=29, box="60x30x40, 60x30x20", by_box={}))


def test_misread_words_of_a_colour_are_put_right():
    from packflow.sheet import right_colour
    for read, right in (("CHAMTAGNE DRINTED", "CHAMPAGNE PRINTED"), ("BLACH-RED", "BLACK-RED"), ("BEIYE/NAVY", "BEIGE/NAVY"), ("Navy", "NAVY"), ("", "")):
        assert right_colour(read) == right
    for stays in ("2XWHITE", "BLEU-SAND", "W", "YLEL", "HORTENSIA", "XQZWK", "LT.BLUE", "NAVY-1"):                  # known, too short, a pack of two, or like no word
        assert right_colour(stays) == stays
