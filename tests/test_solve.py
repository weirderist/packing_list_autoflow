"""One whole sheet, solved at once. All values are made up."""
from __future__ import annotations

import pytest

from packflow.reader import solve as V
from packflow.reader.parse import LINE, NAMES, TOTAL
from packflow.sheet import Row, Sheet

PAGE = [(1, 6, 6, 20), (7, 7, 1, 5), (8, 12, 5, 18), (13, 13, 1, 12)]         # first, last, cartons, pieces
SUM = 120 + 5 + 90 + 12


def seen(change=None, looks=4):
    """What four looks saw, the two kinds of reader in turn. `change`: (line, name) -> what stands there for them instead."""
    boxes, numbers = [], []
    for k, (a, b, n, p) in enumerate(PAGE):
        there = {"cartons": n, "pieces": p, "total": n * p, "numbers": (a, b), **{name: v for (i, name), v in (change or {}).items() if i == k}}
        many = lambda v: list(v) if isinstance(v, list) else [v] * looks
        boxes.append({name: [set() if v is None else {v} for v in many(there[name])] for name in ("cartons", "pieces", "total")})
        numbers.append(many(there["numbers"]))
    return V.from_boxes(boxes, numbers)


def solved(change=None, total=SUM, by_box=None):
    return V.certain(seen(change), {total: 0.0}, by_box or {})


def values(found):
    return [(s.first, s.last, s.way.cartons, s.way.pieces) for s in found]


def test_a_page_that_goes_together_is_proven():
    found = solved()
    assert values(found) == PAGE and not any(s.slip for s in found)


@pytest.mark.parametrize("change", [{(1, "pieces"): None}, {(1, "cartons"): None}, {(2, "total"): None}, {(2, "pieces"): [18, 13, 18, None]}, {(0, "pieces"): [None, 204, 20, 204]},
                                    {(1, "numbers"): [(7, 7), (1, 1), (7, 7), None]}])
def test_a_box_that_is_hard_to_read_is_known_from_the_rest(change):
    found = solved(change)
    assert values(found) == PAGE and not any(s.slip for s in found)


def test_carton_numbers_that_nobody_read_need_the_boxes_that_the_paper_counts():
    for change in ({(2, "numbers"): None}, {(1, "numbers"): [(7, 7), (17, 17)] * 2}):
        k = next(iter(change))[0]
        assert [s.unread for s in solved(change)] == [i == k for i in range(4)]
        assert not any(s.unread or s.slip for s in solved(change, by_box={"40x30x40": 11, "40x30x20": 2}))


def test_a_slip_of_the_writer_is_mended_and_still_asked():
    """29 December 2026: 8 x 20 = 240 on a page whose total needs 240."""
    found = solved({(2, "pieces"): 13})
    assert values(found) == PAGE and [s.slip for s in found] == ["", "", "pieces", ""]
    found = solved({(2, "total"): 80})                                   # 5 x 18 = 80, and the page total needs 90
    assert values(found) == PAGE and [s.slip for s in found] == ["", "", "total", ""]


def test_one_total_for_two_lines_is_no_slip():
    found = solved({(2, "total"): 90 + 12, (3, "total"): 90 + 12})
    assert values(found) == PAGE and not any(s.slip for s in found)
    assert [s.slip for s in solved({(2, "total"): 190})] == ["", "", "total", ""]          # 5 x 18 = 190
    assert not any(s.slip for s in solved({(2, "total"): [190, 125, 19, 127]}))             # spoilt: no two looks see the same
    assert [s.slip for s in solved({(2, "total"): [190, 190, 11, 1115]})] == ["", "", "total", ""]           # both kinds see 190, and nobody a 90
    assert not any(s.slip for s in solved({(0, "total"): [35, 35, 3, 37]}))                 # an office: 1350 was seen as 125, 125, 12 and 127. A digit is lost there


def test_a_wrong_total_that_happens_to_be_the_sum_of_three_lines_is_a_slip():
    """29 December 2026: 118 for 18, between lines of 80 and 20 with totals of their own."""
    assert [s.slip for s in solved({(2, "total"): 5 + 90 + 12})] == ["", "", "total", ""]
    assert not any(s.slip for s in solved({(1, "total"): None, (2, "total"): 5 + 90 + 12, (3, "total"): None}))      # one bracket, one total


def test_a_wrong_total_whose_last_digit_looked_like_a_bracket_is_a_slip():
    assert [s.slip for s in solved({(2, "total"): [109, 109, 10, 10]})] == ["", "", "total", ""]
    assert not any(s.slip for s in solved({(2, "total"): [109, 107, 10, 17]}))
    assert [s.slip for s in solved({(3, "total"): [112, 112, None, 1121]})] == ["", "", "", "total"]           # 1 x 12 = 112 and a bracket


def test_pieces_or_cartons_that_nobody_read_are_asked():
    """29 December 2026: 9 x 16 = 153. The sums say 17, half of the looks saw a 16 and the other half a 6. Nobody saw a 17, and it went in."""
    assert [s.slip for s in solved({(2, "pieces"): [6, 16, 6, 16]})] == ["", "", "pieces", ""]
    assert [s.slip for s in solved({(2, "cartons"): [3, 6, 3, 6]})] == ["", "", "cartons", ""]
    for change in ([18, 13, 16, 13], [181, 13, 16, 187], [8, 16, 1, 13], [None, 16, None, 13]):               # one look saw it, or it with a bracket, or one of its digits; or one kind of reader saw nothing
        assert not any(s.slip for s in solved({(2, "pieces"): change})), change


def test_a_wrong_total_with_a_bracket_for_one_kind_of_reader_is_a_slip():
    """29 December 2026: 4 x 20 = 180 with a bracket behind it, 180 for one kind of reader and 1801 for the other."""
    assert [s.slip for s in solved({(2, "total"): [180, 1801, 180, 1801]})] == ["", "", "total", ""]
    assert not any(s.slip for s in solved({(2, "total"): [90, 901, 90, 901]})) and not any(s.slip for s in solved({(2, "total"): [180, 1801, 120, 1201]}))      # right; and spoilt
    assert [s.slip for s in solved({(2, "total"): [127, 1801, 9, 1801]})] == ["", "", "total", ""]           # one of them is sure
    assert [s.slip for s in solved({(2, "total"): [8, 58, 5, 581]})] == ["", "", "total", ""]               # sure too: 58, once with the bracket
    assert not any(s.slip for s in solved({(2, "total"): [8, 58, 5, 583]}))


def test_a_wrong_total_with_a_dot_in_it_is_a_slip():
    """31 December 2026, a made-up page: 8 x 13 = "1·05" was 105 for one kind of reader and 1005 for the other, and nobody was asked."""
    slips = lambda *totals: [s.slip for s in V.certain(seen({(0, "total"): list(totals)}, len(totals)), {SUM: 0.0}, {})]
    assert slips(125, 1025) == slips(1215, 125) == ["total", "", "", ""]
    assert slips(120, 1020) == slips(125, 1020) == slips(125, 1036) == ["", "", "", ""]                      # right; one look saw the right one; spoilt, they do not see one number


def test_a_total_that_no_look_sees_is_a_slip_when_nearly_all_see_as_many_digits():
    """30 December 2026: 13 x 14 = 192 was seen as 192, 122, 172 and 17. Nobody saw 182, and nobody agreed on another number either: it went in without a word."""
    assert [s.slip for s in solved({(0, "total"): [160, 130, 16, 136]})] == ["total", "", "", ""]            # 6 x 20
    assert not any(s.slip for s in solved({(0, "total"): [125, 13, 127, 15]})) and not any(s.slip for s in solved({(0, "total"): [130, 136, 120, 160]}))         # spoilt; one look saw it
    assert [s.slip for s in solved({(3, "total"): [2, 10, 2, 10]})] == ["", "", "", "total"] == [s.slip for s in solved({(3, "total"): [10, 2, 2, 10]})]        # 1 x 12: the 2 may be all that was left of it, the 10 is none


def test_a_slip_is_seen_on_a_sheet_that_does_not_go_together_too():
    rows = [Row(a, b, "36", n, p, n * p, 5000, 4000) for a, b, n, p in PAGE]
    lines = seen({(0, "pieces"): None, (0, "cartons"): None, (2, "total"): 190, (3, "numbers"): (14, 14)})
    assert V.contradicted(lines, rows) == ["", "", "total", "first"]
    assert V.contradicted(seen(), rows) == [""] * 4 and V.contradicted(seen({(2, "total"): 90 + 12, (3, "total"): 90 + 12}), rows) == [""] * 4
    rows[2].total = 0
    assert V.contradicted(lines, rows)[2] == ""                          # it is asked as it is


def test_a_small_total_that_nobody_sees_is_a_slip():
    assert [s.slip for s in solved({(1, "total"): [15, 415, 115, 415]})] == ["", "total", "", ""]             # 1 x 5
    assert not any(s.slip for s in solved({(1, "total"): [51, 57, 5, 51]})) and not any(s.slip for s in solved({(1, "total"): [51, 8, 57, 8]}))
    assert not any(s.slip for s in solved({(1, "total"): 5 + 90, (2, "total"): None}))                       # one total for two lines


def test_carton_numbers_that_contradict_their_count_are_asked():
    """29 December 2026: "8-28" beside 20 cartons, "29" for the next one, "30-52" beside 24."""
    found = solved({(2, "numbers"): (8, 13), (3, "numbers"): (14, 14), (2, "pieces"): 17, (2, "total"): 85}, SUM - 5)
    assert [(s.first, s.last) for s in found] == [(1, 6), (7, 7), (8, 12), (13, 13)] and [s.slip for s in found] == ["", "", "first", "first"]
    assert not any(solved({(2, "numbers"): (8, 13), (3, "numbers"): (14, 14)}))             # 6 x 15 is 90 too: then nobody knows, and a person looks
    assert solved({(2, "numbers"): (9, 13)})[2].slip == "first"


def test_what_does_not_go_together_proves_nothing():
    assert solved(total=SUM + 1) == []                                   # no line can be changed by one piece without another slip
    assert V.certain(seen(), {}, {}) == []                                # no page total
    assert V.certain(seen()[:2], {125: 0.0}, {}) == []                    # two lines prove nothing
    assert solved(by_box={"40x30x40": 11, "40x30x20": 3}) == []          # the paper counts 14 boxes, the lines 13


def test_two_slips_that_could_be_mended_in_two_ways_are_left_to_a_person():
    found = solved({(0, "pieces"): None, (0, "total"): None, (2, "pieces"): None, (2, "total"): None})
    assert not any(found)


def test_the_rows_take_what_is_proven_and_keep_the_rest():
    rows = [Row(a, b, "36/38", n, p, n * p, 9000, 8000, [NAMES["pieces"], NAMES["gross"]]) for a, b, n, p in PAGE]
    rows[1] = Row(7, 7, "36/38", 0, 0, 0, 3000, 2300, [LINE])
    sheet = Sheet(total=None, rows=rows, doubts=[TOTAL])
    V.settle(sheet, seen(), {SUM: 0.0})
    assert [(r.first, r.last, r.cartons, r.pieces) for r in rows] == PAGE and sheet.total == SUM and sheet.doubts == []
    assert rows[0].doubts == [NAMES["gross"]] and rows[1].doubts == [NAMES["size"], NAMES["gross"], NAMES["net"]]          # nothing on the page proves these


@pytest.mark.parametrize("looks, above, size", [(["36138", "36/38", "26/38", "36138"], "", "36/38"), (["40142", "40142", "40 /42", "40142"], "36/38", "40/42"), (["11", "11", "", "11"], "44/46", "44/46"), (["11", "11", "", "11"], "", '"'),
                                                (["18119", "18119", "12/19", "13119"], "", "18/19"), (["104110", "104/110", "", ""], "", "104/110"), (["40142", "42144", "40/42", "40142"], "", ""), (["40/42", "", "40/42", ""], "", ""),
                                                (["36/38", "36/38", "11", "36/38"], "36/38", ""), (["", "", "", ""], "36/38", ""), (["42", "42", "42", "42"], "40", ""), (["36/38"] * 4, "40/42", "")])
def test_a_size_that_proves_itself(looks, above, size):
    assert V.size_in(looks, above) == size


def test_a_size_that_breaks_the_row_is_asked():
    assert V.out_of_order(["38/40", "42/44", "42/44", "54/56", "", "42/44", "70/72"]) == [3, 5]         # one of the two is wrong
    assert V.out_of_order(["38/40", "42/44", "54/56", "58/60", "42/44", "70/72"]) == [4]
    assert V.out_of_order(["36/38", "36/38", "40/42", "", "44/46"]) == V.out_of_order([]) == V.out_of_order(["XL", "S"]) == []


def test_carton_numbers_as_readers_see_them():
    assert [V.numbers_in(t) for t in ("8-28", "08 - 28", "7", "07-07", "29.", "2829", "28-8", "", "8 TO 15")] == [(8, 28), (8, 28), (7, 7), (7, 7), (29, 29), None, None, None, (8, 15)]
