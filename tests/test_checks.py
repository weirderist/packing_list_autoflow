"""The rules a sheet must pass. All values here are made up."""
import copy

import pytest

from packflow.checks import box_of, check
from packflow.sheet import Row, Sheet


def good() -> Sheet:
    rows = [Row(1, 3, "44/46", 3, 20, 60, 6000, 5000), Row(4, 4, "44/46", 1, 8, 8, 2700, 2000), Row(5, 5, "48/50", 1, 30, 30, 9000, 8000)]
    return Sheet("T10-ABC-DEMO-100", "123456789", "100200", "BLUE", "SEA", 98, rows)


def codes(sheet):
    return {p.code for p in check(sheet)}


def test_a_correct_sheet_has_no_problem():
    assert check(good()) == []


def test_box_comes_from_the_weights():
    rows = good().rows
    assert box_of(rows[0]) == (40, 30, 40)
    assert box_of(rows[1]) == (40, 30, 20)
    assert box_of(Row(1, 1, "44", 1, 1, 1, 5000, 4500)) is None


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
    for change, code in [(dict(total=99), "total"), (dict(total=None), "total"), (dict(order="12345678"), "order"), (dict(rows=[]), "empty")]:
        sheet = copy.replace(good(), **change)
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
