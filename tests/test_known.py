"""What the ERP already has, compared with a sheet. Made-up numbers."""
from __future__ import annotations


import pytest
from dataclasses import replace

from packflow.checks import TWIN
from packflow.known import Entry, another_delivery, compare, neighbour, not_found, sure_number, style_of, sure_pieces, twins
from packflow.sheet import Row, Sheet

STYLE = "T10S54-ABC-ROSE-551"


def sheet(**change) -> Sheet:
    rows = [Row(1, 10, "36/38", 10, 40, 400, 9400, 8400), Row(11, 17, "40/42", 7, 40, 280, 9400, 8400)]
    return replace(Sheet(STYLE, "123456700", "100200", "BLUE", "SEA", 680, rows), **change)


def test_the_office_takes_a_few_pieces_out_and_it_is_still_the_same_packing_list():
    own, text = compare(sheet(), [Entry("PK-5", STYLE, 669)])
    assert own and text == "Order 123456700 is already in the ERP: PK-5, 669 pieces. This sheet has 680"
    assert compare(sheet(), [Entry("PK-5", STYLE, 680)]) == (True, "Order 123456700 is already in the ERP: PK-5, 680 pieces")
    assert compare(sheet(), [Entry("PK-4", STYLE, 300), Entry("PK-5", STYLE, 675)])[1].startswith("Order 123456700 is already in the ERP: PK-5")


def test_quite_another_quantity_or_style_is_shown_to_a_person():
    own, text = compare(sheet(), [Entry("PK-5", STYLE, 320)])
    assert not own and "PK-5, 320 pieces), but this sheet has 680 pieces" in text and "another delivery" in text
    own, text = compare(sheet(), [Entry("PK-5", "Z99X11-QQQ-LILY-90", 680)])
    assert not own and "Compare the order number with the paper" in text
    assert compare(sheet(doubts=["style"]), [Entry("PK-5", "Z99X11-QQQ-LILY-90", 680)])[0]            # an unclear style proves nothing


def test_only_clear_numbers_are_compared():
    unclear = sheet(total=690, doubts=["page total"])
    assert sure_pieces(unclear) == {680}
    unclear.rows[0].doubts = ["pieces"]
    assert sure_pieces(unclear) == set() and compare(unclear, [Entry("PK-5", STYLE, 320)])[0]
    assert sure_number(sheet()) and not sure_number(sheet(doubts=["order number"])) and not sure_number(sheet(order="1234567X"))


def test_an_unknown_order_gets_a_hint_but_is_never_put_right():
    orders = {"123456790": ["ABC-" + STYLE], "999999999": ["ABC-" + STYLE], "123456701": ["Z99X11-QQQ-LILY-90"]}
    assert "Order 123456790 has this style: is that the number on the paper?" in not_found(sheet(), orders)
    assert "has this style" not in not_found(sheet(), {}) and "looks again at every start" in not_found(sheet(), {})
    assert "has this style" not in not_found(sheet(), {**orders, "123456780": [STYLE]})                 # two could be meant


@pytest.mark.parametrize("order", ["", "12345", "1234567890"])
def test_a_strange_number_never_breaks_it(order):
    assert not_found(sheet(order=order), {"123456790": [STYLE]})


def test_look_alikes_of_an_order_with_6_digits():
    """The buyers with short numbers have many orders of one style, so a wrong digit is another real order and the style does not tell."""
    orders = {"100010": ["13500100"], "100020": ["13500100(155)"], "103020": ["13500100"], "100030": ["13500200"], "100011": ["T10-ABC-ROSE-551"], "200000010": ["13500100"]}
    one = Sheet("", "100010")
    asked = twins(one, orders)
    assert asked == "Order 100010: the ERP has the same style in 100020, 103020 too. Does the paper say 100010?" and TWIN.fullmatch(asked)[1] == "100010"
    assert twins(Sheet("", "100011"), orders) == twins(Sheet("", "200000010"), orders) == twins(Sheet("", "100012"), orders) == ""        # no other; 9 digits; not in the ERP
    many = {f"100{n}0": ["13500100"] for n in range(10, 20)}
    assert "100110, 100120, 100130, 100140 and 5 more too" in twins(Sheet("", "100100"), many)
    assert sure_number(Sheet("", "100010")) and sure_number(Sheet("", "4100000001")) and not sure_number(Sheet("", "10O01")) and not sure_number(Sheet("", "100010", doubts=["order number"]))


def test_a_number_that_stands_for_several_styles():
    orders = {"4100000001": ["maker-STH-27SS-2501", "maker-STH-27SS-2504"], "123457000": ["DEMO-T40-ABC-NERO1", "DEMO-T40-ABC-NERO2(155)"]}
    text = twins(Sheet("STH-27SS-2504", "4100000001"), orders)
    assert text == "Order 4100000001 has several styles in the ERP: STH-27SS-2501, STH-27SS-2504. Does the paper say STH-27SS-2504?" and TWIN.fullmatch(text)
    assert "say T40-ABC-NERO2?" in twins(Sheet("T40-ABC-NERO2", "123457000"), orders) and twins(Sheet("T40-ABC-NERO3", "123457000"), orders) == ""
    assert style_of("WITT- 35S55-DUMP") == "35S55-DUMP" and style_of("OLD") == "OLD"


def test_a_lost_digit_is_no_shorter_order():
    """12345679 is not in the ERP: the program says which order it may be, and never takes it by itself."""
    assert "Order 123456789 has this style" in not_found(Sheet("T10-ABC-DEMO-100", "12345679"), {"123456789": ["T10-ABC-DEMO-100"]})


def test_the_neighbour_of_a_usual_order():
    orders = {"123456789": ["DEMO-T10-ABC-ROSE-551"], "123456780": ["DEMO-T10-ABC-ROSE-552"], "123456799": ["DEMO-W99-XYZ-IRIS-1"], "123456712": ["DEMO-T10-ABC-ROSE-551"]}
    text = neighbour(Sheet("T10-ABC-R0SE-551", "123456789"), orders)
    assert text == "Order 123456789: the ERP has the same style in 123456780 too. Does the paper say 123456789?" and TWIN.fullmatch(text)        # another style, and two digits away: no neighbour
    assert neighbour(Sheet("W99-XYZ-IRIS-1", "123456799"), orders) == neighbour(Sheet("", "123456789"), orders) == neighbour(Sheet("T10-ABC-ROSE-551", "123456789"), {}) == ""


def test_two_lists_of_one_order_and_colour():
    few = [Row(1, 3, "36/38", 3, 40, 120, 9400, 8400)]
    assert another_delivery(sheet(), sheet(rows=few, total=120)) and another_delivery(sheet(), sheet(ship="AIR"))
    assert not another_delivery(sheet(), sheet()) and not another_delivery(sheet(), sheet(total=669)) and not another_delivery(sheet(), sheet(ship=""))
    assert not another_delivery(sheet(), sheet(ship="AIR", doubts=["ship mode"]))                       # only what is clear counts
    unclear = sheet(rows=[replace(few[0], doubts=["pieces"])], total=120, doubts=["page total"])
    assert not another_delivery(sheet(), unclear)
