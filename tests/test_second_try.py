"""A form whose heading could not be read is turned flat and read once more (2 January 2027). Made-up values."""
from packflow import reader
from packflow.checks import ONE_ORDER, ORDER_DOUBT
from packflow.reader.parse import HEAD
from packflow.sheet import PRINTED, Sheet


def sheet(*doubts, **values) -> Sheet:
    return Sheet(**{"order": "990000001", "style": "ABC-DEFG-100", **values}, doubts=[*doubts])


def test_only_a_heading_that_failed_is_read_again():
    assert reader.HEAD["order"] == HEAD["order"] == ORDER_DOUBT
    assert reader._heading_failed(sheet(PRINTED)) and reader._heading_failed(sheet(ORDER_DOUBT)) and not reader._heading_failed(sheet("colour", "box size"))


def test_the_second_reading_counts_only_when_the_first_did_not_know_the_form():
    assert reader._better(sheet(PRINTED, "style"), sheet())
    assert not reader._better(sheet(PRINTED), sheet(PRINTED)) and not reader._better(sheet(ORDER_DOUBT), sheet())


def test_the_same_order_number_seen_clearly_is_no_question_any_more():
    first = sheet(ORDER_DOUBT, ONE_ORDER, "colour", style="ABC-DEF-100")
    reader._order_from(first, sheet())
    assert (first.order, first.style, first.doubts) == ("990000001", "ABC-DEFG-100", ["colour"])


def test_another_number_settles_nothing():
    for other in (sheet(order="990000007"), sheet(ORDER_DOUBT), sheet(order="")):
        first = sheet(ORDER_DOUBT)
        reader._order_from(first, other)
        assert first.order == "990000001" and first.doubts == [ORDER_DOUBT]
