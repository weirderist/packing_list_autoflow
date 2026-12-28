"""An order number that was not read clearly: only one order of the ERP comes near it, and its style and the pieces of every size fit. Then it goes in without a question (the owner's yes,
27 December 2026). When anything is missing a person is asked as before. Values are made up; the batches need Chrome."""
from dataclasses import asdict, replace

import pytest

from packflow import correct
from packflow.checks import ONE_ORDER, ORDER_DOUBT, ORDER_OPEN, check, only_order
from packflow.erp.plan import order_proven
from packflow.reader.join import only_near
from packflow.reader.parse import Parsed
from packflow.sheet import Sheet
from tests.fakes import until
from tests.test_erp import sheet
from tests.test_network import A, B, SHEETS, batch, erp, session  # noqa: F401

STYLE = "T10-ABC-ROSE"
ERP = {"123456700": ["W-T10-ABC-ROSE"], "123456780": ["W-T10-ABC-ROSE"], "555555555": ["W-KLM-77"], "777777777": ["W-T10-ABC-ROSE", "W-T10-ABC-LILY"]}


def looks(*costs, read=""):
    return [Parsed(Sheet(order=read, style=STYLE), orders=some, orders_end=9.0) for some in costs]


@pytest.mark.parametrize("first, second, found", [
    (looks({"123456700": 0.0}), looks({"123456700": 4.0, "128456700": 0.0}), "123456700"),                    # the second reader says 128..., and that is no order
    (looks({"123456700": 0.0}, {"123456780": 8.0}), looks({"123456700": 0.0}), ""),                             # one look allows the neighbour too
    (looks({"123456700": 0.0}), looks({"128456700": 0.0}), ""),                                                 # only one reader has it
    (looks({"123456700": 0.0}), looks({"123456780": 0.0}), ""), (looks({}), looks({}), ""),
    (looks({"555555555": 0.0}), looks({"555555555": 0.0}), ""),                                                 # another style
    (looks({"777777777": 0.0}), looks({"777777777": 0.0}), ""),                                                 # a number with two styles
    (looks({"123456700": 0.0}), looks({"123456700": 0.0}, {}, read="1234567 80"), ""),                           # read as text only, but it is an order
])
def test_only_one_order_near(first, second, found):
    assert only_near(first, second, ERP, STYLE) == found


@pytest.mark.parametrize("ordered, percent, proven", [
    ({(36,): 75, (38,): 145, (40,): 190}, 10, True), ({(36,): 75, (38,): 145, (40,): 230}, 10, False), ({(36,): 75, (38,): 145, (40,): 230}, 30, False),       # never more than 10 %
    ({(36,): 75, (38,): 145}, 10, False), ({(36,): 75, (38,): 145, (40,): 190, (42,): 30}, 10, False), ({(36,): 75, (38,): 145, (42,): 190}, 10, False)])
def test_what_the_pieces_prove(ordered, percent, proven):
    assert order_proven(sheet(), ordered, percent) == proven
    two = replace(sheet(), rows=[r for r in sheet().rows if r.size != "40"])
    assert not order_proven(two, {(36,): 75, (38,): 145}, 10)                                                    # two sizes are too few to prove anything


def unclear(**more):
    return replace(sheet(), doubts=[ORDER_DOUBT, ONE_ORDER], **more)


def test_nothing_else_may_be_open():
    assert [p.text for p in check(unclear())] == [ORDER_OPEN] and only_order(unclear(), check(unclear())) and not only_order(unclear(), [])
    for other in (replace(unclear(), doubts=[ORDER_DOUBT]), replace(unclear(), doubts=[ORDER_DOUBT, ONE_ORDER, "style"]), replace(unclear(), doubts=[ORDER_DOUBT, ONE_ORDER, "page total"]),
                  unclear(style=""), unclear(total=999), unclear(rows=[replace(r, doubts=["net weight"] * (i == 1)) for i, r in enumerate(sheet().rows)])):
        assert not only_order(other, check(other))
    assert check(replace(sheet(), doubts=[ONE_ORDER])) == []                                                     # alone it says nothing


def kept(made):
    return {"sheet": asdict(made), "confirmed": [], "problems": [{"code": p.code, "text": p.text, "row": p.row} for p in check(made)], "by_hand": ""}


def answered(form):
    return {**form, "seen": True, "rows": [{**r, "seen": True} for r in form["rows"]]}


def test_the_number_waits_for_the_erp_while_a_line_is_asked():
    line = unclear(rows=[replace(r, doubts=["net weight"] * (i == 1)) for i, r in enumerate(sheet().rows)])
    record = kept(line)
    form = correct.as_form(record)
    assert correct.order_for_erp(record) and form["unclear"] == [] and form["rows"][1]["unclear"]
    fixed, _ = correct.judge(record, answered(form))
    assert fixed.doubts == [ORDER_DOUBT, ONE_ORDER] and only_order(fixed, check(fixed))
    typed, _ = correct.judge(record, {**answered(form), "order": "123456780"})                                  # a person typed another number: that one counts
    assert typed.order == "123456780" and typed.doubts == []
    anyway, _ = correct.judge(record, {**form, "anyway": True})                                                  # nobody was told that the number is unclear, so the ERP still has to prove it
    assert ORDER_DOUBT in anyway.doubts


def test_alone_it_is_asked_once_the_erp_did_not_prove_it():
    record = kept(unclear())
    form = correct.as_form(record)
    assert not correct.order_for_erp(record) and form["unclear"] == [ORDER_DOUBT]
    fixed, _ = correct.judge(record, answered(form))
    assert fixed.doubts == []


def test_the_erp_part_enters_it_only_when_the_pieces_fit(erp, session):  # noqa: F811
    wrong = unclear(rows=[replace(r, pieces=r.pieces - 8, total=r.cartons * (r.pieces - 8)) if r.size == "40" and r.pieces > 8 else r for r in sheet().rows])
    wrong.total = sum(r.total for r in wrong.rows)
    got = session.enter(wrong)
    assert got.state == "skipped" and got.reason.startswith("The order number could not be read clearly") and erp.save_requests == 0
    got = session.enter(unclear(colour="GREEN STRIPES"))
    assert got.state == "skipped" and "order number" in got.reason and erp.save_requests == 0                    # another colour than the order's
    assert session.enter(replace(sheet(), doubts=[ORDER_DOUBT])).state == "skipped" and erp.save_requests == 0
    assert session.enter(unclear()).state == "entered" and erp.save_requests == 1


def test_a_batch_with_an_unclear_order_number(erp, batch, monkeypatch):  # noqa: F811
    """Two photos of the same sheet. The first goes in. The second is not set aside as "already entered", because its number is not sure: a person reads it."""
    monkeypatch.setitem(SHEETS, A, unclear())
    monkeypatch.setitem(SHEETS, B, unclear())
    batch.go(A, B)
    until(lambda: len(batch.store.sheets(1)) == 2 and batch.engine.mode == "idle", 60)
    assert batch.states() == ["entered", "skipped"] and erp.save_requests == 1
    assert [p["text"] for p in batch.store.sheets(1)[1]["problems"]] == [ORDER_OPEN]


def test_an_unclear_number_that_the_order_does_not_prove_is_asked(erp, batch, monkeypatch):  # noqa: F811
    monkeypatch.setitem(SHEETS, A, unclear(rows=[r for r in sheet().rows if r.size != "40"], total=sum(r.total for r in sheet().rows if r.size != "40")))
    batch.go(A)
    until(lambda: batch.store.sheets(1) and batch.engine.mode == "idle", 60)
    [record] = batch.store.sheets(1)
    assert record["state"] == "skipped" and erp.save_requests == 0 and [p["text"] for p in record["problems"]] == [ORDER_OPEN]
