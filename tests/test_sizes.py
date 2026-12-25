"""An unclear size is proven by the order in the ERP, or a person is asked as before. Values are made up; the batches need Chrome."""
from dataclasses import replace

import pytest

from packflow.checks import check, only_sizes
from packflow.erp.plan import sizes_proven
from packflow.sheet import Row
from tests.fakes import until
from tests.test_erp import sheet
from tests.test_network import A, B, SHEETS, batch, erp, session  # noqa: F401

ORDERED = {(36,): 75, (38,): 145, (40,): 190}


def unclear(*lines, sizes=None):
    rows = [replace(r, size=(sizes or {}).get(i, r.size), doubts=["size"] if i in lines else []) for i, r in enumerate(sheet().rows)]
    return replace(sheet(), rows=rows)


@pytest.mark.parametrize("lines, sizes, ordered, proven", [
    ((3,), None, ORDERED, True), ((2,), None, ORDERED, True), ((2, 3), None, ORDERED, True),
    ((4,), None, ORDERED, False),                                         # 6 pieces fit under size 38 too
    ((3,), {3: "42"}, ORDERED, False),                                    # misread: the ERP does not know the size
    ((3,), {3: "42"}, {**ORDERED, (42,): 190}, False),                    # misread, and the order has it: then 40 is short
    ((2,), None, {(36,): 75, (38,): 145, (40,): 190, (42,): 145}, False), # 42 is not packed at all
    ((2, 3), {2: "40", 3: "38"}, {(36,): 75, (38,): 170, (40,): 170}, False),        # two lines that could be exchanged
    ((3,), None, {(36,): 75, (38,): 145, (40,): 300}, False),             # packed otherwise than ordered: that is a question anyway
])
def test_what_the_order_proves(lines, sizes, ordered, proven):
    assert sizes_proven(unclear(*lines, sizes=sizes), ordered, 10) == proven


def test_only_sizes_go_to_the_erp_with_a_doubt():
    one = unclear(3)
    assert only_sizes(one, check(one)) and not only_sizes(one, []) and not only_sizes(sheet(), check(sheet()))
    one.rows[2].doubts = ["net weight"]
    assert not only_sizes(one, check(one))
    both = unclear(3)
    both.rows[3].doubts = ["size", "pieces"]
    assert not only_sizes(both, check(both))
    assert not only_sizes(replace(one, doubts=["page total"]), check(replace(one, doubts=["page total"])))


@pytest.mark.parametrize("what", ["page total", "weight", "piece weight", "box", "carton numbers"])
def test_every_other_rule_still_holds(what):
    """check() stops at the first doubt. A sheet with an unclear size went to SAVE with a wrong page total, because nobody asked for the rest."""
    bad = unclear(3)
    if what == "page total":
        bad.total = 999
    if what == "weight":
        bad.rows[2].gross += 300
    if what == "piece weight":                                            # the full carton becomes a small one: the box still fits
        bad.rows[2].net += 300
    if what == "box":
        bad.box, bad.by_box = "40x30x40, 40x30x20", {"40x30x40": 40}
    if what == "carton numbers":
        bad.rows[3].first += 1
    assert check(replace(bad, rows=[replace(r, doubts=[]) for r in bad.rows])) and not only_sizes(bad, check(bad))


def test_with_many_open_sizes_a_person_compares_the_whole_sheet():
    assert only_sizes(unclear(1, 2, 3), check(unclear(1, 2, 3)))
    many = unclear(0, 1, 2, 3)
    assert {p.row for p in check(many)} == {0, 1, 2, 3} and not only_sizes(many, check(many))


def test_the_erp_part_refuses_it_too(erp, session):  # noqa: F811
    bad = unclear(3)
    bad.total = 999
    got = session.enter(bad)
    assert got.state == "skipped" and "size" in got.reason and erp.save_requests == 0
    assert session.enter(unclear(3)).state == "entered" and erp.save_requests == 1


def test_a_misread_size_is_not_proven_by_the_allowed_difference():
    """The line may truly be a 40 of which 12 % too many were packed. That is just more than allowed, so it proves nothing for 42."""
    rows = [Row(1, 5, "40", 5, 30, 150, 6000, 5000), Row(6, 6, "42", 1, 18, 18, 6000, 5000, ["size"]), Row(7, 11, "42", 5, 30, 150, 6000, 5000)]
    assert not sizes_proven(replace(sheet(), rows=rows, total=318), {(40,): 150, (42,): 168}, 10)          # under 40 it would be 168 of 150: 12 % more


def test_a_batch_with_unclear_sizes(erp, batch, monkeypatch):  # noqa: F811
    """The first sheet is proven by its order and goes in alone. Of the second one a line has too few pieces for that: it is asked, on its line, and nothing is saved."""
    monkeypatch.setitem(SHEETS, A, unclear(2, 3))
    monkeypatch.setitem(SHEETS, B, replace(SHEETS[B], rows=[replace(SHEETS[B].rows[0]), replace(SHEETS[B].rows[1], doubts=["net weight"])]))
    batch.go(A, B)
    until(lambda: batch.store.sheets(1) and batch.engine.mode == "idle", 60)
    assert batch.states() == ["entered", "skipped"] and erp.save_requests == 1                 # a weight is no size: a person
    assert [(r["from"], r["size"]) for r in erp.saved[0]["rows"]] == [(1, "36"), (4, "36"), (5, "38"), (11, "40"), (19, "40")]


def test_a_size_that_the_order_does_not_prove_is_asked_on_its_line(erp, batch, monkeypatch):  # noqa: F811
    monkeypatch.setitem(SHEETS, A, unclear(4))
    batch.go(A)
    until(lambda: batch.store.sheets(1) and batch.engine.mode == "idle", 60)
    [record] = batch.store.sheets(1)
    assert record["state"] == "skipped" and erp.save_requests == 0
    assert [(p["code"], p["row"]) for p in record["problems"]] == [("unclear", 4)] and "size" in record["problems"][0]["text"]
