"""An unclear size is proven by the order in the ERP, or a person is asked as before. Values are made up; the batches need Chrome."""
from dataclasses import replace

import pytest

from packflow.checks import check, only_sizes
from packflow.erp.plan import sizes_proven
from packflow.sheet import Row
from tests.fakes import until
from tests.test_erp import sheet
from tests.test_network import A, B, SHEETS, batch, erp  # noqa: F401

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
