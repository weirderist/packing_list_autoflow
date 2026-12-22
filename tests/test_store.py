"""The database, with made-up sheets."""
from pathlib import Path

import pytest

from packflow.sheet import Row, Sheet
from packflow.store import Store, to_sheet


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "a.db")
    yield store
    store.close()


def add(store, batch, state="waiting", **values):
    number = store.add_sheet(batch, "a.jpg", Path("a.jpg"))
    assert store.move(number, ["waiting"], state, **values)
    return number


def test_sheet_values_come_back_the_same(store):
    sheet = Sheet("T10-DEMO", "123456789", "1", "BLUE", "SEA", 6, [Row(1, 2, "44/46", 2, 3, 6, 6000, 5000, ["net"])])
    number = add(store, store.new_batch(), "ready", sheet=sheet, boxes=[(1, 2, 3, 4)])
    record = store.sheet(number)
    assert to_sheet(record) == sheet and record["order_no"] == "123456789" and record["boxes"] == [[1, 2, 3, 4]]


def test_a_state_only_changes_from_the_expected_one(store):
    number = add(store, store.new_batch(), "skipped")
    assert not store.move(number, ["ready"], "entering")
    assert store.sheet(number)["state"] == "skipped"


def test_after_a_power_cut_only_an_unfinished_save_is_unsure(store, tmp_path):
    batch = store.new_batch()
    states = ["reading", "ready", "entering", "saving", "entered", "practised", "skipped"]
    numbers = [add(store, batch, s) for s in states]
    after = Store(tmp_path / "a.db")
    after.recover()
    assert [after.sheet(n)["state"] for n in numbers] == ["waiting", "waiting", "waiting", "unsure", "entered", "practised", "skipped"]
    assert after.batch(batch)["state"] == "queued"
    after.close()


def test_twins(store):
    first, second = store.new_batch(), store.new_batch()
    old = add(store, first, "practised", order_no="123456789")
    store.set_hash(old, "h")
    new = store.sheet(add(store, second, "ready", order_no="123456789"))
    near = store.sheet(add(store, first, "ready", order_no="123456789"))
    assert store.same_order(new, True) is None and store.same_photo(new, "h", True) is None      # practised is not entered
    assert store.same_order(near, True)["id"] == old and store.same_order(near, False) is None
    store.move(old, ["practised"], "entered")
    assert store.same_order(new, True)["id"] == old and store.same_photo(new, "h", False)["id"] == old


def test_another_colour_of_the_same_order_is_no_twin(store):
    of = lambda colour: Sheet("T10", "123456789", "", colour, "SEA", 10, [Row(1, 1, "36", 1, 10, 10, 3200, 2500)])
    batch = store.new_batch()
    red = add(store, batch, "reading")
    store.move(red, ["reading"], "entered", sheet=of("RED NAVY"), erp_no="X-1")
    new = lambda colour: store.sheet(_with(store, batch, of(colour)))
    assert store.same_order(new("Red - Navy"), False)["id"] == red and store.same_order(new(""), False)["id"] == red
    assert store.same_order(new("GREEN"), False) is None
    assert store.entries("123456789") == {"X-1": "RED NAVY"} and store.entries("123456780") == {}


def _with(store, batch, sheet):
    number = add(store, batch, "reading")
    store.move(number, ["reading"], "ready", sheet=sheet)
    return number


def test_removed_sheets_are_not_counted(store):
    batch = store.new_batch()
    add(store, batch, "removed")
    assert store.batches() == [] and store.sheets(batch) == []
    add(store, batch, "entered")
    assert store.batch(batch)["counts"] == {"entered": 1}
