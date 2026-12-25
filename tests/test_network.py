"""The line to the ERP breaks at every step of a sheet. No sheet may be entered twice, or be called wrong because of the line, and all goes on when the line is back.
Needs Chrome. All values are made up."""
from __future__ import annotations

import copy
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from packflow import engine, inbox, paths, settings
from packflow.erp import ErpSettings, Session, StopBatch
from packflow.sheet import Row
from packflow.store import Store
from practice_erp.server import PracticeErp
from tests.fakes import HEAD, until
from tests.test_erp import sheet

ALL = "."
BY_HAND = {"no": "DEMO-IPL-09999", "job": "DEMO-JOB-00001", "ref": "123456700-T10554-ABC-R0SE-551", "style": "T10554-ABC-R0SE-551", "order": "DEMO-ION-00001", "supplier": "DEMO GARMENTS", "quantity": 426, "rows": []}


A, B, C = "123456700", "123456800", "123457100"
SHEETS = {A: sheet(), C: replace(sheet(), order=C, style="T50S15-ABC-LOTUS-51"),
          B: replace(sheet(), order=B, style="T20S15-ABC-LILY-552(154)", colour="RED-BLACK", total=90, rows=[Row(1, 3, "44/46", 3, 20, 60, 6000, 5000), Row(4, 4, "48/50", 1, 30, 30, 9000, 8000)])}


@pytest.fixture
def erp():
    server = PracticeErp(delay_ms=30, mode="embed").start()
    yield server
    server.cut = ""
    server.shutdown()


@pytest.fixture
def session(erp, tmp_path):
    with Session(ErpSettings(erp.address, "supplier", "maker", "demo", profile_dir=tmp_path / "profile"), practice=False, headless=True, patience=2) as s:
        yield s


def break_at(erp, s, step, pattern=ALL, times=10_000, mute=False):
    """The line breaks when the program comes to this step."""
    plain = getattr(s, step)

    def broken(*args, **more):
        setattr(s, step, plain)
        erp.cut, erp.cuts, erp.mute = pattern, times, mute
        return plain(*args, **more)
    setattr(s, step, broken)


@pytest.mark.parametrize("mute", [False, True], ids=["breaks", "no answer"])
@pytest.mark.parametrize("step", ["_open_list", "_look_before", "_open_order", "_to_entry"])
def test_a_line_that_breaks_before_save_is_no_fault_of_the_sheet(erp, session, step, mute):
    break_at(erp, session, step, mute=mute)
    try:
        got = session.enter(sheet())
        assert got.state == "entered" and not erp.broken                  # this step needed nothing from the ERP any more
    except StopBatch as stop:
        assert stop.passing and "internet connection" in str(stop) and erp.save_requests == 0
        erp.cut = ""
        assert session.enter(sheet()).state == "entered"
    assert erp.save_requests == len(erp.saved) == 1


@pytest.mark.parametrize("mute", [False, True], ids=["breaks", "no answer"])
def test_an_entry_is_never_overlooked_because_the_list_did_not_come(erp, session, mute):
    """A person has entered this order by hand. The page of the list opens, but its lines get lost on the way: it looks like an empty list."""
    erp.saved.append(dict(BY_HAND))
    erp.cut, erp.cuts, erp.mute = "/api/saved", 1, mute
    with pytest.raises(StopBatch, match="internet connection") as stop:
        session.enter(sheet())
    assert stop.value.passing and erp.save_requests == 0
    erp.cut = ""
    got = session.enter(sheet())
    assert got.state != "entered" and "already" in got.reason and erp.save_requests == 0


def test_an_order_is_not_called_unknown_because_the_orders_did_not_come(erp, session):
    erp.cut, erp.cuts = "/api/orders", 1
    with pytest.raises(StopBatch, match="internet connection") as stop:
        session.enter(sheet())
    assert stop.value.passing
    assert session.enter(sheet()).state == "entered"


@pytest.mark.parametrize("what", ["/api/saved", "/api/orders"])
def test_lists_that_did_not_come_are_not_taken_for_empty(erp, session, what):
    erp.cut, erp.cuts = what, 1
    with pytest.raises(StopBatch, match="internet connection"):
        session.known()
    known = session.known()
    assert "123456700" in known.orders and known.entries


@pytest.mark.parametrize("mute", [False, True], ids=["breaks", "no answer"])
@pytest.mark.parametrize("step", ["_order_info", "_save"])                # after the order's details nothing is needed from the ERP until SAVE
def test_a_line_that_breaks_at_save_is_never_a_second_save(erp, session, step, mute):
    """Nobody knows then whether the ERP has it: the sheet is unclear, and SAVE is not pressed again."""
    break_at(erp, session, step, mute=mute)
    got = session.enter(sheet())
    assert got.state == "unsure" and erp.save_requests == 0 and len([p for p in erp.broken if "Save" in p]) == 1


@pytest.mark.parametrize("login", ["LoginIndex", "SupplierLogin", "Login/Check"])
@pytest.mark.parametrize("mute", [False, True], ids=["breaks", "no answer"])
def test_a_line_that_breaks_while_signing_in_is_no_wrong_password(erp, session, login, mute):
    erp.cut, erp.cuts, erp.mute = login, 10_000, mute
    with pytest.raises(StopBatch, match="internet connection") as stop:
        session.enter(sheet())
    assert stop.value.passing and erp.save_requests == 0
    erp.cut = ""
    assert session.enter(sheet()).state == "entered" and erp.save_requests == 1


# --- quick, but never too quick ------------------------------------------------------------------------------------------------

def test_the_list_read_after_a_save_serves_the_next_sheet_and_hides_nothing(erp, session):
    """The list is loaded once between two sheets, not twice. It still shows only the last order then: an entry that a person made for the next one has to be found all the same."""
    by_hand = dict(BY_HAND, job="DEMO-JOB-00005", ref="123457100-T50S15-ABC-LOTUS-51", style="T50S15-ABC-LOTUS-51")
    erp.saved.append(by_hand)
    loads = []
    session.page.on("request", lambda r: loads.append(r.url) if r.url.endswith("JobPackingListMainIndex") else None)
    assert session.enter(SHEETS[A]).state == "entered"
    before = len(loads)
    got = session.enter(SHEETS[C])
    assert "already" in got.reason and len(loads) == before and erp.save_requests == 1
    assert session.enter(SHEETS[B]).state == "entered" and erp.save_requests == 2


@pytest.mark.parametrize("delay", [10, 1200])
def test_it_waits_for_the_answers_and_not_for_a_time(erp, session, delay):
    erp.delay_ms, session.patience = delay, 10
    begin = time.monotonic()
    assert [session.enter(SHEETS[o]).state for o in (A, B)] == ["entered"] * 2 and erp.save_requests == 2
    assert time.monotonic() - begin < (16 if delay < 100 else 60)


# --- the whole program: a batch goes on by itself ---------------------------------------------------------------------------------


@pytest.fixture
def batch(erp, tmp_path, monkeypatch):
    """The real engine and the real ERP part, a made-up reader. The program tries again after half a second instead of five minutes."""
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(engine, "AGAIN", 0.5)
    settings.save(settings.changed(settings.Settings(), {"erp_url": erp.address, "user": "maker", "password": "demo", "login": "supplier", "browser": "chrome", "practice": False, "over_percent": 10,
                                                         "look_first": False}))
    sessions = []

    def session(chosen):
        sessions.append(Session(engine.for_erp(ErpSettings, chosen), chosen.practice, headless=True, patience=2))
        erp.new_session(sessions[-1])
        return sessions[-1]

    def read(path, orders=None):
        return SimpleNamespace(sheet=copy.deepcopy(SHEETS[path.read_bytes()[len(HEAD):].decode()]), retake=None, page=path, row_boxes=[(10, 20, 300, 40)] * 3)
    erp.new_session = lambda s: None
    store = Store(paths.database())
    made = engine.Engine(store, inbox.Inbox(settle=0), lambda: engine.Parts(read, session, StopBatch, lists_orders=True))

    def go(*orders):
        for n, order in enumerate(orders):
            paths.free_name(paths.inbox(), f"p{n}.jpg").write_bytes(HEAD + order.encode())
        made.start()
    yield SimpleNamespace(engine=made, store=store, go=go, sessions=sessions, states=lambda: [s["state"] for s in store.sheets(1)])
    erp.cut = ""
    made.close()
    store.close()


def break_once_at(erp, step, order, mute=False):
    """The line goes down when the program comes to this step of this order, in whichever ERP window."""
    left = [1]

    def new(s):
        plain = getattr(s, step)

        def broken(wanted, *more):
            if left and wanted.order == order:
                left.clear()
                erp.cut, erp.cuts, erp.mute = ALL, 10_000, mute
            return plain(wanted, *more)
        setattr(s, step, broken)
    erp.new_session = new


@pytest.mark.parametrize("step", ["_open_order", "_order_info"])
def test_a_batch_goes_on_by_itself_when_the_line_is_back(erp, batch, step):
    if step == "_order_info":                                               # and this sheet looks as if SAVE had been pressed on a dead line
        erp.mode = "embed"
    break_once_at(erp, step, B)
    batch.go(A, B, C)
    until(lambda: erp.broken and batch.engine.stopped_by, 60)
    assert "internet connection" in batch.engine.stopped_by and "skipped" not in batch.states()
    erp.cut = ""
    until(lambda: batch.engine.mode == "idle", 90)
    if step == "_open_order":
        assert batch.states() == ["entered"] * 3 and erp.save_requests == 3
    else:
        assert batch.states() == ["entered", "unsure", "entered"] and erp.save_requests == 2       # it never reached the ERP; a person looks, SAVE is not pressed again
    refs = [s["ref"][:9] for s in erp.saved]
    assert len(refs) == len(set(refs))


def test_one_order_whose_page_never_comes_does_not_hold_up_the_others(erp, batch):
    erp.cut, erp.cuts = "JobNo=DEMO-JOB-00002", 10_000
    batch.go(A, B, C)
    until(lambda: batch.store.sheets(1) and batch.engine.mode == "idle", 120)
    assert batch.states() == ["entered", "skipped", "entered"] and erp.save_requests == 2
    [problem] = batch.store.sheets(1)[1]["problems"]
    assert "broke off 3 times" in problem["text"] and "Nothing was saved" in problem["text"]


def test_a_save_whose_answer_got_lost_is_found_later_and_not_pressed_again(erp, batch):
    """The ERP has the sheet, but the line broke before it could say so, and it stayed down while the program looked at the list."""
    saves = erp.saved

    class Saved(list):
        def append(self, row):
            super().append(row)
            if row["ref"].startswith(B):
                erp.mode, erp.cut, erp.cuts = "embed silent_save", ALL, 10_000
    erp.saved = Saved(saves)
    batch.go(A, B, C)
    until(lambda: "unsure" in batch.states(), 60)
    erp.mode, erp.cut = "embed", ""
    until(lambda: batch.states() == ["entered"] * 3, 90)
    assert erp.save_requests == 3 and [s["ref"][:9] for s in erp.saved] == [A, B, C]
