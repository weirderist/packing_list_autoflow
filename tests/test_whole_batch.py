"""A whole batch: the real engine and the real ERP code against the practice ERP. Only the reading is made up. Needs Chrome."""
import copy
import time
from types import SimpleNamespace

import pytest
from dataclasses import replace

from packflow import correct, paths, settings
from packflow.engine import Engine, Parts, for_erp
from packflow.erp import ErpSettings, Session, StopBatch
from packflow.inbox import Inbox
from packflow.store import Store
from practice_erp.server import PracticeErp
from test_erp import sheet


def wrong_weight():
    bad = copy.deepcopy(sheet())
    bad.rows[2].gross += 200
    return bad


@pytest.fixture
def office(tmp_path, monkeypatch):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path))
    erp = PracticeErp(delay_ms=50).start()
    sheets = {"a.jpg": wrong_weight(), "b.jpg": sheet(), "c.jpg": replace(sheet(), order="999999999"), "d.jpg": sheet()}
    for name in sheets:
        (paths.inbox() / name).write_bytes(b"\xff\xd8\xff" + name.encode())
    chosen = settings.Settings(erp_url=erp.address, user="maker", sealed=settings.seal("demo"), practice=False, look_first=False)
    parts = Parts(lambda photo: SimpleNamespace(sheet=copy.deepcopy(sheets[photo.name]), retake=None, page=None, row_boxes=[]),
                  lambda s: Session(for_erp(ErpSettings, s), s.practice, headless=True, patience=6), StopBatch)
    engine = Engine(Store(paths.database()), Inbox(settle=0), lambda: parts, lambda: office.chosen)
    office = SimpleNamespace(erp=erp, engine=engine, chosen=chosen)
    yield office
    engine.close()
    engine.store.close()
    erp.shutdown()


def finish(engine):
    end = time.monotonic() + 50
    while engine.mode != "idle":
        assert time.monotonic() < end and not engine.stopped_by, (engine.mode, engine.stopped_by, engine.store.sheets(engine.batch))
        time.sleep(0.1)
    return {s["name"]: (s["state"], " ".join(p["text"] for p in s["problems"]), s["erp_no"]) for s in engine.store.sheets(engine.batch)}


def test_only_the_good_sheet_is_saved_and_only_once(office):
    office.engine.start()
    got = finish(office.engine)
    assert got["b.jpg"] == ("entered", "", "DEMO-IPL-00001"), got
    assert got["a.jpg"][0] == "already" and "was already entered in batch 1, sheet 2" in got["a.jpg"][1]          # the same order with a wrong weight: settled by b
    assert got["c.jpg"][0] == "no_order" and "is not in the ERP" in got["c.jpg"][1]
    assert got["d.jpg"][0] == "already" and "already entered" in got["d.jpg"][1]
    assert office.erp.save_requests == 1 and office.erp.saved[0]["quantity"] == 426


def test_the_erp_settles_an_unclear_order_number(office):
    """The list is copied once, before the first photo is read."""
    seen = []

    def read_photo(photo, orders=None):
        seen.append(len(orders or {}))
        unclear = replace(sheet(), doubts=[] if "123456700" in (orders or {}) else ["order number"])
        return SimpleNamespace(sheet=unclear, retake=None, page=None, row_boxes=[])
    office.engine._load_parts = lambda: Parts(read_photo, lambda s: Session(for_erp(ErpSettings, s), s.practice, headless=True, patience=6), StopBatch, lists_orders=True)
    office.engine.start()
    got = finish(office.engine)
    assert seen == [7] * 4 and sorted(s for s, _, _ in got.values()) == ["already", "already", "already", "entered"], got
    assert office.erp.save_requests == 1


def test_practice_first_then_for_real(office):
    office.chosen = settings.replace(office.chosen, practice=True)
    office.engine.start()
    got = finish(office.engine)
    assert got["b.jpg"][0] == "practised" and office.erp.save_requests == 0
    office.chosen = settings.replace(office.chosen, practice=False)
    office.engine.enter_for_real(office.engine.batch)
    assert finish(office.engine)["b.jpg"][0] == "entered" and office.erp.save_requests == 1


@pytest.mark.parametrize("meanwhile", ["", "signed in elsewhere", "window closed"])
def test_after_an_answer_the_sheet_goes_in_through_the_open_window(office, meanwhile):
    asked = replace(sheet(), rows=[replace(r, doubts=["net weight"] if i == 2 else []) for i, r in enumerate(sheet().rows)])
    office.engine._load_parts = lambda: Parts(lambda photo, orders=None: SimpleNamespace(sheet=copy.deepcopy(asked), retake=None, page=None, row_boxes=[]),
                                              lambda s: Session(for_erp(ErpSettings, s), s.practice, headless=True, patience=6), StopBatch, lists_orders=True)
    for name in "bcd":
        (paths.inbox() / f"{name}.jpg").unlink()
    office.engine.start()
    assert finish(office.engine)["a.jpg"][0] == "skipped"
    end = time.monotonic() + 5
    while office.erp.login_tries < 1 and time.monotonic() < end:
        time.sleep(0.05)
    time.sleep(1)
    assert office.erp.login_tries == 1 and office.erp.logouts == 0 and len(office.erp.sessions) == 1      # still signed in
    if meanwhile == "signed in elsewhere":
        office.erp.sessions.clear()
    if meanwhile == "window closed":
        office.engine._erp.back = lambda: False
    record = office.engine.store.sheets(office.engine.batch)[0]
    form = correct.as_form(record)
    form["rows"][2]["seen"] = True                          # "This is right"
    assert office.engine.correct(record["id"], form)["ok"]
    assert finish(office.engine)["a.jpg"][0] == "entered" and office.erp.save_requests == 1
    end = time.monotonic() + 10
    while office.erp.sessions and time.monotonic() < end:
        time.sleep(0.05)
    assert not office.erp.sessions and office.erp.login_tries == (2 if meanwhile else 1)


def test_wrong_password_pauses_the_batch(office):
    office.chosen = settings.replace(office.chosen, sealed=settings.seal("wrong"))
    office.engine.start()
    end = time.monotonic() + 30
    while office.engine.mode != "paused" and time.monotonic() < end:
        time.sleep(0.1)
    assert "user name or password" in office.engine.stopped_by and office.erp.login_tries == 1 and not office.erp.saved
    office.engine.stop()


def close_when(office, there):
    """Close as soon as `there()`; gives back the seconds it took."""
    end = time.monotonic() + 30
    while not there():
        assert time.monotonic() < end, office.engine.mode
        time.sleep(0.02)
    began = time.monotonic()
    office.engine.close()
    assert not any(t.is_alive() for t in office.engine._threads)
    return time.monotonic() - began


def test_closing_while_a_sheet_is_typed_signs_out_and_saves_nothing(office):
    office.erp.delay_ms = 400
    office.engine.start()
    assert close_when(office, lambda: office.engine.typing and office.erp.sessions) < 10
    office.engine.store.tidy()                              # what the next start does
    states = {s["name"]: s["state"] for s in office.engine.store.sheets(office.engine.batch)}
    assert states["b.jpg"] == "waiting" and "unsure" not in states.values(), states
    assert office.erp.save_requests == 0 and office.erp.logouts == 1 and not office.erp.sessions


def test_closing_does_not_wait_for_an_erp_that_cannot_be_reached(office):
    office.chosen = settings.replace(office.chosen, erp_url="http://127.0.0.1:9/")
    office.engine.start()
    began = time.monotonic()
    assert close_when(office, lambda: time.monotonic() - began > 3) < 6
