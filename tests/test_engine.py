"""Batches with a made-up reader and ERP."""
import pytest

from packflow import engine, inbox, paths, settings
from packflow.inbox import Refused
from packflow.store import Store
from tests.fakes import HEAD, World, until

A, B, C, D = "100000001", "100000002", "100000003", "100000004"


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path))
    started = []

    class Run:
        def __init__(self, practice=False, ship="ask"):
            self.world = World()
            settings.save(settings.changed(settings.Settings(), {"erp_url": "http://erp.example", "user": "someone", "password": "made-up-pass",
                          "login": "supplier", "browser": "chrome", "ship": ship, "practice": practice, "over_percent": 10}))
            self.store = Store(paths.database())
            self.engine = engine.Engine(self.store, inbox.Inbox(settle=0), self.world.parts)
            started.append(self)

        def photos(self, *texts):
            for n, text in enumerate(texts):
                paths.free_name(paths.inbox(), f"p{n}.jpg").write_bytes(HEAD + text.encode())

        def go(self, *texts):
            self.photos(*texts)
            self.engine.start()

        def wait(self, mode="idle"):
            until(lambda: self.engine.mode == mode)

        def states(self, batch=None):
            return [s["state"] for s in self.store.sheets(batch or self.engine.batch)]

        def ids(self):
            return [s["id"] for s in self.store.sheets(self.engine.batch)]

        def at(self, place, order):
            until(lambda: (place, order) in self.world.reached)
    yield Run
    for r in started:
        for gate in r.world.gates.values():
            gate.set()
        until(lambda: not r.store.in_state("saving"))
        r.engine.close()
        r.store.close()


def test_normal_batch(run):
    r = run()
    r.go(A, B, C)
    r.wait()
    assert r.world.saved == [A, B, C] and r.states() == ["entered"] * 3
    assert r.store.batch(1)["state"] == "finished" and not list(paths.inbox().iterdir())
    assert r.store.sheets(1)[0]["erp_no"] == "PK-1" and len(r.world.sessions) == 1
    with pytest.raises(Refused):
        r.engine.start()


def test_bad_sheets_never_stop_the_batch(run):
    r = run()
    r.go(A, B + " wrong", "100000666", C + " blurred", "100000005 crash", "100000777", "100000006 noship", D)
    r.wait()
    assert r.states() == ["entered", "skipped", "skipped", "retake", "skipped", "unsure", "skipped", "entered"]
    assert r.world.saved == [A, D]
    problem = r.store.sheets(1)[1]["problems"][0]
    assert problem["row"] == 1 and problem["text"].startswith("Carton 4: gross 9.000 and net 7.400")
    assert r.store.sheets(1)[6]["problems"][0]["text"] == "The sheet does not say Sea or Air"


def test_reader_stays_one_sheet_ahead(run):
    r = run()
    gate = r.world.hold("type", A)
    r.go(A, B, C)
    r.at("type", A)
    until(lambda: r.states() == ["entering", "ready", "waiting"])
    gate.set()
    r.wait()


def test_pause_and_resume(run):
    r = run()
    gate = r.world.hold("save", A)
    r.go(A, B)
    r.at("save", A)
    r.engine.pause()
    gate.set()
    r.wait("paused")
    assert r.world.saved == [A] and r.states()[0] == "entered"
    r.engine.resume()
    r.wait()
    assert r.world.saved == [A, B]


def test_stop_leaves_the_rest_for_the_next_start(run):
    r = run()
    gate = r.world.hold("save", A)
    r.go(A, B, C)
    r.at("save", A)
    r.engine.stop()
    gate.set()
    r.wait()
    assert r.states() == ["entered", "waiting", "waiting"] and r.store.batch(1)["state"] == "stopped"
    r.go(D)
    r.wait()
    assert r.world.saved == [A, B, C, D] and r.states(1) == ["entered"] and r.states(2) == ["entered"] * 3


def test_skip(run):
    r = run()
    typing, reading = r.world.hold("type", A), r.world.hold("read", B)
    r.go(A, B, C, D)
    r.at("type", A)
    r.at("read", B)
    for sheet in r.ids()[:3]:          # being typed, being read, waiting
        r.engine.skip(sheet)
    typing.set()
    reading.set()
    r.wait()
    assert r.world.saved == [D] and r.states() == ["skipped"] * 3 + ["entered"]
    assert r.store.sheets(1)[0]["problems"][0]["text"] == "Skipped by you"


def test_a_save_cannot_be_skipped_or_closed(run):
    r = run()
    gate = r.world.hold("save", A)
    r.go(A)
    r.at("save", A)
    with pytest.raises(Refused):
        r.engine.skip(r.ids()[0])
    with pytest.raises(Refused):
        r.engine.close()
    gate.set()
    r.wait()
    assert r.states() == ["entered"]


def test_closing_before_the_save_saves_nothing(run):
    r = run()
    gate = r.world.hold("type", A)
    r.go(A)
    r.at("type", A)
    import threading
    threading.Timer(0.2, gate.set).start()
    r.engine.close()
    assert r.world.saved == [] and r.states() == ["waiting"]


def test_power_cut_during_a_save(run):
    r = run()
    gate = r.world.hold("save", A)
    r.go(A, B)
    r.at("save", A)
    after = World()
    store = Store(paths.database())
    second = engine.Engine(store, inbox.Inbox(settle=0), after.parts)
    assert [s["state"] for s in store.sheets(1)] == ["unsure", "waiting"] and second.mode == "idle"
    second.start()
    until(lambda: second.mode == "idle")
    assert after.saved == [B]
    second.found_in_erp(store.sheets(1)[0]["id"], False)
    second.start()
    until(lambda: second.mode == "idle")
    assert after.saved == [B, A]
    second.close()
    gate.set()
    until(lambda: r.engine.typing is None)
    store.close()


def test_same_photo_and_same_order_are_reported(run):
    r = run()
    r.go(A, A, A + " ")
    r.wait()
    assert r.world.saved == [A] and r.states() == ["entered", "skipped", "skipped"]
    texts = [s["problems"][0]["text"] for s in r.store.sheets(1)[1:]]
    assert texts[0].startswith("The same photo") and texts[1] == f"Order {A} was already entered in batch 1, sheet 1"
    r.go(A)
    r.wait()
    assert r.world.saved == [A] and r.states(2) == ["skipped"]


def test_practised_sheets_can_be_entered_for_real(run):
    r = run(practice=True)
    r.go(A, B)
    r.wait()
    assert r.states() == ["practised"] * 2 and r.world.saved == []
    with pytest.raises(Refused):
        r.engine.enter_for_real(1)
    import dataclasses
    settings.save(dataclasses.replace(settings.load(), practice=False))
    r.engine.enter_for_real(1)
    r.wait()
    assert r.states() == ["entered"] * 2 and r.world.saved == [A, B]


def test_what_only_a_person_can_fix_pauses_the_batch(run):
    r = run()
    r.world.login_fails = "The ERP did not accept the password"
    r.go(A)
    r.wait("paused")
    assert r.engine.stopped_by == "The ERP did not accept the password" and r.states() == ["ready"]
    r.world.login_fails = ""
    r.engine.resume()
    r.wait()
    assert r.world.saved == [A]


def test_stop_batch_during_a_save_is_unsure(run):
    r = run()
    r.go("100000888", A)
    r.wait("paused")
    assert r.states()[0] == "unsure" and "made-up-pass" not in r.engine.stopped_by
    r.engine.resume()
    r.wait()
    assert r.world.saved == [A]


def test_try_again_with_a_new_photo(run):
    r = run()
    r.go(A + " blurred")
    r.wait()
    photo = inbox.keep(paths.batch(1), "better.jpg", HEAD + A.encode())
    r.engine.retry(r.ids()[0], photo)
    r.wait()
    assert r.world.saved == [A] and r.states() == ["entered"]
    with pytest.raises(Refused):
        r.engine.retry(r.ids()[0])


def test_removed_sheet_keeps_its_file(run):
    r = run()
    r.go(A + " blurred")
    r.wait()
    r.engine.remove(r.ids()[0])
    assert r.states() == [] and len(list(paths.batch(1).iterdir())) == 1


def test_ship_mode_from_settings(run):
    r = run(ship="sea")
    r.go(A + " noship")
    r.wait()
    assert r.world.saved == [A] and r.store.sheets(1)[0]["sheet"]["ship"] == "SEA"


def test_missing_parts_and_settings_are_said(run, monkeypatch):
    r = run()
    r.photos(A)
    settings.save(settings.Settings(practice=False))
    with pytest.raises(Refused, match="ERP address and the user name and the password"):
        r.engine.start()

    def missing():
        raise Refused("The photo reader is not available yet")
    r.engine._load_parts = missing
    with pytest.raises(Refused, match="not available yet"):
        r.engine.start()
    assert len(list(paths.inbox().iterdir())) == 1


def test_settings_for_the_erp(run):
    from packflow.erp import ErpSettings
    run(ship="air")
    made = engine.for_erp(ErpSettings, settings.load())
    assert (made.address, made.password, made.browser, made.difference_percent, made.ship_default) == ("http://erp.example", "made-up-pass", "chrome", 10, "AIR")


def test_reader_that_cannot_work_is_told_once(run):
    r = run()
    r.world.no_reader = "The files for reading handwriting are missing. Install the program again."
    r.photos(A, B)
    with pytest.raises(Refused, match="Install the program again"):
        r.engine.start()
    assert len(list(paths.inbox().iterdir())) == 2 and r.store.batches() == []
    r.world.no_reader = ""
    gate = r.world.hold("read", A)
    r.engine.start()
    r.at("read", A)
    assert r.world.loaded == 1 and r.engine.is_busy()
    r.world.no_reader = "The reader is broken"
    gate.set()
    r.wait("paused")
    assert r.states() == ["waiting", "waiting"] and r.engine.stopped_by == "The reader is broken" and r.engine.is_busy()
    with pytest.raises(Refused, match="broken"):
        r.engine.resume()
    r.world.no_reader = ""
    r.engine.resume()
    r.wait()
    assert r.world.saved == [A, B] and not r.engine.is_busy()


def test_a_photo_still_being_read_after_stop_counts_as_busy(run):
    r = run()
    gate = r.world.hold("read", A)
    r.go(A)
    r.at("read", A)
    r.engine.stop()
    r.wait()
    assert r.engine.is_busy()
    gate.set()
    until(lambda: not r.engine.is_busy())
    r.engine.end()
    with pytest.raises(Refused, match="starting again"):
        r.engine.start()
