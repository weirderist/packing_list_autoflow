"""Batches with a made-up reader and ERP."""
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from packflow import checks, correct, engine, inbox, paths, settings
from packflow.inbox import Refused
from packflow.known import Entry, Known
from packflow.sheet import BLANK, MISSED, PRINTED, Row
from packflow.store import Store, to_sheet
from tests.fakes import HEAD, NoPrint, StopBatch, World, lists, until

A, B, C, D = "100000001", "100000002", "100000003", "100000004"


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path))
    started = []

    class Run:
        def __init__(self, practice=False, look_first=False):
            self.world = World()
            settings.save(settings.changed(settings.Settings(), {"erp_url": "http://erp.example", "user": "someone", "password": "made-up-pass",
                          "login": "supplier", "browser": "chrome", "practice": practice, "over_percent": 10, "look_first": look_first}))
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


def test_a_clear_sheet_waits_for_one_look_when_that_is_chosen(run):
    r = run(look_first=True)
    r.go(A, B + " wrong")
    r.wait()
    assert r.states() == ["skipped", "skipped"] and r.world.saved == []
    clear, wrong = r.store.sheets(1)
    assert [p["text"] for p in clear["problems"]] == [engine.LOOK_FIRST] and engine.LOOK_FIRST not in [p["text"] for p in wrong["problems"]]
    form = correct.as_form(clear)
    assert form["unclear"] == [] and correct.judge(clear, form)[1]["ok"]          # nothing to type or to tick
    r.engine.correct(clear["id"], form)
    until(lambda: r.states()[0] == "entered")
    assert r.world.saved == [A]


def answer(r, number=0):
    """The person types the weight that could not be read."""
    record = r.store.sheets(r.engine.batch)[number]
    form = correct.as_form(record)
    form["rows"][1]["net"] = "8"
    assert r.engine.correct(record["id"], form)["ok"]


def test_the_erp_stays_open_while_a_person_answers(run):
    """Opening Chrome and signing in took longer than the entry itself. The window waits out of the way, so that it does not cover the question."""
    r = run()
    r.go(A, B + " wrong", C + " wrong")
    r.wait()
    until(lambda: r.world.moves == ["aside"])
    answer(r, 1)
    until(lambda: r.states() == ["entered", "entered", "skipped"] and r.world.moves == ["aside", "back", "aside"])
    answer(r, 2)
    until(lambda: r.world.moves == ["aside", "back", "aside", "back", "closed"])                # nothing is asked any more
    assert r.world.saved == [A, B, C] and r.world.tries == 1


@pytest.mark.parametrize("texts", [(A,), (A, B + " blurred")])
def test_the_erp_is_closed_at_once_when_no_answer_is_wanted(run, texts):
    r = run()
    r.go(*texts)
    r.wait()
    assert r.world.moves == ["closed"]


def test_the_erp_does_not_stay_open_for_long(run, monkeypatch):
    """The login is free again for the person, also when nobody answers."""
    monkeypatch.setattr(engine, "ASIDE", 0.3)
    r = run()
    r.go(A + " wrong")
    until(lambda: r.world.moves == ["aside", "closed"])
    assert r.engine.mode == "idle" and r.states() == ["skipped"]
    answer(r)
    until(lambda: r.states() == ["entered"])
    assert r.world.tries == 2 and r.world.saved == [A]


def test_an_open_erp_is_closed_when_the_question_is_gone(run):
    r = run()
    r.go(A + " wrong")
    until(lambda: r.world.moves == ["aside"])
    r.engine.remove(r.ids()[0])
    until(lambda: r.world.moves == ["aside", "closed"])


@pytest.mark.parametrize("change", [{"practice": True}, {"user": "another"}, {"erp_url": "http://other.example"}])
def test_an_open_erp_is_not_used_again_with_other_settings(run, change):
    """Above all practice mode: a session that was opened for saving must not enter a sheet that is only practised, nor the other way round."""
    r = run()
    r.go(A + " wrong")
    until(lambda: r.world.moves == ["aside"])
    settings.save(settings.replace(settings.load(), **change))
    answer(r)
    until(lambda: r.states() == ["practised" if "practice" in change else "entered"])
    assert r.world.tries == 2 and r.world.moves[:2] == ["aside", "closed"] and (r.world.saved, r.world.practised) == (([], [A]) if "practice" in change else ([A], []))


def test_practice_mode_turned_off_while_the_erp_is_open(run):
    r = run(practice=True)
    r.go(A + " wrong")
    until(lambda: r.world.moves == ["aside"])
    settings.save(settings.replace(settings.load(), practice=False))
    answer(r)
    until(lambda: r.states() == ["entered"])
    assert r.world.tries == 2 and r.world.saved == [A] and r.world.practised == []


def test_a_window_that_a_person_closed_meanwhile_is_opened_again(run):
    r = run()
    r.go(A + " wrong")
    until(lambda: r.world.moves == ["aside"])
    r.world.window_gone = True
    answer(r)
    until(lambda: r.states() == ["entered"])
    assert r.world.moves[:3] == ["aside", "back", "closed"] and r.world.tries == 2 and not r.engine.stopped_by


def test_the_program_closes_an_erp_that_waits(run):
    r = run()
    r.go(A + " wrong")
    until(lambda: r.world.moves == ["aside"])
    r.engine.close()
    assert r.world.moves == ["aside", "closed"] and not any(t.is_alive() for t in r.engine._threads)


def test_the_erp_is_opened_while_the_first_photo_is_read(run):
    r = run()
    gate = r.world.hold("read", A)
    r.go(A, B)
    until(lambda: r.world.signed_in == 1)
    assert r.states() == ["reading", "waiting"]
    gate.set()
    r.wait()
    assert r.world.saved == [A, B] and r.world.tries == r.world.signed_in == 1


def test_an_erp_that_cannot_be_opened_pauses_before_the_photo_is_read_and_is_asked_once(run):
    r = run()
    r.world.login_fails = "The ERP refused the password"
    gate = r.world.hold("read", A)
    r.go(A)
    r.wait("paused")
    assert r.engine.stopped_by == "The ERP refused the password" and r.world.tries == 1
    gate.set()
    r.world.login_fails = ""
    r.engine.resume()
    until(lambda: r.states() == ["entered"])
    assert r.world.tries == 2


def test_a_sheet_that_is_written_in_another_way_is_told_so_first(run):
    """Four suppliers write the values in an order of their own: no line was clear, and the person got a long list of small problems."""
    r = run()
    r.go(A + " strange", B + " wrong")
    r.wait()
    strange, wrong = r.store.sheets(1)
    assert strange["state"] == "skipped" and strange["problems"][0]["text"] == engine.OTHER_FORM and len(strange["problems"]) > 3
    assert engine.OTHER_FORM not in [p["text"] for p in wrong["problems"]]


def test_bad_sheets_never_stop_the_batch(run):
    r = run()
    r.go(A, B + " wrong", "100000666", C + " blurred", "100000005 crash", "100000777", "100000006 noship", D)
    r.wait()
    assert r.states() == ["entered", "skipped", "skipped", "retake", "skipped", "unsure", "skipped", "entered"]
    assert r.world.saved == [A, D]
    problem = r.store.sheets(1)[1]["problems"][0]
    assert problem["row"] == 1 and problem["text"].startswith("Carton 4: gross 9.000 and net 7.400")
    assert r.store.sheets(1)[6]["problems"][0]["text"] == engine.NO_SHIP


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
    assert r.states() == ["entered", "waiting", "waiting"] and r.store.batch(1)["state"] == "queued"
    r.go(D)
    r.wait()
    assert r.world.saved == [A, B, C, D] and r.states(1) == ["entered"] * 3 and r.states(2) == ["entered"]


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
    assert r.world.saved == [A] and r.states() == ["entered", "already", "already"]
    texts = [s["problems"][0]["text"] for s in r.store.sheets(1)[1:]]
    assert texts[0].startswith("The same photo") and texts[1] == f"Order {A} was already entered in batch 1, sheet 1"
    r.go(A)
    r.wait()
    assert r.world.saved == [A] and r.states(2) == ["already"]


def test_a_second_delivery_is_asked_and_never_called_already_entered(run):
    """Found by a review, 28 Dec 2026: the second list of an order in the same colour was set aside as "already entered" whatever its pieces, and nobody looks at those."""
    r = run()
    real = r.world.read_photo

    def read(path, orders=None):
        out = real(path, orders)
        if path.read_bytes().endswith((b" second", b" second unclear")):
            out.sheet.rows, out.sheet.total = [Row(1, 3, "46", 3, 7, 21, 5000, 4000)], 21
        if path.read_bytes().endswith(b" by air"):
            out.sheet.ship = "AIR"
        return out

    r.world.read_photo = read
    r.go(A, A + " second", A + " by air")
    r.wait()
    assert r.world.saved == [A] and r.states() == ["entered", "skipped", "skipped"]
    texts = [s["problems"][0]["text"] for s in r.store.sheets(1)[1:]]
    assert texts[0] == f"Order {A} is already in the ERP (PK-1, 90 pieces), but this sheet has 21 pieces. If it is another delivery, press Enter as new packing list"
    assert "(PK-1, 90 pieces by SEA), but this sheet has 90 pieces by AIR" in texts[1]
    r.engine.enter_as_new(r.store.sheets(1)[1]["id"])
    r.engine.start()
    r.wait()
    assert r.world.saved == [A, A] and r.states() == ["entered", "entered", "skipped"]
    r.go(A + " second")                                                   # the same delivery once more
    r.wait()
    assert r.world.saved == [A, A] and r.states(2) == ["already"]


def test_an_entered_order_is_set_aside_even_when_the_sheet_is_not_clear(run):
    """Nobody must correct a sheet that is in the ERP already. The office took one piece out of it."""
    r = run()
    r.world.known = lists(f"{A} {B} {C}", x100000001=89, x100000002=20)
    r.go(A + " unclear", B + " unclear", C + " unclear")
    r.wait()
    assert r.states() == ["already", "skipped", "skipped"] and r.world.looked_up == [A, B, C] and r.world.saved == [] and r.world.copied == 1
    texts = [s["problems"][0]["text"] for s in r.store.sheets(1)]
    assert texts[0] == f"Order {A} is already in the ERP: PK-77, 89 pieces. This sheet has 90"
    assert "another delivery" in texts[1] and "could not be read clearly" in texts[2]
    assert len(r.store.sheets(1)[1]["problems"]) == 2                    # what was not clear is still told


def test_an_order_that_the_erp_takes_nothing_for_is_said_before_any_question(run):
    """29 December 2026: the office compared a whole sheet, and only then the ERP had nothing left to pack for its order."""
    r = run()
    r.world.known, r.world.nothing_left = lists(f"{A} {B}"), {A}
    r.go(A + " unclear", B + " unclear")
    r.wait()
    assert r.states() == ["skipped", "skipped"] and r.world.looked_up == [A, B] and r.world.saved == []
    blocked, other = r.store.sheets(1)
    assert [p["text"] for p in blocked["problems"]] == ["The ERP has nothing left to pack"]
    assert "could not be read clearly" in other["problems"][0]["text"]


def test_an_order_with_several_colours_is_left_to_the_person(run):
    r = run()
    r.world.known, r.world.colours = lists(A, x100000001=90), 2
    r.go(A + " unclear")
    r.wait()
    assert r.states() == ["skipped"] and r.world.looked_up == [A]


def test_an_order_that_is_made_later_is_entered_by_itself(run):
    r = run()
    r.world.known = lists(B)
    r.go(A, B)
    r.wait()
    assert r.states() == ["no_order", "entered"] and r.world.saved == [B] and r.world.typed[0][0].order == B       # no time was lost in the ERP
    assert "not in the ERP" in r.store.sheets(1)[0]["problems"][0]["text"]
    r.engine.retry(r.store.sheets(1)[0]["id"])                           # the person lets the program look again: a fresh list, still not there
    r.wait()
    assert r.states(1) == ["no_order", "entered"] and r.world.copied == 2
    r.world.known = lists(f"{A} {B} {C}")
    r.engine._known_from = r.engine._known_from[0], time.monotonic() - engine.RECENT - 1
    r.go(C)                                                              # the next batch copies the lists, and A goes with it
    until(lambda: sorted(r.world.saved) == [A, B, C])
    r.wait()
    assert r.states(1) == ["entered", "entered"]


def test_looking_again_keeps_what_a_person_has_corrected(run):
    r = run()
    r.world.known = lists(D)
    r.go(A + " wrong", B, C)
    r.wait()
    assert r.states() == ["no_order"] * 3
    first = r.store.sheets(1)[0]
    form = correct.as_form(first)
    form["rows"][1]["net"] = "8"
    assert r.engine.correct(first["id"], form)["ok"]
    r.wait()
    assert r.states() == ["no_order"] * 3 and r.store.sheets(1)[0]["by_hand"]
    r.world.known = lists(f"{A} {C} {D}")
    r.engine.look_again()
    until(lambda: r.states() == ["entered", "no_order", "entered"])
    r.wait()
    assert sorted(r.world.saved) == [A, C]


def test_without_the_lists_everything_goes_on_as_before(run):
    r = run()
    r.world.known = "broken"
    r.go(A, B + " unclear")
    r.wait()
    assert r.states() == ["entered", "skipped"] and r.world.saved == [A]


def test_lists_that_do_not_come_again_leave_the_old_ones(run):
    """26 Dec: the ERP window was closed while the lists were read. After that the program believed that the ERP had no orders and no entries."""
    r = run()
    r.world.known = lists(A + " " + B)
    r.go(A)
    r.wait()
    before = r.engine.known
    r.world.known, r.engine._known_from = "broken", (r.engine._known_from[0], -1e9)
    copied = r.world.copied
    r.go(B)
    r.wait()
    assert r.world.copied > copied and r.engine.known == before and before.orders and r.world.saved == [A, B]


def test_an_unclear_save_is_settled_by_the_list(run):
    r = run()
    r.world.known = lists("100000777 100000888 " + A)
    r.go("100000777")
    r.wait()
    assert r.states(1) == ["unsure"]
    r.world.known = lists("100000777 " + A, x100000777=90)
    r.engine._known_from = None, 0.0
    r.go(A)
    r.wait()
    done = r.store.sheets(1)[0]
    assert (done["state"], done["erp_no"], done["problems"]) == ("entered", "PK-77", []) and r.world.saved == [A]


def test_an_unclear_save_of_an_earlier_batch_is_looked_for_after_the_next_sheet(run):
    """2 January 2027: the ERP window was closed while the program waited after SAVE. The office went on with another photo, and the lists were still fresh, so the first sheet stayed unclear for good."""
    r = run()
    r.world.known = lists("100000777 100000888 " + A)
    r.go("100000888")                                                   # the window is closed during this save
    r.wait("paused")
    assert r.states(1) == ["unsure"]
    r.world.known, copied = lists("100000888 " + A, x100000888=90), r.world.copied
    r.engine.stop()
    r.wait()
    assert r.states(1) == ["unsure"]
    r.go(A)
    r.wait()
    assert r.states(1) == ["entered"] and r.world.saved == [A] and r.world.copied == copied + 1


def test_another_quantity_in_the_list_does_not_settle_an_unclear_save(run):
    r = run()
    r.world.known = lists("100000777 " + A)
    r.go("100000777")
    r.wait()
    r.world.known = lists("100000777 " + A, x100000777=80)
    r.engine._known_from = None, 0.0
    r.go(A)
    r.wait()
    assert r.states(1) == ["unsure"]


def test_a_second_unclear_photo_of_the_same_paper_is_dropped_when_the_first_is_entered(run):
    r = run()
    r.go(A + " unclear", B, A)
    r.wait()
    assert r.states() == ["already", "entered", "entered"] and r.world.saved == [B, A]
    assert r.store.sheets(1)[0]["problems"][0]["text"] == f"Order {A} was already entered in batch 1, sheet 3"
    r.go(B + " unclear")                                                 # and one that comes later
    r.wait()
    assert r.states(2) == ["already"]


def test_one_batch_is_started_and_the_others_wait(run):
    r = run()
    for text in (A, B, C):
        r.photos(text)
        r.engine.collect(now=True)
    gate = r.world.hold("type", B)
    r.engine.start_batch(2)
    r.at("type", B)
    with pytest.raises(Refused, match="not waiting"):
        r.engine.start_batch(2)
    r.engine.start_batch(3)                                              # joins while another one runs
    with pytest.raises(Refused, match="in the queue"):
        r.engine.start_batch(3)
    gate.set()
    r.wait()
    assert r.world.saved == [B, C] and r.store.batch_state(1) == "queued"
    r.engine.start_batch(1)
    r.wait()
    assert r.world.saved == [B, C, A]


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


def test_practice_mode_is_turned_off_with_the_same_yes_but_never_while_something_runs(run):
    import dataclasses
    r, asked = run(practice=True), []

    def turn_off():
        asked.append(1)
        settings.save(dataclasses.replace(settings.load(), practice=False))
    r.go(A)
    r.wait()
    gate = r.world.hold("read", B)
    r.go(B)
    r.at("read", B)
    with pytest.raises(Refused, match="Wait until they are done"):            # the open ERP session was opened for practice
        r.engine.enter_for_real(1, turn_off)
    gate.set()
    r.wait()
    with pytest.raises(Refused, match="no practised sheets"):
        r.engine.enter_for_real(77, turn_off)
    assert not asked and settings.load().practice and r.world.saved == []
    r.engine.enter_for_real(1, turn_off)
    r.wait()
    assert asked == [1] and r.world.saved == [A] and r.states(1) == ["entered"] and r.states(2) == ["practised"]


def test_what_only_a_person_can_fix_pauses_the_batch(run):
    r = run()
    r.world.login_fails = "The ERP did not accept the password"
    r.go(A)
    r.wait("paused")
    until(lambda: r.states() == ["ready"])                              # signing in begins while the photo is still read
    assert r.engine.stopped_by == "The ERP did not accept the password"
    r.world.login_fails = ""
    r.engine.resume()
    r.wait()
    assert r.world.saved == [A]


def test_a_login_in_use_is_tried_again_by_itself(run, monkeypatch):
    monkeypatch.setattr(engine, "AGAIN", 0.1)
    r = run()
    r.world.login_fails, r.world.login_busy = "Someone else is using this login", True
    r.go(A)
    # Nobody has pressed anything. The message comes a moment after the try, so both are waited for.
    until(lambda: r.world.tries >= 2 and r.engine.stopped_by == "Someone else is using this login" and r.states() == ["ready"], 15)
    r.world.login_fails = ""
    r.wait()
    assert r.world.saved == [A] and r.engine.stopped_by == "" and not r.engine.again_at


def test_a_wrong_password_is_not_tried_again(run, monkeypatch):
    monkeypatch.setattr(engine, "AGAIN", 0.1)
    r = run()
    r.world.login_fails = "The ERP did not accept the password"          # more tries could lock the login
    r.go(A)
    r.wait("paused")
    time.sleep(2.5)
    assert r.world.tries == 1 and r.engine.mode == "paused" and not r.engine.again_at


def test_stop_ends_the_waiting_for_the_erp(run, monkeypatch):
    r = run()
    r.world.login_fails, r.world.login_busy = "Someone else is using this login", True
    r.go(A)
    r.wait("paused")
    assert r.engine.again_at
    r.engine.stop()
    r.wait()
    assert not r.engine.again_at and r.world.saved == [] and r.world.tries == 1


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


def test_a_sheet_that_says_neither_sea_nor_air_goes_by_sea(run):
    """The owner, 29 December 2026: half of the sheets of the offices say nothing, and each of them was asked."""
    r = run()
    r.go(A + " saysnothing", B + " wrong", C)
    r.wait()
    assert r.states() == ["entered", "skipped", "entered"] and r.world.saved == [A, C]
    assert not any(p["code"] == "ship" for s in r.store.sheets(1) for p in s["problems"])


def test_a_sheet_on_which_sea_or_air_is_not_clear_always_asks(run):
    r = run()
    r.go(A + " noship")
    r.wait()
    assert r.states() == ["skipped"] and r.store.sheets(1)[0]["problems"] == [{"code": "ship", "text": engine.NO_SHIP, "row": None}] and not r.world.typed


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
    assert len(photos_kept()) == 1


def test_settings_can_be_saved_while_the_program_reads_them(tmp_path, monkeypatch):
    """Windows refuses to replace a file that is being read: Save in Settings failed now and then."""
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path))
    settings.save(settings.Settings(user="0"))
    end, faults = time.monotonic() + 1.5, []

    def read():
        while time.monotonic() < end:
            try:
                assert settings.load().user
            except Exception as e:
                faults.append(repr(e))
    readers = [threading.Thread(target=read) for _ in range(3)]
    for t in readers:
        t.start()
    number = 0
    while time.monotonic() < end:
        number += 1
        settings.save(settings.Settings(user=str(number)))
    for t in readers:
        t.join()
    assert not faults and settings.load().user == str(number)


def test_settings_for_the_erp(run):
    from packflow.erp import ErpSettings
    run()
    made = engine.for_erp(ErpSettings, settings.load())
    assert (made.address, made.password, made.browser, made.difference_percent) == ("http://erp.example", "made-up-pass", "chrome", 10)


def test_reader_that_cannot_work_is_told_once(run):
    r = run()
    r.world.no_reader = "The files for reading handwriting are missing. Install the program again."
    r.photos(A, B)
    with pytest.raises(Refused, match="Install the program again"):
        r.engine.start()
    assert len(photos_kept()) == 2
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


def test_a_batch_that_the_program_has_stopped_does_not_hold_up_the_update(run):
    """31 December 2026: "Press Update" was the way out, and Update could not be pressed because the batch was open. After the restart the batch is still there."""
    r = run()
    gate = r.world.hold("read", A)
    r.photos(A, B)
    r.engine.start()
    r.at("read", A)
    assert r.engine.holds_update()
    r.world.no_reader = "The list looks different"
    gate.set()
    r.wait("paused")
    until(lambda: not r.engine.holds_update())
    assert r.engine.stopped_by and r.engine.is_busy()
    r.engine.close()
    after, store = World(), Store(paths.database())
    second = engine.Engine(store, inbox.Inbox(settle=0), after.parts)
    assert [s["state"] for s in store.sheets(store.batches()[0]["id"])] == ["waiting", "waiting"]
    second.close()
    store.close()


def test_a_batch_that_a_person_has_paused_still_holds_up_the_update(run):
    r = run()
    gate = r.world.hold("read", A)
    r.photos(A, B)
    r.engine.start()
    r.at("read", A)
    r.engine.pause()
    gate.set()
    r.wait("paused")
    assert r.engine.holds_update()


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


# --- the queue

def photos_kept():
    """Wherever they are by now: still in the Inbox or already taken."""
    return [*paths.inbox().iterdir(), *paths.batch(1).iterdir()]


def batches(r):
    return [(b["id"], b["state"]) for b in reversed(r.store.batches())]


def upload(r, group, *texts):
    for n, text in enumerate(texts):
        r.engine.add(group, f"p{n}.jpg", HEAD + text.encode())
    return r.engine.all_added(group)


def test_every_upload_is_a_batch_and_the_first_one_goes_first(run):
    r = run()
    assert [upload(r, "one", A, B), upload(r, "two", C), upload(r, "three", D)] == [1, 2, 3]
    assert batches(r) == [(1, "queued"), (2, "queued"), (3, "queued")] and r.store.batch(1)["source"] == "This PC"
    gate = r.world.hold("type", A)
    r.engine.start()
    r.at("type", A)
    assert upload(r, "four", "100000005") == 4                       # comes while the first is entered, and goes last
    with pytest.raises(Refused, match="already running"):
        r.engine.start()
    gate.set()
    r.wait()
    assert r.world.saved == [A, B, C, D, "100000005"] and len(r.world.sessions) == 1
    assert batches(r) == [(n, "finished") for n in (1, 2, 3, 4)]


def test_one_batch_is_paused_and_resumed(run):
    r = run()
    upload(r, "one", A, B)
    upload(r, "two", C)
    gate = r.world.hold("type", A)
    r.engine.start()
    r.at("type", A)
    r.engine.hold(1)
    gate.set()
    r.wait()
    assert r.world.saved == [A, C] and batches(r) == [(1, "held"), (2, "finished")] and r.states(1) == ["entered", "waiting"]
    with pytest.raises(Refused, match="Press Resume next to a batch"):
        r.engine.start()
    upload(r, "three", D)
    r.engine.put_back(1)                                             # only this one: nobody pressed Start for the third
    r.wait()
    assert r.world.saved == [A, C, B] and batches(r)[2] == (3, "queued")
    with pytest.raises(Refused):
        r.engine.hold(1)


def test_a_cancelled_batch_can_be_put_back(run):
    r = run()
    upload(r, "one", A, B)
    upload(r, "two", C)
    upload(r, "three", D)
    gate = r.world.hold("type", A)
    r.engine.start()
    r.at("type", A)
    r.engine.cancel(1)                                               # the sheet in the ERP is dropped before SAVE
    r.engine.cancel(3)
    gate.set()
    r.wait()
    assert r.world.saved == [C] and batches(r) == [(1, "cancelled"), (2, "finished"), (3, "cancelled")] and r.states(1) == ["waiting"] * 2
    r.engine.put_back(1)
    r.wait()
    assert r.world.saved == [C, A, B]
    with pytest.raises(Refused):
        r.engine.cancel(2)


def test_cancel_during_a_save_keeps_what_is_saved(run):
    r = run()
    upload(r, "one", A, B)
    gate = r.world.hold("save", A)
    r.engine.start()
    r.at("save", A)
    r.engine.cancel(1)
    gate.set()
    r.wait()
    assert r.world.saved == [A] and r.states(1) == ["entered", "waiting"]


def test_the_batch_is_cancelled_while_everything_is_paused(run):
    r = run()
    upload(r, "one", A, B)
    upload(r, "two", C)
    gate = r.world.hold("save", A)
    r.engine.start()
    r.at("save", A)
    r.engine.pause()
    gate.set()
    r.wait("paused")
    r.engine.cancel(1)
    assert r.engine.mode == "paused" and r.engine.batch == 2
    r.engine.resume()
    r.wait()
    assert r.world.saved == [A, C]
    upload(r, "three", D)
    r.world.login_fails = "no"
    r.engine.start()
    r.wait("paused")
    r.engine.cancel(3)
    assert r.engine.mode == "idle"


def test_a_sheet_of_a_cancelled_batch_is_tried_again_alone(run):
    r = run()
    upload(r, "one", A + " blurred", B, C)
    gate = r.world.hold("type", B)
    r.engine.start()
    r.at("type", B)
    r.engine.cancel(1)
    gate.set()
    r.wait()
    r.engine.retry(1, inbox.keep(paths.batch(1), "better.jpg", HEAD + A.encode()))
    r.wait()
    assert r.world.saved == [A] and r.states(1) == ["waiting"] * 2 and r.states(2) == ["entered"]


def phone(group, total, place, text, seed=1):
    name = f"{group}{total:02x}{place:02x}{seed:012x} Phone 2026-01-02 10-00-{place:02} x{seed}.jpg"
    (paths.phone_photos() / name).write_bytes(HEAD + text.encode())


def test_photos_of_one_choice_on_the_phone_are_one_batch(run):
    r = run()
    one, two = "ab" * 8, "cd" * 8
    phone(one, 2, 0, A)
    phone(two, 1, 0, C)
    r.engine.collect()
    assert batches(r) == [(1, "arriving"), (2, "queued")] and r.store.batch(1)["source"] == "Phone"
    phone(one, 2, 1, B)
    r.engine.collect()
    assert batches(r)[0] == (1, "queued") and [s["name"] for s in r.store.sheets(1)] == ["Phone 2026-01-02 10-00-00 x1.jpg", "Phone 2026-01-02 10-00-01 x1.jpg"]
    phone("ef" * 8, 1, 9, D)                                          # an older phone page: the number says nothing
    r.engine.collect()
    assert batches(r)[2] == (3, "queued")
    r.engine.start()
    r.wait()
    assert r.world.saved == [A, B, C, D] and not list(paths.phone_photos().iterdir())


def test_a_photo_that_never_comes_does_not_hold_up_its_batch(run, monkeypatch):
    r = run()
    phone("ab" * 8, 3, 0, A)
    r.engine.collect()
    with pytest.raises(Refused, match="still arriving"):
        r.engine.start()
    monkeypatch.setattr(engine, "QUIET", -1)
    r.engine.collect()
    assert batches(r) == [(1, "queued")]
    phone("ab" * 8, 3, 1, B)                                          # late, but the batch has not begun
    r.engine.collect()
    assert r.states(1) == ["waiting"] * 2


def test_photos_put_into_the_inbox_together_are_one_batch(run):
    r = run()
    r.engine.inbox._gather = 0.3
    r.photos(A, B)
    until(lambda: batches(r) == [(1, "queued")])
    r.photos(C)
    until(lambda: len(r.store.batches()) == 2)
    assert [len(r.states(n)) for n in (1, 2)] == [2, 1] and r.store.batch(1)["source"] == "Inbox folder" and r.engine.mode == "idle"


def test_a_photo_leaves_the_inbox_at_once_and_its_batch_waits_for_the_others(run):
    r = run()
    r.photos(A)
    r.engine.collect()
    assert not list(paths.inbox().iterdir()) and batches(r) == [(1, "arriving")]
    r.photos(B)
    r.engine.collect()
    assert not list(paths.inbox().iterdir()) and batches(r) == [(1, "arriving")] and r.states(1) == ["waiting"] * 2
    assert all(Path(s["path"]).is_file() for s in r.store.sheets(1))
    r.engine.start()                                                  # Start does not wait for more photos
    r.wait()
    assert r.world.saved == [A, B]


def test_a_photo_that_is_open_in_another_program_does_not_hold_up_the_others(run, monkeypatch):
    r = run()
    r.engine.inbox._gather = 0.3
    monkeypatch.setattr(inbox, "TOO_LONG", 0.6)
    r.photos(A, B)
    with open(paths.inbox() / "p1.jpg", "rb"):
        until(lambda: batches(r) == [(1, "queued")])
        time.sleep(1.2)                                               # it is tried again and again, and uses up no batch number
        assert [p.name for p in paths.inbox().iterdir()] == ["p1.jpg"] and len(r.states(1)) == 1
    until(lambda: batches(r) == [(1, "queued"), (2, "queued")])
    assert not list(paths.inbox().iterdir())


def test_a_file_that_is_no_photo_makes_no_batch(run):
    r = run()
    with pytest.raises(Refused, match="not a JPG or PNG"):
        r.engine.add("one", "note.jpg", b"hello")
    assert r.engine.all_added("one") is None and r.store.batches() == []


def test_the_orders_of_before_help_to_read_the_first_sheet_of_the_next_start(run, tmp_path):
    """On a slow PC the ERP's list takes minutes. It only settles what is unclear on the paper: whether an order is there, the ERP itself says."""
    r, given = run(), []
    r.world.known = Known({A: ["maker-T10"], "100010": ["maker-T20"]}, {})
    r.go(A)
    r.wait()
    r.engine.close()
    after = World()
    plain = after.read_photo
    after.read_photo = lambda path, orders=None: given.append(orders) or plain(path, orders)
    store = Store(paths.database())
    second = engine.Engine(store, inbox.Inbox(settle=0), after.parts)          # this ERP gives no list at all
    (paths.inbox() / "q.jpg").write_bytes(HEAD + C.encode())
    second.start()
    until(lambda: second.mode == "idle")
    assert given == [{A: ["maker-T10"], "100010": ["maker-T20"]}] and after.saved == [C]          # not in the old list, and entered all the same
    assert second._orders_of_before("http://another.example") == {}
    paths.orders().write_text("half a fi", encoding="utf-8")
    assert second._orders_of_before("http://erp.example") == {}
    second.close()
    store.close()


def test_a_list_that_has_suddenly_lost_its_entries_stops_the_batch(run):
    """30 December 2026: the ERP showed 249 entries one day and 1 the next. Every order looked new, and a sheet that was entered already would have gone in again."""
    orders = {n: ["T10-ABC-DEMO-100"] for n in (A, B, C)}
    many = {str(100000500 + k): [Entry(f"PK-{k}", "T10-ABC-DEMO-100", 5)] for k in range(12)}
    r = run()
    r.world.known = Known(orders, many)
    r.go(A)
    r.wait()
    r.world.known, r.engine._known_from = Known(orders, dict([*many.items()][:9])), (None, 0.0)         # some were deleted: that happens
    r.go(B)
    r.wait()
    assert r.world.saved == [A, B] and r.engine.stopped_by == ""
    r.world.known, r.engine._known_from = Known(orders, dict([*many.items()][:1])), (None, 0.0)
    r.go(C)
    until(lambda: r.engine.stopped_by)
    assert "looks different from what this program knows" in r.engine.stopped_by and r.world.saved == [A, B]


def test_a_pc_that_has_entered_more_than_the_list_shows_does_not_go_on(run):
    """The first start with a new version: there is no number of before."""
    orders = {n: ["T10-ABC-DEMO-100"] for n in (A, B, C)}
    r = run()
    r.world.known = Known(orders, {})
    for n in (A, B):
        r.go(n)
        r.wait()
    assert len(r.store.numbers()) == 2
    paths.orders().unlink()
    assert r.engine._too_few(Known(orders, {}), r.engine._load_settings())
    here = {str(k): [Entry(no, "T10-ABC-DEMO-100", 90)] for k, no in enumerate(r.store.numbers())}
    assert not r.engine._too_few(Known(orders, here), r.engine._load_settings())


def test_a_list_without_what_this_pc_has_entered_is_not_believed(run):
    """31 December 2026: the list showed three packing lists of one order, and everything else that the supplier had was hidden."""
    orders = {n: ["T10-ABC-DEMO-100"] for n in (A, B, C)}
    r = run()
    r.world.known = Known(orders, {})
    for n in (A, B, C):
        r.go(n)
        r.wait()
    mine = sorted(r.store.numbers())
    for s in r.store.in_state("entered"):
        r.store.move(s["id"], ["entered"], "entered", supplier="DEMO KNITS")
    paths.orders().unlink()
    shows = lambda *numbers, supplier="DEMO KNITS": r.engine._too_few(Known(orders, {"100000100": [Entry(n, "X", 5, supplier) for n in numbers]}), r.engine._load_settings())
    assert shows("DEMO-7", "DEMO-8", mine[0])
    assert not shows("DEMO-7", mine[0], mine[1])                                          # one was deleted in the ERP: that happens
    assert not shows("DEMO-7", "DEMO-8", supplier="ANOTHER SUPPLIER")                     # signed in with another login: it does not see them


def test_the_queue_survives_a_restart(run):
    r = run()
    upload(r, "one", A)
    upload(r, "two", B)
    r.engine.add("three", "p.jpg", HEAD + C.encode())                  # the window was closed before the rest came
    r.engine.hold(2)
    r.engine.close()
    after = World()
    store = Store(paths.database())
    second = engine.Engine(store, inbox.Inbox(settle=0), after.parts)
    assert [b["state"] for b in reversed(store.batches())] == ["queued", "held", "queued"]
    second.start()
    until(lambda: second.mode == "idle")
    assert after.saved == [A, C]
    second.close()
    store.close()


def test_two_styles_of_one_number_are_two_packing_lists(run):
    """The second one was called "already entered", because only the number and the colour were compared."""
    r, n, styles = run(), "4100000001", {"one": "STH-27SS-2501", "two": "STH-27SS-2504"}
    plain, r.world.known = r.world.read_photo, Known({n: ["maker-" + s for s in styles.values()]}, {})

    def read(path, orders=None):
        got = plain(path, orders)
        got.sheet.style = styles[path.read_bytes()[len(HEAD):].decode().split(" ")[1]]
        return got
    r.world.read_photo = read
    r.go(f"{n} one", f"{n} two")
    r.wait()
    assert r.states() == ["entered", "entered"]
    r.go(f"{n} two")                                                    # the same style again
    r.wait()
    assert r.states() == ["already"]


def test_an_unclear_save_is_no_entry_that_was_there_before_and_not_one_of_two(run):
    r, n = run(), "100000777"
    r.go(n)
    r.wait()
    [record] = r.store.sheets(1)
    r.engine.known = Known({n: ["maker-" + record["sheet"]["style"]]}, {n: [Entry("PK-9", record["sheet"]["style"], sum(x["total"] for x in record["sheet"]["rows"]))]})

    def settled():
        with r.engine.changed:
            r.engine._settle_by_lists()
        return r.store.sheet(record["id"])["state"]
    r.engine._there[record["id"]] = {"PK-9"}                            # it stood in the ERP before SAVE was pressed
    assert settled() == "unsure"
    r.engine._there.clear()
    other = r.store.add_sheet(1, "other.jpg", paths.batch(1) / "other.jpg")
    r.store.move(other, ["waiting"], "unsure", order_no=n, sheet=to_sheet(record))       # the other colour of this order was lost too
    assert settled() == "unsure" and r.store.sheet(other)["state"] == "unsure"
    r.store.move(other, ["unsure"], "skipped")
    r.store.move(record["id"], ["unsure"], "unsure", confirmed=[checks.NEW_LIST + "PK-9"])           # a person said "another delivery besides PK-9", and then the power went
    assert settled() == "unsure"
    r.store.move(record["id"], ["unsure"], "unsure", confirmed=[])
    assert settled() == "entered"


def test_an_unclear_save_is_not_found_in_the_list_of_another_style(run):
    r, n = run(), "100000777"
    r.go(n)
    r.wait()
    assert r.states() == ["unsure"]
    style = r.store.sheets(1)[0]["sheet"]["style"]
    orders, pieces = {n: ["maker-" + style, "maker-" + style + "-B"]}, sum(x["total"] for x in r.store.sheets(1)[0]["sheet"]["rows"])
    for entry, state in ((style + "-B", "unsure"), (style, "entered")):
        r.engine.known = Known(orders, {n: [Entry("PK-9", entry, pieces)]})
        with r.engine.changed:
            r.engine._settle_by_lists()
        assert r.states() == [state]


@pytest.mark.parametrize("what, words", [
    ("line below", "another line below carton 4"), ("corrections", "corrections"), ("no total", "page total is missing"), ("total unclear", "page total could not be read clearly"), ("box count", "The paper says 5 cartons"),
    ("new box", "The full carton is 70x30x40"), ("one box", "box size says"), ("heading", "heading could not be read"), ("order", "order number could not be read"), ("ship", "Sea or Air"), ("blank", "no ruled lines"),
    ("form", "printed form"), ("second", "second reading"), ("cartons", "number of cartons"), ("odd", "is not usual")])
def test_nobody_looks_at_a_clear_sheet_so_every_doubt_stops_it(run, what, words):
    """Until 0.9.6 a person compared every sheet once. Since 0.9.7 whatever that look would have found must stop the sheet by itself."""
    r = run()
    plain = r.world.read_photo

    def read(path, orders=None):
        got = plain(path, orders)
        sheet = got.sheet
        sheet.doubts = {"line below": [MISSED + "4"], "corrections": ["corrections"], "total unclear": ["page total"], "heading": ["heading"], "order": ["order number"], "blank": [BLANK], "form": [PRINTED],
                        "second": ["second reading"], "cartons": ["number of cartons"]}.get(what, [])
        if what == "no total":
            sheet.total = None
        elif what == "box count":
            sheet.box, sheet.by_box = "40x30x40, 40x30x20", {"40x30x40": 5}
        elif what == "new box":
            sheet.box = "70x30x40"
        elif what == "one box":
            sheet.box, sheet.rows[1].net = "60x30x40", 8300
        elif what == "ship":
            sheet.ship, sheet.doubts = "", ["ship mode"]
        elif what == "odd":
            sheet.rows[1].size, sheet.rows[1].pieces, sheet.rows[1].total, sheet.total = "44/46", 6, 6, 66
        return got
    r.world.read_photo = read
    r.go(A)
    r.wait()
    assert r.states() == ["skipped"] and r.world.saved == r.world.typed == []
    assert any(words in p["text"] for p in r.store.sheets(1)[0]["problems"]), r.store.sheets(1)[0]["problems"]


def test_the_page_for_the_printer_is_fetched_after_the_batch_while_the_erp_is_open(run):
    r = run()
    r.world.prints = True
    r.go(A, B + " wrong", C)
    r.wait()
    ids = r.ids()
    assert r.world.printed == [("PK-2", C, 90, "batch"), ("PK-1", A, 90, "batch")] and len(r.world.sessions) == 1
    assert paths.printout(ids[0]).read_text("utf-8").count(A) == 1 and not paths.printout(ids[1]).exists() and C in paths.printout(ids[2]).read_text("utf-8")
    with pytest.raises(Refused, match="Only a packing list that this program entered"):
        r.engine.print_again(ids[1])


def test_a_page_for_the_printer_is_fetched_when_somebody_wants_it(run):
    """Of a sheet that an older version entered, or that was changed in the ERP since then."""
    r = run()
    r.world.prints = True
    r.world.no_print = NoPrint("The ERP's list shows no packing list PK-1")
    r.go(A)
    r.wait()
    sheet = r.ids()[0]
    assert not paths.printout(sheet).exists() and r.engine.printing(sheet) == {"asked": False, "said": "The ERP's list shows no packing list PK-1"} and r.states() == ["entered"]
    r.world.no_print, gate = None, r.world.hold("print", A)
    r.engine.print_again(sheet)
    r.engine.print_again(sheet)
    assert r.engine.printing(sheet) == {"asked": True, "said": ""}
    gate.set()
    until(lambda: not r.engine.printing(sheet)["asked"])
    assert paths.printout(sheet).exists() and r.world.printed[-1] == ("PK-1", A, 90, "own") and len(r.world.printed) == 2
    until(lambda: r.world.moves == ["closed", "closed"])
    assert r.engine.mode == "idle" and r.world.saved == [A]
    r.go(B)                                                                                  # and the next batch goes in as always
    r.wait()
    assert r.world.saved == [A, B]


def test_without_the_erp_a_page_for_the_printer_says_why_and_the_old_one_stays(run):
    r = run()
    r.world.prints = True
    r.go(A, B)
    r.wait()
    one, two = r.ids()
    before = paths.printout(one).read_text("utf-8")
    r.world.login_fails = "The internet is off"
    gate = r.world.hold("print", A)
    r.engine.print_again(one)
    r.engine.print_again(two)
    until(lambda: not r.engine.printing(two)["asked"])
    assert [r.engine.printing(s)["said"] for s in (one, two)] == ["The internet is off"] * 2 and paths.printout(one).read_text("utf-8") == before
    r.world.login_fails, r.world.no_print = "", StopBatch("The connection to the ERP broke off")
    gate.set()
    r.engine.print_again(one)
    until(lambda: not r.engine.printing(one)["asked"])
    assert r.engine.printing(one)["said"] == "The connection to the ERP broke off" and r.engine.mode == "idle" and paths.printout(one).read_text("utf-8") == before


def test_an_error_while_a_page_is_fetched_never_touches_the_batch(run):
    r = run()
    r.world.prints = True
    r.world.no_print = RuntimeError("something new")
    r.go(A, B)
    r.wait()
    assert r.states() == ["entered"] * 2 and len(r.world.printed) == 1                        # not tried again for each sheet
    r.go(C)
    r.wait()
    assert r.world.saved == [A, B, C]


def test_practice_mode_fetches_nothing_for_the_printer(run):
    r = run(practice=True)
    r.world.prints = True
    r.go(A)
    r.wait()
    assert r.world.printed == [] and r.states() == ["practised"]


def _answered(record, **seen):
    form = correct.as_form(record)
    for row in form["rows"]:
        row["seen"] = row["unclear"]
    return form


@pytest.mark.parametrize("proven", [True, False])
def test_a_size_is_left_to_the_order_although_the_sheet_has_another_question(run, proven):
    """26 Dec: "0.9.10 shouldn't ask so much". A sheet with one unclear weight and five sizes that the order proves had six questions."""
    r = run()
    r.world.known, r.world.unproven = Known({A: ["T10-ABC-DEMO-100"]}, {}), not proven
    r.go(A + " sizes")
    r.wait()
    record = r.store.sheets(1)[0]
    form = correct.as_form(record)
    assert r.states() == ["skipped"] and [row["unclear"] for row in form["rows"]] == [False, True] and form["rows"][0]["doubts"] == []
    assert r.engine.correct(record["id"], _answered(record))["ok"]
    r.wait()
    assert r.world.typed[0][0].rows[0].doubts == ["size"] and r.world.typed[0][0].rows[1].doubts == []            # the ERP part knows that nobody looked at it
    if proven:
        assert r.states() == ["entered"] and r.world.saved == [A]
        return
    record = r.store.sheets(1)[0]
    assert r.states() == ["skipped"] and [row["unclear"] for row in correct.as_form(record)["rows"]] == [True, False] and r.world.saved == []
    assert r.engine.correct(record["id"], _answered(record))["ok"]
    r.wait()
    assert r.states() == ["entered"] and r.world.typed[-1][0].rows[0].doubts == []


def test_a_size_that_the_person_changed_is_theirs(run):
    r = run()
    r.world.known = Known({A: ["T10-ABC-DEMO-100"]}, {})
    r.go(A + " sizes")
    r.wait()
    record = r.store.sheets(1)[0]
    form = _answered(record)
    form["rows"][0]["size"] = "40/42"
    assert r.engine.correct(record["id"], form)["ok"]
    r.wait()
    assert r.world.typed[0][0].rows[0].doubts == [] and r.world.typed[0][0].rows[0].size == "40/42"


def test_another_delivery_of_an_order_goes_in_after_one_answer(run):
    """26 Dec, in an office: the order had a list with 1167 pieces, the new sheet had 1175, and the program said "already entered" however often they tried."""
    r = run()
    r.go(A)
    r.wait()
    r.go(A + " again")
    r.wait()
    second = r.ids()[0]
    assert r.states() == ["already"] and r.world.saved == [A]                                    # never by itself
    r.engine.enter_as_new(second)
    r.wait()
    assert r.states() == ["entered"] and r.world.saved == [A, A] and r.world.typed[-1][1] == [checks.NEW_LIST + "PK-1"]
    r.go(A + " and again")
    r.wait()
    assert r.states() == ["already"] and r.world.saved == [A, A]                                  # the answer was about that sheet only
    with pytest.raises(Refused, match="does not wait for that answer"):
        r.engine.enter_as_new(second)


def test_a_quite_different_quantity_gets_the_same_answer_and_a_newer_list_still_stops_it(run):
    r = run()
    r.world.refuses = [f"Order {A} is already in the ERP (PK-9, 500 pieces), but this sheet has 90 pieces. If it is another delivery, press Enter as new packing list",
                       f"Order {A} is already in the ERP: PK-12, 90 pieces"]
    r.go(A)
    r.wait()
    sheet = r.ids()[0]
    assert r.states() == ["skipped"]
    r.engine.enter_as_new(sheet)
    r.wait()
    assert r.world.typed[-1][1] == [checks.NEW_LIST + "PK-9"] and r.states() == ["skipped"] and r.world.saved == []           # somebody entered it by hand meanwhile
    r.engine.enter_as_new(sheet)
    r.wait()
    assert r.world.typed[-1][1] == [checks.NEW_LIST + "PK-12", checks.NEW_LIST + "PK-9"] or r.world.typed[-1][1] == [checks.NEW_LIST + "PK-9", checks.NEW_LIST + "PK-12"]
    assert r.states() == ["entered"]


@pytest.mark.parametrize("text", [f"Order {A} is already in the ERP (PK-9), but with the style T99-OTHER. Compare the order number with the paper", "Size 38: 18 packed, 15 ordered"])
def test_what_is_no_second_delivery_does_not_take_that_answer(run, text):
    r = run()
    r.world.refuses = [text]
    r.go(A)
    r.wait()
    with pytest.raises(Refused):
        r.engine.enter_as_new(r.ids()[0])


def test_a_practised_delivery_keeps_the_answer_when_it_is_entered_for_real(run):
    r = run(practice=True)
    r.world.refuses = [f"Order {A} is already in the ERP: PK-9, 90 pieces"]
    r.go(A)
    r.wait()
    r.engine.enter_as_new(r.ids()[0])
    r.wait()
    assert r.states() == ["practised"]
    settings.save(replace(settings.load(), practice=False))
    r.engine.enter_for_real(1)
    r.wait()
    assert r.states() == ["entered"] and r.world.typed[-1][1] == [checks.NEW_LIST + "PK-9"]


def test_that_all_deliveries_are_more_than_the_order_is_asked_and_can_be_answered(run):
    r = run()
    text = f"All packing lists of order {A} together: 190 packed, 100 ordered"
    r.world.asks = (text,)
    r.go(A)
    r.wait()
    record = r.store.sheets(1)[0]
    assert [(p["code"], p["text"]) for p in record["problems"]] == [("quantity", text)]
    form = correct.as_form(record)
    assert not r.engine.correct(record["id"], form)["ok"]                                         # not without an answer
    assert r.engine.correct(record["id"], {**form, "confirmed": [text]})["ok"]
    r.wait()
    assert r.states() == ["entered"] and r.world.typed[-1][1] == [text]


def test_an_answer_about_a_line_does_not_lose_that_it_is_another_delivery(run):
    r = run()
    r.world.refuses = [f"Order {A} is already in the ERP: PK-9, 90 pieces"]
    r.go(A)
    r.wait()
    r.engine.enter_as_new(r.ids()[0])
    r.world.asks = ("Size 48/50: 30 packed, 60 ordered",)
    r.wait()
    record = r.store.sheets(1)[0]
    form = {**correct.as_form(record), "confirmed": [*record["confirmed"], *r.world.asks]}
    assert r.states() == ["skipped"] and r.engine.correct(record["id"], form)["ok"]
    r.wait()
    assert r.states() == ["entered"] and {*r.world.typed[-1][1]} == {checks.NEW_LIST + "PK-9", *r.world.asks}
