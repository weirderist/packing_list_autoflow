"""The ERP entry against the practice ERP. Needs Chrome. All values are made up."""
from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import replace

import pytest

from packflow.checks import NEW_LIST, answer_to, check, same_colour, too_heavy
from packflow.erp import ErpSettings, Session, StopBatch
from packflow.erp.driver import TOOLS, SkipSheet, list_rows, shape, understood
from packflow.erp.plan import colour_proven, colour_questions, colour_twice, lines_for, nearest_colour, only_colour, orders_of, other_names, our_colour, quantity_problems, same_style, totals_for
from packflow.sheet import Row, Sheet
from practice_erp.server import PracticeErp


def sheet() -> Sheet:
    rows = [Row(1, 3, "36", 3, 20, 60, 6000, 5000), Row(4, 4, "36", 1, 18, 18, 5200, 4500), Row(5, 10, "38", 6, 25, 150, 7700, 6700),
            Row(11, 18, "40", 8, 24, 192, 7900, 6900), Row(19, 19, "40", 1, 6, 6, 2500, 1800)]
    return Sheet("T10554-ABC-R0SE-551", "123456700", "100200", "BLUE", "SEA", 426, rows)


@pytest.fixture
def erp():
    server = PracticeErp(delay_ms=80).start()
    yield server
    server.shutdown()


@pytest.fixture
def settings(erp, tmp_path):
    return ErpSettings(erp.address, "supplier", "maker", "demo", profile_dir=tmp_path / "profile")


def run(settings, *sheets, practice=False, **kw):
    with Session(settings, practice=practice, headless=True, patience=6) as s:
        got = [s.enter(x, **kw) for x in sheets]
    return got if len(got) > 1 else got[0]


@pytest.mark.parametrize("login, mode", [("supplier", "embed"), ("master", "")])
def test_a_sheet_is_entered_exactly(erp, settings, login, mode):
    erp.mode = mode
    calls = []
    got = run(replace(settings, login=login), sheet(), saving=lambda: calls.append(erp.save_requests))
    assert (got.state, got.erp_no, got.supplier) == ("entered", "DEMO-IPL-00001", "DEMO GARMENTS"), got
    assert calls == [0] and erp.save_requests == 1
    saved = erp.saved[0]
    assert saved["ship"] == 1 and saved["quantity"] == 426
    assert [(r["from"], r["to"], r["size"], r["no"], r["pcs"], r["nw"], r["gw"], r["box"]) for r in saved["rows"]] == [
        (1, 3, "36", 3, 20, 5, 6, "40X30X40"), (4, 4, "36", 1, 18, 4.5, 5.2, "40X30X20"), (5, 10, "38", 6, 25, 6.7, 7.7, "40X30X40"),
        (11, 18, "40", 8, 24, 6.9, 7.9, "40X30X40"), (19, 19, "40", 1, 6, 1.8, 2.5, "40X30X20")]


@pytest.mark.parametrize("login, mode", [("supplier", "embed"), ("master", "")])
def test_the_list_of_orders_is_only_looked_at(erp, settings, login, mode):
    erp.mode = mode
    with Session(replace(settings, login=login), practice=False, headless=True, patience=6) as s:
        known = s.known()
        found = known.orders
        assert set(found) == {"123456700", "123456800", "123456900", "123457000", "123457100", "123457200", "123457300"} and len(found["123457000"]) == 2
        assert same_style("T10554-ABC-R0SE-551", found["123456700"][0]) and s.enter(sheet()).state == "entered"         # the page is ready for work again
    assert erp.save_requests == 1


def test_references_become_orders():
    assert orders_of(["--Select Ref No--", "123456789-T10-ABC", "123456789 - T20-XYZ(155)", "123456-OLD-11", "1234567890-TEN", ""]) == {"123456": ["OLD-11"], "1234567890": ["TEN"], "123456789": ["T10-ABC", "T20-XYZ(155)"]}


def test_practice_never_saves_and_the_same_order_is_not_entered_twice(erp, settings):
    assert run(settings, sheet(), practice=True).state == "practised"
    assert erp.save_requests == 0
    first, second = run(settings, sheet(), sheet())
    assert first.state == "entered" and second.state == "already" and "already in the ERP" in second.reason
    assert erp.save_requests == 1


def test_a_style_from_the_erps_list_needs_the_quantities_as_proof(erp, settings):
    from packflow.checks import FROM_LIST
    mine = replace(sheet(), doubts=[FROM_LIST])
    many = replace(mine, rows=[replace(r, pieces=r.pieces * 2, total=r.total * 2) for r in mine.rows], total=mine.total * 2)
    asked = run(settings, many)
    assert asked.state == "skipped" and erp.save_requests == 0
    assert run(settings, mine).state == "entered"


def test_what_the_page_does_not_take_all_at_once_is_typed_one_by_one(erp, settings, monkeypatch):
    """All fields of the carton lines are filled in one step. A page that ignores that gets them like from a person, and nothing is saved that was not read back."""
    monkeypatch.setattr("packflow.erp.driver.TOOLS", TOOLS.replace("el.value = value;", "if (heading === 'nwkgs/ctn') continue; el.value = value;"))
    assert run(settings, sheet()).state == "entered" and erp.save_requests == 1
    assert erp.saved[0]["quantity"] == 426
    monkeypatch.setattr("packflow.erp.driver.TOOLS", TOOLS.replace("el.value = value;", "el.value = heading === 'nwkgs/ctn' ? 1 : value;"))
    monkeypatch.setattr(Session, "_type", lambda *job: None)
    other = replace(sheet(), order="123457100", style="T50S15-ABC-LOTUS-51")
    got = run(settings, other)
    assert got.state == "skipped" and "does not keep the value" in got.reason and erp.save_requests == 1


def test_an_order_is_found_although_the_company_loads_late(erp, settings):
    """0.9.7 pressed LIST too early in the real ERP: "nothing left to pack", for orders that were not entered at all."""
    erp.mode = "late_company"
    began = time.monotonic()
    assert run(settings, sheet()).state == "entered" and erp.save_requests == 1 and time.monotonic() - began < 40


INSIDE = dict(order="123457300", style="T70S15-ABC-REED-51")


@pytest.mark.parametrize("mode", ["", "embed", "late_company"])
def test_an_order_made_in_house_is_found_under_internal(erp, settings, mode):
    """26 Dec, an office: "nothing left to pack" four times, and a person saw the line at once. The ERP shows such an order only when "Internal" is chosen."""
    erp.mode = mode
    got = run(settings, replace(sheet(), **INSIDE), sheet())                       # and the next one is an "External" one again
    assert [g.state for g in got] == ["entered", "entered"], got
    assert erp.save_requests == 2 and [s["job"] for s in erp.saved] == ["DEMO-JOB-00008", "DEMO-JOB-00001"]


def test_an_order_of_both_kinds_is_taken_as_the_erp_begins(erp, settings):
    """The company loads late, so the first look under "External" finds nothing. That must not lead to the other kind."""
    erp.mode = "late_company"
    twin = {**erp.orders["DEMO-JOB-00001"], "kind": "P", "job": "DEMO-JOB-00099"}
    erp.orders = {**erp.orders, "DEMO-JOB-00099": twin}
    got = run(settings, sheet())
    assert got.state == "skipped" or [s["job"] for s in erp.saved] == ["DEMO-JOB-00001"], got


def test_a_supplier_who_does_not_see_internal(erp, settings):
    erp.mode = "one_kind"
    got = run(settings, replace(sheet(), **INSIDE), sheet())
    assert got[0].state == "skipped" and "nothing left to pack" in got[0].reason and "Internal" not in got[0].reason and got[1].state == "entered"


def test_the_page_that_the_erp_prints_becomes_one_file(erp, settings):
    """Owner, 26 Dec: the packing list for the printer, one click after it was entered."""
    erp.mode = "embed"
    with Session(settings, practice=False, headless=True, patience=6) as s:
        done = s.enter(sheet())
        opened, plain = [], s._open_list
        s._open_list = lambda: opened.append(1) or plain()
        page = s.printout(done.erp_no, sheet().order, 426)
        assert s.printout(done.erp_no, sheet().order, 426) == page and not opened                  # the list was still open after the save: opening it again takes 15 seconds in the real ERP
        assert "INSPECTION PACKING LIST" in page and "123456700-DEMO" in page and ">426<" in page and "data:image/svg+xml;base64," in page and "border-left-width:1px" in page
        assert "does not support scripts" not in page and re.search(r"margin-left:54px[^}]*;margin-left:0;", page)          # nothing that only the window needed
        assert not re.search(r"<script|onclick|javascript:|<input|<button|packflow-label|http://|1 of 1", page.replace("http://www.w3.org", "")) and f"<title>{done.erp_no}</title>" in page
        assert len(s._ctx.pages) == 1
        assert s.enter(replace(sheet(), **INSIDE)).state == "entered"                              # the small window for printing is in nobody's way
        with pytest.raises(SkipSheet, match="no packing list DEMO-IPL-00077 of order 123456700"):
            s.printout("DEMO-IPL-00077", sheet().order, 426)
        with pytest.raises(SkipSheet, match="with 427 pieces"):                                    # changed in the ERP since then, or another list with this number
            s.printout(done.erp_no, sheet().order, 427)
    assert erp.save_requests == 2


def test_another_packing_list_of_an_order_needs_a_yes_for_each_that_is_there(erp, settings):
    """26 Dec: a second delivery of an order. It goes in besides the first one, and never twice."""
    yes = lambda *numbers: [NEW_LIST + n for n in numbers]
    more = replace(sheet(), rows=[*sheet().rows[:-1], replace(sheet().rows[-1], pieces=7, total=7, gross=2800, net=2100)], total=427)
    with Session(settings, practice=False, headless=True, patience=6) as s:
        one = s.enter(sheet()).erp_no
        assert s.enter(more).state == "already" and erp.save_requests == 1
        asked = s.enter(more, confirmed=yes(one))                                                   # the order is packed already: another list of it is hardly true
        assert asked.state == "skipped" and asked.questions == ("All packing lists of order 123456700 together: 853 packed, 410 ordered",) and erp.save_requests == 1
        for line in next(o for o in erp.orders.values() if o["ref"].startswith("123456700"))["lines"]:
            line["qty"] *= 2                                                                        # each list is half of the order: nothing to ask about its sizes
        two = s.enter(more, confirmed=yes(one))
        assert two.state == "entered" and two.erp_no != one and [r["quantity"] for r in erp.saved] == [426, 427]
        again = s.enter(more, confirmed=yes(one))
        assert again.state == "already" and two.erp_no in again.reason and erp.save_requests == 2
        assert s.look_up(more).state == "already"                                                  # an answer is about one sheet


def test_of_a_delivery_only_what_is_too_much_is_asked():
    ordered = {(36,): 150, (38,): 290, (40,): 190}
    assert quantity_problems(sheet(), ordered, 10) == ["Size 36: 78 packed, 150 ordered", "Size 38: 150 packed, 290 ordered"] and quantity_problems(sheet(), ordered, 10, part=True) == []
    assert quantity_problems(sheet(), {**ordered, (40,): 150}, 10, part=True) == ["Size 40: 198 packed, 150 ordered"]


def test_two_lists_with_one_number_are_told_apart(erp, settings):
    """26 Dec: the real ERP gave 00248 to two orders."""
    assert [g.state for g in run(settings, sheet(), replace(sheet(), **INSIDE))] == ["entered", "entered"]
    erp.saved[1]["no"] = erp.saved[0]["no"]
    with Session(settings, practice=False, headless=True, patience=6) as s:
        assert "123457300-DEMO" in s.printout(erp.saved[0]["no"], "123457300", 426) and "123457300" not in s.printout(erp.saved[0]["no"], sheet().order, 426)
        erp.saved.append(dict(erp.saved[0]))
        s._list_at = float("-inf")                                                                 # opened anew; the list that is still open is used for the next page
        with pytest.raises(SkipSheet, match="more than one"):
            s.printout(erp.saved[0]["no"], sheet().order, 426)


@pytest.mark.parametrize("mode, words", [("no_print", "did not show the page"), ("wrong_print", "does not show our 426 pieces")])
def test_a_page_for_printing_that_is_not_ours_is_never_kept(erp, settings, mode, words):
    done = run(settings, sheet())
    erp.mode = mode
    with Session(settings, practice=False, headless=True, patience=3) as s:
        with pytest.raises(SkipSheet, match=words):
            s.printout(done.erp_no, sheet().order, 426)


@pytest.mark.parametrize("mode", ["", "embed"])
def test_signed_out_by_another_pc_the_program_signs_in_again(erp, settings, mode):
    """26 Dec, in an office: the list opened, ADD NEW was there, and then the ERP went to its login page. The program waited 30 seconds for ADD NEW and gave up."""
    erp.mode = mode
    with Session(settings, practice=False, headless=True, patience=12) as s:
        erp.taken, began = 1, time.monotonic()
        assert len(s.known().orders) == 7 and erp.relogins == 1 and time.monotonic() - began < 14
        s.logins, erp.taken = 1, 2                                              # the list, and then the list again
        with pytest.raises(StopBatch, match="same login on another PC") as stop:
            s.known()
        assert stop.value.passing
        s.logins, erp.taken = 1, 1
        assert s.enter(sheet()).state == "entered" and erp.save_requests == 1


def test_signed_out_right_after_the_save_the_list_still_says_that_it_is_there(erp, settings):
    with Session(settings, practice=False, headless=True, patience=6) as s:
        def saving():
            erp.taken = 1                                                       # the next page is the list after the save
        got = s.enter(sheet(), saving=saving)
        assert (got.state, got.erp_no) == ("entered", "DEMO-IPL-00001") and erp.save_requests == 1 and erp.relogins == 1


def test_the_log_says_where_the_time_goes(erp, settings, caplog):
    """26 Dec: 29 seconds for a sheet of 11 lines in practice, and nobody could see why."""
    import logging
    with caplog.at_level(logging.INFO), Session(settings, practice=True, headless=True, patience=6) as s:
        assert s.enter(sheet()).state == "practised"
        assert s.enter(replace(sheet(), order="123457200", style="T60S15-ABC-FERN-51")).state == "skipped"
    said = [r.getMessage() for r in caplog.records]
    assert any("browser is open after" in t for t in said) and any("signed in to the ERP after" in t for t in said)
    assert any(t.startswith("practice of ") and "typing" in t and "list again" in t for t in said) and any(t.startswith("no entry of ") for t in said)
    assert not any(settings.password in t or settings.user in t for t in said)


def test_an_order_with_nothing_left_to_pack_is_told_so(erp, settings):
    got = run(settings, replace(sheet(), order="123457200", style="T60S15-ABC-FERN-51"), sheet())
    assert got[0].state == "skipped" and "nothing left to pack for order 123457200, neither under External nor under Internal" in got[0].reason and got[1].state == "entered"


@pytest.mark.parametrize("mode", ["", "late_list"])
def test_an_entered_order_is_found_in_a_slow_or_long_list(erp, settings, mode):
    erp.mode = mode
    row = {"job": "DEMO-JOB-00009", "style": "X", "order": "X", "supplier": "X", "quantity": 5}
    erp.saved = [{**row, "no": f"DEMO-IPL-{i:05}", "ref": f"{200000000 + i}-DEMO"} for i in range(30)] + [{**row, "no": "DEMO-IPL-00077", "ref": "123456700-DEMO-X"}]
    got = run(settings, sheet())
    assert got.state == "skipped" and "DEMO-IPL-00077" in got.reason and erp.save_requests == 0


def test_a_person_can_confirm_a_quantity_but_never_a_size_that_is_not_ordered(erp, settings):
    few = copy.deepcopy(sheet())
    few.rows, few.total = few.rows[:3] + [Row(11, 14, "40", 4, 24, 96, 7900, 6900)], 324
    got = run(settings, few)
    assert got.state == "skipped" and len(got.questions) == 1 and got.questions[0].startswith("Size 40: 96 packed"), got
    assert run(settings, few, confirmed=["Size 40: 97 packed, 190 ordered"]).questions == got.questions        # only exactly this answer counts
    strange = copy.deepcopy(few)
    strange.rows[3].size = "42"
    refused = run(settings, strange)
    assert refused.state == "skipped" and "Size 42 is not in this order" in refused.reason and refused.questions == ()
    assert run(settings, strange, confirmed=refused.reason.split("; ")).state == "skipped" and erp.save_requests == 0
    assert run(settings, few, confirmed=got.questions).state == "entered" and erp.saved[0]["quantity"] == 324


def test_a_size_that_the_erp_does_not_have_at_all_is_a_question_for_the_office(erp, settings):
    """31 December 2026: every size of the ERP stood on the paper, and one more. "Write them as the ERP has them" made an office type the same sheet five times."""
    more = copy.deepcopy(sheet())
    more.rows.append(Row(20, 20, "46", 1, 10, 10, 4100, 3400)); more.total = 436
    got = run(settings, more)
    assert got.state == "skipped" and "Size 46 is not in this order" in got.reason and "typing it again does not help" in got.reason and got.questions == ()
    other = copy.deepcopy(sheet())
    other.rows[3].size = other.rows[4].size = "46"
    assert "Write them as the ERP has them" in run(settings, other).reason and erp.save_requests == 0


def test_sizes_that_have_other_names_in_the_erp_are_asked_once_and_then_typed(erp, settings):
    """29 December 2026: every value was right, and the sheet could not be entered, not even with Enter anyway: "Size 18/19 is not in this order"."""
    from packflow.checks import NO_QUESTIONS
    rows = [Row(1, 1, "18/19", 1, 25, 25, 7800, 6800), Row(2, 2, "18/19", 1, 11, 11, 3900, 3200), Row(3, 5, "20/21", 3, 25, 75, 8200, 7200), Row(6, 6, "20/21", 1, 12, 12, 4400, 3700),
            Row(7, 8, "22/23", 2, 25, 50, 8500, 7500)]
    socks = Sheet("T80S15-ABC-SOLE-51", "123457400", "100200", "BLUE", "SEA", 173, rows)
    erp.orders["DEMO-JOB-00009"] = {"job": "DEMO-JOB-00009", "order": "DEMO-ION-00009", "ref": "123457400-DEMO-T80S15-ABC-SOLE-51", "style": "T80S15-ABC-SOLE-51", "supplier": "DEMO GARMENTS",
                                    "kind": "S", "lines": [{"colour": "BLUE", "size": s, "qty": q} for s, q in (("0-3M", 36), ("3-6M", 87), ("6-9M", 50))]}
    first = run(settings, socks, confirmed=[NO_QUESTIONS])
    assert first.state == "skipped" and erp.save_requests == 0
    assert first.questions == ("The ERP has other names for the sizes of order 123457400: 18/19 = 0-3M, 20/21 = 3-6M, 22/23 = 6-9M. Is that right?",)
    got = run(settings, socks, confirmed=[*first.questions])
    assert got.state == "entered" and erp.save_requests == 1, got
    assert [(r["size"], r["pcs"]) for r in erp.saved[-1]["rows"]] == [("0-3M", 25), ("0-3M", 11), ("3-6M", 25), ("3-6M", 12), ("6-9M", 25)]


def test_the_suppliers_login_page_may_be_slow(erp, settings):
    """30 December 2026, a slow evening: the click landed, but the page came only after the click had been given up. The button was looked for on the new page until time was up."""
    erp.mode = "slow_supplier"
    with Session(settings, headless=True, patience=6) as s:
        s.sign_in()
    assert erp.login_tries == 1 and erp.logouts == 1


def test_what_was_searched_for_the_day_before_does_not_hide_the_list(erp, settings):
    """30 and 31 December 2026: the ERP keeps the filters of its list in the browser. The next day the list showed only the order saved last, and nothing that came after it."""
    other = {"job": "DEMO-JOB-00009", "style": "X", "order": "X", "supplier": "X", "quantity": 5}
    erp.saved = [{**other, "no": f"DEMO-IPL-{i:05}", "ref": f"{200000000 + i}-DEMO-X"} for i in range(1, 6)]
    erp.mode = "remembers"
    assert run(settings, sheet()).state == "entered"
    with Session(settings, headless=True, patience=6) as s:
        assert len(s.known().entries) == 7
    assert run(settings, sheet()).state == "already" and erp.save_requests == 1


def test_a_list_that_ends_before_today_stops_the_batch(erp, settings):
    erp.mode = "ends_early"
    with pytest.raises(StopBatch, match="does not go up to today"):
        run(settings, sheet())
    assert erp.save_requests == 0


@pytest.mark.parametrize("mode", ["moved_list", "second_table", "bit_by_bit"])
def test_a_changed_list_still_says_what_is_entered(erp, settings, mode):
    """30 December 2026: the list could not be understood for some hours. The program took every order for a new one, and could not find what it had saved: four of four entries were "not in the ERP list"."""
    other = {"job": "DEMO-JOB-00009", "style": "X", "order": "X", "supplier": "X", "quantity": 5}
    erp.saved = [{**other, "no": f"DEMO-IPL-{i:05}", "ref": f"{200000000 + i}-DEMO-X"} for i in range(1, 6)]
    erp.mode = mode
    got = run(settings, sheet())
    assert got.state == "entered" and got.erp_no == erp.saved[-1]["no"] and erp.save_requests == 1, got
    again = run(settings, sheet())
    assert again.state == "already" and erp.save_requests == 1, again
    with Session(settings, headless=True, patience=6) as s:
        assert len(s.known().entries) == 7


def test_a_list_that_the_program_does_not_understand_stops_the_batch_before_anything_is_saved(erp, settings):
    assert run(settings, sheet()).state == "entered" and erp.save_requests == 1
    erp.mode = "strange_list"
    with Session(settings, headless=True, patience=6) as s:
        for ask in (lambda: s.enter(sheet()), s.known, lambda: s.look_up(sheet())):
            with pytest.raises(StopBatch, match="looks different"):
                ask()
    assert erp.save_requests == 1


def test_the_columns_of_the_list_by_what_stands_in_them():
    head = ["jobpackno", "entrydate", "style", "refno", "supplier", "quantity"]
    lines = [["DEMO-IPL-00001", "01-01-2026", "T10-X", "123456700-DEMO-T10-X", "A", "426.000"], ["DEMO-IPL-00002", "02-01-2026", "T20-Y", "123456800-DEMO-T20-Y", "B", "1,090.000"]]
    assert list_rows(head, lines) == [dict(zip(head, r)) for r in lines]
    moved = [["", *r] for r in lines]
    assert [(r["jobpackno"], r["refno"], r["quantity"], r["style"]) for r in list_rows([*head, "action"], moved)] == [(r[0], r[3], r[5], r[2]) for r in lines]
    assert not understood(list_rows([*head, "action"], [[*r[:4], "", *r[5:]] for r in moved]))           # no order number at all: nothing is guessed
    two = [["", *r[:4], r[3], r[5]] for r in lines]                                                       # the reference stands there twice
    assert not understood(list_rows([*head, "action"], two))
    assert shape("123456700-DEMO-T10 X") == "9-A-A9 A"


def twice(sizes: dict[str, dict[str, int]]) -> dict:
    """An order whose colour stands in the ERP under two names that differ only in a dot."""
    return {"job": "DEMO-JOB-00010", "order": "DEMO-ION-00010", "ref": "123457500-DEMO-T90S15-ABC-MOSS-51", "style": "T90S15-ABC-MOSS-51", "supplier": "DEMO GARMENTS", "kind": "S",
            "lines": [{"colour": c, "size": s, "qty": q} for c, of in sizes.items() for s, q in of.items()]}


def mossy(colour: str = "GREY/SAND", **kw) -> Sheet:
    return Sheet("T90S15-ABC-MOSS-51", "123457500", "100200", colour, "SEA", 60, [Row(k, k, s, 1, 20, 20, 6000, 5000) for k, s in enumerate(("36", "38", "40"), 1)], **kw)


def test_a_colour_that_the_erp_has_twice_is_settled_by_the_quantities(erp, settings):
    """30 December 2026: an order had "GREY/SAND" and "GREY/SAND." in the ERP, and whatever was typed the sheet could not be entered: six reports of one sheet."""
    erp.orders["DEMO-JOB-00010"] = twice({"GREY/SAND": {"36": 90, "38": 90, "40": 90}, "GREY/SAND.": {"36": 20, "38": 21, "40": 20}})
    got = run(settings, mossy())
    assert got.state == "entered" and erp.save_requests == 1, got
    assert [(r["colour"], r["size"], r["pcs"]) for r in erp.saved[-1]["rows"]] == [("GREY/SAND.", s, 20) for s in ("36", "38", "40")]


@pytest.mark.parametrize("says, doubts", [("", ["colour"]), ("", []), ("GY SAMD", ["colour"]), ("GR.SAND,GR.SAND.", [])])
def test_what_the_sheet_says_does_not_matter_when_the_erp_has_one_colour_under_two_names(erp, settings, says, doubts):
    """31 December 2026: five attempts of an office, because its short name for the colour was neither of the two."""
    erp.orders["DEMO-JOB-00010"] = twice({"GREY/SAND": {"36": 90, "38": 90, "40": 90}, "GREY/SAND.": {"36": 20, "38": 21, "40": 20}})
    got = run(settings, mossy(says, doubts=doubts), confirmed=["Entered anyway: the values as they stand in the table"] if doubts else ())
    assert got.state == "entered" and {r["colour"] for r in erp.saved[-1]["rows"]} == {"GREY/SAND."}, got


@pytest.mark.parametrize("says, colours, found", [
    ("lt. grey ecru", ["LIGHT GREY/ECRU", "DARK GREY/ECRU"], "LIGHT GREY/ECRU"), ("Ecru, Light Grey", ["LT.GREY-ECRU.", "DK.GREY-ECRU"], "LT.GREY-ECRU."), ("dark green", ["BEIGE", "DK.GREEN"], "DK.GREEN"),
    ("LTGREY", ["LIGHT GREY", "GREY"], "LIGHT GREY"), ("white", ["2XWHITE", "WHITE.."], "WHITE.."), ("navy ecru stripe", ["NAVY/ECRU-STRIPED", "RED/ECRU-STRIPED"], "NAVY/ECRU-STRIPED"),
    ("Light Grey/Ecru,Light Grey/Ecru.", ["LIGHT GREY/ECRU", "NAVY"], "LIGHT GREY/ECRU"), ("BLACK-WHITE", ["WHITE-BLACK", "BLACK/WHITE"], "BLACK/WHITE"),
    ("GREY", ["LIGHT GREY", "DARK GREY"], ""), ("", ["RED", "BLUE"], "")])
def test_a_colour_in_any_form_is_the_one_of_the_erp(says, colours, found):
    """31 December 2026, the owner: "no matter how they are formatted with a dot or a comma ... even if they give lt. grey ecru it should take it"."""
    assert our_colour(only_colour(mossy(says), colours, {}), colours)[0] == found


def test_a_colour_that_is_nearly_the_same_needs_no_question_when_the_pieces_prove_it(erp, settings):
    erp.orders["DEMO-JOB-00010"] = twice({"MOSS GREEN": {"36": 90, "38": 90, "40": 90}, "OCHRE": {"36": 20, "38": 21, "40": 20}})
    got = run(settings, mossy("OCHPF"))
    assert got.state == "entered" and {r["colour"] for r in erp.saved[-1]["rows"]} == {"OCHRE"}, got
    ordered = {"MOSS GREEN": {(36,): 20, (38,): 20, (40,): 20}, "OCHRE": {(36,): 20, (38,): 21, (40,): 20}}
    assert not colour_proven(mossy(), "OCHRE", ordered, 10) and colour_proven(mossy(), "OCHRE", {**ordered, "MOSS GREEN": {(36,): 90, (38,): 20, (40,): 20}}, 10)


def test_the_colours_to_choose_from_stand_in_quotes():
    assert our_colour(mossy("XQZ"), ["RED", "BLUE."])[1] == 'This order has the colours "RED" or "BLUE." in the ERP. The sheet says XQZ. Write one of them, exactly like that'
    ordered = {"RED": {(36,): 200}, "RED.": {(36,): 70}, "BLUE.": {}}
    assert only_colour(mossy("XQZ"), ["RED", "BLUE."], ordered).colour == "XQZ" and only_colour(mossy("RED"), ["RED", "RED."], ordered).colour == "RED"
    assert only_colour(mossy("XQZ"), ["RED", "RED."], ordered).colour == "RED."                        # 60 packed: nearer to 70


def test_a_colour_that_the_erp_has_twice_is_asked_when_the_quantities_do_not_say(erp, settings):
    erp.orders["DEMO-JOB-00010"] = twice({"GREY/SAND": {"36": 20, "38": 20, "40": 20}, "GREY/SAND.": {"36": 20, "38": 20, "40": 20}})
    first = run(settings, mossy())
    asked = 'Order 123457500 has this colour twice in the ERP: "GREY/SAND" with 60 pieces and "GREY/SAND." with 60 pieces. To choose the other one, write it exactly like that. Is it GREY/SAND?'
    assert first.state == "skipped" and first.questions == (asked,) and erp.save_requests == 0
    other = run(settings, mossy("GREY/SAND."))                                          # a person wrote the other name
    assert other.questions == (asked.replace("Is it GREY/SAND?", "Is it GREY/SAND.?"),)
    got = run(settings, mossy("GREY/SAND."), confirmed=other.questions)
    assert got.state == "entered" and erp.save_requests == 1 and {r["colour"] for r in erp.saved[-1]["rows"]} == {"GREY/SAND."}


def test_which_of_two_names_of_one_colour():
    two, sizes = ["GREY/SAND", "GREY/SAND.", "RED"], {(36,): 20, (38,): 20, (40,): 20}
    ordered = {"GREY/SAND": sizes, "GREY/SAND.": {(36,): 50, (38,): 50, (40,): 50}, "RED": sizes}
    assert colour_twice(mossy("RED"), two, ordered, 10) == ("", "") and colour_twice(mossy("BLUE"), two, ordered, 10) == ("", "")
    assert colour_twice(mossy(), two, ordered, 10) == ("GREY/SAND", "")
    assert colour_twice(mossy(doubts=["colour"]), two, ordered, 10)[1].endswith("Is it GREY/SAND?")         # not read clearly: proven or not, a person says yes
    assert colour_twice(mossy("Grey Sand"), two, {**ordered, "GREY/SAND.": sizes}, 10) == ("GREY/SAND", same_colour(mossy("Grey Sand"), "GREY/SAND"))


def test_which_size_is_which_is_only_said_when_it_is_plain():
    lines = lambda *sizes: Sheet("T80S15-ABC-SOLE-51", "123457400", "100200", "BLUE", "SEA", None, [Row(k, k, s, 1, 10, 10, 5000, 4000) for k, s in enumerate(sizes, 1)])
    names = lambda sheet, *erp: other_names(sheet, erp)[0]
    assert names(lines("18/19", "20/21"), "EU 20/21 (6-9M)", "EU 18/19 (3-6M)") == {(18, 19): "EU 18/19 (3-6M)", (20, 21): "EU 20/21 (6-9M)"}
    assert names(lines("18/19", "20/21"), "1819", "2021") == {(18, 19): "1819", (20, 21): "2021"}
    for sheet, erp in ((lines("36", "38"), ("36", "38")), (lines("36", "38"), ("36", "40")), (lines("36", "38"), ("S", "M")), (lines("36", "38"), ("0-3M", "3-6M", "6-9M")),
                       (lines("38", "36"), ("0-3M", "3-6M")), (lines("36", "38"), ("36/38", "38/40"))):
        assert other_names(sheet, erp) == ({}, ""), erp
    found, question = other_names(lines("18/19", "20/21", "22/23"), ["18", "20", "22"])                       # each name is the first number of its size: nothing to ask
    assert found == {(18, 19): "18", (20, 21): "20", (22, 23): "22"} and not question
    assert other_names(lines("18/19", "20/21"), ["0-3M", "3-6M"])[1]
    assert not other_names(lines("18/19", "20/21"), ["20", "18"])[1] and other_names(lines("18/19", "20/21"), ["20", "18"])[0][18, 19] != "20"


def test_a_sheet_that_says_neither_sea_nor_air_is_typed_as_sea(erp, settings):
    """The owner, 29 December 2026."""
    silent = replace(sheet(), ship="")
    got = run(settings, silent)
    assert got.state == "entered" and erp.save_requests == 1 and erp.saved[-1]["ship"] == 1 and silent.ship == "", got


def test_sheets_that_do_not_fit_the_order_are_skipped_and_the_next_one_goes_in(erp, settings):
    unknown = replace(sheet(), order="999999999")
    other_style = replace(sheet(), style="X99Y11-QQQ-WWWWW-111")
    no_ship = replace(sheet(), ship="", doubts=["ship mode"])       # something stands there that nobody could read
    colours = replace(sheet(), order="123456900", style="T30S15-ABC-IRIS-553")
    two_styles = replace(sheet(), order="123457000", style="T40S15-ABC-NERO1-51")
    short = copy.deepcopy(sheet()); short.rows = short.rows[:3]; short.total = 228
    got = run(settings, unknown, other_style, no_ship, colours, replace(two_styles, style="T40S15-ABC-NERO3-51"), short, sheet())
    assert [g.state for g in got] == ["no_order"] + ["skipped"] * 5 + ["entered"], got
    for outcome, words in zip(got, ["is not in the ERP", "style on the sheet", "ship mode could not be read clearly", "colours \"RED\" or \"GREEN\" in the ERP. The sheet says BLUE", "none has exactly the style of the sheet: 123457000-DEMO-T40S15-ABC-NERO1-51, 123457000-DEMO-T40S15-ABC-NERO2-51. Compare", "Size 40: 0 packed, 190 ordered"]):
        assert words in outcome.reason
    assert erp.save_requests == 1


@pytest.mark.parametrize("mode, state, words", [("silent_save", "entered", ""), ("refuse_save", "skipped", "exceeds the allowed limit"), ("lost_save", "unsure", "not in the ERP list")])
@pytest.mark.parametrize("place", ["page", "embed"])
def test_save_is_pressed_once_whatever_the_erp_answers(erp, settings, place, mode, state, words):
    erp.mode = f"{place} {mode}"
    got = run(settings, sheet())
    assert got.state == state and words in got.reason and erp.save_requests == 1


def test_a_save_that_does_not_say_what_the_sheet_says_is_held_back(erp, settings):
    erp.mode = "embed spoil"
    got = run(settings, sheet(), sheet())
    assert [g.state for g in got] == ["skipped"] * 2 and "Held back" in got[0].reason and "OfferedQty is 61 instead of 60" in got[0].reason
    assert erp.save_requests == 0


def test_the_box_size_on_the_sheet_is_typed(erp, settings):
    other = copy.deepcopy(sheet()); other.box = "50x40x45, 50x40x25"
    for r in other.rows:
        r.gross += 200                                          # these boxes weigh 1.200 and 0.900
    asked = [p.text for p in check(other)]
    assert len(asked) == 2 and run(settings, other).state == "skipped" and erp.save_requests == 0
    assert run(settings, other, confirmed=asked).state == "entered"
    assert [r["box"] for r in erp.saved[0]["rows"]] == ["50X40X45", "50X40X25", "50X40X45", "50X40X45", "50X40X25"]


def test_a_save_with_another_size_than_shown_is_held_back(erp, settings):
    erp.mode = "wrong_size"
    got = run(settings, sheet())
    assert got.state == "skipped" and "Held back" in got.reason and "the colour or the size" in got.reason and erp.save_requests == 0


def of_colour(colour: str, first: int = 20, second: int = 20) -> Sheet:
    rows = [Row(1, 1, "36", 1, first, first, 6000, 5000), Row(2, 2, "38", 1, second, second, 6200, 5200)]
    return Sheet("T30S15-ABC-IRIS-553", "123456900", "", colour, "SEA", first + second, rows)


def test_every_colour_of_an_order_is_a_packing_list_of_its_own(erp, settings):
    erp.mode = "embed"
    red = run(settings, of_colour("RED"))
    assert (red.state, red.erp_no) == ("entered", "DEMO-IPL-00001"), red
    assert [(r["colour"], r["size"], r["from"], r["pcs"]) for r in erp.saved[0]["rows"]] == [("RED", "36", 1, 20), ("RED", "38", 2, 20)]
    known = {red.erp_no: "Red"}
    again = run(settings, of_colour("RED"), known=known)
    assert again.state == "already" and "already in the ERP: DEMO-IPL-00001" in again.reason and again.questions == ()
    green = run(settings, of_colour("GREEN", 21, 19), known=known)                    # the number of the new entry, not of the first one
    assert (green.state, green.erp_no) == ("entered", "DEMO-IPL-00002"), green
    assert [(r["colour"], r["pcs"]) for r in erp.saved[1]["rows"]] == [("GREEN", 21), ("GREEN", 19)] and erp.save_requests == 2


def in_erp(no, order, style, pieces):
    return {"no": no, "job": "X", "ref": f"{order}-DEMO-{style}", "style": style, "order": "X", "supplier": "X", "quantity": pieces, "rows": []}


def test_what_is_entered_already_is_looked_up_without_typing(erp, settings):
    erp.saved = [in_erp("DEMO-IPL-00031", "123456700", "T10S54-ABC-ROSE-551", 419), in_erp("DEMO-IPL-00032", "123456900", "T30S15-ABC-IRIS-553", 40)]
    with Session(settings, practice=False, headless=True, patience=6) as s:
        known = s.known()
        assert {no: [str(e) for e in found] for no, found in known.entries.items()} == {
            "123456700": ["DEMO-IPL-00031, 419 pieces"], "123456900": ["DEMO-IPL-00032, 40 pieces"], "100000100": ["DEMO-IPL-00000, 12 pieces"]}
        found = s.look_up(sheet())
        assert found.state == "already" and "DEMO-IPL-00031, 419 pieces. This sheet has 426" in found.reason
        assert s.look_up(of_colour("GREEN")) is None                                        # two colours: only a person knows which one it is
        assert s.look_up(of_colour("GREEN"), {"DEMO-IPL-00032": "Green"}).state == "already"   # entered by this program
        assert s.look_up(replace(sheet(), order="123456800")) is None
        nothing = s.look_up(replace(sheet(), order="123457200", style="T60S15-ABC-FERN-51"))                     # said before anybody answers questions about this sheet
        assert nothing.state == "blocked" and "nothing left to pack for order 123457200" in nothing.reason
        assert ('signed in to the ERP as "' in nothing.reason and "another supplier" in nothing.reason) == (settings.login == "supplier")
        erp.saved[0]["quantity"] = 200
        assert s.look_up(sheet()).state == "skipped"
        assert s.enter(replace(sheet(), order="999999999")).state == "no_order"
    assert erp.save_requests == 0


def test_an_entry_of_unknown_colour_is_a_question(erp, settings):
    erp.saved = [{"no": "DEMO-IPL-00077", "job": "DEMO-JOB-00003", "ref": "123456900-DEMO-X", "style": "X", "order": "X", "supplier": "X", "quantity": 40, "rows": []}]
    asked = run(settings, of_colour("GREEN", 20, 30))
    assert asked.state == "skipped" and erp.save_requests == 0
    assert asked.questions == ("Order 123456900 is already in the ERP: DEMO-IPL-00077, 40 pieces. Is that another colour than GREEN?", "Size 38: 30 packed, 20 ordered")
    assert run(settings, of_colour("RED", 20, 30), confirmed=asked.questions).state == "skipped"                # the answer was about GREEN
    assert run(settings, of_colour("", 20, 20)).questions == ()                                                 # no colour on the sheet: nobody can say
    assert run(settings, of_colour("GREEN", 20, 30), confirmed=asked.questions).erp_no == "DEMO-IPL-00002"


def test_colours_that_look_alike_are_a_question():
    colours = ["NAVY-1", "NAVY-2", "RED"]
    assert our_colour(of_colour("Navy 1"), colours) == ("NAVY-1", "")
    assert colour_questions(of_colour("NAVY 1"), colours, []) == ["Order 123456900 also has the colour NAVY-2 in the ERP. Is it really NAVY 1?"]
    assert colour_questions(of_colour("RED"), colours, []) == []
    assert "The sheet does not say a colour" in our_colour(of_colour(""), colours)[1] and our_colour(of_colour("NAVY"), colours)[0] == ""


def test_sizes_in_another_order_in_the_erp(erp, settings):
    got = run(settings, replace(sheet(), order="123457100", style="T50S15-ABC-LOTUS-51"))
    assert got.state == "entered", got
    assert sorted((r["from"], r["to"], r["size"], r["pcs"]) for r in erp.saved[0]["rows"]) == [(1, 3, "36", 20), (4, 4, "36", 18), (5, 10, "38", 25), (11, 18, "40", 24), (19, 19, "40", 6)]


def test_a_long_sheet_whose_lines_scroll_under_the_totals(erp, settings):
    """In the real ERP the heading TTL PCS and lines scrolled out of sight were taken for the total."""
    pieces = [("36", 20)] * 3 + [("36", 15)] + [("38", 25)] * 5 + [("38", 20)] + [("40", 24)] * 7 + [("40", 22)]
    rows = [Row(i, i, size, 1, n, n, n * 250 + 1000, n * 250) for i, (size, n) in enumerate(pieces, 1)]
    got = run(settings, replace(sheet(), rows=rows, total=sum(n for _, n in pieces)))
    assert got.state == "entered", got
    assert [(r["from"], r["size"], r["pcs"]) for r in erp.saved[0]["rows"]] == [(i, s, n) for i, (s, n) in enumerate(pieces, 1)]


def test_practice_mode_cannot_save_even_if_the_button_is_pressed(erp, settings):
    with Session(settings, practice=True, headless=True, patience=4) as s:
        s._open_list()
        s._open_order(sheet())
        s._order_info(sheet())
        s._fill(sheet())
        assert s._save(sheet()).state == "skipped"
    assert erp.save_requests == 0


def test_wrong_password_is_tried_once(erp, settings):
    with pytest.raises(StopBatch, match="user name or password"):
        run(replace(settings, password="wrong"), sheet())
    assert erp.login_tries == 1
    assert "s3cret-pw" not in repr(replace(settings, password="s3cret-pw"))


@pytest.mark.parametrize("url, there", (("http://x/Login/LoginIndex", True), ("http://x/SupplierLogin/SupplierLoginIndex", True), ("http://x/SupplierDefaultPage/SupplierDefaultPage?UserName=login", False),
                                        ("http://login.example/DefaultPage/DefaultPage", False)))
def test_the_login_page_is_known_by_its_address(url, there):
    """The real login page for suppliers has no "/login" in its address. While it loaded again it had no password box, and the program believed that it was signed in."""
    from types import SimpleNamespace
    assert Session._at_login(SimpleNamespace(page=SimpleNamespace(url=url))) == there


def test_unreachable_erp_stops_the_batch(settings):
    with pytest.raises(StopBatch, match="cannot be reached"):
        run(replace(settings, address="http://127.0.0.1:9/"), sheet())


def test_a_bad_line_is_tried_again(erp, settings):
    """The first tour on a weak connection gave up after one failed try."""
    erp.mode = "embed bad_line"
    assert run(settings, sheet()).state == "entered"
    assert erp.failures == 0 and erp.save_requests == 1


def test_a_login_that_is_still_open_is_taken_over(erp, settings):
    """The ERP lets one person in per login and asks "User Already LogIn ... Relogin?". The owner wants yes: it is the person's own old window."""
    erp.in_use = True
    assert run(settings, sheet()).state == "entered"
    assert erp.relogins == 1 and erp.save_requests == 1 and erp.logouts == 1 and not erp.sessions


def test_a_login_that_cannot_be_taken_over_is_asked_for_once(erp, settings):
    erp.in_use = erp.stubborn = True
    with pytest.raises(StopBatch, match="someone else is using the same credentials") as stop:
        run(settings, sheet())
    assert erp.in_use and erp.logouts == 0 and erp.login_tries == 2      # one try and one yes
    assert stop.value.passing                   # worth trying again later, unlike a wrong password


def test_the_program_signs_out_at_the_end(erp, settings):
    assert run(settings, sheet()).state == "entered"
    assert erp.logouts == 1 and not erp.sessions


def test_a_window_that_somebody_closes_does_not_leave_the_login_open(erp, settings):
    """The owner closed the ERP window without knowing what it was. The ERP then refused the next login of the program itself."""
    with Session(settings, practice=False, headless=True, patience=6) as s:
        assert s.enter(sheet()).state == "entered"
        s.page.close()
        with pytest.raises(StopBatch, match="window was closed.*Press Resume") as stop:
            s.enter(sheet())
        assert not stop.value.passing and erp.sessions
    assert erp.logouts == 1 and not erp.sessions
    assert run(settings, sheet()).state == "already" and erp.save_requests == 1


def test_a_window_that_dies_right_after_signing_in_does_not_leave_the_login_open(erp, settings):
    with Session(settings, headless=True, patience=6) as s:
        s._login()
        assert erp.sessions
        s.page.close()
    assert erp.logouts == 1 and not erp.sessions


def test_a_window_that_somebody_closes_while_the_lists_are_read(erp, settings):
    """26 Dec, on purpose: it was called a fault of the program."""
    with Session(settings, practice=False, headless=True, patience=6) as s:
        plain = s._settled_rows
        s._settled_rows = lambda: (s.page.close(), plain())[1]
        with pytest.raises(StopBatch, match="window was closed.*Press Resume") as stop:
            s.known()
        assert not stop.value.passing


@pytest.mark.parametrize("practice", [True, False])
def test_the_window_says_what_it_is_and_the_label_is_in_nobodys_way(erp, settings, practice):
    with Session(settings, practice=practice, headless=True, patience=6) as s:
        s._open_list()
        label = s.page.locator("packflow-label")
        assert label.is_visible() and "Autoflow" not in s.page.locator("html").text_content()
        box = label.bounding_box()
        under = s.page.evaluate("([x, y]) => document.elementFromPoint(x, y).tagName", [box["x"] + 5, box["y"] + 5])
        assert box["height"] > 20 and box["y"] > 700 and under != "PACKFLOW-LABEL"
        s.page.screenshot(path=str(settings.profile_dir.parent / "label.png"))


def test_the_browser_does_not_ask_about_passwords(erp, settings):
    """On the real ERP Chrome's warning "found in a data breach" lay over the page and took the click on ADD NEW."""
    file = settings.profile_dir / "Default/Preferences"
    for before in ("", "not json", '{"profile": {"name": "kept"}}'):
        if before:
            file.write_text(before, "utf-8")
        with Session(settings, practice=True, headless=True, patience=6) as s:
            s._open_list()
        chosen = json.loads(file.read_text("utf-8"))
        assert chosen["credentials_enable_service"] is False and chosen["profile"]["password_manager_leak_detection"] is False
    assert chosen["profile"]["name"] == "kept"


def test_a_person_who_signs_in_during_the_batch_is_signed_out(erp, settings):
    with Session(settings, practice=False, headless=True, patience=6) as s:
        assert s.enter(sheet()).state == "entered"
        erp.sessions.clear()
        erp.in_use = True
        assert s.enter(replace(sheet(), order="123457100", style="T50S15-ABC-LOTUS-51")).state == "entered"
        assert not erp.in_use and erp.relogins == 1 and erp.save_requests == 2


def test_a_sheet_with_a_problem_never_reaches_the_erp(erp, settings):
    bad = sheet(); bad.rows[0].pieces = 21
    assert run(settings, bad).state == "skipped" and erp.login_tries == 0


def test_rules_without_a_browser():
    assert same_style("T105I4-ABC-ROSE", "T10S14-ABC-ROSE(154)(XY)") and not same_style("T10S14-ABC-ROSE", "X99Y77-QQQ-LILY")
    assert quantity_problems(sheet(), {(36,): 75, (38,): 145, (40,): 190}, 10) == []
    assert quantity_problems(sheet(), {(36,): 75, (38,): 100}, 10) == ["Size 38: 150 packed, 100 ordered", "Size 40 is not in this order"]
    heavy = sheet()
    heavy.rows[0].gross = 12500
    assert too_heavy(sheet()) == [] and "at most 12.000" in too_heavy(heavy)[0].text
    assert [str(v) for v in totals_for(sheet()).values()] == ["426", "116.7", "135.1", "19"]


def test_unclear_letters_in_style_and_colour_are_settled_by_the_order_in_the_erp(erp, settings):
    slips = replace(sheet(), style="T10S54-A8C-RQSE-55", colour="BLVF", doubts=["style", "colour", "article number"])
    other = replace(slips, style="X99Y11-QQQ-WWWWW-111")
    two_colours = replace(of_colour("RED"), doubts=["colour"])
    got = run(settings, other, two_colours, slips)
    assert [g.state for g in got] == ["skipped", "skipped", "entered"], got
    assert "style on the sheet" in got[0].reason and got[1].questions == ("The sheet says RED. The ERP has RED for order 123456900. Is this the same colour?",)
    assert erp.save_requests == 1


@pytest.mark.parametrize("doubt", ["order number", "ship mode", "box size", "page total", "heading", "carton lines"])
def test_any_other_doubt_never_reaches_the_erp(erp, settings, doubt):
    assert run(settings, replace(sheet(), doubts=[doubt])).state == "skipped" and erp.save_requests == 0


def test_a_colour_spelled_nearly_alike_is_asked_and_never_chosen(erp, settings):
    asked = run(settings, of_colour("GRENE", 20, 30))
    assert asked.state == "skipped" and erp.save_requests == 0
    assert asked.questions == ("The sheet says GRENE. The ERP has GREEN for order 123456900. Is this the same colour?", "Size 38: 30 packed, 20 ordered")
    assert run(settings, of_colour("GRENE", 20, 30), confirmed=asked.questions).state == "skipped" and erp.save_requests == 0         # the yes changes the sheet, not the rule
    unclear = run(settings, replace(of_colour("GRENE"), doubts=["colour"]))
    assert unclear.questions == asked.questions[:1]
    assert run(settings, of_colour("GREEN", 20, 30), confirmed=asked.questions).state == "entered"
    assert {r["colour"] for r in erp.saved[0]["rows"]} == {"GREEN"}


def test_enter_anyway_asks_nothing_in_the_erp_either(erp, settings):
    from packflow.checks import NO_QUESTIONS
    odd = of_colour("GRENE", 20, 30)                                                    # another spelling, and more pieces than ordered
    refused = run(settings, replace(odd, rows=[odd.rows[0], replace(odd.rows[1], size="99")]), confirmed=[NO_QUESTIONS])
    assert refused.state == "skipped" and "99" in refused.reason and erp.save_requests == 0         # what the ERP does not have cannot be entered
    assert run(settings, odd, confirmed=[NO_QUESTIONS]).state == "entered"
    assert {r["colour"] for r in erp.saved[0]["rows"]} == {"GREEN"} and erp.saved[0]["quantity"] == 50


def test_one_number_with_several_styles_is_chosen_by_the_exact_style(erp, settings):
    """Another style of the same number and colour is entered already: it is neither this packing list nor chosen for it."""
    rows = [Row(1, 3, "36", 3, 25, 75, 6000, 5000)]
    one, two = (Sheet(f"T40S15-ABC-NERO{n}-51", "123457000", "100200", "BLUE", "SEA", 75, rows) for n in (1, 2))
    asked = run(settings, one)
    assert asked.questions == ("Order 123457000 has several styles in the ERP: T40S15-ABC-NERO1-51, T40S15-ABC-NERO2-51. Does the paper say T40S15-ABC-NERO1-51?",) and not erp.saved
    first = run(settings, one, confirmed=asked.questions)
    assert first.state == "entered" and "NERO1" in erp.saved[0]["ref"]
    known = {first.erp_no: "BLUE"}
    asked = run(settings, two, known=known)
    assert len(asked.questions) == 1 and asked.questions[0].endswith("say T40S15-ABC-NERO2-51?"), asked
    got = run(settings, two, confirmed=asked.questions, known=known)
    assert got.state == "entered" and "NERO2" in erp.saved[1]["ref"] and erp.save_requests == 2
    again = run(settings, two, confirmed=asked.questions, known={**known, got.erp_no: "BLUE"})
    assert again.state == "already" and got.erp_no in again.reason and erp.save_requests == 2


def there(erp, no, job, ref, style):
    erp.saved.append({"no": no, "job": job, "ref": ref, "style": style, "order": "x", "supplier": "DEMO GARMENTS", "quantity": 75, "rows": []})


@pytest.mark.parametrize("style", ["", "NERO1-51 NEW", "T40S15-ABC-NERO1-51-A"])
def test_an_entry_whose_style_is_written_differently_may_be_the_sheet_itself(erp, settings, style):
    """Every entry without exactly the style of the sheet was taken for another style of the number, and the list was entered twice."""
    there(erp, "OLD-7", "DEMO-JOB-00004", "123457000-DEMO-T40S15-ABC-NERO1-51", style)
    one = Sheet("T40S15-ABC-NERO1-51", "123457000", "100200", "BLUE", "SEA", 75, [Row(1, 3, "36", 3, 25, 75, 6000, 5000)])
    got = run(settings, one, confirmed=("Order 123457000 has several styles in the ERP: T40S15-ABC-NERO1-51, T40S15-ABC-NERO2-51. Does the paper say T40S15-ABC-NERO1-51?",))
    assert got.state == ("skipped" if style else "already") and "already in the ERP" in got.reason and "OLD-7" in got.reason and erp.save_requests == 0, got


def test_an_entry_of_unknown_colour_is_asked_about_also_beside_a_known_one(erp, settings):
    """One of two entries had exactly the style of the sheet, and the other one was forgotten."""
    there(erp, "OLD-1", "DEMO-JOB-00003", "123456900-DEMO-T30S15-ABC-IRIS-553", "T30S15-ABC-IRIS-553")
    there(erp, "OLD-2", "DEMO-JOB-00003", "123456900-DEMO-T30S15-ABC-IRIS-553", "T30S15-ABC-IRIS-553 NEW")
    green = Sheet("T30S15-ABC-IRIS-553", "123456900", "100200", "GREEN", "SEA", 40, [Row(1, 1, "36", 1, 20, 20, 6000, 5000), Row(2, 2, "38", 1, 20, 20, 6000, 5000)])
    got = run(settings, green, known={"OLD-1": "RED"})
    assert got.state == "skipped" and any("OLD-2" in q for q in got.questions) and erp.save_requests == 0, got


def test_when_something_is_odd_a_look_alike_number_is_asked_first(erp, settings):
    """A misread digit is often another real order of a like style with like quantities. So an odd quantity or another colour asks for the number too, but only where there is such a neighbour."""
    first = next(o for o in erp.orders.values() if o["ref"].startswith("123456700"))
    fits = sheet()
    near = "Order 123456700: the ERP has the same style in 123456701 too. Does the paper say 123456700?"
    less = copy.deepcopy(fits); less.rows[3] = Row(11, 18, "40", 8, 20, 160, 7300, 6300); less.total = 394
    other = replace(copy.deepcopy(fits), colour="RED")
    unclear = replace(copy.deepcopy(other), doubts=["colour"])
    assert run(settings, less).questions == ("Size 40: 166 packed, 190 ordered",)          # no neighbour with this style: only the quantity
    erp.orders["NEAR"] = {**first, "job": "NEAR", "ref": first["ref"].replace("123456700", "123456701")}
    odd, red, spelled = run(settings, less, other, replace(copy.deepcopy(fits), colour="BLU"), practice=True)
    assert odd.questions == (near, "Size 40: 166 packed, 190 ordered") and spelled.state == "practised"
    assert red.questions == (near, "The sheet says RED. The ERP has BLUE for order 123456700. Is this the same colour?")
    assert run(settings, less, confirmed=["Size 40: 166 packed, 190 ordered"]).questions == (near,)       # the yes to the quantity is none to the number
    assert run(settings, unclear, practice=True).state == "practised" and erp.save_requests == 0
    got = run(settings, less, confirmed=odd.questions)
    assert got.state == "entered" and erp.save_requests == 1


def test_an_order_with_6_digits_is_entered_after_the_question_about_its_look_alikes(erp, settings):
    first = next(o for o in erp.orders.values() if o["ref"].startswith("123456700"))
    for n, no in enumerate(("100010", "100020", "100030")):
        erp.orders[f"DEMO-JOB-9{n}"] = {**copy.deepcopy(first), "job": f"DEMO-JOB-9{n}", "ref": f"{no}-DEMO-T10S54-ABC-ROSE-551"}
    with Session(settings, practice=True, headless=True, patience=6) as s:
        assert {"100010", "100020", "100030", "123456700"} <= {*s.known().orders}
    mine = replace(sheet(), order="100020")
    near = run(settings, replace(mine, style="T10S54-ABC-ROSE-557"))                    # good enough for 9 digits, not for 6
    assert near.state == "skipped" and "Compare the order number and the style with the paper" in near.reason and not near.questions
    asked = run(settings, mine)
    assert asked.questions == ("Order 100020: the ERP has the same style in 100010, 100030 too. Does the paper say 100020?",) and erp.save_requests == 0
    got = run(settings, mine, confirmed=asked.questions)
    assert got.state == "entered" and erp.save_requests == 1 and erp.saved[0]["ref"].startswith("100020-")
    with Session(settings, practice=True, headless=True, patience=6) as s:
        assert [e.no for e in s.known().entries["100020"]] == [got.erp_no]


@pytest.mark.parametrize("sheet_says, colours, found", [("LAVENDER", ["LIGHT GREY", "NAVY", "LAVANDER"], "LAVANDER"), ("LAVERDER", ["NAVY", "LAVANDER"], "LAVANDER"), ("NAVY 3", ["NAVY-1", "NAVY-2"], ""),
                                                        ("NAVY", ["NAVY-1", "NAVY-2", "RED"], ""), ("BLUE", ["GREY", "NAVY"], ""), ("", ["GREY", "NAVY"], "")])
def test_the_nearest_colour(sheet_says, colours, found):
    assert nearest_colour(of_colour(sheet_says), colours) == found


@pytest.mark.parametrize("sheet_says, colours, found", [
    ("YLEL", ["BLACK", "LILAC", "YELLOW"], "YELLOW"), ("BLUE SAND PRINTED", ["OCHRE-SAND-PRINTED", "BLEU-SAND-PRINTED"], "BLEU-SAND-PRINTED"),
    ("LT.GREY", ["DARK GREY", "LIGHT GREY"], "LIGHT GREY"), ("DK GREY", ["DARK GREY", "LIGHT GREY"], "DARK GREY"),
    ("DCHPE-SAND-PRINTED", ["OCHRE-SAND-PRINTED", "BLEU-SAND-PRINTED"], "OCHRE-SAND-PRINTED"),                     # the words that both have made both look near
    ("SAND PRINTED", ["OCHRE-SAND-PRINTED", "BLEU-SAND-PRINTED"], ""), ("XQZ", ["BLACK", "LILAC", "YELLOW"], "")])
def test_a_misread_colour_finds_its_name_in_the_erp(sheet_says, colours, found):
    """31 December 2026, an office: YLEL was not put right, and "Write the colour as the ERP has it" was asked."""
    assert nearest_colour(of_colour(sheet_says), colours) == found


def test_the_pieces_tell_the_colour_when_its_name_does_not():
    mine = of_colour("XQZ")
    mine.rows = [Row(k + 1, k + 1, str(size), 1, n, n, 9000, 8000) for k, (size, n) in enumerate({38: 40, 40: 60, 42: 50}.items())]
    fits, not_this = {(38,): 40, (40,): 61, (42,): 50}, {(38,): 80, (40,): 10, (42,): 50}
    assert nearest_colour(mine, ["BLACK", "LILAC"], {"BLACK": not_this, "LILAC": fits}, 5) == "LILAC"
    assert nearest_colour(mine, ["BLACK", "LILAC"], {"BLACK": fits, "LILAC": fits}, 5) == ""                       # two of them: nobody knows
    mine.rows[0].doubts.append("size")
    assert nearest_colour(mine, ["BLACK", "LILAC"], {"BLACK": not_this, "LILAC": fits}, 5) == ""


def test_a_sheet_that_a_person_enters_anyway(erp, settings):
    odd = copy.deepcopy(sheet()); odd.rows[0].gross += 300                              # no box weighs that much
    weight = [p for p in check(odd) if p.code == "weights"]
    assert len(weight) == 1 and run(settings, odd).state == "skipped" and erp.save_requests == 0
    assert run(settings, odd, confirmed=[answer_to(p, odd) for p in check(odd)]).state == "entered"
    assert [r["box"] for r in erp.saved[0]["rows"]] == ["X".join(map(str, box)) for box in ((l.cells["length"], l.cells["width"], l.cells["height"]) for l in lines_for(odd))]
