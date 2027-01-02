"""Correcting a skipped sheet by hand. Made-up data."""
from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

from packflow import checks, correct, settings
from packflow.checks import check
from packflow.inbox import Refused
from packflow.sheet import BLANK, PRINTED, Row, Sheet
from packflow.store import Store, to_sheet
from tests.fakes import good
from tests.test_engine import A, B, run  # noqa: F401  (run is a fixture)

QUESTION = "Size 44/46: 60 packed, 80 ordered"


def odd_carton() -> Sheet:
    """Carton 6 holds 6 pieces on the paper but weighs like 8."""
    rows = [Row(1, 5, "36/38", 5, 22, 110, 10300, 9300), Row(6, 6, "36/38", 1, 6, 6, 4100, 3400), Row(7, 9, "40/42", 3, 20, 60, 10100, 9100)]
    return Sheet("T10-ABC-DEMO-100", A, "100200", "BLUE", "SEA", 176, rows)


def record(sheet=None, problems=None, **more) -> dict:
    found = problems if problems is not None else [{"code": p.code, "text": p.text, "row": p.row} for p in (check(sheet) if sheet else [])]
    values = json.loads(json.dumps(sheet, default=vars)) if sheet else None
    return {"sheet": values, "problems": found, "boxes": [[0, 10 * i, 5, 5] for i in range(len(sheet.rows) if sheet else 0)],
            "confirmed": [], "by_hand": "", **more}


def texts(answer, only_open=True):
    return [p["text"] for p in answer["problems"] if not (only_open and p["confirmed"])]


def test_a_wrong_number_is_shown_and_can_be_corrected():
    rec = record(odd_carton())
    form = correct.as_form(rec)
    assert {**form["rows"][1], "doubts": 0} == {"first": "6", "last": "6", "size": "36/38", "pieces": "6", "net": "3.400", "gross": "4.100", "doubts": 0,
                                               "unclear": False, "seen": False, "line": 1}
    sheet, answer = correct.judge(rec, form)
    assert sheet is None and not answer["ok"] and texts(answer) == ["Carton 6: net 3.400 is not usual for 6 pieces of size 36/38. About 2.500 would fit cartons 1 to 5"]
    assert answer["problems"][0]["row"] == 1 and answer["problems"][0]["confirm"]
    form["rows"][1]["pieces"] = "8"
    assert texts(correct.judge(rec, form)[1]) == ["The lines add up to 178, the page total says 176"]
    form["total"] = "178"
    sheet, answer = correct.judge(rec, form)
    assert answer["ok"] and check(sheet) == [] and (sheet.rows[1].pieces, sheet.rows[1].total, sheet.total) == (8, 8, 178)
    assert answer["sums"] == {"cartons": 9, "pieces": 178, "net": "77.200", "gross": "85.900"} and answer["lines"][0] == "5 x 22 = 110"


def test_a_person_can_confirm_an_unusual_weight_but_not_a_sum():
    rec, form = record(odd_carton()), correct.as_form(record(odd_carton()))
    said = texts(correct.judge(rec, form)[1])
    sheet, answer = correct.judge(rec, {**form, "confirmed": said})
    assert answer["ok"] and answer["confirmed"] == said and sheet.rows[1].pieces == 6
    other = {**copy.deepcopy(form), "confirmed": said}
    other["rows"][1]["net"], other["rows"][1]["gross"] = "3.600", "4.300"         # another number asks again
    assert not correct.judge(rec, other)[1]["ok"]
    form["total"] = "175"
    wrong = texts(correct.judge(rec, {**form, "confirmed": said})[1])
    assert wrong == ["The lines add up to 176, the page total says 175"]
    assert not correct.judge(rec, {**form, "confirmed": said + wrong})[1]["ok"]


def test_a_plainly_read_weight_stays_plain_and_a_typed_one_does_not():
    sheet = good(A)
    for r in sheet.rows:
        r.firm = True
    rec, form = record(sheet), correct.as_form(record(sheet))
    assert all(r.firm for r in correct.judge(rec, form)[0].rows)
    form["rows"][1]["net"], form["rows"][1]["gross"] = "3.600", "4.300"
    assert [r.firm for r in correct.judge(rec, form)[0].rows] == [k != 1 for k in range(len(sheet.rows))]


def test_a_net_weight_that_was_left_empty_has_to_be_typed():
    """Neither "This is right" nor Enter anyway gets past it."""
    sheet = good(A)
    want, sheet.rows[1].net, sheet.rows[1].doubts = sheet.rows[1].net, 0, ["gross weight", "net weight"]
    rec, form = record(sheet), correct.as_form(record(sheet))
    assert form["rows"][1]["net"] == "" and form["rows"][1]["gross"]
    form["rows"][1]["seen"] = True
    for click in ({}, {"anyway": True}):
        answer = correct.judge(rec, {**form, **click})[1]
        assert not answer["ok"] and any("write the net weight" in p["text"] and p["row"] == 1 and not p["confirm"] for p in answer["problems"])
    form["rows"][1]["net"] = checks.kg(want)
    assert correct.judge(rec, form)[1]["ok"]


def test_unclear_lines_count_only_after_a_person_compared_them():
    sheet = good(A)
    sheet.rows[1].doubts, sheet.doubts = ["net weight"], ["order number"]
    rec, form = record(sheet), correct.as_form(record(sheet))
    assert form["unclear"] == ["order number"] and [r["unclear"] for r in form["rows"]] == [False, True]
    found = correct.judge(rec, form)[1]
    assert [(p["code"], p["row"]) for p in found["problems"]] == [("look", None), ("look", 1)] and not any(p["confirm"] for p in found["problems"])
    form["seen"] = form["rows"][1]["seen"] = True
    fixed, answer = correct.judge(rec, form)
    assert answer["ok"] and not fixed.doubts and not fixed.rows[1].doubts
    sheet.doubts, sheet.rows[1].doubts = ["second reading"], []
    assert all(r["unclear"] for r in correct.as_form(record(sheet))["rows"])


@pytest.mark.parametrize("reason, name", [(BLANK, "blank"), ("second reading", "unsure"), ("carton lines", "unsure"), ("corrections", "unsure")])
def test_every_line_is_compared_but_only_the_unclear_one_is_called_unclear(reason, name):
    sheet = good(A)
    sheet.doubts, sheet.rows[1].doubts = [reason], ["net weight"]
    rec, form = record(sheet), correct.as_form(record(sheet))
    assert form["every"] == name and correct.as_form(record(good(A)))["every"] == ""
    codes = lambda: [(p["code"], p["row"]) for p in correct.judge(rec, form)[1]["problems"]]
    assert codes() == [("compare", 0), ("look", 1)]
    form["rows"][1]["seen"] = True
    fixed, answer = correct.judge(rec, form)
    assert codes() == [("compare", 0)] and fixed is None and not answer["ok"]              # a clear line counts only after the tick too
    said = {**form, "confirmed": texts(answer)}
    assert correct.judge(rec, said)[0] is None                                             # and an answer in words is no tick
    form["rows"][0]["seen"] = True
    assert correct.judge(rec, form)[1]["ok"]


def test_of_a_printed_form_only_the_unclear_lines_are_asked_and_then_the_whole_table_once():
    sheet = good(A)
    sheet.doubts, sheet.rows[1].doubts = [PRINTED], ["net weight"]
    rec, form = record(sheet), correct.as_form(record(sheet))
    assert form["every"] == "" and [r["unclear"] for r in form["rows"]] == [False, True] and form["unclear"] == [] and correct.whole(rec)
    form["rows"][1]["seen"] = True
    assert correct.judge(rec, form)[1]["ok"] and correct.judge(rec, form)[1]["whole"]


def test_a_line_that_contradicts_itself_on_the_paper_stays_a_question():
    sheet = good(A)
    sheet.rows[1].total = 20                    # the paper says 1 x 30 = 20
    rec, form = record(sheet), correct.as_form(record(sheet))
    answer = correct.judge(rec, form)[1]
    assert texts(answer) == ["Carton 4: 1 x 30 is 30, the page says 20"] and answer["problems"][0]["confirm"]
    assert correct.judge(rec, {**form, "confirmed": texts(answer)})[1]["ok"]
    form["rows"][1]["pieces"], form["total"] = "20", "80"
    form["rows"][1]["net"], form["rows"][1]["gross"] = "5.300", "6.300"
    assert correct.judge(rec, form)[1]["ok"]


@pytest.mark.parametrize("change, words", [
    ({"first": ""}, "Line 1: write the carton number"), ({"last": "x"}, "Cartons 1 to x: the last carton number must be a whole number"),
    ({"last": "0"}, "last carton number must be"), ({"first": "9"}, "the last carton number is smaller"), ({"pieces": "2O"}, "pieces in each carton must be"),
    ({"pieces": "\u0662"}, "must be a whole number"), ({"net": ""}, "write the net weight"), ({"gross": "6000"}, "in kg, for example 9.300"),
    ({"net": "-5"}, "in kg, for example"), ({"size": ""}, "write the size"), ({"size": "XL"}, "write the size"), ({"net": "5.0000"}, "in kg")])
def test_typed_text_that_is_no_value(change, words):
    form = correct.as_form(record(good(A)))
    form["rows"][0].update(change)
    sheet, answer = correct.judge(record(good(A)), form)
    assert sheet is None and any(words in t for t in texts(answer)), texts(answer)


def test_a_sheet_that_was_not_read_is_typed_from_nothing():
    rec = record(problems=[{"code": "", "text": "The photo is blurred.", "row": None}])
    form = correct.as_form(rec)
    assert form["rows"] == [] and not correct.judge(rec, form)[1]["ok"]
    form.update({"order": "100 000 001", "style": "T10", "article": "7", "colour": "RED", "ship": "sea", "total": "50", "rows": [
        {"first": "1", "last": "2", "size": "44 / 46", "pieces": "20", "net": "5", "gross": "6,0"},
        {"first": "3", "last": "", "size": '"', "pieces": "10", "net": "2.5", "gross": "3.2"}]})
    sheet, answer = correct.judge(rec, form)
    assert answer["ok"], answer
    assert sheet.order == A and sheet.ship == "SEA" and sheet.rows == [Row(1, 2, "44/46", 2, 20, 40, 6000, 5000), Row(3, 3, "44/46", 1, 10, 10, 3200, 2500)]
    assert texts(correct.judge(rec, {**form, "ship": ""})[1]) == ["Choose Sea or Air"]
    assert form["ship"] == "SEA" or correct.as_form(rec)["ship"] == ""      # nothing was read, so nothing is filled in
    heavy = copy.deepcopy(form)
    heavy["rows"][0].update({"net": "11.5", "gross": "12.5"})
    assert "The ERP accepts at most 12.000" in " ".join(texts(correct.judge(rec, heavy)[1]))


def test_what_the_erp_found_unusual_can_be_confirmed():
    rec = record(good(A), [{"code": "quantity", "text": QUESTION, "row": None}])
    form = correct.as_form(rec)
    answer = correct.judge(rec, form)[1]
    assert texts(answer) == [QUESTION] and answer["problems"][0]["confirm"]
    assert correct.judge(rec, {**form, "confirmed": [QUESTION]})[1]["ok"]


def anyway(rec, form):
    return correct.judge(rec, {**form, "anyway": True})


def test_enter_anyway_takes_the_table_as_it_stands_without_a_question():
    """Owner, 26 Dec 2026: one click, nothing to tick."""
    sheet = odd_carton(); sheet.rows[1].pieces = sheet.rows[1].total = 8; sheet.total = 180; sheet.rows[2].gross = 10400           # 1.300: no box; and the total is 178
    sheet.doubts, sheet.rows[0].doubts = ["order number", "ship mode"], ["size"]
    rec, form = record(sheet, [{"code": "quantity", "text": QUESTION, "row": None}]), correct.as_form(record(sheet))
    assert not correct.judge(rec, form)[1]["ok"]
    fixed, answer = anyway(rec, form)
    assert answer["ok"] and fixed.rows[2].gross == 10400 and fixed.total == 180 and checks.NO_QUESTIONS in answer["confirmed"]
    assert checks.unanswered(checks.check(fixed), answer["confirmed"], fixed) == []                 # the ERP part finds nothing to ask either
    form["rows"][2]["gross"] = "10.500"
    assert anyway(rec, form)[0].rows[2].gross == 10500                                              # what stands there now counts


def test_the_question_about_look_alikes_has_a_click_of_its_own():
    orders = {"100010": ["T10-ABC-DEMO-100"], "100020": ["T10-ABC-DEMO-100"]}
    rec = record(replace(good("100010"), doubts=["order number"]))
    form = correct.as_form(rec); form["seen"] = True
    text = "Order 100010: the ERP has the same style in 100020 too. Does the paper say 100010?"
    fixed, answer = correct.judge(rec, form, orders)
    assert fixed is None and texts(answer) == [text] and answer["problems"][0]["confirm"]
    assert correct.judge(rec, {**form, "anyway": True}, orders)[0].order == "100010"
    form = correct.as_form(rec); form["seen"] = True; form["confirmed"] = [text]
    fixed, answer = correct.judge(rec, form, orders)
    assert fixed.order == "100010" and answer["ok"] and answer["confirmed"] == [text]
    newer = "Order 100010: the ERP has the same style in 100020, 100030 too. Does the paper say 100010?"          # what the ERP part asked counts, its list is the newest
    asked = {**rec, "problems": [{"code": "order_twin", "text": newer, "row": None}], "confirmed": [text]}
    assert texts(correct.judge(asked, form, orders)[1]) == [newer] and correct.judge(asked, {**form, "confirmed": [newer]}, orders)[0]


@pytest.mark.parametrize("change, words", [({"order": "12345678X"}, "not a number"), ({"ship": ""}, "Sea or Air"), ({"box": "40x30"}, "Box size"), ({"gross": "13.500"}, "at most 12.000"),
                                           ({"gross": "9.000"}, "gross must be more than net"), ({"pieces": "x"}, "whole number"), ({"first": "5"}, "in another line too")])
def test_enter_anyway_never_skips_what_the_erp_needs(change, words):
    sheet = odd_carton(); sheet.rows[1].pieces = sheet.rows[1].total = 8; sheet.total = 178; sheet.rows[2].gross = 10400
    rec, form = record(sheet), correct.as_form(record(sheet))
    for key, value in change.items():
        (form if key in form else form["rows"][2])[key] = value
    fixed, answer = anyway(rec, form)
    assert fixed is None and words in " ".join(answer["anyway"]["first"])
    assert correct.judge(rec, {**form, "confirmed": [checks.NO_QUESTIONS, *(checks.FORCED + p["text"] for p in answer["problems"]), *(p["text"] for p in answer["problems"])]})[0] is None


def test_enter_anyway_still_asks_about_a_list_that_is_in_the_erp_already():
    """The one question that stays: the same packing list must not go in twice."""
    asked = f"Order {A} is already in the ERP: X-1, 40 pieces. Is that another colour than BLUE?"
    rec = record(good(A), [{"code": "colour", "text": asked, "row": None}])
    form = correct.as_form(rec)
    fixed, answer = anyway(rec, form)
    assert fixed is None and answer["anyway"]["first"] == [asked]
    assert anyway(rec, {**form, "confirmed": [asked]})[1]["ok"]


def test_a_colour_that_is_spelled_nearly_alike_takes_the_spelling_of_the_erp_after_a_yes():
    sheet = odd_carton(); sheet.rows[1].pieces = sheet.rows[1].total = 8; sheet.total = 178; sheet.colour, sheet.doubts = "LAVENDER", ["colour"]
    same, other = checks.same_colour(sheet, "LAVANDER"), f"Order {A} is already in the ERP: X-1, 40 pieces. Is that another colour than LAVANDER?"
    rec = record(sheet, [{"code": "same_colour", "text": same, "row": None}, {"code": "colour", "text": other, "row": None}])
    form = correct.as_form(rec)
    answer = correct.judge(rec, form)[1]
    assert texts(answer) == [same] and same.startswith(f"The sheet says LAVENDER. The ERP has LAVANDER for order {A}.") and correct.judge(rec, {**form, "anyway": True})[1]["anyway"]["first"] == [other]
    answer = correct.judge(rec, {**form, "confirmed": [same]})[1]                       # yes: now the question about the other list comes
    assert texts(answer) == [other] and answer["confirmed"] == [same]
    fixed, answer = correct.judge(rec, {**form, "confirmed": [same, other]})
    assert answer["ok"] and (fixed.colour, fixed.doubts) == ("LAVANDER", [])
    typed = correct.judge(rec, {**form, "confirmed": [same], "colour": "GREY"})         # the yes was about LAVENDER
    assert typed[1]["ok"] and typed[0].colour == "GREY" and typed[1]["confirmed"] == []


# --- in a batch

def fix(r, number, **change):
    rec = r.store.sheet(number)
    form = {**correct.as_form(rec), **change}
    return form, r.engine.correct(number, form)


def test_a_corrected_sheet_is_entered_without_reading_it_again(run):
    r = run()
    r.go(A + " wrong", B)
    r.wait()
    assert r.states() == ["skipped", "entered"] and r.world.saved == [B]
    first = r.ids()[0]
    form, answer = fix(r, first)
    assert not answer["ok"] and r.states() == ["skipped", "entered"] and r.engine.mode == "idle"
    form["rows"][1]["net"] = "8.000"
    r.world.reached.clear()
    assert r.engine.correct(first, form)["ok"]
    r.wait()
    assert r.world.saved == [B, A] and r.states() == ["entered", "entered"] and ("read", A) not in r.world.reached
    done = r.store.sheet(first)
    assert json.loads(done["by_hand"])["rows"][1]["net"] == 7400 and to_sheet(done).rows[1].net == 8000 and done["boxes"][1] == [10, 70, 300, 40]
    with pytest.raises(Refused):
        r.engine.correct(first, form)


def test_a_corrected_sheet_joins_the_batch_that_runs(run):
    r = run()
    r.go(A + " wrong", B)
    gate = r.world.hold("type", B)
    r.at("type", B)
    form = correct.as_form(r.store.sheet(r.ids()[0]))
    form["rows"][1]["net"] = "8.000"
    assert r.engine.correct(r.ids()[0], form)["ok"] and r.engine.mode == "running"
    gate.set()
    r.wait()
    assert r.world.saved == [B, A] and len(r.store.batches()) == 1


def test_an_unread_photo_is_typed_by_hand(run):
    r = run()
    r.go(A + " blurred")
    r.wait()
    sheet = correct.as_form(record(good(A)))
    fix(r, r.ids()[0], **sheet)
    r.wait()
    assert r.world.saved == [A] and r.store.sheet(r.ids()[0])["by_hand"] == "{}"


def test_the_erp_asks_and_the_answer_goes_with_the_sheet(run):
    r = run()
    r.world.asks = (QUESTION,)
    r.go(A)
    r.wait()
    assert r.states() == ["skipped"] and r.store.sheet(1)["problems"] == [{"code": "quantity", "text": QUESTION, "row": None}]
    assert not fix(r, 1)[1]["ok"]
    assert fix(r, 1, confirmed=[QUESTION])[1]["ok"]
    r.wait()
    assert r.world.saved == [A] and r.world.typed[-1][1] == [QUESTION]
    r.go(B)
    r.wait()
    assert r.states() == ["skipped"] and r.world.typed[-1][1] == []         # an answer never counts for another sheet


def test_a_corrected_sheet_keeps_its_values_when_practice_becomes_real(run):
    r = run(practice=True)
    r.go(A + " wrong")
    r.wait()
    form = correct.as_form(r.store.sheet(1))
    form["rows"][1]["net"] = "8.000"
    r.engine.correct(1, form)
    r.wait()
    assert r.states() == ["practised"]
    settings.save(replace(settings.load(), practice=False))
    r.engine.enter_for_real(1)
    r.wait()
    assert r.world.saved == [A] and r.world.typed[-1][0].rows[1].net == 8000


def test_try_again_reads_the_photo_afresh(run):
    r = run()
    r.world.asks = (QUESTION, "Size 48/50: 30 packed, 90 ordered")
    r.go(A)
    r.wait()
    assert fix(r, 1, confirmed=list(r.world.asks), colour="GREEN")[1]["ok"]
    r.world.asks += ("Size 40/42: 0 packed, 50 ordered",)
    r.wait()
    assert r.states() == ["skipped"] and to_sheet(r.store.sheet(1)).colour == "GREEN"
    r.engine.retry(1)
    r.wait()
    again = r.store.sheet(1)
    assert again["state"] == "skipped" and again["by_hand"] == "" and again["confirmed"] == [] and to_sheet(again).colour == "BLUE"


def test_a_database_from_before_the_correction_page_still_opens(tmp_path):
    old = Store(tmp_path / "a.db")
    batch = old.new_batch()
    old.add_sheet(batch, "p.jpg", tmp_path / "p.jpg")
    for table, column in (("sheets", "confirmed"), ("sheets", "by_hand"), ("batches", "source"), ("batches", "grp")):
        old._run(f"alter table {table} drop column {column}")
    old.close()
    for _ in range(2):
        new = Store(tmp_path / "a.db")
        assert new.sheets(batch)[0]["confirmed"] == [] and new.sheets(batch)[0]["by_hand"] == ""
        new.close()


def test_an_answer_about_the_colour_is_not_asked_again_after_the_next_question():
    sheet = odd_carton(); sheet.rows[1].pieces = sheet.rows[1].total = 8; sheet.total = 178
    asked = f"Order {A} is already in the ERP: X-1, 40 pieces. Is that another colour than BLUE?"
    rec = record(sheet, [{"code": "colour", "text": asked, "row": None}])
    form = correct.as_form(rec)
    assert texts(correct.judge(rec, form)[1]) == [asked]
    done, answer = correct.judge(rec, {**form, "confirmed": [asked]})
    assert done and answer["confirmed"] == [asked]
    later = record(sheet, [{"code": "quantity", "text": "Size 40/42: 60 packed, 80 ordered", "row": None}], confirmed=[asked], by_hand="1")
    answer = correct.judge(later, correct.as_form(later))[1]
    assert texts(answer) == ["Size 40/42: 60 packed, 80 ordered"] and answer["confirmed"] == [asked]
    assert asked not in texts(correct.judge(later, {**correct.as_form(later), "colour": "GREEN"})[1], only_open=False)      # it was about BLUE


def test_the_box_size_can_be_typed_and_has_to_be_a_size():
    sheet = odd_carton(); sheet.rows[1].pieces = sheet.rows[1].total = 8; sheet.total = 178
    for r in sheet.rows:
        r.gross += 200                                          # boxes of 1.200 and 0.900
    rec = record(sheet)
    form = correct.as_form(rec)
    assert "The size of the box is missing" in texts(correct.judge(rec, form)[1])[0]
    assert texts(correct.judge(rec, {**form, "box": "50x40"})[1])[0].startswith("Box size: write length x width x height")
    answer = correct.judge(rec, {**form, "box": "50 x 40 x 40, 50x40x20"})[1]
    assert [p["code"] for p in answer["problems"]] == ["new_box"] * 2 and all(p["confirm"] for p in answer["problems"])
    done, _ = correct.judge(rec, {**form, "box": "50 x 40 x 40, 50x40x20", "confirmed": texts(answer)})
    assert done.box == "50x40x40, 50x40x20"


def test_the_count_of_a_box_size_goes_along_when_a_person_puts_the_size_right():
    """30 December 2026: read as 60x30x44, corrected to 60x30x40, and still "The paper says 17 cartons of 60x30x44, but by the weights there are 0"."""
    assert correct._renamed({"60x30x44": 17}, "60x30x40, 60x30x20") == {"60x30x40": 17}
    assert correct._renamed({"60x30x44": 17, "60x30x20": 6}, "60x30x40, 60x30x20") == {"60x30x40": 17, "60x30x20": 6}
    assert correct._renamed({"40x30x40": 4, "40x30x20": 1}, "40x30x40, 40x30x20") == {"40x30x40": 4, "40x30x20": 1}
    assert correct._renamed({"60x30x44": 17}, "") == {"60x30x44": 17}
    rows = [Row(1, 5, "36", 5, 20, 100, 11600, 10400), Row(6, 6, "36", 1, 5, 5, 3500, 2600)]
    rec = record(Sheet("T10-ABC-DEMO-100", A, "100200", "BLUE", "SEA", 105, rows, ["box size"], box="60x30x44, 60x30x20", by_box={"60x30x44": 5}))
    sheet, answer = correct.judge(rec, {**correct.as_form(rec), "box": "60x30x40, 60x30x20", "seen": True})
    assert not [t for t in texts(answer) if "60x30x44" in t] and sheet.by_box == {"60x30x40": 5}


def test_the_cartons_counted_by_box_stay_a_question_until_the_weight_is_right():
    rows = [Row(1, 5, "36/38", 5, 22, 110, 10300, 9300), Row(6, 6, "36/38", 1, 15, 15, 6900, 6200)]
    rec = record(Sheet("T10-ABC-DEMO-100", A, "100200", "BLUE", "SEA", 125, rows, box="40x30x40, 40x30x20", by_box={"40x30x40": 6}))
    form = correct.as_form(rec)
    first = correct.judge(rec, form)[1]
    assert not first["ok"] and ("box_count", True) in [(p["code"], p["confirm"]) for p in first["problems"]]
    form["rows"][1]["gross"] = "7.200"
    sheet, answer = correct.judge(rec, form)
    assert answer["ok"] and sheet.by_box == {"40x30x40": 6}


def test_an_unclear_colour_is_asked_only_when_the_order_has_several():
    sheet = good(A)
    sheet.doubts = ["style", "colour", "article number"]
    rec = record(sheet)
    form = correct.as_form(rec)
    fixed, answer = correct.judge(rec, form)
    assert form["unclear"] == [] and answer["ok"] and fixed.doubts == ["style", "colour", "article number"]           # the ERP part still knows
    said = f"This order has the colours BLUE, NAVY in the ERP. {correct.UNREAD_COLOUR}. Write it as the ERP has it"
    back = record(sheet, [{"code": "", "text": said, "row": None}])
    form = correct.as_form(back)
    assert form["unclear"] == ["colour"] and correct.judge(back, form)[0] is None
    assert "colour" not in correct.judge(back, {**form, "seen": True})[0].doubts                                    # compared: it is that colour
    assert "colour" not in correct.judge(rec, {**correct.as_form(rec), "colour": "NAVY"})[0].doubts                  # typed by a person
    sheet.style = ""
    assert correct.as_form(record(sheet))["unclear"] == ["style"]


def test_the_erp_part_says_it_in_the_words_that_are_looked_for():
    from pathlib import Path
    from packflow.erp import driver
    assert correct.UNREAD_COLOUR in Path(driver.__file__).read_text("utf-8")


@pytest.mark.parametrize("lines, open_lines, doubts, whole", [(12, 0, ["order number"], False), (12, 4, [], False), (12, 5, [], True), (4, 3, [], False), (5, 4, [], True), (30, 10, [], False), (12, 0, [BLANK], True), (12, 0, [PRINTED], True)])
def test_when_the_whole_sheet_is_compared_after_the_questions(lines, open_lines, doubts, whole):
    rows = [vars(Row(i, i, "36", 1, 20, 20, 6000, 5000, ["size"] if i <= open_lines else [])) for i in range(1, lines + 1)]
    record = {"sheet": {"rows": rows, "doubts": doubts, "total": 20 * lines}, "by_hand": "", "problems": [], "confirmed": []}
    assert correct.whole(record) == whole and correct.whole({**record, "by_hand": "{}"})
    assert correct.whole({**record, "problems": [{"code": "box_count", "text": "The paper says 5 cartons of 40x30x40", "row": None}]})


def test_enter_anyway_is_not_stopped_by_a_box_size_that_was_misread():
    """28 Dec 2026: 40x30x40 was read as 40x30x90, the cartons weighed 1.000 and 0.700, and a person could not get past it."""
    sheet = odd_carton()
    sheet.rows[1].gross, sheet.rows[1].net = sheet.rows[1].net + 700, sheet.rows[1].net
    sheet.rows[2].gross = sheet.rows[2].net + 1000
    sheet.box, sheet.doubts = "40x30x90", ["box size"]
    rec, form = record(sheet), correct.as_form(record(sheet))
    assert correct.judge(rec, {**form, "seen": True})[0] is None                             # Check and enter still says it
    fixed, answer = anyway(rec, form)
    assert fixed.box == "40x30x40, 40x30x20" and checks.FORCED + "box size 40x30x40, 40x30x20, as the weights say" in answer["confirmed"]
    assert anyway(rec, {**form, "box": "50x30x40"})[0] is None                               # what a person typed is never changed
    sheet.box, sheet.doubts = "40x30x40", []                                                 # one of the two printed sizes was not seen at all, and the other was clear
    rec, form = record(sheet), correct.as_form(record(sheet))
    assert anyway(rec, form)[0].box == "40x30x40, 40x30x20"
    for typed in ("40x30x20, 40x30x20", "40x30x20", "40x30x40"):                             # a person typed one of the two usual sizes, and was refused three times (2 January 2027)
        assert anyway(rec, {**form, "box": typed})[0].box == "40x30x40, 40x30x20"
    sheet.box, sheet.doubts = "40x30x40, 40x30x90", ["box size"]                             # the larger number would have made 40x30x40 the small carton
    rec, form = record(sheet), correct.as_form(record(sheet))
    assert anyway(rec, form)[0].box == "40x30x40, 40x30x20"
    for other in ("60x30x40", "60x30x20"):                                                   # a box that is known from real sheets, and only one of the two was read
        sheet.box = other
        rec, form = record(sheet), correct.as_form(record(sheet))
        assert anyway(rec, form)[0] is None and "Write the full carton" in " ".join(texts(anyway(rec, form)[1]))
        assert anyway(rec, {**form, "box": "60x30x40, 60x30x20"})[0].box == "60x30x40, 60x30x20"
    light = odd_carton()                                                                     # the page names one box, and every carton weighs 0.700 without the clothes
    for r in light.rows:
        r.gross = r.net + 700
    light.box = "40x30x40"
    assert anyway(record(light), correct.as_form(record(light)))[0].box == "40x30x40"
    for true in ("40x30x40, 40x30x25", "40x30x50, 40x30x20"):                                # a box of another size may be true
        sheet.box = true
        rec, form = record(sheet), correct.as_form(record(sheet))
        assert anyway(rec, form)[0].box == true
    for misread in ("40x30x90, 40x30x20", "40x30x40, 40x30x70", "40x80x40, 40x30x20"):       # no carton of 1 kg is that long
        sheet.box = misread
        rec, form = record(sheet), correct.as_form(record(sheet))
        assert anyway(rec, form)[0].box == "40x30x40, 40x30x20", misread
        assert anyway(rec, {**form, "box": "40x30x40, 40x30x25"})[0].box == "40x30x40, 40x30x25"


@pytest.mark.parametrize("nothing", ("0", "0.000", "0,0"))
def test_a_weight_of_nothing_is_no_weight(nothing):
    rec, form = record(odd_carton()), correct.as_form(record(odd_carton()))
    form["rows"][0]["net"] = nothing
    fixed, answer = anyway(rec, form)
    assert fixed is None and "write the net weight" in " ".join(texts(answer))
