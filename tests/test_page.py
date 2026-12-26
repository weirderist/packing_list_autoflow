"""The page itself, clicked in a headless Chrome."""
import json
import re
import threading

import pytest
from playwright.sync_api import expect, sync_playwright

from packflow import checks, inbox, paths, phones, server, settings
from test_relay_client import FakeRelay, picture, put
from tests.fakes import HEAD, NoPrint, World, lists, until

A, B = "100000001", "100000002"
# A fault of the page itself is caught and shown as a message, "Cannot read properties of undefined", so "pageerror" never sees it.
BROKEN = """addEventListener("DOMContentLoaded", () => new MutationObserver(() => {
  const text = document.getElementById("message")?.textContent || "";
  if (/undefined|is not a function|is not defined|of null|\\[object/.test(text)) window.broken(text);
}).observe(document.body, { childList: true, subtree: true, characterData: true }));"""


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path))
    monkeypatch.setattr(phones, "EVERY", 0.3)
    world = World()
    app = server.App(world.parts, inbox.Inbox(settle=0))
    web = server.Server(app)
    threading.Thread(target=web.serve_forever, args=(0.05,), daemon=True).start()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1366, "height": 768})
        page.faults = []
        page.on("pageerror", lambda e: page.faults.append(str(e)))
        page.expose_function("broken", lambda text: page.faults.append(text))
        page.add_init_script(BROKEN)
        page.goto(f"http://127.0.0.1:{web.server_port}/?key={app.add_key()}")
        page.world, page.folder = world, tmp_path
        yield page
        browser.close()
    app.ended.set()
    web.shutdown()
    web.server_close()
    app.close()
    assert page.faults == []


def login(page, practice=True, look_first=False):
    page.get_by_role("button", name="Settings", exact=True).click()
    page.get_by_label("ERP address").fill("http://erp.example")
    page.get_by_label("User name").fill("someone")
    page.get_by_label("Password").fill("made-up-pass")
    page.get_by_label("On", exact=True).check() if practice else page.get_by_label("Off, save in the ERP").check()
    page.get_by_label("A person compares them once" if look_first else "Enter them without asking").check()
    page.get_by_role("button", name="Save settings").click()
    expect(page.get_by_text("Settings saved.")).to_be_visible()
    page.get_by_role("button", name="Batch", exact=True).click()


def enter_twice(page):
    """Two presses one right after the other, however slow the PC is."""
    page.evaluate("for (let i = 0; i < 2; i++) document.activeElement.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }))")


def as_table(page):
    page.get_by_role("button", name="Show the whole sheet").click()


def photo(page, name, text):
    file = page.folder / name
    file.write_bytes(HEAD + text.encode())
    return file


def test_a_busy_login_is_waited_for(page):
    login(page, practice=False)
    page.world.login_fails, page.world.login_busy = "Someone else is using this login", True
    page.set_input_files("#files", [photo(page, "a.jpg", A)])
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.get_by_role("heading", name="Waiting for the ERP")).to_be_visible()
    expect(page.get_by_text("tries again by itself every 5 minutes")).to_be_visible()
    page.world.login_fails = ""
    page.get_by_role("button", name="Try now").click()
    until(lambda: page.world.saved == [A])


def test_finished_sheets_are_packed_for_training(page, monkeypatch):
    opened = []
    monkeypatch.setattr(server.os, "startfile", opened.append, raising=False)
    monkeypatch.setattr(server, "__version__", "0.9.1")
    expect(page.locator("#beta")).to_have_text("Beta 0.9.1")
    page.get_by_role("button", name="Settings", exact=True).click()
    page.get_by_role("button", name="Make the file").click()
    expect(page.get_by_text("There are no new finished sheets")).to_be_visible()
    login(page)
    page.set_input_files("#files", [photo(page, "a.jpg", A)])
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.get_by_text("Practised, not saved", exact=True)).to_be_visible()
    assert opened == []
    page.get_by_role("button", name="Settings", exact=True).click()
    page.get_by_role("button", name="Make the file").click()
    expect(page.get_by_text("1 sheet is in the file")).to_be_visible()
    assert [f.suffix for f in opened[0].iterdir()] == [".zip"]
    monkeypatch.setattr(server, "__version__", "1.0.0")
    expect(page.locator("#beta")).to_be_hidden()


def test_first_start_leads_to_the_settings(page):
    expect(page.get_by_role("heading", name="Fill in the ERP login")).to_be_visible()
    expect(page.get_by_role("button", name="Start", exact=True)).to_have_count(0)
    page.get_by_role("button", name="Open Settings").click()
    login(page)
    expect(page.get_by_role("heading", name="No new photos")).to_be_visible()


def test_practised_sheets_for_real_and_a_new_photo(page):
    login(page)
    page.set_input_files("#files", [photo(page, "a.jpg", A), photo(page, "b.jpg", B + " blurred")])
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.get_by_text("Practised, not saved", exact=True)).to_be_visible()
    expect(page.get_by_role("cell", name="New photo needed")).to_be_visible()
    assert page.world.practised == [A] and page.world.saved == []

    page.get_by_role("button", name="Open sheet 2").click()
    with page.expect_file_chooser() as chooser:
        page.get_by_role("button", name="Choose a new photo").click()
    chooser.value.set_files(photo(page, "better.jpg", B))
    expect(page.get_by_text("Practised, not saved", exact=True)).to_have_count(2)
    assert page.world.practised == [A, B]

    login(page, practice=False)
    page.get_by_role("button", name="Enter these for real").click()
    page.locator("dialog").get_by_role("button", name="Cancel").click()
    assert page.world.saved == []
    page.get_by_role("button", name="Enter these for real").click()
    page.get_by_role("button", name="Enter for real", exact=True).click()
    expect(page.get_by_text("Entered", exact=True)).to_have_count(2)
    assert page.world.saved == [A, B]


def test_after_practice_the_page_says_that_nothing_was_saved_and_one_button_changes_that(page):
    """25 Dec: the users saw everything typed into the ERP and the window close, and looked for the list in vain."""
    login(page)
    page.set_input_files("#files", [photo(page, "a.jpg", A), photo(page, "b.jpg", B)])
    expect(page.get_by_text("Practice mode is on: the sheets are typed into the ERP, but nothing is saved.")).to_be_visible()
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.get_by_role("heading", name="Nothing was saved in the ERP")).to_be_visible()
    expect(page.get_by_text("2 sheets were only practised in batch 1: typed into the ERP and closed without saving.")).to_be_visible()
    expect(page.get_by_role("button", name="Enter these for real")).to_have_count(1)
    page.get_by_role("button", name="Enter these for real").click()
    expect(page.locator("dialog")).to_contain_text("2 practised sheets will be typed again and saved in the ERP. Practice mode is turned off: from now on every sheet is saved.")
    page.locator("dialog").get_by_role("button", name="Cancel").click()
    expect(page.locator("#practice")).to_be_visible()
    assert page.world.saved == [] and settings.load().practice
    page.get_by_role("button", name="Enter these for real").click()
    page.get_by_role("button", name="Enter for real", exact=True).click()
    expect(page.get_by_text("Entered", exact=True)).to_have_count(2)
    expect(page.locator("#practice")).to_be_hidden()
    expect(page.get_by_role("heading", name="Nothing was saved in the ERP")).to_have_count(0)
    assert page.world.saved == [A, B] and not settings.load().practice


def test_an_order_with_6_digits_is_compared_and_its_look_alikes_are_named(page):
    """25 Dec: a real order had 6 digits and was refused. Three other orders had the same style, one of them differed by one digit."""
    page.world.known = lists("100010 100020 100030")
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", "100010 short")])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()
    asked = page.locator(".ask h3")
    expect(asked).to_have_text("Top of the page. Not clear: the order number")
    page.wait_for_timeout(420)
    page.keyboard.press("Enter")
    expect(asked).to_have_text("Order 100010: the ERP has the same style in 100020, 100030 too. Does the paper say 100010?")
    page.wait_for_timeout(420)
    page.keyboard.press("Enter")                                                     # Enter alone never answers this
    page.wait_for_timeout(1500)                                                      # it is shown again, and takes no click for 0.4 seconds
    expect(asked).to_have_text("Order 100010: the ERP has the same style in 100020, 100030 too. Does the paper say 100010?")
    page.get_by_role("button", name="Yes. This is on the paper.").click()
    until(lambda: page.world.saved == ["100010"])
    assert page.world.typed[-1][1] == ["Order 100010: the ERP has the same style in 100020, 100030 too. Does the paper say 100010?"]


def test_a_held_or_hasty_enter_never_turns_practice_mode_off(page):
    login(page)
    page.set_input_files("#files", [photo(page, "a.jpg", A)])
    page.get_by_role("button", name="Start", exact=True).click()
    start, dialog = page.get_by_role("button", name="Enter these for real"), page.locator("dialog")
    expect(start).to_be_visible()
    start.focus()
    for _ in range(25):                                                              # held down for a second
        page.keyboard.down("Enter")
        page.wait_for_timeout(40)
    page.keyboard.up("Enter")
    expect(dialog).to_be_visible()
    page.keyboard.press("Enter")                                                     # Enter alone means Cancel here
    expect(dialog).to_be_hidden()
    start.focus()
    page.keyboard.press("Enter")
    page.wait_for_timeout(120)
    page.keyboard.press("Enter")
    page.wait_for_timeout(600)
    start.dblclick()
    page.wait_for_timeout(600)
    assert settings.load().practice and page.world.saved == []


def test_the_question_counts_the_sheets_that_still_wait_and_a_refusal_is_shown(page):
    login(page)
    gate = page.world.hold("type", A)
    page.set_input_files("#files", [photo(page, "a.jpg", A), photo(page, "b.jpg", B)])
    page.get_by_role("button", name="Start", exact=True).click()
    until(lambda: ("type", A) in page.world.reached)
    page.get_by_role("button", name="Stop", exact=True).click()
    expect(page.get_by_role("heading", name="Stopping after this sheet")).to_be_visible()
    gate.set()
    page.get_by_role("button", name="Enter these for real").click()
    expect(page.locator("dialog")).to_contain_text("1 practised sheet will be typed again and saved in the ERP. 1 sheet of this batch that is still waiting will be saved too.")
    page.route("**/api/for_real*", lambda route: route.fulfill(status=409, content_type="application/json", body='{"error": "Sheets are being entered. Wait until they are done, then try again."}'))
    page.get_by_role("button", name="Enter for real", exact=True).click()
    expect(page.locator("#message")).to_have_text("Sheets are being entered. Wait until they are done, then try again.")
    assert page.world.saved == []


def test_the_page_says_under_which_supplier_the_erp_has_the_list(page):
    """25 Dec: a sheet was saved, but the users were signed in as another supplier and could not find it."""
    page.world.supplier = "DEMO GARMENTS"
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A)])
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.get_by_role("cell", name="PK-1, under DEMO GARMENTS")).to_be_visible()
    page.get_by_role("button", name="Open sheet 1 of batch 1").click()
    expect(page.get_by_text("ERP number PK-1, under DEMO GARMENTS")).to_be_visible()


def test_phone_code_and_phone_photos(page):
    relay = FakeRelay()
    login(page)
    page.get_by_role("button", name="Phones").click()
    page.get_by_role("button", name="Open Settings").click()
    page.get_by_label("Address for phone photos").fill(relay.url)
    page.get_by_role("button", name="Save settings").click()
    expect(page.get_by_text("Settings saved.")).to_be_visible()
    page.get_by_role("button", name="Phones").click()
    page.get_by_role("button", name="Show phone code").click()
    code = page.get_by_alt_text("Phone code")
    expect(code).to_be_visible()
    until(lambda: code.evaluate("image => image.naturalWidth") > 300)
    first, old = code.get_attribute("src"), phones._pairing(phones.settings.load())

    page.get_by_role("button", name="Make a new code").click()
    page.locator("dialog").get_by_role("button", name="Make a new code").click()
    expect(page.get_by_text("The new code is ready.")).to_be_visible()
    assert code.get_attribute("src") != first and old.channel in relay.closed

    new, id = phones._pairing(phones.settings.load()), "ab" * 16
    from packflow import relay_client
    assert put(new.relay, new.channel, id, relay_client.seal_photo(new, id, picture())) == 201
    page.get_by_role("button", name="Batch", exact=True).click()
    expect(page.get_by_role("heading", name="1 batch waiting")).to_be_visible()
    expect(page.get_by_role("cell", name="Phone", exact=True)).to_be_visible()
    assert put(new.relay, new.channel, "cd" * 16, b"rubbish") == 201
    expect(page.get_by_text("could not be opened")).to_be_visible(timeout=9000)
    page.get_by_role("button", name="Close message").click()
    expect(page.get_by_text("could not be opened")).to_have_count(0)
    state = page.evaluate("fetch('/api/state').then(r => r.text())") + page.evaluate("fetch('/api/settings').then(r => r.text())")
    assert new.key not in state and new.secret not in state and json.loads(page.evaluate("fetch('/api/state').then(r => r.text())"))["mode"] == "idle"
    relay.shutdown()
    relay.server_close()
    expect(page.get_by_text("Phone photos: No internet connection.")).to_be_visible(timeout=9000)


def test_a_skipped_sheet_is_corrected_in_its_table(page):
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " wrong"), photo(page, "b.jpg", B + " blurred")])
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.get_by_text("New photo needed")).to_be_visible()
    until(lambda: page.evaluate("fetch('/api/state').then(r => r.json())")["mode"] == "idle")
    page.get_by_role("button", name="Open sheet 1").click()
    as_table(page)
    problems, send = page.locator(".reasons"), page.get_by_role("button", name="Check and enter")
    expect(problems).to_contain_text("Carton 4: gross 9.000 and net 7.400 do not fit a known box")
    expect(page.locator(".values tr.wrong")).to_have_count(1)
    send.click()
    expect(page.get_by_text("Not entered yet.")).to_be_visible()
    assert page.world.saved == []

    page.get_by_label("Line 2 net").fill("8.0")
    expect(problems).to_have_text("Everything fits.")
    page.get_by_role("button", name="Add a line").click()                 # a line that was missed between the others
    page.get_by_label("Line 2 first carton").fill("5")
    page.get_by_label("Line 2 last carton").fill("5")
    page.get_by_label("Line 3 first carton").fill("4")
    page.get_by_label("Line 3 first carton").press("Tab")
    expect(page.get_by_label("Line 2 first carton")).to_have_value("4")
    expect(page.get_by_label("Line 2 last carton")).to_be_focused()
    page.get_by_role("button", name="Delete line 2").click()
    page.get_by_label("Line 2 first carton").fill("4")
    page.get_by_label("Line 2 last carton").fill("4")
    page.get_by_role("button", name="Back").click()                      # what was typed is kept
    page.get_by_role("button", name="Open sheet 1").click()
    expect(page.get_by_label("Line 2 net")).to_have_value("8.0")
    expect(page.get_by_text("4 cartons, 90 pieces, net 23.000 kg, gross 27.000 kg")).to_be_visible()
    send.click()
    expect(page.get_by_text("Entered", exact=True)).to_be_visible()
    assert page.world.saved == [A] and page.world.typed[-1][0].rows[1].net == 8000

    page.get_by_role("button", name="Open sheet 2").click()                # nothing was read: the table starts empty
    expect(problems).to_contain_text("The photo is blurred.")
    for label, value in {"Order": B, "Style": "T10-ABC-DEMO-100", "Article": "100200", "Colour": "BLUE", "Page total": "20"}.items():
        page.get_by_label(label, exact=True).fill(value)
    page.get_by_role("button", name="Add a line").click()
    for label, value in {"size": "44/46", "pieces": "20", "net": "5", "gross": "6"}.items():
        page.get_by_label(f"Line 1 {label}").fill(value)
    expect(problems).to_contain_text("does not say Sea or Air")
    page.get_by_label("Air", exact=True).check()
    send.click()
    expect(page.get_by_text("Entered", exact=True)).to_have_count(2)
    assert page.world.saved == [A, B] and page.world.typed[-1][0].ship == "AIR"


def test_a_clear_sheet_waits_for_one_look_and_one_click(page):
    login(page, practice=False, look_first=True)
    page.set_input_files("#files", [photo(page, "a.jpg", A)])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()
    expect(page.get_by_text("Everything was read clearly. Compare the sheet with the photo once")).to_be_visible()
    page.screenshot(path=str(page.folder / "look.png"), full_page=True)
    assert page.world.saved == []
    page.get_by_role("button", name="Check and enter").click()
    expect(page.get_by_text("Entered", exact=True)).to_be_visible()
    assert page.world.saved == [A]


def test_batches_wait_in_a_queue_and_can_be_paused_and_cancelled(page):
    C, D = "100000003", "100000004"
    login(page, practice=False)
    for files, text in [((A, B), "2 photos added as batch 1."), ((C,), "1 photo added as batch 2."), ((D,), "1 photo added as batch 3.")]:
        page.set_input_files("#files", [photo(page, f"{f}.jpg", f) for f in files])
        expect(page.get_by_text(text)).to_be_visible()
    expect(page.get_by_role("heading", name="3 batches waiting")).to_be_visible()
    gate = page.world.hold("type", A)
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.get_by_role("heading", name="Entering: batch 1, 0 of 2 done")).to_be_visible()
    expect(page.get_by_text("2 more batches wait.")).to_be_visible()
    page.get_by_role("button", name="Pause batch 2").click()
    expect(page.get_by_role("button", name="Resume batch 2")).to_be_visible()
    page.get_by_role("button", name="Cancel batch 3").click()
    page.locator("dialog").get_by_role("button", name="Keep it").click()
    expect(page.get_by_role("button", name="Cancel batch 3")).to_be_visible()
    page.get_by_role("button", name="Cancel batch 3").click()
    page.get_by_role("button", name="Cancel this batch").click()
    expect(page.get_by_role("button", name="Cancel batch 3")).to_have_count(0)
    gate.set()
    until(lambda: page.world.saved == [A, B])
    expect(page.get_by_role("heading", name="No new photos")).to_be_visible()
    page.get_by_role("button", name="Resume batch 2").click()
    until(lambda: page.world.saved == [A, B, C])
    page.get_by_role("button", name="History").click()
    page.get_by_role("row", name="Cancelled").get_by_role("button", name="Open").click()
    page.get_by_role("button", name="Put back batch 3").click()
    until(lambda: page.world.saved == [A, B, C, D])


def test_a_sheet_that_does_not_say_sea_or_air_asks_with_two_buttons(page):
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " noship"), photo(page, "b.jpg", B + " wrong")])
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.get_by_text("The sheet does not say Sea or Air")).to_be_visible()
    expect(page.get_by_role("cell", name="To correct", exact=True)).to_have_count(2)
    until(lambda: page.evaluate("fetch('/api/state').then(r => r.json())")["mode"] == "idle")
    expect(page.get_by_role("button", name="Sea, sheet 2")).to_have_count(0)          # it has another problem
    page.get_by_role("button", name="Air, sheet 1 of batch 1").click()
    until(lambda: page.world.saved == [A])
    assert page.world.typed[-1][0].ship == "AIR"


def test_close_asks_during_a_batch_and_then_closes_the_window(page):
    login(page)
    gate = page.world.hold("read", A)
    page.set_input_files("#files", [photo(page, "a.jpg", A)])
    page.get_by_role("button", name="Start", exact=True).click()
    until(lambda: ("read", A) in page.world.reached)
    page.evaluate("state = { ...state, mode: 'idle' }")                         # the page has not heard yet that the batch runs
    page.get_by_role("button", name="Close", exact=True).click()
    page.locator("#ask").get_by_role("button", name="Cancel").click()
    expect(page.get_by_role("button", name="Pause all")).to_be_visible()       # nothing has ended
    page.evaluate("window.close = () => { document.title = 'closed'; }")
    page.get_by_role("button", name="Close", exact=True).click()
    expect(page.locator("#ask")).to_be_visible()                                # before the batch ends: then there is nothing to ask
    gate.set()
    page.locator("#ask").get_by_role("button", name="Close").click()
    expect(page.get_by_text("The program is closed. You can close this window.")).to_be_visible(timeout=20000)
    expect(page).to_have_title("closed")
    expect(page.get_by_role("button", name="Restart", exact=True)).to_be_disabled()


def test_the_status_shows_what_is_done_and_what_needs_a_person(page):
    page.world.known = lists(f"{A} {B} 100000004", x100000001=89)
    login(page, practice=False)
    expect(page.get_by_role("heading", name="Status")).to_have_count(0)                  # nothing to tell yet
    page.set_input_files("#files", [photo(page, n, t) for n, t in (("a.jpg", A + " unclear"), ("b.jpg", B), ("c.jpg", "100000003"), ("d.jpg", "100000004 unclear"))])
    page.get_by_role("button", name="Start", exact=True).click()
    status = page.get_by_role("region", name="Status")
    expect(status).to_contain_text("All sheets are processed. 2 need a person.")
    for name in ("1 Entered today", "1 Already entered", "1 Order not found", "1 To correct"):
        expect(status.get_by_role("button", name=name)).to_be_visible()
    expect(page.get_by_text(f"Order {A} is already in the ERP: PK-77, 89 pieces. This sheet has 90")).to_be_visible()
    expect(page.get_by_text("Order 100000003 is not in the ERP.")).to_be_visible()

    status.get_by_role("button", name="Entered today").click()
    expect(page.get_by_role("heading", name="Entered today")).to_be_visible()
    expect(page.get_by_role("cell", name=B, exact=True)).to_be_visible()
    page.get_by_role("button", name="Back").click()
    page.world.known = lists(f"{A} {B} 100000003 100000004")
    page.get_by_role("button", name="Look again").click()                                # the office has made the order in the meantime
    expect(status.get_by_role("button", name="2 Entered today")).to_be_visible()
    expect(page.get_by_role("heading", name="Order not found")).to_have_count(0)

    page.get_by_role("button", name="Open sheet 1 of batch 1").click()                   # nothing to correct there, unless the person says so
    expect(page.get_by_role("button", name="Check and enter")).to_have_count(0)
    page.get_by_role("button", name="This is wrong").click()
    as_table(page)
    expect(page.get_by_role("button", name="Check and enter")).to_be_visible()


def test_finished_sheets_are_cleared_from_the_main_screen_and_stay_in_history(page):
    page.world.known = lists(f"{A} {B} 100000004", x100000001=89)
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, n, t) for n, t in (("a.jpg", A), ("b.jpg", B), ("c.jpg", "100000004 unclear"))])
    page.get_by_role("button", name="Start", exact=True).click()
    status = page.get_by_role("region", name="Status")
    expect(status).to_contain_text("All sheets are processed. 1 needs a person.")
    expect(page.get_by_role("heading", name="Batch 1")).to_be_visible()

    status.get_by_role("button", name="Clear finished").click()
    expect(page.get_by_text("You find them in History")).to_be_visible()
    expect(status).to_contain_text("1 needs a person. 2 finished sheets cleared today, see History.")
    expect(status.get_by_role("button", name="1 To correct")).to_be_visible()            # what needs a person stays
    expect(status.get_by_role("button", name="Clear finished")).to_have_count(0)
    expect(page.get_by_role("heading", name="Batch 1")).to_have_count(0)
    expect(page.get_by_role("heading", name="Already entered before")).to_have_count(0)
    expect(page.get_by_role("cell", name=B, exact=True)).to_have_count(0)

    page.get_by_role("button", name="History").click()
    page.get_by_role("button", name="Open", exact=True).click()
    expect(page.get_by_role("heading", name="Batch 1")).to_be_visible()
    for n in (1, 2, 3):
        expect(page.get_by_role("button", name=f"Open sheet {n} of batch 1")).to_be_visible()


def test_one_sheet_after_the_other_is_corrected_and_sent_to_the_queue(page):
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " unclear"), photo(page, "b.jpg", B + " wrong")])
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.get_by_text("2 need a person")).to_be_visible()
    page.get_by_role("button", name="Open sheet 1").click()
    as_table(page)
    send = page.get_by_role("button", name="Check and enter")
    send.click()
    expect(page.locator("#message")).to_contain_text("Not entered yet. Carton 4: compare this line with the paper, then tick it")
    page.get_by_label("Line 2 compared").check()
    send.click()
    expect(page.locator("#message")).to_contain_text("Sheet 1 is in the queue and is typed into the ERP next. This is the next one to correct: sheet 2 of batch 1.")
    expect(page.get_by_role("heading", name="Sheet 2: to correct")).to_be_visible()
    as_table(page)
    page.get_by_label("Line 2 net").fill("8")
    send.click()
    expect(page.get_by_role("button", name="2 Entered today")).to_be_visible()
    assert page.world.saved == [A, B]


def test_the_batches_have_their_own_start_pause_resume_and_cancel(page):
    login(page, practice=False)
    for text in (A, B, "100000003"):
        page.set_input_files("#files", [photo(page, text + ".jpg", text)])
        expect(page.get_by_role("button", name=f"Start batch {text[-1]}")).to_be_visible()
    gate = page.world.hold("type", B)
    page.get_by_role("button", name="Start batch 2").click()
    until(lambda: ("type", B) in page.world.reached)
    expect(page.get_by_role("button", name="Start batch 2")).to_have_count(0)
    expect(page.get_by_text("Not started")).to_have_count(2)
    page.get_by_role("button", name="Pause all").click()
    gate.set()
    page.get_by_role("button", name="Start batch 3").click()
    expect(page.get_by_role("heading", name="Paused")).to_be_visible()
    page.get_by_role("button", name="Resume all").click()
    until(lambda: page.world.saved == [B, "100000003"])
    page.get_by_role("button", name="Cancel batch 1").click()
    page.locator("#ask").get_by_role("button", name="Cancel this batch").click()
    expect(page.get_by_role("heading", name="Queue")).to_have_count(0)
    assert page.world.saved == [B, "100000003"]


def rows_of(page, kind):
    return [int(r.get_by_role("textbox").first.input_value()) for r in page.locator(f".values tr.{kind}").all()]


def test_on_paper_without_lines_only_the_unclear_line_is_red(page):
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " blank")])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()
    reasons, send = page.locator(".reasons"), page.get_by_role("button", name="Check and enter")
    expect(reasons.locator("li")).to_have_text(["This paper has no ruled lines, so compare every line with the photo and tick it. Enter ticks a line and goes to the next.",
                                              "1 line is red: something there is not clear."])
    assert rows_of(page, "wrong") == [4] and rows_of(page, "compare") == [n for n in range(1, 15) if n != 4]
    place = page.get_by_label("Line 4 compared").bounding_box()
    page.get_by_label("Line 4 compared").check()
    expect(page.locator(".values tr.wrong")).to_have_count(0)
    expect(reasons.locator("li")).to_have_count(1)
    assert page.get_by_label("Line 4 compared").bounding_box() == place        # else a second click ticks the next line, that nobody compared
    assert rows_of(page, "compared") == [4]
    for n in [n for n in range(1, 14) if n != 4]:
        page.get_by_label(f"Line {n} compared").check()
    expect(reasons).to_have_text("Carton 14: compare this line with the paper, then tick it")
    send.click()
    expect(page.locator("#message")).to_contain_text("Not entered yet. Carton 14: compare this line")
    assert page.world.saved == []
    page.get_by_label("Line 1 net").fill("5.500")                             # red again: this does not fit, though it was compared
    expect(reasons).to_contain_text("Carton 1: gross 6.000 and net 5.500 do not fit a known box")
    assert rows_of(page, "wrong") == [1]
    page.get_by_label("Line 1 net").fill("5.000")
    page.get_by_label("Line 14 compared").check()
    expect(reasons).to_have_text("Everything fits.")
    expect(page.locator(".values tr.compared")).to_have_count(14)
    send.click()
    until(lambda: page.world.saved == [A])


def test_enter_ticks_a_line_and_goes_to_the_next(page):
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " blank")])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()
    ticked = lambda: [n for n in range(1, 15) if page.get_by_label(f"Line {n} compared").is_checked()]
    page.get_by_label("Line 3 net").click()
    enter_twice(page)                                                   # the next line was not compared yet
    expect(page.get_by_label("Line 4 compared")).to_be_focused()
    assert ticked() == [3]
    page.wait_for_timeout(420)
    page.keyboard.down("Enter")
    page.keyboard.down("Enter")                                         # held down
    page.keyboard.up("Enter")
    assert ticked() == [3, 4] and page.get_by_label("Line 5 compared").evaluate("e => e === document.activeElement")
    for _ in range(12):                                                 # after the last line come those above that are still open
        page.wait_for_timeout(420)
        page.keyboard.press("Enter")
    assert ticked() == list(range(1, 15)) and page.world.saved == []    # nothing is sent by it
    expect(page.locator(".reasons")).to_have_text("Everything fits.")


def test_only_what_is_not_clear_is_asked_and_then_the_sheet_goes_in(page):
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " fourteen")])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()
    asked = page.locator(".ask h3")
    expect(asked).to_have_text("Top of the page. Not clear: the order number")       # the style is not asked: the ERP knows it
    expect(page.get_by_text("2 questions left")).to_be_visible()
    expect(page.get_by_label("Order", exact=True)).to_be_focused()
    assert page.locator(".ask input").count() == 1
    page.wait_for_timeout(420)
    page.evaluate("""() => {                                                            // the next key press comes in the moment the next question is there
      const press = () => document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
      new MutationObserver((_, seen) => { seen.disconnect(); press(); window.again = true; }).observe(document.querySelector(".ask"), { childList: true });
      press(); press();
    }""")
    expect(asked).to_have_text("Carton 4. Not clear: the net weight")
    page.wait_for_function("window.again")
    page.wait_for_timeout(600)
    expect(asked).to_have_text("Carton 4. Not clear: the net weight")                # this line was not compared yet
    expect(page.get_by_text("Last question")).to_be_visible()
    expect(page.get_by_label("Net kg")).to_be_focused()
    page.get_by_label("Net kg").fill("4.500")                                        # does not fit: it stays, with the reason
    page.keyboard.press("Enter")
    expect(page.locator(".ask .misfit")).to_contain_text("gross 6.000 and net 4.500 do not fit a known box")
    page.wait_for_timeout(420)
    page.get_by_label("Net kg").fill("5.000")
    page.keyboard.press("Enter")
    until(lambda: page.world.saved == [A])                                           # after the last answer it goes in by itself
    assert "style" in page.world.typed[-1][0].doubts


def test_a_sheet_with_many_open_lines_is_compared_as_a_whole_after_the_questions(page):
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " weak")])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()
    for left in range(6, 0, -1):
        expect(page.get_by_text("Last question" if left == 1 else f"{left} questions left")).to_be_visible()
        page.wait_for_timeout(450)
        page.get_by_role("button", name="This is right").click()
    expect(page.locator(".reasons")).to_have_text("Everything fits. Compare the whole sheet with the photo once: is every line there, also the last one? Then send it.")
    page.wait_for_timeout(420)
    page.keyboard.press("Enter")
    assert page.world.saved == []                                                    # Enter alone never sends the table
    page.get_by_role("button", name="Check and enter").click()
    until(lambda: page.world.saved == [A])


def test_an_unclear_line_with_an_unusual_weight_is_asked_once(page):
    """It was asked twice in a row, first "not clear", then "does not fit", and the second time looked like a fault."""
    plain = page.world.read_photo

    def read_photo(path, orders=None):
        got = plain(path, orders)
        got.sheet.rows[1].doubts = ["net weight"]
        return got
    page.world.read_photo = read_photo
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " odd")])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()
    expect(page.locator(".ask h3")).to_have_text("Carton 4. Not clear: the net weight")
    expect(page.locator(".ask .misfit")).to_contain_text("net 2.000 is not usual for 6 pieces")
    page.wait_for_timeout(450)
    page.get_by_label("Net kg").press("Enter")                                       # Enter never answers for an unusual weight
    expect(page.locator(".ask h3")).to_have_text("Carton 4. Something does not fit")
    page.reload()
    page.get_by_role("button", name="Open sheet 1").click()
    expect(page.locator(".ask h3")).to_have_text("Carton 4. Not clear: the net weight")
    page.wait_for_timeout(450)
    page.get_by_role("button", name="This is right. We counted again.").click()
    until(lambda: page.world.saved == [A])
    assert any("not usual" in text for text in page.world.typed[-1][1])


def test_a_printed_form_asks_its_unclear_line_and_then_shows_the_whole_table_once(page):
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " printed")])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()
    expect(page.locator(".ask h3")).to_have_text("Carton 4. Not clear: the net weight")
    page.wait_for_timeout(450)
    page.get_by_role("button", name="This is right").click()
    expect(page.locator(".reasons")).to_contain_text("Everything fits. Compare the whole sheet with the photo once")
    assert page.world.saved == [] and page.locator("table.values input[type=checkbox]").count() <= 1       # no tick on each line
    page.get_by_role("button", name="Check and enter").click()
    until(lambda: page.world.saved == [A])


def test_a_line_that_may_be_missing_is_asked_at_the_end_of_the_page(page):
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " lost"), photo(page, "b.jpg", B + " lost")])
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.get_by_role("button", name="Open sheet 2")).to_be_visible()
    page.get_by_role("button", name="Open sheet 1").click()
    expect(page.locator(".ask h3")).to_have_text("End of the page. Not clear: the page total")
    last = page.locator(".ask .misfit").inner_text().split("carton ")[1].split(".")[0]
    expect(page.locator(".ask .misfit")).to_have_text(f"There may be another line below carton {last}. Is there one in the photo?")
    page.wait_for_timeout(420)
    page.get_by_role("button", name="No line is missing").click()
    until(lambda: page.world.saved == [A])
    page.get_by_role("button", name="A line is missing").click()                     # sheet 2 came by itself; its table opens with a new line after the last one
    expect(page.get_by_text(f"maybe another line below carton {last}")).to_be_visible()
    rows = page.locator("table.values tbody tr")
    assert rows.last.locator("input").first.input_value() == str(int(last) + 1)
    assert page.world.saved == [A]


def test_what_a_person_must_look_up_is_never_answered_by_enter(page):
    page.world.asks = ("Size 44/46: 60 packed, 80 ordered",)
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A)])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()
    expect(page.locator(".ask h3")).to_have_text("Size 44/46: 60 packed, 80 ordered")
    page.wait_for_timeout(420)
    page.keyboard.press("Enter")
    page.wait_for_timeout(1500)
    expect(page.locator(".ask h3")).to_have_text("Size 44/46: 60 packed, 80 ordered")
    page.get_by_role("button", name="This is right. We counted again.").click()
    until(lambda: page.world.saved == [A])


@pytest.mark.parametrize("before", ["", "unclear"])
def test_an_unusual_weight_of_one_line_is_asked_and_answered(page, before):
    """The page broke when nothing but such a weight was left on a line: the old question stayed, and "This is right" never helped."""
    if before:                                                                       # another line is asked first: its question stayed for ever
        plain = page.world.read_photo

        def read_photo(path, orders=None):
            got = plain(path, orders)
            got.sheet.rows[0].doubts = ["size"]
            return got
        page.world.read_photo = read_photo
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " odd")])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()
    if before:
        expect(page.locator(".ask h3")).to_have_text("Cartons 1 to 3. Not clear: the size")
        page.wait_for_timeout(420)
        page.get_by_role("button", name="This is right").click()
    expect(page.locator(".ask h3")).to_have_text("Carton 4. Something does not fit")
    expect(page.locator(".ask .misfit")).to_contain_text("net 2.000 is not usual for 6 pieces")
    expect(page.get_by_role("button", name="I changed a number")).to_be_visible()
    page.wait_for_timeout(420)
    page.get_by_role("button", name="This is right. We counted again.").click()
    until(lambda: page.world.saved == [A])


@pytest.mark.parametrize("size", [(960, 640), (1000, 700), (1280, 720)])
@pytest.mark.parametrize("kind", ["blank", "fourteen"])
def test_nothing_is_cut_off_in_a_small_window(page, size, kind):
    login(page)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " " + kind)])
    page.get_by_role("button", name="Start", exact=True).click()
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.get_by_role("button", name="Open sheet 1").click()
    if kind == "fourteen":                                              # first as a question, then as a table
        right = page.get_by_role("button", name="This is right")
        expect(right).to_be_visible()
        assert right.bounding_box()["y"] + right.bounding_box()["height"] <= size[1]
        seen = page.evaluate("[document.documentElement.scrollWidth, Math.max(...[...document.querySelectorAll('.ask *')].filter(e => !e.closest('.cut')).map(e => e.getBoundingClientRect().right))]")
        assert seen[0] <= size[0] and seen[1] <= size[0] - 15, seen
        as_table(page)
    expect(page.locator(".reasons li").first).to_be_visible()
    found = page.evaluate("""() => {
      const box = e => e.getBoundingClientRect(), all = q => [...document.querySelectorAll(q)], bar = box(document.querySelector(".finish"));
      return { wide: document.documentElement.scrollWidth, right: Math.max(...all("main *").filter(e => !e.closest(".photo")).map(e => box(e).right)),
        lines: all(".values tbody tr").filter(r => box(r).bottom <= bar.top + 1).length, bar: innerHeight - bar.bottom, small: Math.min(...all(".values input[type=text]").map(e => parseFloat(getComputedStyle(e).fontSize))),
        cut: all(".values input, .facts input[type=text]").filter(e => e.scrollWidth > e.clientWidth).map(e => e.value) } }""")
    assert found["wide"] <= size[0] and found["right"] <= size[0] - 15 and found["cut"] == [] and found["bar"] >= -5, found
    assert found["lines"] >= (5 if size[1] < 700 else 7) and found["small"] >= 16, found
    if kind == "fourteen":
        expect(page.locator(".reasons")).to_have_text("Carton 4: compare this line with the paper, then tick it")
        assert rows_of(page, "wrong") == [4] and rows_of(page, "compare") == []


NO_FIT = "Carton 4: gross 9.000 and net 7.400 do not fit a known box"
SAME = f"The sheet says LAVENDER. The ERP has LAVANDER for order {A}. Is this the same colour?"
OTHER_LIST = f"Order {A} is already in the ERP: PK-77, 40 pieces. Is that another colour than BLUE?"


def opened(page, what="", asks=(), colour=""):
    """Sheet 1 waits for a person and is open."""
    page.world.asks, read = asks, page.world.read_photo
    def coloured(path, orders=None):
        got = read(path, orders)
        got.sheet.colour = colour or got.sheet.colour
        return got
    page.world.read_photo = coloured
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", f"{A} {what}".strip())])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()


class Spelling:
    """The question of the ERP part, as long as the sheet that it was given has the other spelling."""
    def __init__(self, world):
        self.world = world

    def __iter__(self):
        return iter((SAME,) if self.world.typed[-1][0].colour == "LAVENDER" else ())


def in_table(page, name):
    return page.locator(".finish").get_by_role("button", name=name, exact=True)


def comes_first(page, text):
    """Enter anyway is refused: the ERP cannot do without this."""
    in_table(page, "Enter anyway").click()
    expect(page.locator("#message")).to_contain_text(f"The ERP needs this first. {text}")


def enter_answers_nothing(page, question):
    """Enter until the page has taken it: a key in the first moment of a question does not count, however slow the PC is."""
    def pressed():
        page.keyboard.press("Enter")
        return question in page.locator("#message").inner_text()
    until(pressed)
    expect(page.locator(".ask h3")).to_have_text(question)


def click_answer(page, name):
    """The button of a question, again until the page has taken it."""
    expect(page.locator(".ask").get_by_role("button", name=name, exact=True)).to_be_visible()
    until(lambda: page.evaluate("""name => {
      const card = document.querySelector(".ask"), found = card && [...card.querySelectorAll("button")].find(b => b.textContent === name);
      found?.click();
      return !found; }""", name))


def test_enter_anyway_is_one_click_without_any_question(page):
    """Owner, 26 Dec 2026: people correct a badly read sheet by hand, and then it goes in as it stands in the table."""
    opened(page, "wrong")
    as_table(page)
    page.get_by_label("Line 2 pieces").fill("31")                          # what stands in the table counts, not what was read
    page.get_by_label("Page total").fill("5")
    in_table(page, "Enter anyway").click()
    until(lambda: page.world.saved == [A])
    expect(page.locator("#ask")).to_be_hidden()
    (sheet, said), = page.world.typed
    assert [(r.first, r.last, r.size, r.pieces, r.net, r.gross) for r in sheet.rows] == [(1, 3, "44/46", 20, 5000, 6000), (4, 4, "48/50", 31, 7400, 9000)]
    assert (sheet.order, sheet.colour, sheet.ship, sheet.total) == (A, "BLUE", "SEA", 5) and checks.NO_QUESTIONS in said
    page.get_by_role("button", name="Open sheet 1").click()
    expect(page.locator(".reasons.calm li")).to_have_text(["A person entered this sheet anyway:", NO_FIT, "The lines add up to 91, the page total says 5", "the values as they stand in the table"])


@pytest.mark.parametrize("kind", ["unclear", "fourteen", ""])
def test_enter_anyway_needs_no_tick(page, kind):
    """Neither for an unclear line, nor for the top of the page, nor for a question of the ERP part."""
    opened(page, kind, asks=() if kind else ("Size 44/46: 60 packed, 80 ordered",))
    as_table(page)
    page.world.asks = ()
    in_table(page, "Enter anyway").click()
    until(lambda: page.world.saved == [A])


def test_enter_anyway_says_what_the_erp_cannot_do_without(page):
    opened(page, "fourteen")
    as_table(page)
    page.get_by_label("Order", exact=True).fill("")
    comes_first(page, "The order number is missing")
    page.get_by_label("Order", exact=True).fill(A)
    page.get_by_label("Line 1 net").fill("8.900")
    comes_first(page, "Carton 1: gross must be more than net")
    assert page.world.typed == []
    page.get_by_label("Line 1 net").fill("4.500")
    in_table(page, "Enter anyway").click()
    until(lambda: page.world.saved == [A])
    assert page.world.typed[0][0].rows[0].net == 4500


def test_the_same_colour_in_another_spelling_takes_one_click(page):
    opened(page, asks=Spelling(page.world), colour="LAVENDER")
    expect(page.locator(".ask h3")).to_have_text(SAME)
    enter_answers_nothing(page, SAME)
    assert len(page.world.typed) == 1 and page.world.saved == []
    expect(page.locator(".ask").get_by_role("button", name="I changed the colour")).to_be_visible()
    click_answer(page, "Yes. It is the same colour.")                      # the last answer: it goes in, in the spelling of the ERP
    until(lambda: page.world.saved == [A])
    assert [s.colour for s, _ in page.world.typed] == ["LAVENDER", "LAVANDER"]


def test_enter_anyway_takes_the_spelling_of_the_erp(page):
    opened(page, asks=Spelling(page.world), colour="LAVENDER")
    as_table(page)
    in_table(page, "Enter anyway").click()
    until(lambda: page.world.saved == [A])
    assert [s.colour for s, _ in page.world.typed] == ["LAVENDER", "LAVANDER"]


def test_a_list_of_another_colour_takes_its_own_click(page):
    opened(page, asks=(OTHER_LIST,))
    as_table(page)
    page.get_by_label("Line 2 net").fill("7.400")
    expect(page.locator(".reasons")).to_contain_text(NO_FIT)
    expect(page.locator(".reasons")).to_contain_text("PK-77, 40 pieces")
    comes_first(page, OTHER_LIST)
    assert len(page.world.typed) == 1 and page.world.saved == []
    page.get_by_label("Yes. That list is another colour.").check()
    in_table(page, "Enter anyway").click()
    until(lambda: page.world.saved == [A])
    sheet, said = page.world.typed[-1]
    assert OTHER_LIST in said and sheet.colour == "BLUE" and sheet.rows[1].net == 7400


def test_a_list_of_another_colour_as_a_question(page):
    opened(page, asks=(OTHER_LIST,))
    expect(page.locator(".ask h3")).to_have_text(OTHER_LIST)               # with the number and the pieces of that list
    enter_answers_nothing(page, OTHER_LIST)
    assert len(page.world.typed) == 1 and page.world.saved == []
    click_answer(page, "Yes. That list is another colour.")
    until(lambda: page.world.saved == [A])
    assert OTHER_LIST in page.world.typed[-1][1]


def test_what_the_erp_refused_is_marked_until_it_is_changed(page):
    """The sheet went in by itself and came back. The table said "Everything fits." beside the refusal, and no entry was marked."""
    page.world.refuses = ["The style on the sheet (T10-ABC-DEMO-100) is not the style of this order in the ERP (T10-ABC-DEMO-200)"]
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A)])
    page.get_by_role("button", name="Start", exact=True).click()
    page.get_by_role("button", name="Open sheet 1").click()
    style = page.get_by_label("Style", exact=True)
    expect(page.locator(".reasons li")).to_have_text([re.compile("^The style on the sheet")])
    expect(style).to_have_class("unclear")
    expect(page.get_by_label("Order", exact=True)).to_have_class("unclear")
    expect(page.get_by_label("Colour", exact=True)).not_to_have_class("unclear")
    style.fill("T10-ABC-DEMO-200")
    expect(page.locator(".reasons")).to_contain_text("Everything fits.")
    expect(style).not_to_have_class("unclear")
    page.get_by_role("button", name="Check and enter").click()
    until(lambda: page.world.saved == [A])
    assert page.world.typed[-1][0].style == "T10-ABC-DEMO-200"


def test_a_hasty_enter_on_the_last_question_sends_one_sheet_and_answers_nothing_of_the_next(page):
    login(page, practice=False)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " unclear"), photo(page, "b.jpg", B + " unclear")])
    page.get_by_role("button", name="Start", exact=True).click()
    expect(page.get_by_role("button", name="Open sheet 2")).to_be_visible()
    page.get_by_role("button", name="Open sheet 1").click()
    asked = page.locator(".ask h3")
    expect(asked).to_have_text("Carton 4. Not clear: the net weight and the gross weight")
    page.wait_for_timeout(420)
    for _ in range(4):                                                               # hit again and again, also in the moment the next sheet is there
        enter_twice(page)
        page.wait_for_timeout(60)
    expect(page.get_by_role("heading", name="Sheet 2")).to_be_visible()
    until(lambda: page.world.saved == [A])
    page.wait_for_timeout(600)
    expect(asked).to_have_text("Carton 4. Not clear: the net weight and the gross weight")
    assert page.world.saved == [A]
    page.reload()                                                                    # nothing of it was answered: it is asked again
    page.get_by_role("button", name="Open sheet 2").click()
    expect(asked).to_be_visible()
    page.wait_for_timeout(420)
    page.keyboard.press("Enter")
    until(lambda: page.world.saved == [A, B])


def test_the_last_answer_while_everything_is_paused_waits_for_resume(page):
    login(page, practice=False)
    gate = page.world.hold("type", B)
    page.set_input_files("#files", [photo(page, "a.jpg", A + " unclear"), photo(page, "b.jpg", B)])
    page.get_by_role("button", name="Start", exact=True).click()
    until(lambda: ("type", B) in page.world.reached)                                 # the clear sheet goes in alone while the other one waits for a person
    page.get_by_role("button", name="Pause all").click()
    page.get_by_role("button", name="Open sheet 1").click()
    expect(page.locator(".ask h3")).to_be_visible()
    page.wait_for_timeout(420)
    page.locator(".ask .main").click()
    expect(page.get_by_text("Sheet 1 is in the queue. It is typed into the ERP when you press Resume all.")).to_be_visible()
    gate.set()
    until(lambda: page.world.saved == [B])
    page.wait_for_timeout(500)
    assert page.world.saved == [B]
    page.get_by_role("button", name="Resume all").click()
    until(lambda: page.world.saved == [B, A])


def test_an_entered_packing_list_is_printed_from_history(page, tmp_path):
    """Owner, 26 Dec: the paper that the ERP prints, one click away."""
    page.world.prints = True
    login(page, practice=False)
    for n, order in enumerate((A, B)):
        (paths.inbox() / f"p{n}.jpg").write_bytes(HEAD + order.encode())
    page.get_by_role("button", name="Start", exact=True).click()
    until(lambda: page.world.saved == [A, B])
    page.get_by_role("button", name="History", exact=True).click()
    page.get_by_role("button", name=f"Print packing list PK-1 of order {A}").first.click()
    paper = page.frame_locator("iframe.print")
    expect(paper.get_by_text(f"INSPECTION {A}")).to_be_visible(timeout=10000)
    expect(page.get_by_text("As it was in the ERP today")).to_be_visible()
    page.evaluate("() => { document.querySelector('iframe.print').contentWindow.print = () => { window.was_printed = (window.was_printed || 0) + 1 } }")
    page.get_by_role("button", name="Print", exact=True).click()
    assert page.evaluate("window.was_printed") == 1
    page.screenshot(path=str(tmp_path / "print.png"))
    asked = len(page.world.printed)
    page.get_by_role("button", name="Get it again").click()
    expect(paper.get_by_text(f"copy {asked + 1}")).to_be_visible(timeout=10000)
    page.get_by_role("button", name="Back", exact=True).click()
    expect(page.get_by_role("heading", name="Entered packing lists")).to_be_visible()
    page.screenshot(path=str(tmp_path / "history.png"))
    page.get_by_role("button", name="Open", exact=True).last.click()                          # the batch has the button too
    expect(page.get_by_role("button", name=f"Print packing list PK-2 of order {B}")).to_be_visible()


def test_a_page_that_is_not_here_yet_is_fetched_by_itself_and_a_refusal_is_said(page):
    login(page, practice=False)
    page.world.prints, page.world.no_print = True, NoPrint("The ERP's list shows no packing list PK-1")
    (paths.inbox() / "p.jpg").write_bytes(HEAD + A.encode())
    page.get_by_role("button", name="Start", exact=True).click()
    until(lambda: page.world.printed)
    page.get_by_role("button", name="History", exact=True).click()
    page.get_by_role("button", name=f"Print packing list PK-1 of order {A}").first.click()
    expect(page.get_by_text("The ERP's list shows no packing list PK-1.")).to_be_visible()
    expect(page.get_by_role("button", name="Print", exact=True)).to_have_count(0)
    page.world.no_print = None
    page.get_by_role("button", name="Try again").click()
    expect(page.frame_locator("iframe.print").get_by_text(f"INSPECTION {A}")).to_be_visible(timeout=10000)


def test_a_second_delivery_is_one_button_and_one_question(page, tmp_path):
    login(page, practice=False)
    for n in range(2):
        (paths.inbox() / f"p{n}.jpg").write_bytes(HEAD + A.encode() + b" same" * n)
        page.get_by_role("button", name="Start", exact=True).click()
        until(lambda: page.world.saved == [A] and len(page.world.typed) == 1 and not list(paths.inbox().iterdir()))
        page.wait_for_timeout(400)
    page.get_by_role("button", name="Enter as new packing list").first.click()
    expect(page.locator("#ask")).to_contain_text("Is this sheet another delivery? Then a new packing list with 90 pieces is added in the ERP. The old one stays as it is.")
    page.screenshot(path=str(tmp_path / "new.png"))
    page.get_by_role("button", name="Cancel", exact=True).last.click()
    page.wait_for_timeout(300)
    assert page.world.saved == [A]
    page.get_by_role("button", name="Enter as new packing list").first.click()
    page.wait_for_timeout(500)
    page.get_by_role("button", name="Add a new packing list").click()
    until(lambda: page.world.saved == [A, A])
