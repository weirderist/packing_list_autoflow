"""The page itself, clicked in a headless Chrome."""
import json
import threading

import pytest
from playwright.sync_api import expect, sync_playwright

from packflow import inbox, phones, server
from test_relay_client import FakeRelay, picture, put
from tests.fakes import HEAD, World, until

A, B = "100000001", "100000002"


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
        page.goto(f"http://127.0.0.1:{web.server_port}/?key={app.add_key()}")
        page.world, page.folder = world, tmp_path
        yield page
        browser.close()
    app.ended.set()
    web.shutdown()
    web.server_close()
    app.close()
    assert page.faults == []


def login(page, practice=True):
    page.get_by_role("button", name="Settings", exact=True).click()
    page.get_by_label("ERP address").fill("http://erp.example")
    page.get_by_label("User name").fill("someone")
    page.get_by_label("Password").fill("made-up-pass")
    page.get_by_label("On", exact=True).check() if practice else page.get_by_label("Off, save in the ERP").check()
    page.get_by_role("button", name="Save settings").click()
    expect(page.get_by_text("Settings saved.")).to_be_visible()
    page.get_by_role("button", name="Batch", exact=True).click()


def photo(page, name, text):
    file = page.folder / name
    file.write_bytes(HEAD + text.encode())
    return file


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
    expect(page.get_by_text("New photo needed")).to_be_visible()
    expect(page.get_by_role("button", name="Enter these for real")).to_have_count(0)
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
    expect(page.get_by_role("heading", name="1 new photo")).to_be_visible()
    assert put(new.relay, new.channel, "cd" * 16, b"rubbish") == 201
    expect(page.get_by_text("could not be opened")).to_be_visible(timeout=9000)
    page.get_by_role("button", name="Close message").click()
    expect(page.get_by_text("could not be opened")).to_have_count(0)
    state = page.evaluate("fetch('/api/state').then(r => r.text())") + page.evaluate("fetch('/api/settings').then(r => r.text())")
    assert new.key not in state and new.secret not in state and json.loads(page.evaluate("fetch('/api/state').then(r => r.text())"))["mode"] == "idle"
    relay.shutdown()
    relay.server_close()
    expect(page.get_by_text("Phone photos: No internet connection.")).to_be_visible(timeout=9000)
