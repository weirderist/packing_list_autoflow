"""Updating from the page: the real program, installed below the temporary folder, and a release server on this PC."""
import json
import shutil
import subprocess
import sys
import threading

import pytest
from playwright.sync_api import expect, sync_playwright

from fake_release import PUBLIC, ROOT, ReleaseServer, launcher, make_version, pack
from packflow import inbox, server, update
from tests import fakes
from tests.fakes import HEAD, World, until


@pytest.fixture
def releases():
    releases = ReleaseServer()
    yield releases
    releases.close()


@pytest.fixture
def chrome(tmp_path):
    with sync_playwright() as pw:
        browser = fakes.chrome(pw, tmp_path, viewport={"width": 1366, "height": 768})
        yield browser.new_page()
        browser.close()


@pytest.fixture
def folder(tmp_path, monkeypatch):
    root = tmp_path / "Zoë देवी/Programs/PackingListAutoflow"
    (root / "verdicts").mkdir(parents=True)
    (root / "verdicts/1.0.0.txt").write_text("good")
    (root / "current.txt").write_text("1.0.0")
    (root / "installed.json").write_text(json.dumps({"shortcuts": []}))
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("PACKFLOW_NO_MESSAGES", "1")
    monkeypatch.setattr(launcher, "ROOT", root)
    return root


@pytest.fixture
def page(folder, releases, chrome, monkeypatch):
    """The program in this process, which believes that it is installed in `folder`."""
    make_version(folder / "versions/1.0.0", "1.0.0")
    monkeypatch.setattr(update, "installed", lambda: folder)
    world = World()
    world.app = server.App(world.parts, inbox.Inbox(settle=0), lambda busy: update.Updater(busy, releases.address, folder, "1.0.0", PUBLIC, wait=0.01))
    web = server.Server(world.app)
    threading.Thread(target=web.serve_forever, args=(0.05,), daemon=True).start()
    chrome.goto(f"http://127.0.0.1:{web.server_port}/?key={world.app.add_key()}")
    chrome.world = world
    yield chrome
    for gate in world.gates.values():
        gate.set()
    world.app.ended.set()
    web.shutdown()
    web.server_close()
    world.app.close()


def press(page, name):
    page.get_by_role("button", name=name, exact=True).click()


def small(tmp_path, version="2.0.0", **more):
    return pack(make_version(tmp_path / "made" / version, version, **more), tmp_path / f"{version}.zip")


def test_a_bar_on_every_screen_reminds_of_a_new_version(page, releases, folder, tmp_path, monkeypatch):
    """The program looks by itself. Without internet, and without a new version, nobody sees anything."""
    updater, bar = page.world.app.updater, page.get_by_text("is out. Please update.")
    updater.remind()                                                                    # there is no release at all
    until(lambda: updater.state()["step"] == "newest")
    page.wait_for_timeout(300)
    expect(bar).to_be_hidden()
    updater.remind()                                                                    # not again so soon
    updater._remind_at, online = 0, updater._open
    monkeypatch.setattr(updater, "_open", lambda *a, **k: (_ for _ in ()).throw(OSError("no internet")))
    updater.remind()
    until(lambda: not updater._thread.is_alive())
    assert updater.state()["step"] == "newest" and updater._remind_at > 0
    updater._remind_at = 0
    monkeypatch.setattr(updater, "_open", online)
    releases.publish("2.0.0", small(tmp_path))
    updater.remind()
    expect(bar).to_be_visible(timeout=10000)
    page.screenshot(path=str(tmp_path / "bar.png"))
    for screen in ("Settings", "History", "Phones"):
        press(page, screen)
        expect(bar).to_be_visible()
    press(page, "Settings")
    page.set_viewport_size({"width": 1000, "height": 420})
    page.evaluate("scrollTo(0, 5000)")
    expect(bar).to_be_in_viewport()                                                     # also far down on a long screen
    page.evaluate("say('Settings saved.')")
    at = [page.locator(what).bounding_box() for what in ("#newer", "#message")]
    assert at[0]["y"] + at[0]["height"] <= at[1]["y"] + 1                               # and a message is never behind it
    press(page, "Update")
    expect(bar).to_be_hidden()
    press(page, "Batch")
    press(page, "Update now")                                                           # no other press is needed
    until(lambda: (folder / "current.txt").read_text() == "2.0.0" or updater.state()["step"] in ("ready", "failed"), 60)
    assert updater.state()["step"] != "failed"


def test_no_new_version_and_no_internet(page, releases):
    press(page, "Update")
    expect(page.get_by_text("You have the newest version, 1.0.0.")).to_be_visible()
    releases.close()
    press(page, "Look again")
    expect(page.get_by_text("There is no internet connection. Try again later.")).to_be_visible(timeout=30000)


def test_failed_download_can_be_tried_again(page, releases, folder, tmp_path):
    data = small(tmp_path)
    releases.publish("2.0.0", data)
    name = "/releases/download/v2.0.0/PackingListAutoflow-2.0.0.zip"
    releases.files[name] = data[:-1] + b"x"
    press(page, "Update")
    expect(page.get_by_role("heading", name="Version 2.0.0 is available")).to_be_visible()
    press(page, "Install")
    expect(page.get_by_text("The downloaded file is damaged and was deleted.")).to_be_visible(timeout=30000)
    assert (folder / "current.txt").read_text() == "1.0.0" and not page.world.app.ended.is_set()
    releases.files[name] = data
    press(page, "Batch")                               # away from the screen: the program must not restart by itself
    press(page, "Update")
    press(page, "Install")
    press(page, "Batch")
    until(lambda: page.world.app.updater.state()["step"] == "ready", 60)
    page.wait_for_timeout(2500)
    assert (folder / "current.txt").read_text() == "1.0.0"
    press(page, "Update")
    expect(page.get_by_role("button", name="Start the new version")).to_be_visible()


def test_never_during_a_batch(page, releases, folder, tmp_path):
    releases.publish("2.0.0", small(tmp_path))
    server.settings.save(server.settings.Settings("http://erp.example", user="someone", sealed=server.settings.seal("made-up"), look_first=False))
    app, world = page.world.app, page.world
    press(page, "Update")
    expect(page.get_by_role("button", name="Install")).to_be_enabled()
    gate = world.hold("type", "100000001")
    photo = tmp_path / "a.jpg"
    photo.write_bytes(HEAD + b"100000001")
    press(page, "Batch")
    page.set_input_files("#files", photo)
    press(page, "Start")
    until(lambda: app.engine.typing)
    press(page, "Update")
    expect(page.get_by_text("A batch is open. Update when it is finished.")).to_be_visible()
    expect(page.get_by_role("button", name="Install")).to_be_disabled()
    ask = "path => fetch('/api/' + path, {method: 'POST'}).then(r => r.json())"
    assert page.evaluate(ask, "update_get") == {"error": "A batch is open. Update when it is finished."}
    app.engine.pause()
    gate.set()
    until(lambda: app.engine.mode == "paused" or app.engine.mode == "idle")
    if app.engine.mode == "paused":
        assert "error" in page.evaluate(ask, "update_get")
        app.engine.stop()
    until(lambda: not app.engine.is_busy())
    app.updater.start()
    until(lambda: app.updater.state()["step"] == "ready", 60)
    app.engine.mode = "paused"
    assert page.evaluate(ask, "update_switch") == {"error": "A batch is open. Update when it is finished."}
    assert (folder / "current.txt").read_text() == "1.0.0" and not app.ended.is_set()
    app.engine.mode = "idle"


def real_version(folder, version, address, broken=False):
    """The real program as an installed version; it asks the release server of this test."""
    make_version(folder, version)
    shutil.rmtree(folder / "app/packflow")
    shutil.copytree(ROOT / "packflow", folder / "app/packflow", ignore=shutil.ignore_patterns("__pycache__"))
    (folder / "app/packflow/__init__.py").write_text(f'__version__ = "{version}"\n')
    file = folder / "app/packflow/update.py"
    text = file.read_text("utf-8").replace(update.REPOSITORY, address).replace(update.PUBLIC_KEY, PUBLIC)
    file.write_text(text.replace("def self_test(complete: bool = True) -> str:\n", "def self_test(complete: bool = True) -> str:\n    return ''\n"), "utf-8")
    if broken:
        (folder / "app/packflow/__main__.py").write_text("raise SystemExit(3)\n")
    return folder


@pytest.mark.parametrize("broken", [False, True])
def test_the_page_goes_on_after_the_update(folder, releases, chrome, tmp_path, broken):
    real_version(folder / "versions/1.0.0", "1.0.0", releases.address)
    releases.publish("2.0.0", pack(real_version(tmp_path / "made/2.0.0", "2.0.0", releases.address, broken), tmp_path / "2.zip"))
    shutil.copytree(folder / "versions/1.0.0/python", folder / "launcher")
    (folder / "launcher/python314._pth").write_text(f"{sys.base_prefix}\\Lib\n{sys.base_prefix}\\DLLs\n.\n", "utf-8")
    shutil.copyfile(ROOT / "packaging/launcher.py", folder / "launcher/launcher.py")
    note = tmp_path / "data/running.json"
    threading.Thread(target=launcher.start, args=(["--no-window"],), daemon=True).start()
    try:
        until(note.exists, 30)
        chrome.goto(server._running_link())
        press(chrome, "Update")
        press(chrome, "Install")
        said = "Version 2.0.0 did not start on this PC. Version 1.0.0 is running again." if broken else "Version 2.0.0 is installed."
        expect(chrome.get_by_text(said)).to_be_visible(timeout=90000)
        assert (folder / "current.txt").read_text() == ("1.0.0" if broken else "2.0.0")
        assert update.verdict(folder, "2.0.0") == ("bad" if broken else "good")
        assert chrome.evaluate("fetch('/api/state').then(r => r.json())")["version"] == ("1.0.0" if broken else "2.0.0")
    finally:
        if note.exists():                              # only the program that this test started
            subprocess.run(["taskkill", "/F", "/PID", str(json.loads(note.read_text())["pid"])], capture_output=True)
            until(lambda: not launcher._is_open(), 20)
