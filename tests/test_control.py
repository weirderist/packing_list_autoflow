"""The owner's page, with made-up reports. Needs Chrome."""
from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from control import box as box_module
from control.box import Box
from control.server import Server, run
from tests.fakes import until

NOW = datetime.now()
at = lambda **ago: (NOW - timedelta(**ago)).isoformat(" ", "seconds")
day = lambda n: f"{NOW - timedelta(days=n):%Y-%m-%d}"


def put(folder, name, report, **files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("report.json", json.dumps(report))
        for inside, data in files.items():
            z.writestr(inside.replace("_", "."), data)
    (folder / "reports").mkdir(exist_ok=True)
    (folder / "reports" / f"{name}.zip").write_bytes(out.getvalue())


def count(pc, when, days, total, **more):
    return {"kind": "usage", "pc": pc, "version": "0.9.7", "windows": "10.0.26200", "at": when, "since": at(days=40), "supplier": "DEMO GARMENTS", "practice": False, "days": days, "total": total, "seconds": 31.4, "problems": {}, **more}


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAINING_DATA", str(tmp_path))
    put(tmp_path, "old_a", count("aaaaaa", at(days=2), {day(2): {"entered": 1}}, {"entered": 1}))                       # an older count of the same PC does not count twice
    put(tmp_path, "new_a", count("aaaaaa", at(minutes=1), {day(0): {"entered": 3, "without": 2}, day(3): {"entered": 4, "without": 1}, day(20): {"entered": 9}}, {"entered": 50, "without": 30, "skipped": 2}))
    put(tmp_path, "b", count("bbbbbb", at(days=12), {day(12): {"entered": 5, "without": 5}}, {"entered": 5, "without": 5}, version="0.9.8", windows="6.1.7601", supplier=""))
    photo = cv2.imencode(".jpg", np.full((60, 40, 3), 200, np.uint8))[1].tobytes()
    page = '<html><head><link rel="stylesheet" href="/app.css"></head><body><img src="/api/page?id=1&amp;v=2"><h2 id="made">A made-up screen</h2><script>top.location = "http://evil.example"</script><img src=x onerror="parent.hacked = 1"></body></html>'
    sheet = {"order": "100000001", "style": "T10", "colour": "BLUE", "ship": "SEA", "box": "", "total": 90, "rows": [{"first": 1, "last": 3, "size": "44", "pieces": 20, "gross": 6000, "net": 5000, "doubts": ["net weight"]}]}
    put(tmp_path, "fault", {"kind": "page", "text": "TypeError: <b>made up</b>", "detail": "at show (app.js:1)", "at": at(minutes=5), "pc": "aaaaaa", "version": "0.9.7", "windows": "10.0.19045",
                            "sheet": {"batch": 2, "pos": 1, "order_no": "100000001", "sheet": sheet}, "events": ["12:00 reading", "12:01 skipped"]}, photo_jpg=photo, page_html=page, erp_jpg=photo, log_txt="line one\nline two")
    put(tmp_path, "sheet", {"kind": "sheet", "text": "Carton 4: the net weight could not be read clearly", "at": at(hours=30), "pc": "cccccc", "version": "0.9.7", "windows": "10.0.19045"})
    return tmp_path


def test_what_the_reports_say_together(data):
    got = Box().state()
    assert (got["installations"], got["active"]) == (3, 2)                                 # the third has sent no count yet
    assert got["done"] == {"today": {"entered": 3, "without": 2}, "week": {"entered": 7, "without": 3}, "all": {"entered": 55, "without": 35}}
    assert (got["errors"], got["new_errors"], got["all_problems"]) == (1, 1, 2) and [p["kind"] for p in got["problems"]] == ["page", "sheet"]
    pcs = {pc["pc"]: pc for pc in got["pcs"]}
    assert (pcs["aaaaaa"]["windows"], pcs["bbbbbb"]["windows"], pcs["cccccc"]["windows"]) == ("11", "7", "10") and pcs["bbbbbb"]["version"] == "0.9.8" and not pcs["bbbbbb"]["active"]
    assert pcs["aaaaaa"]["supplier"] == "DEMO GARMENTS" and pcs["aaaaaa"]["errors"] == 1 and got["synced"] == ""


def test_sheets_that_a_report_calls_entered_are_counted_before_the_next_count_comes(data):
    """Owner, 26 Dec: two lists were entered, and the page said 0, because the PCs send their count only now and then."""
    entered = lambda n, when: {"id": n, "batch": 1, "pos": n, "state": "entered", "order_no": "100000001", "updated": when, "sheet": {}, "events": []}
    put(data, "one", {"kind": "corrected", "text": "ship", "at": at(), "pc": "aaaaaa", "version": "0.9.7", "windows": "", "sheet": entered(7, at())})
    put(data, "two", {"kind": "pressed", "text": "Report", "at": at(), "pc": "aaaaaa", "version": "0.9.8", "windows": "", "sheet": None, "recent": [entered(7, at()), entered(5, at(hours=2)), {**entered(8, at()), "state": "skipped"}]})
    put(data, "new", {"kind": "corrected", "text": "ship", "at": at(), "pc": "cccccc", "version": "0.9.7", "windows": "", "sheet": entered(1, at())})          # it has never sent a count
    done = Box().state()["done"]
    assert (done["today"]["entered"], done["week"]["entered"], done["all"]["entered"]) == (3 + 2, 7 + 2, 55 + 2)            # 7 once, 5 is in the count already


def test_damaged_and_strange_files_are_shown_and_break_nothing(data):
    (data / "reports/broken.zip").write_bytes(b"PK this is no zip")
    put(data, "strange", {"kind": "usage", "pc": "dddddd", "at": at(minutes=1), "days": {"x": 5, day(0): {"entered": "many"}}, "total": {"entered": -4}, "windows": "new"})
    put(data, "list", [1, 2])
    got = Box().state()
    assert sum("cannot be opened" in p["text"] for p in got["problems"]) == 2 and got["done"]["all"]["entered"] == 55


def test_no_report_at_all(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAINING_DATA", str(tmp_path / "nothing"))
    got = Box().state()
    assert got["installations"] == got["errors"] == got["done"]["all"]["entered"] == 0 and got["problems"] == []


def answer(code=0, out="", err=""):
    return lambda *args, **kw: type("Done", (), {"returncode": code, "stdout": out, "stderr": err})()


@pytest.mark.parametrize("err, words", [("TypeError: fetch failed", "could not be reached"), ("Error: The relay answered 429", "tomorrow"), ("Error: The relay answered 503", "a fault (503)"), ("Something new", "Something new")])
def test_a_sync_that_fails_says_why_and_keeps_what_was_there(data, monkeypatch, err, words):
    (data / "training_box.json").write_text("{}", "utf-8")
    monkeypatch.setattr(box_module.subprocess, "run", answer(1, err=err))
    box = Box()
    box.sync()
    got = box.state()
    assert words in got["fault"] and got["synced"] == "" and got["installations"] == 3


def test_a_sync_tells_what_came(data, monkeypatch):
    box = Box()
    box.sync()
    assert "key file" in box.state()["fault"]
    (data / "training_box.json").write_text("{}", "utf-8")
    calls = []

    def collect(command, **kw):
        calls.append(command[-1])
        put(data, "came", {"kind": "halt", "text": "made up", "at": at(), "pc": "eeeeee", "version": "0.9.7", "windows": ""})
        (data / "from_phones").mkdir()
        (data / "from_phones/a.jpg").write_bytes(b"x")
        return answer(0, "1 photos saved in x, 1 reports in y")()
    monkeypatch.setattr(box_module.subprocess, "run", collect)
    box.look(None)
    box.sync()
    got = box.state()
    assert calls == ["collect"] and got["came"] == {"photos": 1, "reports": 1, "counts": 0} and got["fault"] == "" and got["synced"] and got["new_errors"] == 1
    notes = json.loads((data / "control.json").read_text("utf-8"))
    (data / "control.json").write_text(json.dumps({**notes, "synced": at(days=6, hours=1)}), "utf-8")
    assert box.state()["overdue"]


def ask(address, method="GET", **headers):
    try:
        with urllib.request.build_opener(type("Stay", (urllib.request.HTTPRedirectHandler,), {"redirect_request": lambda *a: None})).open(urllib.request.Request(address, method=method, headers=headers, data=b"{}" if method == "POST" else None), timeout=5) as got:
            return got.status, got.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers)


def test_only_the_window_that_was_opened_may_ask(data):
    server = Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    here = f"http://127.0.0.1:{server.server_port}"
    assert server.server_address[0] == "127.0.0.1"
    for path in ("/", "/api/state", "/api/report?file=fault.zip", "/api/page?file=fault.zip", "/page.js"):
        assert ask(here + path)[0] == 403
    assert ask(here + "/?key=wrong")[0] == 403
    link = server.link
    status, headers = ask(link)
    cookie = headers["Set-Cookie"].split(";")[0]
    assert status == 303 and ask(here + "/api/state", Cookie=cookie)[0] == 200 and ask(link)[0] == 403               # the link is good once
    assert ask(here + "/api/sync", "POST", Cookie=cookie)[0] == 403 and ask(here + "/api/sync", "POST", Cookie=cookie, Origin="http://evil.example")[0] == 403
    assert ask(here + "/api/state", Cookie=cookie, Host="evil.example")[0] == 403
    for bad in ("../control.json", "..%2Fcontrol.json", "", "none.zip", "C:/x.zip"):
        assert ask(f"{here}/api/report?file={bad}", Cookie=cookie)[0] == 409
    server.ended.set()
    server.shutdown()
    server.server_close()


def test_the_page(data, monkeypatch):
    from playwright.sync_api import expect, sync_playwright
    (data / "training_box.json").write_text("{}", "utf-8")
    monkeypatch.setattr(box_module.subprocess, "run", answer(1, err="fetch failed"))
    links, ended = [], []
    thread = threading.Thread(target=lambda: ended.append(run(links.append)), daemon=True)
    thread.start()
    until(lambda: links)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        faults, elsewhere = [], []
        page.on("pageerror", lambda e: faults.append(str(e)))
        page.on("request", lambda r: elsewhere.append(r.url) if not r.url.startswith((links[0].split("/?")[0], "data:")) else None)
        page.goto(links[0])
        expect(page.get_by_role("heading", name="Not synced yet")).to_be_visible()
        numbers = page.locator(".numbers section")
        expect(numbers.nth(0)).to_contain_text("3PCs2active in 7 days")
        expect(numbers.nth(1)).to_contain_text("3today7")
        expect(numbers.nth(2)).to_contain_text("1new1all")
        page.get_by_role("button", name="Sync").click()
        expect(page.get_by_text("Cloudflare could not be reached. Check the internet, then press Sync again.")).to_be_visible()
        row = page.locator("tr", has_text="TypeError")
        expect(row).to_contain_text("TypeError: <b>made up</b>")                           # text, never HTML
        row.get_by_role("button").click()
        expect(page.get_by_role("heading", name="Fault on the page")).to_be_visible()
        expect(page.frame_locator("iframe").get_by_text("A made-up screen")).to_be_visible()
        expect(page.get_by_alt_text("Photo of the sheet")).to_be_visible()
        expect(page.get_by_text("line two")).to_be_visible()
        page.wait_for_timeout(300)
        assert page.evaluate("window.hacked") is None and page.url.startswith("http://127.0.0.1") and elsewhere == [] and faults == []
        page.get_by_role("button", name="Back").click()
        expect(page.locator(".numbers section").nth(2)).to_contain_text("0new1all")
        page.get_by_role("button", name="Sheet needs a person").click()
        expect(page.get_by_role("cell", name="Carton 4: the net weight could not be read clearly")).to_be_visible()
        page.reload()
        expect(page.locator(".numbers section").nth(2)).to_contain_text("0new1all")
        time.sleep(1)
        assert thread.is_alive()
        browser.close()
    until(lambda: not thread.is_alive(), 12)                                               # the window is closed: the program has ended
    assert ended == [0]
