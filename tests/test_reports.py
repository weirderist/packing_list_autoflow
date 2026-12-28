"""Problem reports with made-up sheets: made, sealed, sent through a made-up relay, opened by the maker's own tool. Needs Node, and Chrome for the page."""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import subprocess
import threading
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from packflow import inbox, relay_client, reports, server, settings
from packflow.sheet import Row, Sheet
from packflow.store import Store, reason
from test_relay_client import RELAY, FakeRelay, Handler, rc, training, worker  # noqa: F401
from tests.fakes import HEAD, World, chrome, until

PASSWORD = 'made "up" <pass> ä1'
LOG = logging.getLogger("packflow")


class MakersHandler(Handler):
    """The relay of the maker: it gives the key, and keeps a copy of what comes with a sealed key."""
    def do(self):
        relay = self.server
        if self.path == "/v1/training":
            relay.asked += 1
            return self.reply(200, json.dumps({"key": relay.key}).encode()) if relay.key else self.reply(404)
        if self.command == "PUT":
            sealed, length = self.headers.get("X-Copy-Key", ""), int(self.headers["Content-Length"])
            body = self.rfile.read(length)
            self.rfile = io.BytesIO(body)
            if not relay.fail and re.fullmatch(r"[\w-]{342}", sealed):
                key = base64.urlsafe_b64decode(sealed + "==")
                relay.waiting.setdefault((relay.box, self.path.rpartition("/")[2]), (int(time.time() * 1000), key + body))
        super().do()

    do_GET = do_PUT = do_DELETE = do


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    folder = tmp_path_factory.mktemp("maker")
    training(folder, "new", "http://127.0.0.1:1")
    return folder


@pytest.fixture
def relay(keys, tmp_path):
    relay, box = FakeRelay(), json.loads((keys / "training_box.json").read_text("utf-8"))
    relay.RequestHandlerClass, relay.key, relay.asked = MakersHandler, box["public"], 0
    relay.box, relay.maker = reports.channel_of(box["secret"]), tmp_path / "maker"
    relay.maker.mkdir()
    (relay.maker / "training_box.json").write_text(json.dumps({**box, "relay": relay.url}), "utf-8")
    yield relay
    relay.shutdown()
    relay.server_close()


@pytest.fixture
def home(tmp_path, monkeypatch, relay):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path / "home"))
    for name, value in (("FIRST", 0), ("AGAIN", 0.5), ("LOOK", 3600)):
        monkeypatch.setattr(reports, name, value)
    pairing = relay_client.make_pairing(relay.url)
    settings.save(settings.Settings("http://erp.example", "supplier", "someone", settings.seal(PASSWORD), look_first=False, phone_address=relay.url, phone_pairing=settings.seal(pairing.text())))
    return tmp_path / "home"


@pytest.fixture
def store(home):
    home.mkdir(exist_ok=True)
    store = Store(home / "packflow.db")
    yield store
    store.close()


@pytest.fixture
def made(store):
    """Reports whose count is not sent by itself."""
    made = reports.Reports(store, lambda: {"mode": "idle"})
    made._look = time.monotonic() + 3600
    yield made
    made.close()


def a_sheet(store, home, state="skipped", problems=("Carton 4: the net weight could not be read clearly",), name="a.jpg", **more):
    photo = home / name
    cv2.imwrite(str(photo), np.full((3000, 2000, 3), 200, np.uint8))
    number = store.add_sheet(store.new_batch(), name, photo)
    sheet = Sheet("T10-ABC-DEMO-100", "100000001", "100200", "BLUE", "SEA", 90, [Row(1, 3, "44/46", 3, 20, 60, 6000, 5000), Row(4, 4, "48/50", 1, 30, 30, 9000, 8000)])
    store.move(number, ["waiting"], state, sheet=sheet, problems=[reason(t) for t in problems], **more)
    return number


def opened(relay) -> list[dict]:
    """What the maker gets: file name -> content, one dictionary for each report. The real tool collects and opens them."""
    training(relay.maker, "collect")
    out = []
    for file in sorted((relay.maker / "reports").glob("*.zip")):
        with zipfile.ZipFile(file) as z:
            out.append({n: z.read(n) for n in z.namelist()})
            out[-1]["report"] = json.loads(out[-1]["report.json"])
    return out


def copies(relay) -> int:
    return sum(channel == relay.box for channel, _ in list(relay.waiting))


def test_a_skipped_sheet_reaches_the_maker_with_its_photo_and_nothing_stays_behind(made, store, home, relay):
    (home / "Logs").mkdir()
    (home / "Logs/packflow.log").write_text("".join(f"line {n} typed {PASSWORD}\n" for n in range(300)), "utf-8")
    number = a_sheet(store, home)
    for _ in range(3):                                                    # once for a sheet and its state
        reports.sheet_ended(store.sheet(number), b"\xff\xd8\xff a picture of the ERP")
    until(lambda: copies(relay) == 1)
    until(lambda: not list((home / "Reports").glob("*.zip")))
    until(lambda: all(channel == relay.box for channel, _ in list(relay.waiting)))         # its own copy is taken away again
    [got] = opened(relay)
    report = got["report"]
    assert (report["kind"], report["state"], report["sheet"]["order_no"]) == ("sheet", "skipped", "100000001") and "net weight" in report["text"]
    assert [e.split(" ")[-1] for e in report["events"]] == ["skipped"] and report["about"] == {"mode": "idle"} and re.fullmatch("[0-9a-f]{6}", report["pc"])
    assert cv2.imdecode(np.frombuffer(got["photo.jpg"], np.uint8), 1).shape[:2] == (1700, 1133) and got["erp.jpg"].startswith(b"\xff\xd8\xff")
    lines = got["log.txt"].decode().splitlines()
    assert len(lines) == 200 and lines[-1] == "line 299 typed ***"
    assert sum(map(len, (v for v in got.values() if isinstance(v, bytes)))) < 600_000


def test_an_order_that_is_there_already_is_reported_with_its_photo(made, store, home, relay):
    """26 Dec: it was another delivery, and the photo had to be asked for. The same photo twice is nothing to report."""
    reports.sheet_ended(store.sheet(a_sheet(store, home, "already", ["The same photo was already entered in batch 1, sheet 1"], "same.jpg")))
    number = a_sheet(store, home, "already", ["Order 100000001 is already in the ERP: PK-9, 88 pieces. This sheet has 90"])
    reports.sheet_ended(store.sheet(number))
    until(lambda: copies(relay) == 1)
    [got] = opened(relay)
    assert (got["report"]["kind"], got["report"]["state"], got["report"]["sheet"]["id"]) == ("sheet", "already", number) and got["photo.jpg"]


def test_report_on_the_main_screen_brings_the_last_sheet_and_its_photo(made, store, home, relay):
    a_sheet(store, home, name="old.jpg")
    number = a_sheet(store, home, "already", ["Order 100000001 is already in the ERP: PK-9, 88 pieces. This sheet has 90"], "new.jpg")
    reports.add("pressed", "Report was pressed on the screen main")
    until(lambda: copies(relay) == 1)
    [got] = opened(relay)
    assert got["report"]["sheet"]["id"] == number and len(got["report"]["sheet"]["sheet"]["rows"]) == 2 and got["photo.jpg"] and len(got["report"]["recent"]) == 2


def test_no_password_and_no_code_in_any_part(made, store, home, relay):
    """However it is written: in a traceback, in the page, as JSON, in an address."""
    chosen = settings.load()
    pairing = relay_client.Pairing.from_text(settings.unseal(chosen.phone_pairing))
    secret = [PASSWORD, chosen.sealed, chosen.phone_pairing, pairing.secret, pairing.key, pairing.link, pairing.channel]
    number = a_sheet(store, home, problems=[f"The ERP said: {' '.join(secret)}"], supplier=PASSWORD)
    page = "<html><script>let a = 1</script><body><input value=\"made &quot;up&quot; &lt;pass&gt; ä1\">" + " ".join(secret) + "</body></html>"
    try:
        raise RuntimeError(f"typed {PASSWORD!r} into {json.dumps(PASSWORD)}")
    except RuntimeError:
        LOG.exception("typing %s", PASSWORD)
    reports.add("page", " ".join(secret), page=page, detail=" ".join(secret), sheet=number)
    until(lambda: copies(relay) == 2)
    for got in opened(relay):
        everything = b"\n".join(v for v in got.values() if isinstance(v, bytes)).decode("utf-8", "replace")
        for word in [*secret, json.dumps(PASSWORD)[1:-1], 'made &quot;up', repr(PASSWORD)[1:-1], "made \\"]:
            assert word not in everything, (got["report"]["kind"], word)
        assert "<script" not in everything and "***" in everything


@pytest.mark.parametrize("page", ["<input type='password' value='x'>", "<INPUT TYPE=password>", '<img src="/api/phone_code?n=1">'])
def test_a_page_with_a_password_box_or_the_phone_code_is_left_out(made, relay, page):
    reports.add("page", "a fault", page=page)
    until(lambda: copies(relay) == 1)
    assert "page.html" not in opened(relay)[0]


def test_without_phones_or_with_another_relay_nothing_is_kept(made, store, home, relay):
    relay.key = ""                                                        # somebody else's relay: no copies
    reports.add("error", "one")
    until(lambda: relay.asked)
    until(lambda: not list((home / "Reports").glob("*.zip")))
    reports.add("error", "two")
    time.sleep(0.5)
    assert not list((home / "Reports").glob("*.zip")) and not relay.waiting and relay.asked == 1
    settings.save(settings.Settings("http://erp.example"))                # no address at all
    reports.add("error", "three")
    time.sleep(0.5)
    assert not list((home / "Reports").glob("*.zip"))


def test_a_pc_without_a_phone_code_reports_too_through_a_channel_that_stays_the_same(made, store, home, relay):
    settings.save(settings.replace(settings.load(), phone_pairing=""))
    for text in ("one", "two"):
        reports.add("error", text)
        until(lambda: copies(relay) == (1 if text == "one" else 2))
    until(lambda: not list((home / "Reports").glob("*.zip")))
    until(lambda: all(channel == relay.box for channel, _ in list(relay.waiting)))
    own = json.loads((home / "Reports/notes.json").read_text("utf-8"))["secret"]
    assert len({path.split("/")[2] for m, path in relay.log if m == "PUT"}) == 1 and re.fullmatch("[0-9a-f]{64}", own) and settings.load().phone_pairing == ""
    assert all(own not in got["report.json"].decode() for got in opened(relay)) and len({got["report"]["pc"] for got in opened(relay)}) == 1


def test_without_internet_it_waits_and_goes_later_also_after_a_new_start(store, home, relay, monkeypatch):
    monkeypatch.setattr(reports, "AGAIN", 600)
    relay.fail = [("PUT", "drop")]
    first = reports.Reports(store)
    first._look = time.monotonic() + 3600
    first.add("error", "no internet")
    until(lambda: any(m == "PUT" for m, _ in relay.log))
    until(lambda: first._due > time.monotonic() + 500)
    assert len(list((home / "Reports").glob("*.zip"))) == 1 and copies(relay) == 0
    first.close()
    second = reports.Reports(store)
    until(lambda: copies(relay) == 1)
    until(lambda: not list((home / "Reports").glob("*.zip")))
    second.close()


def test_a_lost_answer_sends_the_same_report_again_and_the_maker_has_it_once(made, home, relay):
    relay.fail = [("PUT", 503)]
    reports.add("error", "slow relay")
    until(lambda: copies(relay) == 1)
    until(lambda: not list((home / "Reports").glob("*.zip")))
    assert len({path for m, path in relay.log if m == "PUT"}) == 1 and len(opened(relay)) == 1


def test_limits(made, store, home, relay, monkeypatch):
    monkeypatch.setattr(reports.Reports, "_send", lambda self: None)
    for n in range(10):
        reports.add("error", f"the same with another number {n}")
    time.sleep(0.8)
    waiting = lambda: list((home / "Reports").glob("*.zip"))
    until(lambda: len(waiting()) == reports.SAME)
    for n in range(reports.A_DAY + 10):
        reports.add("error", "another text " + "x" * n)
    until(lambda: made._queue.empty() and len(waiting()) >= reports.A_DAY)
    time.sleep(0.5)
    assert len(waiting()) == reports.A_DAY
    monkeypatch.setattr(reports, "FILES", 5)
    notes = json.loads((home / "Reports/notes.json").read_text("utf-8"))
    (home / "Reports/notes.json").write_text(json.dumps({**notes, "day": "2026-01-01"}), "utf-8")      # the next day
    newest = sorted(waiting())[-4:]
    reports.add("error", "tomorrow")
    until(lambda: len(waiting()) == 5)
    assert set(newest) < set(waiting())                                   # the oldest go first


def test_a_large_report_gets_smaller(made, store, home, relay, monkeypatch):
    number, noise = a_sheet(store, home), np.random.default_rng(1).integers(0, 255, (3000, 2400, 3), np.uint8)
    cv2.imwrite(str(home / "a.jpg"), noise)
    monkeypatch.setattr(reports, "LARGEST", 900_000)
    reports.add("sheet", "a photo like noise", sheet=number, state="skipped", erp=b"\xff\xd8\xff" + bytes(800_000))
    until(lambda: copies(relay) == 1)
    assert len(list(relay.waiting.values())[0][1]) < 901_000


def test_adding_takes_no_time_and_never_fails(made, store, home, monkeypatch):
    monkeypatch.setattr(reports.Reports, "_keep", lambda self, item: time.sleep(0.2))
    times = []
    for n in range(300):                                                  # more than the queue holds
        start = time.perf_counter()
        reports.add("page", "x" * 1000, page="y" * 500_000)
        times.append(time.perf_counter() - start)
    assert sorted(times)[-6] < 0.005 and max(times) < 0.1                 # a busy PC may stop the test itself for a moment
    reports.add(None, None, nonsense=1)
    reports.sheet_ended({"broken": 1})
    start = time.monotonic()
    made.close()
    assert time.monotonic() - start < 1.5
    reports.add("error", "after the end")                                 # nobody is there: nothing happens


def test_a_fault_of_the_reports_is_a_warning_and_no_report(made, home, monkeypatch, caplog):
    def broken(*args):
        raise RuntimeError(f"with {PASSWORD}")
    monkeypatch.setattr(reports, "_zip", broken)
    with caplog.at_level(logging.INFO, "packflow"):
        reports.add("error", "one")
        until(lambda: caplog.records)
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [("WARNING", "a problem report was not made or sent: RuntimeError")]
    assert made._thread.is_alive() and not list((home / "Reports").glob("*.zip"))


def test_nothing_is_sent_during_a_save(store, home, relay):
    saving = [True]
    made = reports.Reports(store, saving=lambda: saving[0])
    made._look = time.monotonic() + 3600
    made.add("error", "in the middle of a save")
    until(lambda: list((home / "Reports").glob("*.zip")))
    time.sleep(1.2)
    assert not relay.log
    saving[0] = False
    until(lambda: copies(relay) == 1)
    made.close()


def test_what_a_person_put_right_is_reported_without_the_same_photo_again(made, store, home, relay):
    number = a_sheet(store, home)
    reports.sheet_ended(store.sheet(number))
    before = store.sheet(number)["sheet"]
    after = Sheet("T10-ABC-DEMO-100", "100000002", "100200", "BLUE", "SEA", 90, [Row(1, 3, "44/46", 3, 20, 60, 6000, 5000), Row(4, 4, "48/50", 1, 30, 30, 9000, 8300)])
    store.move(number, ["skipped"], "entered", sheet=after, by_hand=json.dumps(before), problems=[])
    reports.sheet_ended(store.sheet(number))
    only_confirmed = a_sheet(store, home, "entered", (), "b.jpg", by_hand=json.dumps(before))
    reports.sheet_ended(store.sheet(only_confirmed))
    until(lambda: copies(relay) == 2)
    time.sleep(0.8)
    first, second = sorted(opened(relay), key=lambda r: r["report"]["kind"], reverse=True)           # "sheet", "corrected"
    assert "photo.jpg" in first and "photo.jpg" not in second
    assert second["report"]["text"].splitlines() == ["order: '100000001' -> '100000002'", "carton 4 net: 8000 -> 8300"] and second["report"]["read_as"]["order"] == "100000001"


def test_the_key_and_the_sealing(keys):
    """What this program seals, the maker's own code opens, whatever the length."""
    box = json.loads((keys / "training_box.json").read_text("utf-8"))
    key = reports.public_key(base64.b64decode(box["public"]))
    assert key[0].bit_length() == 2048 and key[1] == 65537
    channel, id, texts = "c" * 43, "0123456789abcdef" * 2, [b"PK", b"a" * 255, os.urandom(100_000)]
    sealed = []
    for text in texts:
        body, header = reports.seal(key, channel, id, text)
        assert len(header["X-Copy-Key"]) == 342
        sealed.append(base64.b64encode(base64.urlsafe_b64decode(header["X-Copy-Key"] + "==") + body).decode())
    code = f"""import {{ open }} from {json.dumps((RELAY / 'training.mjs').as_uri())}; import {{ webcrypto }} from "node:crypto"; import {{ readFileSync }} from "node:fs";
      const {{ key, id, sealed }} = JSON.parse(readFileSync(0, "utf8"));
      const own = await webcrypto.subtle.importKey("pkcs8", Buffer.from(key, "base64"), {{ name: "RSA-OAEP", hash: "SHA-256" }}, false, ["decrypt"]);
      const out = []; for (const s of sealed) out.push((await open(own, id, Buffer.from(s, "base64"))).photo.toString("base64")); console.log(JSON.stringify(out));"""
    done = subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps({"key": box["private"], "id": id, "sealed": sealed}), capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert [base64.b64decode(t) for t in json.loads(done.stdout)] == texts
    for wrong in (b"", b"\x30\x03\x02\x01\x01", base64.b64decode(box["public"])[:-40]):
        with pytest.raises((ValueError, IndexError)):
            reports.public_key(wrong)


def test_the_count_once_a_day_and_after_new_work(store, home, relay, monkeypatch):
    monkeypatch.setattr(reports, "LOOK", 0.3)
    monkeypatch.setattr(reports, "REST", 0.1)
    clear = a_sheet(store, home, "entered", (), "a.jpg", supplier="DEMO GARMENTS")
    asked = a_sheet(store, home, name="b.jpg")
    made = reports.Reports(store, lambda: {"mode": "idle"})
    reports.sheet_ended({**store.sheet(asked), "problems": [reason("one"), reason("two")]})
    store.move(asked, ["skipped"], "entered")
    reports.sheet_ended(store.sheet(asked))
    a_sheet(store, home, "retake", name="c.jpg")
    until(lambda: copies(relay) >= 2)
    count = next(r["report"] for r in opened(relay) if r["report"]["kind"] == "usage")
    assert count["total"] == {"entered": 2, "without": 1, "asked": 1, "questions": 2, "retake": 1} and list(count["days"].values()) == [count["total"]]
    assert count["supplier"] == "DEMO GARMENTS" and count["version"] and count["since"] and len(json.dumps(count)) < 1200 and "photo" not in json.dumps(count)
    sent = copies(relay)
    a_sheet(store, home, "entered", (), "d.jpg")
    made.count(clear, 0)
    time.sleep(1.5)
    assert copies(relay) == sent                                          # the last one is not old enough
    monkeypatch.setattr(reports, "SOONEST", 0)
    until(lambda: copies(relay) == sent + 1)
    time.sleep(1.2)
    assert copies(relay) == sent + 1                                      # the numbers are the same: not again
    made.close()


# --- the whole program ---------------------------------------------------------------------------------------------------

@pytest.fixture
def page(home, relay, monkeypatch):
    from playwright.sync_api import sync_playwright
    monkeypatch.setattr(reports, "FIRST", 3600)
    world = World()
    app = server.App(world.parts, inbox.Inbox(settle=0))
    app.reports._due = 0
    web = server.Server(app)
    threading.Thread(target=web.serve_forever, args=(0.05,), daemon=True).start()
    with sync_playwright() as pw:
        browser = chrome(pw, home, viewport={"width": 1366, "height": 768})
        page = browser.new_page()
        page.goto(f"http://127.0.0.1:{web.server_port}/?key={app.add_key()}")
        page.world, page.app = world, app
        yield page
        browser.close()
    app.ended.set()
    web.shutdown()
    web.server_close()
    app.close()


def start(page, home, text):
    photo = home / "new.jpg"
    photo.write_bytes(HEAD + text.encode())
    page.set_input_files("#files", [str(photo)])
    page.get_by_role("button", name="Start", exact=True).click()


def test_a_fault_of_the_page_makes_one_report_with_the_page_as_it_was(page, home, relay):
    start(page, home, "100000001 unclear")
    page.get_by_role("button", name="Open sheet 1").click()
    page.get_by_label("Net kg").fill("7.777")
    page.evaluate("setTimeout(() => { null.made_up; })")
    until(lambda: copies(relay) == 2)                                     # the sheet itself, and the fault
    got = next(r for r in opened(relay) if r["report"]["kind"] == "page")
    assert "made_up" in got["report"]["text"] and "app.js" not in got["report"]["text"] and got["report"]["sheet"]["order_no"] == "100000001"
    html = got["page.html"].decode()
    assert 'value="7.777"' in html and "Not clear" in html and "<script" not in html


def test_what_the_program_answers_is_no_fault_and_a_broken_screen_is_not_called_closed(page, home, relay):
    page.evaluate("act('retry?id=99')")                                   # refused by the program: an answer, no fault
    page.locator("#message").wait_for()
    page.evaluate("() => { SCREENS.history = () => null.made_up; }")
    page.get_by_role("button", name="History").click()
    page.get_by_text("reading 'made_up'").wait_for()
    until(lambda: copies(relay) == 1)
    time.sleep(0.6)
    assert [r["report"]["text"].split(":")[0] for r in opened(relay)] == ["TypeError"]


def test_a_question_that_comes_a_third_time_is_reported(page, home, relay):
    start(page, home, "100000001 unclear")
    page.get_by_role("button", name="Open sheet 1").click()
    for n in range(4):
        page.wait_for_timeout(450)
        page.get_by_label("Net kg").fill("4.44")                          # fits no box, again and again
        page.locator(".ask .main").click()
    until(lambda: copies(relay) == 2)
    [got] = [r["report"] for r in opened(relay) if r["report"]["kind"] == "question"]
    assert got["text"].startswith("Shown 3 times: Carton 4.") and "do not fit a known box" in got["detail"]


def test_settings_are_never_in_the_picture_of_the_page(page, home, relay):
    page.get_by_role("button", name="Settings", exact=True).click()
    page.get_by_label("Password").fill("typed just now")
    page.evaluate("setTimeout(() => { null.made_up; })")
    until(lambda: copies(relay) == 1)
    assert "page.html" not in opened(relay)[0]
    page.get_by_role("button", name="Batch", exact=True).click()


def test_the_report_button_sends_everything_with_one_click_from_every_screen(page, home, relay, monkeypatch):
    """Owner, 26 Dec: they call and say something is wrong, and no report has come. The person does nothing but click."""
    taken = []
    monkeypatch.setattr(server, "window_picture", lambda: taken.append(1) or b"\xff\xd8\xff the window")
    start(page, home, "100000001 unclear")
    until(lambda: copies(relay) == 1)                                     # the one that is sent by itself
    page.get_by_role("button", name="Open sheet 1").click()
    button = page.get_by_role("button", name="Report", exact=True)
    button.click()
    page.get_by_text("Thank you. The report is sent.").wait_for()
    assert button.is_disabled()                                           # nobody sends ten of them
    until(lambda: copies(relay) == 2)
    [got] = [r for r in opened(relay) if r["report"]["kind"] == "pressed"]                    # the maker has collected both
    assert got["window.jpg"] == b"\xff\xd8\xff the window" and "page.html" in got and "log.txt" in got and got["report"]["sheet"]["order_no"] == "100000001"
    assert got["report"]["recent"][0]["problems"] and got["report"]["recent"][0]["events"]
    for n, name in enumerate(("Batch", "History", "Settings", "Update", "Phones"), 1):
        page.get_by_role("button", name=name, exact=True).click()
        page.wait_for_timeout(200)
        page.evaluate("document.getElementById('report').disabled = false")
        assert button.is_visible() and button.bounding_box()["x"] > page.locator("#view > *").first.bounding_box()["width"]
        button.click()
        until(lambda: copies(relay) == n)
    last = [r for r in opened(relay) if r["report"]["kind"] == "pressed"]
    assert len(last) == 6 and len(taken) == 5 and sum("window.jpg" in r for r in last) == 5          # not of the screen with the phone code
    assert not any("page.html" in r for r in last if r["report"]["text"].endswith(("settings", "phones")))


def test_the_report_button_without_the_address_says_what_to_do(page, home, relay):
    settings.save(settings.replace(settings.load(), phone_pairing="", phone_address=""))
    page.get_by_role("button", name="Report", exact=True).click()
    page.get_by_text("Reports are off on this PC. Fill in the address for phone photos in Settings").wait_for()
    assert copies(relay) == 0 and not list((home / "Reports").glob("*.zip"))


def test_a_halted_batch_and_an_error_of_the_log(page, home, relay):
    page.world.login_fails = "The ERP did not accept the user name or password"
    page.app.engine._erp = type("Made", (), {"picture": b"\xff\xd8\xff the ERP"})()
    start(page, home, "100000001")
    until(lambda: copies(relay) == 1)
    [got] = opened(relay)
    assert got["report"]["kind"] == "halt" and "did not accept" in got["report"]["text"]


@pytest.fixture
def silent():
    """An address that takes the call and never answers."""
    import socket
    with socket.create_server(("127.0.0.1", 0)) as door:
        yield f"http://127.0.0.1:{door.getsockname()[1]}"


@pytest.mark.parametrize("kind", ["no address", "nobody there", "no answer"])
def test_nobody_notices_when_no_report_can_be_sent(page, home, silent, kind):
    """Owner, 25 Dec: without the address there are no reports, and that must not disturb the work. Reports are never seen on the page, in no state."""
    settings.save(settings.replace(settings.load(), phone_pairing="", phone_address={"no address": "", "nobody there": "http://127.0.0.1:1", "no answer": silent}[kind]))
    page.app.reports._look = 0                                            # the daily count is due too
    elsewhere, seen, times = [], [], []
    page.on("request", lambda r: elsewhere.append(r.url) if not r.url.startswith(("http://127.0.0.1", "data:")) else None)

    def look():
        begin = time.monotonic()
        assert page.evaluate("fetch('/api/state').then(r => r.status)") == 200
        times.append(time.monotonic() - begin)
        seen.extend(page.locator("#view, #message").all_inner_texts())        # the Report button stands beside them, always
    start(page, home, "100000001 unclear")
    page.get_by_role("button", name="Open sheet 1").click()
    for _ in range(5):
        page.evaluate("setTimeout(() => { null.made_up; })")              # faults of the page, one after the other
        reports.add("error", "made up")
        look()
    page.wait_for_timeout(450)
    page.get_by_role("button", name="This is right").click()
    until(lambda: page.app.store.sheet(1)["state"] in ("entered", "practised"))
    look()
    for name in ("History", "Phones", "Settings", "Batch"):
        page.get_by_role("button", name=name, exact=True).click()
        page.wait_for_timeout(150)
        look()
    assert not [text for text in seen if re.search("report|made_up|made up", text, re.I)] and elsewhere == [] and max(times) < 1
    kept = lambda: list((home / "Reports").glob("*")) if (home / "Reports").is_dir() else []
    if kind != "no address":
        until(kept)                                                       # a thread that gives way to all others writes it: on a busy PC a little later
    assert kept() == [] if kind == "no address" else kept()                   # nothing is even made; or it waits quietly for the internet
    begin = time.monotonic()
    page.app.reports.close()
    assert time.monotonic() - begin < 1.5                                 # and the program closes at once


def test_a_step_that_fails_in_the_erp_is_photographed_but_never_a_password_box(tmp_path):
    from packflow.erp import ErpSettings, Session
    from practice_erp.server import PracticeErp
    erp = PracticeErp(delay_ms=20).start()
    sheet = Sheet("T10S54-ABC-ROSE-551", "123456700", "100200", "BLUE", "SEA", 60, [Row(1, 3, "36", 3, 20, 60, 6000, 5000)])
    try:
        with Session(ErpSettings(erp.address, "supplier", "maker", "demo", profile_dir=tmp_path / "profile"), practice=False, headless=True, patience=10) as s:
            tried, fill, s._fill = [], s._fill, lambda sheet: s._wait(lambda: None, "the made-up thing", 0.2)
            got = s.enter(sheet)
            assert got.state == "skipped" and "made-up thing" in got.reason and s.picture[:3] == b"\xff\xd8\xff" and erp.save_requests == 0
            s.page.goto(erp.address)                                      # the login page
            s.picture = b""
            s._photograph()
            assert s.picture == b""
            s.page.set_default_timeout(1000)
            s._pictures, photograph = False, s.page.screenshot                # no address for reports: no picture is even tried
            s.page.screenshot = lambda **how: tried.append(how)
            assert s.enter(sheet).state == "skipped" and s.picture == b"" and tried == []
            s.page.screenshot, s._fill = photograph, fill
            assert s.enter(sheet).state != "unsure" and s.picture == b""
    finally:
        erp.shutdown()


def test_the_real_worker_takes_reports(worker, tmp_path, monkeypatch):  # noqa: F811
    """With RELAY_WORKER=1: the worker as it is, unchanged, puts a copy into the maker's box and the report's own channel is empty again."""
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(reports, "FIRST", 0)
    pairing = relay_client.make_pairing(str(worker))
    settings.save(settings.Settings(phone_address=str(worker), phone_pairing=settings.seal(pairing.text())))
    store = Store(tmp_path / "home/packflow.db")
    made = reports.Reports(store)
    made._look = time.monotonic() + 3600
    made.add("error", "through the real worker")
    until(lambda: (tmp_path / "home/Reports/notes.json").is_file() and not list((tmp_path / "home/Reports").glob("*.zip")), 30)
    time.sleep(1)
    assert "1 reports" in training(worker.folder, "collect")
    own = relay_client.Pairing(str(worker), __import__("hashlib").sha256(b"reports" + pairing.secret.encode()).hexdigest(), pairing.key)
    assert json.loads(relay_client._request(own, "GET"))["photos"] == [] and not made._left
    made.close()
    store.close()
